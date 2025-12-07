from __future__ import annotations

import asyncio
import base64
import math
import re
import time
import uuid
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import AsyncGenerator, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams

from sparktts.models.audio_tokenizer import BiCodecTokenizer

EMOTION_TOKENS = [
    "giggles",
    "laughs",
    "long pause",
    "chuckles",
    "whispers",
    "normal volume",
    "sighs",
    "clicks tongue",
    "gasps",
    "moans",
    "sonora",
    "habla en ingles",
    "smacks lips",
    "sigh",
    "chewing",
    "sensual music",
    "clears throat",
    "singing",
    "stutters",
    "breathes deeply",
    "laughs nervously",
    "kissing noise",
    "burps",
    "sadly",
    "sniffs",
    "scoffs",
    "music",
    "finger cracks",
    "smooches",
    "yawning",
    "mouth sounds",
    "exhales",
    "fabric rustling",
    "trails off",
    "nervous laughter",
    "mouchoir eternue",
    "bruit_de bouche",
    "hugging sound",
    "romantic music playing",
    "coughs",
    "tapping sounds",
]


def _equal_power_fade_curves(num_samples: int) -> Tuple[np.ndarray, np.ndarray]:
    if num_samples <= 0:
        return (
            np.ones(0, dtype=np.float32),
            np.ones(0, dtype=np.float32),
        )
    angles = np.linspace(0.0, math.pi / 2.0, num_samples, dtype=np.float32)
    fade_out = np.cos(angles, dtype=np.float32)
    fade_in = np.sin(angles, dtype=np.float32)
    return fade_out, fade_in


def crossfade_bytes_int16(
    previous_tail: Optional[bytes],
    new_audio_bytes: bytes,
    *,
    sample_rate_hz: int = 16000,
    crossfade_ms: int = 50,
) -> Tuple[bytes, bytes]:
    if not new_audio_bytes:
        return b"", previous_tail or b""

    bytes_per_sample = 2
    crossfade_samples = int(sample_rate_hz * crossfade_ms / 1000)
    crossfade_bytes = crossfade_samples * bytes_per_sample

    if not previous_tail:
        if len(new_audio_bytes) <= crossfade_bytes:
            return b"", new_audio_bytes
        body = new_audio_bytes[:-crossfade_bytes]
        new_tail = new_audio_bytes[-crossfade_bytes:]
        return body, new_tail

    prev_tail = previous_tail

    if len(new_audio_bytes) < crossfade_bytes:
        overlap_bytes = len(new_audio_bytes) - (len(new_audio_bytes) % bytes_per_sample)
        if overlap_bytes <= 0:
            return b"", prev_tail + new_audio_bytes

        overlap_samples = overlap_bytes // bytes_per_sample
        prev_overlap = np.frombuffer(prev_tail[-overlap_bytes:], dtype=np.int16).astype(np.float32)
        new_overlap = np.frombuffer(new_audio_bytes[:overlap_bytes], dtype=np.int16).astype(np.float32)
        fade_out, fade_in = _equal_power_fade_curves(overlap_samples)

        crossfaded = (prev_overlap * fade_out + new_overlap * fade_in).astype(np.int16).tobytes()
        emit = prev_tail[:-overlap_bytes] + crossfaded
        new_tail_candidate = emit[-crossfade_bytes:] if len(emit) >= crossfade_bytes else emit
        return emit, new_tail_candidate

    prev_overlap = np.frombuffer(prev_tail, dtype=np.int16).astype(np.float32)
    new_overlap = np.frombuffer(new_audio_bytes[:crossfade_bytes], dtype=np.int16).astype(np.float32)
    fade_out, fade_in = _equal_power_fade_curves(crossfade_samples)
    crossfaded = (prev_overlap * fade_out + new_overlap * fade_in).astype(np.int16).tobytes()

    middle = (
        new_audio_bytes[crossfade_bytes:-crossfade_bytes]
        if len(new_audio_bytes) > 2 * crossfade_bytes
        else b""
    )
    to_emit = crossfaded + middle
    new_tail = new_audio_bytes[-crossfade_bytes:]
    return to_emit, new_tail


def create_wav_header(
    sample_rate: int = 16000,
    bits_per_sample: int = 16,
    channels: int = 1,
    data_size: int | None = None,
) -> bytes:
    byte_rate = sample_rate * channels * bits_per_sample // 8
    block_align = channels * bits_per_sample // 8
    if data_size is None or data_size < 0:
        # Use 0xFFFFFFFF to signal "streaming/unknown length" so parsers keep reading.
        chunk_size = 0xFFFFFFFF
        data_chunk_size = 0xFFFFFFFF
    else:
        chunk_size = 36 + data_size
        data_chunk_size = data_size
    import struct

    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        chunk_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_chunk_size,
    )


@dataclass
class StreamMeta:
    semantic_tokens: int = 0
    global_tokens: int = 0


class SparkVLLMStreamingEngine:
    EXPECTED_GLOBAL_COUNT = 32
    MIN_SEMANTIC_FOR_FIRST_CHUNK = 16
    DECODE_INTERVAL = 24
    CROSSFADE_MS = 50

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: Optional[str] = None,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.85,
    ):
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Spark TTS checkpoint not found: {self.model_dir}")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.tokenizer.add_special_tokens(
            {"additional_special_tokens": [f"<{token}>" for token in EMOTION_TOKENS]}
        )
        try:
            self.eos_token_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        except KeyError:
            self.eos_token_id = self.tokenizer.eos_token_id
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.eos_token_id

        engine_args = AsyncEngineArgs(
            model=str(self.model_dir),
            tokenizer=str(self.model_dir),
            tokenizer_mode="auto",
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=True,
            trust_remote_code=True,
        )
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)

        self.audio_tokenizer = BiCodecTokenizer(str(self.model_dir), device=self.device)
        self.sample_rate = int(self.audio_tokenizer.config.get("sample_rate", 16000))
        self._decode_lock = asyncio.Lock()
        self._last_semantic_count = 0
        self._last_global_count = 0

    def _build_prompt(self, text: str) -> str:
        return "".join(
            [
                "<|task_tts|>",
                "<|start_content|>",
                text,
                "<|end_content|>",
                "<|start_global_token|>",
            ]
        )

    def _extract_tokens(self, text: str) -> Tuple[list[int], list[int]]:
        semantic_matches = re.findall(r"<\|bicodec_semantic_(\d+)\|>", text)
        semantic_ids = [int(token) for token in semantic_matches]
        global_matches = re.findall(r"<\|bicodec_global_(\d+)\|>", text)
        global_ids = [int(token) for token in global_matches]
        return semantic_ids, global_ids

    def _decode_all(self, semantic_ids: list[int], global_ids: list[int]) -> bytes:
        if not semantic_ids:
            return b""
        if len(global_ids) < self.EXPECTED_GLOBAL_COUNT:
            global_ids = global_ids + [0] * (self.EXPECTED_GLOBAL_COUNT - len(global_ids))
        elif len(global_ids) > self.EXPECTED_GLOBAL_COUNT:
            global_ids = global_ids[: self.EXPECTED_GLOBAL_COUNT]

        pred_semantic = torch.tensor(semantic_ids).long().unsqueeze(0).to(self.device)
        pred_global = torch.tensor(global_ids).long().unsqueeze(0).to(self.device)

        self.audio_tokenizer.device = self.device
        self.audio_tokenizer.model.to(self.device)
        if hasattr(self.audio_tokenizer, "feature_extractor"):
            self.audio_tokenizer.feature_extractor.to(self.device)

        with torch.inference_mode():
            wav_np = self.audio_tokenizer.detokenize(
                pred_global,
                pred_semantic,
            )
        wav_np = np.clip(wav_np, -1.0, 1.0).astype(np.float32)
        audio_int16 = (wav_np * 32767).astype(np.int16)
        return audio_int16.tobytes()

    async def _decode_incremental(
        self,
        semantic_ids: list[int],
        global_ids: list[int],
        total_samples_emitted: int,
        previous_tail: Optional[bytes],
    ) -> Tuple[bytes, int, Optional[bytes]]:
        loop = asyncio.get_event_loop()
        async with self._decode_lock:
            audio_bytes = await loop.run_in_executor(
                None,
                partial(self._decode_all, list(semantic_ids), list(global_ids[: self.EXPECTED_GLOBAL_COUNT])),
            )
        if not audio_bytes:
            return b"", total_samples_emitted, previous_tail

        total_samples_decoded = len(audio_bytes) // 2
        if total_samples_decoded <= total_samples_emitted:
            return b"", total_samples_emitted, previous_tail

        new_bytes_start = total_samples_emitted * 2
        new_audio_bytes = audio_bytes[new_bytes_start:]
        to_emit, new_tail = crossfade_bytes_int16(
            previous_tail,
            new_audio_bytes,
            sample_rate_hz=self.sample_rate,
            crossfade_ms=self.CROSSFADE_MS,
        )
        samples_emitted = len(to_emit) // 2
        total_samples_emitted += samples_emitted
        return to_emit, total_samples_emitted, new_tail

    async def stream_pcm_chunks(
        self,
        text: str,
        *,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 1.0,
        max_new_tokens: int = 2048,
    ) -> AsyncGenerator[bytes, None]:
        prompt = self._build_prompt(text.strip())
        sampling_params = SamplingParams(
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_tokens=max_new_tokens,
            stop_token_ids=[self.eos_token_id],
            skip_special_tokens=False,
        )

        semantic_buffer: list[int] = []
        global_buffer: list[int] = []
        last_decode_count = 0
        total_samples_emitted = 0
        previous_tail: Optional[bytes] = None

        request_id = f"bicodec-stream-{uuid.uuid4().hex[:8]}-{int(time.time() * 1e6)}"
        results_generator = self.engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
        )

        async for request_output in results_generator:
            generated_ids = request_output.outputs[0].token_ids
            generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
            semantic_ids, global_ids = self._extract_tokens(generated_text)
            if semantic_ids:
                semantic_buffer = semantic_ids
            if global_ids:
                global_buffer = global_ids

            if len(global_buffer) >= self.EXPECTED_GLOBAL_COUNT:
                if (
                    len(semantic_buffer) >= self.MIN_SEMANTIC_FOR_FIRST_CHUNK
                    and len(semantic_buffer) - last_decode_count >= self.DECODE_INTERVAL
                ):
                    last_decode_count = len(semantic_buffer)
                    chunk, total_samples_emitted, previous_tail = await self._decode_incremental(
                        semantic_buffer,
                        global_buffer,
                        total_samples_emitted,
                        previous_tail,
                    )
                    if chunk:
                        self._last_semantic_count = len(semantic_buffer)
                        self._last_global_count = min(len(global_buffer), self.EXPECTED_GLOBAL_COUNT)
                        yield chunk

        if len(global_buffer) >= self.EXPECTED_GLOBAL_COUNT and len(semantic_buffer) > last_decode_count:
            chunk, total_samples_emitted, previous_tail = await self._decode_incremental(
                semantic_buffer,
                global_buffer,
                total_samples_emitted,
                previous_tail,
            )
            if chunk:
                self._last_semantic_count = len(semantic_buffer)
                self._last_global_count = min(len(global_buffer), self.EXPECTED_GLOBAL_COUNT)
                yield chunk

        if previous_tail:
            yield previous_tail

    async def stream_wav(
        self,
        text: str,
        *,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 1.0,
        max_new_tokens: int = 2048,
    ) -> AsyncGenerator[bytes, None]:
        header_sent = False
        header = create_wav_header(self.sample_rate)
        async for chunk in self.stream_pcm_chunks(
            text,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        ):
            if not header_sent:
                yield header
                header_sent = True
            yield chunk
        if not header_sent:
            yield header

    async def synthesize_wav_bytes(
        self,
        text: str,
        *,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 1.0,
        max_new_tokens: int = 2048,
    ) -> Tuple[bytes, StreamMeta]:
        body = bytearray()
        async for chunk in self.stream_wav(
            text,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        ):
            body.extend(chunk)
        if body:
            header = create_wav_header(
                self.sample_rate,
                data_size=max(len(body) - 44, 0),
            )
            body[: len(header)] = header
        meta = StreamMeta(
            semantic_tokens=self._last_semantic_count,
            global_tokens=self._last_global_count or self.EXPECTED_GLOBAL_COUNT,
        )
        return bytes(body), meta

    async def synthesize_base64(
        self,
        text: str,
        *,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 1.0,
        max_new_tokens: int = 2048,
    ) -> Tuple[str, StreamMeta]:
        wav_bytes, meta = await self.synthesize_wav_bytes(
            text,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        )
        return base64.b64encode(wav_bytes).decode("ascii"), meta


__all__ = [
    "SparkVLLMStreamingEngine",
    "StreamMeta",
    "create_wav_header",
]

