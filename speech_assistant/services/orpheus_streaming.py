from __future__ import annotations

import asyncio
import base64
import uuid
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import AsyncGenerator, Optional, Sequence, Tuple

import numpy as np
import torch
from snac import SNAC
from transformers import AutoTokenizer
from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams

from speech_assistant.services.sparktts_streaming import (
    crossfade_bytes_int16,
    create_wav_header,
)

SNAC_SAMPLE_RATE = 24000
SNAC_LAYERS = 7
SNAC_CODEBOOK_SIZE = 4096
SNAC_OFFSET = 128266
SOH_TOKEN_ID = 128259
BOS_TOKEN_ID = 128000
EOT_TOKEN_ID = 128009
EOH_TOKEN_ID = 128260
SOA_TOKEN_ID = 128261
SOS_TOKEN_ID = 128257
EOS_TOKEN_ID = 128258


@dataclass
class OrpheusStreamMeta:
    snac_tokens: int = 0


class OrpheusVLLMStreamingEngine:
    MIN_SNAC_FOR_DECODE = SNAC_LAYERS * 4
    CHUNK_REWIND_MS = 10  # re-emit the last N ms of audio to hide micro gaps
    MICRO_GAP_THRESHOLD = 600  # int16 amplitude (~-34 dBFS)
    MICRO_GAP_MAX_MS = 25
    MICRO_GAP_TAIL_MS = 6

    def __init__(
        self,
        model_dir: str | Path,
        *,
        snac_repo_id: str,
        device: Optional[str] = None,
        max_model_len: int = 2048,
        gpu_memory_utilization: float = 0.5,
    ):
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Orpheus checkpoint not found: {self.model_dir}")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir,
            trust_remote_code=True,
        )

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

        self.snac = SNAC.from_pretrained(snac_repo_id)
        self.snac = self.snac.to(self.device)
        self.snac.eval()

        self.sample_rate = SNAC_SAMPLE_RATE
        self._decode_lock = asyncio.Lock()
        self._last_snac_count = 0
        self._chunk_rewind_samples = max(
            int(self.sample_rate * self.CHUNK_REWIND_MS / 1000),
            0,
        )
        self._micro_gap_tail = np.zeros(0, dtype=np.int16)
        self._micro_gap_tail_samples = max(
            int(self.sample_rate * self.MICRO_GAP_TAIL_MS / 1000),
            1,
        )
        self._emitted_samples = 0

    def _build_prompt_ids(self, text: str) -> list[int]:
        clean_text = text.strip()
        text_tokens = self.tokenizer.encode(clean_text, add_special_tokens=False)
        return [
            SOH_TOKEN_ID,
            BOS_TOKEN_ID,
            *text_tokens,
            EOT_TOKEN_ID,
            EOH_TOKEN_ID,
            SOA_TOKEN_ID,
            SOS_TOKEN_ID,
        ]

    @staticmethod
    def _extract_snac_ids(token_ids: Sequence[int]) -> list[int]:
        if SOS_TOKEN_ID not in token_ids:
            return []
        sos_idx = token_ids.index(SOS_TOKEN_ID)
        try:
            eos_idx = token_ids.index(EOS_TOKEN_ID, sos_idx + 1)
        except ValueError:
            eos_idx = len(token_ids)
        return list(token_ids[sos_idx + 1 : eos_idx])

    @staticmethod
    def _token_to_code(token_id: int, index: int) -> Optional[int]:
        if token_id < SNAC_OFFSET:
            return None
        raw = token_id - SNAC_OFFSET
        code = raw - ((index % SNAC_LAYERS) * SNAC_CODEBOOK_SIZE)
        if 0 <= code < SNAC_CODEBOOK_SIZE:
            return code
        return None

    def _snac_codes_from_ids(self, snac_token_ids: Sequence[int]) -> list[int]:
        codes = []
        for idx, token_id in enumerate(snac_token_ids):
            code = self._token_to_code(token_id, idx)
            if code is not None:
                codes.append(code)
        frames = len(codes) // SNAC_LAYERS
        if frames == 0:
            return []
        return codes[: frames * SNAC_LAYERS]

    def _decode_all(self, snac_token_ids: Sequence[int]) -> bytes:
        codes = self._snac_codes_from_ids(snac_token_ids)
        if not codes:
            return b""

        frame_arr = np.array(codes, dtype=np.int64).reshape(-1, SNAC_LAYERS)
        codes_0 = torch.tensor(frame_arr[:, 0], dtype=torch.long, device=self.device).unsqueeze(0)
        codes_1 = torch.tensor(
            frame_arr[:, [1, 4]].reshape(1, -1),
            dtype=torch.long,
            device=self.device,
        )
        codes_2 = torch.tensor(
            frame_arr[:, [2, 3, 5, 6]].reshape(1, -1),
            dtype=torch.long,
            device=self.device,
        )
        codes_list = [codes_0, codes_1, codes_2]

        with torch.inference_mode():
            audio = self.snac.decode(codes_list)

        audio_np = audio.detach().cpu().squeeze().numpy().astype(np.float32)
        audio_np = np.clip(audio_np, -1.0, 1.0)
        return (audio_np * 32767).astype(np.int16).tobytes()

    def _fill_micro_gaps_array(self, audio: np.ndarray) -> np.ndarray:
        if audio.size == 0:
            return audio
        threshold = self.MICRO_GAP_THRESHOLD
        max_samples = max(int(self.sample_rate * self.MICRO_GAP_MAX_MS / 1000), 1)
        mask = np.abs(audio) <= threshold
        if not mask.any():
            return audio

        audio_float = audio.astype(np.float32)
        idx = 0
        length = audio.size
        while idx < length:
            if not mask[idx]:
                idx += 1
                continue
            start = idx
            while idx < length and mask[idx]:
                idx += 1
            run_len = idx - start
            if run_len <= max_samples:
                left = audio_float[start - 1] if start > 0 else audio_float[idx if idx < length else start]
                right = audio_float[idx] if idx < length else left
                if start == 0 and idx == length:
                    audio_float[start:idx] = left
                elif start == 0:
                    audio_float[start:idx] = right
                elif idx == length:
                    audio_float[start:idx] = left
                else:
                    interp = np.linspace(left, right, run_len + 2, dtype=np.float32)[1:-1]
                    audio_float[start:idx] = interp
        return audio_float.astype(np.int16)

    def _lift_leading_silence(self, audio: np.ndarray) -> np.ndarray:
        if self._emitted_samples > 0 or audio.size == 0:
            return audio
        threshold = self.MICRO_GAP_THRESHOLD
        idx = 0
        length = audio.size
        while idx < length and abs(audio[idx]) <= threshold:
            idx += 1
        if idx == 0 or idx == length:
            return audio
        audio[:idx] = audio[idx]
        return audio

    def _process_chunk_for_stream(self, chunk: bytes, *, final: bool) -> bytes:
        chunk_arr = np.frombuffer(chunk, dtype=np.int16) if chunk else np.zeros(0, dtype=np.int16)
        combined = np.concatenate([self._micro_gap_tail, chunk_arr])
        if combined.size:
            filled = self._fill_micro_gaps_array(combined)
        else:
            filled = combined

        if final:
            emit = filled
            self._micro_gap_tail = np.zeros(0, dtype=np.int16)
            emit = self._lift_leading_silence(emit)
            self._emitted_samples += emit.size
            return emit.astype(np.int16).tobytes()

        tail_samples = min(self._micro_gap_tail_samples, filled.size)
        if tail_samples == 0:
            self._micro_gap_tail = np.zeros(0, dtype=np.int16)
            emit = self._lift_leading_silence(filled)
            self._emitted_samples += emit.size
            return emit.astype(np.int16).tobytes()

        emit = filled[:-tail_samples] if tail_samples < filled.size else np.zeros(0, dtype=np.int16)
        self._micro_gap_tail = filled[-tail_samples:]
        emit = self._lift_leading_silence(emit)
        self._emitted_samples += emit.size
        return emit.astype(np.int16).tobytes()

    async def _decode_incremental(
        self,
        snac_token_ids: list[int],
        total_samples_emitted: int,
        previous_tail: Optional[bytes],
        *,
        force: bool = False,
    ) -> Tuple[bytes, int, Optional[bytes]]:
        if not force and len(snac_token_ids) < self.MIN_SNAC_FOR_DECODE:
            return b"", total_samples_emitted, previous_tail

        rewind_samples = 0
        if not force and total_samples_emitted > 0 and self._chunk_rewind_samples > 0:
            rewind_samples = min(self._chunk_rewind_samples, total_samples_emitted)
        effective_emitted = total_samples_emitted - rewind_samples

        loop = asyncio.get_event_loop()
        async with self._decode_lock:
            audio_bytes = await loop.run_in_executor(
                None,
                partial(self._decode_all, list(snac_token_ids)),
            )

        if not audio_bytes:
            return b"", total_samples_emitted, previous_tail

        total_samples_decoded = len(audio_bytes) // 2
        if total_samples_decoded <= effective_emitted:
            return b"", total_samples_emitted, previous_tail

        new_byte_start = effective_emitted * 2
        new_audio_bytes = audio_bytes[new_byte_start:]
        to_emit, new_tail = crossfade_bytes_int16(
            previous_tail,
            new_audio_bytes,
            sample_rate_hz=self.sample_rate,
            crossfade_ms=50,
        )

        samples_emitted = len(to_emit) // 2
        total_samples_emitted = effective_emitted + samples_emitted
        return to_emit, total_samples_emitted, new_tail

    async def stream_pcm_chunks(
        self,
        text: str,
        *,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 1024,
    ) -> AsyncGenerator[bytes, None]:
        prompt_ids = self._build_prompt_ids(text)
        prompt = {"prompt_token_ids": prompt_ids}
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_new_tokens,
            stop_token_ids=[EOS_TOKEN_ID],
            skip_special_tokens=False,
        )

        total_samples_emitted = 0
        previous_tail: Optional[bytes] = None
        last_snac_count = 0
        last_seen_ids: list[int] = []

        request_id = f"orpheus-stream-{uuid.uuid4().hex[:8]}"
        results_generator = self.engine.generate(
            prompt,
            sampling_params=sampling_params,
            request_id=request_id,
        )

        async for request_output in results_generator:
            prompt_token_ids = list(request_output.prompt_token_ids or [])
            token_ids = prompt_token_ids + list(request_output.outputs[0].token_ids)
            snac_ids = self._extract_snac_ids(token_ids)
            if len(snac_ids) <= last_snac_count:
                continue

            last_seen_ids = snac_ids
            chunk, total_samples_emitted, previous_tail = await self._decode_incremental(
                snac_ids,
                total_samples_emitted,
                previous_tail,
            )
            if chunk:
                last_snac_count = len(snac_ids)
                self._last_snac_count = len(snac_ids)
                yield chunk

        if last_seen_ids:
            chunk, total_samples_emitted, previous_tail = await self._decode_incremental(
                last_seen_ids,
                total_samples_emitted,
                previous_tail,
                force=True,
            )
            if chunk:
                yield chunk
        # flush remainder
        if previous_tail:
            yield previous_tail

    async def stream_wav(
        self,
        text: str,
        *,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 1024,
    ) -> AsyncGenerator[bytes, None]:
        header_sent = False
        header = create_wav_header(self.sample_rate)
        self._micro_gap_tail = np.zeros(0, dtype=np.int16)
        self._emitted_samples = 0
        async for chunk in self.stream_pcm_chunks(
            text,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        ):
            processed = self._process_chunk_for_stream(chunk, final=False)
            if not processed:
                continue
            if not header_sent:
                yield header
                header_sent = True
            yield processed

        tail = self._process_chunk_for_stream(b"", final=True)
        if tail:
            if not header_sent:
                yield header
                header_sent = True
            yield tail
        if not header_sent:
            yield header

    async def synthesize_wav_bytes(
        self,
        text: str,
        *,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 1024,
    ) -> Tuple[bytes, OrpheusStreamMeta]:
        body = bytearray()
        async for chunk in self.stream_wav(
            text,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        ):
            body.extend(chunk)
        if body:
            pcm = np.frombuffer(body[44:], dtype=np.int16)
            cleaned = self._fill_micro_gaps_array(pcm)
            header = create_wav_header(
                self.sample_rate,
                data_size=len(cleaned) * 2,
            )
            body = bytearray(header)
            body.extend(cleaned.tobytes())
        meta = OrpheusStreamMeta(snac_tokens=self._last_snac_count)
        return bytes(body), meta

    async def synthesize_base64(
        self,
        text: str,
        *,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 1024,
    ) -> Tuple[str, OrpheusStreamMeta]:
        wav_bytes, meta = await self.synthesize_wav_bytes(
            text,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        )
        return base64.b64encode(wav_bytes).decode("ascii"), meta


__all__ = ["OrpheusVLLMStreamingEngine", "OrpheusStreamMeta", "SNAC_SAMPLE_RATE"]

