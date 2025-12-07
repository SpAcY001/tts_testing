from __future__ import annotations

import base64
import io
import json
import pathlib
from dataclasses import dataclass, asdict
from typing import Dict, List

import requests
import soundfile as sf
import torch
import torchaudio
from jiwer import wer


PROMPTS = [
    {"id": "en_greeting", "text": "Hello there! How can I assist you today?"},
    {
        "id": "en_story",
        "text": "The quick brown fox jumped over the lazy dog before running into the forest.",
    },
    {
        "id": "hi_speech",
        "text": "नमस्ते मित्रों, आज हम नई आवाज़ प्रौद्योगिकी को परख रहे हैं।",
    },
    {
        "id": "emotion_excited",
        "text": "I am so excited to share this wonderful news with everyone!",
        "emotion": "<excited>",
    },
    {
        "id": "emotion_whisper",
        "text": "Keep your voice low, this is a secret mission.",
        "emotion": "<whisper>",
    },
]

ENGINES = {
    "spark": {
        "name": "SparkTTS",
        "url": "http://localhost:8010/synthesize",
    },
    "orpheus": {
        "name": "OrpheusStreaming",
        "url": "http://localhost:8011/synthesize",
    },
}

ASR_URL = "http://localhost:8008/transcribe"
ASR_SAMPLE_RATE = 16000
OUTPUT_DIR = pathlib.Path("speech_assistant/tests/tts_eval_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class EvalResult:
    prompt_id: str
    engine: str
    reference: str
    transcript: str
    wer: float
    token_count: int | None
    audio_path: str


def synthesize(engine_key: str, text: str, emotion: str | None = None) -> Dict:
    engine = ENGINES[engine_key]
    payload = {
        "text": text,
        "temperature": 0.7,
        "top_p": 0.9,
        "max_new_tokens": 900,
    }
    if emotion:
        payload["emotion"] = emotion
    resp = requests.post(engine["url"], json=payload, timeout=300)
    resp.raise_for_status()
    data = resp.json()
    audio_b64 = data.get("audio_base64") or data.get("audio_wav_base64")
    if not audio_b64:
        raise RuntimeError(f"{engine_key} returned no audio")
    audio_bytes = base64.b64decode(audio_b64)
    return {
        "audio_bytes": audio_bytes,
        "sample_rate": data.get("sample_rate", ASR_SAMPLE_RATE),
        "token_count": data.get("semantic_tokens")
        or data.get("global_tokens")
        or data.get("snac_tokens"),
    }


def resample_to_16k(audio_bytes: bytes, sample_rate: int) -> bytes:
    audio_np, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1)
    if audio_np.size == 0:
        raise ValueError("Empty audio decoded from TTS response.")
    waveform = torch.from_numpy(audio_np).unsqueeze(0)
    if sr != ASR_SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, ASR_SAMPLE_RATE)
    buf = io.BytesIO()
    sf.write(buf, waveform.squeeze(0).numpy(), ASR_SAMPLE_RATE, format="WAV")
    return buf.getvalue()


def asr_transcribe(audio_bytes: bytes) -> str:
    audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
    resp = requests.post(ASR_URL, json={"audio_base64": audio_b64}, timeout=300)
    resp.raise_for_status()
    return resp.json().get("text", "").strip()


def main():
    results: List[EvalResult] = []

    for prompt in PROMPTS:
        text = prompt["text"]
        emotion = prompt.get("emotion")
        prompt_id = prompt["id"]
        print(f"Evaluating prompt '{prompt_id}' ...")
        for engine_key in ENGINES:
            try:
                synth = synthesize(engine_key, text, emotion)
            except Exception as exc:
                print(f"  {engine_key}: synthesis failed -> {exc}")
                continue

            audio_path = (
                OUTPUT_DIR / f"{prompt_id}_{engine_key}.wav"
            ).as_posix()
            with open(audio_path, "wb") as f:
                f.write(synth["audio_bytes"])

            audio_for_asr = resample_to_16k(
                synth["audio_bytes"], synth["sample_rate"]
            )
            transcript = asr_transcribe(audio_for_asr)
            score = wer(text, transcript) if transcript else 1.0

            results.append(
                EvalResult(
                    prompt_id=prompt_id,
                    engine=ENGINES[engine_key]["name"],
                    reference=text,
                    transcript=transcript,
                    wer=score,
                    token_count=synth["token_count"],
                    audio_path=audio_path,
                )
            )
            print(
                f"  {engine_key}: WER={score:.3f}, tokens={synth['token_count']}, transcript='{transcript}'"
            )

    summary = {}
    for r in results:
        summary.setdefault(r.engine, []).append(r.wer)

    print("\n=== Aggregate WER ===")
    for engine, wers in summary.items():
        avg = sum(wers) / len(wers)
        print(f"{engine}: avg WER = {avg:.3f} over {len(wers)} prompts")

    report_path = OUTPUT_DIR / "metrics.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, ensure_ascii=False, indent=2)
    print(f"\nDetailed results saved to {report_path}")


if __name__ == "__main__":
    main()

