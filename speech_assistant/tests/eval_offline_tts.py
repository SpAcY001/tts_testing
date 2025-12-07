from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List

import requests
import soundfile as sf
import torch
import torchaudio
from jiwer import wer


PROMPTS = [
    {
        "id": "prompt1_en",
        "text": "Hello there! How can I assist you today?",
    },
    {
        "id": "prompt2_story",
        "text": "The quick brown fox jumped over the lazy dog before running into the forest.",
    },
    {
        "id": "prompt3_hi",
        "text": "नमस्ते मित्रों, आज हम नई आवाज़ प्रौद्योगिकी का परीक्षण कर रहे हैं।",
    },
    {
        "id": "prompt4_excited",
        "text": "<excited> I am thrilled to be part of this incredible demo!",
    },
    {
        "id": "prompt5_whisper",
        "text": "<whisper> Keep your voice low, the mission starts at midnight.",
    },
]

OUTPUT_DIR = Path("speech_assistant/tests/offline_eval")
ASR_URL = "http://localhost:8008/transcribe"
ASR_RATE = 16000


@dataclass
class Score:
    prompt_id: str
    engine: str
    reference: str
    transcript: str
    wer: float
    audio_path: str
    duration_sec: float


def resample_audio(path: Path, target_rate: int = ASR_RATE) -> bytes:
    audio_np, sample_rate = sf.read(path, dtype="float32")
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1)
    tensor = torch.from_numpy(audio_np).unsqueeze(0)
    if sample_rate != target_rate:
        tensor = torchaudio.functional.resample(tensor, sample_rate, target_rate)
    buf = io.BytesIO()
    sf.write(buf, tensor.squeeze(0).numpy(), target_rate, format="WAV")
    return buf.getvalue(), float(len(tensor.squeeze(0)) / target_rate)


def asr_text(wav_bytes: bytes) -> str:
    payload = {"audio_base64": base64.b64encode(wav_bytes).decode("ascii")}
    resp = requests.post(ASR_URL, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json().get("text", "").strip()


def main():
    missing = []
    for prompt in PROMPTS:
        pid = prompt["id"]
        for engine in ("spark", "orpheus"):
            candidate = OUTPUT_DIR / f"{pid}_{engine}.wav"
            if not candidate.exists():
                missing.append(candidate)
    if missing:
        print("Missing audio files:", *missing, sep="\n- ")
        return

    results: List[Score] = []
    for prompt in PROMPTS:
        pid = prompt["id"]
        ref_text = prompt["text"]
        for engine in ("spark", "orpheus"):
            wav_path = OUTPUT_DIR / f"{pid}_{engine}.wav"
            wav_bytes, duration_sec = resample_audio(wav_path)
            transcript = asr_text(wav_bytes)
            score = wer(ref_text, transcript) if transcript else 1.0
            print(
                f"[{engine}] {pid}: WER={score:.3f}, transcript='{transcript}'"
            )
            results.append(
                Score(
                    prompt_id=pid,
                    engine=engine,
                    reference=ref_text,
                    transcript=transcript,
                    wer=score,
                    audio_path=str(wav_path),
                    duration_sec=duration_sec,
                )
            )

    summary: Dict[str, List[float]] = {}
    for r in results:
        summary.setdefault(r.engine, []).append(r.wer)

    print("\n=== Average WER ===")
    for engine, wers in summary.items():
        avg = sum(wers) / len(wers)
        print(f"{engine}: {avg:.3f} over {len(wers)} prompts")

    report_path = OUTPUT_DIR / "wer_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, ensure_ascii=False, indent=2)
    print(f"\nDetailed report written to {report_path}")


if __name__ == "__main__":
    main()









