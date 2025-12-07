from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torchaudio
from datasets import load_dataset
from faster_whisper import WhisperModel
from pesq import pesq
from pystoi import stoi
import soundfile as sf
from jiwer import wer

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference import generate_speech_from_text, audio_tokenizer as spark_audio_tok
from elise_training.inference import generate_audio as orpheus_generate_audio
from transformers import AutoTokenizer, AutoModelForCausalLM
from snac import SNAC


NUM_SAMPLES = 10
TARGET_SR = 16000
OUTPUT_DIR = Path("speech_assistant/tests/elise_eval_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ORPHEUS_CKPT = "/runs/tts_testing/redsky17_orpheus-elise-50ep"
SNAC_REPO = "hubertsiuzdak/snac_24khz"
ASR_MODEL_NAME = "large-v3"


def to_tensor(audio_array) -> torch.Tensor:
    tensor = torch.tensor(audio_array, dtype=torch.float32)
    if tensor.ndim > 1:
        tensor = tensor.mean(dim=-1)
    return tensor.contiguous()


def resample_to_target(waveform: torch.Tensor, sr: int) -> torch.Tensor:
    if sr == TARGET_SR:
        return waveform
    resampled = torchaudio.functional.resample(
        waveform.unsqueeze(0), sr, TARGET_SR
    ).squeeze(0)
    return resampled


def normalize_wave(waveform: torch.Tensor) -> torch.Tensor:
    peak = waveform.abs().max().item()
    if peak == 0:
        return waveform
    return waveform / peak


def compute_intel_scores(
    reference: torch.Tensor, degraded: torch.Tensor
) -> Tuple[float, float | None]:
    ref_np = reference.numpy()
    deg_np = degraded.numpy()
    stoi_score = float(stoi(ref_np, deg_np, TARGET_SR, extended=True))
    try:
        pesq_score = float(pesq(TARGET_SR, ref_np, deg_np, "wb"))
    except Exception:
        pesq_score = None
    return stoi_score, pesq_score


def align_lengths(ref: torch.Tensor, deg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    min_len = min(ref.size(0), deg.size(0))
    if min_len == 0:
        return ref.new_empty(0), deg.new_empty(0)
    return ref[:min_len], deg[:min_len]


def load_asr_model() -> WhisperModel:
    # Run ASR on CPU to avoid additional GPU memory pressure; int8 quant keeps it fast enough.
    device = "cpu"
    compute_type = "int8"
    return WhisperModel(ASR_MODEL_NAME, device=device, compute_type=compute_type)


def transcribe_waveform(model: WhisperModel, waveform: torch.Tensor) -> str:
    audio = waveform.cpu().numpy().astype(np.float32)
    if audio.size == 0:
        return ""
    segments, _ = model.transcribe(
        audio,
        beam_size=1,
        vad_filter=True,
        language="en",
        temperature=0.0,
    )
    return " ".join(seg.text.strip() for seg in segments).strip()


def main():
    print("Loading Elise dataset ...")
    ds = load_dataset("MrDragonFox/Elise", split="train")
    subset = ds.select(range(NUM_SAMPLES))
    print(f"Evaluating first {len(subset)} samples")

    # Prepare Orpheus inference components (on GPU if available)
    if torch.cuda.is_available():
        if torch.cuda.device_count() > 1:
            orpheus_device = torch.device("cuda:1")
        else:
            orpheus_device = torch.device("cuda")
    else:
        orpheus_device = torch.device("cpu")
    print(f"Loading Orpheus model on {orpheus_device} ...")
    orpheus_tokenizer = AutoTokenizer.from_pretrained(
        ORPHEUS_CKPT,
        trust_remote_code=True,
    )
    orpheus_model = AutoModelForCausalLM.from_pretrained(
        ORPHEUS_CKPT,
        torch_dtype=torch.bfloat16 if orpheus_device.type == "cuda" else torch.float32,
        trust_remote_code=True,
    )
    orpheus_model.to(orpheus_device)
    orpheus_model.eval()

    snac_model = SNAC.from_pretrained(SNAC_REPO)
    snac_model = snac_model.to(orpheus_device)
    snac_model.eval()

    print("Loading ASR model for WER ...")
    asr_model = load_asr_model()

    results: List[dict] = []

    for idx, item in enumerate(subset):
        prompt_id = f"sample_{idx:03d}"
        text = item["text"]
        print(f"\n[{prompt_id}] text='{text[:60]}...'")

        orig_wave = to_tensor(item["audio"]["array"])
        orig_sr = int(item["audio"]["sampling_rate"])
        orig_wave = normalize_wave(resample_to_target(orig_wave, orig_sr))
        orig_path = OUTPUT_DIR / f"{prompt_id}_orig.wav"
        sf.write(orig_path, orig_wave.cpu().numpy(), TARGET_SR)

        # Spark generation
        spark_audio = generate_speech_from_text(text, max_new_audio_tokens=1200)
        if spark_audio is None or spark_audio.size == 0:
            print("  Spark generation failed; skipping sample.")
            continue
        spark_wave = to_tensor(spark_audio)
        spark_sr = int(spark_audio_tok.config.get("sample_rate", 16000))
        spark_wave = normalize_wave(resample_to_target(spark_wave, spark_sr))
        spark_path = OUTPUT_DIR / f"{prompt_id}_spark.wav"
        sf.write(spark_path, spark_wave.cpu().numpy(), TARGET_SR)

        # Orpheus generation
        raw_orph_path = OUTPUT_DIR / f"{prompt_id}_orpheus_raw.wav"
        orph_audio, snac_ids = orpheus_generate_audio(
            text=text,
            model=orpheus_model,
            tokenizer=orpheus_tokenizer,
            snac_model=snac_model,
            max_new_tokens=896,
            temperature=0.7,
            top_p=0.9,
            output_path=str(raw_orph_path),
        )
        if orph_audio is None or len(orph_audio) == 0:
            print("  Orpheus generation failed; skipping sample.")
            continue
        orph_wave = to_tensor(orph_audio)
        orph_wave = normalize_wave(resample_to_target(orph_wave, 24000))
        orph_path = OUTPUT_DIR / f"{prompt_id}_orpheus.wav"
        sf.write(orph_path, orph_wave.cpu().numpy(), TARGET_SR)

        ref_for_spark, spark_aligned = align_lengths(orig_wave, spark_wave)
        ref_for_orph, orph_aligned = align_lengths(orig_wave, orph_wave)
        if ref_for_spark.numel() == 0 or ref_for_orph.numel() == 0:
            print("  Skipping due to zero-length alignment.")
            continue
        spark_stoi, spark_pesq = compute_intel_scores(ref_for_spark, spark_aligned)
        orph_stoi, orph_pesq = compute_intel_scores(ref_for_orph, orph_aligned)

        spark_transcript = transcribe_waveform(asr_model, spark_wave)
        orph_transcript = transcribe_waveform(asr_model, orph_wave)
        ref_text = text.strip()
        spark_wer = wer([ref_text], [spark_transcript]) if spark_transcript else None
        orph_wer = wer([ref_text], [orph_transcript]) if orph_transcript else None

        print(
            f"  Spark -> STOI {spark_stoi:.3f}, PESQ {spark_pesq if spark_pesq is not None else 'n/a'}"
        )
        print(
            f"  Orpheus -> STOI {orph_stoi:.3f}, PESQ {orph_pesq if orph_pesq is not None else 'n/a'}"
        )
        spark_wer_str = f"{spark_wer:.3f}" if spark_wer is not None else "n/a"
        orph_wer_str = f"{orph_wer:.3f}" if orph_wer is not None else "n/a"
        print(f"  Spark -> WER {spark_wer_str}, transcript='{spark_transcript}'")
        print(f"  Orpheus -> WER {orph_wer_str}, transcript='{orph_transcript}'")

        results.append(
            {
                "id": prompt_id,
                "text": text,
                "spark_stoi": spark_stoi,
                "spark_pesq": spark_pesq,
                "spark_transcript": spark_transcript,
                "spark_wer": spark_wer,
                "orpheus_stoi": orph_stoi,
                "orpheus_pesq": orph_pesq,
                "orpheus_transcript": orph_transcript,
                "orpheus_wer": orph_wer,
                "snac_tokens": len(snac_ids),
                "orig_path": str(orig_path),
                "spark_path": str(spark_path),
                "orpheus_path": str(orph_path),
            }
        )

    if not results:
        print("No results collected.")
        return

    spark_stoi_avg = sum(r["spark_stoi"] for r in results) / len(results)
    orph_stoi_avg = sum(r["orpheus_stoi"] for r in results) / len(results)
    spark_pesq_scores = [r["spark_pesq"] for r in results if r["spark_pesq"] is not None]
    orph_pesq_scores = [r["orpheus_pesq"] for r in results if r["orpheus_pesq"] is not None]
    spark_pesq_avg = sum(spark_pesq_scores) / len(spark_pesq_scores) if spark_pesq_scores else None
    orph_pesq_avg = sum(orph_pesq_scores) / len(orph_pesq_scores) if orph_pesq_scores else None
    spark_wer_scores = [r["spark_wer"] for r in results if r["spark_wer"] is not None]
    orph_wer_scores = [r["orpheus_wer"] for r in results if r["orpheus_wer"] is not None]
    spark_wer_avg = sum(spark_wer_scores) / len(spark_wer_scores) if spark_wer_scores else None
    orph_wer_avg = sum(orph_wer_scores) / len(orph_wer_scores) if orph_wer_scores else None

    print("\n=== Aggregate metrics ===")
    print(f"Spark STOI avg: {spark_stoi_avg:.3f}")
    print(f"Orpheus STOI avg: {orph_stoi_avg:.3f}")
    if spark_pesq_avg is not None:
        print(f"Spark PESQ avg: {spark_pesq_avg:.3f}")
    if orph_pesq_avg is not None:
        print(f"Orpheus PESQ avg: {orph_pesq_avg:.3f}")
    if spark_wer_avg is not None:
        print(f"Spark WER avg: {spark_wer_avg:.3f}")
    if orph_wer_avg is not None:
        print(f"Orpheus WER avg: {orph_wer_avg:.3f}")

    report_path = OUTPUT_DIR / "elise_metrics.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nPer-sample metrics saved to {report_path}")


if __name__ == "__main__":
    main()

