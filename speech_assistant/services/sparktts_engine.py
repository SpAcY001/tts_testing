from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sparktts.models.audio_tokenizer import BiCodecTokenizer


class SparkTTSEngine:
    """Thin wrapper around the SparkTTS checkpoint for reusable inference."""

    _EMOTION_TOKENS = [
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

    def __init__(self, model_dir: str | Path, device: Optional[str] = None):
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"SparkTTS checkpoint not found: {self.model_dir}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_dir)
        self.audio_tokenizer = BiCodecTokenizer(str(self.model_dir), device=self.device)
        self._prepare_tokenizer()
        self.model.to(self.device)
        self.model.eval()
        self.sample_rate = int(self.audio_tokenizer.config.get("sample_rate", 16000))

    def _prepare_tokenizer(self):
        emotion_tokens = [f"<{token}>" for token in self._EMOTION_TOKENS]
        self.tokenizer.add_special_tokens({"additional_special_tokens": emotion_tokens})
        try:
            self.eos_token_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        except KeyError:
            self.eos_token_id = self.tokenizer.eos_token_id
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.eos_token_id
        self.model.resize_token_embeddings(len(self.tokenizer))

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

    def _extract_token_sequences(self, predicts_text: str):
        semantic_matches = re.findall(r"<\|bicodec_semantic_(\d+)\|>", predicts_text)
        if not semantic_matches:
            raise RuntimeError("No semantic tokens found in generated output")
        semantic_ids = torch.tensor([int(token) for token in semantic_matches]).long().unsqueeze(0)

        global_matches = re.findall(r"<\|bicodec_global_(\d+)\|>", predicts_text)
        if not global_matches:
            raise RuntimeError("No global tokens found in generated output")
        global_ids = torch.tensor([int(token) for token in global_matches]).long().unsqueeze(0)
        global_ids = global_ids.unsqueeze(0)

        return semantic_ids, global_ids

    def synthesize(
        self,
        text: str,
        *,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 1.0,
        max_new_audio_tokens: int = 2048,
    ) -> tuple[np.ndarray, int, int]:
        if not text.strip():
            raise ValueError("text must be non-empty")

        torch.compiler.reset()

        prompt = self._build_prompt(text.strip())
        model_inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)

        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=max_new_audio_tokens,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        trimmed = generated_ids[:, model_inputs.input_ids.shape[1] :]
        predicts_text = self.tokenizer.batch_decode(trimmed, skip_special_tokens=False)[0]

        semantic_ids, global_ids = self._extract_token_sequences(predicts_text)

        self.audio_tokenizer.device = self.device
        self.audio_tokenizer.model.to(self.device)
        if hasattr(self.audio_tokenizer, "feature_extractor"):
            self.audio_tokenizer.feature_extractor.to(self.device)

        waveform = self.audio_tokenizer.detokenize(
            global_ids.to(self.device).squeeze(0),
            semantic_ids.to(self.device),
        )
        return waveform.astype(np.float32), semantic_ids.shape[1], global_ids.shape[2]


__all__ = ["SparkTTSEngine"]

