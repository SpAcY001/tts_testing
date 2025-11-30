"""
FastAPI microservice that wraps the fine-tuned Orpheus model and emits WAV
audio from text + emotion prompts.
"""

from __future__ import annotations

import asyncio
import base64
import io
import tempfile
from typing import Optional

import soundfile as sf
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from snac import SNAC
from transformers import AutoModelForCausalLM, AutoTokenizer

from elise_training.inference import generate_audio, SNAC_SAMPLE_RATE
from speech_assistant.config import get_settings


settings = get_settings()
app = FastAPI(title="Orpheus Inference API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_tokenizer: Optional[AutoTokenizer] = None
_model: Optional[AutoModelForCausalLM] = None
_snac: Optional[SNAC] = None


def _load_components():
    global _tokenizer, _model, _snac
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(
            settings.orpheus_checkpoint_path,
            trust_remote_code=True,
        )
    if _model is None:
        _model = AutoModelForCausalLM.from_pretrained(
            settings.orpheus_checkpoint_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        _model.eval()
    if _snac is None:
        _snac = SNAC.from_pretrained(settings.snac_repo_id)
        device = next(_model.parameters()).device
        _snac = _snac.to(device)
        _snac.eval()


class SynthesisRequest(BaseModel):
    text: str = Field(..., description="Plain text to be spoken.")
    emotion: Optional[str] = Field(
        default=None, description="Optional Orpheus emotion tag (e.g., <laugh>)."
    )
    max_new_tokens: int = Field(
        default=512, ge=32, le=1536, description="Max SNAC tokens to generate."
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)


class SynthesisResponse(BaseModel):
    text: str
    emotion: str
    snac_tokens: int
    audio_wav_base64: Optional[str]


def _ensure_prompt(req: SynthesisRequest) -> str:
    if req.emotion and not req.text.strip().startswith("<"):
        return f"{req.emotion.strip()} {req.text.strip()}"
    return req.text.strip()


def _audio_to_base64(audio) -> str:
    buf = io.BytesIO()
    sf.write(buf, audio, SNAC_SAMPLE_RATE, format="WAV")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _generate_sync(req: SynthesisRequest) -> SynthesisResponse:
    _load_components()
    prompt = _ensure_prompt(req)

    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        audio, snac_ids = generate_audio(
            text=prompt,
            model=_model,
            tokenizer=_tokenizer,
            snac_model=_snac,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            output_path=tmp.name,
        )

    base64_audio = _audio_to_base64(audio) if audio is not None else None

    return SynthesisResponse(
        text=req.text,
        emotion=req.emotion or "<neutral>",
        snac_tokens=len(snac_ids),
        audio_wav_base64=base64_audio,
    )


@app.on_event("startup")
async def _startup_event():
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _load_components)


@app.post("/synthesize", response_model=SynthesisResponse)
async def synthesize(request: SynthesisRequest):
    loop = asyncio.get_event_loop()
    response = await loop.run_in_executor(None, _generate_sync, request)
    return response


__all__ = ["app"]


