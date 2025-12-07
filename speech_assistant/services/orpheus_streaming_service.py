from __future__ import annotations

import asyncio

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from speech_assistant.config import get_settings
from speech_assistant.services.orpheus_streaming import (
    OrpheusVLLMStreamingEngine,
    SNAC_SAMPLE_RATE,
)


settings = get_settings()
app = FastAPI(title="Orpheus Streaming TTS API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_engine: OrpheusVLLMStreamingEngine | None = None


class OrpheusSynthesisRequest(BaseModel):
    text: str = Field(..., description="Plain text to synthesize (emotion tags allowed).")
    emotion: str | None = Field(
        default=None,
        description="Optional Orpheus/Elise emotion tag such as <laugh>.",
    )
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, ge=0.1, le=1.0)
    max_new_tokens: int = Field(896, ge=64, le=2048)


class OrpheusSynthesisResponse(BaseModel):
    text: str
    emotion: str
    audio_base64: str
    sample_rate: int
    snac_tokens: int


def _engine_instance() -> OrpheusVLLMStreamingEngine:
    if _engine is None:
        raise RuntimeError("Orpheus streaming engine not initialized")
    return _engine


def _compose_prompt(text: str, emotion: str | None) -> str:
    prompt = text.strip()
    if emotion:
        emo = emotion.strip()
        if emo and not prompt.startswith("<"):
            return f"{emo} {prompt}"
    return prompt


@app.on_event("startup")
async def _startup_event():
    loop = asyncio.get_event_loop()

    def _load():
        global _engine
        _engine = OrpheusVLLMStreamingEngine(
            model_dir=settings.orpheus_checkpoint_path,
            snac_repo_id=settings.snac_repo_id,
            device=settings.orpheus_streaming_device,
            max_model_len=settings.orpheus_streaming_max_model_len,
            gpu_memory_utilization=settings.orpheus_streaming_gpu_mem_util,
        )

    await loop.run_in_executor(None, _load)


@app.get("/health")
async def health():
    engine = _engine_instance()
    return {
        "status": "ok",
        "model_path": str(engine.model_dir),
        "sample_rate": SNAC_SAMPLE_RATE,
    }


@app.post("/synthesize", response_model=OrpheusSynthesisResponse)
async def synthesize(request: OrpheusSynthesisRequest):
    engine = _engine_instance()
    prompt = _compose_prompt(request.text, request.emotion)
    audio_b64, meta = await engine.synthesize_base64(
        prompt,
        temperature=request.temperature,
        top_p=request.top_p,
        max_new_tokens=request.max_new_tokens,
    )
    return OrpheusSynthesisResponse(
        text=request.text,
        emotion=request.emotion or "<neutral>",
        audio_base64=audio_b64,
        sample_rate=engine.sample_rate,
        snac_tokens=meta.snac_tokens,
    )


@app.post("/stream")
async def stream(request: OrpheusSynthesisRequest):
    engine = _engine_instance()
    prompt = _compose_prompt(request.text, request.emotion)

    async def generator():
        async for chunk in engine.stream_wav(
            prompt,
            temperature=request.temperature,
            top_p=request.top_p,
            max_new_tokens=request.max_new_tokens,
        ):
            yield chunk

    return StreamingResponse(generator(), media_type="audio/wav")


__all__ = ["app"]

