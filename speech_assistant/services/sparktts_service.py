from __future__ import annotations

import asyncio

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from speech_assistant.config import get_settings
from speech_assistant.services.sparktts_streaming import (
    SparkVLLMStreamingEngine,
)


settings = get_settings()
app = FastAPI(title="SparkTTS Inference API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_engine: SparkVLLMStreamingEngine | None = None


class SparkSynthesisRequest(BaseModel):
    text: str = Field(..., description="Plain text to synthesize.")
    temperature: float = Field(0.8, ge=0.0, le=2.0)
    top_k: int = Field(50, ge=1, le=200)
    top_p: float = Field(1.0, ge=0.1, le=1.0)
    max_new_audio_tokens: int = Field(2048, ge=32, le=4096)


class SparkSynthesisResponse(BaseModel):
    text: str
    audio_base64: str
    sample_rate: int
    semantic_tokens: int
    global_tokens: int


def _engine_instance() -> SparkVLLMStreamingEngine:
    if _engine is None:
        raise RuntimeError("SparkTTS streaming engine not initialized")
    return _engine


@app.on_event("startup")
async def _startup_event():
    loop = asyncio.get_event_loop()

    def _load():
        global _engine
        _engine = SparkVLLMStreamingEngine(
            model_dir=settings.sparktts_checkpoint_path,
            device=settings.sparktts_device,
            max_model_len=settings.sparktts_max_model_len,
            gpu_memory_utilization=settings.sparktts_gpu_mem_util,
        )

    await loop.run_in_executor(None, _load)


@app.get("/health")
async def health():
    engine = _engine_instance()
    return {
        "status": "ok",
        "model_path": str(engine.model_dir),
        "sample_rate": engine.sample_rate,
    }


@app.post("/synthesize", response_model=SparkSynthesisResponse)
async def synthesize(request: SparkSynthesisRequest):
    engine = _engine_instance()
    audio_b64, meta = await engine.synthesize_base64(
        text=request.text,
        temperature=request.temperature,
        top_k=request.top_k,
        top_p=request.top_p,
        max_new_tokens=request.max_new_audio_tokens,
    )

    return SparkSynthesisResponse(
        text=request.text,
        audio_base64=audio_b64,
        sample_rate=engine.sample_rate,
        semantic_tokens=meta.semantic_tokens,
        global_tokens=meta.global_tokens,
    )


@app.post("/stream")
async def stream(request: SparkSynthesisRequest):
    engine = _engine_instance()

    async def generator():
        async for chunk in engine.stream_wav(
            text=request.text,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            max_new_tokens=request.max_new_audio_tokens,
        ):
            yield chunk

    return StreamingResponse(generator(), media_type="audio/wav")


__all__ = ["app"]

