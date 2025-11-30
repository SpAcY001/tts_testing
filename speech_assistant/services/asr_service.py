"""
Streaming ASR microservice built on FasterWhisper.

The service exposes both a WebSocket endpoint for low-latency transcription
and a fallback HTTP POST route for synchronous clips (useful for testing).
"""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel

from speech_assistant.config import get_settings


settings = get_settings()
app = FastAPI(title="Speech Assistant ASR Service", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model: Optional[WhisperModel] = None


def _load_model() -> WhisperModel:
    global _model
    if _model is None:
        _model = WhisperModel(
            settings.asr_model_name,
            device=settings.asr_device,
            compute_type=settings.asr_compute_type,
        )
    return _model


def _decode_audio(audio_bytes: bytes) -> np.ndarray:
    """
    Decode 16-bit PCM bytes into float32 numpy array normalized to [-1, 1].
    """
    if not audio_bytes:
        return np.array([], dtype=np.float32)
    pcm16 = np.frombuffer(audio_bytes, dtype=np.int16)
    return (pcm16.astype(np.float32) / 32768.0).copy()


async def _transcribe(audio_bytes: bytes) -> str:
    model = _load_model()
    audio = _decode_audio(audio_bytes)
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


@app.on_event("startup")
async def _startup_event():
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _load_model)


@app.post("/transcribe")
async def transcribe_clip(payload: dict):
    """
    Convenience HTTP endpoint accepting base64 PCM16 buffers.
    """
    try:
        audio_b64 = payload["audio_base64"]
    except KeyError as exc:
        return JSONResponse({"error": f"missing field: {exc}"}, status_code=422)

    audio_bytes = base64.b64decode(audio_b64)
    transcript = await _transcribe(audio_bytes)
    return {"text": transcript}


@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    """
    WebSocket protocol:
        -> {"event": "chunk", "audio_base64": "...", "is_last": false}
        -> {"event": "chunk", "audio_base64": "...", "is_last": true}
        <- {"event": "partial", "text": "..."}  (optional)
        <- {"event": "final", "text": "..."}
    """
    await websocket.accept()
    buffer = bytearray()
    try:
        while True:
            message = await websocket.receive_text()
            data = json.loads(message)
            event = data.get("event", "chunk")
            if event != "chunk":
                await websocket.send_json({"event": "error", "detail": "unknown event"})
                continue

            chunk = base64.b64decode(data["audio_base64"])
            buffer.extend(chunk)
            is_last = data.get("is_last", False)

            if data.get("request_partial"):
                transcript = await _transcribe(bytes(buffer))
                await websocket.send_json({"event": "partial", "text": transcript})

            if is_last:
                transcript = await _transcribe(bytes(buffer))
                await websocket.send_json({"event": "final", "text": transcript})
                buffer.clear()
    except WebSocketDisconnect:
        return
    except Exception as exc:  # pragma: no cover - defensive
        await websocket.close(code=1011, reason=str(exc))


__all__ = ["app"]


