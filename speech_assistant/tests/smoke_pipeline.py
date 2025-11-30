"""
WebSocket smoke test that exercises the full ASR → LLM → TTS pipeline.

Prerequisites:
    - ASR service running on localhost:8008
    - Orpheus service running on localhost:8010
    - vLLM server running on localhost:9000
    - Orchestrator running on localhost:8100

Usage:
    python speech_assistant/tests/smoke_pipeline.py \
        --audio elise_training/elise_sample_original.wav
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
from pathlib import Path

import websockets


def _load_audio_bytes(audio_path: Path) -> bytes:
    with audio_path.open("rb") as f:
        return f.read()


async def _send_audio(ws, audio: bytes, chunk_size: int = 64000):
    for i in range(0, len(audio), chunk_size):
        chunk = audio[i : i + chunk_size]
        payload = {
            "event": "chunk",
            "audio_base64": base64.b64encode(chunk).decode("ascii"),
            "is_last": i + chunk_size >= len(audio),
        }
        await ws.send(json.dumps(payload))


async def run_smoke(ws_url: str, audio_path: Path):
    audio = _load_audio_bytes(audio_path)
    async with websockets.connect(ws_url) as ws:
        await ws.send(json.dumps({"event": "start"}))
        await _send_audio(ws, audio)
        while True:
            message = json.loads(await ws.recv())
            if message.get("event") == "reply":
                print("Transcript:", message["transcript"])
                print("LLM Response:", message["llm_response"])
                print("Audio bytes:", len(base64.b64decode(message["audio_base64"] or "")))
                return


def main():
    parser = argparse.ArgumentParser(description="Speech assistant smoke test")
    parser.add_argument(
        "--ws-url",
        default="ws://localhost:8100/ws/assistant",
        help="Orchestrator websocket URL",
    )
    parser.add_argument(
        "--audio",
        type=Path,
        default=Path("elise_training/elise_sample_original.wav"),
        help="Path to a PCM16 WAV file to stream",
    )
    args = parser.parse_args()
    asyncio.run(run_smoke(args.ws_url, args.audio))


if __name__ == "__main__":
    main()


