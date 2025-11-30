# Speech Assistant Stack

This directory contains a speech-to-speech assistant prototype that chains the
Elise-finetuned Orpheus model with streaming ASR and a vLLM-hosted Llama 3.1
model. The stack is split into small services so each resource-intensive
component can scale independently.

## Components

| Service | Path | Description |
|---------|------|-------------|
| ASR | `speech_assistant/services/asr_service.py` | FasterWhisper-based transcription service with WebSocket + HTTP APIs. |
| vLLM launcher | `speech_assistant/services/vllm_server.py` | Helper script to start a vLLM OpenAI server for Llama 3.1 with a concise chat template. |
| Orpheus TTS | `speech_assistant/services/orpheus_service.py` | FastAPI wrapper around the fine-tuned Orpheus checkpoint that returns WAV audio (base64). |
| Orchestrator | `speech_assistant/server.py` | WebSocket gateway that routes audio through ASR → LLM → TTS and streams replies back to the UI. |
| Web UI | `speech_assistant/web/` | React/Vite frontend that captures microphone audio, opens a websocket to the orchestrator, and plays the synthesised replies. |
| Smoke Test | `speech_assistant/tests/smoke_pipeline.py` | CLI tool that replays a WAV file through the websocket to verify the full flow. |

## Python setup

```bash
cd /root/Orpheus-TTS
pip install -r speech_assistant/requirements.txt
```

### 1. Start the ASR microservice

```bash
uvicorn speech_assistant.services.asr_service:app --host 0.0.0.0 --port 8008
```

The WebSocket endpoint lives at `ws://localhost:8008/ws/transcribe`. Audio
chunks are base64-encoded PCM16 sampled at 16 kHz.

### 2. Launch vLLM for Llama 3.1

```bash
python -m speech_assistant.services.vllm_server \
  --tensor-parallel-size 1 \
  --port 9000
```

This command uses the chat template from
`speech_assistant/templates/concise_chat_template.jinja` and the concise system
prompt defined in `speech_assistant/config.py`.

### 3. Start the Orpheus inference API

```bash
uvicorn speech_assistant.services.orpheus_service:app --host 0.0.0.0 --port 8010
```

The `/synthesize` endpoint accepts a JSON payload

```json
{
  "text": "Tell me a joke about GPUs.",
  "emotion": "<laugh>"
}
```

and returns base64 WAV audio plus SNAC token counts.

### 4. Run the orchestrator

```bash
uvicorn speech_assistant.server:app --host 0.0.0.0 --port 8100
```

The primary websocket is available at `ws://localhost:8100/ws/assistant`. Each
connection should first send `{"event":"start"}` and then stream `chunk` events
with base64 audio payloads. For every completed utterance (`is_last=true`) the
server emits a `reply` object containing the transcript, LLM response, detected
emotion, and audio bytes from Orpheus.

### 5. Web UI

```bash
cd speech_assistant/web
npm install
npm run dev -- --host
```

Override the websocket endpoint with `VITE_ASSISTANT_WS` if the orchestrator is
running elsewhere:

```bash
VITE_ASSISTANT_WS=ws://my-host:8100/ws/assistant npm run dev
```

The UI streams microphone frames in real time, shows partial transcripts, and
replays the assistant’s WAV output without leaving the browser.

### 6. Smoke test

With all services live, run:

```bash
python speech_assistant/tests/smoke_pipeline.py \
  --audio elise_training/elise_sample_original.wav
```

The script uploads the Elise sample via websocket and prints the transcript,
LLM response, and size of the returned audio clip.

## Configuration

All tuning knobs live in `speech_assistant/config.py` and can be overridden via
environment variables with the `SPEECH_ASSISTANT_` prefix. Key options include:

- `SPEECH_ASSISTANT_ASR_MODEL_NAME`
- `SPEECH_ASSISTANT_VLLM_BASE_URL`
- `SPEECH_ASSISTANT_ORPHEUS_CHECKPOINT_PATH`
- `SPEECH_ASSISTANT_TTS_HTTP_URL`
- `SPEECH_ASSISTANT_LLM_SYSTEM_PROMPT`

## Containerisation (optional)

Each service is intentionally lightweight so it can be wrapped with Docker or
Kubernetes. A typical deployment would run ASR and TTS on GPU nodes, vLLM on
an H200 pod, and keep the orchestrator/web tier on CPU. Add your preferred
process manager (pm2/systemd) to keep the services alive in production.


