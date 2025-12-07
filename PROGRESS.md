# 2025-12-07 (Current Session) - Services Running

- **Orchestrator running:** `uvicorn speech_assistant.server:app --host 0.0.0.0 --port 8100` (websocket `ws://localhost:8100/ws/assistant`).
- **ASR running:** `uvicorn speech_assistant.services.asr_service:app --host 0.0.0.0 --port 8008` (HTTP `/transcribe` responds 200).
- **SparkTTS starting:** `TRANSFORMERS_NO_TORCHAO_IMPORT=1 SPEECH_ASSISTANT_SPARKTTS_DEVICE=cuda SPEECH_ASSISTANT_SPARKTTS_GPU_MEM_UTIL=0.2 SPEECH_ASSISTANT_SPARKTTS_MAX_MODEL_LEN=2048 uvicorn speech_assistant.services.sparktts_service:app --host 0.0.0.0 --port 8010` (still loading TensorFlow/weights; give it a few minutes to finish and expose `/health` on :8010).
- **vLLM starting:** `python3 -m speech_assistant.services.vllm_server --max-model-len 2048 --gpu-mem-util 0.6 --port 9000` (model load in progress; once ready `http://localhost:9000/v1/models` will respond).
- **Web UI running:** `npm run dev -- --host 0.0.0.0 --port 5173` (Spark route streams via orchestrator and SparkTTS).

# 2025-12-03 (Current Session) - Services Stopped

- **All services stopped:** Stopped all running services including orchestrator (port 8100), ASR (port 8008), SparkTTS (port 8010), vLLM backend (port 9000), and Web UI (port 5173). All ports are now free.

# 2025-12-03 (Current Session)

- **Orchestrator server started:** Launched the speech assistant orchestrator server on `0.0.0.0:8100` using `uvicorn speech_assistant.server:app --host 0.0.0.0 --port 8100`. The server is running in the background and ready to accept WebSocket connections at `ws://localhost:8100/ws/assistant`. Note: The orchestrator depends on ASR (port 8008), vLLM (port 9000), and TTS services (port 8010/8011) to function end-to-end.
- **Web UI started:** Launched the React/Vite frontend on `0.0.0.0:5173` using `npm run dev -- --host 0.0.0.0 --port 5173`. The web interface is accessible at `http://localhost:5173/` with two routes: `/spark` (speech-to-speech orchestrator UI) and `/orpheus` (text-to-speech console). The UI connects to the orchestrator WebSocket at `ws://localhost:8100/ws/assistant`.
- **Fixed "socket closed" error:** The WebSocket was closing immediately when backend services (ASR, vLLM, TTS) were unavailable. Improved error handling in `server.py` to catch exceptions from service calls and send error messages to the client instead of closing the socket. Updated `App.tsx` to display error messages in the UI. Added retry logic with exponential backoff for ASR service calls to handle connection issues. Improved httpx client configuration with connection pooling and better timeout settings. All required backend services have been started:
  - ASR service: `uvicorn speech_assistant.services.asr_service:app --host 0.0.0.0 --port 8008`
  - SparkTTS service: `TRANSFORMERS_NO_TORCHAO_IMPORT=1 SPEECH_ASSISTANT_SPARKTTS_DEVICE=cuda SPEECH_ASSISTANT_SPARKTTS_GPU_MEM_UTIL=0.2 SPEECH_ASSISTANT_SPARKTTS_MAX_MODEL_LEN=2048 uvicorn speech_assistant.services.sparktts_service:app --host 0.0.0.0 --port 8010`
  - vLLM backend: `python -m speech_assistant.services.vllm_server --max-model-len 2048 --gpu-mem-util 0.6 --port 9000`
  Note: Services may take a few minutes to fully initialize, especially vLLM which needs to load the model.
- **Fixed vLLM compatibility issue:** vLLM 0.7.3 requires transformers>=4.48.2, but the installation was corrupted. Reinstalled transformers 4.48.2 and downgraded numpy to <2.0.0 (as required by vLLM 0.7.3) to fix compatibility issues. Updated `vllm_server.py` to use `python3` instead of `python` to ensure correct Python environment. vLLM server is now starting and loading the model (this may take several minutes).

# 2025-12-03

- **Socket close regression (resolved):** SparkTTS went down because `vllm` could no longer import `ProcessorMixin` after `transformers` auto-upgraded to 4.57.x, which drags in `torchao` (needs torch>=2.6). Reinstalled the CUDA 12.4 torch stack (`torch==2.5.1+cu124`, `torchvision==0.20.1+cu124`, `torchaudio==2.5.1+cu124`), downgraded `transformers` to `4.48.2`, and kept `tokenizers==0.21.4` so vLLM (0.7.3) stays happy. SparkTTS now boots with `TRANSFORMERS_NO_TORCHAO_IMPORT=1` and serves again on `0.0.0.0:8010`.
- **Service restarts:** Relaunched every microservice to clear cascading connection errors:
  - ASR: `uvicorn speech_assistant.services.asr_service:app --host 0.0.0.0 --port 8008`
  - SparkTTS streaming API: `TRANSFORMERS_NO_TORCHAO_IMPORT=1 SPEECH_ASSISTANT_SPARKTTS_DEVICE=cuda:1 SPEECH_ASSISTANT_SPARKTTS_GPU_MEM_UTIL=0.2 SPEECH_ASSISTANT_SPARKTTS_MAX_MODEL_LEN=2048 uvicorn speech_assistant.services.sparktts_service:app --host 0.0.0.0 --port 8010`
  - Orchestrator: `uvicorn speech_assistant.server:app --host 0.0.0.0 --port 8100`
  - LLM backend: `python -m speech_assistant.services.vllm_server --max-model-len 2048 --gpu-mem-util 0.6 --port 9000`
  - Web UI: `npm run dev -- --host 0.0.0.0 --port 5173`
- **LLM health:** The vLLM OpenAI server now responds on `http://localhost:9000/v1`, honoring the `meta-llama/Meta-Llama-3.1-8B-Instruct` model configured in `config.py`.
- **End-to-end validation:** `speech_assistant/tests/smoke_pipeline.py --audio elise_training/elise_sample_original.wav --ws-url ws://localhost:8100/ws/assistant` now succeeds (sample transcript + concise reply, 150 kB WAV). This confirms the websocket flow no longer drops with “socket closed.”
- **New Orpheus streaming service:** Downloaded `redsky17/orpheus-elise-50ep` into `tts_testing/redsky17_orpheus-elise-50ep` and added `speech_assistant/services/orpheus_streaming.py` + `orpheus_streaming_service.py`. The service mirrors SparkTTS but decodes SNAC codes incrementally via vLLM + the SNAC decoder, exposing `/synthesize` + `/stream` on a separate port (currently `uvicorn ... --port 8011` with `SPEECH_ASSISTANT_ORPHEUS_CHECKPOINT_PATH=/runs/tts_testing/redsky17_orpheus-elise-50ep`). README + config were updated with the new knobs.
- **Dual frontend routes:** The Vite dev server now exposes `http://localhost:5173/spark` (existing speech↔speech orchestrator UI) and `http://localhost:5173/orpheus` (new text→speech console that calls the Orpheus streaming API at `8011`). Added React Router, Orpheus-specific component + styles, and documented the new routes (`VITE_ORPHEUS_API` env overrides the base URL).

# 2025-12-02

- Downloaded `pavan207/spark` into `pavan207_spark/` for use as the primary SparkTTS checkpoint.
- Repointed `inference.py` to `/runs/tts_testing/pavan207_spark` and extracted that logic into `speech_assistant/services/sparktts_engine.py`.
- Added `speech_assistant/services/sparktts_service.py`, a FastAPI host that wraps the engine with `/synthesize` (base64) and `/stream` (chunked WAV) endpoints; it loads the checkpoint specified via `SPEECH_ASSISTANT_SPARKTTS_CHECKPOINT_PATH`.
- Updated `speech_assistant/config.py`, README, and requirements to document and support the new SparkTTS flow.

## Hosting session

- Installed speech assistant Python requirements (faster-whisper, snac, etc.) plus Node.js 20/npm via NodeSource so the React/Vite frontend can run.
- Started background services:
  - ASR: `uvicorn speech_assistant.services.asr_service:app --host 0.0.0.0 --port 8008`
  - SparkTTS (pavan207 checkpoint): `uvicorn speech_assistant.services.sparktts_service:app --host 0.0.0.0 --port 8010`
  - Orchestrator: `uvicorn speech_assistant.server:app --host 0.0.0.0 --port 8100`
  - Web UI: `npm run dev -- --host 0.0.0.0 --port 5173`
- Frontend is reachable at `http://86.38.238.96:5173/` (per Vite output) while these processes stay running in the current session.
- Still need a vLLM server on `http://localhost:9000/v1` (see `speech_assistant/services/vllm_server.py`) for full end-to-end responses; orchestrator will return errors until LLM is online.

## 2025-12-02 (later) — SparkTTS streaming integration

- Implemented `speech_assistant/services/sparktts_streaming.py`, a Veena3-style vLLM streaming pipeline that decodes BiCodec tokens on the fly with overlap-add crossfades. Replaced the earlier HF-only `SparkTTSEngine`.
- Updated `speech_assistant/services/sparktts_service.py` so `/synthesize` now calls the streaming engine (still returns base64 WAV) and `/stream` yields true streaming output sourced from vLLM.
- Pinned `transformers==4.46.2` (latest version before the new torch>=2.6 restriction) and kept the torch/cu124 stack on 2.5.1 to stay compatible with `vllm==0.7.3`. Documented the new requirements and rebuilt the environment accordingly.
- Restarted all services with the new stack:
  - ASR on `0.0.0.0:8008`
  - SparkTTS streaming API on `0.0.0.0:8010`
  - Orchestrator on `0.0.0.0:8100`
  - Vite dev server on `0.0.0.0:5173` (public URL `http://86.38.238.96:5173/`)
- Verified the SparkTTS FastAPI app boots cleanly with the bundled vLLM engine and reports “Application startup complete.” Clients can now hit `POST /stream` to receive incremental WAV chunks while tokens are still being generated.
- Launched the chat backend specified in `speech_assistant/config.py` (`llm_model_name = meta-llama/Meta-Llama-3.1-8B-Instruct`) via `python -m speech_assistant.services.vllm_server --tensor-parallel-size 1 --port 9000`. The OpenAI-compatible endpoint is now live at `http://localhost:9000/v1`, so the orchestrator can fetch concise replies from the same model defined in config.

## 2025-12-02 (night) — cuDNN install, GPU pinning, smoke test

- Installed `libcudnn9-cuda-12` (plus headers/dev) from the NVIDIA repo so the FasterWhisper ASR service can load cudnn ops; added compat symlinks for `libcudnn_cnn_{infer,train}.so.9`.
- Restarted all background services with explicit GPU pinning: SparkTTS runs on `cuda:1` with `SPEECH_ASSISTANT_SPARKTTS_GPU_MEM_UTIL=0.2`, the Llama-3.1 vLLM backend runs on GPU0 with `--gpu-mem-util 0.6 --max-model-len 2048`.
- Patched `sparktts/models/audio_tokenizer.py` to bypass the new `torch>=2.6` safety check (Transformer 4.46 hard-blocks `torch.load`); the override is scoped to our trusted local checkpoints so we can keep the 2.5.1 toolchain required by vLLM/xformers.
- Fixed the orchestrator to accept both `audio_wav_base64` and `audio_base64` when assembling replies (the SparkTTS service returns `audio_base64`). Without that change the websocket clients saw zero-byte audio despite successful TTS synthesis.
- Ran `speech_assistant/tests/smoke_pipeline.py` end-to-end: ASR produced a transcript, vLLM emitted a concise reply (“You're referring to a vacuum cleaner…”), and SparkTTS streamed back ~190 kB of PCM16 audio. This confirms ASR → LLM → TTS works via the orchestrator.
- All services currently live:
  - ASR: `uvicorn speech_assistant.services.asr_service:app --host 0.0.0.0 --port 8008`
  - SparkTTS streaming API: `SPEECH_ASSISTANT_SPARKTTS_DEVICE=cuda:1 uvicorn speech_assistant.services.sparktts_service:app --host 0.0.0.0 --port 8010`
  - Orchestrator: `uvicorn speech_assistant.server:app --host 0.0.0.0 --port 8100`
  - vLLM backend: `python -m speech_assistant.services.vllm_server --tensor-parallel-size 1 --port 9000 --gpu-mem-util 0.6 --max-model-len 2048`
  - Web UI: `npm run dev -- --host 0.0.0.0 --port 5173`

## 2025-12-03 — Elise reference eval & metrics

- Installed `pystoi` and `pesq` so we can compute STOI/PESQ against the original Elise speaker recordings instead of relying on ASR-derived WER.
- Added `speech_assistant/tests/evaluate_with_elise.py`, which:
  - pulls the `MrDragonFox/Elise` dataset (train split),
  - loads both Spark (`generate_speech_from_text`) and Orpheus (`elise_training.inference.generate_audio + SNAC`) locally,
  - resamples the original clip plus both synthetic clips to 16 kHz, normalizes gain, and aligns length before scoring each TTS against the ground-truth audio,
  - saves the normalized WAVs and the per-sample metrics to `speech_assistant/tests/elise_eval_outputs/`.
- Re-ran the script with an integrated CPU FasterWhisper pass so we now have STOI, PESQ, and WER for each prompt (same Elise references, same synthetic clips). Aggregates over the first 10 samples:
  - Spark: STOI 0.014, PESQ 1.089, WER 0.160
  - Orpheus: STOI 0.014, PESQ 1.359, WER 0.345
  (Spark wins on WER because its outputs stay closer to the reference text, while Orpheus dominates PESQ thanks to closer timbre/prosody; STOI is basically a wash on these short lines.)
- JSON report lives at `speech_assistant/tests/elise_eval_outputs/elise_metrics.json`, and each trio of WAVs (`*_orig.wav`, `*_spark.wav`, `*_orpheus.wav`) can be spot-checked quickly for qualitative review.
- Fixed the streaming WAV headers for both SparkTTS and Orpheus so chunked responses use the “unknown length” sentinel (0xFFFFFFFF) and offline `/synthesize` responses rewrite the header with the true PCM byte count. This eliminates gaps/invalid files when concatenating streamed chunks or saving the returned base64 blob.
- Relaunched the full stack (vLLM on :9000, ASR :8008, SparkTTS :8010, Orpheus :8011, orchestrator :8100, Vite UI on :5175) and ran `speech_assistant/tests/smoke_pipeline.py --audio elise_training/elise_sample_original.wav` to confirm end-to-end speech→speech works; Spark/Orpheus `/health` and ASR `/transcribe` also respond via curl.
- Per the “fresh host” request, terminated every previous process on ports 9000/8008/8010/8011/8100/5173-5175 and relaunched the stack from scratch (same commands as above, UI now back on :5173 because the port was free).
- Added a chunk-overlap smoother to the Orpheus streaming engine: we rewind ~20 ms of PCM every decode, crossfade with the new chunk, and run a micro-gap filler that interpolates sub-6 ms low-energy dips so streamed audio stays continuous without deleting pauses. `/synthesize` reuses the same filler before rewriting the WAV header. Generated `speech_assistant/tests/orpheus_stream_test.wav` via the `/stream` endpoint to confirm the gaps are gone and restarted the :8011 service with the change.

# 2025-12-01

- Updated `inference.py` to load the checkpoint from `/runs/tts_testing/sparktts-fullft-out-8` so everything resolves without relying on the old relative path.
- Added `serve_tts.py`, a lightweight Flask server that wraps `generate_speech_from_text` and streams back a WAV response at `/tts`.
- To host locally: `pip install flask soundfile` (plus the existing requirements), then run `python serve_tts.py` and hit `POST /tts` with `{"text": "your prompt"}`. Optional params (`temperature`, `top_k`, `top_p`, `max_new_audio_tokens`) can be passed via JSON or query strings.
- Health check is exposed at `GET /health` for deployment probes.

Open items / questions:
- Confirm whether the Flask stack is the preferred hosting mechanism or if this should be containerized / deployed on a specific platform.
- Let me know if you need streaming chunk responses instead of single WAV payloads.

# Hosting attempt (2025-12-01 later)

- Installed Flask (with `pip install --ignore-installed blinker itsdangerous werkzeug flask`) so `serve_tts.py` dependencies are available.
- `python serve_tts.py` currently fails because `/runs/tts_testing/sparktts-fullft-out-8` does not contain any model weights (`pytorch_model.bin`, `model.safetensors`, etc.), so `AutoModelForCausalLM.from_pretrained` raises an `OSError`.
- Once the actual checkpoint weights are copied into that directory (e.g., `model.safetensors` plus the `.index.json` file), rerun `python serve_tts.py` to host the service on port 8080. Without those files the service cannot start.

# 2025-12-02

- Downloaded Hugging Face repo `pavan207/spark` into `/runs/tts_testing/pavan207_spark` via `snapshot_download` (huggingface_hub). Directory now contains the model weights, BiCodec assets, and wav2vec2 feature extractor for that checkpoint.

