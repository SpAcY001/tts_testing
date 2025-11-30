# Orpheus Speech Assistant - Complete Pipeline

A full speech-to-speech conversational AI system using:
- **ASR**: FasterWhisper (Whisper large-v3)
- **LLM**: Llama 3.1-8B-Instruct (via vLLM)
- **TTS**: Fine-tuned Orpheus model with Elise voice dataset
- **Frontend**: React/Vite web UI with real-time audio streaming

---

## 🎯 Quick Start

### Prerequisites
- **GPU**: NVIDIA GPU with 24GB+ VRAM (tested on H200)
- **OS**: Linux (Ubuntu 20.04+ recommended)
- **Python**: 3.10+
- **CUDA**: 12.1+
- **Node.js**: 18+ and npm

### 1. Clone Repository
```bash
git clone <your-repo-url>
cd Orpheus-TTS
```

### 2. Install Python Dependencies
```bash
pip install -r speech_assistant/requirements.txt
pip install -r elise_training/requirements.txt
```

### 3. Install Frontend Dependencies
```bash
cd speech_assistant/web
npm install
cd ../..
```

### 4. Download/Prepare Models

#### Option A: Use Pre-trained Checkpoint
If you have the fine-tuned Elise checkpoint, place it at:
```
elise_training/checkpoints_elise_preprocessed/
```

#### Option B: Train from Scratch
```bash
# 1. Preprocess Elise dataset
cd elise_training
python3 preprocess_elise.py \
  --dataset_id Pendrokar/elise-8k-SNAC-24khz \
  --output_dir elise_preprocessed_full

# 2. Train (50 epochs recommended)
python3 train_preprocessed.py \
  --config config_elise_preprocessed.yaml

# 3. Test inference
python3 inference.py \
  --model_path checkpoints_elise_preprocessed \
  --text "<laugh> Hello world!" \
  --output test.wav
```

### 5. Get Hugging Face Access

The system uses `meta-llama/Meta-Llama-3.1-8B-Instruct` which requires approval:

1. Visit: https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct
2. Request access (usually approved within hours)
3. Login with your token:
```bash
huggingface-cli login
```

---

## 🚀 Running the System

### Start All Services (5 terminals needed)

#### Terminal 1: ASR Service (FasterWhisper)
```bash
cd /path/to/Orpheus-TTS
SPEECH_ASSISTANT_ASR_DEVICE=cpu \
SPEECH_ASSISTANT_ASR_COMPUTE_TYPE=int8 \
python3 -m uvicorn speech_assistant.services.asr_service:app \
  --host 0.0.0.0 \
  --port 8008
```
**Note**: Uses CPU to free GPU for LLM and TTS. For faster ASR, use `SPEECH_ASSISTANT_ASR_DEVICE=cuda`.

#### Terminal 2: TTS Service (Orpheus)
```bash
cd /path/to/Orpheus-TTS
python3 -m uvicorn speech_assistant.services.orpheus_service:app \
  --host 0.0.0.0 \
  --port 8010
```

#### Terminal 3: LLM Service (vLLM)
```bash
cd /path/to/Orpheus-TTS
python3 -m speech_assistant.services.vllm_server \
  --tensor-parallel-size 1 \
  --port 9000
```
**For multi-GPU**: Set `--tensor-parallel-size` to number of GPUs.

#### Terminal 4: Orchestrator
```bash
cd /path/to/Orpheus-TTS
python3 -m uvicorn speech_assistant.server:app \
  --host 0.0.0.0 \
  --port 8100
```

#### Terminal 5: Frontend (Vite)
```bash
cd /path/to/Orpheus-TTS/speech_assistant/web
npm run dev -- --host
```

### Access the UI
Open browser: `http://<server-ip>:5173`

---

## 📋 Service Ports

| Service | Port | GPU/CPU | Purpose |
|---------|------|---------|---------|
| ASR (FasterWhisper) | 8008 | CPU | Speech-to-text |
| TTS (Orpheus) | 8010 | GPU | Text-to-speech |
| LLM (vLLM) | 9000 | GPU | Conversation |
| Orchestrator | 8100 | - | Pipeline coordinator |
| Frontend (Vite) | 5173 | - | Web UI |

---

## 🎤 Usage Guide

### Using the Web UI

1. **Click "Hold to Talk"** - Start recording
2. **Speak your message** (5-15 words works best)
3. **Click "Stop"** - Stop recording and process
4. **Wait for response** - Processing takes 30-60 seconds:
   - ASR: 30-50s (on CPU)
   - LLM: 2-5s (on GPU)
   - TTS: 5-10s (on GPU)
5. **Listen to Elise** - Audio plays automatically

### Tips for Best Results

✅ **DO**:
- Ask short questions (5-15 words)
- Speak clearly and naturally
- Wait for full response before next question

❌ **DON'T**:
- Don't ask very long questions (>20 words)
- Don't interrupt while processing
- Don't expect instant responses (system takes time)

---

## 🎭 Valid Emotion Tags

The Elise model supports **ONLY** these 10 emotion tags:

1. `<laugh>` - Laughing/amused tone
2. `<giggle>` - Playful giggle
3. `<sigh>` - Tired/exasperated
4. `<whisper>` - Quiet/intimate
5. `<excited>` - Energetic/enthusiastic
6. `<curious>` - Questioning/wondering
7. `<angry>` - Stern/frustrated
8. `<laugh_harder>` - Intense laughter
9. `<scream>` - Loud/startled
10. `<sing>` - Singing voice

**IMPORTANT**: Tags like `<smile>`, `<neutral>`, `<happy>`, `<sad>` are **INVALID** and will cause gibberish audio!

The LLM is configured to only use valid tags, but if you edit responses manually, stick to the list above.

---

## ⚙️ Configuration

### Environment Variables

Override defaults using `SPEECH_ASSISTANT_` prefix:

```bash
# ASR Settings
export SPEECH_ASSISTANT_ASR_DEVICE=cpu          # or 'cuda'
export SPEECH_ASSISTANT_ASR_COMPUTE_TYPE=int8   # or 'float16'
export SPEECH_ASSISTANT_ASR_MODEL_NAME=large-v3

# Paths
export SPEECH_ASSISTANT_ORPHEUS_CHECKPOINT_PATH=/path/to/checkpoint
export SPEECH_ASSISTANT_SNAC_REPO_ID=hubertsiuzdak/snac_24khz

# LLM
export SPEECH_ASSISTANT_LLM_MODEL_NAME=meta-llama/Meta-Llama-3.1-8B-Instruct
```

### Key Parameters (in code)

**LLM Response Length** (`speech_assistant/server.py`):
```python
max_tokens: 40  # Controls response length (10-15 words)
```

**TTS Generation** (`speech_assistant/server.py`):
```python
max_new_tokens: 700  # SNAC tokens (affects audio length)
temperature: 0.7     # Higher = more varied, lower = more stable
top_p: 0.9           # Nucleus sampling
```

**System Prompt** (`speech_assistant/config.py`):
```python
llm_system_prompt: str = Field(
    default=(
        "You are a friendly voice assistant. Keep responses brief (10-15 words max). "
        "You may OPTIONALLY start with ONE emotion tag from this list ONLY: "
        "<laugh>, <giggle>, <sigh>, <whisper>, <excited>, <curious>, <angry>. "
        "Do NOT use <smile>, <neutral>, <happy>, <sad> or any other tags - they don't work! "
        "If unsure, just skip the emotion tag. Be natural and conversational."
    )
)
```

---

## 🧪 Testing

### Test Individual Services

**ASR Service**:
```bash
curl -X POST http://localhost:8008/transcribe \
  -H "Content-Type: application/json" \
  -d '{"audio_base64": "..."}'
```

**TTS Service**:
```bash
curl -X POST http://localhost:8010/synthesize \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hello, how are you?",
    "emotion": "<laugh>",
    "max_new_tokens": 700,
    "temperature": 0.7,
    "top_p": 0.9
  }'
```

**LLM Service**:
```bash
curl -X POST http://localhost:9000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "speech-assistant-llama",
    "messages": [{"role": "user", "content": "Hi!"}],
    "max_tokens": 40
  }'
```

### End-to-End Pipeline Test

```bash
cd speech_assistant
python3 tests/smoke_pipeline.py \
  --ws ws://localhost:8100/ws/assistant \
  --audio ../elise_training/elise_sample_original.wav
```

### Test TTS with Different Emotions

```bash
cd elise_training
for emotion in laugh giggle sigh whisper excited; do
  python3 inference.py \
    --text "<${emotion}> Testing ${emotion} emotion!" \
    --output test_${emotion}.wav
done
```

---

## 📊 Training Data Info

The Elise model was trained on:
- **Dataset**: Pendrokar/elise-8k-SNAC-24khz
- **Samples**: 1,194 utterances
- **Avg length**: 15 words, 7.5 seconds
- **Range**: 3-25 words per utterance
- **Epochs**: 50 (recommended minimum)
- **Loss**: 4.26 → 3.45
- **Duration**: ~1.8 hours on H200

Example training samples:
- "Yeah, I love my good boy, and he's precious to me." (11 words)
- "I'm just so excited to be in your life!" (9 words)
- "Just before we sleep? No, no, no, no, no." (10 words)

---

## 🐛 Troubleshooting

### Audio is Gibberish or Silent

**Cause**: LLM generated invalid emotion tags (`<smile>`, `<neutral>`, etc.)

**Fix**: 
1. Check orchestrator logs for warnings about invalid tags
2. Verify system prompt lists ONLY valid emotions
3. Regenerate - LLM should now use valid tags only

### ASR Times Out

**Cause**: CPU-based ASR is slow (30-60s for short clips)

**Solutions**:
- Increase timeout in `speech_assistant/server.py` (currently 300s)
- Use GPU for ASR: `SPEECH_ASSISTANT_ASR_DEVICE=cuda`
- Use smaller Whisper model: `SPEECH_ASSISTANT_ASR_MODEL_NAME=medium`

### CUDA Out of Memory

**Cause**: vLLM + Orpheus both trying to use GPU

**Solutions**:
1. Run ASR on CPU (default)
2. Use smaller LLM model
3. Reduce `max_model_len` in vLLM server
4. Use multi-GPU setup with tensor parallelism

### Services Won't Start

**Check ports**:
```bash
lsof -i :8008  # ASR
lsof -i :8010  # TTS
lsof -i :8100  # Orchestrator
lsof -i :9000  # vLLM
lsof -i :5173  # Frontend
```

**Kill existing processes**:
```bash
pkill -f "uvicorn speech_assistant"
pkill -f "vllm.entrypoints"
pkill -f "npm run dev"
```

### Poor Audio Quality

1. Verify using original parameters: temp=0.7, top_p=0.9
2. Check response length (should be 10-15 words)
3. Test with validated samples:
   ```bash
   cd elise_training
   ls -lh *_50ep.wav  # These should sound good
   ```
4. If validated samples sound bad, retrain model

---

## 📁 Project Structure

```
Orpheus-TTS/
├── speech_assistant/           # Main application
│   ├── config.py              # Centralized configuration
│   ├── server.py              # Orchestrator (pipeline coordinator)
│   ├── services/
│   │   ├── asr_service.py     # FasterWhisper ASR
│   │   ├── orpheus_service.py # Orpheus TTS
│   │   └── vllm_server.py     # vLLM launcher
│   ├── templates/
│   │   └── concise_chat_template.jinja  # Llama 3.1 chat format
│   ├── tests/
│   │   └── smoke_pipeline.py  # End-to-end test
│   ├── web/                   # React frontend
│   │   ├── src/
│   │   │   ├── App.tsx        # Main UI component
│   │   │   ├── hooks/
│   │   │   │   └── useMicrophoneStream.ts  # Audio capture
│   │   │   └── styles.css
│   │   ├── index.html
│   │   ├── package.json
│   │   └── vite.config.ts
│   ├── requirements.txt
│   └── README.md
│
├── elise_training/            # Training pipeline
│   ├── config_elise_preprocessed.yaml  # Training config
│   ├── preprocess_elise.py   # Dataset preprocessing
│   ├── train_preprocessed.py # Training script
│   ├── inference.py          # Standalone TTS inference
│   ├── checkpoints_elise_preprocessed/  # Fine-tuned model
│   └── requirements.txt
│
├── ELISE_SUCCESS_FINAL.md    # Training validation report
├── EMOTION_TAGS_FIX.md       # Emotion tags documentation
├── SPEECH_ASSISTANT_FINAL_CONFIG.md  # Configuration guide
└── README.md                 # This file
```

---

## 🔧 Advanced Configuration

### Multi-GPU Training

```bash
torchrun --nproc_per_node=8 \
  elise_training/train_preprocessed.py \
  --config elise_training/config_elise_preprocessed.yaml
```

### Multi-GPU Inference (vLLM)

```bash
python3 -m speech_assistant.services.vllm_server \
  --tensor-parallel-size 4 \  # Use 4 GPUs
  --port 9000
```

### Custom Dataset Training

1. Prepare dataset in Hugging Face format with audio files
2. Modify `preprocess_elise.py` with your dataset ID
3. Update emotion tags in preprocessing if needed
4. Train with `train_preprocessed.py`

---

## 📖 Key Documents

- **`ELISE_SUCCESS_FINAL.md`**: Training validation and results
- **`EMOTION_TAGS_FIX.md`**: Valid emotion tags and tokenization
- **`SPEECH_ASSISTANT_FINAL_CONFIG.md`**: Detailed configuration guide
- **`speech_assistant/README.md`**: Service-specific documentation

---

## 🤝 Deployment Checklist

Before deploying on a new machine:

- [ ] Clone repository
- [ ] Install Python 3.10+
- [ ] Install CUDA 12.1+
- [ ] Install Python dependencies
- [ ] Install Node.js 18+ and npm
- [ ] Install frontend dependencies
- [ ] Login to Hugging Face (`huggingface-cli login`)
- [ ] Request Llama 3.1 access
- [ ] Download/copy trained checkpoint
- [ ] Test standalone TTS inference
- [ ] Start all 5 services
- [ ] Verify services with `curl` tests
- [ ] Test end-to-end pipeline
- [ ] Access UI and test conversation

---

## ⚡ Performance Notes

**Expected Latencies** (per turn):
- ASR (CPU): 30-60 seconds
- LLM (GPU): 2-5 seconds
- TTS (GPU): 5-10 seconds
- **Total**: ~40-75 seconds per response

**Resource Usage**:
- vLLM: ~16GB VRAM (Llama 3.1-8B)
- Orpheus: ~6GB VRAM
- FasterWhisper (CPU): ~2GB RAM
- Total GPU: ~22GB VRAM minimum

**Optimizations**:
- ASR on GPU → reduces latency to 5-10s
- Smaller Whisper model → faster but less accurate
- Batch processing → handle multiple users
- Streaming TTS → reduce perceived latency

---

## 📝 License & Credits

- **Orpheus TTS**: Based on Meta's Orpheus architecture
- **Elise Dataset**: Pendrokar/elise-8k-SNAC-24khz
- **Llama 3.1**: Meta AI (requires license agreement)
- **SNAC Codec**: hubertsiuzdak/snac_24khz
- **FasterWhisper**: OpenAI Whisper optimized

---

## 🆘 Support

If you encounter issues:

1. Check logs in all terminal windows
2. Verify all services are running (`ps aux | grep uvicorn`)
3. Test services individually with `curl`
4. Check GPU memory (`nvidia-smi`)
5. Review `EMOTION_TAGS_FIX.md` for audio issues
6. Check `SPEECH_ASSISTANT_FINAL_CONFIG.md` for parameters

---

## ✅ Success Indicators

You'll know the system is working when:

- ✅ All 5 services start without errors
- ✅ UI loads at `http://<ip>:5173`
- ✅ Recording shows "Listening" status
- ✅ ASR transcribes speech correctly
- ✅ LLM generates 10-15 word responses with valid emotion tags
- ✅ Audio plays back with Elise's voice
- ✅ Audio matches the text (not gibberish)
- ✅ Emotion is audible in the voice

**Test with these validated samples**:
```bash
cd elise_training
ls -lh laugh_50ep.wav giggle_50ep.wav sigh_50ep.wav
```
If these sound good, your setup is correct!

---

**🎉 You're all set! The system is fully functional and ready to deploy anywhere.**
