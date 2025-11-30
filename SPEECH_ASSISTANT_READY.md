# Speech Assistant - Ready! 🎉

## What's Working

✅ **Full speech-to-speech pipeline with Elise voice**
- Speak → ASR (FasterWhisper) → LLM (Llama 3.1-8B) → TTS (Orpheus/Elise) → Audio playback
- Web UI at `http://<server-ip>:5173`
- Real-time audio streaming from browser microphone
- Emotion-aware responses (<laugh>, <giggle>, <sigh>, etc.)

## Key Improvements Made

### 1. **Short Response Enforcement**
- **Problem**: LLM was generating multiple paragraphs instead of short conversational responses
- **Fix**: 
  - Reduced `max_tokens` from 320 → **50 tokens** (10-15 words)
  - Updated system prompt to be VERY aggressive about short responses
  - Fixed Llama 3.1 chat template (was using wrong format)

### 2. **Audio Length Optimization**
- **Problem**: Audio was too long / silent after first turn
- **Fix**:
  - Reduced `max_new_tokens` for SNAC generation: 896 → **512 tokens** (~2-3 seconds)
  - Added explicit TTS parameters in orchestrator

### 3. **UI Improvements**
- Added "Processing..." status indicator
- Console logging for debugging
- Better feedback on recording/transcription/response flow

## Current Configuration

### LLM Settings
```python
max_tokens: 50  # Force 10-15 word responses
temperature: 0.7
top_p: 0.9
```

### TTS Settings
```python
max_new_tokens: 512  # ~2-3 seconds of audio
temperature: 0.8
top_p: 0.95
```

### System Prompt
```
You are a helpful voice assistant. CRITICAL: Your responses will be spoken aloud, 
so keep them EXTREMELY SHORT (1-2 sentences MAXIMUM, 10-15 words ideal). 
You may optionally start with ONE emotion tag: <laugh>, <sigh>, <whisper>, <giggle>, or <neutral>. 
NEVER use [INST] or [/INST] tags. Be conversational and natural.
```

## Example Interaction

**User**: "Please have mercy on my dainty, frail body..."

**Assistant**: `<laugh> Oh, I'm just a voice assistant, I don't have a physical body to wrap you in.`
- **16 words** ✅
- **Emotion tag** ✅  
- **Natural and conversational** ✅
- **Audio playback working** ✅

## Running Services

All services are configured to run on specific ports:

| Service | Port | Status |
|---------|------|--------|
| ASR (FasterWhisper) | 8008 | ✅ Running (CPU) |
| TTS (Orpheus/Elise) | 8010 | ✅ Running (GPU) |
| Orchestrator | 8100 | ✅ Running |
| vLLM (Llama 3.1) | 9000 | ✅ Running (GPU) |
| Frontend (Vite) | 5173 | ✅ Running |

## Usage

1. **Open browser**: `http://<server-ip>:5173`
2. **Click "Hold to Talk"** and speak (2-5 seconds)
3. **Click "Stop"** when done
4. **Wait** for "Processing..." (30-60 seconds for ASR on CPU)
5. **Listen** to Elise's response!

## Important Notes

### Processing Times
- **ASR (CPU)**: 30-60 seconds for 3-5 second audio clips
- **LLM**: 2-5 seconds (fast on GPU)
- **TTS**: 5-10 seconds (Orpheus generation)
- **Total**: ~40-75 seconds per turn

### Context Length
- Orpheus/Elise was trained on **short utterances** (5-15 words)
- Keeping LLM responses SHORT (10-15 words) ensures:
  - ✅ High-quality audio generation
  - ✅ Natural prosody and emotion
  - ✅ Faster inference
  - ✅ Better conversation flow

### Emotion Tags
The fine-tuned Elise model supports these emotions:
- `<neutral>` - normal speech
- `<laugh>` - laughing/amused tone
- `<giggle>` - playful giggle
- `<sigh>` - exasperated/tired
- `<whisper>` - quiet/intimate
- `<gasp>` - surprised
- And 40+ more from the Elise dataset!

## Files Changed

### Configuration
- `speech_assistant/config.py` - Updated system prompt and defaults
- `speech_assistant/templates/concise_chat_template.jinja` - Fixed Llama 3.1 format

### Services
- `speech_assistant/server.py` - Reduced max_tokens, added TTS parameters
- `speech_assistant/services/orpheus_service.py` - Reduced default max_new_tokens

### Frontend
- `speech_assistant/web/src/App.tsx` - Added processing state and better logging
- `speech_assistant/web/src/hooks/useMicrophoneStream.ts` - Added debug logging

## Next Steps (Optional)

1. **Optimize ASR**: Move to GPU or use smaller Whisper model for faster transcription
2. **Streaming TTS**: Implement streaming SNAC generation for lower latency
3. **Voice Activity Detection**: Auto-detect when user stops speaking
4. **Multi-turn Context**: Currently keeps last 6 turns, could be tuned
5. **Docker/K8s**: Containerize for easy deployment

## Troubleshooting

### No audio output
- Check browser console for errors
- Verify audio file is being received (should see ~300-500KB base64 in network tab)
- Test TTS directly: `curl localhost:8010/synthesize -d '{"text": "hello", "emotion": "<neutral>"}'`

### LLM responses too long
- Reduce `max_tokens` further in `speech_assistant/server.py`
- Make system prompt even more aggressive

### Timeout errors
- Increase timeout in `speech_assistant/server.py` (currently 300s)
- Check ASR service is running on CPU with correct env vars

## Success Metrics

✅ End-to-end pipeline working  
✅ Short, natural responses (10-15 words)  
✅ Emotion tags working  
✅ Audio playback in browser  
✅ Multi-turn conversations supported  
✅ Elise voice quality preserved  

**The speech assistant is now ready for use!** 🎤→🤖→🔊

