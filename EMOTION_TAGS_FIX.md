# Emotion Tags Fix - ROOT CAUSE FOUND! 🎯

## The Problem

You were getting **gibberish audio** because the LLM was generating **INVALID emotion tags** that the Elise model doesn't recognize!

### Invalid Tags Used:
- ❌ `<smile>` → tokenizes to **4 tokens**: `[27, 3647, 458, 29]`
- ❌ `<neutral>` → tokenizes to **3 tokens**: `[27, 60668, 29]`

When these multi-token sequences are fed to the model, it gets confused and generates nonsense SNAC codes → gibberish audio!

## Valid Elise Emotion Tags (ONLY 10)

The Elise dataset was trained with **exactly 10 emotion tags**:

1. ✅ `<angry>` (token ID: 156940)
2. ✅ `<curious>` (token ID: 156941)  
3. ✅ `<excited>` (token ID: 156942)
4. ✅ `<giggle>` (token ID: 156943)
5. ✅ `<laugh>` (token ID: 156944)
6. ✅ `<laugh_harder>` (token ID: 156945)
7. ✅ `<scream>` (token ID: 156946)
8. ✅ `<sigh>` (token ID: 156947)
9. ✅ `<sing>` (token ID: 156948)
10. ✅ `<whisper>` (token ID: 156949)

**These are the ONLY tags that tokenize to a single token!**

## Your Examples - Fixed

### Original (BROKEN):
```
USER: Hi there, how are you doing?
ASSISTANT: <smile> I'm doing great, thanks for asking! It's always nice to chat with someone.
```
❌ `<smile>` is invalid → gibberish audio

### Fixed:
```
USER: Hi there, how are you doing?
ASSISTANT: <giggle> I'm doing great, thanks for asking! It's always nice to chat with someone.
```
✅ `<giggle>` is valid → proper audio!

---

### Original (BROKEN):
```
USER: What's the capital of France?
ASSISTANT: <neutral> That would be Paris, of course!
```
❌ `<neutral>` is invalid → gibberish audio

### Fixed Option 1 (no emotion):
```
USER: What's the capital of France?
ASSISTANT: That would be Paris, of course!
```
✅ No emotion tag → model uses default prosody

### Fixed Option 2 (use valid tag):
```
USER: What's the capital of France?
ASSISTANT: <curious> That would be Paris, of course!
```
✅ `<curious>` is valid → proper audio with curious tone!

## The Fix

Update the LLM system prompt to ONLY use valid emotion tags:

```python
llm_system_prompt = (
    "You are a friendly voice assistant. Keep responses brief (10-15 words). "
    "You may optionally start with ONE of these emotion tags: "
    "<laugh>, <giggle>, <sigh>, <whisper>, <excited>, <curious>, <angry>, <laugh_harder>, <scream>, or <sing>. "
    "Do NOT use <smile>, <neutral>, <happy>, <sad>, or any other tags! "
    "Be conversational and expressive."
)
```

## Why This Happened

The LLM (Llama 3.1) doesn't "know" what emotion tags are valid for Elise. It was generating tags like `<smile>` and `<neutral>` which:
1. Sound reasonable to humans
2. But don't exist in the Elise tokenizer
3. Get tokenized as multiple wordpiece tokens
4. Confuse the TTS model → gibberish audio

## Testing Commands

```bash
# Test with valid emotion tag
cd /root/Orpheus-TTS/elise_training
python3 inference.py \
  --text "<giggle> I'm doing great, thanks for asking!" \
  --output test_giggle.wav

# Test without emotion tag (default prosody)
python3 inference.py \
  --text "That would be Paris, of course!" \
  --output test_no_emotion.wav

# Test with <laugh>
python3 inference.py \
  --text "<laugh> That's really funny!" \
  --output test_laugh.wav
```

## Updated Config Needed

1. **Update `speech_assistant/config.py`**:
   - Change system prompt to list ONLY valid tags
   - Remove references to `<neutral>`, `<smile>`, etc.

2. **Update `speech_assistant/server.py`**:
   - Update `_parse_emotion()` to validate tags
   - If invalid tag detected, either:
     - Remove it (use default prosody)
     - Replace with closest valid tag (<smile> → <giggle>, <neutral> → no tag)

## Validation

Run this to verify all emotion tags work:

```bash
cd /root/Orpheus-TTS
python3 << 'EOF'
import requests
import base64

tags = ["<laugh>", "<giggle>", "<sigh>", "<whisper>", "<excited>", 
        "<curious>", "<angry>", "<laugh_harder>", "<scream>", "<sing>"]

for tag in tags:
    resp = requests.post('http://localhost:8010/synthesize', json={
        'text': f'Testing {tag} emotion.',
        'emotion': tag,
        'max_new_tokens': 350,
        'temperature': 0.7,
        'top_p': 0.9
    })
    data = resp.json()
    print(f"{tag:15s} → {data['snac_tokens']} SNAC tokens")
EOF
```

## Summary

**Root Cause**: LLM generating invalid emotion tags (`<smile>`, `<neutral>`)  
**Result**: Multi-token sequences → model confusion → gibberish audio  
**Fix**: Constrain LLM to use ONLY the 10 valid Elise emotion tags  
**Status**: Problem identified, fix needed in system prompt

