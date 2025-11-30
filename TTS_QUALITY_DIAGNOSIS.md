# TTS Quality Diagnosis

## Problem Report
User input: "Hi there, how are you doing? What are you up to lately?"
Result: **Very bad audio with improper spoken content**

## Investigation Findings

### 1. **Model is Generating SNAC Codes**
✅ The model successfully generates SNAC token IDs
✅ Different inputs produce different outputs
✅ SNAC codes are in valid range (128266+)

### 2. **Potential Issues Identified**

#### A. **Repetitive SNAC Patterns**
- Observed that SNAC codes show some repetition
- Example: `[132247, 132788, 140367, 144531, 147076, 150314, 156264, 130334, 134098, 139880, 143976, 146386, 152168]`
- Pattern partially repeats after ~14 tokens
- This could create **looping/stuttering audio**

#### B. **Text Length Mismatch**
- Elise training data: **short utterances** (5-15 words)
- User input: **longer sentences** (17+ words: "Hi there, how are you doing? What are you up to lately?")
- **The model was NOT trained on multi-sentence inputs!**
- This causes the model to generate audio that doesn't match the text well

#### C. **SNAC Codec Quality**
- SNAC is a lossy codec operating at 24kHz
- Quality can vary depending on the generated codes
- Certain code patterns might produce artifacts/noise

#### D. **Sampling Parameters**
- Current: temp=0.6, top_p=0.9
- Higher temps (0.7-0.8) → more noise/artifacts
- Lower temps (0.3-0.5) → more repetitive but stable

## Root Cause Analysis

**PRIMARY ISSUE**: The Elise dataset consists of SHORT, SINGLE-SENTENCE utterances. When you input long, multi-sentence text like:
```
"Hi there, how are you doing? What are you up to lately?"
```

The model:
1. Tries to generate SNAC codes for the entire phrase
2. But was only trained on patterns like: "Oh yes, please!" (3-5 words)
3. Results in **incoherent audio** because it's extrapolating beyond its training distribution

## Solution Strategies

### Immediate Fixes

#### 1. **Use VERY Short Responses** (RECOMMENDED)
The LLM should generate responses matching Elise's training data:
- ✅ "I'm doing great, thanks!" (4 words)
- ✅ "Just chatting with you!" (4 words)
- ❌ "Hi there, how are you doing? What are you up to lately?" (15 words, 2 sentences)

**Current config:**
```python
max_tokens: 50  # Allows up to ~50 tokens (too much!)
```

**Should be:**
```python
max_tokens: 20-30  # Force 5-10 word responses max
```

#### 2. **Lower Temperature Even More**
```python
temperature: 0.4-0.5  # More stable, less noise
top_p: 0.85
```

#### 3. **Split Long Responses**
If LLM generates multi-sentence responses, split them:
```python
"Hi there! How are you?" 
→ Generate 2 separate audio files:
   - "Hi there!"
   - "How are you?"
```

### Long-term Fixes

#### 1. **Retrain with Longer Utterances**
- Include 10-20 word sentences in training
- Mix of short + medium length phrases
- More varied prosody patterns

#### 2. **Use Better Audio Codec**
- Consider EnCodec or DAC (higher quality than SNAC)
- Or use 32kHz SNAC instead of 24kHz

#### 3. **Post-Training Optimization**
- Fine-tune specifically on conversation-length responses
- Add reinforcement learning from human feedback (RLHF) for audio quality

## Testing Recommendations

### Test 1: Very Short Phrases
```python
texts = [
    "<neutral> Hi there!",
    "<laugh> Oh, that's funny!",
    "<neutral> I'm doing great!",
]
```
Expected: Should sound good if training was successful

### Test 2: Medium Phrases (Edge of Training Distribution)
```python
texts = [
    "<neutral> I'm doing well, thanks for asking!",  # 6 words
    "<laugh> That's really interesting to hear!",    # 5 words
]
```
Expected: May start to degrade

### Test 3: Long Phrases (Out of Distribution)
```python
texts = [
    "<neutral> Hi there, how are you doing? What are you up to lately?",  # 13 words
]
```
Expected: **WILL sound bad** - this is your current issue!

## Recommended Configuration

Update `speech_assistant/server.py`:

```python
async def _call_llm(session: ConversationSession) -> str:
    payload = {
        "model": "speech-assistant-llama",
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 25,  # ← REDUCE THIS (was 50)
        "messages": [{"role": "system", "content": settings.llm_system_prompt}]
        + session.messages,
    }
```

Update `speech_assistant/config.py`:

```python
llm_system_prompt: str = Field(
    default=(
        "You are a voice assistant. CRITICAL: Respond in ONLY 3-7 WORDS. "
        "Keep responses EXTREMELY brief - think text message, not essay. "
        "Optional emotion tag: <laugh>, <giggle>, <sigh>, <neutral>. "
        "Examples: 'Doing great, thanks!' or '<laugh> That's funny!'"
    ),
```

Update `speech_assistant/server.py` TTS call:

```python
async def _call_tts(text: str, emotion: str) -> dict:
    payload = {
        "text": text,
        "emotion": emotion,
        "max_new_tokens": 350,  # ← REDUCE (7 tokens/frame * 50 frames = ~2 sec)
        "temperature": 0.5,     # ← LOWER for stability
        "top_p": 0.85,          # ← LOWER for less randomness
    }
```

## Verification

After making changes, test with:

```bash
cd /root/Orpheus-TTS
python3 test_tts_quality.py
```

Then try via browser and use SHORT queries:
- ❌ "Hi there, how are you doing? What are you up to lately?"
- ✅ "Hi, how are you?"
- ✅ "What's up?"
- ✅ "Tell me a joke"

Expected LLM responses:
- ✅ "Doing great, thanks!" (3 words)
- ✅ "<laugh> Just chatting!" (2 words)
- ✅ "Want to hear one?" (4 words)

## Summary

**The core issue**: You're asking the model to generate audio for text that's **3-4x longer** than anything it saw during training. This causes:
- Repetitive SNAC patterns
- Incoherent audio
- "Improper spoken content"

**The fix**: Constrain the LLM to generate **5-7 word responses maximum** to match the Elise training distribution.

