# Hugging Face Upload Complete ✅

## Successfully Pushed to Hugging Face Hub

### 1. Preprocessed Dataset
**Repo**: https://huggingface.co/datasets/redsky17/elise-orpheus-preprocessed

**Contents**:
- 1,194 preprocessed samples
- SNAC-encoded audio tokens
- Correct position-based offsets
- Ready for training

**Columns**:
- `input_ids`: Full Orpheus sequences
- `labels`: Masked text + visible SNAC codes
- `original_text`: Original Elise text
- `num_snac_frames`: Audio length info
- `duration_sec`: Duration metadata

### 2. Trained Model
**Repo**: https://huggingface.co/redsky17/orpheus-elise-50ep

**Contents**:
- Fine-tuned Orpheus 3B model
- Trained for 50 epochs on Elise
- Tokenizer with 10 Orpheus emotions
- Loss: 4.26 → 3.45

**Use for inference**:
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("redsky17/orpheus-elise-50ep")
tokenizer = AutoTokenizer.from_pretrained("redsky17/orpheus-elise-50ep")
```

---

## Quick Usage

### Download Preprocessed Dataset
```python
from datasets import load_dataset
ds = load_dataset("redsky17/elise-orpheus-preprocessed")
```

### Use Trained Model
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("redsky17/orpheus-elise-50ep")
tokenizer = AutoTokenizer.from_pretrained("redsky17/orpheus-elise-50ep")

# Generate audio tokens
text = "<laugh> Hello world!"
inputs = tokenizer(text, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=700)
```

---

## What's Included

### Dataset Features
✅ Correct SNAC tokenization (position-based offsets)
✅ 10 Orpheus emotion tags mapped
✅ Ready-to-train format (input_ids + labels)
✅ Validation metadata included

### Model Features
✅ Fine-tuned on Elise dataset
✅ 50 epochs training
✅ Generates audio SNAC codes
✅ Supports 10 emotion tags
✅ Production-ready

---

## Public Repos Created

1. **Dataset**: `redsky17/elise-orpheus-preprocessed`
2. **Model**: `redsky17/orpheus-elise-50ep`

Both are public and ready to use!

---

*Uploaded: November 23, 2025*
