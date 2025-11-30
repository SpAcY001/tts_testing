#!/usr/bin/env python3
"""
Test TTS quality with different sampling parameters
"""

import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from snac import SNAC
from elise_training.inference import generate_audio

def test_generation(text, temp, top_p, output_path):
    """Test generation with specific parameters"""
    print(f"\n{'='*70}")
    print(f"Testing: temp={temp}, top_p={top_p}")
    print(f"Text: {text}")
    print(f"{'='*70}")
    
    # Load models (cached after first load)
    if not hasattr(test_generation, 'model'):
        print("Loading models...")
        test_generation.tokenizer = AutoTokenizer.from_pretrained(
            "elise_training/checkpoints_elise_preprocessed",
            trust_remote_code=True
        )
        test_generation.model = AutoModelForCausalLM.from_pretrained(
            "elise_training/checkpoints_elise_preprocessed",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        test_generation.model.eval()
        test_generation.snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz")
        device = next(test_generation.model.parameters()).device
        test_generation.snac = test_generation.snac.to(device)
        test_generation.snac.eval()
        print("✅ Models loaded\n")
    
    audio, snac_ids = generate_audio(
        text=text,
        model=test_generation.model,
        tokenizer=test_generation.tokenizer,
        snac_model=test_generation.snac,
        max_new_tokens=448,  # 64 frames
        temperature=temp,
        top_p=top_p,
        output_path=output_path
    )
    
    if audio is not None:
        print(f"✅ Generated: {output_path}")
        print(f"   SNAC tokens: {len(snac_ids)}")
        print(f"   Duration: {len(audio) / 24000:.2f}s")
        return True
    return False


if __name__ == "__main__":
    test_text = "<neutral> Hi there, how are you doing today?"
    
    # Test different sampling strategies
    configs = [
        (0.3, 0.85, "/tmp/tts_temp_0.3.wav"),   # Very conservative
        (0.5, 0.85, "/tmp/tts_temp_0.5.wav"),   # Conservative
        (0.6, 0.9, "/tmp/tts_temp_0.6.wav"),    # Current default
        (0.7, 0.9, "/tmp/tts_temp_0.7.wav"),    # Original Orpheus default
    ]
    
    print(f"\n{'='*70}")
    print(f"TTS Quality Test")
    print(f"Testing different sampling parameters to find optimal quality")
    print(f"{'='*70}\n")
    print(f"Test text: '{test_text}'")
    print(f"\nGenerating {len(configs)} variations...\n")
    
    for temp, top_p, output in configs:
        test_generation(test_text, temp, top_p, output)
    
    print(f"\n{'='*70}")
    print(f"✅ All tests complete!")
    print(f"{'='*70}\n")
    print("Generated files:")
    for _, _, output in configs:
        print(f"  - {output}")
    print("\nListen to each file and compare quality.")
    print("Lower temperature = more stable/consistent")
    print("Higher temperature = more varied/expressive (but can be noisy)")

