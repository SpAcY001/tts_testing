import torch
import re
import numpy as np
from typing import Dict, Any
import torchaudio.transforms as T
from transformers import AutoTokenizer, AutoModelForCausalLM
from sparktts.models.audio_tokenizer import BiCodecTokenizer
model_path = "/runs/tts_testing/pavan207_spark"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)
audio_tokenizer = BiCodecTokenizer(model_path)


emotion_tokens = [f"<{e}>" for e in [
    "giggles",
    "laughs",
    "long pause",
    "chuckles",
    "whispers",
    "normal volume",
    "sighs",
    "clicks tongue",
    "gasps",
    "moans",
    "sonora",
    "habla en ingles",
    "smacks lips",
    "sigh",
    "chewing",
    "sensual music",
    "clears throat",
    "singing",
    "stutters",
    "breathes deeply",
    "laughs nervously",
    "kissing noise",
    "burps",
    "sadly",
    "sniffs",
    "scoffs",
    "music",
    "finger cracks",
    "smooches",
    "yawning",
    "mouth sounds",
    "exhales",
    "fabric rustling",
    "trails off",
    "nervous laughter",
    "mouchoir eternue",
    "bruit_de bouche",
    "hugging sound",
    "romantic music playing",
    "coughs",
    "tapping sounds",
]]
tokenizer.add_special_tokens({'additional_special_tokens': emotion_tokens})

try:
    eos_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
except KeyError:
    print("Warning: '<|im_end|>' not in tokenizer vocab. Using default EOS token.")
    eos_token_id = tokenizer.eos_token_id

if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = eos_token_id


@torch.inference_mode()
def generate_speech_from_text(
    text: str,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 1,
    max_new_audio_tokens: int = 2048,
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
) -> np.ndarray:

    torch.compiler.reset()

    prompt = "".join([
        "<|task_tts|>",
        "<|start_content|>",
        text,
        "<|end_content|>",
        "<|start_global_token|>"
    ])

    model_inputs = tokenizer([prompt], return_tensors="pt").to(device)
    model.to(device) 

    print("Generating token sequence...")
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=max_new_audio_tokens,
        do_sample=True,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_token_id=eos_token_id,           
        pad_token_id=tokenizer.pad_token_id  
    )
    print("Token sequence generated.")

    generated_ids_trimmed = generated_ids[:, model_inputs.input_ids.shape[1]:]
    predicts_text = tokenizer.batch_decode(generated_ids_trimmed, skip_special_tokens=False)[0]


    semantic_matches = re.findall(r"<\|bicodec_semantic_(\d+)\|>", predicts_text)
    if not semantic_matches:
        print("Warning: No semantic tokens found in the generated output.")
        return np.array([], dtype=np.float32)

    pred_semantic_ids = torch.tensor([int(token) for token in semantic_matches]).long().unsqueeze(0)


    global_matches = re.findall(r"<\|bicodec_global_(\d+)\|>", predicts_text)
    if not global_matches:
         print("Warning: No global tokens found in the generated output.")
         return np.array([], dtype=np.float32)
    else:
         pred_global_ids = torch.tensor([int(token) for token in global_matches]).long().unsqueeze(0)

    pred_global_ids = pred_global_ids.unsqueeze(0)

    print(f"Found {pred_semantic_ids.shape[1]} semantic tokens.")
    print(f"Found {pred_global_ids.shape[2]} global tokens.")


    print("Detokenizing audio tokens...")
    audio_tokenizer.device = device
    audio_tokenizer.model.to(device)
    
    wav_np = audio_tokenizer.detokenize(
        pred_global_ids.to(device).squeeze(0),
        pred_semantic_ids.to(device)
    )
    print("Detokenization complete.")

    return wav_np

if __name__ == "__main__":
    input_text = "Heyy come closer, <whispers> I have a secret to tell you... <giggles>, Spank me gently."
    print(f"Generating speech for: '{input_text}'")
    
    generated_waveform = generate_speech_from_text(input_text)

    if generated_waveform.size > 0:
        import soundfile as sf
        output_filename = "generated_speech.wav"
        sample_rate = audio_tokenizer.config.get("sample_rate", 16000)
        sf.write(output_filename, generated_waveform, sample_rate)
        print(f"Audio saved to {output_filename}")
    else:
        print("Audio generation failed (no tokens found?).")