"""
Centralized configuration for the speech assistant stack.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Loads configuration from environment variables with sane defaults so the
    stack can run locally without extra setup.
    """

    # ASR
    asr_model_name: str = Field(
        default="large-v3",
        description="Name of the FasterWhisper checkpoint to load for ASR.",
    )
    asr_device: str = Field(
        default="cuda",
        description="Device string passed to FasterWhisper (cuda / cpu).",
    )
    asr_compute_type: Literal["auto", "float16", "bfloat16", "int8"] = Field(
        default="float16",
        description="Quantization/compute mode for FasterWhisper.",
    )
    asr_sample_rate: int = Field(
        default=16000,
        description="Expected PCM sample rate for inbound audio chunks.",
    )
    asr_http_url: str = Field(
        default="http://localhost:8008/transcribe",
        description="Synchronous ASR endpoint.",
    )
    asr_ws_url: str = Field(
        default="ws://localhost:8008/ws/transcribe",
        description="Streaming ASR endpoint.",
    )

    # LLM / vLLM
    llm_model_name: str = Field(
        default="meta-llama/Meta-Llama-3.1-8B-Instruct",
        description="Model to serve through vLLM.",
    )
    vllm_base_url: str = Field(
        default="http://localhost:9000/v1",
        description="Base URL for the vLLM OpenAI-compatible server.",
    )
    llm_system_prompt: str = Field(
        default=(
            "You are a friendly voice assistant. Keep responses brief (10-15 words max). "
            "You may OPTIONALLY start with ONE emotion tag from this list ONLY: "
            "<laugh>, <giggle>, <sigh>, <whisper>, <excited>, <curious>, <angry>. "
            "Do NOT use <smile>, <neutral>, <happy>, <sad> or any other tags - they don't work! "
            "If unsure, just skip the emotion tag. Be natural and conversational."
        ),
        description="System prompt prepended to every LLM conversation.",
    )
    llm_max_history: int = Field(
        default=6,
        description="Max number of past turns to keep in the conversation context.",
    )

    # Orpheus inference
    orpheus_checkpoint_path: str = Field(
        default="/root/Orpheus-TTS/elise_training/checkpoints_elise_preprocessed",
        description="Path to the fine-tuned Orpheus checkpoint directory.",
    )
    snac_repo_id: str = Field(
        default="hubertsiuzdak/snac_24khz",
        description="HF repo id for SNAC decoder weights.",
    )
    max_audio_tokens: int = Field(
        default=896,
        description="Safety cut-off for generated SNAC codes.",
    )
    tts_http_url: str = Field(
        default="http://localhost:8010/synthesize",
        description="HTTP endpoint for Orpheus inference service.",
    )

    # Networking
    api_host: str = Field(default="0.0.0.0", description="Bind host for APIs.")
    api_port: int = Field(default=8100, description="Bind port for orchestrator.")

    class Config:
        env_prefix = "SPEECH_ASSISTANT_"
        case_sensitive = False


@lru_cache
def get_settings() -> Settings:
    """Cached accessor so FastAPI dependency injection stays cheap."""
    return Settings()


__all__ = ["Settings", "get_settings"]


