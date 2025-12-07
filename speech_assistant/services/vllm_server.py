"""
Helper utility to launch a vLLM OpenAI-compatible server with the desired
Llama 3.1 checkpoint and custom chat template.

Example:
    python -m speech_assistant.services.vllm_server --tensor-parallel-size 1
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from typing import List

from speech_assistant.config import get_settings


def _template_path() -> Path:
    return Path(__file__).resolve().parents[1] / "templates" / "concise_chat_template.jinja"


def build_vllm_command(
    tensor_parallel_size: int = 1,
    max_model_len: int = 4096,
    gpu_mem_util: float = 0.92,
    port: int = 9000,
) -> List[str]:
    settings = get_settings()
    template = _template_path()
    return [
        "python3",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        settings.llm_model_name,
        "--tensor-parallel-size",
        str(tensor_parallel_size),
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        f"{gpu_mem_util:.2f}",
        "--port",
        str(port),
        "--chat-template",
        str(template),
        "--served-model-name",
        "speech-assistant-llama",
        "--enforce-eager",
        "--trust-remote-code",
        "--disable-log-requests",
    ]


def main():
    parser = argparse.ArgumentParser(description="Launch the vLLM OpenAI server")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-mem-util", type=float, default=0.92)
    parser.add_argument("--port", type=int, default=9000)
    args = parser.parse_args()

    cmd = build_vllm_command(
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_mem_util=args.gpu_mem_util,
        port=args.port,
    )
    env = os.environ.copy()
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    print("Launching vLLM with command:")
    print(" ".join(cmd))
    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()


