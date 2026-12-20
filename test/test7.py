"""Benchmark SmolVLM2-256M Q4_K_M with the existing llama.cpp runner.

This keeps test6.py unchanged and overrides only the model and mmproj used by
the imported runner. LLAMA_BIN and VLM_IMAGE continue to come from .env.
"""

import os


os.environ.setdefault(
    "LLAMA_MODEL",
    "ggml-org/SmolVLM2-256M-Video-Instruct-GGUF:Q4_K_M",
)
os.environ.setdefault(
    "LLAMA_MMPROJ",
    "/home/ken/tmp/llama.cpp/models/"
    "mmproj-SmolVLM2-256M-Video-Instruct-Q8_0.gguf",
)

from test6 import log, run_llama_cpp


if __name__ == "__main__":
    log("=" * 60)
    log("EXPERIMENT: SmolVLM2-256M-Video-Instruct Q4_K_M")
    log("SELECTED BACKEND: llama.cpp")
    log(f"LLAMA_MODEL={os.environ['LLAMA_MODEL']}")
    log(f"LLAMA_MMPROJ={os.environ['LLAMA_MMPROJ']}")
    log("=" * 60)
    run_llama_cpp()
