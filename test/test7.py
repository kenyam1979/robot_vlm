"""Benchmark SmolVLM2-256M Q4_K_M with the existing llama.cpp runner.

This keeps test6.py's baseline model unchanged and overrides only the model
used by the imported runner. LLAMA_BIN and VLM_IMAGE continue to come from
.env. The current llama launcher downloads the matching mmproj automatically.
"""

import os


os.environ.setdefault(
    "LLAMA_MODEL",
    "ggml-org/SmolVLM2-256M-Video-Instruct-GGUF:Q4_K_M",
)
os.environ.setdefault(
    "VLM_MODEL_ID",
    "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
)
# Let `llama cli -hf` obtain the matching mmproj for this model. An explicit
# path can still be supplied with TEST7_LLAMA_MMPROJ when using an older CLI.
if os.getenv("TEST7_LLAMA_MMPROJ"):
    os.environ["LLAMA_MMPROJ"] = os.environ["TEST7_LLAMA_MMPROJ"]
else:
    os.environ["LLAMA_MMPROJ"] = ""

from test6 import log, run_llama_cpp, run_transformers


if __name__ == "__main__":
    backend = os.getenv("TEST7_BACKEND", "llama.cpp").lower()
    log("=" * 60)
    log("EXPERIMENT: SmolVLM2-256M-Video-Instruct Q4_K_M")
    log(f"SELECTED BACKEND: {backend}")
    log(f"LLAMA_MODEL={os.environ['LLAMA_MODEL']}")
    log(
        "LLAMA_MMPROJ="
        + (os.environ["LLAMA_MMPROJ"] or "auto via -hf")
    )
    log("=" * 60)
    if backend in {"torch", "pytorch", "transformers"}:
        run_transformers()
    else:
        run_llama_cpp()
