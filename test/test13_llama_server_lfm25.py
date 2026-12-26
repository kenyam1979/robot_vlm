"""Benchmark Liquid AI LFM2.5-VL-450M through llama-server CUDA."""

import os


os.environ.setdefault(
    "LLAMA_SERVER_MODEL",
    "LiquidAI/LFM2.5-VL-450M-GGUF:Q4_K_M",
)
os.environ.setdefault("LLAMA_SERVER_PORT", "9934")

# Reuse only the persistent HTTP server benchmark. No interactive CLI or
# Torch code is imported.
from test10_llama_server import main


if __name__ == "__main__":
    main()
