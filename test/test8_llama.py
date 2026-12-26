"""Standalone llama.cpp CUDA inference experiment.

This file intentionally does not import the Torch experiment or the generic
llama.cpp runner. It uses the CUDA build's llama-mtmd-cli directly.
"""

from pathlib import Path
import os
import re
import shlex
import subprocess
import time

from dotenv import load_dotenv


PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")

DEFAULT_BINARY = Path(
    "/home/kenyam/tmp/llama.cpp/build-cuda/bin/llama-mtmd-cli"
)
LLAMA_BIN = Path(os.getenv("LLAMA_CUDA_BIN", DEFAULT_BINARY))
MODEL_REF = os.getenv(
    "LLAMA_CUDA_MODEL",
    "ggml-org/SmolVLM2-256M-Video-Instruct-GGUF:Q4_K_M",
)
DEFAULT_IMAGE_PATH = PROJECT_DIR / "test2.jpg"
IMAGE_PATH = Path(os.getenv("VLM_IMAGE", DEFAULT_IMAGE_PATH))
if not IMAGE_PATH.is_file() and DEFAULT_IMAGE_PATH.is_file():
    IMAGE_PATH = DEFAULT_IMAGE_PATH

ACTION_LABELS = ("FOLLOW_PATH", "PASS_LEFT", "PASS_RIGHT", "WAIT", "STOP")
PROMPT = """You are a local navigation assistant.
Inspect the image and choose the safest action around the visible obstacle.
The vehicle width is 0.30 m. The visible left clearance is 0.9 m and the
visible right clearance is 0.5 m. Do not assume unseen space is free.

Return exactly one label and nothing else:
FOLLOW_PATH, PASS_LEFT, PASS_RIGHT, WAIT, or STOP."""


def log(message: str) -> None:
    print(message, flush=True)


def extract_action(text: str) -> str:
    # Inspect the last non-empty line only. This avoids selecting labels from
    # the echoed prompt or llama.cpp diagnostic output.
    for line in reversed(text.splitlines()):
        normalized = line.upper().replace("-", "_")
        matches = []
        for label in ACTION_LABELS:
            matches.extend(
                (match.start(), label)
                for match in re.finditer(
                    rf"\b{re.escape(label)}\b", normalized
                )
            )
        if matches:
            return max(matches)[1]
        if normalized.strip():
            return f"INVALID_ACTION: {line.strip()}"
    return "INVALID_ACTION: empty output"


def main() -> None:
    if not LLAMA_BIN.is_file():
        raise SystemExit(f"CUDA llama.cpp binary does not exist: {LLAMA_BIN}")
    if not IMAGE_PATH.is_file():
        raise SystemExit(f"Image does not exist: {IMAGE_PATH}")

    command = [
        str(LLAMA_BIN),
        "--device", "CUDA0",
        "-ngl", "99",
        "-hf", MODEL_REF,
        "--image", str(IMAGE_PATH),
        "-p", PROMPT,
        "-n", "8",
    ]
    mmproj = os.getenv("LLAMA_CUDA_MMPROJ", "")
    if mmproj:
        mmproj_path = Path(mmproj)
        if not mmproj_path.is_file():
            raise SystemExit(f"LLAMA_CUDA_MMPROJ does not exist: {mmproj}")
        command[1:1] = ["--mmproj", str(mmproj_path)]

    log("=" * 60)
    log("BACKEND: llama.cpp CUDA")
    log(f"BINARY: {LLAMA_BIN}")
    log(f"DEVICE: CUDA0 (NVIDIA GPU)")
    log(f"MODEL: {MODEL_REF}")
    log(f"IMAGE: {IMAGE_PATH}")
    log(f"COMMAND: {shlex.join(command)}")
    log("=" * 60)

    start = time.perf_counter()
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    output_lines = []
    assert process.stdout is not None
    for line in process.stdout:
        line = line.rstrip()
        output_lines.append(line)
        log(f"[llama.cpp] {line}")
    return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)

    elapsed = time.perf_counter() - start
    output = "\n".join(output_lines).strip()
    log(f"Total: {elapsed:.2f}s ({1 / elapsed:.4f} Hz)")
    log(f"Raw output: {output}")
    log(f"Action label: {extract_action(output)}")


if __name__ == "__main__":
    main()
