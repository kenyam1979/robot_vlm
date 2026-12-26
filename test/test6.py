"""One-pass VLM action experiment.

Default backend is Transformers. Set VLM_BACKEND=llama.cpp to benchmark a
llama.cpp GGUF backend when llama-cli is installed.
"""

from pathlib import Path
import os
import re
import shlex
import shutil
import subprocess
import time

from PIL import Image
from dotenv import load_dotenv
import torch

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

MODEL_ID = os.getenv("VLM_MODEL_ID", "HuggingFaceTB/SmolVLM-256M-Instruct")
DEFAULT_IMAGE_PATH = Path(__file__).resolve().parent.parent / "test2.jpg"
IMAGE_PATH = Path(os.getenv("VLM_IMAGE", DEFAULT_IMAGE_PATH))
if not IMAGE_PATH.is_file() and DEFAULT_IMAGE_PATH.is_file():
    IMAGE_PATH = DEFAULT_IMAGE_PATH
IMAGE_SIZE = (160, 120)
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
    normalized = text.upper().replace("-", "_")
    matches = []
    for label in ACTION_LABELS:
        matches.extend(
            (match.start(), label)
            for match in re.finditer(rf"\b{re.escape(label)}\b", normalized)
        )
    if matches:
        return max(matches)[1]
    return text.strip()


def run_transformers() -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    log(f"[1/5] Backend: transformers, device: {device}, dtype: {dtype}")

    load_start = time.perf_counter()
    log("[2/5] Loading Transformers model...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device).eval()
    log(f"[2/5] Model loaded: {time.perf_counter() - load_start:.2f}s")

    log("[3/5] Preparing image and prompt...")
    image = Image.open(IMAGE_PATH).convert("RGB").resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS,
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": PROMPT},
        ],
    }]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[image], return_tensors="pt")
    inputs = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }

    log("[4/5] Inference started...")
    inference_start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=8,
            do_sample=False,
            use_cache=True,
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    answer = processor.decode(
        output[0][inputs["input_ids"].size(1):],
        skip_special_tokens=True,
    ).strip()
    elapsed = time.perf_counter() - inference_start
    log(f"[5/5] Inference finished: {elapsed:.2f}s ({1 / elapsed:.4f} Hz)")
    log(f"Raw output: {answer}")
    log(f"Action label: {extract_action(answer)}")


def run_llama_cpp() -> None:
    binary = shutil.which(os.getenv("LLAMA_BIN", "llama-cli"))
    if binary is None:
        raise SystemExit(
            "llama.cpp executable is not installed. Build/install llama.cpp first, "
            "then rerun with VLM_BACKEND=llama.cpp."
        )

    model_ref = os.getenv(
        "LLAMA_MODEL",
        "ggml-org/SmolVLM-256M-Instruct-GGUF:Q8_0",
    )
    command = [binary]
    # The standalone `llama` launcher requires the `cli` subcommand.
    # Older llama.cpp builds expose llama-mtmd-cli directly.
    if Path(binary).name == "llama":
        command.append("cli")
    command.extend([
        "-hf", model_ref,
        "--image", str(IMAGE_PATH),
        "-p", PROMPT,
        "-n", "8",
    ])
    mmproj = os.getenv("LLAMA_MMPROJ")
    if mmproj:
        if not Path(mmproj).is_file():
            raise SystemExit(
                f"LLAMA_MMPROJ does not exist: {mmproj}\n"
                "Download mmproj-SmolVLM-256M-Instruct-Q8_0.gguf first."
            )
        log(f"[4/7] mmproj: {mmproj}")
        command[1:1] = ["--mmproj", mmproj]

    log(f"[1/7] Backend: llama.cpp ({binary})")
    log(f"[2/7] Image: {IMAGE_PATH}")
    log(f"[3/7] Model: {model_ref}")
    if not mmproj:
        log("[4/7] mmproj: not configured")
    log(f"[5/7] Command: {shlex.join(command)}")
    log("[6/7] Starting llama.cpp. Model loading and inference output follows...")
    inference_start = time.perf_counter()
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

    elapsed = time.perf_counter() - inference_start
    answer = "\n".join(output_lines).strip()
    log(f"[7/7] llama.cpp finished: {elapsed:.2f}s ({1 / elapsed:.4f} Hz)")
    log(f"Raw output: {answer}")
    log(f"Action label: {extract_action(answer)}")


if __name__ == "__main__":
    backend = os.getenv("VLM_BACKEND", "transformers").lower()
    if backend in {"llama.cpp", "llama", "llama-cpp"}:
        log("=" * 60)
        log("SELECTED BACKEND: llama.cpp")
        log(f"VLM_BACKEND={backend}")
        log("=" * 60)
        run_llama_cpp()
    else:
        log("=" * 60)
        log("SELECTED BACKEND: Transformers")
        log(f"VLM_BACKEND={backend}")
        log("=" * 60)
        run_transformers()
