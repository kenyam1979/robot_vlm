"""Standalone SmolVLM2 inference using PyTorch and CUDA.

This file intentionally does not import or invoke any llama.cpp code.
"""

from pathlib import Path
import os
import re
import time

from dotenv import load_dotenv
from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")

MODEL_ID = os.getenv(
    "TORCH_MODEL_ID",
    "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
)
DEFAULT_IMAGE_PATH = PROJECT_DIR / "test2.jpg"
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
    return max(matches)[1] if matches else text.strip()


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is not available. test8_torch.py requires a CUDA-capable GPU."
        )
    if not IMAGE_PATH.is_file():
        raise SystemExit(f"Image does not exist: {IMAGE_PATH}")

    torch.set_num_threads(4)
    device = torch.device("cuda")
    dtype = torch.float32

    log("=" * 60)
    log("BACKEND: PyTorch + CUDA")
    log(f"MODEL: {MODEL_ID}")
    log(f"DEVICE: {torch.cuda.get_device_name(0)}")
    log(f"DTYPE: {dtype}")
    log("=" * 60)

    log("[1/5] Loading model...")
    load_start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device).eval()
    log(f"Model load: {time.perf_counter() - load_start:.2f}s")

    log("[2/5] Preparing image and prompt...")
    preprocess_start = time.perf_counter()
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
    log(f"Preprocess: {time.perf_counter() - preprocess_start:.2f}s")

    log("[3/5] Running PyTorch/CUDA inference...")
    inference_start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=8,
            do_sample=False,
            use_cache=True,
        )
    torch.cuda.synchronize()

    answer = processor.decode(
        output[0][inputs["input_ids"].size(1):],
        skip_special_tokens=True,
    ).strip()
    elapsed = time.perf_counter() - inference_start
    log(f"[4/5] Inference: {elapsed:.2f}s ({1 / elapsed:.4f} Hz)")
    log(f"Raw output: {answer}")
    log(f"Action label: {extract_action(answer)}")
    log(f"[5/5] Total: {time.perf_counter() - load_start:.2f}s")


if __name__ == "__main__":
    main()
