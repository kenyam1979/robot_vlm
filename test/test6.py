"""One-pass VLM action experiment.

Default backend is Transformers. Set VLM_BACKEND=llama.cpp to benchmark a
llama.cpp GGUF backend when llama-cli is installed.
"""

from pathlib import Path
import os
import re
import shutil
import subprocess
import time

from PIL import Image
import torch

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
IMAGE_PATH = Path(os.getenv(
    "VLM_IMAGE",
    Path(__file__).resolve().parent.parent / "test2.jpg",
))
IMAGE_SIZE = (320, 240)
ACTION_LABELS = ("FOLLOW_PATH", "PASS_LEFT", "PASS_RIGHT", "WAIT", "STOP")

PROMPT = """You are a local navigation assistant.
Inspect the image and choose the safest action around the visible obstacle.
The vehicle width is 0.30 m. The visible left clearance is 0.9 m and the
visible right clearance is 0.5 m. Do not assume unseen space is free.

Return exactly one label and nothing else:
FOLLOW_PATH, PASS_LEFT, PASS_RIGHT, WAIT, or STOP."""


def extract_action(text: str) -> str:
    normalized = text.upper().replace("-", "_")
    for label in ACTION_LABELS:
        if re.search(rf"\b{re.escape(label)}\b", normalized):
            return label
    return text.strip()


def run_transformers() -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    print(f"Backend: transformers, device: {device}, dtype: {dtype}")

    load_start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device).eval()
    print(f"Model load: {time.perf_counter() - load_start:.2f}s")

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
    print(f"Inference: {elapsed:.2f}s ({1 / elapsed:.4f} Hz)")
    print(f"Raw output: {answer}")
    print(f"Action label: {extract_action(answer)}")


def run_llama_cpp() -> None:
    binary = shutil.which(os.getenv("LLAMA_BIN", "llama-cli"))
    if binary is None:
        raise SystemExit(
            "llama-cli is not installed. Build/install llama.cpp first, "
            "then rerun with VLM_BACKEND=llama.cpp."
        )

    model_ref = os.getenv(
        "LLAMA_MODEL",
        "ggml-org/SmolVLM-256M-Instruct-GGUF:Q8_0",
    )
    command = [
        binary,
        "-hf", model_ref,
        "--image", str(IMAGE_PATH),
        "-p", PROMPT,
        "-n", "8",
        "--no-display-prompt",
    ]
    mmproj = os.getenv("LLAMA_MMPROJ")
    if mmproj:
        command[1:1] = ["--mmproj", mmproj]

    print(f"Backend: llama.cpp ({binary})")
    inference_start = time.perf_counter()
    result = subprocess.run(command, check=True, text=True, capture_output=True)
    elapsed = time.perf_counter() - inference_start
    answer = result.stdout.strip()
    print(f"Inference: {elapsed:.2f}s ({1 / elapsed:.4f} Hz)")
    print(f"Raw output: {answer}")
    print(f"Action label: {extract_action(answer)}")


if __name__ == "__main__":
    backend = os.getenv("VLM_BACKEND", "transformers").lower()
    if backend in {"llama.cpp", "llama", "llama-cpp"}:
        run_llama_cpp()
    else:
        run_transformers()
