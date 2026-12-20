from pathlib import Path
import time

from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import torch

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"

IMAGE_PATH = Path(__file__).resolve().parent.parent / "test3.jpg"

# ベンチマーク結果で最速だった4スレッドを使用する。
torch.set_num_threads(4)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# MX150 (Pascal) ではTensor Coreがないため、GPUでもfloat32を使用して比較する。
dtype = torch.float32
print(f"Device: {device}, dtype: {dtype}")

print("1. Loading model...")
load_start = time.perf_counter()
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    dtype=dtype,
    low_cpu_mem_usage=True,
).to(device).eval()
print(f"Model load: {time.perf_counter() - load_start:.2f}s")


def ask(image_path: str | Path, question: str) -> str:
    total_start = time.perf_counter()

    print("2. Prepare input...")
    preprocess_start = time.perf_counter()
    image = Image.open(image_path).convert("RGB").resize(
        (320, 240),
        Image.Resampling.LANCZOS,
    )
    # SmolVLM はチャットテンプレートで画像位置を指定
    messages = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": question},
        ],
    }]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[image], return_tensors="pt")
    inputs = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }
    print(f"Preprocess: {time.perf_counter() - preprocess_start:.2f}s")

    print("3. Inference the model...")
    inference_start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
            use_cache=True,
        )
    print(f"Inference: {time.perf_counter() - inference_start:.2f}s")

    result = processor.decode(
        out[0][inputs["input_ids"].size(1):],
        skip_special_tokens=True,
    )
    print(f"Total: {time.perf_counter() - total_start:.2f}s")
    return result

PROMPT = """Task: 
- You are a tactical navigation assistant for an Ackermann mobile robot. 
- Recognize the front camera image.
- Consider the current navigation state:
  - Global path: turning left 
  - Vehicle speed: 0.5 m/s
  - Vehicle heading: aligned with path
  - Obstacle ahead: detected
  - Left free space: 0.05 m
  - Right free space: 0.20 m

Question:
What is the most appropriate local navigation action?

Choose exactly one action label from:
- FOLLOW_PATH
- PASS_LEFT
- PASS_RIGHT
- WAIT
- STOP

Consider:
- Vehicle width: 0.30 m
- Minimum turning radius: 0.69 m
- Safe clearance is required.
- Do not assume that an unseen area is free.

Return only the action label."""

if __name__ == "__main__":
    print(PROMPT)
    print("------------------------------------")
    print(ask(IMAGE_PATH, PROMPT))
