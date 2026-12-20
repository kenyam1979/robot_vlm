from pathlib import Path
import time

from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image
import torch

MODEL_ID = "vikhyatk/moondream2"
IMAGE_PATH = Path(__file__).resolve().parent.parent / "test4.jpg"

# test2.pyと同じく、CPU使用時は4スレッドを使用する。
torch.set_num_threads(4)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Moondream2のFP32モデルはMX150の2GB VRAMに収まらないため、GPUではFP16を使用する。
# MX150にはTensor Coreがないため、速度は実測で確認する。
dtype = torch.float16 if device.type == "cuda" else torch.float32
print(f"Device: {device}, dtype: {dtype}")

print("1. Loading model...")
load_start = time.perf_counter()
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    dtype=dtype,
    low_cpu_mem_usage=True,
)
if device.type == "cuda":
    try:
        model = model.to(device)
    except torch.cuda.OutOfMemoryError:
        # Moondream2はMX150の2GB VRAMに収まらないためCPUへフォールバックする。
        print("GPU memory is insufficient; falling back to CPU.")
        del model
        torch.cuda.empty_cache()
        device = torch.device("cpu")
        dtype = torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
model = model.eval()
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
)
print(f"Model load: {time.perf_counter() - load_start:.2f}s")


def ask(image_path: str | Path, question: str) -> str:
    total_start = time.perf_counter()

    print("2. Encoding image...")
    image_start = time.perf_counter()
    image = Image.open(image_path).convert("RGB").resize(
        (320, 240),
        Image.Resampling.LANCZOS,
    )
    with torch.inference_mode():
        encoded_image = model.encode_image(image)
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"Image encode: {time.perf_counter() - image_start:.2f}s")

    print("3. Generating the result...")
    inference_start = time.perf_counter()
    with torch.inference_mode():
        answer = model.answer_question(encoded_image, question, tokenizer)
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"Inference: {time.perf_counter() - inference_start:.2f}s")
    print(f"Total: {time.perf_counter() - total_start:.2f}s")
    return answer


PROMPT = """Task: 
- You are a tactical navigation assistant for an Ackermann mobile robot. 
- Recognize the front camera image and understand the environment surrounding you.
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
