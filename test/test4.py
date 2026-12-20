from pathlib import Path
import re
import time

from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image
import torch

MODEL_ID = "vikhyatk/moondream2"
IMAGE_PATH = Path(__file__).resolve().parent.parent / "test3.jpg"
IMAGE_SIZE = (320, 240)
ACTION_LABELS = (
    "FOLLOW_PATH",
    "PASS_LEFT",
    "PASS_RIGHT",
    "WAIT",
    "STOP",
)
NAVIGATION_WIDTHS = {
    "left": 0.9,
    "right": 0.5,
}

torch.set_num_threads(4)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Moondream2はMX150の2GB VRAMに収まらないため、GPUではFP16を使用する。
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


def _sync_cuda() -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _extract_action_label(answer: str) -> str:
    normalized = answer.upper().replace("-", "_")
    for label in ACTION_LABELS:
        if re.search(rf"\b{re.escape(label)}\b", normalized):
            return label
    return answer.strip()


def _create_action_label(interpretation: str) -> str:
    text = interpretation.lower()
    left = bool(re.search(r"(?:left|on the left).{0,40}(?:clear|open|free|passable)", text))
    right = bool(re.search(r"(?:right|on the right).{0,40}(?:clear|open|free|passable)", text))
    obstacle = bool(re.search(
        r"\b(?:blocked|blocking|boxes?|staircase|stairs|debris)\b"
        r"|\bobstacle(?:s)?\b.{0,30}\b(?:blocks?|blocking|ahead)\b",
        text,
    ))

    if left and right:
        return "PASS_LEFT" if NAVIGATION_WIDTHS["left"] >= NAVIGATION_WIDTHS["right"] else "PASS_RIGHT"
    if left:
        return "PASS_LEFT"
    if right:
        return "PASS_RIGHT"
    if obstacle:
        return "STOP"
    # 不明な情報から左右の通行可能性を推測しない。
    return "WAIT"


def ask(image_path: str | Path) -> tuple[str, str]:
    total_start = time.perf_counter()

    print("2. Encoding image...")
    image_start = time.perf_counter()
    image = Image.open(image_path).convert("RGB").resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS,
    )
    with torch.inference_mode():
        encoded_image = model.encode_image(image)
    _sync_cuda()
    print(f"Image encode: {time.perf_counter() - image_start:.2f}s")

    interpretation_prompt = """Interpret this image for local navigation.
Describe only what is visually observable: the path, obstacles, and free space on the left and right.
Do not choose an action label and do not guess unseen areas.
Return a concise scene description."""

    print("3. Interpreting the image...")
    interpretation_start = time.perf_counter()
    with torch.inference_mode():
        interpretation = model.answer_question(
            encoded_image,
            interpretation_prompt,
            tokenizer,
        )
    _sync_cuda()
    print(f"Interpretation: {time.perf_counter() - interpretation_start:.2f}s")
    print(f"VLM interpretation: {interpretation}")
    print("4. Creating action label from interpretation...")
    action_start = time.perf_counter()
    action = _create_action_label(interpretation)
    print(f"Action creation: {time.perf_counter() - action_start:.4f}s")
    print(f"Action label: {action}")
    print(f"Total: {time.perf_counter() - total_start:.2f}s")

    return interpretation, action


if __name__ == "__main__":
    ask(IMAGE_PATH)
