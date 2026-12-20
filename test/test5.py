from pathlib import Path
import re
import time

from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import torch

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
IMAGE_PATH = Path(__file__).resolve().parent.parent / "test2.jpg"
IMAGE_SIZE = (320, 240)
NAVIGATION_WIDTHS = {
    "left": 0.9,
    "right": 0.5,
}

torch.set_num_threads(4)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# MX150 (Pascal) ではTensor Coreがないため、GPUでもfloat32を使用する。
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


def _sync_cuda() -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _create_action_label(interpretation: str) -> str:
    text = interpretation.lower()
    left = bool(re.search(
        r"(?:left|on the left|to the left).{0,60}"
        r"(?:clear|open|free|passable|unobstructed|passage|doorway)"
        r"|(?:clear|open|free|passable|unobstructed|passage|doorway).{0,60}"
        r"(?:left|on the left|to the left)",
        text,
    ))
    right = bool(re.search(
        r"(?:right|on the right|to the right).{0,60}"
        r"(?:clear|open|free|passable|unobstructed|passage|doorway)"
        r"|(?:clear|open|free|passable|unobstructed|passage|doorway).{0,60}"
        r"(?:right|on the right|to the right)",
        text,
    ))
    left_blocked = bool(re.search(r"(?:left|on the left|to the left).{0,60}(?:blocked|obstructed)", text))
    right_blocked = bool(re.search(r"(?:right|on the right|to the right).{0,60}(?:blocked|obstructed)", text))
    obstacle = bool(re.search(
        r"\b(?:blocked|blocking|boxes?|cabinet|staircase|stairs|debris)\b"
        r"|\bobstacle(?:s)?\b.{0,30}\b(?:blocks?|blocking|ahead)\b",
        text,
    ))

    if left and right:
        return "PASS_LEFT" if NAVIGATION_WIDTHS["left"] >= NAVIGATION_WIDTHS["right"] else "PASS_RIGHT"
    if left and not left_blocked:
        return "PASS_LEFT"
    if right and not right_blocked:
        return "PASS_RIGHT"
    if obstacle:
        return "STOP"
    if re.search(r"\b(?:path|way|route)\b.{0,30}\b(?:clear|open|free)\b", text):
        return "FOLLOW_PATH"
    return "WAIT"


def _extract_direction(answer: str) -> str | None:
    match = re.search(r"\b(LEFT|RIGHT|NONE)\b", answer.upper())
    return match.group(1) if match else None


def _decode_generated(inputs: dict[str, torch.Tensor], output: torch.Tensor) -> str:
    prompt_length = inputs["input_ids"].size(1)
    return processor.decode(
        output[0][prompt_length:],
        skip_special_tokens=True,
    ).strip()


def ask(image_path: str | Path) -> tuple[str, str]:
    total_start = time.perf_counter()

    print("2. Preparing image...")
    preprocess_start = time.perf_counter()
    image = Image.open(image_path).convert("RGB").resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS,
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {
                "type": "text",
                "text": """Interpret this image for local navigation.
Describe only what is visually observable. Explicitly describe:
1. The main obstacle and whether it is on the left, center, or right.
2. Which side has more open floor: left or right.
3. Whether the left and right sides appear passable.

Use explicit phrases such as "the obstacle is in the center", "the right side is open", or "the left side is blocked".
Do not choose an action label and do not guess unseen areas.
Return a concise scene description.""",
            },
        ],
    }]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(
        text=prompt,
        images=[image],
        return_tensors="pt",
    )
    inputs = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }
    print(f"Preprocess: {time.perf_counter() - preprocess_start:.2f}s")

    print("3. Interpreting the image...")
    interpretation_start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            use_cache=True,
        )
    _sync_cuda()
    interpretation = _decode_generated(inputs, output)
    print(f"Interpretation: {time.perf_counter() - interpretation_start:.2f}s")
    print(f"VLM interpretation: {interpretation}")

    # 2回目の画像推論に備えて、1回目の生成テンソルを解放する。
    del output, inputs
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("4. Checking bypass direction...")
    direction_start = time.perf_counter()
    direction_messages = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {
                "type": "text",
                "text": """There is a possible obstacle in the center of the hallway.
Which side has the clearest visible passage around it?
Inspect the image independently and answer exactly one word: LEFT, RIGHT, or NONE.""",
            },
        ],
    }]
    direction_prompt = processor.apply_chat_template(
        direction_messages,
        add_generation_prompt=True,
    )
    direction_inputs = processor(
        text=direction_prompt,
        images=[image],
        return_tensors="pt",
    )
    direction_inputs = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in direction_inputs.items()
    }
    with torch.inference_mode():
        direction_output = model.generate(
            **direction_inputs,
            max_new_tokens=4,
            do_sample=False,
            use_cache=True,
        )
    _sync_cuda()
    direction_answer = _decode_generated(direction_inputs, direction_output)
    direction = _extract_direction(direction_answer)
    print(f"Bypass direction: {direction_answer}")
    print(f"Direction check: {time.perf_counter() - direction_start:.2f}s")

    print("5. Creating action label from interpretation...")
    action_start = time.perf_counter()
    if direction == "LEFT":
        action = "PASS_LEFT"
    elif direction == "RIGHT":
        action = "PASS_RIGHT"
    else:
        action = _create_action_label(interpretation)
    print(f"Action creation: {time.perf_counter() - action_start:.4f}s")
    print(f"Action label: {action}")
    print(f"Total: {time.perf_counter() - total_start:.2f}s")

    return interpretation, action


if __name__ == "__main__":
    ask(IMAGE_PATH)
