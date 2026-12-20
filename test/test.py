from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image
import torch

MODEL_ID = "vikhyatk/moondream2"
IMAGE_PATH = Path(__file__).resolve().parent.parent / "test.jpg"

# Raspberry Pi は CPU 実行のため float32 でロードする
# （PyTorch の CPU バックエンドは float16 演算をほぼサポートしないため。
#   GPU/CUDA がある環境でのみ torch.float16 が有効。
#   ※省メモリ・高速化を狙うなら後述の llama.cpp + GGUF 量子化を推奨）
print("1. Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

print("2. Encoding image...")
image = Image.open(IMAGE_PATH).convert("RGB").resize(
    (320, 240),
    Image.Resampling.LANCZOS,
)

# Step1: 画像をエンコード（重い処理。1回だけ）
enc = model.encode_image(image)

# Step2: 同じ画像に複数の質問を投げる（軽い）
print("3. Generating the result...")
print(model.answer_question(enc, "この画像に何が写っていますか？", tokenizer))
# print(model.answer_question(enc, "棚に欠品はありますか？", tokenizer))
# print(model.answer_question(enc, "人物は何人いますか？", tokenizer))
