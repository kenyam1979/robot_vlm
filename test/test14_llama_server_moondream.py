"""Benchmark Moondream2 through llama-server's multimodal completion API."""

from pathlib import Path
import base64
import os
import subprocess
import time

os.environ.setdefault("LLAMA_SERVER_PORT", "9935")
os.environ.setdefault(
    "LLAMA_SERVER_MODEL_FILE",
    "/home/kenyam/tmp/llama.cpp/models/moondream2/"
    "moondream2-text-model-f16_ct-vicuna.gguf",
)
os.environ.setdefault(
    "LLAMA_SERVER_MMPROJ_FILE",
    "/home/kenyam/tmp/llama.cpp/models/moondream2/"
    "moondream2-mmproj-f16-20250414.gguf",
)

from test10_llama_server import (
    ACTION_GRAMMAR,
    BASE_URL,
    IMAGE_PATHS,
    MODEL_FILE,
    MMPROJ_FILE,
    SERVER_BIN,
    exact_action,
    request_json,
    wait_until_ready,
)


PROMPT = """<__media__>
USER: You are a local navigation assistant.
Inspect the image and choose the safest action around the visible obstacle.
The vehicle width is 0.30 m. Do not assume unseen space is free.

Return exactly one label and nothing else:
FOLLOW_PATH, PASS_LEFT, PASS_RIGHT, WAIT, or STOP.
ASSISTANT:"""


def main() -> None:
    if not SERVER_BIN.is_file():
        raise SystemExit(f"Server does not exist: {SERVER_BIN}")
    if not MODEL_FILE or not Path(MODEL_FILE).is_file():
        raise SystemExit(f"Moondream2 model does not exist: {MODEL_FILE}")
    if not MMPROJ_FILE or not Path(MMPROJ_FILE).is_file():
        raise SystemExit(f"Moondream2 mmproj does not exist: {MMPROJ_FILE}")

    command = [
        str(SERVER_BIN),
        "--device", "CUDA0",
        "--n-gpu-layers", "auto",
        "-m", MODEL_FILE,
        "--mmproj", MMPROJ_FILE,
        "--chat-template", "vicuna",
        "--host", "127.0.0.1",
        "--port", "9935",
        "--no-ui",
        "--predict", "16",
    ]
    server = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_until_ready(server)
        print("Server ready; model load excluded from timings.", flush=True)
        props = request_json("/props")
        media_marker = props.get("media_marker", "<__media__>")
        prompt = PROMPT.replace("<__media__>", media_marker)
        print(f"Media marker: {media_marker}", flush=True)
        timings = []
        for image_path in IMAGE_PATHS:
            image_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
            payload = {
                "prompt": {
                    "prompt_string": prompt,
                    "multimodal_data": [image_b64],
                },
                "temperature": 0,
                "n_predict": 16,
                "grammar": ACTION_GRAMMAR,
                "cache_prompt": False,
            }
            start = time.perf_counter()
            response = request_json("/completion", payload)
            elapsed = time.perf_counter() - start
            content = response.get("content", "").strip()
            timings.append(elapsed)
            print(f"{image_path.name}: {elapsed:.2f}s", flush=True)
            print(f"  Raw output: {content!r}", flush=True)
            print(f"  Action: {exact_action(content)}", flush=True)
        average = sum(timings) / len(timings)
        print(f"Average processing time: {average:.2f}s", flush=True)
        print(f"Average frequency: {1 / average:.4f} Hz", flush=True)
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()
