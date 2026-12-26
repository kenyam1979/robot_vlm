"""Two-stage LFM2.5-VL inference: observe image, then choose an action."""

from pathlib import Path
import base64
import os
import subprocess
import time

os.environ.setdefault(
    "LLAMA_SERVER_MODEL",
    "LiquidAI/LFM2.5-VL-450M-GGUF:Q8_0",
)
os.environ.setdefault("LLAMA_SERVER_PORT", "9939")

from test10_llama_server import (
    ACTION_GRAMMAR,
    BASE_URL,
    IMAGE_PATHS,
    MODEL_REF,
    SERVER_BIN,
    exact_action,
    request_json,
    wait_until_ready,
)


PROJECT_DIR = Path(__file__).resolve().parent.parent
OBSERVE_PROMPT = """Inspect this image for local robot navigation.
Describe only the visible scene in one concise sentence.
Mention the obstacle position and whether the visible left and right sides
appear open, blocked, or unknown. Do not choose an action label."""
DECIDE_PROMPT = """You are a local navigation action selector.
Use the observation below to choose exactly one action.

Rules:
- FOLLOW_PATH if no obstacle blocks the path.
- STOP if no side is visibly safe or the observation is ambiguous.
- PASS_LEFT only if the left side is visibly open and safe.
- PASS_RIGHT only if the right side is visibly open and safe.
- WAIT if the obstacle may be moving or the situation requires waiting.
- Never assume unseen space is free.

Observation:
"""


def image_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def main() -> None:
    if not SERVER_BIN.is_file():
        raise SystemExit(f"Server does not exist: {SERVER_BIN}")

    command = [
        str(SERVER_BIN),
        "--device", "CUDA0",
        "--n-gpu-layers", "99",
        "-hf", MODEL_REF,
        "--host", "127.0.0.1",
        "--port", "9939",
        "--no-ui",
        "--predict", "64",
    ]
    server = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_until_ready(server)
        print("Server ready; model load excluded from timings.", flush=True)
        timings = []
        for image_path in IMAGE_PATHS:
            start = time.perf_counter()
            observe_payload = {
                "model": MODEL_REF,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {
                            "url": image_data_url(image_path),
                        }},
                        {"type": "text", "text": OBSERVE_PROMPT},
                    ],
                }],
                "temperature": 0,
                "max_tokens": 48,
                "stream": False,
            }
            observe_response = request_json("/v1/chat/completions", observe_payload)
            observation = observe_response["choices"][0]["message"]["content"].strip()

            decide_payload = {
                "model": MODEL_REF,
                "messages": [{
                    "role": "user",
                    "content": DECIDE_PROMPT + observation,
                }],
                "temperature": 0,
                "max_tokens": 16,
                "stream": False,
                "grammar": ACTION_GRAMMAR,
            }
            decide_response = request_json("/v1/chat/completions", decide_payload)
            action_text = decide_response["choices"][0]["message"]["content"]
            elapsed = time.perf_counter() - start
            timings.append(elapsed)
            print(f"\n{image_path.name}: {elapsed:.2f}s", flush=True)
            print(f"  Observation: {observation}", flush=True)
            print(f"  Action: {exact_action(action_text)}", flush=True)

        average = sum(timings) / len(timings)
        print(f"\nAverage two-stage time: {average:.2f}s", flush=True)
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
