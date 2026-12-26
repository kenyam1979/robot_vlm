"""Test image observation followed by action generation via llama-server."""

from pathlib import Path
import base64
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request

from dotenv import load_dotenv


PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")
SERVER_BIN = Path(os.getenv(
    "LLAMA_SERVER_BIN",
    "/home/kenyam/tmp/llama.cpp/build-cuda/bin/llama-server",
))
MODEL_REF = os.getenv(
    "LLAMA_SERVER_MODEL",
    "ggml-org/SmolVLM2-256M-Video-Instruct-GGUF:Q4_K_M",
)
HOST = "127.0.0.1"
PORT = 9933
BASE_URL = f"http://{HOST}:{PORT}"
IMAGE_PATHS = [PROJECT_DIR / name for name in ("test2.jpg", "test3.jpg", "test4.jpg")]
PROMPT = """You are a local navigation assistant.
Inspect the image carefully. Do not assume unseen space is free.
The vehicle width is 0.30 m.

First write exactly one short observation about the visible obstacle and the
visible free space on the left and right.
Then choose the safest action based on the image and observation.

Use exactly this format:
OBSERVATION: <one short sentence>
ACTION: <one label>

The ACTION label must be exactly one of:
FOLLOW_PATH, PASS_LEFT, PASS_RIGHT, WAIT, STOP"""
PROMPT = os.getenv("LLAMA_OBSERVE_PROMPT", PROMPT)
ACTION_LABELS = ("FOLLOW_PATH", "PASS_LEFT", "PASS_RIGHT", "WAIT", "STOP")
OUTPUT_TOKENS = int(os.getenv("LLAMA_OBSERVE_MAX_TOKENS", "64"))


def image_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def request_json(path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data else "GET",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_until_ready(server: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError("llama-server exited before becoming ready")
        try:
            request_json("/health")
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(0.5)
    raise TimeoutError("Timed out waiting for llama-server")


def extract_action(text: str) -> str:
    match = re.search(
        r"ACTION\s*:\s*(FOLLOW_PATH|PASS_LEFT|PASS_RIGHT|WAIT|STOP)",
        text.upper(),
    )
    return match.group(1) if match else "INVALID_ACTION"


def main() -> None:
    if not SERVER_BIN.is_file():
        raise SystemExit(f"Server does not exist: {SERVER_BIN}")
    missing = [str(path) for path in IMAGE_PATHS if not path.is_file()]
    if missing:
        raise SystemExit(f"Images do not exist: {', '.join(missing)}")

    command = [
        str(SERVER_BIN),
        "--device", "CUDA0",
        "--n-gpu-layers", "99",
        "-hf", MODEL_REF,
        "--host", HOST,
        "--port", str(PORT),
        "--no-ui",
        "--predict", str(OUTPUT_TOKENS),
    ]
    server = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    server_logs: list[str] = []

    def collect_logs() -> None:
        assert server.stdout is not None
        for line in server.stdout:
            server_logs.append(line.decode("utf-8", errors="replace").rstrip())

    threading.Thread(target=collect_logs, daemon=True).start()
    try:
        wait_until_ready(server)
        print("Server ready; model load excluded from timings.", flush=True)
        for image_path in IMAGE_PATHS:
            payload = {
                "model": MODEL_REF,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {
                            "url": image_data_url(image_path),
                        }},
                        {"type": "text", "text": PROMPT},
                    ],
                }],
                "temperature": 0,
                "max_tokens": OUTPUT_TOKENS,
                "stream": False,
            }
            start = time.perf_counter()
            response = request_json("/v1/chat/completions", payload)
            elapsed = time.perf_counter() - start
            content = response["choices"][0]["message"]["content"].strip()
            print(f"\n{image_path.name}: {elapsed:.2f}s", flush=True)
            print(f"Raw response: {content}", flush=True)
            print(f"Action label: {extract_action(content)}", flush=True)
    except Exception:
        print("--- llama-server log tail ---", flush=True)
        for line in server_logs[-30:]:
            print(line, flush=True)
        raise
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()
