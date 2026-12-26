"""Benchmark three images through a persistent CUDA llama.cpp server."""

from pathlib import Path
import base64
import json
import os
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
MODEL_FILE = os.getenv("LLAMA_SERVER_MODEL_FILE", "")
MMPROJ_FILE = os.getenv("LLAMA_SERVER_MMPROJ_FILE", "")
HOST = os.getenv("LLAMA_SERVER_HOST", "127.0.0.1")
PORT = int(os.getenv("LLAMA_SERVER_PORT", "9931"))
GPU_LAYERS = os.getenv("LLAMA_SERVER_GPU_LAYERS", "99")
BASE_URL = f"http://{HOST}:{PORT}"
IMAGE_PATHS = [PROJECT_DIR / name for name in ("test2.jpg", "test3.jpg", "test4.jpg")]
ACTION_LABELS = ("FOLLOW_PATH", "PASS_LEFT", "PASS_RIGHT", "WAIT", "STOP")
PROMPT = """You are a local navigation assistant.
Inspect the image and choose the safest action around the visible obstacle.
The vehicle width is 0.30 m. The visible left clearance is 0.9 m and the
visible right clearance is 0.5 m. Do not assume unseen space is free.

Return exactly one label and nothing else:
FOLLOW_PATH, PASS_LEFT, PASS_RIGHT, WAIT, or STOP."""
PROMPT = os.getenv("LLAMA_SERVER_PROMPT", PROMPT)
ACTION_GRAMMAR = (
    'root ::= "FOLLOW_PATH" | "PASS_LEFT" | "PASS_RIGHT" | "WAIT" | "STOP"'
)


def log(message: str) -> None:
    print(message, flush=True)


def image_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def exact_action(text: str) -> str:
    candidate = text.strip().upper().replace("-", "_")
    return candidate if candidate in ACTION_LABELS else f"INVALID_ACTION: {text.strip()}"


def request_json(path: str, payload: dict | None = None) -> dict:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers=headers,
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"HTTP {error.code} for {path}: {detail}"
        ) from error


def wait_until_ready(server: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError("llama-server exited before becoming ready")
        try:
            request_json("/health")
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError, RuntimeError):
            time.sleep(0.5)
    raise TimeoutError("Timed out waiting for llama-server health")


def main() -> None:
    if not SERVER_BIN.is_file():
        raise SystemExit(f"CUDA llama-server does not exist: {SERVER_BIN}")
    for name, filename in (("model", MODEL_FILE), ("mmproj", MMPROJ_FILE)):
        if filename and not Path(filename).is_file():
            raise SystemExit(f"{name} file does not exist: {filename}")
    missing = [str(path) for path in IMAGE_PATHS if not path.is_file()]
    if missing:
        raise SystemExit(f"Images do not exist: {', '.join(missing)}")

    command = [
        str(SERVER_BIN),
        "--device", "CUDA0",
        "--n-gpu-layers", GPU_LAYERS,
    ]
    if MODEL_FILE:
        command.extend(["-m", MODEL_FILE])
        if MMPROJ_FILE:
            command.extend(["--mmproj", MMPROJ_FILE])
    else:
        command.extend(["-hf", MODEL_REF])
    command.extend([
        "--host", HOST,
        "--port", str(PORT),
        "--no-ui",
        "--predict", "16",
    ])
    log("=" * 60)
    log("BENCHMARK: llama-server CUDA, one model load")
    log(f"SERVER: {SERVER_BIN}")
    log(f"MODEL: {MODEL_REF}")
    log(f"URL: {BASE_URL}")
    log("IMAGES: test2.jpg, test3.jpg, test4.jpg")
    log("=" * 60)

    server = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    server_logs: list[str] = []

    def collect_logs() -> None:
        assert server.stdout is not None
        for raw_line in server.stdout:
            server_logs.append(raw_line.decode("utf-8", errors="replace").rstrip())

    log_thread = threading.Thread(target=collect_logs, daemon=True)
    log_thread.start()
    timings = []
    try:
        wait_until_ready(server)
        log("Server ready; model load excluded from timing.")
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
                "max_tokens": 16,
                "stream": False,
                "grammar": ACTION_GRAMMAR,
            }
            start = time.perf_counter()
            response = request_json("/v1/chat/completions", payload)
            elapsed = time.perf_counter() - start
            content = response["choices"][0]["message"]["content"]
            timings.append(elapsed)
            log(f"{image_path.name}: {elapsed:.2f}s ({1 / elapsed:.4f} Hz)")
            log(f"{image_path.name} raw: {content!r}")
            log(f"{image_path.name} action: {exact_action(content)}")
    except Exception:
        if server_logs:
            log("--- llama-server log tail ---")
            for line in server_logs[-30:]:
                log(line)
        raise
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()

    average = sum(timings) / len(timings)
    log("=" * 60)
    log(f"Average processing time after model load: {average:.2f}s")
    log(f"Average frequency: {1 / average:.4f} Hz")
    log(f"Total image processing time: {sum(timings):.2f}s")


if __name__ == "__main__":
    main()
