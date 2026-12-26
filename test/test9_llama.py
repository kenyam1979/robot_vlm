"""Benchmark three images with one CUDA llama.cpp model load."""

from pathlib import Path
import os
import re
import select
import subprocess
import time

from dotenv import load_dotenv


PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")

LLAMA_BIN = Path(os.getenv(
    "LLAMA_CUDA_BIN",
    "/home/kenyam/tmp/llama.cpp/build-cuda/bin/llama-mtmd-cli",
))
MODEL_REF = os.getenv(
    "LLAMA_CUDA_MODEL",
    "ggml-org/SmolVLM2-256M-Video-Instruct-GGUF:Q4_K_M",
)
IMAGE_PATHS = [PROJECT_DIR / name for name in ("test2.jpg", "test3.jpg", "test4.jpg")]
ACTION_LABELS = ("FOLLOW_PATH", "PASS_LEFT", "PASS_RIGHT", "WAIT", "STOP")
PROMPT = """You are a local navigation assistant.
Inspect the image and choose the safest action around the visible obstacle.
The vehicle width is 0.30 m. The visible left clearance is 0.9 m and the
visible right clearance is 0.5 m. Do not assume unseen space is free.

Return exactly one label and nothing else:
FOLLOW_PATH, PASS_LEFT, PASS_RIGHT, WAIT, or STOP."""
ACTION_GRAMMAR = (
    'root ::= "FOLLOW_PATH" | "PASS_LEFT" | "PASS_RIGHT" | "WAIT" | "STOP"'
)


def log(message: str) -> None:
    print(message, flush=True)


def extract_action(response: str) -> str:
    # The interactive CLI may concatenate the generated label with the
    # echoed prompt (for example: ``WAITInspect ...``). Ignore that echo.
    candidate = response.split("Inspect the image", 1)[0].upper()
    for label in ACTION_LABELS:
        if re.search(rf"(?<![A-Z_]){re.escape(label)}(?![A-Z_])", candidate):
            return label
    return "INVALID_ACTION: no exact action label"


class InteractiveLlama:
    def __init__(self) -> None:
        command = [
            str(LLAMA_BIN),
            "--device", "CUDA0",
            "-ngl", "99",
            "-hf", MODEL_REF,
            "-n", "16",
            "--grammar", ACTION_GRAMMAR,
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        assert self.process.stdin is not None
        assert self.process.stdout is not None
        self.stdin = self.process.stdin
        self.stdout = self.process.stdout
        self.fd = self.stdout.fileno()
        self.buffer = ""
        self.read_until("\n> ", timeout=180)

    def read_until(self, marker: str, timeout: float) -> str:
        deadline = time.monotonic() + timeout
        while marker not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for {marker!r}")
            ready, _, _ = select.select([self.fd], [], [], remaining)
            if not ready:
                raise TimeoutError(f"Timed out waiting for {marker!r}")
            chunk = os.read(self.fd, 4096)
            if not chunk:
                raise RuntimeError("llama.cpp exited before the expected prompt")
            self.buffer += chunk.decode("utf-8", errors="replace")
        end = self.buffer.index(marker) + len(marker)
        output = self.buffer[:end]
        self.buffer = self.buffer[end:]
        return output

    def send(self, text: str) -> None:
        self.stdin.write((text + "\n").encode())
        self.stdin.flush()

    def ask_image(self, image_path: Path) -> tuple[float, str]:
        self.send("/clear")
        self.read_until("\n> ", timeout=10)
        self.send(f"/image {image_path}")
        image_output = self.read_until(" image loaded", timeout=60)
        self.read_until("\n> ", timeout=10)
        start = time.perf_counter()
        self.send(PROMPT)
        response = self.read_until("\n> ", timeout=120)
        elapsed = time.perf_counter() - start
        return elapsed, image_output + response

    def close(self) -> None:
        if self.process.poll() is None:
            self.send("/exit")
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()


def main() -> None:
    if not LLAMA_BIN.is_file():
        raise SystemExit(f"CUDA llama.cpp binary does not exist: {LLAMA_BIN}")
    missing = [str(path) for path in IMAGE_PATHS if not path.is_file()]
    if missing:
        raise SystemExit(f"Images do not exist: {', '.join(missing)}")

    log("=" * 60)
    log("BENCHMARK: three images, one llama.cpp CUDA model load")
    log(f"BINARY: {LLAMA_BIN}")
    log(f"MODEL: {MODEL_REF}")
    log("DEVICE: CUDA0")
    log("IMAGES: test2.jpg, test3.jpg, test4.jpg")
    log("=" * 60)

    runner = InteractiveLlama()
    timings = []
    try:
        for image_path in IMAGE_PATHS:
            elapsed, response = runner.ask_image(image_path)
            action = extract_action(response)
            timings.append(elapsed)
            log(f"{image_path.name}: {elapsed:.2f}s ({1 / elapsed:.4f} Hz)")
            log(f"{image_path.name} action: {action}")
    finally:
        runner.close()

    average = sum(timings) / len(timings)
    log("=" * 60)
    log(f"Average processing time after model load: {average:.2f}s")
    log(f"Average frequency: {1 / average:.4f} Hz")
    log(f"Total image processing time: {sum(timings):.2f}s")


if __name__ == "__main__":
    main()
