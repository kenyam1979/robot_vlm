"""Test structured visual reasoning with LFM2.5-VL-450M."""

import os


os.environ.setdefault(
    "LLAMA_SERVER_MODEL",
    "LiquidAI/LFM2.5-VL-450M-GGUF:Q8_0",
)
os.environ.setdefault("LLAMA_SERVER_PORT", "9938")
os.environ.setdefault(
    "LLAMA_OBSERVE_PROMPT",
    """You are a local navigation assistant.
Inspect the image itself. Do not use fixed or assumed clearance values.
Do not assume unseen space is free.

First identify the visible geometry using exactly this format:
OBSTACLE_POSITION: LEFT, CENTER, RIGHT, or NONE
LEFT_BYPASS: OPEN, BLOCKED, or UNKNOWN
RIGHT_BYPASS: OPEN, BLOCKED, or UNKNOWN

Then select exactly one action using this format:
ACTION: FOLLOW_PATH, PASS_LEFT, PASS_RIGHT, WAIT, or STOP

Decision rules:
- If there is no obstacle, choose FOLLOW_PATH.
- If the path is blocked and neither bypass is visibly safe, choose STOP.
- Choose PASS_LEFT only when the left bypass is visibly open and safe.
- Choose PASS_RIGHT only when the right bypass is visibly open and safe.
- Choose WAIT when the scene is ambiguous or the obstacle is moving.
- Never infer that unseen space is free.""",
)

from test12_llama_server_observe import main


if __name__ == "__main__":
    main()
