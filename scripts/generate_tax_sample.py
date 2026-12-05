#!/usr/bin/env python3
"""Generate the bundled harness-tax sample log
(src/cost_per_task/data/sample_tax.jsonl).

Six agent sessions (task_id identifies the session). In each one a
root agent (gpt-5, agent "main") works six steps: its first call
carries a ~30K-token prefix (system prompt + tool definitions + the
task), and the context grows by roughly 4K tokens per step, nearly
all of it cache-served from the second step on. Twice per session the
root agent spawns a sub-agent (claude-haiku-4-5, agent "researcher")
for a short side task with its own small context. Outputs stay
modest: the shape where the harness around the model, not the
model's own generations, carries the bill.

Designed outcome (deterministic; token sizes jittered by the seeded
RNG): the repeated prefix is the largest bucket, ahead of accumulated
context, sub-agent calls, and new output.

Deterministic: fixed seed, no network. Run:
    python scripts/generate_tax_sample.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 20261203
ROOT_MODEL = "gpt-5"
SUB_MODEL = "claude-haiku-4-5"
SESSIONS = 6
STEPS = 6  # root-agent attempts per session


def main() -> None:
    rng = random.Random(SEED)
    out = (
        Path(__file__).resolve().parent.parent
        / "src/cost_per_task/data/sample_tax.jsonl"
    )
    lines = []
    for session_no in range(1, SESSIONS + 1):
        task_id = f"task-x{session_no:02d}"
        input_tokens = rng.randint(28_000, 32_000)
        previous_input = 0
        for step in range(1, STEPS + 1):
            if step > 1:
                input_tokens += rng.randint(3_500, 4_500)
            cached = (
                0
                if step == 1
                else previous_input - rng.randint(600, 1_400)
            )
            record = {
                "model": ROOT_MODEL,
                "task_id": task_id,
                "success": step == STEPS,
                "input_tokens": input_tokens,
                "output_tokens": rng.randint(300, 700),
                "cached_input_tokens": cached,
                "latency_s": round(rng.uniform(2.5, 6.0), 2),
                "attempts": step,
                "agent": "main",
            }
            lines.append(json.dumps(record))
            previous_input = input_tokens
            if step in (3, 5):
                # A spawned sub-agent handles a short side task,
                # then the root agent carries on.
                sub_input = rng.randint(8_000, 10_000)
                sub_record = {
                    "model": SUB_MODEL,
                    "task_id": task_id,
                    "success": True,
                    "input_tokens": sub_input,
                    "output_tokens": rng.randint(300, 500),
                    "cached_input_tokens": 0,
                    "latency_s": round(rng.uniform(1.0, 3.0), 2),
                    "agent": "researcher",
                }
                lines.append(json.dumps(sub_record))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} records to {out}")


if __name__ == "__main__":
    main()
