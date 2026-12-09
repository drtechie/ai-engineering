"""Does the model need to think before it answers?

Current Claude models decide for themselves whether to think before replying.
The thinking is hidden from us, but we pay for it as output tokens. This file
runs the same tickets with thinking left to the model, turned off, and
replaced by reasoning that we ask for in the prompt.

Run:  uv run --env-file .env book/part-1-foundations/02-prompting-reliably/code/thinking_experiment.py
"""

from harness import run

MODEL = "claude-haiku-5-5"  # the small model, where the difference is visible
OFF = {"thinking": {"type": "disabled"}}

EXPERIMENTS = [
    ("v2_clear", "left to the model", {}),
    ("v2_clear", "thinking off", OFF),
    ("v3_structured", "left to the model", {}),
    ("v3_structured", "thinking off", OFF),
    ("v3_structured", "effort high", {"output_config": {"effort": "high"}}),
    ("v5_reason_first", "thinking off", OFF),
]

if __name__ == "__main__":
    print(f"model: {MODEL}\n")
    print(f"{'prompt':16} {'thinking':18} {'correct':>7} {'well-formed':>11} {'stable':>6} {'thought':>7} {'tokens out':>10}")
    for name, label, extra in EXPERIMENTS:
        result = run(name, MODEL, **extra)
        _, tokens_out = result.tokens_per_call
        print(
            f"{name:16} {label:18} {result.correct:7.0%} {result.well_formed:11.0%} "
            f"{result.stable:6.0%} {result.thought:7.0%} {tokens_out:10.0f}"
        )
