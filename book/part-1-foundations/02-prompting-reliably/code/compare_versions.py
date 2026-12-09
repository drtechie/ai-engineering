"""Run every prompt version on two models and print one table.

Run:  uv run --env-file .env book/part-1-foundations/02-prompting-reliably/code/compare_versions.py
"""

from harness import run

VERSIONS = ["v1_bare", "v2_clear", "v3_structured", "v4_examples"]
MODELS = ["claude-opus-5-5", "claude-haiku-5-5"]

if __name__ == "__main__":
    for model in MODELS:
        print(f"\n{model}")
        print(f"  {'prompt':15} {'correct':>7} {'right idea':>10} {'well-formed':>11} {'stable':>6} {'tokens in':>9} {'tokens out':>10}")
        for name in VERSIONS:
            result = run(name, model)
            tokens_in, tokens_out = result.tokens_per_call
            print(
                f"  {name:15} {result.correct:7.0%} {result.right_idea:10.0%} {result.well_formed:11.0%} "
                f"{result.stable:6.0%} {tokens_in:9.0f} {tokens_out:10.0f}"
            )
