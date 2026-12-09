"""A regression check for prompts.

Before a changed prompt replaces the one in use, run the test set on both and
compare. If the new one scores lower, stop. This is the prompt version of
"the tests must pass before we merge".

The score of the prompt in use is kept in baseline.json, next to this file.

Save a baseline:   uv run --env-file .env .../regression_check.py v2_clear --save
Check a change:    uv run --env-file .env .../regression_check.py v3_structured
"""

import json
import sys
from pathlib import Path

from harness import run
from tickets import TICKETS

MODEL = "claude-haiku-5-5"
BASELINE = Path(__file__).parent / "baseline.json"
ALLOWED_DROP = 0.03  # runs differ a little from each other; see the chapter


def main() -> int:
    name = sys.argv[1]
    result = run(name, MODEL)
    score = {"prompt": name, "model": MODEL, "tickets": len(TICKETS), "correct": round(result.correct, 3)}

    if "--save" in sys.argv:
        BASELINE.write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")
        print(f"Saved baseline: {name} is {result.correct:.0%} correct on {len(TICKETS)} tickets.")
        return 0

    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    print(f"In use:    {baseline['prompt']:15} {baseline['correct']:.0%} correct")
    print(f"Candidate: {name:15} {result.correct:.0%} correct")
    if baseline["tickets"] != len(TICKETS):
        print("The test set changed since the baseline was saved. Save a new baseline first.")
        return 1
    if result.correct < baseline["correct"] - ALLOWED_DROP:
        print("FAIL: the candidate is worse. Tickets it got wrong:")
        for ticket, label, replies in result.misses():
            print(f"  wanted {label:9} got {sorted(set(reply[:20] for reply in replies))}  {ticket[:60]}")
        return 1
    print("PASS: the candidate is at least as good.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
