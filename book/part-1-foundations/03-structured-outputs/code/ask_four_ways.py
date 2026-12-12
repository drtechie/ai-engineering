"""Four ways to ask for the same record, on two models.

The rules for each field are the same every time. Only the way we ask for the
format changes:

  1. say nothing about the format
  2. ask for JSON in the prompt, and name the fields
  3. also show an example of the JSON we want
  4. give the API a schema and let it hold the model to it

Run:  uv run --env-file .env book/part-1-foundations/03-structured-outputs/code/ask_four_ways.py
"""

from collections import Counter

from harness import BIG, HEADER, SMALL, SYSTEM, details, json_format, row, run
from record import FIELDS, SCHEMA

ASK = "\n\nReply with a JSON object with these fields: " + ", ".join(FIELDS) + "."

EXAMPLE = ASK + """ For example:

{"label": "billing", "summary": "The customer wants a duplicate charge refunded.", "refund_requested": true, "refund_amount": 29, "invoice_numbers": [], "happened_on": "2026-11-03"}

Reply with the JSON object only."""

WAYS = [
    ("1. format not mentioned", SYSTEM, {}),
    ("2. JSON asked for in the prompt", SYSTEM + ASK, {}),
    ("3. JSON asked for, with an example", SYSTEM + EXAMPLE, {}),
    ("4. schema enforced by the API", SYSTEM, {"output_config": json_format(SCHEMA)}),
]

if __name__ == "__main__":
    for model in (BIG, SMALL):
        print(f"\n{model}\n{HEADER}")
        results = []
        for name, system, extra in WAYS:
            results.append(run(name, system, model, **extra))
            print(row(results[-1]), flush=True)
        for result in results[:3]:
            replies = result.every()
            fenced = sum(c.fenced for c in replies)
            reasons = Counter(c.shape[0] for c in replies if not c.usable)
            print(f"\n{result.name}: {fenced} of {len(replies)} replies were JSON inside a code fence")
            for reason, count in reasons.most_common(4):
                print(f"  {count:3} x {reason}")
            details(result, limit=3)
