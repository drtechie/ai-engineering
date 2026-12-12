"""A schema does not help if the reply is cut off before it ends.

max_tokens is a hard limit on the reply. When the model reaches it, the reply
stops in the middle of the JSON. Hidden thinking counts toward the same limit.

Run:  uv run --env-file .env book/part-1-foundations/03-structured-outputs/code/cut_off.py
"""

from collections import Counter

from harness import SMALL, SYSTEM, ask, json_format, parse, short, user_message
from record import SCHEMA
from tickets import TICKETS

SAMPLE = TICKETS[:12]

if __name__ == "__main__":
    print(f"{'max_tokens':>10}  {'thinking':10}{'parses':>8}   stop reasons")
    last = None
    for thinking in ("left on", "off"):
        extra = {} if thinking == "left on" else {"thinking": {"type": "disabled"}}
        for limit in (50, 150, 400, 2000):
            replies = [ask(SYSTEM, user_message(t), SMALL, max_tokens=limit,
                           output_config=json_format(SCHEMA), **extra) for t in SAMPLE]
            ok = sum(parse(r.text) is not None for r in replies)
            reasons = dict(Counter(r.stop_reason for r in replies))
            print(f"{limit:>10}  {thinking:10}{ok:>5}/{len(replies)}   {reasons}", flush=True)
            if limit == 50 and thinking == "off":
                last = replies[0]
    print(f"\nA reply cut off at 50 tokens:\n  {short(last.text, 200)!r}")
