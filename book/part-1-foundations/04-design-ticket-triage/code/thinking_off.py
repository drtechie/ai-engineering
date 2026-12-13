"""Thinking on or off? The same service with the small model's thinking turned off.

Both models think before they answer unless told otherwise, and thinking is
billed as output tokens, the expensive kind. A record is about 90 tokens and a
draft about 110. If the model spends 150 more on thinking each time, thinking
is most of what we pay for.

The small model lets us turn it off. The large one does not.

Run:  uv run --env-file .env book/part-1-foundations/04-design-ticket-triage/code/thinking_off.py
"""

import sys

from service import handle_all, report, save

OFF = {"thinking": {"type": "disabled"}}

if __name__ == "__main__":
    on = handle_all()
    report("Small model, thinking on (the default)", on)
    off = handle_all(**OFF)
    report("Small model, thinking off", off)
    if len(sys.argv) > 1:
        save(on, f"{sys.argv[1]}/thinking-on.jsonl")
        save(off, f"{sys.argv[1]}/thinking-off.jsonl")
