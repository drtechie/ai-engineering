"""The finished component: one ticket in, one label or None out.

Run:  uv run --env-file .env book/part-1-foundations/02-prompting-reliably/code/classify.py "refund"
"""

import sys

from harness import ask, fill, load_prompt
from tickets import LABELS

PROMPT = "v2_clear"  # going back to an older version means changing this line
MODEL = "claude-haiku-5-5"


def classify(ticket: str) -> str | None:
    """A label our program can store, or None: a person should sort this one."""
    system, template = load_prompt(PROMPT)
    reply = ask(system, fill(template, ticket), MODEL)
    print(f"prompt={PROMPT} model={MODEL} stop={reply.stop_reason} out={reply.output_tokens}", file=sys.stderr)
    if reply.stop_reason != "end_turn" or reply.text not in LABELS:
        return None
    return reply.text


if __name__ == "__main__":
    print(classify(sys.argv[1]))
