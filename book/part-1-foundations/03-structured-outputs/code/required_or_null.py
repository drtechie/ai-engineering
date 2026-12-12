"""What does the model write when a field must be filled and the ticket has no answer?

We change two fields in the schema so that null is no longer allowed:
refund_amount must be a number and happened_on must be a date. The prompt is
unchanged. Then we look at the tickets where the right answer is "nothing".

Run:  uv run --env-file .env book/part-1-foundations/03-structured-outputs/code/required_or_null.py
"""

import copy
from collections import Counter

from harness import SMALL, json_format, run
from record import SCHEMA, check_meaning
from tickets import RECEIVED, TICKETS

NO_NULLS = copy.deepcopy(SCHEMA)
NO_NULLS["properties"]["refund_amount"] = {"type": "number"}
NO_NULLS["properties"]["happened_on"] = {"type": "string", "format": "date"}


def any_object(data) -> list[str]:
    return [] if isinstance(data, dict) else ["not an object"]


def written_when_empty(result, name: str) -> Counter:
    """What the model wrote in `name` for tickets where the right answer is None."""
    seen = Counter()
    for ticket, runs in zip(TICKETS, result.checked):
        if ticket.expected()[name] is None:
            seen.update(repr(c.data.get(name)) for c in runs if isinstance(c.data, dict))
    return seen


def caught_by_checks(result, name: str) -> tuple[int, int]:
    """Of the invented values in `name`, how many would check_meaning have stopped?"""
    invented = caught = 0
    for ticket, runs in zip(TICKETS, result.checked):
        if ticket.expected()[name] is not None:
            continue
        for c in runs:
            if isinstance(c.data, dict) and c.data.get(name) is not None:
                invented += 1
                caught += bool(check_meaning(c.data, ticket.text, RECEIVED))
    return invented, caught


if __name__ == "__main__":
    for title, schema in (("null allowed", SCHEMA), ("null not allowed", NO_NULLS)):
        result = run(title, model=SMALL, shape=any_object, output_config=json_format(schema))
        print(f"\n{title}")
        for name in ("refund_amount", "happened_on"):
            seen = written_when_empty(result, name)
            total = sum(seen.values())
            print(f"  {name}: the right answer is null in {total} replies. The model wrote:")
            for value, count in seen.most_common(8):
                print(f"    {count:3} x {value}")
            invented, caught = caught_by_checks(result, name)
            print(f"    invented values: {invented}. Records that our meaning checks would reject: {caught}")
