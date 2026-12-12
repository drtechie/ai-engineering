"""Does the order of the fields matter?

The model writes a JSON object from left to right, one token at a time. A field
it has already written is context for the next one. So a "reasoning" field can
only help the label if it comes before the label.

We switch hidden thinking off, so that the only reasoning is the one in the
field, and try three schemas: no reasoning field, reasoning first, reasoning last.

Run:  uv run --env-file .env book/part-1-foundations/03-structured-outputs/code/reason_first.py
"""

from harness import HEADER, SMALL, SYSTEM, json_format, row, run
from record import SCHEMA, SCORED, check_shape

REASONING = {"type": "string"}
RULE = "\n\nreasoning: two or three sentences that work out the label and the other fields."


def with_reasoning(first: bool) -> dict:
    fields = dict(SCHEMA["properties"])
    fields = {"reasoning": REASONING, **fields} if first else {**fields, "reasoning": REASONING}
    return {**SCHEMA, "properties": fields, "required": list(fields)}


def shape(data) -> list[str]:
    """The usual check, ignoring the extra field."""
    if isinstance(data, dict):
        data = {key: value for key, value in data.items() if key != "reasoning"}
    return check_shape(data)


SCHEMAS = [
    ("no reasoning field", SYSTEM, SCHEMA),
    ("reasoning first", SYSTEM + RULE, with_reasoning(first=True)),
    ("reasoning last", SYSTEM + RULE, with_reasoning(first=False)),
]

if __name__ == "__main__":
    print("thinking switched off\n" + HEADER)
    for name, system, schema in SCHEMAS:
        result = run(name, system, SMALL, runs=5, shape=shape,
                     thinking={"type": "disabled"}, output_config=json_format(schema))
        print(row(result), flush=True)
        print("    order of the keys in a reply:", list(result.checked[0][0].data))
        print("    per field:", ", ".join(f"{n} {result.field_accuracy(n):.0%}" for n in SCORED))
    result = run("no reasoning field, thinking left on", SYSTEM, SMALL, runs=5,
                 output_config=json_format(SCHEMA))
    print(row(result))
    print("    per field:", ", ".join(f"{n} {result.field_accuracy(n):.0%}" for n in SCORED))
