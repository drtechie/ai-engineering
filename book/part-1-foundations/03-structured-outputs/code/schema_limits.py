"""What the API's schema support will not do, and what a new schema costs.

Part 1 sends schemas that use common JSON Schema features and prints whether
the API accepts them. Part 2 looks at two that were accepted and checks whether
the reply really obeys them. Part 3 times the first request with a schema the
API has never seen against later requests with the same schema.

Run:  uv run --env-file .env book/part-1-foundations/03-structured-outputs/code/schema_limits.py
"""

import copy
import json
import time
import uuid

import anthropic

from harness import SMALL, SYSTEM, ask, json_format, short, user_message
from record import SCHEMA
from tickets import TICKETS


def changed(path: list[str], value) -> dict:
    schema = copy.deepcopy(SCHEMA)
    node = schema
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return schema


TREE = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "children": {"type": "array", "items": {"$ref": "#"}}},
    "required": ["name", "children"],
    "additionalProperties": False,
}

TRIES = [
    ("our schema, unchanged", SCHEMA),
    ("a number with a minimum", changed(["properties", "refund_amount"], {"type": "number", "minimum": 0})),
    ("a string with a maximum length", changed(["properties", "summary"], {"type": "string", "maxLength": 80})),
    ("a string with a pattern", changed(["properties", "invoice_numbers", "items"],
                                        {"type": "string", "pattern": "^INV-[0-9]{4}$"})),
    ("a list with a maximum size", changed(["properties", "invoice_numbers"],
                                           {"type": "array", "items": {"type": "string"}, "maxItems": 3})),
    ("extra fields allowed", changed(["additionalProperties"], True)),
    ("a field that is not required", changed(["required"], SCHEMA["required"][:-1])),
    ("a schema that contains itself", TREE),
]

def timed(schema: dict | None, user: str) -> float:
    extra = {"output_config": json_format(schema)} if schema else {}
    started = time.perf_counter()
    ask(SYSTEM, user, SMALL, thinking={"type": "disabled"}, **extra)
    return time.perf_counter() - started


if __name__ == "__main__":
    user = user_message(next(t for t in TICKETS if "A-17" in t.text))
    print("Part 1: which schemas does the API accept?\n")
    for name, schema in TRIES:
        try:
            ask(SYSTEM, user, SMALL, output_config=json_format(schema))
            print(f"  accepted  {name}")
        except anthropic.BadRequestError as error:
            print(f"  REJECTED  {name}\n            {short(error.message.split(' (request_id')[0], 150)}")

    print("\nPart 2: accepted is not the same as enforced\n")
    off = {"thinking": {"type": "disabled"}}
    schema = changed(["properties", "summary"], {"type": "string", "maxLength": 10})
    summary = json.loads(ask(SYSTEM, user, SMALL, output_config=json_format(schema), **off).text)["summary"]
    print(f"  summary limited to 10 characters. The model wrote {len(summary)}:\n    {summary!r}")
    schema = changed(["properties", "invoice_numbers", "items"], {"type": "string", "pattern": "^INV-[0-9]{4}$"})
    numbers = json.loads(ask(SYSTEM, user, SMALL, output_config=json_format(schema), **off).text)["invoice_numbers"]
    print(f"  invoice numbers must look like INV-0000. The ticket names A-17. The model wrote:\n    {numbers!r}")

    print("\nPart 3: the first request with a new schema\n")
    for attempt in range(3):
        # A field nobody has sent before makes this a schema the API has not seen.
        schema = copy.deepcopy(SCHEMA)
        schema["properties"]["x" + uuid.uuid4().hex[:8]] = {"type": "string", "enum": [uuid.uuid4().hex for _ in range(30)]}
        schema["required"] = list(schema["properties"])
        times = [timed(schema, user) for _ in range(4)]
        print(f"  new schema {attempt + 1}: first request {times[0]:.1f}s, the next three "
              + ", ".join(f"{t:.1f}s" for t in times[1:]))
    print("  no schema at all: " + ", ".join(f"{timed(None, user):.1f}s" for _ in range(4)))
