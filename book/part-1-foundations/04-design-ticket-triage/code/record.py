"""The record we want for each ticket, and two kinds of check, written from scratch.

check_shape   is this the right kind of thing? Right keys, right types, a known label.
check_meaning could these values be true for this ticket? A schema cannot ask that.

Both return a list of problems in plain English. An empty list means "passed".
"""

import datetime
import math

from tickets import LABELS

# The same record as a JSON Schema. The API can hold the model to this.
SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": LABELS},
        "summary": {"type": "string"},
        "refund_requested": {"type": "boolean"},
        "refund_amount": {"anyOf": [{"type": "number"}, {"type": "null"}]},
        "invoice_numbers": {"type": "array", "items": {"type": "string"}},
        "happened_on": {"anyOf": [{"type": "string", "format": "date"}, {"type": "null"}]},
    },
    "required": ["label", "summary", "refund_requested", "refund_amount", "invoice_numbers", "happened_on"],
    "additionalProperties": False,
}

FIELDS = list(SCHEMA["properties"])
SCORED = [name for name in FIELDS if name != "summary"]  # a summary has no single right answer


def is_number(value) -> bool:
    # In Python, True is an int. We do not want true to pass as an amount.
    # Python's json.loads also accepts NaN and Infinity, which are not amounts.
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_date(value) -> bool:
    try:
        return isinstance(value, str) and len(value) == 10 and bool(datetime.date.fromisoformat(value))
    except ValueError:
        return False


def check_shape(data) -> list[str]:
    """Check keys and types by hand. This is what a schema validator does for us."""
    if not isinstance(data, dict):
        return [f"expected an object, got {type(data).__name__}"]
    problems = []
    for name in FIELDS:
        if name not in data:
            problems.append(f"{name} is missing")
    for name in data:
        if name not in FIELDS:
            problems.append(f"{name} is not a field we know")
    if problems:
        return problems

    if data["label"] not in LABELS:
        problems.append(f"label is {data['label']!r}, which is not one of {LABELS}")
    if not isinstance(data["summary"], str):
        problems.append("summary must be a string")
    if not isinstance(data["refund_requested"], bool):
        problems.append(f"refund_requested must be true or false, got {data['refund_requested']!r}")
    if data["refund_amount"] is not None and not is_number(data["refund_amount"]):
        problems.append(f"refund_amount must be a number or null, got {data['refund_amount']!r}")
    numbers = data["invoice_numbers"]
    if not isinstance(numbers, list) or not all(isinstance(n, str) for n in numbers):
        problems.append(f"invoice_numbers must be a list of strings, got {numbers!r}")
    if data["happened_on"] is not None and not is_date(data["happened_on"]):
        problems.append(f"happened_on must be a date like 2026-11-18 or null, got {data['happened_on']!r}")
    return problems


def check_meaning(data: dict, ticket_text: str, received: str) -> list[str]:
    """Checks that need the ticket itself. Call this only on data that passed check_shape."""
    problems = []
    for number in data["invoice_numbers"]:
        if number not in ticket_text:
            problems.append(f"invoice number {number!r} does not appear in the ticket; copy it exactly as written")
    amount = data["refund_amount"]
    if amount is not None and amount <= 0:
        problems.append(f"refund_amount is {amount}, but a refund must be more than zero; use null if no figure is given")
    if amount is not None and not data["refund_requested"]:
        problems.append("refund_amount is set but refund_requested is false")
    day = data["happened_on"]
    if day is not None:
        gap = (datetime.date.fromisoformat(received) - datetime.date.fromisoformat(day)).days
        if gap < 0:
            problems.append(f"happened_on is {day}, which is after the day the ticket was received ({received})")
        elif gap > 365:
            problems.append(f"happened_on is {day}, more than a year before the ticket was received ({received})")
    return problems


def same(name: str, got, want) -> bool:
    """Is one field of a reply equal to the expected value?"""
    if name == "refund_amount" and got is not None and want is not None:
        return is_number(got) and abs(got - want) < 0.005
    if name == "invoice_numbers":
        return isinstance(got, list) and sorted(map(str, got)) == sorted(want)
    return got == want
