"""The same record with Pydantic, the library most Python teams use for this.

We write the record once, as a class. The SDK turns the class into a JSON
Schema for the API, and turns the reply back into an object of that class.
Rules the API cannot enforce, such as "more than zero", are checked on our
side when the reply arrives.

Run:  uv run --env-file .env book/part-1-foundations/03-structured-outputs/code/with_pydantic.py
"""

import datetime
from typing import Literal

import anthropic
from pydantic import BaseModel, Field, ValidationError, model_validator

from harness import SMALL, SYSTEM, user_message
from tickets import TICKETS

client = anthropic.Anthropic()


class TicketRecord(BaseModel):
    label: Literal["urgent", "retention", "billing", "account", "bug", "feature", "other"]
    summary: str
    refund_requested: bool
    refund_amount: float | None = Field(gt=0)      # a number above zero, or null
    invoice_numbers: list[str]
    happened_on: datetime.date | None              # a real date object, not a string

    @model_validator(mode="after")
    def amount_needs_a_request(self):
        if self.refund_amount is not None and not self.refund_requested:
            raise ValueError("refund_amount is set but refund_requested is false")
        return self


if __name__ == "__main__":
    ticket = TICKETS[4]
    response = client.messages.parse(
        model=SMALL, max_tokens=2000, system=SYSTEM,
        messages=[{"role": "user", "content": user_message(ticket)}],
        output_format=TicketRecord,
    )
    record = response.parsed_output
    print(ticket.text)
    print(repr(record))
    print("the date is a", type(record.happened_on).__name__, "and the amount is a", type(record.refund_amount).__name__)

    print("\nThe same class also checks data that did not come from the API:")
    # Pydantic runs the "after" check only when every field passed on its own.
    # So the first record shows field errors, and the second the agreement check.
    bad_fields = {"label": "Billing", "summary": "x", "refund_requested": False,
                  "refund_amount": -5, "invoice_numbers": [], "happened_on": "2026-02-30"}
    bad_agreement = {"label": "billing", "summary": "x", "refund_requested": False,
                     "refund_amount": 29, "invoice_numbers": [], "happened_on": None}
    for bad in (bad_fields, bad_agreement):
        try:
            TicketRecord.model_validate(bad)
        except ValidationError as error:
            for problem in error.errors():
                print(f"  {'.'.join(map(str, problem['loc'])) or 'record'}: {problem['msg']}")
