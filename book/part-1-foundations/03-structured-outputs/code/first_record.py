"""The smallest version: one ticket, one schema, one record.

Run:  uv run --env-file .env book/part-1-foundations/03-structured-outputs/code/first_record.py
"""

import json

from harness import SMALL, SYSTEM, client, json_format, user_message
from record import SCHEMA
from tickets import TICKETS

ticket = TICKETS[4]
response = client.messages.create(
    model=SMALL, max_tokens=2000, system=SYSTEM,
    messages=[{"role": "user", "content": user_message(ticket)}],
    output_config=json_format(SCHEMA),
)
text = "".join(block.text for block in response.content if block.type == "text")
print(ticket.text)
print(json.dumps(json.loads(text), indent=2))
