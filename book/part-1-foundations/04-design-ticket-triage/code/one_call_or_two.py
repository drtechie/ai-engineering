"""One call or two? The record and the draft in a single reply, against one call for each.

One call is tempting: the ticket is read once, and there is one request to pay
for and wait for. To try it we add a `draft` field to the end of the schema and
join the two prompts.

What one call cannot do is use the record. With two calls, our code checks the
record first, then picks the policy for that label and sends only that. With
one call the model has not chosen a label yet, so it must be sent every policy.

Run:  uv run --env-file .env book/part-1-foundations/04-design-ticket-triage/code/one_call_or_two.py
"""

import copy
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from draft_checks import check_draft
from policies import NO_DRAFT, POLICIES
from record import SCHEMA, check_meaning, check_shape
from service import DRAFT, RUNS, SMALL, TRIAGE, Handled, ask, handle_all, report, route, save, stopped_early, triage_message
from tickets import RECEIVED, TICKETS, Ticket

# The record first, the draft last: a field can only be helped by what comes before it.
BOTH = copy.deepcopy(SCHEMA)
BOTH["properties"]["draft"] = {"type": "string"}
BOTH["required"] = BOTH["required"] + ["draft"]

ALL_POLICIES = "\n".join(f"{label}: {text}" for label, text in POLICIES.items())
SYSTEM = (
    TRIAGE
    + "\n\ndraft: a reply to the customer, written by these rules. Use an empty string when the label is other.\n\n"
    + DRAFT.replace("Reply with the draft only.", "").strip()
    + "\n\nThe policy for each label:\n" + ALL_POLICIES
)


def handle_in_one_call(ticket_text: str) -> Handled:
    messages = [{"role": "user", "content": triage_message(ticket_text)}]
    text, call, _ = ask("both", SYSTEM, messages, SMALL, 3000, output_config={"format": {"type": "json_schema", "schema": BOTH}})
    early = stopped_early(call)
    if early:
        return Handled(ticket_text, route(None), None, None, early, calls=[call])
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return Handled(ticket_text, route(None), None, None, "the reply is not valid JSON", calls=[call])
    draft = data.pop("draft")
    problems = check_shape(data) or check_meaning(data, ticket_text, RECEIVED)
    if problems:
        return Handled(ticket_text, route(None), None, None, "; ".join(problems), calls=[call])
    done = Handled(ticket_text, route(data), data, None, calls=[call])
    if data["label"] in NO_DRAFT:
        return done
    done.draft_problems = check_draft(draft, ticket_text, data, POLICIES[data["label"]])
    done.draft = None if done.draft_problems else draft.strip()
    return done


def all_in_one_call(tickets: list[Ticket] = TICKETS, runs: int = RUNS) -> list[tuple[Ticket, Handled]]:
    jobs = [ticket for ticket in tickets for _ in range(runs)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(zip(jobs, pool.map(lambda t: handle_in_one_call(t.text), jobs)))


if __name__ == "__main__":
    one = all_in_one_call()
    # One call gets no second try at the draft and two calls get one,
    # so compare the drafts that passed first time.
    report("One call: record and draft together (no second try)", one)
    two = handle_all()
    report("Two calls: record, then draft (one correction allowed)", two)
    if len(sys.argv) > 1:
        save(one, f"{sys.argv[1]}/one-call.jsonl")
        save(two, f"{sys.argv[1]}/two-calls.jsonl")
