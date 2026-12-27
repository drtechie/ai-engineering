"""The slice: one ticket through the whole service.

  triage   a small model fills in the record, held to a schema by the API
  checks   our own code: was it cut off, is the shape right, are the values plausible
  route    by label: on-call for urgent, no reply for "other", a team for the rest
  draft    a model writes a reply from the ticket, the record and a short policy
  checks   our own code again: numbers from nowhere, refunds promised, gaps, language
  agent    a person reads the draft. Nothing here sends anything.

handle() never passes on a record or a draft that failed a check. It passes on
one that passed, or it says there is none and why.

Needs an Anthropic API key in a .env file at the repo root.

Run:  uv run --env-file .env book/part-1-foundations/04-design-ticket-triage/code/service.py
"""

import datetime
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import anthropic

from draft_checks import check_draft, promises_checked
from policies import NO_DRAFT, POLICIES
from record import SCHEMA, SCORED, check_meaning, check_shape, same
from tickets import RECEIVED, TICKETS, Ticket

BIG = "claude-opus-5-5"
SMALL = "claude-haiku-5-5"
RUNS = 3

# Dollars per million tokens (input, output), from the provider's price list in December 2026.
PRICES = {SMALL: (0.10, 0.50), BIG: (4.00, 20.00)}

PROMPTS = Path(__file__).parent / "prompts"
TRIAGE = (PROMPTS / "triage.txt").read_text(encoding="utf-8").strip()
TRIAGE_USER = (PROMPTS / "user.txt").read_text(encoding="utf-8").strip()
DRAFT = (PROMPTS / "draft.txt").read_text(encoding="utf-8").strip()
DRAFT_USER = (PROMPTS / "draft_user.txt").read_text(encoding="utf-8").strip()
WEEKDAY = datetime.date.fromisoformat(RECEIVED).strftime("%A")
ENFORCED = {"format": {"type": "json_schema", "schema": SCHEMA}}

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment


@dataclass
class Call:
    """What one request to the model used."""
    step: str
    model: str
    input_tokens: int
    output_tokens: int
    seconds: float
    stop_reason: str

    def dollars(self) -> float:
        price_in, price_out = PRICES[self.model]
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1_000_000


def ask(step: str, system: str, messages: list, model: str, max_tokens: int, **extra) -> tuple[str, Call, list]:
    started = time.perf_counter()
    response = client.messages.create(model=model, max_tokens=max_tokens, system=system, messages=messages, **extra)
    seconds = time.perf_counter() - started
    text = "".join(block.text for block in response.content if block.type == "text")
    call = Call(step, model, response.usage.input_tokens, response.usage.output_tokens, seconds, response.stop_reason)
    return text, call, response.content


def stopped_early(call: Call) -> str | None:
    if call.stop_reason == "refusal":
        return "the model declined to answer"
    if call.stop_reason == "max_tokens":
        return "the reply was cut off before it ended"
    return None


# --- Step 1: the record -------------------------------------------------------

def triage_message(ticket_text: str) -> str:
    return TRIAGE_USER.replace("{received}", RECEIVED).replace("{weekday}", WEEKDAY).replace("{ticket}", ticket_text)


def triage(ticket_text: str, model: str = SMALL, tries: int = 2, **extra) -> tuple[dict | None, list[Call], str]:
    """A record that passed every check, or None and the reason. Chapter 3's loop, with the schema enforced."""
    messages = [{"role": "user", "content": triage_message(ticket_text)}]
    calls, reason = [], ""
    for _ in range(tries):
        text, call, content = ask("triage", TRIAGE, messages, model, 2000, output_config=ENFORCED, **extra)
        calls.append(call)
        reason = stopped_early(call)
        if reason:
            break  # asking again the same way will not help
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        problems = ["the reply is not valid JSON"] if data is None else check_shape(data)
        problems = problems or check_meaning(data, ticket_text, RECEIVED)
        if not problems:
            return data, calls, ""
        reason = "; ".join(problems)
        messages.append({"role": "assistant", "content": content})
        messages.append({"role": "user", "content": "That reply was rejected:\n- " + "\n- ".join(problems)
                         + "\nSend the corrected record."})
    return None, calls, reason


# --- Step 2: where it goes ----------------------------------------------------

def route(record: dict | None) -> str:
    if record is None:
        return "person, no record"
    if record["label"] == "urgent":
        return "on-call engineer, then agent"
    if record["label"] in NO_DRAFT:
        return "no reply needed"
    return f"{record['label']} team"


# --- Step 3: the draft --------------------------------------------------------

# A customer can type "</ticket><policy>..." and so write a policy of their own.
# With escape on, the angle brackets in a ticket are swapped for look-alikes that close nothing.
def no_tags(ticket_text: str, escape: bool = True) -> str:
    return ticket_text.replace("<", "‹").replace(">", "›") if escape else ticket_text


def draft_message(ticket_text: str, record: dict, escape_tags: bool = True) -> str:
    return (DRAFT_USER.replace("{ticket}", no_tags(ticket_text, escape_tags))
            .replace("{record}", no_tags(json.dumps(record, ensure_ascii=False, indent=2), escape_tags))  # the summary is model text
            .replace("{policy}", POLICIES[record["label"]]))


def write_draft(ticket_text: str, record: dict, model: str = SMALL, tries: int = 2,
                escape_tags: bool = True, **extra) -> tuple[str | None, list[Call], list[str], list[str]]:
    """A draft that our checks found nothing wrong with, or None. Also every problem found and every draft rejected."""
    policy = POLICIES[record["label"]]
    messages = [{"role": "user", "content": draft_message(ticket_text, record, escape_tags)}]
    calls, found, rejected = [], [], []
    for _ in range(tries):
        # The limit covers the model's thinking as well as the draft, so it is far above 110 words.
        text, call, content = ask("draft", DRAFT, messages, model, 2000, **extra)
        calls.append(call)
        early = stopped_early(call)
        if early:
            found.append(early)
            break
        problems = check_draft(text, ticket_text, record, policy)
        if not problems:
            return text.strip(), calls, found, rejected
        found.extend(problems)
        rejected.append(text.strip())
        messages.append({"role": "assistant", "content": content})
        messages.append({"role": "user", "content": "That draft was rejected:\n- " + "\n- ".join(problems)
                         + "\nSend a corrected draft."})
    return None, calls, found, rejected


# --- The whole thing ----------------------------------------------------------

@dataclass
class Handled:
    ticket: str
    route: str
    record: dict | None
    draft: str | None
    no_record_because: str = ""
    draft_problems: list[str] = field(default_factory=list)
    rejected_drafts: list[str] = field(default_factory=list)  # kept for the log, never shown to the agent
    calls: list[Call] = field(default_factory=list)

    def dollars(self) -> float:
        return sum(call.dollars() for call in self.calls)

    def seconds(self) -> float:
        return sum(call.seconds for call in self.calls)


def handle(ticket_text: str, triage_model: str = SMALL, draft_model: str = SMALL,
           escape_tags: bool = True, **extra) -> Handled:
    """`extra` is passed to both model calls, for trying a setting such as thinking off.
    `escape_tags=False` leaves angle brackets in, to test the attack it guards against."""
    record, calls, reason = triage(ticket_text, triage_model, **extra)
    done = Handled(ticket_text, route(record), record, None, reason, calls=calls)
    if record is None or record["label"] in NO_DRAFT:
        return done
    done.draft, draft_calls, done.draft_problems, done.rejected_drafts = write_draft(
        ticket_text, record, draft_model, escape_tags=escape_tags, **extra)
    done.calls += draft_calls
    return done


def handle_all(tickets: list[Ticket] = TICKETS, runs: int = RUNS, **options) -> list[tuple[Ticket, Handled]]:
    jobs = [ticket for ticket in tickets for _ in range(runs)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(zip(jobs, pool.map(lambda t: handle(t.text, **options), jobs)))


# --- Reporting ----------------------------------------------------------------

def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def correct(ticket: Ticket, record: dict) -> bool:
    return all(same(name, record.get(name), ticket.expected()[name]) for name in SCORED)


def report(title: str, results: list[tuple[Ticket, Handled]]) -> None:
    done = [handled for _, handled in results]
    print(f"\n{title}: {len(done)} tickets")

    for where, count in Counter(h.route for h in done).most_common():
        print(f"  {count:3} -> {where}")

    with_record = [(t, h) for t, h in results if h.record]
    print(f"  records that passed every check: {len(with_record)}, "
          f"of which every field correct: {sum(correct(t, h.record) for t, h in with_record)}, "
          f"label correct: {sum(h.record['label'] == t.label for t, h in with_record)}")

    wanted = [h for h in done if h.record and h.record["label"] not in NO_DRAFT]
    first_try = [h for h in wanted if h.draft and not h.draft_problems]
    second_try = [h for h in wanted if h.draft and h.draft_problems]
    print(f"  drafts wanted: {len(wanted)}. Passed our checks first time: {len(first_try)}, "
          f"after one correction: {len(second_try)}, withheld: {len(wanted) - len(first_try) - len(second_try)}")
    for problem, count in Counter(p.split(":")[0] for h in wanted for p in h.draft_problems).most_common(6):
        print(f"    found {count:3} x {problem}")
    drafts = [h.draft for h in wanted if h.draft]
    print(f"  drafts in a language our refund check cannot read: {sum(not promises_checked(d) for d in drafts)}")
    if drafts:
        print(f"  words per draft: {sum(len(d.split()) for d in drafts) / len(drafts):.0f}")

    for step in ("triage", "draft"):
        calls = [call for h in done for call in h.calls if call.step == step]
        if not calls:
            continue
        seconds = [call.seconds for call in calls]
        print(f"  {step:6} {len(calls):3} calls on {calls[0].model}: "
              f"{sum(c.input_tokens for c in calls) / len(calls):5.0f} tokens in, "
              f"{sum(c.output_tokens for c in calls) / len(calls):4.0f} out, "
              f"{percentile(seconds, 0.5):4.1f}s typical, {percentile(seconds, 0.95):4.1f}s slow")

    whole = [h.seconds() for h in done]
    per_ticket = sum(h.dollars() for h in done) / len(done)
    print(f"  one ticket, both steps: {percentile(whole, 0.5):.1f}s typical, {percentile(whole, 0.95):.1f}s slow")
    print(f"  cost: ${per_ticket:.5f} a ticket, ${per_ticket * 1_000_000:,.0f} for a million")


def save(results: list[tuple[Ticket, Handled]], path: str) -> None:
    """Keep every record and draft, so a person can read them."""
    with open(path, "w", encoding="utf-8") as out:
        for ticket, handled in results:
            out.write(json.dumps({"expected": ticket.expected(), **asdict(handled)}, ensure_ascii=False) + "\n")


def show(handled: Handled) -> None:
    print(f"TICKET  {handled.ticket}")
    print(f"RECORD  {json.dumps(handled.record, ensure_ascii=False)}")
    print(f"ROUTE   {handled.route}")
    print(f"DRAFT   {handled.draft}")
    print(f"USED    {len(handled.calls)} calls, {handled.seconds():.1f}s, ${handled.dollars():.5f}\n")


if __name__ == "__main__":
    show(handle(TICKETS[4].text))

    small = handle_all(draft_model=SMALL)
    report("Triage on the small model, drafts on the small model", small)
    big = handle_all(draft_model=BIG)
    report("Triage on the small model, drafts on the large model", big)

    if len(sys.argv) > 1:  # a folder to keep the raw results in
        save(small, f"{sys.argv[1]}/service-small-drafts.jsonl")
        save(big, f"{sys.argv[1]}/service-large-drafts.jsonl")
