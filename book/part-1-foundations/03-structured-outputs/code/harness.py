"""Ask the model for a record per ticket, several times, and count what comes back.

For every reply we ask four questions, each harder than the one before:

  parses      does json.loads accept the reply exactly as it came?
  shape       does it have the right keys and types?            (record.check_shape)
  plausible   could the values be true for this ticket?         (record.check_meaning)
  correct     is every field equal to the answer we expected?

Needs an Anthropic API key in a .env file at the repo root.

Run:  uv run --env-file .env book/part-1-foundations/03-structured-outputs/code/harness.py
"""

import datetime
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import anthropic

from record import FIELDS, SCHEMA, SCORED, check_meaning, check_shape, same
from tickets import RECEIVED, TICKETS, Ticket

BIG = "claude-opus-5-5"
SMALL = "claude-haiku-5-5"
RUNS = 3
PROMPTS = Path(__file__).parent / "prompts"
SYSTEM = (PROMPTS / "extract.txt").read_text(encoding="utf-8").strip()
USER = (PROMPTS / "user.txt").read_text(encoding="utf-8").strip()
WEEKDAY = datetime.date.fromisoformat(RECEIVED).strftime("%A")

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment


def user_message(ticket: Ticket) -> str:
    return USER.replace("{received}", RECEIVED).replace("{weekday}", WEEKDAY).replace("{ticket}", ticket.text)


def json_format(schema: dict) -> dict:
    """The request setting that makes the API hold the reply to a schema."""
    return {"format": {"type": "json_schema", "schema": schema}}


@dataclass
class Reply:
    text: str
    stop_reason: str
    input_tokens: int
    output_tokens: int
    seconds: float


def ask(system: str, user: str, model: str = BIG, max_tokens: int = 2000, **extra) -> Reply:
    """One call to the model. `extra` is passed straight to the API."""
    started = time.perf_counter()
    response = client.messages.create(
        model=model, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": user}], **extra,
    )
    seconds = time.perf_counter() - started
    text = "".join(block.text for block in response.content if block.type == "text")
    return Reply(text, response.stop_reason, response.usage.input_tokens, response.usage.output_tokens, seconds)


def parse(text: str):
    """json.loads, or None. No cleaning up: we want to know what really came back."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def strip_fence(text: str) -> str:
    """Remove a Markdown code fence around the reply, if there is one."""
    match = re.fullmatch(r"\s*```(?:json)?\s*\n(.*?)\n?```\s*", text, re.DOTALL)
    return match.group(1) if match else text


@dataclass
class Checked:
    """One reply, with everything we found out about it."""
    reply: Reply
    data: object = None
    parses: bool = False        # exactly as it came
    fenced: bool = False        # parsed only after removing a code fence
    shape: list[str] = field(default_factory=list)
    meaning: list[str] = field(default_factory=list)
    wrong: list[str] = field(default_factory=list)   # names of fields with the wrong value
    usable: bool = False        # parsed (perhaps after the fence came off) and has the right shape


def check(reply: Reply, ticket: Ticket, shape=check_shape) -> Checked:
    result = Checked(reply)
    result.data = parse(reply.text)
    result.parses = result.data is not None
    if not result.parses:
        result.data = parse(strip_fence(reply.text))
        result.fenced = result.data is not None
    if result.data is None:
        result.shape = ["not JSON"]
        return result
    result.shape = shape(result.data)
    if result.shape:
        return result
    result.usable = True
    result.meaning = check_meaning(result.data, ticket.text, RECEIVED)
    expected = ticket.expected()
    result.wrong = [name for name in SCORED if not same(name, result.data.get(name), expected[name])]
    return result


@dataclass
class Result:
    name: str
    checked: list[list[Checked]]  # one list of runs per ticket

    def every(self) -> list[Checked]:
        return [c for runs in self.checked for c in runs]

    def share(self, test) -> float:
        replies = self.every()
        return sum(bool(test(c)) for c in replies) / len(replies)

    def field_accuracy(self, name: str) -> float:
        return self.share(lambda c: c.usable and name not in c.wrong)

    def tokens(self) -> tuple[float, float]:
        replies = self.every()
        return (sum(c.reply.input_tokens for c in replies) / len(replies),
                sum(c.reply.output_tokens for c in replies) / len(replies))


def run(name: str, system: str = SYSTEM, model: str = BIG, runs: int = RUNS,
        tickets: list[Ticket] = TICKETS, shape=check_shape, **extra) -> Result:
    """Ask about every ticket `runs` times and check each reply."""

    def one_ticket(ticket: Ticket) -> list[Checked]:
        return [check(ask(system, user_message(ticket), model, **extra), ticket, shape) for _ in range(runs)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        return Result(name, list(pool.map(one_ticket, tickets)))


HEADER = f"{'':38}{'parses':>8}{'shape':>8}{'plausible':>11}{'correct':>9}{'out tokens':>12}"


def row(result: Result) -> str:
    return (f"{result.name:38}"
            f"{result.share(lambda c: c.parses):>8.0%}"
            f"{result.share(lambda c: c.usable):>8.0%}"
            f"{result.share(lambda c: c.usable and not c.meaning):>11.0%}"
            f"{result.share(lambda c: c.usable and not c.wrong):>9.0%}"
            f"{result.tokens()[1]:>12.0f}")


def short(text, width: int = 70) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[: width - 3] + "..."


def details(result: Result, tickets: list[Ticket] = TICKETS, limit: int = 12) -> None:
    """Print the replies that were unusable, implausible or wrong."""
    shown = 0
    for ticket, runs in zip(tickets, result.checked):
        for c in runs:
            if shown >= limit:
                return
            if not c.usable:
                print(f"  UNUSABLE   {c.shape[0]}\n             reply: {short(c.reply.text)}")
            elif c.wrong:
                expected = ticket.expected()
                parts = [f"{n}: got {c.data.get(n)!r}, wanted {expected[n]!r}" for n in c.wrong]
                print(f"  WRONG      {'; '.join(parts)}")
            elif c.meaning:
                print(f"  IMPLAUSIBLE {c.meaning[0]}")
            else:
                continue
            print(f"             ticket: {short(ticket.text)}")
            shown += 1


if __name__ == "__main__":
    result = run("schema enforced by the API", model=SMALL, output_config=json_format(SCHEMA))
    print(HEADER)
    print(row(result))
    for name in SCORED:
        print(f"  {name:18} right in {result.field_accuracy(name):.0%} of replies")
    details(result)
