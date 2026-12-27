"""A prompt test harness, from scratch.

A prompt has no compiler and no unit tests. The only way to know whether it
works is to run it on examples where we already know the right answer, more
than once, and count.

This file loads a prompt from the prompts/ folder, runs it on every ticket in
tickets.py several times, and reports four numbers:

  correct     how often the reply was exactly the right label
  right idea  how often the first label word in the reply was the right one,
              even if the reply had other text around it. This is a rough
              measure: a reply that reasons out loud ("...closing the account
              ... retention") is scored on the first label word it mentions,
              here "account", not on the label it ends with.
  well-formed how often the reply was one of the seven labels and nothing else
  stable      for how many tickets every run gave the same reply

Needs an Anthropic API key in a .env file at the repo root.

Run:  uv run --env-file .env book/part-1-foundations/02-prompting-reliably/code/harness.py v1_bare
      (add more prompt names to run several; add --model claude-haiku-5-5 to change the model)
"""

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import anthropic

from tickets import LABELS, TICKETS

MODEL = "claude-opus-5-5"
RUNS = 3  # how many times we ask about each ticket
PROMPTS = Path(__file__).parent / "prompts"
USER_MARKER = "=== user ==="

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment


def load_prompt(name: str) -> tuple[str, str]:
    """Read a prompt file and split it into a system prompt and a user message.

    Text above the marker line is the system prompt. Text below it is the user
    message. A file with no marker is sent as a user message with no system prompt.
    """
    text = (PROMPTS / f"{name}.txt").read_text(encoding="utf-8")
    if USER_MARKER in text:
        system, user = text.split(USER_MARKER, 1)
        return system.strip(), user.strip()
    return "", text.strip()


def fill(template: str, ticket: str) -> str:
    """Put the ticket into the template.

    We use replace, not str.format: a prompt may contain other curly braces,
    such as a JSON example, and format would crash on them or silently eat them.
    """
    if "{ticket}" not in template:
        raise ValueError("The prompt has no {ticket} placeholder.")
    return template.replace("{ticket}", ticket)


@dataclass
class Reply:
    text: str  # the answer: the whole reply, or what is inside <label> tags
    input_tokens: int
    output_tokens: int
    thinking_tokens: int  # part of output_tokens that we never see
    stop_reason: str  # "max_tokens" means the reply was cut off


def answer_of(text: str) -> str:
    """If the prompt asked for the label inside <label> tags, take it out."""
    match = re.search(r"<label>(.*?)</label>", text, re.DOTALL)
    return (match.group(1) if match else text).strip()


def ask(system: str, user: str, model: str = MODEL, **extra) -> Reply:
    """One call to the model. `extra` is passed straight to the API."""
    request = dict(model=model, max_tokens=2000, messages=[{"role": "user", "content": user}])
    if system:
        request["system"] = system
    response = client.messages.create(**request, **extra)
    text = "".join(block.text for block in response.content if block.type == "text")
    details = getattr(response.usage, "output_tokens_details", None)
    thinking = getattr(details, "thinking_tokens", None) or 0
    # Chapter 1: always check stop_reason. A reply cut off at max_tokens comes
    # back without an error, so we keep the reason and report it.
    return Reply(answer_of(text), response.usage.input_tokens, response.usage.output_tokens,
                 thinking, response.stop_reason)


def first_label(text: str) -> str:
    """The first of our labels that appears in a reply, or "" if none does.

    Rough on purpose: an ordinary word such as "account" or "bug" in a reply
    that reasons out loud counts as a label, so "right idea" can undercount.
    """
    words = re.findall(r"[a-z]+", text.lower())
    return next((word for word in words if word in LABELS), "")


@dataclass
class Result:
    name: str
    replies: list[list[Reply]]  # one list of runs per ticket

    @property
    def total(self) -> int:
        return sum(len(runs) for runs in self.replies)

    @property
    def correct(self) -> float:
        hits = sum(
            reply.text == label
            for runs, (_, label, _) in zip(self.replies, TICKETS)
            for reply in runs
        )
        return hits / self.total

    @property
    def right_idea(self) -> float:
        hits = sum(
            first_label(reply.text) == label
            for runs, (_, label, _) in zip(self.replies, TICKETS)
            for reply in runs
        )
        return hits / self.total

    @property
    def well_formed(self) -> float:
        return sum(reply.text in LABELS for runs in self.replies for reply in runs) / self.total

    @property
    def stable(self) -> float:
        same = sum(len({reply.text for reply in runs}) == 1 for runs in self.replies)
        return same / len(self.replies)

    @property
    def tokens_per_call(self) -> tuple[float, float]:
        replies = [reply for runs in self.replies for reply in runs]
        return (
            sum(reply.input_tokens for reply in replies) / len(replies),
            sum(reply.output_tokens for reply in replies) / len(replies),
        )

    @property
    def thought(self) -> float:
        """Share of calls where the model did some hidden thinking first."""
        return sum(reply.thinking_tokens > 0 for runs in self.replies for reply in runs) / self.total

    @property
    def cut_off(self) -> int:
        """How many replies stopped at max_tokens instead of finishing."""
        return sum(reply.stop_reason == "max_tokens" for runs in self.replies for reply in runs)

    def misses(self) -> list[tuple[str, str, list[str]]]:
        """Tickets where at least one run was wrong: (ticket, right label, replies)."""
        return [
            (ticket, label, [reply.text for reply in runs])
            for runs, (ticket, label, _) in zip(self.replies, TICKETS)
            if any(reply.text != label for reply in runs)
        ]


def run(name: str, model: str = MODEL, runs: int = RUNS, **extra) -> Result:
    """Run one prompt file on every ticket, `runs` times each."""
    system, template = load_prompt(name)
    return run_text(name, system, template, model, runs, **extra)


def run_text(name: str, system: str, template: str, model: str = MODEL, runs: int = RUNS, **extra) -> Result:
    """The same, for a prompt we already hold as text."""

    def one_ticket(ticket: str) -> list[Reply]:
        return [ask(system, fill(template, ticket), model, **extra) for _ in range(runs)]

    # The calls do not depend on each other, so we make several at a time.
    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(one_ticket, [ticket for ticket, _, _ in TICKETS]))
    return Result(name, replies)


def short(text: str, width: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def report(result: Result) -> None:
    tokens_in, tokens_out = result.tokens_per_call
    print(f"{result.name}: {len(TICKETS)} tickets, {result.total} calls")
    print(f"  correct      {result.correct:5.0%}")
    print(f"  right idea   {result.right_idea:5.0%}")
    print(f"  well-formed  {result.well_formed:5.0%}")
    print(f"  stable       {result.stable:5.0%}")
    print(f"  tokens per call: {tokens_in:.0f} in, {tokens_out:.0f} out")
    print(f"  thought first in {result.thought:.0%} of calls")
    if result.cut_off:
        print(f"  WARNING  {result.cut_off} replies were cut off at max_tokens")
    for ticket, label, replies in result.misses():
        print(f"  MISS  wanted {label:9} got {[short(reply, 24) for reply in replies]}")
        print(f"        {short(ticket, 90)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run prompt files on the test tickets.")
    parser.add_argument("prompts", nargs="*", default=["v1_bare"], help="prompt names in prompts/")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    print(f"model: {args.model}\n")
    for name in args.prompts:
        report(run(name, args.model))
        print()
