"""What to do when the output is bad: check, say what is wrong, ask again, then give up.

get_record never returns a record that failed a check. It returns either a
record that passed every check, or None with the reason. The caller must decide
what None means: here it would send the ticket to a person.

We try it three ways on the small model: with JSON only asked for in the prompt,
where the checks have a lot to catch; with the schema enforced by the API; and
with the broken schema from required_or_null.py, which the model cannot satisfy
honestly, to see the loop give up.

Run:  uv run --env-file .env book/part-1-foundations/03-structured-outputs/code/repair_loop.py
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from ask_four_ways import ASK
from harness import RUNS, SMALL, SYSTEM, client, json_format, parse, user_message
from record import SCHEMA, SCORED, check_meaning, check_shape, same
from required_or_null import NO_NULLS
from tickets import RECEIVED, TICKETS, Ticket

MAX_TRIES = 3


@dataclass
class Outcome:
    record: dict | None
    tries: int
    output_tokens: int
    problems: list[list[str]] = field(default_factory=list)  # what was wrong on each failed try


def problems_with(response, ticket: Ticket) -> tuple[dict | None, list[str]]:
    """Every check we have, cheapest first. Stop at the first kind that fails."""
    if response.stop_reason == "refusal":
        return None, ["the model declined to answer"]
    if response.stop_reason == "max_tokens":
        return None, ["the reply was cut off before it ended"]
    text = "".join(block.text for block in response.content if block.type == "text")
    data = parse(text)
    if data is None:
        return None, ["the reply is not valid JSON; reply with one JSON object and nothing else, no code fence"]
    problems = check_shape(data)
    if problems:
        return None, problems
    return data, check_meaning(data, ticket.text, RECEIVED)


def get_record(ticket: Ticket, system: str, **extra) -> Outcome:
    messages = [{"role": "user", "content": user_message(ticket)}]
    outcome = Outcome(None, 0, 0)
    for _ in range(MAX_TRIES):
        response = client.messages.create(model=SMALL, max_tokens=2000, system=system, messages=messages, **extra)
        outcome.tries += 1
        outcome.output_tokens += response.usage.output_tokens
        data, problems = problems_with(response, ticket)
        if not problems:
            outcome.record = data
            return outcome
        outcome.problems.append(problems)
        if response.stop_reason in ("refusal", "max_tokens"):
            break  # asking again the same way will not help
        # Show the model its own reply and what was wrong with it.
        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": "That reply was rejected:\n- " + "\n- ".join(problems)
                         + "\nSend the corrected record."})
    return outcome


def trial(title: str, system: str, **extra) -> None:
    jobs = [ticket for ticket in TICKETS for _ in range(RUNS)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(lambda t: get_record(t, system, **extra), jobs))
    tries = Counter(o.tries if o.record else "gave up" for o in outcomes)
    good = [(t, o) for t, o in zip(jobs, outcomes) if o.record]
    right = sum(all(same(n, o.record[n], t.expected()[n]) for n in SCORED) for t, o in good)
    calls = sum(o.tries for o in outcomes)
    print(f"\n{title}: {len(jobs)} tickets")
    print(f"  passed on try 1: {tries[1]}, try 2: {tries[2]}, try 3: {tries[3]}, gave up: {tries['gave up']}")
    print(f"  calls made: {calls}, output tokens per ticket: {sum(o.output_tokens for o in outcomes) / len(jobs):.0f}")
    print(f"  records that passed every check: {len(good)}, of which correct: {right}")
    caught = Counter(p for o in outcomes for found in o.problems for p in found)
    for problem, count in caught.most_common(5):
        print(f"  caught {count:3} x {problem[:110]}")


if __name__ == "__main__":
    trial("JSON asked for in the prompt", SYSTEM + ASK)
    trial("schema enforced by the API", SYSTEM, output_config=json_format(SCHEMA))
    trial("schema with null forbidden", SYSTEM, output_config=json_format(NO_NULLS))
