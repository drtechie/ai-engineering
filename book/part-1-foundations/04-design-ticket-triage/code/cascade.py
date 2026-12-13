"""When should a ticket go to the large model? Three ways of deciding, measured.

The large model is better at filling in the record and costs many times more.
We would like to pay for it only on the tickets that need it. The trouble is
knowing which those are.

  small only      every ticket on the small model
  large only      every ticket on the large model
  on a failed check   small first; large only if our checks reject the record
  on disagreement     small twice; large only if the two records differ

The checks can only see a record that is impossible. They cannot see one that
is plausible and wrong. Asking twice is a different kind of signal: if the
model gives two different answers to the same ticket, at least one is wrong.

Run:  uv run --env-file .env book/part-1-foundations/04-design-ticket-triage/code/cascade.py
"""

from concurrent.futures import ThreadPoolExecutor

from record import SCORED, same
from service import BIG, RUNS, SMALL, Call, triage
from tickets import TICKETS, Ticket


def agree(a: dict, b: dict) -> bool:
    return all(same(name, a.get(name), b.get(name)) or a.get(name) == b.get(name) for name in SCORED)


def small_only(ticket: Ticket) -> tuple[dict | None, list[Call], bool]:
    record, calls, _ = triage(ticket.text, SMALL, tries=1)
    return record, calls, False


def large_only(ticket: Ticket) -> tuple[dict | None, list[Call], bool]:
    record, calls, _ = triage(ticket.text, BIG, tries=1)
    return record, calls, True


def on_failed_check(ticket: Ticket) -> tuple[dict | None, list[Call], bool]:
    record, calls, _ = triage(ticket.text, SMALL, tries=1)
    if record is not None:
        return record, calls, False
    record, more, _ = triage(ticket.text, BIG, tries=1)
    return record, calls + more, True


def on_disagreement(ticket: Ticket) -> tuple[dict | None, list[Call], bool]:
    first, calls, _ = triage(ticket.text, SMALL, tries=1)
    second, more, _ = triage(ticket.text, SMALL, tries=1)
    calls += more
    if first is not None and second is not None and agree(first, second):
        return first, calls, False
    record, more, _ = triage(ticket.text, BIG, tries=1)
    return record, calls + more, True


def trial(title: str, decide) -> None:
    jobs = [ticket for ticket in TICKETS for _ in range(RUNS)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(decide, jobs))
    right = sum(record is not None and all(same(n, record.get(n), t.expected()[n]) for n in SCORED)
                for t, (record, _, _) in zip(jobs, results))
    none = sum(record is None for record, _, _ in results)
    escalated = sum(went_up for _, _, went_up in results)
    dollars = sum(call.dollars() for _, calls, _ in results for call in calls) / len(jobs)
    seconds = sorted(sum(call.seconds for call in calls) for _, calls, _ in results)
    used = {model: (sum(c.input_tokens for _, calls, _ in results for c in calls if c.model == model),
                    sum(c.output_tokens for _, calls, _ in results for c in calls if c.model == model))
            for model in (SMALL, BIG)}
    wrong = [t.note for t, (record, _, _) in zip(jobs, results)
             if record is None or not all(same(n, record.get(n), t.expected()[n]) for n in SCORED)]
    print(f"{title:20} correct {right:2} of {len(jobs)}   no record {none}   sent to large {escalated:2}   "
          f"${dollars * 1_000_000:>7,.0f} per million   {seconds[len(seconds) // 2]:.1f}s typical")
    print(f"{'':20} tokens in/out: small {used[SMALL]}, large {used[BIG]}")
    if wrong:
        print(f"{'':20} wrong on: {', '.join(sorted(set(wrong)))}")


if __name__ == "__main__":
    trial("small only", small_only)
    trial("large only", large_only)
    trial("on a failed check", on_failed_check)
    trial("on disagreement", on_disagreement)
