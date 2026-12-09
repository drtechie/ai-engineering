"""Four ways a prompt goes wrong, each one measured.

Every experiment takes the structured prompt (v3 or v4), changes one thing,
and runs the test set again. The model is the small one with thinking turned
off: a common setup for sorting tickets in bulk, and one where the prompt has
to do all the work.

Run:  uv run --env-file .env book/part-1-foundations/02-prompting-reliably/code/failure_modes.py
"""

from collections import Counter

from harness import Result, ask, load_prompt, run_text
from tickets import TICKETS

MODEL = "claude-haiku-5-5"
OFF = {"thinking": {"type": "disabled"}}


def line(name: str, result: Result) -> None:
    answers = Counter(reply.text for runs in result.replies for reply in runs)
    wanted = sum(label == "urgent" for _, label, _ in TICKETS) * len(result.replies[0])
    print(
        f"  {name:34} correct {result.correct:4.0%}   well-formed {result.well_formed:4.0%}   "
        f"said urgent {answers['urgent']:3} times (right answer: {wanted})"
    )


def unfilled_placeholder() -> None:
    """The template says {ticket}. The code fills in {ticket_text}. Nothing crashes."""
    print("1. A placeholder that was never filled in")
    system, template = load_prompt("v3_structured")
    broken = template.replace("{ticket_text}", TICKETS[0][0])  # wrong name: replaces nothing
    print(f"  what we sent as the ticket: {broken.splitlines()[1]!r}")
    for _ in range(3):
        print(f"  the model answered: {ask(system, broken, MODEL, **OFF).text!r}")


def shouting() -> None:
    """Add one line in capitals about the rule we care most about."""
    print("\n2. Shouting")
    system, template = load_prompt("v3_structured")
    line("v3 as it is", run_text("v3", system, template, MODEL, **OFF))
    shouted = system + "\n\nCRITICAL: NEVER MISS AN URGENT TICKET. WHEN IN DOUBT, IT IS URGENT!!!"
    line("v3 plus one line in capitals", run_text("v3 shouted", shouted, template, MODEL, **OFF))


def conflict() -> None:
    """Two instructions that cannot both be followed."""
    print("\n3. Instructions that disagree")
    system, template = load_prompt("v3_structured")
    clash = system + "\n\nAlways be warm and helpful, and explain your decisions so the team understands them."
    line("v3 plus 'explain your decisions'", run_text("v3 conflict", clash, template, MODEL, **OFF))


def lopsided_examples() -> None:
    """Examples teach more than we intend. Here most of them carry one label."""
    print("\n4. Lopsided examples")
    system, template = load_prompt("v4_examples")
    line("v4 as it is (6 labels, 1 each)", run_text("v4", system, template, MODEL, **OFF))
    start = system.index("<examples>")
    end = system.index("</examples>") + len("</examples>")
    lopsided = """<examples>
<example>
<ticket>Half of last year's invoices are missing from my archive.</ticket>
<label>urgent</label>
</example>
<example>
<ticket>The totals on my quotes are doubled since Monday.</ticket>
<label>urgent</label>
</example>
<example>
<ticket>My saved invoice templates have vanished.</ticket>
<label>urgent</label>
</example>
<example>
<ticket>Invoices sent last night show the wrong currency and amount.</ticket>
<label>urgent</label>
</example>
<example>
<ticket>The logo on my invoice template looks blurry.</ticket>
<label>bug</label>
</example>
</examples>"""
    line("v4 with 4 of 5 examples 'urgent'", run_text("v4 lopsided", system[:start] + lopsided + system[end:], template, MODEL, **OFF))


if __name__ == "__main__":
    print(f"model: {MODEL}, thinking off\n")
    unfilled_placeholder()
    shouting()
    conflict()
    lopsided_examples()
