"""The whole pipeline, scored once on the questions we held back.

Chosen on the tuning questions: chapter 6's search without the re-ranker,
the first 20 chunks, the grounded prompt, the small model. Nothing is chosen
here. This script is meant to be run once.

Run:  uv run --env-file .env book/part-2-retrieval/03-rag-pipeline-end-to-end/code/held_back.py
"""

from grounding import HEAD, among, row
from judge import VERDICTS, grade, tally
from questions import HELD, KINDS
from rag import SMALL, answer, dollars, retrieve, save, together, typical
from rewrite import replies as rewrites

CHOSEN = 20
STEPS = {   # name: (prompt, excerpts, hide the answer's page)
    "no excerpts (closed book)": ("closed", 0, False),
    "5 excerpts, plain prompt": ("plain", 5, False),
    "5 excerpts, grounded prompt": ("grounded", 5, False),
    "20 excerpts, grounded (chosen)": ("grounded", CHOSEN, False),
    "chosen, answer's page hidden": ("grounded", CHOSEN, True),
}


def run(prompt: str, k: int, hidden: bool):
    positions = [retrieve(item.question, k, item.page if hidden else None) if k else [] for item in HELD]
    replies = together([lambda item=item, p=p: answer(item.question, p, prompt) for item, p in zip(HELD, positions)])
    verdicts = together([lambda item=item, r=r: grade(item, r["text"]) for item, r in zip(HELD, replies)])
    return positions, replies, verdicts


if __name__ == "__main__":
    print(f"{len(HELD)} held-back questions, small model. One question is {1 / len(HELD):.1%}.\n\n{HEAD}")
    results = {name: run(*step) for name, step in STEPS.items()}
    for name, (_, _, verdicts) in results.items():
        print(row(name, verdicts))

    positions, replies, verdicts = results["20 excerpts, grounded (chosen)"]
    inside = [among(item, p) for item, p in zip(HELD, positions)]
    there = [v for v, ok in zip(verdicts, inside) if ok]
    missing = [v for v, ok in zip(verdicts, inside) if not ok]
    print(f"\nwhere the chosen pipeline's answers went:")
    print(f"  the search put the answer among the {CHOSEN} excerpts   {len(there):>3} of {len(HELD)}")
    for verdict in VERDICTS:
        print(f"      {verdict.replace('_', ' '):<12}{tally(there)[verdict]:>3}")
    print(f"  the search missed it                           {len(missing):>3} of {len(HELD)}")
    for verdict in VERDICTS:
        print(f"      {verdict.replace('_', ' '):<12}{tally(missing)[verdict]:>3}")

    print(f"\nby kind of question:\n\n{'':<14}{'n':>4}" + "".join(f"{v.replace('_', ' '):>11}" for v in VERDICTS))
    for kind in KINDS:
        of_kind = [v for v, item in zip(verdicts, HELD) if item.kind == kind]
        print(f"{kind:<14}{len(of_kind):>4}" + "".join(f"{tally(of_kind)[v] / len(of_kind):>11.0%}" for v in VERDICTS))

    print("\nthe wrong answers of the chosen pipeline:")
    for item, reply, verdict, ok in zip(HELD, replies, verdicts, inside):
        if verdict == "wrong":
            print(f"\n  [{item.kind}, answer {'among' if ok else 'not among'} the excerpts]\n  Q: {item.question}"
                  f"\n  the handbook says: {item.answer}\n  the model said: {reply['text']}")

    calls = [rewrites[f"{SMALL}|variants|{item.question}"] for item in HELD]
    print("\nwhat one question costs, start to finish (typical time on this machine):")
    print(f"  three variants (one model call)   {typical([c['seconds'] for c in calls]):>4.1f} s   "
          f"${sum(c['in'] * 0.10 + c['out'] * 0.50 for c in calls) / 1e6 / len(calls) * 1000:.2f} per 1,000")
    print("  both searches, four times, fused   a few hundredths of a second, no charge")
    print(f"  the answer (one model call)       {typical([r['seconds'] for r in replies]):>4.1f} s   "
          f"${dollars(SMALL, replies) / len(replies) * 1000:.2f} per 1,000   "
          f"({sum(r['in'] for r in replies) / len(replies):.0f} tokens in, {sum(r['out'] for r in replies) / len(replies):.0f} out)")
    save()
