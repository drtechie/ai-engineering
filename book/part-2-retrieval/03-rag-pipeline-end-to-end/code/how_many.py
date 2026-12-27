"""How many excerpts should the model get, and does their order matter?

More excerpts make it more likely that the answer is among them. They also
cost more tokens on every question and put more unrelated text in front of
the model.

Run:  uv run --env-file .env book/part-2-retrieval/03-rag-pipeline-end-to-end/code/how_many.py
"""

from grounding import among
from judge import VERDICTS, grade, tally
from pipeline import chunks, holds
from questions import TUNE
from rag import SMALL, answer, dollars, retrieve, save, together, typical

SIZES = [1, 3, 5, 10, 20]


def run(positions: list[list[int]]) -> tuple[list[dict], list[str]]:
    replies = together([lambda item=item, p=p: answer(item.question, p) for item, p in zip(TUNE, positions)])
    return replies, together([lambda item=item, r=r: grade(item, r["text"]) for item, r in zip(TUNE, replies)])


if __name__ == "__main__":
    print(f"{len(TUNE)} tuning questions, grounded prompt, small model\n")
    print(f"{'excerpts':<10}{'answer among them':>18}" + "".join(f"{v.replace('_', ' '):>11}" for v in VERDICTS)
          + f"{'tokens in':>11}{'typical':>9}{'per 1,000':>11}")
    for k in SIZES:
        positions = [retrieve(item.question, k) for item in TUNE]
        replies, verdicts = run(positions)
        there = sum(among(item, p) for item, p in zip(TUNE, positions)) / len(TUNE)
        counts = tally(verdicts)
        print(f"{k:<10}{there:>18.0%}" + "".join(f"{counts[v] / len(TUNE):>11.0%}" for v in VERDICTS)
              + f"{sum(r['in'] for r in replies) / len(replies):>11.0f}{typical([r['seconds'] for r in replies]):>7.1f} s"
              + f"{'$' + format(dollars(SMALL, replies) / len(replies) * 1000, '.2f'):>11}")

    print("\nDoes the place of the right excerpt matter? 20 excerpts, the one that holds the answer moved:\n")
    kept = []
    for item in TUNE:
        order = retrieve(item.question, 20)
        right = [position for position in order if holds(chunks()[position], item)]
        if right:
            kept.append((item, right[0], [position for position in order if position != right[0]]))
    print(f"{len(kept)} questions whose answer is among the 20\n")
    print(f"{'the right excerpt is':<24}" + "".join(f"{v.replace('_', ' '):>11}" for v in VERDICTS))
    for name, place in (("first", 0), ("in the middle (10th)", 9), ("last", 19)):
        placed = [(item, rest[:place] + [right] + rest[place:]) for item, right, rest in kept]
        replies = together([lambda item=item, p=p: answer(item.question, p) for item, p in placed])
        verdicts = together([lambda item=item, r=r: grade(item, r["text"]) for (item, _), r in zip(placed, replies)])
        print(f"{name:<24}" + "".join(f"{tally(verdicts)[v] / len(verdicts):>11.0%}" for v in VERDICTS))
    save()
