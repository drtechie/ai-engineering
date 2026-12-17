"""A chunk that says the opposite of its page, and a test set that cannot see it.

The handbook says "Do not:" and then lists five things. Our way of cutting
put the two words at the end of one chunk and the list at the start of the
next. Searched alone, the second chunk is a list of things to do.

This script shows that chunk, counts how many chunks begin right after a line
that ends in a colon, applies a one-rule repair, and measures recall again.

Run:  uv run book/part-2-retrieval/01-embeddings-and-vector-search/code/opposite.py
"""

import re

from chunking import by_heading
from measure import ranks, recall
from questions import QUESTIONS
from search import Index, build

QUESTION = "A customer bought the wrong plan by mistake. Can they get their money back?"
NEGATIVE = re.compile(r"\b(not|never|don't|avoid|cannot)\b", flags=re.I)


def orphans(index: Index) -> list[tuple[str, str]]:
    """Chunks that begin right after a line ending in a colon: (that line, the chunk's first line)."""
    found = []
    for before, after in zip(index.chunks, index.chunks[1:]):
        same_section = before.page == after.page and before.heading == after.heading
        if same_section and before.text.rstrip().endswith(":"):
            found.append((before.text.rstrip().splitlines()[-1], after.text.splitlines()[0]))
    return found


def show(index: Index) -> None:
    for place, (score, chunk) in enumerate(index.search(QUESTION, k=10), 1):
        if "Promise a refund or cancellation" in chunk.text:
            print(f"result {place}, score {score:.2f}: {chunk.heading}\n")
            print("\n".join("    " + line for line in chunk.text.splitlines()[-7:]))
            return
    print("not in the top 10")


if __name__ == "__main__":
    print(QUESTION, "\n")
    as_run = build(by_heading, True, size=256)
    show(as_run)

    cut_off = orphans(as_run)
    negative = [pair for pair in cut_off if NEGATIVE.search(pair[0])]
    print(f"\n{len(as_run.chunks):,} chunks. {len(cut_off)} begin right after a line that ends in a colon.")
    print(f"In {len(negative)} of them that line contains a word such as 'not' or 'never'. Two of those:")
    for line, first in negative[:1] + negative[3:4]:
        print(f"    {line[:60]!r}  then a chunk that starts  {first[:40]!r}")

    print("\nThe same question, with a lead-in line kept together with its list:\n")
    repaired = build(by_heading, True, size=256, lead_ins=True)
    show(repaired)
    print(f"\n{len(repaired.chunks):,} chunks. {len(orphans(repaired))} still begin after a colon: "
          "the list did not fit in one chunk with its lead-in.")

    print(f"\n{'':<22}{'@1':>6}{'@5':>6}{'@10':>6}")
    for name, index in [("as run", as_run), ("lead-ins kept", repaired)]:
        found = ranks(index, QUESTIONS)
        print(f"{name:<22}{recall(found, 1):>6.0%}{recall(found, 5):>6.0%}{recall(found, 10):>6.0%}")
