"""Measure the search: for how many questions does it find the passage that answers them?

For each way of cutting the pages we build an index and ask all 60 questions.

  recall@k   the share of questions whose answer is in one of the top k chunks
  whole      in how many cases some chunk holds the whole answer passage. If
             a cut runs through the passage, no chunk does.
  read       in how many cases the model read the answer at all. If the passage
             lies past the model's 512-token limit, it was never embedded.

Embedding every variant takes about ten minutes the first time. After that
the vectors come from the cache and the script runs in seconds.

Run:  uv run book/part-2-retrieval/01-embeddings-and-vector-search/code/measure.py
"""

import numpy as np

from chunking import by_heading, fixed, whole_page
from embed import MAX_TOKENS, MODEL, count_tokens, embed
from questions import KINDS, QUESTIONS, Question
from search import Index, build

VARIANTS = [
    ("whole page", whole_page, False, {}),
    ("fixed, 500 tokens", fixed, False, {"size": 500}),
    ("fixed, 256 tokens", fixed, False, {"size": 256}),
    ("fixed, 128 tokens", fixed, False, {"size": 128}),
    ("fixed, 256, overlap 64", fixed, False, {"size": 256, "overlap": 64}),
    ("by heading, up to 256", by_heading, False, {"size": 256}),
    ("by heading, heading added", by_heading, True, {"size": 256}),
]
CHOSEN = "by heading, heading added"


def holds(chunk, item: Question) -> bool:
    return chunk.page == item.page and item.answer in chunk.text


def was_read(chunk, item: Question, with_heading: bool) -> bool:
    """Is the end of the answer inside the part of the chunk that the model reads?"""
    text = chunk.to_embed(with_heading)
    return count_tokens(text[:text.index(item.answer) + len(item.answer)]) <= MAX_TOKENS


def ranks(index: Index, questions: list[Question], name: str = MODEL, prefix: str = "") -> list[int | None]:
    """For each question: the position of the first chunk that holds the answer, from 1."""
    asked = embed([prefix + item.question for item in questions], name=name)
    order = np.argsort(index.vectors @ asked.T, axis=0)[::-1]   # best chunk first, per question
    found = []
    for column, item in enumerate(questions):
        hits = [place for place, i in enumerate(order[:, column], 1) if holds(index.chunks[i], item)]
        found.append(hits[0] if hits else None)
    return found


def recall(found: list[int | None], k: int) -> float:
    return sum(rank is not None and rank <= k for rank in found) / len(found)


def reciprocal_rank(found: list[int | None]) -> float:
    """1 for a first place, 1/2 for a second, 1/3 for a third, 0 if never. Then the average."""
    return sum(1 / rank for rank in found if rank) / len(found)


if __name__ == "__main__":
    total = len(QUESTIONS)
    print(f"{'how the pages are cut':<28}{'chunks':>7}{'whole':>7}{'read':>6}{'@1':>6}{'@5':>6}{'@10':>6}{'MRR':>7}")
    results, indexes = {}, {}
    for name, cut, with_heading, settings in VARIANTS:
        index = indexes[name] = build(cut, with_heading, **settings)
        holders = [[c for c in index.chunks if holds(c, item)] for item in QUESTIONS]
        whole = sum(bool(chunks) for chunks in holders)
        read = sum(any(was_read(c, item, with_heading) for c in chunks) for chunks, item in zip(holders, QUESTIONS))
        found = results[name] = ranks(index, QUESTIONS)
        print(f"{name:<28}{len(index.chunks):>7,}{whole:>7}{read:>6}"
              f"{recall(found, 1):>6.0%}{recall(found, 5):>6.0%}{recall(found, 10):>6.0%}{reciprocal_rank(found):>7.2f}")

    print(f"\n{CHOSEN}, by kind of question")
    print(f"{'kind':<14}{'questions':>10}{'@1':>6}{'@5':>6}{'@10':>6}")
    for kind in KINDS:
        found = [rank for rank, item in zip(results[CHOSEN], QUESTIONS) if item.kind == kind]
        print(f"{kind:<14}{len(found):>10}{recall(found, 1):>6.0%}{recall(found, 5):>6.0%}{recall(found, 10):>6.0%}")

    print(f"\nQuestions with no answer in the top 10 ({CHOSEN}):")
    index = indexes[CHOSEN]
    for rank, item in zip(results[CHOSEN], QUESTIONS):
        if rank is None or rank > 10:
            scores = index.vectors @ embed([item.question])[0]
            right = max((scores[i] for i, chunk in enumerate(index.chunks) if holds(chunk, item)), default=None)
            if right is None:   # no chunk holds the answer whole: a cutting change can do this
                print(f"  [{item.kind}] no chunk holds the answer: {item.question}")
                continue
            print(f"  [{item.kind}] rank {rank}, score {right:.2f} against a top score of {scores.max():.2f}: "
                  f"{item.question}")
