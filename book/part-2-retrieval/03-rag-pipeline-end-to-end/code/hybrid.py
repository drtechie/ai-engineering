"""Hybrid search: ask both searches, and merge their two lists.

The two searches score in different units. Cosine similarity runs in a narrow
band around 0.6 to 0.8. A BM25 score can be 3 or 30. Adding them up lets one
drown the other. Reciprocal rank fusion (RRF) throws the scores away and uses
only the places: a chunk gets 1 / (K + place) from each list it is in, and the
sums are sorted. A chunk both searches like beats a chunk only one loves.

Run:  uv run book/part-2-retrieval/03-rag-pipeline-end-to-end/code/hybrid.py
"""

from functools import cache

from bm25 import Keyword
from pipeline import by_meaning, chunks, rank, recall, reciprocal_rank
from questions import KINDS, TUNE

K = 60       # from the paper that introduced the method. It damps the difference between first and second place.
DEPTH = 100  # how far down each list we read


def fuse(*orders: list[int], k: int = K, depth: int = DEPTH) -> list[int]:
    """Reciprocal rank fusion of any number of ranked lists."""
    total: dict[int, float] = {}
    for order in orders:
        for place, position in enumerate(order[:depth], 1):
            total[position] = total.get(position, 0.0) + 1 / (k + place)
    return sorted(total, key=lambda position: -total[position])


@cache
def keyword_index() -> Keyword:
    return Keyword(chunks())


def by_words(question: str) -> list[int]:
    return keyword_index().order(question)


def both(question: str) -> list[int]:
    return fuse(by_meaning(question), by_words(question))


def table(methods: dict, questions, kinds=KINDS) -> dict[str, list[int | None]]:
    """Print recall for each method, overall and by kind of question. Returns the places found."""
    print(f"{'':<26}{'@1':>5}{'@5':>5}{'@10':>5}{'MRR':>6}   " + "".join(f"{kind:>12}" for kind in kinds))
    print(f"{'':<50}" + f"{'(answer in the top 10, by kind)':>{12 * len(kinds)}}")
    places = {}
    for name, method in methods.items():
        found = places[name] = [rank(method(item.question), item) for item in questions]
        by_kind = "".join(
            f"{recall([p for p, item in zip(found, questions) if item.kind == kind], 10):>12.0%}" for kind in kinds)
        print(f"{name:<26}{recall(found, 1):>5.0%}{recall(found, 5):>5.0%}{recall(found, 10):>5.0%}"
              f"{reciprocal_rank(found):>6.2f}   {by_kind}")
    return places


if __name__ == "__main__":
    print(f"{len(TUNE)} tuning questions, {len(chunks()):,} chunks\n")
    places = table({"by meaning (chapter 5)": by_meaning, "by words (BM25)": by_words, "both, fused": both}, TUNE)

    inside = lambda place: place is not None and place <= 10
    meaning, wordy, fused = places["by meaning (chapter 5)"], places["by words (BM25)"], places["both, fused"]
    print("\nanswer in the top 10:")
    print(f"  both searches   {sum(inside(m) and inside(w) for m, w in zip(meaning, wordy)):>3}")
    print(f"  meaning only    {sum(inside(m) and not inside(w) for m, w in zip(meaning, wordy)):>3}")
    print(f"  words only      {sum(inside(w) and not inside(m) for m, w in zip(meaning, wordy)):>3}")
    print(f"  neither         {sum(not inside(m) and not inside(w) for m, w in zip(meaning, wordy)):>3}")
    lost = [item for item, m, w, f in zip(TUNE, meaning, wordy, fused) if (inside(m) or inside(w)) and not inside(f)]
    print(f"\nfound by one search and lost in the merge: {len(lost)}")
    for item in lost[:5]:
        print(f"  [{item.kind}] {item.question}")
