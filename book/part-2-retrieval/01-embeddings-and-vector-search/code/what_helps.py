"""Three things to try when the search misses, each measured on the same 60 questions.

  1. the instruction the model's authors say to put in front of a question
  2. a model from the same family with three times as many weights
  3. no model at all: count words, as in similarity_from_scratch.py, with
     rare words counting for more (TF-IDF)

The pages are cut the same way every time: by heading, with the heading added.

The larger model takes about ten minutes to embed the handbook the first time.

Run:  uv run book/part-2-retrieval/01-embeddings-and-vector-search/code/what_helps.py
"""

import math
import re
from collections import Counter

from chunking import by_heading
from measure import holds, ranks, recall
from questions import KINDS, QUESTIONS
from search import build

SMALL = "BAAI/bge-small-en-v1.5"
LARGER = "BAAI/bge-base-en-v1.5"
PREFIX = "Represent this sentence for searching relevant passages: "  # from the model's own page


def tokens(text: str) -> list[str]:
    # A word may hold _ # @ : . % ' - inside it but must end in a letter or digit, so "v2.3" and
    # "@spt-pod" stay whole. The price: trailing marks are dropped (":escalate:" becomes ":escalate")
    # and "$" splits a word ("@spt-pod_$name" becomes "@spt-pod" and "name"). The question goes
    # through the same function, so the two sides still match.
    return re.findall(r"[a-z0-9_#@:.%'-]*[a-z0-9]", text.lower())


def word_count_ranks(chunks, questions) -> list[int | None]:
    """Rank chunks by cosine similarity of word counts, each word weighted by how rare it is."""
    counts = [Counter(tokens(chunk.to_embed(with_heading=True))) for chunk in chunks]
    in_chunks = Counter(word for count in counts for word in count)
    weight = {word: math.log(len(chunks) / seen) for word, seen in in_chunks.items()}
    lengths = [math.sqrt(sum((n * weight[w]) ** 2 for w, n in count.items())) or 1.0 for count in counts]
    holding: dict[str, list[int]] = {}
    for position, count in enumerate(counts):
        for word in count:
            holding.setdefault(word, []).append(position)

    found = []
    for item in questions:
        asked = Counter(word for word in tokens(item.question) if word in weight)
        scores: dict[int, float] = {}
        for word, n in asked.items():
            for position in holding[word]:
                scores[position] = scores.get(position, 0.0) + n * weight[word] ** 2 * counts[position][word]
        order = sorted(scores, key=lambda position: -scores[position] / lengths[position])
        hits = [place for place, position in enumerate(order, 1) if holds(chunks[position], item)]
        found.append(hits[0] if hits else None)
    return found


def row(name: str, found: list[int | None]) -> None:
    by_kind = "".join(
        f"{recall([rank for rank, item in zip(found, QUESTIONS) if item.kind == kind], 10):>12.0%}" for kind in KINDS)
    print(f"{name:<34}{recall(found, 1):>5.0%}{recall(found, 10):>6.0%}  {by_kind}")


if __name__ == "__main__":
    small = build(by_heading, True, SMALL, size=256)
    print(f"{'':<34}{'@1':>5}{'@10':>6}  " + "".join(f"{kind:>12}" for kind in KINDS))
    print(f"{'':<45}  {'(the four kinds: answer in the top 10)':>48}")
    results = {
        "small model": ranks(small, QUESTIONS, SMALL),
        "small model, instruction added": ranks(small, QUESTIONS, SMALL, PREFIX),
        "model three times the size": ranks(build(by_heading, True, LARGER, size=256), QUESTIONS, LARGER),
        "word counts, no model": word_count_ranks(small.chunks, QUESTIONS),
    }
    for name, found in results.items():
        row(name, found)

    # Not a search we have built yet: it asks whether at least one of the two found the answer.
    either = [min((rank for rank in pair if rank), default=None)
              for pair in zip(results["small model"], results["word counts, no model"])]
    row("either one finds it", either)
