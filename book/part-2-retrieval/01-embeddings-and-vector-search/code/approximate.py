"""An approximate index from scratch, and what it costs in missed results.

Exact search compares the question with every vector. An approximate index
compares it with only some of them. This one is the simplest kind, often
called IVF:

  build    pick some centre points, and put every vector in the bucket of its
           nearest centre (k-means, written out below)
  search   find the few centres nearest to the question, and search only
           the vectors in those buckets

Searching fewer buckets means fewer comparisons and more misses. We measure
both on the handbook, against the exact answer:

  recall    the share of the exact top 10 that the index also returns
  answers   for how many of our 60 questions the passage that answers them
            is still in the top 10

Our handbook is far too small to need an index. We build one here to see
what it does to the results.

Run:  uv run book/part-2-retrieval/01-embeddings-and-vector-search/code/approximate.py
"""

import numpy as np

from brute_force import top_k
from embed import embed
from measure import holds
from questions import QUESTIONS
from search import build

BUCKETS = 64
K = 10


class BucketIndex:
    def __init__(self, vectors: np.ndarray, buckets: int, rounds: int = 8, seed: int = 0):
        self.vectors = vectors
        rng = np.random.default_rng(seed)
        self.centres = vectors[rng.choice(len(vectors), buckets, replace=False)].copy()
        for _ in range(rounds):                               # k-means
            nearest = np.argmax(vectors @ self.centres.T, axis=1)
            for bucket in range(buckets):
                members = vectors[nearest == bucket]
                if len(members):
                    centre = members.mean(axis=0)
                    self.centres[bucket] = centre / np.linalg.norm(centre)
        nearest = np.argmax(vectors @ self.centres.T, axis=1)
        self.members = [np.flatnonzero(nearest == bucket) for bucket in range(buckets)]

    def search(self, asked: np.ndarray, k: int, probe: int) -> np.ndarray:
        """Look only inside the `probe` buckets whose centres are nearest to the question."""
        buckets = np.argsort(self.centres @ asked)[::-1][:probe]
        candidates = np.concatenate([self.members[bucket] for bucket in buckets])
        scores = self.vectors[candidates] @ asked
        return candidates[np.argsort(scores)[::-1][:k]]


def answered(chunks, found: np.ndarray, item) -> bool:
    return any(holds(chunks[position], item) for position in found)


if __name__ == "__main__":
    handbook = build()
    vectors, chunks = handbook.vectors, handbook.chunks
    asked = embed([item.question for item in QUESTIONS])
    index = BucketIndex(vectors, BUCKETS)
    sizes = sorted(len(members) for members in index.members)
    print(f"{len(chunks):,} chunks in {BUCKETS} buckets: smallest {sizes[0]}, typical {sizes[len(sizes) // 2]}, "
          f"largest {sizes[-1]}\n")

    exact = [top_k(vectors, vector, K) for vector in asked]
    exact_answers = sum(answered(chunks, found, item) for found, item in zip(exact, QUESTIONS))
    print(f"{'buckets searched':<18}{'chunks compared':>17}{'recall of top 10':>18}{'answers in top 10':>19}")
    print(f"{'all (exact)':<18}{len(chunks):>17,}{'100.0%':>18}{exact_answers:>13} of 60")
    for probe in [1, 2, 4, 8, 16, 32]:
        found = [index.search(vector, K, probe) for vector in asked]
        compared = np.mean([sum(len(index.members[b]) for b in np.argsort(index.centres @ v)[::-1][:probe])
                            for v in asked])
        recall = np.mean([len(set(a) & set(b)) / K for a, b in zip(found, exact)])
        answers = sum(answered(chunks, result, item) for result, item in zip(found, QUESTIONS))
        print(f"{probe:<18}{compared:>17,.0f}{recall:>17.1%}{answers:>13} of 60")
