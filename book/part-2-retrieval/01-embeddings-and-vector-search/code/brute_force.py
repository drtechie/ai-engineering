"""How far does "multiply the whole matrix" go before it is too slow?

We make matrices of random vectors, the same shape as real embeddings, and
time one search against each. Random vectors are fine here: the time depends
on how many numbers are multiplied, not on what they mean.

Calls no model. The largest matrix needs about 1.5 GB of memory.

Run:  uv run book/part-2-retrieval/01-embeddings-and-vector-search/code/brute_force.py
"""

import time

import numpy as np

DIMENSIONS = 384
SIZES = [3_000, 10_000, 100_000, 1_000_000]


def unit_rows(count: int, dimensions: int, seed: int = 0) -> np.ndarray:
    rows = np.random.default_rng(seed).standard_normal((count, dimensions), dtype=np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def top_k(vectors: np.ndarray, asked: np.ndarray, k: int = 10) -> np.ndarray:
    scores = vectors @ asked
    best = np.argpartition(scores, -k)[-k:]          # the k highest, in any order
    return best[np.argsort(scores[best])[::-1]]      # then sort only those k


if __name__ == "__main__":
    questions = unit_rows(20, DIMENSIONS, seed=1)
    print(f"{'vectors':>10}{'memory':>10}{'one search':>13}")
    for size in SIZES:
        vectors = unit_rows(size, DIMENSIONS)
        top_k(vectors, questions[0])  # a first search, not timed
        started = time.perf_counter()
        for asked in questions:
            top_k(vectors, asked)
        milliseconds = (time.perf_counter() - started) / len(questions) * 1000
        megabytes = vectors.nbytes / 1_000_000
        print(f"{size:>10,}{megabytes:>8,.0f} MB{milliseconds:>10.2f} ms")
