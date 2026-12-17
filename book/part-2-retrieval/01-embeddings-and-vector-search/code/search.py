"""Search the handbook by meaning. This is the whole of vector search, with no index.

Indexing, done once:  cut every page into chunks, embed every chunk, keep the
vectors as the rows of one matrix.

Searching, done per question:  embed the question, multiply the matrix by it
(one similarity score per chunk), and take the highest scores.

Run:  uv run book/part-2-retrieval/01-embeddings-and-vector-search/code/search.py "your question"
"""

import sys
import time
from dataclasses import dataclass

import numpy as np

from chunking import Chunk, by_heading, chunk_all
from embed import MODEL, embed
from handbook import load_pages


@dataclass
class Index:
    chunks: list[Chunk]
    vectors: np.ndarray  # one row per chunk, each of length 1

    def search(self, question: str, k: int = 5) -> list[tuple[float, Chunk]]:
        asked = embed([question])[0]
        scores = self.vectors @ asked            # cosine similarity with every chunk
        best = np.argsort(scores)[::-1][:k]      # positions of the k highest scores
        return [(float(scores[i]), self.chunks[i]) for i in best]


def build(cut=by_heading, with_heading: bool = True, name: str = MODEL, **settings) -> Index:
    chunks = chunk_all(load_pages(), cut, **settings)
    return Index(chunks, embed([chunk.to_embed(with_heading) for chunk in chunks], name=name))


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "A customer bought the wrong plan by mistake. Can they get their money back?"
    index = build()
    # Time both halves of a search, on twenty made-up questions, after one warm-up.
    samples = [f"What should I do about request number {i}?" for i in range(21)]
    vectors = [embed([samples[0]], use_cache=False)[0]]
    started = time.perf_counter()
    vectors += [embed([sample], use_cache=False)[0] for sample in samples[1:]]
    embedded = time.perf_counter()
    for vector in vectors[1:]:
        index.vectors @ vector
    compared = time.perf_counter()
    print(f"{len(index.chunks):,} chunks searched")
    print(f"embedding a question takes {(embedded - started) / 20 * 1000:.1f} ms, "
          f"comparing it with every chunk {(compared - embedded) / 20 * 1000:.2f} ms\n\n{question}\n")
    for score, chunk in index.search(question):
        first_line = " ".join(chunk.text.split())[:110]
        print(f"{score:.2f}  {chunk.heading}\n      {first_line}\n")
