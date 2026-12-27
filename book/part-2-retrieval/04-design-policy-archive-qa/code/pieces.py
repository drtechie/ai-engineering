"""Cut every contract into chunks, and turn the chunks into vectors once.

Contracts have no Markdown headings, so chapter 5's cutter packs their
paragraphs into chunks of up to 256 tokens. A chunk remembers its contract
and the place where it starts, so a label on the contract ("the governing-law
clause starts at character 57,585") can be matched to the chunk that holds it.

25,000 chunks take about 25 minutes to embed on a laptop, so the
finished matrix is kept in data/cache/ as one file.

Run:  uv run book/part-2-retrieval/04-design-policy-archive-qa/code/pieces.py
"""

import hashlib
import time
from functools import cache

import numpy as np

from chunking import Chunk, by_heading
from contracts import load_contracts
from embed import CACHE, MODEL, embed
from handbook import Page


@cache
def chunks() -> list[Chunk]:
    """Every chunk of every contract. `page` is the contract's name. `heading` is empty for now."""
    found = []
    for contract in load_contracts():
        for chunk in by_heading(Page(contract.name, "", contract.text), size=256, lead_ins=True):
            chunk.heading = ""
            found.append(chunk)
    return found


def matrix(texts: list[str]) -> np.ndarray:
    """One vector per text, from the cache if these exact texts were embedded before."""
    key = hashlib.sha256((MODEL + "\n" + "\x00".join(texts)).encode()).hexdigest()[:12]
    file = CACHE / f"matrix-{key}.npy"
    if file.exists():
        return np.load(file)
    started, rows = time.perf_counter(), []
    for first in range(0, len(texts), 2000):
        rows.append(embed(texts[first:first + 2000], use_cache=False))
        print(f"  embedded {min(first + 2000, len(texts)):,} of {len(texts):,} "
              f"({time.perf_counter() - started:.0f} s)", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(file, np.concatenate(rows))
    return np.load(file)


if __name__ == "__main__":
    from embed import count_tokens
    found = chunks()
    sizes = sorted(count_tokens(chunk.text) for chunk in found[::25])
    print(f"{len(load_contracts())} contracts, {len(found):,} chunks, "
          f"a typical chunk has {sizes[len(sizes) // 2]} tokens, the longest sampled {sizes[-1]}")
    started = time.perf_counter()
    vectors = matrix([chunk.text for chunk in found])
    print(f"vectors: {vectors.shape}, {vectors.nbytes / 1e6:.0f} MB, ready in {time.perf_counter() - started:.0f} s")
