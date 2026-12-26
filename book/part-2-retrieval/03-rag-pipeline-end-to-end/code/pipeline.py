"""The parts every script in chapters 6 and 7 shares: the chunks, their vectors, and the scoring.

The pages are cut as chapter 5 left them: by heading, up to 256 tokens, the
heading line added, and a line that introduces a list kept with its list.

A search method here is a function from a question to a list of chunk
positions, best first. Everything in this chapter is built from such lists.
"""

from functools import cache

import numpy as np

from chunking import Chunk, by_heading, chunk_all
from embed import embed
from handbook import load_pages


@cache
def chunks() -> list[Chunk]:
    return chunk_all(load_pages(), by_heading, size=256, lead_ins=True)


@cache
def vectors() -> np.ndarray:
    return embed([chunk.to_embed(True) for chunk in chunks()])


def by_meaning(question: str) -> list[int]:
    """Chapter 5's search: every chunk, ordered by cosine similarity to the question."""
    scores = vectors() @ embed([question])[0]
    return np.argsort(scores)[::-1].tolist()


def holds(chunk: Chunk, item) -> bool:
    return chunk.page == item.page and item.answer in chunk.text


def rank(order: list[int], item) -> int | None:
    """The place, from 1, of the first chunk in `order` that holds the answer."""
    for place, position in enumerate(order, 1):
        if holds(chunks()[position], item):
            return place
    return None


def recall(found: list[int | None], k: int) -> float:
    return sum(place is not None and place <= k for place in found) / len(found)


def reciprocal_rank(found: list[int | None]) -> float:
    return sum(1 / place for place in found if place) / len(found)
