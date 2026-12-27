"""The archive as a search: the chunks, their vectors, a keyword index, and a filter.

Three things can be switched on:

  lines     put the contract's register line in front of every chunk before it
            is embedded and indexed: "Distributor Agreement between Electric
            City Corp. and Electric City of Illinois LLC, 1999-09-07"
  allowed   a set of contracts. Only their chunks can be returned. Here both
            searches score every chunk and then drop the others; with an exact
            search that gives the same results as filtering first. A real index
            must filter first (see the chapter), and this code does not show how.
  named()   look the contract up in the register from the words of the
            question, to get such a set. Any party name of four letters or more
            counts, with no list of common words, so at a real company's scale
            a short name that is also an ordinary word will match by mistake

The search itself is chapter 6's: by meaning and by words, fused.
"""

import re
from functools import cache

import numpy as np

from asked import short
from bm25 import Keyword
from chunking import Chunk
from embed import embed
from pieces import chunks, matrix
from register import Record, register

K = 60        # reciprocal rank fusion, as in chapter 6
DEPTH = 100


class Archive:
    def __init__(self, lines: bool):
        self.lines = lines
        self.chunks: list[Chunk] = chunks()
        if lines:
            records = register()
            self.chunks = [Chunk(chunk.page, chunk.start, chunk.text, records[chunk.page].line) for chunk in self.chunks]
        self.vectors = matrix([chunk.to_embed(lines) for chunk in self.chunks])
        self.keyword = Keyword(self.chunks, with_heading=lines)
        self.contract = np.array([chunk.page for chunk in self.chunks])

    def by_meaning(self, question: str, allowed: set[str] | None = None) -> list[int]:
        scores = self.vectors @ embed([question])[0]
        if allowed is not None:
            scores = np.where(np.isin(self.contract, list(allowed)), scores, -np.inf)
        order = np.argsort(scores)[::-1][:DEPTH]
        return [int(position) for position in order if scores[position] > -np.inf]

    def by_words(self, question: str, allowed: set[str] | None = None) -> list[int]:
        order = self.keyword.order(question)
        if allowed is not None:
            order = [position for position in order if self.chunks[position].page in allowed]
        return order[:DEPTH]

    def search(self, question: str, allowed: set[str] | None = None) -> list[int]:
        """Chunk positions, best first: both searches, fused. With `allowed`, only chunks of those contracts."""
        total: dict[int, float] = {}
        for order in (self.by_meaning(question, allowed), self.by_words(question, allowed)):
            for place, position in enumerate(order, 1):
                total[position] = total.get(position, 0.0) + 1 / (K + place)
        return sorted(total, key=lambda position: -total[position])


@cache
def archive(lines: bool) -> Archive:
    return Archive(lines)


def spoken(text: str) -> str:
    """Lowercase words with single spaces, so that a name can be looked for as a phrase."""
    return " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "


@cache
def names() -> list[tuple[str, Record]]:
    """Every party of every contract, as people would say it, with its record."""
    return [(spoken(short(party)), record) for record in register().values() for party in record.parties
            if len(spoken(short(party)).strip()) >= 4]


def named(question: str) -> set[str]:
    """The contracts a question names: a party's name appears in it. If several match, the title decides."""
    asked = spoken(question)
    found = {record.name: record for name, record in names() if name in asked}
    if len(found) <= 1:
        return set(found)
    def shared(record: Record) -> int:
        return sum(f" {word} " in asked for word in set(spoken(record.title).split()) - {"agreement", "and", "of", "the"})
    best = max(shared(record) for record in found.values())
    return {name for name, record in found.items() if shared(record) == best}
