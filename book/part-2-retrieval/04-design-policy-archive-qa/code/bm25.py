"""Keyword search from an empty file: BM25.

Chapter 5 counted words and weighted rare ones more. BM25 is the same idea
with two repairs, and it is what most search engines have used for decades.

  1. A word that appears ten times is not ten times as good a sign as a word
     that appears once. The count is squashed: it grows fast at first, then
     flattens. `K1` sets how soon.
  2. A long chunk contains more words by chance. The count is judged against
     the chunk's length compared with the average. `B` sets how strongly.

Run:  uv run book/part-2-retrieval/04-design-policy-archive-qa/code/bm25.py "your question"
"""

import math
import re
import sys
from collections import Counter

from chunking import Chunk

K1 = 1.2   # how quickly repeats of a word stop counting. The usual default.
B = 0.75   # how much a long chunk is marked down. The usual default.


def words(text: str) -> list[str]:
    """Lowercase words. A string such as customer_log_requests or #spt_managers stays in one piece."""
    # A word may hold _ # @ : . % ' - inside it but must end in a letter or digit, so "v2.3" and
    # "@spt-pod" stay whole. The price: trailing marks are dropped (":escalate:" becomes ":escalate")
    # and "$" splits a word ("@spt-pod_$name" becomes "@spt-pod" and "name"). The question goes
    # through the same function, so the two sides still match.
    return re.findall(r"[a-z0-9_#@:.%'-]*[a-z0-9]", text.lower())


class Keyword:
    def __init__(self, chunks: list[Chunk], with_heading: bool = True):
        self.chunks = chunks
        self.counts = [Counter(words(chunk.to_embed(with_heading))) for chunk in chunks]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average = sum(self.lengths) / len(chunks)
        # For every word, the chunks that contain it. This is an inverted index.
        self.holding: dict[str, list[int]] = {}
        for position, count in enumerate(self.counts):
            for word in count:
                self.holding.setdefault(word, []).append(position)

    def rarity(self, word: str) -> float:
        """Inverse document frequency: high for a word found in few chunks, near 0 for one found in most."""
        seen = len(self.holding.get(word, ()))
        return math.log(1 + (len(self.chunks) - seen + 0.5) / (seen + 0.5))

    def scores(self, question: str) -> dict[int, float]:
        """A BM25 score for every chunk that shares at least one word with the question."""
        found: dict[int, float] = {}
        for word in set(words(question)):   # a word asked twice counts once, as in most BM25 code
            rarity = self.rarity(word)
            for position in self.holding.get(word, ()):
                count = self.counts[position][word]
                long = self.lengths[position] / self.average
                squashed = count * (K1 + 1) / (count + K1 * (1 - B + B * long))
                found[position] = found.get(position, 0.0) + rarity * squashed
        return found

    def order(self, question: str) -> list[int]:
        """Chunk positions, best first. Chunks that share no word with the question are left out."""
        found = self.scores(question)
        return sorted(found, key=lambda position: -found[position])


if __name__ == "__main__":
    from pieces import chunks

    question = " ".join(sys.argv[1:]) or "Which law governs our distributor agreement with Electric City?"
    index = Keyword(chunks())
    print(f"{len(index.chunks):,} chunks, {len(index.holding):,} different words, "
          f"the average chunk has {index.average:.0f}\n\n{question}\n")
    print("how rare each word of the question is (chunks that contain it, weight):")
    for word in sorted(set(words(question)), key=index.rarity, reverse=True):
        print(f"  {word:<24}{len(index.holding.get(word, ())):>6}{index.rarity(word):>7.2f}")
    found = index.scores(question)
    print("\nBM25 score, and the chunk:")
    for position in index.order(question)[:3]:
        chunk = index.chunks[position]
        print(f"{found[position]:5.1f}  {chunk.heading}\n       {' '.join(chunk.text.split())[:110]}\n")
