"""A next-word predictor from scratch: a table of word pairs.

This is the smallest "language model" there is. It counts which word
follows which, then predicts the next word by looking at the last word only.

Run:  uv run book/part-1-foundations/01-how-an-llm-works/code/bigram_model.py
"""

import random
from collections import Counter, defaultdict

TRAINING_TEXT = """
the cat sat on the mat .
the dog sat on the rug .
the cat chased the dog .
the dog chased the ball .
the capital of france is paris .
the capital of italy is rome .
"""


def learn(text: str) -> dict[str, Counter]:
    """For every word, count the words that came right after it."""
    table: dict[str, Counter] = defaultdict(Counter)
    words = text.split()
    for word, following in zip(words, words[1:]):
        table[word][following] += 1
    return table


def next_word(table: dict[str, Counter], word: str, rng: random.Random) -> str:
    """Pick a next word at random, weighted by how often it followed `word`."""
    counts = table[word]
    return rng.choices(list(counts), weights=list(counts.values()))[0]


def generate(table: dict[str, Counter], prompt: str, rng: random.Random, limit: int = 12) -> str:
    """Predict a word, add it to the text, and repeat until a full stop."""
    words = prompt.split()
    while len(words) < limit and words[-1] != ".":
        words.append(next_word(table, words[-1], rng))
    return " ".join(words)


if __name__ == "__main__":
    rng = random.Random(7)  # fixed seed so the output is the same on every run
    table = learn(TRAINING_TEXT)

    print("What the table learned:")
    for word in ("the", "sat", "is"):
        print(f"  after {word!r}: {dict(table[word])}")

    print("\nFive sentences it wrote, starting from 'the':")
    for _ in range(5):
        print("  " + generate(table, "the", rng))

    print("\nThe prompt 'the capital of france is', completed 1,000 times:")
    endings = Counter(next_word(table, "is", rng) for _ in range(1000))
    for word, times in endings.most_common():
        print(f"  {word:6} {times}")
