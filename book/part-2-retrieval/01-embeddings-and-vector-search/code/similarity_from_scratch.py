"""Search by meaning, first attempt: count words, then compare the counts.

Each sentence becomes a list of numbers, one per word in the vocabulary: how
many times that word appears. Two sentences are compared by the angle between
their lists (cosine similarity). No model is involved.

It works when the question and the answer share words. Watch what happens
when they do not.

Run:  uv run book/part-2-retrieval/01-embeddings-and-vector-search/code/similarity_from_scratch.py
"""

import math
import re

# Five sentences written for this demo, in the style of a support handbook.
SENTENCES = [
    "A refund must be requested within 45 days of the purchase.",
    "Reset the password from the sign-in page.",
    "An invoice can be downloaded from the billing page.",
    "The trial ends after 30 days.",
    "Do not share a customer's email address in a public issue.",
]

QUESTIONS = [
    "How many days do I have to request a refund?",
    "Can I get my money back?",
]


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def count_vector(text: str, vocabulary: list[str]) -> list[int]:
    """One number per vocabulary word: how often it appears in the text."""
    found = tokens(text)
    return [found.count(word) for word in vocabulary]


def cosine(a: list[float], b: list[float]) -> float:
    """1.0 when two lists point the same way, 0.0 when they share nothing."""
    dot = sum(x * y for x, y in zip(a, b))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))
    if length_a == 0 or length_b == 0:
        return 0.0
    return dot / (length_a * length_b)


if __name__ == "__main__":
    vocabulary = sorted({word for sentence in SENTENCES for word in tokens(sentence)})
    print(f"vocabulary: {len(vocabulary)} words, so every sentence becomes {len(vocabulary)} numbers")
    first = count_vector(SENTENCES[0], vocabulary)
    print(f"first sentence: {first}\n")

    vectors = [count_vector(sentence, vocabulary) for sentence in SENTENCES]
    for question in QUESTIONS:
        asked = count_vector(question, vocabulary)
        print(question)
        ranked = sorted(zip(vectors, SENTENCES), key=lambda pair: -cosine(asked, pair[0]))
        for vector, sentence in ranked:
            print(f"  {cosine(asked, vector):.2f}  {sentence}")
        print()
