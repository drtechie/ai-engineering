"""Attention from scratch, on a toy example.

Every word starts as a list of numbers (a vector). Attention lets a word
pull in information from the words around it, so the same word ends up
with different numbers in different sentences.

The vectors are hand-picked for the demo. Position 0 means "about money"
and position 1 means "about nature". A real model learns its vectors,
uses hundreds or thousands of positions, and none of them has a label.

Run:  uv run book/part-1-foundations/01-how-an-llm-works/code/toy_attention.py
"""

import math

VECTORS = {
    "the": [0.1, 0.1],
    "river": [0.0, 1.0],
    "money": [1.0, 0.0],
    "bank": [0.6, 0.6],  # could be either, so it sits in the middle
}

SHARPNESS = 4.0  # a real model learns how sharply to focus; we fix it


def dot(a: list[float], b: list[float]) -> float:
    """How similar two vectors are: multiply matching positions and add up."""
    return sum(x * y for x, y in zip(a, b))


def softmax(scores: list[float]) -> list[float]:
    """Turn any list of scores into weights that add up to 1."""
    exps = [math.exp(score - max(scores)) for score in scores]
    return [value / sum(exps) for value in exps]


def attend(sentence: list[str], position: int) -> tuple[list[float], list[float]]:
    """Return the attention weights and the new vector for one word."""
    me = VECTORS[sentence[position]]
    others = [VECTORS[word] for word in sentence]
    weights = softmax([SHARPNESS * dot(me, other) for other in others])
    new_vector = [
        sum(weight * other[i] for weight, other in zip(weights, others))
        for i in range(len(me))
    ]
    return weights, new_vector


if __name__ == "__main__":
    print(f"'bank' on its own:  money={VECTORS['bank'][0]:.2f}  nature={VECTORS['bank'][1]:.2f}")
    for sentence in (["the", "river", "bank"], ["the", "money", "bank"]):
        weights, new_vector = attend(sentence, position=2)
        print(f"\n{' '.join(sentence)}")
        for word, weight in zip(sentence, weights):
            print(f"  'bank' pays {weight:.0%} of its attention to {word!r}")
        print(f"  'bank' after attention:  money={new_vector[0]:.2f}  nature={new_vector[1]:.2f}")

    # Attention weights always add up to 1, so more words means less for each.
    # We pad the sentence with filler words and watch 'river' lose its share.
    print("\nthe river bank, with filler words added in front:")
    for filler in (0, 10, 100, 1000):
        sentence = ["the"] * filler + ["the", "river", "bank"]
        weights, new_vector = attend(sentence, position=len(sentence) - 1)
        to_river = weights[-2]
        print(
            f"  {filler:4} filler words: {to_river:4.0%} of attention on 'river', "
            f"nature={new_vector[1]:.2f}"
        )
