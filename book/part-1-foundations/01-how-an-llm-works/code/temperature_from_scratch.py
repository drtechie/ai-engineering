"""Temperature from scratch: how a model picks the next token.

A model gives every possible next token a score. Temperature reshapes
those scores into probabilities before one token is picked at random.

Run:  uv run book/part-1-foundations/01-how-an-llm-works/code/temperature_from_scratch.py
"""

import math
import random
from collections import Counter

# Made-up scores for the token after "The capital of France is".
# A real model produces a score like this for every token it knows.
SCORES = {"Paris": 6.0, "a": 3.5, "located": 3.0, "Lyon": 2.0, "London": 1.0}


def probabilities(scores: dict[str, float], temperature: float) -> dict[str, float]:
    """Softmax with temperature: divide each score, then normalize to sum to 1."""
    scaled = {token: score / temperature for token, score in scores.items()}
    biggest = max(scaled.values())
    exps = {token: math.exp(value - biggest) for token, value in scaled.items()}
    total = sum(exps.values())
    return {token: value / total for token, value in exps.items()}


def sample(probs: dict[str, float], rng: random.Random) -> str:
    """Pick one token at random, weighted by its probability."""
    return rng.choices(list(probs), weights=list(probs.values()))[0]


def keep_top_k(probs: dict[str, float], k: int) -> dict[str, float]:
    """Top-k: keep only the k most likely tokens, then make them sum to 1 again."""
    kept = sorted(probs, key=probs.get, reverse=True)[:k]
    total = sum(probs[token] for token in kept)
    return {token: probs[token] / total for token in kept}


def keep_top_p(probs: dict[str, float], p: float) -> dict[str, float]:
    """Top-p: keep the most likely tokens until their probabilities add up to p."""
    kept, running = [], 0.0
    for token in sorted(probs, key=probs.get, reverse=True):
        kept.append(token)
        running += probs[token]
        if running >= p:
            break
    return {token: probs[token] / running for token in kept}


def show(title: str, probs: dict[str, float], rng: random.Random) -> None:
    picks = Counter(sample(probs, rng) for _ in range(1000))
    print(f"\n{title}")
    for token in SCORES:
        print(f"  {token:8} p = {probs.get(token, 0):.3f}   picked {picks[token]:4} / 1000")


if __name__ == "__main__":
    rng = random.Random(7)  # fixed seed so the output is the same on every run
    for temperature in (0.2, 1.0, 2.0):
        show(f"temperature = {temperature}", probabilities(SCORES, temperature), rng)

    # Two more ways to cut off the unlikely tokens, both at temperature 2.0.
    hot = probabilities(SCORES, 2.0)
    show("temperature = 2.0, top-k = 2", keep_top_k(hot, 2), rng)
    show("temperature = 2.0, top-p = 0.8", keep_top_p(hot, 0.8), rng)
