"""Why the same input can give a different output: the order of additions.

Computers store decimal numbers with a tiny rounding error. Add the same
numbers in a different order and the rounding lands differently. That is
enough to flip a choice between two tokens whose scores are almost tied.

Run:  uv run book/part-1-foundations/01-how-an-llm-works/code/float_order.py
"""

import random
from collections import Counter


def add_up(numbers: list[float]) -> float:
    """Add numbers one after another, left to right, the way a plain loop does."""
    total = 0.0
    for number in numbers:
        total += number
    return total


if __name__ == "__main__":
    print("Same three numbers, two orders:")
    print(f"  (0.1 + 0.2) + 0.3 = {(0.1 + 0.2) + 0.3!r}")
    print(f"  0.1 + (0.2 + 0.3) = {0.1 + (0.2 + 0.3)!r}")

    # A token's score is the result of adding up a great many small numbers.
    # Here are 1,000 of them for the token "Paris".
    rng = random.Random(7)
    parts = [rng.uniform(-1, 1) for _ in range(1000)]

    # Add them up 1,000 times, in a different order each time.
    totals = []
    for _ in range(1000):
        rng.shuffle(parts)
        totals.append(add_up(parts))

    distinct = sorted(set(totals))
    print(f"\n1,000 numbers added in 1,000 different orders gave {len(distinct)} different totals.")
    print(f"  smallest: {distinct[0]!r}")
    print(f"  largest:  {distinct[-1]!r}")

    # Now a rival token, "Lyon", whose score falls inside that tiny range.
    # The model always takes the higher score. No randomness is involved.
    lyon = distinct[len(distinct) // 2]
    winners = Counter("Paris" if paris > lyon else "Lyon" for paris in totals)
    print("\nAlways picking the higher score, against a near-tied rival:")
    for token, times in winners.most_common():
        print(f"  {token} won {times} times")
