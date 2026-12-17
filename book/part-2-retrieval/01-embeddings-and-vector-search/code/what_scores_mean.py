"""The same five sentences and two questions, now with an embedding model.

Then three things about the scores that are easy to get wrong:
  1. unrelated sentences do not score near zero
  2. a sentence and its opposite score very high
  3. an exact code or number counts for little

Run:  uv run book/part-2-retrieval/01-embeddings-and-vector-search/code/what_scores_mean.py
"""

from embed import embed
from similarity_from_scratch import QUESTIONS, SENTENCES

UNRELATED = [
    ("The trial ends after 30 days.", "My cat sleeps on the radiator."),
    ("Reset the password from the sign-in page.", "The recipe needs two eggs and a lemon."),
    ("An invoice can be downloaded from the billing page.", "The river froze in January."),
]

OPPOSITES = [
    ("Refunds are allowed after 45 days.", "Refunds are not allowed after 45 days."),
    ("Share the customer's email address in the issue.", "Do not share the customer's email address in the issue."),
    ("The license has expired.", "The license has not expired."),
]

NEAR_MISSES = [
    ("The export failed with error code 5031.", "The export failed with error code 5013."),
    ("Invoice INV-2041 shows a total of $0.", "Invoice INV-2042 shows a total of $0."),
    ("A refund must be requested within 45 days.", "A refund must be requested within 14 days."),
]


def score(a: str, b: str) -> float:
    """Cosine similarity. The model's vectors have length 1, so it is a dot product."""
    first, second = embed([a, b])
    return float(first @ second)


if __name__ == "__main__":
    vectors = embed(SENTENCES)
    for question in QUESTIONS:
        asked = embed([question])[0]
        scores = vectors @ asked
        print(question)
        for position in scores.argsort()[::-1]:
            print(f"  {scores[position]:.2f}  {SENTENCES[position]}")
        print()

    for title, pairs in [
        ("Unrelated sentences", UNRELATED),
        ("A sentence and its opposite", OPPOSITES),
        ("One or two characters apart", NEAR_MISSES),
    ]:
        print(title)
        for a, b in pairs:
            print(f"  {score(a, b):.2f}  {a}  |  {b}")
        print()
