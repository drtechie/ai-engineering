"""A tiny tokenizer built from scratch (byte-pair encoding).

It starts with single characters, then repeatedly merges the pair of
neighbors that appears most often. The merged pieces are the tokens.

Run:  uv run book/part-1-foundations/01-how-an-llm-works/code/tokens_from_scratch.py
"""

from collections import Counter

CORPUS = (
    "the model reads tokens . the model writes tokens . "
    "a token is a piece of a word . tokens are not words . "
    "the tokenizer splits words into tokens ."
)


def learn_merges(text: str, how_many: int) -> list[tuple[str, str]]:
    """Find the most common neighboring pairs, one merge at a time."""
    words = [list(word) + ["_"] for word in text.split()]  # "_" marks the end of a word
    merges = []
    for _ in range(how_many):
        pairs = Counter()
        for word in words:
            pairs.update(zip(word, word[1:]))
        if not pairs:
            break
        best = pairs.most_common(1)[0][0]
        merges.append(best)
        words = [apply_merge(word, best) for word in words]
    return merges


def apply_merge(pieces: list[str], pair: tuple[str, str]) -> list[str]:
    """Join every occurrence of `pair` in `pieces` into one piece."""
    out, i = [], 0
    while i < len(pieces):
        if i + 1 < len(pieces) and (pieces[i], pieces[i + 1]) == pair:
            out.append(pieces[i] + pieces[i + 1])
            i += 2
        else:
            out.append(pieces[i])
            i += 1
    return out


def tokenize(word: str, merges: list[tuple[str, str]]) -> list[str]:
    """Split one word into tokens by replaying the learned merges in order."""
    pieces = list(word) + ["_"]
    for pair in merges:
        pieces = apply_merge(pieces, pair)
    return pieces


if __name__ == "__main__":
    merges = learn_merges(CORPUS, how_many=25)
    print("First five merges learned:", merges[:5])
    for word in ["tokens", "tokenizer", "model", "modeling", "zebra"]:
        pieces = tokenize(word, merges)
        print(f"{word:10} -> {pieces}  ({len(pieces)} tokens)")
