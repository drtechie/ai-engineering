"""Turn text into vectors with a small model that runs on this machine.

The model is BAAI/bge-small-en-v1.5: 33 million weights, a 67 MB download,
English only. For each text it returns 384 numbers. The `fastembed` library
runs it on the CPU, with no account and no API key. The first run downloads
the model.

Embedding a few thousand chunks takes a minute or two, so finished vectors
are kept in data/cache/. The cache key is the model name plus the text: change
either and the text is embedded again.

Run:  uv run book/part-2-retrieval/01-embeddings-and-vector-search/code/embed.py
"""

import atexit
import hashlib
import os
import warnings
from functools import cache
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # no download bars in our output
warnings.filterwarnings("ignore", module="huggingface_hub")

MODEL = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384
MAX_TOKENS = 512  # the model reads this many tokens of a text and no more
CACHE = Path(__file__).resolve().parents[4] / "data" / "cache"


@cache
def model(name: str = MODEL):
    from fastembed import TextEmbedding  # imported late: loading it takes a second

    return TextEmbedding(name)


@cache
def tokenizer():
    """The model's own tokenizer, with its length limit switched off, for counting."""
    from tokenizers import Tokenizer

    counting = Tokenizer.from_str(model().model.tokenizer.to_str())
    counting.no_truncation()
    return counting


def count_tokens(text: str) -> int:
    """Tokens the model would see, including the two markers it adds at the ends."""
    return len(tokenizer().encode(text).ids)


def _key(name: str, text: str) -> str:
    return hashlib.sha256(f"{name}\n{text}".encode()).hexdigest()


_unsaved: set[str] = set()


@cache
def _kept(name: str) -> dict[str, np.ndarray]:
    """Every vector this model has made before, read from disk once per run."""
    file = CACHE / (hashlib.sha256(name.encode()).hexdigest()[:12] + ".npz")
    return dict(np.load(file)) if file.exists() else {}


def _save(name: str) -> None:
    """Write to a new file and swap it in, so another script never reads a half-written cache."""
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / (hashlib.sha256(name.encode()).hexdigest()[:12] + ".npz")
    part = file.with_suffix(f".{os.getpid()}.part.npz")
    np.savez(part, **_kept(name))
    os.replace(part, file)


def embed(texts: list[str], use_cache: bool = True, name: str = MODEL) -> np.ndarray:
    """One row of numbers per text (384 of them for our model). Every row has length 1."""
    texts = list(texts)
    rows = _kept(name) if use_cache else {}
    missing = [text for text in dict.fromkeys(texts) if _key(name, text) not in rows]
    if missing:
        for text, vector in zip(missing, model(name).embed(missing, batch_size=32)):
            rows[_key(name, text)] = vector.astype(np.float32)
        if use_cache and name not in _unsaved:
            _unsaved.add(name)
            atexit.register(_save, name)   # once, when the script ends
    return np.stack([rows[_key(name, text)] for text in texts])


if __name__ == "__main__":
    vectors = embed(["How do I get my money back?"], use_cache=False)
    vector = vectors[0]
    print(f"model       {MODEL}")
    print(f"shape       {vectors.shape}")
    print("first five  " + ", ".join(f"{x:.4f}" for x in vector[:5]))
    print(f"length      {np.linalg.norm(vector):.4f}")
