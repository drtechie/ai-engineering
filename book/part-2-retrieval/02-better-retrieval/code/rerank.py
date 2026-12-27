"""Re-ranking: let a slower model read the question and each candidate together.

An embedding model reads the question alone and the chunk alone, and we compare
two vectors. That is why it is fast: the chunks were embedded once, ahead of
time. A re-ranker (a cross-encoder) reads the question and one chunk as a
single text and returns one number: how well this chunk answers this question.
It cannot be prepared ahead of time, so it is far too slow for 4,308 chunks.

So: search first, cheaply, for a few dozen candidates. Then re-rank only those.

Scores are kept in data/cache/, so a second run takes seconds.

Run:  uv run book/part-2-retrieval/02-better-retrieval/code/rerank.py
"""

import hashlib
import json
import logging
import os
import time
import warnings
from functools import cache

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore", module="huggingface_hub")
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

from fastembed.rerank.cross_encoder import TextCrossEncoder  # noqa: E402

from embed import CACHE  # noqa: E402
from hybrid import both, table  # noqa: E402
from pipeline import by_meaning, chunks  # noqa: E402
from questions import TUNE  # noqa: E402

SMALL = "Xenova/ms-marco-MiniLM-L-6-v2"   # 80 MB
LARGER = "BAAI/bge-reranker-base"         # 1 GB
CANDIDATES = 50


@cache
def model(name: str) -> TextCrossEncoder:
    return TextCrossEncoder(name)


@cache
def saved(name: str) -> dict[str, float]:
    file = CACHE / f"rerank-{hashlib.sha256(name.encode()).hexdigest()[:12]}.json"
    return json.loads(file.read_text()) if file.exists() else {}


def keep(name: str) -> None:
    """Save the scores: to a new file first, then swap it in, so a crash never leaves half a file."""
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / f"rerank-{hashlib.sha256(name.encode()).hexdigest()[:12]}.json"
    part = file.with_suffix(f".{os.getpid()}.part")
    part.write_text(json.dumps(saved(name)))
    os.replace(part, file)


def scores(question: str, texts: list[str], name: str = SMALL, use_cache: bool = True) -> list[float]:
    """One score per text: how well it answers the question, according to the re-ranker."""
    keys = [hashlib.sha256(f"{question}\n{text}".encode()).hexdigest() for text in texts]
    known = saved(name) if use_cache else {}
    missing = [i for i, key in enumerate(keys) if key not in known]
    if missing:
        fresh = list(model(name).rerank(question, [texts[i] for i in missing]))
        known.update({keys[i]: float(score) for i, score in zip(missing, fresh)})
    return [known[key] for key in keys]


def reranked(first, name: str = SMALL, candidates: int = CANDIDATES):
    """Turn a search method into one that re-ranks its first `candidates` results."""
    def method(question: str) -> list[int]:
        order = first(question)[:candidates]
        marks = scores(question, [chunks()[position].to_embed(True) for position in order], name)
        return [position for _, position in sorted(zip(marks, order), key=lambda pair: -pair[0])]
    return method


if __name__ == "__main__":
    print(f"{len(TUNE)} tuning questions. Each search hands its first {CANDIDATES} chunks to the re-ranker.\n")
    table({
        "by meaning (chapter 5)": by_meaning,
        "meaning, small re-ranker": reranked(by_meaning),
        "meaning, larger re-ranker": reranked(by_meaning, LARGER),
        "both, fused": both,
        "fused, small re-ranker": reranked(both),
        "fused, larger re-ranker": reranked(both, LARGER),
    }, TUNE)
    keep(SMALL), keep(LARGER)

    print("\nhow many candidates to re-rank (fused search, small re-ranker):")
    print(f"{'candidates':<12}{'answer among them':>19}{'in the top 5 after':>20}")
    from pipeline import rank, recall
    for n in (10, 20, 50, 100):
        before = [rank(both(item.question)[:n], item) for item in TUNE]
        after = [rank(reranked(both, SMALL, n)(item.question), item) for item in TUNE]
        print(f"{n:<12}{recall(before, n):>19.0%}{recall(after, 5):>20.0%}")
    keep(SMALL)

    print("\ntime to re-rank the candidates for one question, on this machine:")
    question = "What should I do about a request I cannot find?"
    texts = [chunk.to_embed(True) for chunk in chunks()[:100]]
    for name in (SMALL, LARGER):
        scores(question, texts[:2], name, use_cache=False)   # warm up
        for n in (10, 50, 100):
            started = time.perf_counter()
            scores(question, texts[:n], name, use_cache=False)
            print(f"  {name:<32}{n:>4} chunks{(time.perf_counter() - started) * 1000:>9.0f} ms")
