"""The final score, on the questions we held back.

The pipeline was chosen in combine.py, on the tuning questions: search by
meaning and by words, with the question and three rewrites of it, fuse the
lists, and re-rank the first 50 with the small re-ranker. Nothing is chosen
here. This script is meant to be run once.

It also prints what each step adds to the time and the price of one search.

Run:  uv run --env-file .env book/part-2-retrieval/02-better-retrieval/code/held_back.py
"""

import time

from hybrid import both, by_words, table
from embed import embed
from pipeline import by_meaning, chunks, vectors
from questions import HELD, TUNE
from rerank import SMALL, keep, reranked, scores
from rewrite import MODEL, PRICE, replies, variants

STEPS = {
    "by meaning (chapter 5)": by_meaning,
    "+ words, fused": both,
    "+ three variants": variants(both),
    "+ re-ranker (chosen)": reranked(variants(both)),
}


def typical(seconds: list[float]) -> float:
    return sorted(seconds)[len(seconds) // 2] * 1000


if __name__ == "__main__":
    print(f"{len(HELD)} held-back questions. One question is {1 / len(HELD):.1%}.\n")
    held = table(STEPS, HELD)
    keep(SMALL)

    print(f"\nthe same pipelines on the {len(TUNE)} tuning questions, for comparison:\n")
    tuned = table(STEPS, TUNE)

    print("\nwhat one search costs, step by step (typical time on this machine):")
    questions = [item.question for item in HELD[:20]]
    timed = {}
    fresh = lambda question: (vectors() @ embed([question], use_cache=False)[0]).argsort()   # no saved vectors
    for name, step in (("by meaning", fresh), ("by words", by_words)):
        step(questions[0])
        spent = []
        for question in questions:
            started = time.perf_counter()
            step(question)
            spent.append(time.perf_counter() - started)
        timed[name] = typical(spent)
    # Only this chapter's questions: later chapters add their own calls to the same cache file.
    calls = [replies[f"{MODEL}|variants|{item.question}"] for item in TUNE + HELD]
    timed["three variants (one model call)"] = typical([reply["seconds"] for reply in calls])
    dollars = sum(r["in"] * PRICE[0] + r["out"] * PRICE[1] for r in calls) / 1e6 / len(calls)
    texts = [chunk.to_embed(True) for chunk in chunks()[:50]]
    scores(questions[0], texts[:2], use_cache=False)
    spent = []
    for question in questions[:5]:
        started = time.perf_counter()
        scores(question, texts, use_cache=False)
        spent.append(time.perf_counter() - started)
    timed["re-rank 50 chunks"] = typical(spent)
    for name, ms in timed.items():
        price = f"${dollars * 1000:.2f} per 1,000 searches" if "variants" in name else "no charge, runs here"
        print(f"  {name:<34}{ms:>8.0f} ms   {price}")
