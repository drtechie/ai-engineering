"""Put the pieces together, on the tuning questions, and pick one pipeline.

Each row adds a step to the one before, or swaps one. This is where settings
get chosen, so this script may be run as often as we like. The held-back
questions are not touched here.

Run:  uv run --env-file .env book/part-2-retrieval/02-better-retrieval/code/combine.py
"""

from hybrid import both, table
from pipeline import by_meaning
from questions import TUNE
from rerank import SMALL, keep, reranked
from rewrite import variants, with_original

PIPELINES = {
    "by meaning (chapter 5)": by_meaning,
    "+ words, fused": both,
    "+ rewrite, fused in": with_original(both),
    "+ three variants instead": variants(both),
    "fused, then re-ranked": reranked(both),
    "rewrite, then re-ranked": reranked(with_original(both)),
    "variants, then re-ranked": reranked(variants(both)),
}

if __name__ == "__main__":
    print(f"{len(TUNE)} tuning questions\n")
    table(PIPELINES, TUNE)
    keep(SMALL)
