"""Basic RAG in one file: chunk, embed, search, prompt, answer.

This is the smallest version that works. It has no keyword search, no query
rewriting, no refusal and no citations. rag.py is the version with those.

Needs an Anthropic API key in a .env file at the repo root, and the pages that
fetch_handbook.py downloads.

Run:  uv run --env-file .env book/part-2-retrieval/03-rag-pipeline-end-to-end/code/basic_rag.py "Can I promise a customer a refund?"
"""

import sys

import anthropic
import numpy as np

from chunking import Chunk, by_heading, chunk_all
from embed import embed
from handbook import load_pages

MODEL = "claude-haiku-5-5"
RULES = """You help support engineers at GitLab, a software company. Use the excerpts from
the internal support handbook to answer the question. Answer in one to three sentences."""


# Ahead of time
def build_index() -> tuple[list[Chunk], np.ndarray]:
    chunks = chunk_all(load_pages(), by_heading, size=256, lead_ins=True)
    vectors = embed([chunk.to_embed(with_heading=True) for chunk in chunks])   # one row per chunk
    return chunks, vectors


# For each question
def search(question: str, chunks: list[Chunk], vectors: np.ndarray, k: int = 5) -> list[Chunk]:
    scores = vectors @ embed([question])[0]          # one similarity score per chunk
    return [chunks[i] for i in np.argsort(-scores)[:k]]


def build_prompt(question: str, found: list[Chunk]) -> str:
    excerpts = "\n\n".join(f'<excerpt number="{n}" from="{chunk.heading}">\n{chunk.text}\n</excerpt>'
                           for n, chunk in enumerate(found, 1))
    return f"{excerpts}\n\nQuestion: {question}"


def answer(question: str, found: list[Chunk]) -> str:
    response = anthropic.Anthropic().messages.create(
        model=MODEL, max_tokens=1000, thinking={"type": "disabled"},
        system=RULES, messages=[{"role": "user", "content": build_prompt(question, found)}])
    return "".join(block.text for block in response.content if block.type == "text")


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "Can I promise a customer a refund?"
    chunks, vectors = build_index()
    found = search(question, chunks, vectors)
    for n, chunk in enumerate(found, 1):
        print(f"[{n}] {chunk.heading}")
    print(f"\n{answer(question, found)}")
