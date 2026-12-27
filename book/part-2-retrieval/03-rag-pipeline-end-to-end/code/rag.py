"""Retrieval-augmented generation, end to end: search, build a prompt, answer.

  retrieve   chapter 6's search: by meaning and by words, with the question
             and three variants of it, all fused. The first k chunks.
  prompt     the chunks, numbered, then the question
  answer     one call to a language model

Every reply is kept in data/cache/answers.json, so only the first run calls
the API. Needs an Anthropic API key in a .env file at the repo root.

Run:  uv run --env-file .env book/part-2-retrieval/03-rag-pipeline-end-to-end/code/rag.py "your question"
"""

import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

from embed import CACHE
from hybrid import both
from pipeline import chunks
from rewrite import variants

SMALL = "claude-haiku-5-5"
BIG = "claude-opus-5-5"
PRICE = {SMALL: (0.10, 0.50), BIG: (4.00, 20.00)}  # dollars per million tokens (input, output), December 2026
PROMPTS = Path(__file__).parent / "prompts"
FILE = CACHE / "answers.json"
K = 5

search = variants(both)
replies: dict[str, dict] = json.loads(FILE.read_text()) if FILE.exists() else {}
lock = threading.Lock()


def retrieve(question: str, k: int = K, without_page: str | None = None) -> list[int]:
    """The first k chunks for a question. `without_page` drops one page's chunks from the results, to test a missing answer."""
    order = search(question)
    if without_page:
        order = [position for position in order if chunks()[position].page != without_page]
    return order[:k]


def numbered(texts: list[str], headings: list[str]) -> str:
    """The excerpts as the model sees them: numbered, each under the heading path of its section.

    The heading and the text go in as they are. A heading with a double quote in it
    (the handbook has 46) ends the `from` attribute early, and a page containing
    </excerpt> would end its excerpt. A product should escape both; see the
    chapter, "What a real system adds". The measured runs used this version.
    """
    return "\n\n".join(
        f'<excerpt number="{number}" from="{heading}">\n{text.strip()}\n</excerpt>'
        for number, (text, heading) in enumerate(zip(texts, headings), 1))


def user_message(question: str, positions: list[int]) -> str:
    """Excerpts first, question last."""
    if not positions:
        return f"Question: {question}"
    found = [chunks()[position] for position in positions]
    return numbered([chunk.text for chunk in found], [chunk.heading for chunk in found]) + f"\n\nQuestion: {question}"


@cache
def system(prompt: str) -> str:
    return (PROMPTS / f"{prompt}.txt").read_text(encoding="utf-8").strip()


def settings(model: str) -> dict:
    """The small model answers without thinking first, to keep the wait short. The large one cannot switch it off."""
    if model == SMALL:
        return {"max_tokens": 1000, "thinking": {"type": "disabled"}}
    return {"max_tokens": 4000, "output_config": {"effort": "low"}}


def ask(model: str, system_text: str, user, **extra) -> dict:
    """One call to the model, from the cache if we have made it before. `user` is a string or a list of blocks."""
    request = {**settings(model), **extra}
    key = hashlib.sha256(json.dumps([model, system_text, user, request], sort_keys=True).encode()).hexdigest()[:24]
    if key not in replies:
        import anthropic

        started = time.perf_counter()
        response = anthropic.Anthropic().messages.create(
            model=model, system=system_text, messages=[{"role": "user", "content": user}], **request)
        if response.stop_reason == "max_tokens":
            print(f"warning: a reply was cut off at {request['max_tokens']} tokens; its text is incomplete")
        reply = {"text": "".join(block.text for block in response.content if block.type == "text").strip(),
                 "seconds": time.perf_counter() - started, "stop": response.stop_reason,
                 "in": response.usage.input_tokens, "out": response.usage.output_tokens}
        cited = [{"text": block.text, "cites": [{"source": cite.document_index + 1, "quote": cite.cited_text}
                                                for cite in block.citations]}
                 for block in response.content if block.type == "text" and getattr(block, "citations", None)]
        if cited:
            reply["cited"] = cited
        with lock:
            replies[key] = reply
    return replies[key]


def save() -> None:
    with lock:
        CACHE.mkdir(parents=True, exist_ok=True)
        part = FILE.with_suffix(".part")
        part.write_text(json.dumps(replies, indent=1))
        os.replace(part, FILE)


def together(jobs: list, workers: int = 8) -> list:
    """Run many calls side by side and keep their replies. A job is a function that takes nothing."""
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda job: job(), jobs))
    save()
    return results


def answer(question: str, positions: list[int], prompt: str = "grounded", model: str = SMALL) -> dict:
    return ask(model, system(prompt), user_message(question, positions))


def dollars(model: str, used: list[dict]) -> float:
    return sum(reply["in"] * PRICE[model][0] + reply["out"] * PRICE[model][1] for reply in used) / 1e6


def typical(numbers: list[float]) -> float:
    return sorted(numbers)[len(numbers) // 2]


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "Can I promise a customer a refund?"
    positions = retrieve(question)
    print(user_message(question, positions))
    for prompt in ("plain", "grounded"):
        reply = answer(question, positions, prompt)
        print(f"\n--- {prompt} prompt: {reply['in']} tokens in, {reply['out']} out, {reply['seconds']:.1f} s ---\n{reply['text']}")
    save()
