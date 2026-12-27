"""Chapter 6's query rewriting, cut down to the one method this chapter uses.

A language model writes three variants of the question. We search with the
question and with each variant, and fuse the lists. Replies are kept in
data/cache/rewrites.json, the same file chapter 6 wrote, so questions already
rewritten there cost nothing here.
"""

import json
import os
import threading
import time
from pathlib import Path

from embed import CACHE
from hybrid import fuse

MODEL = "claude-haiku-5-5"
PROMPTS = Path(__file__).parent / "prompts"
FILE = CACHE / "rewrites.json"
replies: dict[str, dict] = json.loads(FILE.read_text()) if FILE.exists() else {}
lock = threading.Lock()


def ask(prompt: str, question: str) -> str:
    """The model's reply to one prompt and one question, from the cache if we have asked before."""
    key = f"{MODEL}|{prompt}|{question}"
    if key not in replies:
        import anthropic

        started = time.perf_counter()
        response = anthropic.Anthropic().messages.create(
            model=MODEL, max_tokens=300, system=(PROMPTS / f"{prompt}.txt").read_text(encoding="utf-8").strip(),
            messages=[{"role": "user", "content": question}],
            thinking={"type": "disabled"})
        if response.stop_reason == "max_tokens":
            raise RuntimeError(f"the variants were cut off at 300 tokens: {question!r}")
        text = "".join(block.text for block in response.content if block.type == "text")
        with lock:   # many questions are rewritten side by side
            replies[key] = {"text": text.strip(), "seconds": time.perf_counter() - started,
                            "in": response.usage.input_tokens, "out": response.usage.output_tokens}
            CACHE.mkdir(parents=True, exist_ok=True)
            part = FILE.with_suffix(".part")    # write a copy, then swap it in, so a crash cannot leave half a file
            part.write_text(json.dumps(replies, indent=1))
            os.replace(part, FILE)
    return replies[key]["text"]


def variants(search):
    def method(question: str) -> list[int]:
        queries = [question] + [line.strip() for line in ask("variants", question).splitlines() if line.strip()][:3]
        return fuse(*[search(query) for query in queries])
    return method
