"""Query rewriting: let a language model change the question before we search.

The search fails when the question and the page use different words. A
language model knows that "Amazon's store" is the AWS Marketplace. Three ways
to use that:

  rewrite   one new query, in the words a handbook would use
  variants  three different queries; search with each and fuse the lists
  imagine   a made-up passage that would answer the question; search with
            that passage in place of the question (known as HyDE)

Every reply is kept in data/cache/rewrites.json, so only the first run calls
the API. Needs an Anthropic API key in a .env file at the repo root.

Run:  uv run --env-file .env book/part-2-retrieval/02-better-retrieval/code/rewrite.py
"""

import json
import os
import re
import sys
import time
from pathlib import Path

from embed import CACHE
from hybrid import both, fuse, table
from pipeline import by_meaning
from questions import TUNE

MODEL = "claude-haiku-5-5"
PRICE = (0.10, 0.50)  # dollars per million tokens (input, output), December 2026
PROMPTS = Path(__file__).parent / "prompts"
FILE = CACHE / "rewrites.json"
replies: dict[str, dict] = json.loads(FILE.read_text()) if FILE.exists() else {}


def ask(prompt: str, question: str) -> str:
    """The model's reply to one prompt and one question, from the cache if we have asked before."""
    key = f"{MODEL}|{prompt}|{question}"
    if key not in replies:
        import anthropic

        started = time.perf_counter()
        response = anthropic.Anthropic().messages.create(
            model=MODEL, max_tokens=300, system=(PROMPTS / f"{prompt}.txt").read_text(encoding="utf-8").strip(),
            messages=[{"role": "user", "content": question}],
            thinking={"type": "disabled"})   # a rewrite sits in front of every search, so it has to be quick
        text = "".join(block.text for block in response.content if block.type == "text")
        replies[key] = {"text": text.strip(), "seconds": time.perf_counter() - started,
                        "in": response.usage.input_tokens, "out": response.usage.output_tokens}
        CACHE.mkdir(parents=True, exist_ok=True)
        part = FILE.with_suffix(f".{os.getpid()}.part")   # write a new file and swap it in
        part.write_text(json.dumps(replies, indent=1))
        os.replace(part, FILE)
        dropped = lost_strings(question, replies[key]["text"])
        if dropped:
            print(f"warning: the {prompt} of {question!r} dropped {dropped}", file=sys.stderr)
    return replies[key]["text"]


def lost_strings(question: str, reply: str) -> list[str]:
    """The strings the question put in quotes that the reply no longer contains, character for character."""
    return [exact for exact in re.findall(r'"([^"]+)"', question) if exact not in reply]


def rewritten(search):
    return lambda question: search(ask("rewrite", question))


def with_original(search):
    """Search with the question as asked and with the rewrite, and fuse the two lists."""
    return lambda question: fuse(search(question), search(ask("rewrite", question)))


def variants(search):
    def method(question: str) -> list[int]:
        queries = [question] + [line.strip() for line in ask("variants", question).splitlines() if line.strip()][:3]
        return fuse(*[search(query) for query in queries])
    return method


def imagined(search):
    return lambda question: search(ask("imagine", question))


def cost(prompt: str, questions) -> str:
    """Tokens, price and time of the calls made for these questions with this prompt."""
    used = [replies[f"{MODEL}|{prompt}|{item.question}"] for item in questions]
    dollars = sum(r["in"] * PRICE[0] + r["out"] * PRICE[1] for r in used) / 1e6
    seconds = sorted(r["seconds"] for r in used)
    return (f"{prompt:<10}{len(used):>5} calls{sum(r['in'] for r in used) / len(used):>8.0f} in"
            f"{sum(r['out'] for r in used) / len(used):>6.0f} out"
            f"   ${dollars / len(used) * 1000:.3f} per 1,000 questions   typical {seconds[len(seconds) // 2]:.1f} s")


if __name__ == "__main__":
    print(f"{len(TUNE)} tuning questions\n")
    table({
        "by meaning (chapter 5)": by_meaning,
        "meaning, rewritten": rewritten(by_meaning),
        "meaning, imagined answer": imagined(by_meaning),
        "both, fused": both,
        "fused, rewritten": rewritten(both),
        "fused, original + rewrite": with_original(both),
        "fused, three variants": variants(both),
        "fused, imagined answer": imagined(both),
    }, TUNE)

    print("\nwhat each kind of call costs (per question):")
    for prompt in ("rewrite", "variants", "imagine"):
        print("  " + cost(prompt, TUNE))

    print("\nsome rewrites:")
    shown = [item for item in TUNE if item.kind in ("paraphrase", "identifier", "natural")]
    for item in shown[:2] + shown[len(shown) // 2:len(shown) // 2 + 2] + shown[-2:]:
        print(f"  [{item.kind}] {item.question}\n      -> {ask('rewrite', item.question)}")

    print("\nrewrites that lost a quoted string:")
    for item in TUNE:
        for exact in lost_strings(item.question, ask("rewrite", item.question)):
            print(f"  {exact!r} in: {item.question}\n      -> {ask('rewrite', item.question)}")
