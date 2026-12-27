"""One call to a language model, kept in a cache so that a script calls the API only on its first run.

This is chapter 7's `ask`, moved to a file of its own. Replies are kept in
data/cache/archive.json. Needs an Anthropic API key in a .env file at the
repo root.
"""

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

from embed import CACHE

SMALL = "claude-haiku-5-5"
PRICE = (0.10, 0.50)   # dollars per million tokens (input, output) for the small model, December 2026
PROMPTS = Path(__file__).parent / "prompts"
FILE = CACHE / "archive.json"

replies: dict[str, dict] = json.loads(FILE.read_text()) if FILE.exists() else {}
lock = threading.Lock()


@cache
def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.txt").read_text(encoding="utf-8").strip()


def ask(system_text: str, user: str, schema: dict | None = None, think: bool = False) -> dict:
    """One call to the small model. With `schema`, the reply is JSON of that shape, already parsed."""
    request = {"max_tokens": 2000, "thinking": {"type": "adaptive" if think else "disabled"}}
    if schema:
        request["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
    key = hashlib.sha256(json.dumps([SMALL, system_text, user, request], sort_keys=True).encode()).hexdigest()[:24]
    if key not in replies:
        import anthropic
        started = time.perf_counter()
        response = anthropic.Anthropic(max_retries=6, timeout=60).messages.create(
            model=SMALL, system=system_text, messages=[{"role": "user", "content": user}], **request)
        reply = {"text": "".join(block.text for block in response.content if block.type == "text").strip(),
                 "seconds": time.perf_counter() - started, "stop": response.stop_reason,
                 "in": response.usage.input_tokens, "out": response.usage.output_tokens}
        with lock:
            replies[key] = reply
            fresh = len(replies) % 100 == 0
        if fresh:
            save()   # keep what we have paid for, even if the run is stopped
    reply = replies[key]
    if schema and reply["stop"] == "max_tokens":    # cut off: the JSON is incomplete and will not parse
        raise RuntimeError(f"a reply was cut off at {request['max_tokens']} tokens")
    return {**reply, "data": json.loads(reply["text"])} if schema else reply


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


def dollars(used: list[dict]) -> float:
    return sum(reply["in"] * PRICE[0] + reply["out"] * PRICE[1] for reply in used) / 1e6


def typical(numbers: list[float]) -> float:
    return sorted(numbers)[len(numbers) // 2]
