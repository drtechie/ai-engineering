"""Find the rules that changed between the two copies of the handbook.

Step 1, by program: on every page that exists in both copies, pair each
sentence that is gone from the new copy with the most similar sentence that
is new in it. Links and emphasis marks are ignored, so a moved link is not a
change.

Step 2, by the small model: for each pair, did the rule change, or only the
wording? If the rule changed, the model writes a question whose answer is
different under the two versions.

The questions are written by a model and nobody checked them one by one.
Run this file to read them.

Run:  uv run --env-file .env book/part-2-retrieval/04-design-policy-archive-qa/code/changes.py
"""

import difflib
import re
from dataclasses import dataclass
from functools import cache

from handbook import DATA, OLD, load_pages
from llm import ask, prompt, together

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["changed", "question", "old_answer", "new_answer"],
          "properties": {"changed": {"type": "boolean"}, "question": {"type": "string"},
                         "old_answer": {"type": "string"}, "new_answer": {"type": "string"}}}


@dataclass(frozen=True)
class Change:
    page: str
    old: str          # the sentence in the 2025 copy
    new: str          # the sentence that replaced it
    question: str
    old_answer: str
    new_answer: str


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [part.strip(" -*>|") for part in parts if 60 <= len(part.strip(" -*>|")) <= 400]


def bare(sentence: str) -> str:
    """The sentence without link targets, emphasis marks or case: what a reader would read."""
    sentence = re.sub(r"\]\([^)]*\)", "]", sentence)
    return re.sub(r"[^a-z0-9 ]", "", sentence.lower()).strip()


def pairs() -> list[tuple[str, str, str]]:
    """(page, old sentence, new sentence) for sentences that were rewritten, not just moved."""
    old_pages = {page.path: page.text for page in load_pages(OLD)}
    found = []
    for page in load_pages(DATA):
        before = old_pages.get(page.path)
        if before is None or before == page.text:
            continue
        gone, came = sentences(before), sentences(page.text)
        still = {bare(sentence) for sentence in came}
        was = {bare(sentence) for sentence in gone}
        came = [sentence for sentence in came if bare(sentence) not in was]
        for sentence in dict.fromkeys(gone):
            if bare(sentence) in still or not came:
                continue
            match = max(came, key=lambda other: difflib.SequenceMatcher(None, bare(sentence), bare(other)).ratio())
            if 0.6 <= difflib.SequenceMatcher(None, bare(sentence), bare(match)).ratio() < 1:
                found.append((page.path, sentence, match))
    return found


@cache
def changes() -> list[Change]:
    """The pairs the model judged to be a changed rule, each with a question."""
    found = pairs()
    replies = together([lambda old=old, new=new: ask(prompt("changed"), f"First version: {old}\n\nSecond version: {new}", schema=SCHEMA)
                        for _, old, new in found])
    kept = [Change(page, old, new, reply["data"]["question"], reply["data"]["old_answer"], reply["data"]["new_answer"])
            for (page, old, new), reply in zip(found, replies) if reply["data"]["changed"] and reply["data"]["question"].strip()]
    return list({change.new: change for change in kept}.values())   # one question per new sentence


if __name__ == "__main__":
    old_pages, new_pages = load_pages(OLD), load_pages(DATA)
    shared = {page.path for page in old_pages} & {page.path for page in new_pages}
    texts = {page.path: page.text for page in old_pages}
    edited = sum(page.path in shared and texts[page.path] != page.text for page in new_pages)
    print(f"15 December 2025: {len(old_pages)} pages. 16 December 2026: {len(new_pages)} pages.")
    print(f"{len(shared)} pages are in both, and {edited} of those were edited in the year between.\n")
    print(f"sentences rewritten (found by program):        {len(pairs())}")
    print(f"of those, the rule changed (judged by a model, one question kept per new sentence): {len(changes())}\n")
    for change in changes():
        print(f"[{change.page}]\n  2025: {change.old}\n  2026: {change.new}\n  Q: {change.question}\n"
              f"  2025 answer: {change.old_answer}\n  2026 answer: {change.new_answer}\n")
