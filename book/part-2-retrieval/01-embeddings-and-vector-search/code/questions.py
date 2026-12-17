"""The test set: 60 questions about the handbook, each with the passage that answers it.

Every question has one page that answers it, and a short passage copied
exactly from that page. A search result counts as a hit when the chunk it
returns contains that passage. The passages are GitLab's text (CC BY-SA 4.0).

The questions come in four kinds:

  same-words   the question uses the page's own words
  paraphrase   the question says the same thing in other words
  identifier   the question quotes an exact string: an error message, a
               channel name, a setting
  exception    the question asks what is not allowed, or when a rule does
               not apply

Run:  uv run book/part-2-retrieval/01-embeddings-and-vector-search/code/questions.py
"""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from handbook import load_pages

KINDS = ["same-words", "paraphrase", "identifier", "exception"]


@dataclass
class Question:
    kind: str
    question: str
    page: str     # the page that answers it
    answer: str   # a passage copied from that page


QUESTIONS = [
    Question(**item)
    for item in json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
]


if __name__ == "__main__":
    # Check the test set against the pages: each passage must appear once, on its own page.
    pages = {page.path: page.text for page in load_pages()}
    for item in QUESTIONS:
        homes = [path for path, text in pages.items() if item.answer in text]
        assert homes == [item.page], (item.question, homes)
    print(f"{len(QUESTIONS)} questions, each passage found once, on its own page")
    for kind, count in Counter(item.kind for item in QUESTIONS).items():
        print(f"  {count:>2}  {kind}")
