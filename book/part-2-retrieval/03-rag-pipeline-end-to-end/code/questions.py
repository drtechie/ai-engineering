"""The test set, grown from chapter 5's 60 questions to 150, and split in two.

Each question has one page that answers it and a short passage copied exactly
from that page. A result is a hit when the chunk it returns holds the passage.
The passages are GitLab's text (CC BY-SA 4.0).

Five kinds of question:

  natural      the way a support engineer would type it, with no rule about wording
  same-words   the question uses the page's own words
  paraphrase   the same thing in other words, avoiding the page's words on purpose
  identifier   the question quotes an exact string: an error message, a channel, a tag
  exception    what is not allowed, or when a rule does not apply

The split: half the questions of each kind are for TUNING. We look at them as
often as we like while choosing settings. The other half is HELD BACK. We
score on it once, at the end, with the settings already fixed.

Run:  uv run book/part-2-retrieval/03-rag-pipeline-end-to-end/code/questions.py
"""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from handbook import load_pages

KINDS = ["natural", "same-words", "paraphrase", "identifier", "exception"]


@dataclass(frozen=True)
class Question:
    kind: str
    question: str
    page: str     # the page that answers it
    answer: str   # a passage copied from that page


QUESTIONS = [
    Question(**item)
    for item in json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
]


def split(questions: list[Question]) -> tuple[list[Question], list[Question]]:
    """Within each kind, order the questions by a fingerprint of their text and deal them out in turn."""
    tune, held = [], []
    for kind in KINDS:
        of_kind = [item for item in questions if item.kind == kind]
        of_kind.sort(key=lambda item: hashlib.sha256(item.question.encode()).hexdigest())
        tune += of_kind[0::2]
        held += of_kind[1::2]
    return tune, held


TUNE, HELD = split(QUESTIONS)


if __name__ == "__main__":
    pages = {page.path: page.text for page in load_pages()}
    for item in QUESTIONS:
        homes = [path for path, text in pages.items() if item.answer in text]
        assert homes == [item.page], (item.question, homes)
    print(f"{len(QUESTIONS)} questions on {len({item.page for item in QUESTIONS})} pages, "
          "each passage found once, on its own page\n")
    print(f"{'kind':<14}{'all':>5}{'tuning':>8}{'held back':>11}")
    for kind in KINDS:
        count = [sum(item.kind == kind for item in group) for group in (QUESTIONS, TUNE, HELD)]
        print(f"{kind:<14}{count[0]:>5}{count[1]:>8}{count[2]:>11}")
    print(f"{'':<14}{len(QUESTIONS):>5}{len(TUNE):>8}{len(HELD):>11}")
