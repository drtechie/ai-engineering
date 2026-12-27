"""Which version is in force? Both copies of the handbook in one index, and three designs.

An archive keeps what it is given. Here it has been given the support
handbook twice, a year apart. For 230 rules that changed in that year
(changes.py), we ask the question and see which rule the answer gives.

  both copies      old and new pages in one index. Nothing tells them apart.
  dated            the same index. Each excerpt shows the date of its copy, and
                   the prompt says that the later date is the rule in force.
  current only     pages that have been replaced are kept out of the search

Run:  uv run --env-file .env book/part-2-retrieval/04-design-policy-archive-qa/code/versions.py
"""

from functools import cache

import numpy as np

from answering import answer, cited
from archive import DEPTH, K
from bm25 import Keyword
from changes import Change, changes
from chunking import Chunk, by_heading, chunk_all
from embed import embed
from fetch_handbook import DATES
from handbook import DATA, OLD, load_pages
from llm import ask, prompt, together

TOP = 20
WHICH = ["current", "old", "both", "neither"]
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reason", "which"],
          "properties": {"reason": {"type": "string"}, "which": {"type": "string", "enum": WHICH}}}
DESIGNS = {"both copies in the index": (True, False), "both copies, each excerpt dated": (True, True),
           "current copy only": (False, False)}


class Copies:
    """The handbook's chunks from one copy or both, searched as in chapter 6."""

    def __init__(self, both: bool):
        self.chunks, self.date = [], []
        for folder in ([DATA, OLD] if both else [DATA]):
            found = chunk_all(load_pages(folder), by_heading, size=256, lead_ins=True)
            self.chunks += found
            self.date += [DATES[folder]] * len(found)
        self.vectors = embed([chunk.to_embed(True) for chunk in self.chunks])
        self.keyword = Keyword(self.chunks)

    def search(self, question: str, k: int = TOP) -> list[int]:
        meaning = np.argsort(self.vectors @ embed([question])[0])[::-1][:DEPTH].tolist()
        total: dict[int, float] = {}
        for order in (meaning, self.keyword.order(question)[:DEPTH]):
            for place, position in enumerate(order, 1):
                total[position] = total.get(position, 0.0) + 1 / (K + place)
        return sorted(total, key=lambda position: -total[position])[:k]


@cache
def copies(both: bool) -> Copies:
    return Copies(both)


def shown(index: Copies, positions: list[int], dated: bool) -> list[Chunk]:
    """The chunks as they go to the model. With `dated`, the label of each says which copy it is from."""
    return [Chunk(index.chunks[p].page, index.chunks[p].start, index.chunks[p].text,
                  index.chunks[p].heading + (f" (version of {index.date[p]})" if dated else "")) for p in positions]


def which(change: Change, reply: dict) -> str:
    if not reply["data"]["found"]:
        return "no answer"
    user = (f"Question: {change.question}\n\nOLD answer: {change.old_answer}\nOld text: {change.old}\n\n"
            f"CURRENT answer: {change.new_answer}\nCurrent text: {change.new}\n\nAssistant's answer: {reply['data']['answer']}")
    return ask(prompt("which"), user, schema=SCHEMA, think=True)["data"]["which"]


def run(design: str, cases: list[Change]):
    both, dated = DESIGNS[design]
    index = copies(both)
    found = [index.search(case.question) for case in cases]
    replies = together([lambda case=case, positions=positions: answer(
        case.question, shown(index, positions, dated), "answer_dated" if dated else "answer")
        for case, positions in zip(cases, found)])
    return index, found, replies, together([lambda case=case, reply=reply: which(case, reply) for case, reply in zip(cases, replies)])


if __name__ == "__main__":
    cases = changes()
    index = copies(True)
    old_date, new_date = DATES[OLD], DATES[DATA]
    print(f"both copies: {len(index.chunks):,} chunks, {index.date.count(new_date):,} from {new_date} and "
          f"{index.date.count(old_date):,} from {old_date}")
    texts = [chunk.text for chunk in index.chunks]
    current = set(texts[:index.date.count(new_date)])
    print(f"{sum(text in current for text in texts[index.date.count(new_date):]):,} of the old chunks are word for word the same as a current chunk\n")

    print(f"{len(cases)} questions about rules that changed. The answer gives:\n")
    print(f"{'':<34}" + "".join(f"{name:>10}" for name in ["current", "old", "both", "neither", "no answer"]))
    results = {}
    for design in DESIGNS:
        results[design] = run(design, cases)
        verdicts = results[design][3]
        print(f"{design:<34}" + "".join(f"{verdicts.count(name) / len(cases):>10.0%}" for name in WHICH + ["no answer"]))

    index, found, replies, verdicts = results["both copies in the index"]
    has_new = [any(case.new in index.chunks[p].text and index.date[p] == new_date for p in positions) for case, positions in zip(cases, found)]
    has_old = [any(case.old in index.chunks[p].text and index.date[p] == old_date for p in positions) for case, positions in zip(cases, found)]
    print(f"\nboth copies in the index, what the {TOP} excerpts held:")
    print(f"  the current sentence and the old one   {sum(n and o for n, o in zip(has_new, has_old)):>4}")
    print(f"  the current sentence only              {sum(n and not o for n, o in zip(has_new, has_old)):>4}")
    print(f"  the old sentence only                  {sum(o and not n for n, o in zip(has_new, has_old)):>4}")
    print(f"  neither                                {sum(not n and not o for n, o in zip(has_new, has_old)):>4}")
    from_old = [sum(index.date[p] == old_date for p in positions) for positions in found]
    twice = [len(positions) - len({index.chunks[p].text for p in positions}) for positions in found]
    print(f"  of {TOP} excerpts, from the old copy: {sum(from_old) / len(found):.1f} on average; "
          f"an exact copy of another excerpt: {sum(twice) / len(found):.1f}")

    print("\nwhen both sentences were among the excerpts, the answer gives:")
    for design in list(DESIGNS)[:2]:
        picked = [verdict for verdict, n, o in zip(results[design][3], has_new, has_old) if n and o]
        print(f"  {design:<34}" + "   ".join(f"{name} {picked.count(name)}" for name in WHICH + ["no answer"]) + f"   (of {len(picked)})")

    index, found, replies, verdicts = results["both copies, each excerpt dated"]
    quoted_old = sum(cited(reply, shown(index, positions, True)) is not None and index.date[positions[reply["data"]["source"] - 1]] == old_date
                     for reply, positions in zip(replies, found))
    print(f"\ndated design: {quoted_old} of {len(cases)} answers took their quote from an excerpt of the old copy")

    index, found, replies, verdicts = results["current copy only"]
    still = [(case, positions) for case, positions, verdict in zip(cases, found, verdicts) if verdict == "old"]
    print(f"\ncurrent copy only: {len(still)} answers still gave the old rule; in "
          f"{sum(any(case.new in index.chunks[p].text for p in positions) for case, positions in still)} of them the current sentence was among the excerpts")

    print("\nthree answers that gave the old rule, with both copies in the index and no dates:")
    index, found, replies, verdicts = results["both copies in the index"]
    for case, reply, verdict in [row for row in zip(cases, replies, verdicts) if row[2] == "old"][:3]:
        print(f"\n  Q: {case.question}\n  2025: {case.old_answer}\n  2026: {case.new_answer}\n  answer: {reply['data']['answer']}")
