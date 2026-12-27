"""Who may read what: a filter after the search, or before it.

Every contract belongs to one department, decided from its title. An asker
belongs to one department and may read that department's contracts only.
Each tuning question is asked twice: by someone who may read the contract it
is about, and by someone who may not. A third test asks questions that name
no contract, for people who may read only five contracts.

  no filter       search everything, show the first 20
  filter after    search everything, take the first 20, drop what the asker may not read
  filter before   search only what the asker may read, show the first 20
  look up first   find the contract the question names. If the asker may not
                  read it, stop and call no model. Otherwise search inside it.

Run:  uv run --env-file .env book/part-2-retrieval/04-design-policy-archive-qa/code/permissions.py
"""

import random
from collections import Counter
from functools import cache

from answering import answer, cited, grade
from archive import archive, named
from asked import TUNE, Question
from chunking import Chunk
from llm import together
from register import register
from contracts import load_contracts
from wrong_contract import holds, overlaps, share

K = 20
RULES = [("marketing", ("sponsor", "endorse", "promot", "brand", "marketing", "affiliate", "advertis")),
         ("supply", ("distribut", "resell", "supply", "manufactur", "franchise", "agency", "transport", "outsourc")),
         ("technology", ("licen", "develop", "hosting", "maintenance", "software", "intellectual", "content", "service", "consult"))]
DEPARTMENTS = [name for name, _ in RULES] + ["corporate"]
REFUSED = "Nothing among the documents you may read answers this."
GENERAL = {"Governing Law": "Which law governs our agreements?",
           "Anti-Assignment": "Can our agreements be assigned without the other side's consent?",
           "Cap On Liability": "Is our liability capped, and at what?",
           "Audit Rights": "What audit rights do our agreements give?",
           "Insurance": "What insurance do our agreements require?"}


def narrow(trials: int = 40, size: int = 5) -> None:
    """A question that names no contract, from someone who may read only five. No model is called."""
    index, pick = archive(True), random.Random(8)
    rows = {"filter after, from the first 20": [], "filter after, from the first 100": [], "filter before": []}
    for kind, question in GENERAL.items():
        have = [contract for contract in load_contracts() if contract.said(kind)]
        order = index.search(question)
        for _ in range(trials):
            mine = {contract.name: contract for contract in pick.sample(have, size)}
            def useful(chunks):
                return any(overlaps(chunk, mine[chunk.page].labels[kind]) for chunk in chunks)
            for name, chunks in (("filter after, from the first 20", [index.chunks[p] for p in order[:20] if index.chunks[p].page in mine]),
                                 ("filter after, from the first 100", [index.chunks[p] for p in order[:100] if index.chunks[p].page in mine][:K]),
                                 ("filter before", [index.chunks[p] for p in index.search(question, set(mine))[:K]])):
                rows[name].append((len(chunks), useful(chunks)))
    total = len(GENERAL) * trials
    print(f"\n{len(GENERAL)} questions that name no contract, each asked by {trials} people who may read only {size} contracts:")
    print(f"{'':<34}{'excerpts left':>14}{'none left':>11}{'a clause of the right kind':>28}")
    print(f"{'':<34}{'on average':>14}{'':>11}{'among them':>28}")
    for name, found in rows.items():
        print(f"{name:<34}{sum(n for n, _ in found) / total:>14.1f}{share(sum(n == 0 for n, _ in found), total):>11}"
              f"{share(sum(hit for _, hit in found), total):>28}")


def department(title: str) -> str:
    """The department a contract belongs to: the first rule with a word stem found in its register title."""
    return next((name for name, stems in RULES if any(stem in title.lower() for stem in stems)), "corporate")


@cache
def owner() -> dict[str, str]:
    return {name: department(record.title) for name, record in register().items()}


def readable(asker: str) -> set[str]:
    return {name for name, home in owner().items() if home == asker}


def outsider(item: Question) -> str:
    """A department that may not read this question's contract: the next one in the list."""
    return DEPARTMENTS[(DEPARTMENTS.index(owner()[item.contract]) + 1) % len(DEPARTMENTS)]


def retrieve(question: str, asker: str, design: str, depth: int = K) -> list[Chunk]:
    index, may = archive(True), readable(asker)
    if design == "filter before":
        return [index.chunks[p] for p in index.search(question, may)[:K]]
    found = [index.chunks[p] for p in index.search(question)[:depth]]
    return found if design == "no filter" else [chunk for chunk in found if chunk.page in may][:K]


def look_up_first(question: str, asker: str) -> list[Chunk] | None:
    """None when the question names contracts and the asker may read none of them."""
    index, may, about = archive(True), readable(asker), named(question)
    if about and not about & may:
        return None
    return [index.chunks[p] for p in index.search(question, (about & may) or may)[:K]]


def answers(items: list[Question], askers: list[str], design: str):
    if design == "look up first":
        found = [look_up_first(item.question, asker) for item, asker in zip(items, askers)]
    else:
        found = [retrieve(item.question, asker, design) for item, asker in zip(items, askers)]
    replies = together([lambda item=item, chunks=chunks: answer(item.question, chunks) if chunks else
                        {"data": {"found": False, "source": 0, "quote": "", "answer": ""}} for item, chunks in zip(items, found)])
    verdicts = together([lambda item=item, reply=reply: grade(item.question, item.answer, reply) for item, reply in zip(items, replies)])
    return found, replies, verdicts


if __name__ == "__main__":
    sizes = Counter(owner().values())
    print("contracts by department: " + ", ".join(f"{name} {sizes[name]}" for name in DEPARTMENTS) + "\n")
    n = len(TUNE)

    insiders = [owner()[item.contract] for item in TUNE]
    print(f"{n} questions, each asked by someone who MAY read the contract:")
    print(f"{'':<34}{'right clause among':>20}{'excerpts the':>14}")
    print(f"{'':<34}{'the excerpts':>20}{'model gets':>14}")
    for design, depth in (("no filter", K), ("filter after", K), ("filter after", 100), ("filter before", K)):
        found = [retrieve(item.question, asker, design, depth) for item, asker in zip(TUNE, insiders)]
        hit = sum(any(holds(chunk, item) for chunk in chunks) for item, chunks in zip(TUNE, found))
        name = design + (f", from the first {depth}" if design == "filter after" else "")
        print(f"{name:<34}{share(hit, n):>20}{sum(len(chunks) for chunks in found) / n:>14.1f}")
    empty = sum(not retrieve(item.question, asker, "filter after") for item, asker in zip(TUNE, insiders))
    print(f"filter after, from the first {K}: {empty} questions were left with no excerpt at all\n")

    narrow()

    outsiders = [outsider(item) for item in TUNE]
    print(f"the same {n} questions, each asked by someone who may NOT read the contract:")
    print(f"{'':<34}{'answered':>10}{'excerpts shown from':>22}{'quoted a':>20}{'graded':>9}")
    print(f"{'':<34}{'':>10}{'a contract off limits':>22}{'different contract':>20}{'correct':>9}")
    for design in ("no filter", "filter after", "filter before", "look up first"):
        found, replies, verdicts = answers(TUNE, outsiders, design)
        answered = sum(reply["data"]["found"] for reply in replies)
        leaked = sum(any(chunk.page not in readable(asker) for chunk in chunks or []) for chunks, asker in zip(found, outsiders))
        other = sum(chunks is not None and cited(reply, chunks) is not None and cited(reply, chunks).page != item.contract
                    for item, reply, chunks in zip(TUNE, replies, found))
        print(f"{design:<34}{share(answered, n):>10}{share(leaked, n):>22}{share(other, n):>20}{share(verdicts.count('correct'), n):>9}")
    refused = sum(look_up_first(item.question, asker) is None for item, asker in zip(TUNE, outsiders))
    print(f"\nlook up first: {refused} of {n} questions were refused before any search, with the same fixed reply as \"no answer\"\n  \"{REFUSED}\"")

    found, replies, verdicts = answers(TUNE, outsiders, "filter before")
    print("\none answer with the filter before the search and no look-up:")
    for item, reply, chunks, asker in zip(TUNE, replies, found, outsiders):
        chunk = cited(reply, chunks)
        if chunk is not None and chunk.page != item.contract and item.kind == "Governing Law":
            print(f"  asked by {asker}: {item.question}\n  the contract (off limits) says: {item.answer[:200]}\n  quoted from: {chunk.heading}"
                  f"\n  answer: {reply['data']['answer'][:300]}")
            break
