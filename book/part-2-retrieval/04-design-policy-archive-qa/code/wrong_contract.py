"""The right clause from the wrong contract: three designs, same questions.

  as it was     chapter 6's hybrid search (without chapter 7's question
                variants) pointed at the contracts. Chunks are embedded
                and indexed as they are. The model is told the file name.
  with lines    the contract's register line goes in front of every chunk, in the
                vectors, in the keyword index and in what the model is shown
  look up       the same, and first the contract named in the question is looked
                up in the register. The search then runs inside that contract only.

A result is right when it is a chunk of the contract asked about and overlaps
the span that the annotators marked as that clause. Any overlap counts, so
the measure is a lenient one.

Run:  uv run --env-file .env book/part-2-retrieval/04-design-policy-archive-qa/code/wrong_contract.py
"""

from functools import cache

from answering import VERDICTS, answer, cited, grade, quoted
from archive import archive, named
from asked import TUNE, Question
from chunking import Chunk
from contracts import load_contracts
from llm import dollars, together, typical

K = 20
DESIGNS = {"as it was": (False, False), "with lines": (True, False), "look up": (True, True)}
NAMES = {"as it was": "chapter 6's hybrid search, as it was", "with lines": "register line on every chunk",
         "look up": "look the contract up, search inside it"}


@cache
def by_name() -> dict:
    return {contract.name: contract for contract in load_contracts()}


def overlaps(chunk: Chunk, spans) -> bool:
    end = chunk.start + len(chunk.text)
    return any(start < end and chunk.start < start + len(text) for start, text in spans)


def holds(chunk: Chunk, item: Question) -> bool:
    return chunk.page == item.contract and overlaps(chunk, item.spans)


def twin(chunk: Chunk, item: Question) -> bool:
    """The same kind of clause, in some other contract."""
    return chunk.page != item.contract and overlaps(chunk, by_name()[chunk.page].labels.get(item.kind, []))


def retrieve(question: str, design: str, k: int = K) -> list[Chunk]:
    lines, look_up = DESIGNS[design]
    index = archive(lines)
    allowed = (named(question) or None) if look_up else None
    return [index.chunks[position] for position in index.search(question, allowed)[:k]]


def run(design: str, questions: list[Question]) -> tuple[list, list, list]:
    """For every question: the chunks found, the model's reply, and the verdict."""
    found = [retrieve(item.question, design) for item in questions]
    replies = together([lambda item=item, chunks=chunks: answer(item.question, chunks) for item, chunks in zip(questions, found)])
    verdicts = together([lambda item=item, reply=reply: grade(item.question, item.answer, reply)
                         for item, reply in zip(questions, replies)])
    return found, replies, verdicts


def share(count: int, total: int) -> str:
    return f"{count / total:.0%}" if total else "-"


def report(questions: list[Question], designs=tuple(DESIGNS)) -> dict:
    results = {design: run(design, questions) for design in designs}
    n = len(questions)
    print("the search:")
    print(f"{'':<42}{'right clause in the':>20}{'first result is the same':>28}{'of the first 20,':>20}")
    print(f"{'':<42}{'first 5':>10}{'first 20':>10}{'clause, another contract':>28}{'from the right one':>20}")
    for design in designs:
        found = results[design][0]
        top5 = sum(any(holds(chunk, item) for chunk in chunks[:5]) for item, chunks in zip(questions, found))
        top20 = sum(any(holds(chunk, item) for chunk in chunks) for item, chunks in zip(questions, found))
        first = sum(twin(chunks[0], item) for item, chunks in zip(questions, found) if chunks)
        inside = sum(sum(chunk.page == item.contract for chunk in chunks) for item, chunks in zip(questions, found))
        print(f"{NAMES[design]:<42}{share(top5, n):>10}{share(top20, n):>10}{share(first, n):>28}{inside / n:>20.1f}")
    print("\nthe answers (20 excerpts, small model):")
    print(f"{'':<42}{'correct':>9}{'wrong':>9}{'no answer':>11}{'answered from':>18}{'of those,':>12}")
    print(f"{'':<42}{'':>9}{'':>9}{'':>11}{'another contract':>18}{'quote real':>12}")
    for design in designs:
        found, replies, verdicts = results[design]
        other = [(reply, chunks) for item, reply, chunks in zip(questions, replies, found)
                 if cited(reply, chunks) is not None and cited(reply, chunks).page != item.contract]
        real = sum(quoted(reply, chunks) for reply, chunks in other)
        print(f"{NAMES[design]:<42}" + "".join(f"{share(verdicts.count(v), n):>{w}}" for v, w in zip(VERDICTS, (9, 9, 11)))
              + f"{f'{len(other)} of {n}':>18}{f'{real} of {len(other)}':>12}")
    return results


if __name__ == "__main__":
    print(f"{len(TUNE)} tuning questions, {len(archive(False).chunks):,} chunks from {len(load_contracts())} contracts\n")
    results = report(TUNE)

    found, replies, verdicts = results["as it was"]
    print("\nthe answers of the first design, split by where the quoted excerpt came from:")
    for label, test in (("from the contract asked about", lambda item, chunk: chunk.page == item.contract),
                        ("from another contract", lambda item, chunk: chunk.page != item.contract)):
        picked = [verdict for item, reply, chunks, verdict in zip(TUNE, replies, found, verdicts)
                  if cited(reply, chunks) is not None and test(item, cited(reply, chunks))]
        print(f"  {label:<32}{len(picked):>4}   correct {picked.count('correct'):>3}   wrong {picked.count('wrong'):>3}")

    print("\none of them:")
    for item, reply, chunks, verdict in zip(TUNE, replies, found, verdicts):
        chunk = cited(reply, chunks)
        if chunk is not None and chunk.page != item.contract and verdict == "wrong" and quoted(reply, chunks) and twin(chunk, item):
            print(f"  Q: {item.question}\n  the contract says: {item.answer[:300]}\n  excerpt {reply['data']['source']} is from: {chunk.page}"
                  f"\n  quote:  {reply['data']['quote'][:300]}\n  answer: {reply['data']['answer'][:400]}")
            break

    missing = [(item, chunks) for item, chunks in zip(TUNE, results["as it was"][0]) if not any(holds(chunk, item) for chunk in chunks)]
    said = [verdicts[TUNE.index(item)] for item, _ in missing]
    print(f"\nfirst design: the clause was not among the excerpts for {len(missing)} questions: "
          + ", ".join(f"{said.count(v)} {v}" for v in VERDICTS))
    near = sum(any(twin(chunk, item) for chunk in chunks) for item, chunks in zip(TUNE, results["as it was"][0]))
    print(f"first design: the same kind of clause from another contract was among the 20 excerpts for {near} of {len(TUNE)} questions")
    index = archive(False)
    halves = [(sum(index.chunks[p].page == item.contract for p in index.by_meaning(item.question)[:K]),
               sum(index.chunks[p].page == item.contract for p in index.by_words(item.question)[:K])) for item in TUNE]
    print(f"first design: of each half's own first 20, from the right contract: {sum(a for a, _ in halves) / len(TUNE):.1f} by meaning, "
          f"{sum(b for _, b in halves) / len(TUNE):.1f} by words")

    exact = sum(named(item.question) == {item.contract} for item in TUNE)
    lost = [item for item in TUNE if named(item.question) and item.contract not in named(item.question)]
    none = [item for item in TUNE if not named(item.question)]
    print(f"\nthe look-up: {len(TUNE) - len(lost) - len(none)} of {len(TUNE)} questions led to the right contract, "
          f"{len(none)} to none (the search then runs over everything), {len(lost)} to a wrong one "
          f"({exact} to that contract alone, the rest to two or three that include it)")
    for item in lost[:3]:
        print(f"  wrong: {item.question}")

    found, replies, verdicts = results["look up"]
    wrong = [(item, reply, chunks) for item, reply, chunks, verdict in zip(TUNE, replies, found, verdicts) if verdict == "wrong"]
    print(f"\nlast design, the {len(wrong)} answers graded wrong: in {sum(holds(cited(reply, chunks), item) for item, reply, chunks in wrong if cited(reply, chunks))} "
          f"the quote came from a chunk that overlaps the labeled clause")
    for item, reply, chunks in wrong[:3]:
        print(f"  Q: {item.question}\n  labeled: {' '.join(item.answer.split())[:220]}\n  answer:  {reply['data']['answer'][:260]}\n")

    print(f"\none answer, last design: {typical([r['in'] for r in replies])} tokens in, {typical([r['out'] for r in replies])} out, "
          f"typical {typical([r['seconds'] for r in replies]):.1f} s, ${dollars(replies) / len(replies) * 1000:.2f} per 1,000 questions")
