"""The scoreboard: the held-back questions, scored once, with every setting fixed.

Nothing was tuned on these 214 questions. The three designs of
wrong_contract.py are scored first. Then the whole slice (service.py: who is
asking, look up, search, answer, checks) answers each question twice, once
for someone who may read the contract and once for someone who may not.

Run:  uv run --env-file .env book/part-2-retrieval/04-design-policy-archive-qa/code/held_back.py
"""

from answering import VERDICTS, grade
from asked import HELD
from llm import together
from permissions import outsider, owner
from service import serve
from wrong_contract import report, share


def score(askers: list[str]) -> tuple[list[dict], list[str]]:
    results = together([lambda item=item, asker=asker: serve(asker, item.question) for item, asker in zip(HELD, askers)])
    def verdict(item, result) -> str:
        if result.get("refused"):
            return "refused"
        if "quote" not in result:
            return "no_answer"
        return grade(item.question, item.answer, {"data": {"found": True, "answer": result["reply"]}})
    return results, together([lambda item=item, result=result: verdict(item, result) for item, result in zip(HELD, results)])


if __name__ == "__main__":
    n = len(HELD)
    print(f"{n} held-back questions\n")
    report(HELD)

    print("\nthe whole slice, with its checks:")
    print(f"{'':<42}{'correct':>9}{'wrong':>9}{'no answer':>11}{'refused':>9}")
    for label, askers in (("asked by someone who may read it", [owner()[item.contract] for item in HELD]),
                          ("asked by someone who may not", [outsider(item) for item in HELD])):
        results, verdicts = score(askers)
        print(f"{label:<42}" + "".join(f"{share(verdicts.count(v), n):>{w}}" for v, w in zip(VERDICTS + ["refused"], (9, 9, 11, 9))))
        if label.endswith("read it"):
            stopped = [result["checks"] for result in results if "quote" not in result]
            shown = sum(verdict == "no_answer" and "quote" in result for result, verdict in zip(results, verdicts))
            print("    stopped by a check: " + ", ".join(f"{stopped.count(c)} × {c}" for c in sorted(set(stopped))))
            print(f"    shown to the asker but graded as no answer: {shown}")
