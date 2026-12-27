"""The slice, end to end: one question from one asker.

  1. who is asking, and which contracts may they read
  2. does the question name a contract? look it up in the register
  3. search, inside the contracts that are both named and readable
  4. 20 excerpts and the question go to the small model
  5. checks on the reply before anyone sees it
  6. one line for the log

Run:  uv run --env-file .env book/part-2-retrieval/04-design-policy-archive-qa/code/service.py supply "Which law governs our distributor agreement with Electric City?"
"""

import sys
import time

from answering import answer, cited, quoted
from archive import archive, named
from llm import save
from permissions import DEPARTMENTS, REFUSED, readable
from register import register

K = 20
NOTHING = REFUSED   # one sentence for "no answer" and for "not yours to read", so that a refusal confirms nothing


def serve(asker: str, question: str) -> dict:
    index, may = archive(True), readable(asker)   # loaded once, when the service starts
    started = time.perf_counter()
    about = named(question)
    log = {"asker": asker, "question": question, "named": sorted(about), "readable": sorted(about & may)}
    if about and not about & may:
        return {**log, "reply": REFUSED, "checks": "refused before the search", "refused": True}
    found = [index.chunks[position] for position in index.search(question, (about & may) or may)[:K]]
    searched = time.perf_counter() - started
    reply = answer(question, found)
    data, source = reply["data"], cited(reply, found)
    log |= {"excerpts": len(found), "contracts": len({chunk.page for chunk in found}),
            "tokens": (reply["in"], reply["out"]), "search_s": round(searched, 2), "model_s": round(reply["seconds"], 1),
            "seconds": round(searched + reply["seconds"], 1)}
    if not data["found"] or source is None:
        return {**log, "reply": NOTHING, "checks": "the model found no answer"}
    if not quoted(reply, found):
        return {**log, "reply": NOTHING, "checks": "the quote is not in the excerpt it names"}
    if about and source.page not in about:
        return {**log, "reply": NOTHING, "checks": "the quote comes from a contract the question did not name"}
    return {**log, "reply": data["answer"], "quote": data["quote"], "source": source.heading, "checks": "passed"}


if __name__ == "__main__":
    asker = sys.argv[1] if len(sys.argv) > 1 else "supply"
    question = sys.argv[2] if len(sys.argv) > 2 else "Which law governs our distributor agreement with Electric City?"
    if asker not in DEPARTMENTS:
        raise SystemExit(f"The asker is one of: {', '.join(DEPARTMENTS)}")
    archive(True).search("warm up"), named("")   # load everything first, so that the log shows the time of one question
    result = serve(asker, question)
    for name in result["readable"]:
        print(f"named:  {register()[name].line}")
    print(f"\n{result['reply']}")
    if "quote" in result:
        print(f"\n  \"{result['quote']}\"\n  {result['source']}")
    print("\nlog: " + ", ".join(f"{key}={value}" for key, value in result.items() if key not in ("reply", "quote", "source", "named", "readable", "question", "refused")))
    save()
