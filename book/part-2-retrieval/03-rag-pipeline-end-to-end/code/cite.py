"""Three ways to make an answer point at its source, and a check on each.

  markers    the prompt asks for [2] after each sentence
  quote      the reply has four fields, one of them a quote copied from an excerpt
  documents  the API's own citations: each excerpt is sent as a document, and
             the reply comes back with the cited text attached

For every answer we can check, with no model, whether it points at the
excerpt that holds the reference passage.

Run:  uv run --env-file .env book/part-2-retrieval/03-rag-pipeline-end-to-end/code/cite.py
"""

import json
import re

from grounding import among
from judge import REFUSAL, grade
from pipeline import chunks, holds
from questions import TUNE
from rag import SMALL, answer, ask, dollars, retrieve, save, system, together

QUOTE = {"type": "object", "additionalProperties": False, "required": ["found", "source", "quote", "answer"],
         "properties": {"found": {"type": "boolean"}, "source": {"type": "integer"},
                        "quote": {"type": "string"}, "answer": {"type": "string"}}}


def squeeze(text: str) -> str:
    return " ".join(text.split())


def with_quote(item, positions) -> dict:
    from rag import user_message
    reply = ask(SMALL, system("quote"), user_message(item.question, positions),
                output_config={"format": {"type": "json_schema", "schema": QUOTE}})
    if reply["stop"] == "max_tokens":    # cut off: the JSON is incomplete and will not parse
        raise RuntimeError(f"reply cut off for {item.question!r}")
    return reply | {"fields": json.loads(reply["text"])}


def with_documents(item, positions) -> dict:
    blocks = [{"type": "document", "title": chunks()[position].heading, "citations": {"enabled": True},
               "source": {"type": "text", "media_type": "text/plain", "data": chunks()[position].text}}
              for position in positions]
    return ask(SMALL, system("documents"), blocks + [{"type": "text", "text": f"Question: {item.question}"}])


def markers(text: str) -> list[int]:
    """Every number inside a marker: [2], [1, 3] and [1,2,3] all count, and [12] is twelve, not one."""
    return [int(n) for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text) for n in re.findall(r"\d+", group)]


def line(name: str, count: int, total: int) -> str:
    return f"  {name:<58}{count:>3} of {total}"


if __name__ == "__main__":
    cases = [(item, retrieve(item.question)) for item in TUNE]
    cases = [(item, positions) for item, positions in cases if among(item, positions)]
    right = [next(n for n, position in enumerate(positions, 1) if holds(chunks()[position], item)) for item, positions in cases]
    print(f"{len(cases)} tuning questions whose answer is among the five excerpts\n")

    marked = together([lambda c=c: answer(c[0].question, c[1]) for c in cases])
    answered = [(r, n) for r, n in zip(marked, right) if r["text"].strip() != REFUSAL]
    numbers = [markers(r["text"]) for r, _ in answered]
    print("markers: [2] after each sentence")
    print(line("answers given", len(answered), len(cases)))
    print(line("with at least one marker", sum(bool(found) for found in numbers), len(answered)))
    print(line("a marker points at an excerpt that does not exist", sum(any(n < 1 or n > 5 for n in found) for found in numbers), len(answered)))
    print(line("a marker points at the excerpt that holds the answer", sum(n in found for found, (_, n) in zip(numbers, answered)), len(answered)))
    print(f"  {'excerpts cited per answer, on average':<58}{sum(len(set(found)) for found in numbers) / len(answered):>5.1f}")

    quoted = together([lambda c=c: with_quote(*c) for c in cases])
    given = [(r["fields"], positions, n) for r, (_, positions), n in zip(quoted, cases, right) if r["fields"]["found"]]
    exact = [1 <= f["source"] <= 5 and f["quote"] in chunks()[p[f["source"] - 1]].text for f, p, _ in given]
    loose = [1 <= f["source"] <= 5 and squeeze(f["quote"]) in squeeze(chunks()[p[f["source"] - 1]].text) for f, p, _ in given]
    anywhere = [any(squeeze(f["quote"]) in squeeze(chunks()[position].text) for position in p) for f, p, _ in given]
    print("\nquote: a reply with four fields")
    print(line("answers given", len(given), len(cases)))
    print(line("the quote is in the named excerpt, character for character", sum(exact), len(given)))
    print(line("the same, ignoring line breaks and spacing", sum(loose), len(given)))
    print(line("the quote is in some excerpt, ignoring spacing", sum(anywhere), len(given)))
    print(line("the named excerpt is the one that holds the answer", sum(f["source"] == n for f, _, n in given), len(given)))
    print("  quotes that were not in the excerpt:")
    for (f, p, _), ok in zip(given, loose):
        if not ok:
            print(f"    quote:   {f['quote'][:150]}")
            if 1 <= f["source"] <= 5:
                text = squeeze(chunks()[p[f["source"] - 1]].text)
                start = max(text.find(squeeze(f["quote"])[:25]), 0)
                print(f"    excerpt: {text[start:start + 150]}")

    documents = together([lambda c=c: with_documents(*c) for c in cases])
    replied = [(r, positions, n) for r, (_, positions), n in zip(documents, cases, right) if r["text"].strip() != REFUSAL]
    cites = [[cite for block in r.get("cited", []) for cite in block["cites"]] for r, _, _ in replied]
    print("\ndocuments: citations from the API")
    print(line("answers given", len(replied), len(cases)))
    print(line("with at least one citation", sum(bool(found) for found in cites), len(replied)))
    print(line("every cited text is in its document, character for character",
               sum(bool(found) and all(c["quote"] in chunks()[p[c["source"] - 1]].text for c in found) for found, (_, p, _) in zip(cites, replied)), len(replied)))
    print(line("a citation points at the excerpt that holds the answer", sum(any(c["source"] == n for c in found) for found, (_, _, n) in zip(cites, replied)), len(replied)))

    print("\nNow hide the page that holds the answer, so that the passage is not among the excerpts:")
    blind = [(item, retrieve(item.question, without_page=item.page)) for item in TUNE]
    marked_blind = together([lambda c=c: answer(c[0].question, c[1]) for c in blind])
    grades = together([lambda c=c, r=r: grade(c[0], r["text"]) for c, r in zip(blind, marked_blind)])
    still = [(r, g) for r, g in zip(marked_blind, grades) if g != "no_answer"]
    quoted_blind = together([lambda c=c: with_quote(*c) for c in blind])
    claimed = [(c[0], r["fields"], c[1]) for r, c in zip(quoted_blind, blind) if r["fields"]["found"]]
    real = [1 <= f["source"] <= 5 and squeeze(f["quote"]) in squeeze(chunks()[p[f["source"] - 1]].text) for _, f, p in claimed]
    claimed_grades = together([lambda i=i, f=f: grade(i, f["answer"]) for i, f, _ in claimed])
    wrong = [g == "wrong" for g in claimed_grades]
    print(line("markers: answers given anyway", len(still), len(blind)))
    print(line("  of those, graded wrong", sum(g == "wrong" for _, g in still), len(still)))
    print(line("  of those, with a marker pointing at a real excerpt", sum(any(1 <= n <= 5 for n in markers(r["text"])) for r, _ in still), len(still)))
    print(line("quote: found = true anyway", len(claimed), len(blind)))
    print(line("  of those, graded wrong", sum(wrong), len(claimed)))
    print(line("  wrong, and the quote is in the named excerpt (ignoring spacing)", sum(r and w for r, w in zip(real, wrong)), sum(wrong)))
    shown = [(i, f) for (i, f, _), g in zip(claimed, claimed_grades) if g == "wrong"]
    for i, f in shown[:3]:
        print(f"\n    Q: {i.question}\n    the handbook says: {i.answer}\n    quote:  {squeeze(f['quote'])[:220]}\n    answer: {f['answer'][:320]}")

    print("\nwhat each way costs per question (small model):")
    for name, used in (("markers", marked), ("quote", quoted), ("documents", documents)):
        print(f"  {name:<10}{sum(r['in'] for r in used) / len(used):>7.0f} in{sum(r['out'] for r in used) / len(used):>6.0f} out"
              f"   ${dollars(SMALL, used) / len(used) * 1000:.2f} per 1,000   typical {sorted(r['seconds'] for r in used)[len(used) // 2]:.1f} s")

    item, positions = cases[0]
    print(f"\none question, three ways:\n  Q: {item.question}\n\n  markers:   {marked[0]['text']}\n\n  quote:     {json.dumps(quoted[0]['fields'], indent=2)}\n")
    print("  documents:")
    for block in documents[0].get("cited", []):
        print(f"    {block['text']}")
        for cite in block["cites"]:
            print(f"        <- document {cite['source']}: {cite['quote'].strip()[:110]!r}")
    save()
