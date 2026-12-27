"""Load the contracts that fetch_contracts.py downloaded, with the marks people made on them.

A contract here is one long text and a set of labels. A label says "this span
of the text is the governing-law clause" and gives the place where the span
starts. We keep the text exactly as it was filed, odd spacing and all.

Run:  uv run book/part-2-retrieval/04-design-policy-archive-qa/code/contracts.py
"""

import json
import re
from dataclasses import dataclass, field
from functools import cache

from fetch_contracts import FILE


@dataclass
class Contract:
    name: str     # the dataset's own identifier, taken from the file name
    text: str
    labels: dict[str, list[tuple[int, str]]] = field(default_factory=dict)   # kind of clause -> (start, text) spans

    def said(self, kind: str) -> list[str]:
        """The text of every span marked as this kind of clause."""
        return [text for _, text in self.labels.get(kind, [])]


@cache
def load_contracts() -> list[Contract]:
    """Every contract, in the dataset's order."""
    if not FILE.exists():
        raise SystemExit("No contracts found. Run fetch_contracts.py first.")
    found = []
    for entry in json.loads(FILE.read_text(encoding="utf-8"))["data"]:
        paragraph = entry["paragraphs"][0]
        labels = {}
        for item in paragraph["qas"]:
            kind = item["id"].rsplit("__", 1)[1]
            spans = sorted({(answer["answer_start"], answer["text"]) for answer in item["answers"]})
            if spans:
                labels[kind] = spans
        found.append(Contract(entry["title"].strip(), paragraph["context"], labels))
    return found


def words(text: str) -> int:
    return len(text.split())


if __name__ == "__main__":
    contracts = load_contracts()
    counts = sorted(words(contract.text) for contract in contracts)
    print(f"{len(contracts)} contracts, {sum(counts):,} words")
    print(f"shortest {counts[0]:,}, typical {counts[len(counts) // 2]:,}, longest {counts[-1]:,}")
    kinds = sorted({kind for contract in contracts for kind in contract.labels},
                   key=lambda kind: -sum(kind in contract.labels for contract in contracts))
    print(f"\n{len(kinds)} kinds of clause are marked. The most common:")
    for kind in kinds[:8]:
        print(f"  {kind:<28}{sum(kind in contract.labels for contract in contracts):>4} contracts")
    one = contracts[0]
    print(f"\n{one.name}")
    for kind in ("Parties", "Governing Law"):
        print(f"  {kind}: " + " | ".join(re.sub(r"\s+", " ", text)[:90] for text in one.said(kind)))
