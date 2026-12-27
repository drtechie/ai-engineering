"""The test questions: one about each contract, written from the labels people made.

Each question names a contract the way a colleague would, by the kind of
agreement and one party ("our distributor agreement with Electric City"), and
asks about one kind of clause. The answer key is the span, or spans, that
CUAD's annotators marked as that clause in that contract.

The questions come from fixed sentence patterns, not from a person, so they
are more alike than real questions would be. The split works as in chapter 6:
half are for TUNING, half are HELD BACK and scored once at the end.

Run:  uv run book/part-2-retrieval/04-design-policy-archive-qa/code/asked.py
"""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass

from contracts import Contract, load_contracts
from register import COMPANY, companies, plain

PATTERNS = {
    "Governing Law": ["Which law governs {the}?", "Under {the}, whose law applies?"],
    "Expiration Date": ["How long does {the} run?", "When does {the} end?"],
    "Anti-Assignment": ["Can {the} be assigned to someone else without consent?",
                        "Under {the}, may a party transfer its rights without the other's approval?"],
    "Cap On Liability": ["Is liability capped under {the}, and at what?",
                         "What limit on damages does {the} set?"],
    "Audit Rights": ["What audit rights does {the} give?", "Under {the}, who may inspect whose books and records?"],
    "Termination For Convenience": ["Can {the} be ended without cause, and with how much notice?",
                                    "Under {the}, may a party terminate for convenience?"],
    "Renewal Term": ["Does {the} renew, and for how long each time?", "What happens to {the} when its first term is over?"],
    "Insurance": ["What insurance does {the} require?", "Under {the}, who has to carry insurance, and how much?"],
}
KINDS = list(PATTERNS)


@dataclass(frozen=True)
class Question:
    kind: str                           # the kind of clause asked about
    question: str
    contract: str                       # the name of the one contract it is about
    spans: tuple[tuple[int, str], ...]  # where that clause is in the contract, and its text

    @property
    def answer(self) -> str:
        return "\n".join(" ".join(text.split()) for _, text in self.spans)


def short(party: str) -> str:
    """ "Electric City Corp." -> "Electric City": the way people say a company's name."""
    while COMPANY.search(party) and len(party.split()) > 1:
        party = COMPANY.sub("", party).strip(" ,.")
    return party


def called(contract: Contract) -> str:
    """ "distributor agreement": the labeled title in lower case, or plain "agreement" if it is long or missing."""
    title = " ".join((contract.said("Document Name") or [""])[0].split()).lower()
    return title if 0 < len(title.split()) <= 6 and "agreement" in title else "agreement"


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def build() -> list[Question]:
    contracts = sorted(load_contracts(), key=lambda contract: fingerprint(contract.name))
    # A (party, title) pair must point at one contract only, or the question has no single right answer.
    pairs = Counter((plain(short(party)), called(contract)) for contract in contracts for party in companies(contract))
    made, used = [], Counter()
    for contract in contracts:
        parties = [party for party in companies(contract)
                   if len(plain(short(party))) >= 4 and pairs[(plain(short(party)), called(contract))] == 1]
        kinds = [kind for kind in KINDS if kind in contract.labels]
        if not parties or not kinds:
            continue
        kind = min(kinds, key=lambda kind: (used[kind], KINDS.index(kind)))   # keep the kinds in balance
        used[kind] += 1
        party = min(parties, key=fingerprint)
        the = f"our {called(contract)} with {short(party)}"
        pattern = PATTERNS[kind][int(fingerprint(contract.name), 16) % 2]
        made.append(Question(kind, pattern.format(the=the), contract.name, tuple(contract.labels[kind])))
    return made


QUESTIONS = build()
TUNE = [item for item in QUESTIONS if int(fingerprint(item.question), 16) % 2 == 0]
HELD = [item for item in QUESTIONS if int(fingerprint(item.question), 16) % 2 == 1]

if __name__ == "__main__":
    print(f"{len(QUESTIONS)} questions about {len(load_contracts())} contracts: {len(TUNE)} for tuning, {len(HELD)} held back\n")
    for kind in KINDS:
        print(f"  {kind:<30}{sum(item.kind == kind for item in QUESTIONS):>4}")
    print()
    for item in TUNE[:4]:
        print(f"Q: {item.question}\n   {re.sub(chr(10), ' / ', item.answer)[:200]}\n")
