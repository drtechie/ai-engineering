"""Build the contract register: one small record per contract, filled in by a model.

Chapter 3 turned a support ticket into a record with a fixed shape. This is
the same step for a contract. The model reads the beginning and the end of
the contract, where the title, the parties and the date nearly always are,
and returns three fields. The search uses the record in two ways: as a line
put in front of every chunk of the contract, and as a list to look a
contract up in when a question names one.

CUAD's annotators marked the same three things by hand, so we can score the model.

Run:  uv run --env-file .env book/part-2-retrieval/04-design-policy-archive-qa/code/register.py
"""

import re
from dataclasses import dataclass
from functools import cache

from contracts import Contract, load_contracts
from llm import ask, dollars, prompt, together, typical

HEAD, TAIL = 5000, 1500   # characters of the contract the model reads
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["title", "parties", "date"],
          "properties": {"title": {"type": "string"}, "parties": {"type": "array", "items": {"type": "string"}},
                         "date": {"type": "string"}}}
COMPANY = re.compile(r"\b(inc|corp|corporation|incorporated|llc|l\.l\.c|ltd|limited|l\.p|lp|llp|company|co|gmbh|"
                     r"s\.a|sa|plc|n\.v|nv|b\.v|ag|kg|pty|n\.a)\.?$", re.I)


@dataclass
class Record:
    name: str            # which contract
    title: str
    parties: list[str]
    date: str

    @property
    def line(self) -> str:
        """The record as one line, to put in front of each chunk of the contract."""
        between = " and ".join(self.parties) or "parties not named"
        return f"{self.title or 'Agreement'} between {between}" + (f", {self.date}" if self.date else "")


def shown(contract: Contract) -> str:
    text = contract.text
    if len(text) <= HEAD + TAIL:
        return text
    return f"{text[:HEAD]}\n\n[...]\n\n{text[-TAIL:]}"


def read(contract: Contract) -> dict:
    return ask(prompt("register"), shown(contract), schema=SCHEMA)


@cache
def register() -> dict[str, Record]:
    """A record for every contract, by contract name. The first run makes 510 model calls."""
    contracts = load_contracts()
    replies = together([lambda contract=contract: read(contract) for contract in contracts])
    return {contract.name: Record(contract.name, " ".join(reply["data"]["title"].split()),
                                  [" ".join(party.split()) for party in reply["data"]["parties"]],
                                  reply["data"]["date"])
            for contract, reply in zip(contracts, replies)}


def plain(text: str) -> str:
    """Lowercase letters and digits only, for comparing names that differ in spacing and punctuation."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def companies(contract: Contract) -> list[str]:
    """The labeled parties that are written as a company name: "Electric City Corp.", not "Distributor"."""
    found = []
    for text in contract.said("Parties"):
        text = " ".join(text.split()).strip(" ,.;:\"'()")
        if COMPANY.search(text) and 1 < len(text.split()) <= 10 and plain(text) not in {plain(seen) for seen in found}:
            found.append(text)
    return found


def same(a: str, b: str) -> bool:
    a, b = plain(a), plain(b)
    return bool(a) and bool(b) and (a in b or b in a)


if __name__ == "__main__":
    contracts, records = load_contracts(), register()
    replies = [read(contract) for contract in contracts]
    print(f"{len(contracts)} contracts read by the small model: {sum(reply['in'] for reply in replies):,} tokens in, "
          f"{sum(reply['out'] for reply in replies):,} out, ${dollars(replies):.2f}, "
          f"typical {typical([reply['seconds'] for reply in replies]):.1f} s each\n")
    titled = [contract for contract in contracts if contract.said("Document Name")]
    title = sum(any(same(records[contract.name].title, label) for label in contract.said("Document Name")) for contract in titled)
    named = [contract for contract in contracts if companies(contract)]
    every = sum(all(any(same(party, label) for party in records[contract.name].parties) for label in companies(contract))
                for contract in named)
    some = sum(any(same(party, label) for party in records[contract.name].parties for label in companies(contract))
               for contract in named)
    extra = sum(not any(same(party, label) for label in contract.said("Parties"))
                for contract in named for party in records[contract.name].parties)
    total = sum(len(records[contract.name].parties) for contract in named)
    dated = [contract for contract in contracts if re.search(r"(19|20)\d\d", " ".join(contract.said("Agreement Date")))]
    year = sum(records[contract.name].date[:4] in " ".join(contract.said("Agreement Date")) and bool(records[contract.name].date)
               for contract in dated)
    print("against the labels people made:")
    print(f"  title matches the labeled title                        {title} of {len(titled)}")
    print(f"  every labeled company is among the model's parties     {every} of {len(named)}")
    print(f"  at least one labeled company is                        {some} of {len(named)}")
    print(f"  parties the model gave that match no label             {extra} of {total}")
    print(f"  year of the date matches the labeled date              {year} of {len(dated)}")
    print(f"  no party at all                                        {sum(not record.parties for record in records.values())} of {len(contracts)}")
    print("\nthree records:")
    for contract in contracts[:3]:
        print(f"  {records[contract.name].line}")
    print("\nsome that do not match:")
    shown_count = 0
    for contract in named:
        if not any(same(party, label) for party in records[contract.name].parties for label in companies(contract)) and shown_count < 4:
            shown_count += 1
            print(f"  labeled: {companies(contract)}\n  model:   {records[contract.name].parties}\n")
