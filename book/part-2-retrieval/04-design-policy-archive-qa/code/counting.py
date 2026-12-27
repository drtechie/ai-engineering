"""A question about every contract at once is not a search.

"How many of our contracts are governed by New York law?" The pipeline shows
the model 20 excerpts. The archive has 510 contracts. No prompt fixes that.

The answer is a column in the register. For each contract we search inside
it for the governing-law clause, and the small model writes down the law. The
question then becomes a count over 510 rows. CUAD's labels tell us how good
the column is.

Run:  uv run --env-file .env book/part-2-retrieval/04-design-policy-archive-qa/code/counting.py
"""

from answering import answer, excerpts
from archive import archive
from contracts import load_contracts
from llm import ask, dollars, prompt, together

QUESTION = "How many of our contracts are governed by the law of New York?"
LOOK_FOR = "This agreement shall be governed by and construed in accordance with the laws of"
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["law"], "properties": {"law": {"type": "string"}}}


def governing(name: str) -> dict:
    """Three chunks from inside one contract, and the model's reading of them."""
    index = archive(True)
    found = [index.chunks[position] for position in index.search(LOOK_FOR, {name})[:3]]
    return ask(prompt("governing"), excerpts(found), schema=SCHEMA)


if __name__ == "__main__":
    index, contracts = archive(True), load_contracts()
    found = [index.chunks[position] for position in index.search(QUESTION)[:20]]
    reply = answer(QUESTION, found)
    print(f"Q: {QUESTION}\n\nthe pipeline, 20 excerpts from {len({chunk.page for chunk in found})} contracts:")
    print(f"  found: {reply['data']['found']}\n  {reply['data']['answer']}\n")

    replies = together([lambda contract=contract: governing(contract.name) for contract in contracts])
    law = {contract.name: reply["data"]["law"] for contract, reply in zip(contracts, replies)}
    labeled = [contract for contract in contracts if contract.said("Governing Law")]
    truth = {contract.name: "new york" in " ".join(contract.said("Governing Law")).lower() for contract in labeled}
    column = {name: "new york" in law[name].lower() for name in truth}
    print(f"a new column in the register, one model call per contract: {len(contracts)} calls, ${dollars(replies):.2f}")
    print(f"  contracts where the column says New York                    {sum(column.values())} (of the same {len(labeled)})")
    print(f"  contracts where the column is empty                         {sum(not value for value in law.values())} of {len(contracts)}")
    print(f"  contracts whose labeled clause says New York                {sum(truth.values())} (of {len(labeled)} with a labeled clause)")
    print(f"  the column agrees with the label                            {sum(column[name] == truth[name] for name in truth)} of {len(truth)}")
    print(f"  label says New York, column does not                        {sum(truth[name] and not column[name] for name in truth)}")
    print(f"  column says New York, label does not                        {sum(column[name] and not truth[name] for name in truth)}")
    print(f"  no law found by the column, though a clause is labeled      {sum(not law[name] for name in truth)}")
