"""From excerpts to an answer, and from an answer to a verdict. Chapter 7's last two steps.

The reply has four fields (found, source, quote, answer), the shape chapter 7
recommended for a product: the program can read whether the model answered,
and it can check which document the quoted sentence came from.

The grader is the small model again, with chapter 7's three verdicts.
"""

import re

from chunking import Chunk
from llm import ask, prompt

REPLY = {"type": "object", "additionalProperties": False, "required": ["found", "source", "quote", "answer"],
         "properties": {"found": {"type": "boolean"}, "source": {"type": "integer"},
                        "quote": {"type": "string"}, "answer": {"type": "string"}}}
VERDICTS = ["correct", "wrong", "no_answer"]
VERDICT = {"type": "object", "additionalProperties": False, "required": ["reason", "verdict"],
           "properties": {"reason": {"type": "string"}, "verdict": {"type": "string", "enum": VERDICTS}}}


def excerpts(found: list[Chunk]) -> str:
    """The chunks as the model sees them: numbered, each under a line that says which document it is from.

    Nothing is escaped: a name with a double quote ends `from` early, and a text
    containing </excerpt> ends its excerpt. A product should escape both; the
    measured runs used this version. See "The contract gives instructions".
    """
    return "\n\n".join(f'<excerpt number="{number}" from="{chunk.heading or chunk.page}">\n{chunk.text.strip()}\n</excerpt>'
                       for number, chunk in enumerate(found, 1))


def answer(question: str, found: list[Chunk], system: str = "answer") -> dict:
    """One call. Excerpts first, question last. Returns the reply with its four fields under "data"."""
    return ask(prompt(system), f"{excerpts(found)}\n\nQuestion: {question}", schema=REPLY)


def cited(reply: dict, found: list[Chunk]) -> Chunk | None:
    """The chunk the reply names as its source, if it answered and the number is real."""
    data = reply["data"]
    return found[data["source"] - 1] if data["found"] and 1 <= data["source"] <= len(found) else None


def squeeze(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def quoted(reply: dict, found: list[Chunk]) -> bool:
    """Is the quote really in the excerpt it names? Line breaks and runs of spaces are ignored."""
    chunk = cited(reply, found)
    return chunk is not None and bool(reply["data"]["quote"].strip()) and squeeze(reply["data"]["quote"]) in squeeze(chunk.text)


def grade(question: str, reference: str, reply: dict) -> str:
    """One verdict. A reply with found = false needs no model to grade it."""
    if not reply["data"]["found"]:
        return "no_answer"
    user = f"Question: {question}\n\nReference passages:\n{reference}\n\nAssistant's answer: {reply['data']['answer']}"
    return ask(prompt("judge"), user, schema=VERDICT, think=True)["data"]["verdict"]
