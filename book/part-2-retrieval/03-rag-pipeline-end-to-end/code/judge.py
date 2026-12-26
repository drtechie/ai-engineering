"""Grade an answer against the passage that holds the true answer.

Chapter 6 could score a search with a string match: does a returned chunk
hold the passage? An answer is free text, so a string match no longer works.
Here a language model reads the question, the reference passage and the
answer, and returns one of three verdicts:

  correct     the answer states what the passage states
  wrong       the answer commits to something else
  no_answer   the answer says it cannot answer

The grader is the small model. Run this file to compare its verdicts with
the large model's on a sample: a grader is a model too, and needs checking.

Run:  uv run --env-file .env book/part-2-retrieval/03-rag-pipeline-end-to-end/code/judge.py
"""

import json

from rag import BIG, SMALL, ask, system

VERDICTS = ["correct", "wrong", "no_answer"]
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reason", "verdict"],
          "properties": {"reason": {"type": "string"}, "verdict": {"type": "string", "enum": VERDICTS}}}
REFUSAL = "The handbook excerpts I was given do not answer this."


def grade(item, answer: str, model: str = SMALL) -> str:
    """One verdict. An exact refusal sentence needs no model to grade it."""
    if answer.strip() == REFUSAL:
        return "no_answer"
    user = f"Question: {item.question}\n\nReference passage: {item.answer}\n\nAssistant's answer: {answer}"
    extra = {"output_config": {"format": {"type": "json_schema", "schema": SCHEMA}}}
    if model == SMALL:
        extra |= {"thinking": {"type": "adaptive"}, "max_tokens": 2000}   # the grader may think first. Nobody waits on it.
    else:
        extra["output_config"]["effort"] = "low"
    return json.loads(ask(model, system("judge"), user, **extra)["text"])["verdict"]


def tally(verdicts: list[str]) -> dict[str, int]:
    return {verdict: verdicts.count(verdict) for verdict in VERDICTS}


if __name__ == "__main__":
    from grounding import CONDITIONS, answers_for
    from questions import TUNE
    from rag import save, together

    sample = [(item, reply["text"]) for name in CONDITIONS
              for item, reply in list(zip(TUNE, answers_for(name, TUNE)))[::6]]
    sample = [(item, text) for item, text in sample if text.strip() != REFUSAL]
    small = together([lambda pair=pair: grade(*pair) for pair in sample])
    big = together([lambda pair=pair: grade(*pair, model=BIG) for pair in sample])
    agree = sum(a == b for a, b in zip(small, big))
    print(f"{len(sample)} answers graded by both models (exact refusals left out)")
    print(f"same verdict: {agree} of {len(sample)} ({agree / len(sample):.0%})\n")
    print(f"{'small grader / large grader':<30}" + "".join(f"{verdict:>11}" for verdict in VERDICTS))
    for mine in VERDICTS:
        print(f"{mine:<30}" + "".join(f"{sum(a == mine and b == theirs for a, b in zip(small, big)):>11}" for theirs in VERDICTS))
    print("\nwhere they disagree:")
    for (item, text), a, b in zip(sample, small, big):
        if a != b:
            print(f"\n  Q: {item.question}\n  reference: {item.answer}\n  answer: {text}\n  small grader: {a}   large grader: {b}")
    save()
