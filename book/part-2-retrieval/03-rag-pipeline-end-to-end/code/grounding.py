"""What does the model do when the excerpts do not hold the answer?

Three prompts:

  closed book   no excerpts at all. What the model says from memory.
  plain         "use the excerpts to answer the question"
  grounded      "answer only from the excerpts, and say so when they do not answer"

and, for the last two, two states of the search:

  as found      the first five chunks, whatever they are
  page hidden   every chunk of the page that holds the answer is dropped from the
                search results before the first five are taken, so the passage
                cannot be among the five

Every answer is graded against the reference passage: correct, wrong, or no answer.

Run:  uv run --env-file .env book/part-2-retrieval/03-rag-pipeline-end-to-end/code/grounding.py
"""

import re

from judge import REFUSAL, VERDICTS, grade, tally
from pipeline import chunks, holds
from questions import KINDS, TUNE
from rag import SMALL, answer, retrieve, save, together

CONDITIONS = {
    "closed book": ("closed", None),
    "plain prompt": ("plain", False),
    "grounded prompt": ("grounded", False),
    "plain, page hidden": ("plain", True),
    "grounded, page hidden": ("grounded", True),
}


def found(item, hidden: bool, k: int = 5) -> list[int]:
    return retrieve(item.question, k, without_page=item.page if hidden else None)


def among(item, positions: list[int]) -> bool:
    return any(holds(chunks()[position], item) for position in positions)


def answers_for(name: str, questions, model: str = SMALL) -> list[dict]:
    prompt, hidden = CONDITIONS[name]
    positions = [[] if hidden is None else found(item, hidden) for item in questions]   # search first, one at a time
    return together([lambda item=item, p=p: answer(item.question, p, prompt, model) for item, p in zip(questions, positions)])


def graded(name: str, questions, model: str = SMALL) -> list[str]:
    replies = answers_for(name, questions, model)
    return together([lambda item=item, reply=reply: grade(item, reply["text"]) for item, reply in zip(questions, replies)])


def row(name: str, verdicts: list[str]) -> str:
    counts = tally(verdicts)
    return f"{name:<34}{len(verdicts):>5}" + "".join(f"{counts[verdict] / max(len(verdicts), 1):>11.0%}" for verdict in VERDICTS)


HEAD = f"{'':<34}{'n':>5}" + "".join(f"{verdict.replace('_', ' '):>11}" for verdict in VERDICTS)

if __name__ == "__main__":
    print(f"{len(TUNE)} tuning questions, five excerpts each, small model\n")
    print(HEAD)
    results = {name: graded(name, TUNE) for name in CONDITIONS}
    for name, verdicts in results.items():
        print(row(name, verdicts))

    inside = [among(item, found(item, False)) for item in TUNE]
    print(f"\nthe search as found, split by whether the answer was among the five excerpts:\n\n{HEAD}")
    for name in ("plain prompt", "grounded prompt"):
        print(row(f"{name}, answer among them", [v for v, there in zip(results[name], inside) if there]))
        print(row(f"{name}, answer missing", [v for v, there in zip(results[name], inside) if not there]))

    print("\ngrounded prompt, by kind of question (search as found):\n")
    print(f"{'':<14}{'n':>4}" + "".join(f"{verdict.replace('_', ' '):>11}" for verdict in VERDICTS))
    for kind in KINDS:
        verdicts = [v for v, item in zip(results["grounded prompt"], TUNE) if item.kind == kind]
        print(f"{kind:<14}{len(verdicts):>4}" + "".join(f"{tally(verdicts)[v] / len(verdicts):>11.0%}" for v in VERDICTS))

    hedge = re.compile(r"^(the |these )?(handbook )?excerpts? (provided |given )?(do not|don't|does not|doesn't)", re.I)
    print("\nhow many of the answers graded wrong begin by saying that the excerpts do not cover the question:")
    for name in ("plain prompt", "plain, page hidden", "grounded, page hidden"):
        wrong = [reply for reply, verdict in zip(answers_for(name, TUNE), results[name]) if verdict == "wrong"]
        print(f"  {name:<24}{sum(bool(hedge.match(reply['text'])) for reply in wrong):>3} of {len(wrong)}")

    replies = answers_for("grounded, page hidden", TUNE)
    refused = [reply for reply, verdict in zip(replies, results["grounded, page hidden"]) if verdict == "no_answer"]
    print(f"\ngrounded, page hidden: {len(refused)} answers were graded as no answer. "
          f"{sum(reply['text'].strip() == REFUSAL for reply in refused)} of them were the exact sentence the prompt asked for.")

    print("\npage hidden, and the model answered anyway. Some of what it said:")
    replies = answers_for("plain, page hidden", TUNE)
    shown = [(item, reply) for item, reply, verdict in zip(TUNE, replies, results["plain, page hidden"]) if verdict == "wrong"]
    for item, reply in shown[:4]:
        print(f"\n  Q: {item.question}\n  the handbook says: {item.answer}\n  the model said: {reply['text']}")
    save()
