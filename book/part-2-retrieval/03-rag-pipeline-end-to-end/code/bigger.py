"""The same questions, answered by the large model.

Does a stronger model need the grounded prompt less? Does it refuse more
readily when the answer is not in the excerpts?

Run:  uv run --env-file .env book/part-2-retrieval/03-rag-pipeline-end-to-end/code/bigger.py
"""

from grounding import HEAD, answers_for, row
from judge import grade
from questions import TUNE
from rag import BIG, SMALL, dollars, save, together, typical

ROWS = ["plain prompt", "grounded prompt", "plain, page hidden", "grounded, page hidden"]

if __name__ == "__main__":
    print(f"{len(TUNE)} tuning questions, five excerpts each\n\n{HEAD}")
    used = {}
    for model, name in ((SMALL, "small"), (BIG, "large")):
        for condition in ROWS:
            replies = used[name, condition] = answers_for(condition, TUNE, model)
            verdicts = together([lambda item=item, r=r: grade(item, r["text"]) for item, r in zip(TUNE, replies)])
            print(row(f"{name}: {condition}", verdicts))
        print()
    print("what one answer costs (grounded prompt):")
    for model, name in ((SMALL, "small"), (BIG, "large")):
        replies = used[name, "grounded prompt"]
        print(f"  {name:<6}{sum(r['in'] for r in replies) / len(replies):>6.0f} in{sum(r['out'] for r in replies) / len(replies):>5.0f} out"
              f"   ${dollars(model, replies) / len(replies) * 1000:>6.2f} per 1,000 answers   typical {typical([r['seconds'] for r in replies]):.1f} s")
    save()
