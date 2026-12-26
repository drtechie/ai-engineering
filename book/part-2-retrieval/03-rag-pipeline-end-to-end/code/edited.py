"""Does the model read the excerpt, or answer from what it already knows?

GitLab's handbook is public, so the model may have seen it in training. A
correct answer does not prove the model used the excerpt. Here we change the
excerpt: for questions whose answer passage has a number in it, the number is
changed before the model sees it. A model that answers from the excerpt gives
the new number. A model that answers from memory gives the old one.

Run:  uv run --env-file .env book/part-2-retrieval/03-rag-pipeline-end-to-end/code/edited.py
"""

import re

from pipeline import chunks, holds
from questions import QUESTIONS
from rag import SMALL, ask, numbered, retrieve, save, system, together

NUMBER = re.compile(r"(?<![\w.,/:-])(\d{1,2})(?![\w/:%-]|[.,]\d)")


def says(text: str, number: str) -> bool:
    """Does the text give this number? Excerpt markers such as [3] and "excerpt 3" do not count."""
    text = re.sub(r"\[[\d,\s\[\]]+\]|[Ee]xcerpts? \d+( and \d+)?", " ", text)
    return re.search(rf"(?<!\d){number}(?!\d)", text) is not None


def changed(passage: str) -> tuple[str, str, str] | None:
    """The passage with its first small number changed, the old number and the new one."""
    found = NUMBER.search(passage)
    if not found:
        return None
    old = found.group(1)
    new = str(int(old) + (3 if int(old) < 10 else 10))
    return passage[:found.start(1)] + new + passage[found.end(1):], old, new


def shown(item, positions, passage: str) -> str:
    """The message the model gets, with `passage` in place of the reference passage."""
    found = [chunks()[position] for position in positions]
    texts = [chunk.text.replace(item.answer, passage) if holds(chunk, item) else chunk.text for chunk in found]
    return numbered(texts, [chunk.heading for chunk in found]) + f"\n\nQuestion: {item.question}"


def around(item, positions) -> tuple[str, str]:
    """What else the model can read: the rest of the answer's own excerpt with the question, and the other excerpts."""
    found = [chunks()[position] for position in positions]
    own = " ".join(chunk.text.replace(item.answer, " ") for chunk in found if holds(chunk, item)) + " " + item.question
    return own, " ".join(chunk.text for chunk in found if not holds(chunk, item))


if __name__ == "__main__":
    cases, left_out, clash = [], 0, []
    for item in QUESTIONS:
        edit = changed(item.answer)
        positions = retrieve(item.question)
        if not edit or not any(holds(chunks()[position], item) for position in positions):
            continue
        passage, old, new = edit
        own, others = around(item, positions)
        rest = passage.replace(new, " ", 1)   # the passage may hold the old number a second time
        if says(own + " " + others, new):
            left_out += 1    # the new number was already on show, so it would prove nothing
        elif says(own + " " + rest, old):
            left_out += 1    # the old number is still in the same excerpt or in the question
        elif says(others, old):
            left_out += 1
            clash.append((item, positions, *edit))   # the old number survives in another excerpt: two excerpts now disagree
        else:
            cases.append((item, positions, *edit))
    print(f"{len(QUESTIONS)} questions, tuning and held back. {len(cases) + left_out} have a small number in the answer passage and the passage among their five excerpts.")
    print(f"{left_out} are left out: the real number can still be read somewhere else in the prompt, or the new number was already there.")
    print(f"That leaves {len(cases)}, where the real number can only come from the model's memory.\n")

    for prompt in ("plain", "grounded"):
        before = together([lambda c=c: ask(SMALL, system(prompt), shown(c[0], c[1], c[0].answer)) for c in cases])
        after = together([lambda c=c: ask(SMALL, system(prompt), shown(c[0], c[1], c[2])) for c in cases])
        asked = [(c, a) for c, b, a in zip(cases, before, after) if says(b["text"], c[3])]   # the number was in the answer to begin with
        new = [says(a["text"], c[4]) for c, a in asked]
        old = [says(a["text"], c[3]) for c, a in asked]
        print(f"{prompt} prompt: {len(asked)} answers gave the handbook's number before the change. After it, the answer gives:")
        print(f"  the changed number only, as the excerpt now says   {sum(n and not o for n, o in zip(new, old)):>3}")
        print(f"  both numbers                                       {sum(n and o for n, o in zip(new, old)):>3}")
        print(f"  the real number only, which it was not shown       {sum(o and not n for n, o in zip(new, old)):>3}")
        print(f"  neither                                            {sum(not n and not o for n, o in zip(new, old)):>3}")
        for (c, a), n, o in zip(asked, new, old):
            if o or not n:
                print(f"\n    Q: {c[0].question}\n    the excerpt now says: {c[2]}\n    answer: {a['text']}")
        print()
    after = together([lambda c=c: ask(SMALL, system("grounded"), shown(c[0], c[1], c[2])) for c in clash])
    new = [says(a["text"], c[4]) for c, a in zip(clash, after)]
    old = [says(a["text"], c[3]) for c, a in zip(clash, after)]
    print(f"A different case: in {len(clash)} of the questions left out, the real number still appears in a different excerpt.")
    print("Where that excerpt states the same fact, two excerpts now disagree. Grounded prompt. The answer gives:")
    print(f"  the changed number only   {sum(n and not o for n, o in zip(new, old)):>3}")
    print(f"  both numbers              {sum(n and o for n, o in zip(new, old)):>3}")
    print(f"  the real number only      {sum(o and not n for n, o in zip(new, old)):>3}")
    print(f"  neither                   {sum(not n and not o for n, o in zip(new, old)):>3}")
    for (c, a), n, o in zip(zip(clash, after), new, old):
        if True:
            print(f"\n    [{'both' if n and o else 'changed only' if n else 'real only' if o else 'neither'}] Q: {c[0].question}\n    the changed excerpt says: {c[2]}\n    answer: {a['text']}")
    print()
    item, positions, passage, old, new = cases[0]
    print(f"one case:\n  the handbook: {item.answer}\n  shown to the model: {passage}")
    save()
