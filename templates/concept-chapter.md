# Chapter title

One paragraph: what this is, in plain words, and when a developer needs it. Then the whole system, in the first screen:

<!-- Draw figures in tools/figures.py, run `uv run tools/figures.py`, and they land in this chapter's images/ folder.
     Rules for the whole chapter:
     - Every box in a diagram is explained: what goes in, what comes out, what it is built with, what happens when it fails.
     - Working code follows each diagram. Show the real function from code/, not its printed scores.
     - A measured number appears only when it changes a decision, in one sentence. No result tables, no bar charts.
     - At most one table, and only for a real choice between options.
     - 3,000 to 4,000 words. An incident gets one short paragraph, and only if it explains a design choice. -->

![The system: one sentence that names the parts and how data moves through them](images/overview.svg)

Say what the reader will have built by the end.

## The smallest version

The whole thing in 10 to 40 lines that run. Show the code, then one input and its output.

```python
# code/smallest.py
```

Say when this is all you need.

## Problems, one at a time

### 1. Named for what the reader sees going wrong

**You see:** the symptom, as a user or a log would show it.

**Why:** the cause, in two or three sentences.

**Do:** the technique, by its usual name.

![The same system, with the part that changed in the accent color](images/step-one.svg)

```python
# the function that does it
```

**Skip it when:** the case where the technique costs more than it gives.

> [!WARNING]
> **Gotcha**
> What looks right and fails in practice, and how to notice it. Put each gotcha next to the section it belongs to.

## Putting it together

The full diagram or sequence, and the code with every part in place.

## What breaks in production

- **The failure.** What causes it and what to do.

> [!TIP]
> **Quick takeaway**
> The few sentences to remember. One per chapter, at the end.

## Chapter test

Five or six things to build, change or break. Not questions to recite.

1. Draw the first diagram from memory.
2. Change one part, and say what else has to change.

## Running the code

Only the commands the chapter uses, which of them need an API key, and roughly what they cost.

```bash
uv run book/part-N-name/NN-chapter-slug/code/example.py
```

## Sources

- Every quoted claim, number and incident, linked.

## What changed

- YYYY-MM-DD: First published.
