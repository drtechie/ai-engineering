# Design: system name

One or two sentences: what the system does and which concepts from this part it uses.

> [!NOTE]
> **Built or reasoned**
> Say plainly which parts of this design I built and measured, and which parts I reasoned out on paper.

## A story that shows why it matters

A real incident, with sources, that this design has to prevent.

## Scenario and requirements

Who uses it, what it must do, and the scale numbers, each as a number and not a word like "fast": requests per day and at peak, data size (typical and largest input), latency target (p95, for each path that has its own), and monthly budget.

## Estimates

Back-of-envelope numbers for tokens, cost and latency. Show the arithmetic.

## Architecture

<!-- Draw the figure in tools/figures.py, run `uv run tools/figures.py`, and it lands in this chapter's images/ folder.
     Show the chapter's own example, not boxes that repeat the text. Use the accent once, on the thing the figure is about. -->

![The architecture: one sentence that names the parts and how a request moves through them](images/architecture.svg)

## The trade-offs

What I chose, what I rejected, and why.

## How it fails

The failure modes, and what the system does when each one happens.

> [!WARNING]
> **Gotcha**
> The failure that is easiest to miss.

## The runnable slice

A small working piece of the design, in this chapter's `code/` folder, and what running it measured.

```python
# code/slice.py
```

## The scoreboard

Every claim the chapter makes, each marked "Measured" or "Reasoned".

## What this design leaves open

What later parts of the book must deliver for this design to be finished. Name the part.

> [!TIP]
> **Quick takeaway**
> The one or two sentences to remember.

## Chapter test

Try these without looking back. Include redoing one estimate by hand and turning one "Reasoned" row of the scoreboard into an experiment.

## Running the code

Which scripts need an API key, roughly what one full run costs, and the commands.

## Sources

- Every quoted claim, number and incident, linked.

## What changed

- YYYY-MM-DD: First published.
