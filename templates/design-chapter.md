# Design: system name

One short paragraph: what the system does and for whom. Then the system and what surrounds it:

<!-- Draw figures in tools/figures.py, run `uv run tools/figures.py`, and they land in this chapter's images/ folder.
     A part of the design that this book does not build gets a dashed outline (planned=True).
     Label measured and estimated times apart. No bar charts, and no tables of results. -->

![Context: the users, our service and the outside systems it talks to](images/context.svg)

One sentence on what is built in `code/` and what is only designed.

## What it has to do

Half a page: who uses it, what it must do and must never do, and the scale as numbers, not words like "fast": requests a day and at peak, input size, latency target, monthly budget.

## The components

![Components: services, queues, stores and model calls, with the paths between them and the trust boundaries](images/components.svg)

One paragraph for each box: what goes in, what comes out, what it is built with, what happens when it fails. Name real technology where the reader has to choose, as an example.

## One request, start to finish

![Sequence: each step from the request to the reply, with its time](images/sequence.svg)

Then the code that runs it:

```python
# code/service.py
```

If data is written on another path (ingestion, indexing), give that path its own diagram.

## The data

![Data model: the tables, their keys and what each column is for](images/data-model.svg)

## Decisions

### A decision, named as a question

The options, the choice, the reason, and what would change it. A few sentences each.

## When something fails

![Failure paths: each thing that can go wrong, and where the work ends up](images/failures.svg)

> [!WARNING]
> **Gotcha**
> The failure that is easiest to miss.

## Scaling it

![What changes at each size, from the first users to the full load](images/scaling.svg)

The arithmetic for tokens, cost and workers, in one compact block.

> [!TIP]
> **Quick takeaway**
> The few sentences to remember.

## Chapter test

Five or six tasks: change a requirement and redraw, add a component, redo one estimate by hand.

## Running the code

Only the commands the chapter uses, which of them need an API key, and roughly what they cost.

## Sources

- Every quoted claim, number and incident, linked.

## What changed

- YYYY-MM-DD: First published.
