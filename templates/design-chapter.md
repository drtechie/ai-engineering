# Design: system name

One or two sentences: what the system does and which concepts from this part it uses.

> [!NOTE]
> **Built or reasoned**
> Say plainly which parts of this design I built and measured, and which parts I reasoned out on paper.

## Scenario and requirements

Who uses it, what it must do, and the scale numbers: requests per day, data size, latency target, budget.

## Estimates

Back-of-envelope numbers for tokens, cost and latency. Show the arithmetic.

## Architecture

```mermaid
flowchart LR
    U[User] --> A[Service] --> M[Model]
```

## Trade-offs

What I chose, what I rejected, and why.

## How it fails

The failure modes, and what the system does when each one happens.

> [!WARNING]
> **Gotcha**
> The failure that is easiest to miss.

## A runnable slice

A small working piece of the design, in this chapter's `code/` folder.

```python
# code/slice.py
```

> [!TIP]
> **Quick takeaway**
> The one or two sentences to remember.

## What changed

- YYYY-MM-DD: First published.
