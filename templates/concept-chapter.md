# Chapter title

One or two paragraphs: what this concept is, why an engineer needs it, and what this chapter will measure.

## A story that shows why it matters

A real incident, with sources, that the rest of the chapter has to prevent or explain. Say plainly what the source does and does not establish.

<!-- The body of the chapter is a sequence of sections named for what they show, not for template slots
     ("Measuring a prompt, from scratch", "When the answer is not in the excerpts"). Each concept chapter
     still covers every element below; put each where the argument needs it. -->

## A section named for what it shows

Explain the idea simply, to someone who knows software but not this concept. No jargon that has not been introduced.

<!-- Draw the figure in tools/figures.py, run `uv run tools/figures.py`, and it lands in this chapter's images/ folder.
     Show the chapter's own example, not boxes that repeat the text. Use the accent once, on the thing the figure is about. -->

![One sentence that says what the figure shows, for readers who cannot see it](images/figure-name.svg)

The runnable version lives in this chapter's `code/` folder. Show the important part here, and the output it printed.

```python
# code/example.py
```

> [!WARNING]
> **Gotcha**
> What looks right and fails in practice, and how to notice it. Put each gotcha next to the section it belongs to.

## What confused me (optional)

Include this only when there is a real story to tell: the wrong picture I had before, and what corrected it. Otherwise delete the section.

## A real-world example

Where this shows up in a real system, and what it changes.

> [!TIP]
> **Quick takeaway**
> The one or two sentences to remember. One per chapter, at the end. A mid-chapter summary gets another title, such as "Rule of thumb".

## Chapter test

Try these without looking back.

- Explain the concept in about five sentences.
- Questions that check each measured result and each gotcha.
- Rebuild the core piece from an empty file.
- Extend the test set with cases of your own, and predict the result before running it.

## Running the code

Which scripts need an API key, roughly what one full run costs, and the commands:

```bash
uv run book/part-N-name/NN-chapter-slug/code/example.py
```

## Sources

- Every quoted claim, number and incident, linked.

## What changed

- YYYY-MM-DD: First published.
