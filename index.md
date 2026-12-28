# About this book

I learn a concept best when I have to teach it. This book is me learning applied AI engineering in public: I explain each concept as simply as I can, then build it in working Python.

It is a living document. I come back to chapters to add what I have learned since, swap in better examples and fix mistakes. Every chapter keeps a dated list of what changed.

## How the book is organised

The book moves from basics to advanced topics in five parts. Each part ends with a design chapter that uses that part's concepts on one production-scale system.

![The five parts of the book in order: Foundations, Retrieval, Tools and agents, Trust, Production. Each part ends with a design chapter](images/parts.svg)

## How to read a chapter

Every chapter opens with a diagram of the system it is about. A concept chapter then builds the smallest version that works and improves it one problem at a time. A design chapter walks through a whole system: its components, one request, its data, its failures and how it grows. If you are in a hurry, read the diagrams and the code first, and the text when something surprises you.

The same shapes mean the same things everywhere:

- a light box is our own code
- a black box is a call to a model
- a cylinder is a store, such as a database
- a grey outline is a system somebody else runs
- a dashed outline is a part of the design that this book does not build
- orange marks what is new, or what the figure is about

## Boxes you will see

> [!TIP]
> **Quick takeaway**
> The few sentences to remember from a chapter.

> [!WARNING]
> **Gotcha**
> Something that looks right and fails in practice.

## Who this is for

Engineers who know software but are new to building with LLMs. If you already build AI systems, the design chapters at the end of each part are the place to start.
