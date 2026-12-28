# AI Engineering, Learned by Teaching

> Working title. A personal book on applied AI engineering, written one chapter at a time.

I learn a concept best when I have to teach it. This book is me learning applied AI engineering in public: I explain each concept as simply as I can, then build it in working Python.

It is a living document. I come back to chapters to add what I have learned since, swap in better examples and fix mistakes. Every chapter keeps a dated list of what changed.

## Who this is for

Engineers who know software but are new to building with LLMs. If you already build AI systems, the design chapters at the end of each part are the place to start.

## How a chapter works

A concept chapter builds one thing:

- **The system first.** A diagram of what you will build, before anything else.
- **The smallest version** that works, in Python you can run.
- **One problem at a time:** what you see going wrong, why, the technique that fixes it, the same diagram with the new part marked, the code, and when to skip it.
- **Putting it together**, then **what breaks in production**.
- **Quick takeaway**, and a **chapter test** made of things to build.
- **What changed**: dated revisions.

Each part ends with a **design chapter** that uses the part's concepts on one production-scale system. It is told in diagrams: the system and its surroundings, the components, one request from start to finish, the data model, the failure paths and how it scales. Around them come the requirements, the decisions and a runnable slice in Python. Parts that I designed and did not build have a dashed outline.

## Contents

Status: 🔲 planned · ✏️ draft · ✅ published

### Part 1: Foundations

| # | Chapter | Status |
|---|---|---|
| 1 | [How an LLM works](book/part-1-foundations/01-how-an-llm-works/index.md) | ✏️ |
| 2 | [Prompting reliably](book/part-1-foundations/02-prompting-reliably/index.md) | ✏️ |
| 3 | [Structured outputs](book/part-1-foundations/03-structured-outputs/index.md) | ✏️ |
| 4 | [Design: a support-ticket triage and reply-drafting service](book/part-1-foundations/04-design-ticket-triage/index.md) | ✏️ |

### Part 2: Retrieval

| # | Chapter | Status |
|---|---|---|
| 5 | [Embeddings and vector search](book/part-2-retrieval/01-embeddings-and-vector-search/index.md) | ✏️ |
| 6 | [Better retrieval](book/part-2-retrieval/02-better-retrieval/index.md) | ✏️ |
| 7 | [A RAG pipeline end to end](book/part-2-retrieval/03-rag-pipeline-end-to-end/index.md) | ✏️ |
| 8 | [Design: question answering over a large policy and contract archive](book/part-2-retrieval/04-design-policy-archive-qa/index.md) | ✏️ |

### Part 3: Tools and agents

| # | Chapter | Status |
|---|---|---|
| 9 | [Tool use](book/part-3-tools-and-agents/01-tool-use/index.md) | 🔲 |
| 10 | [The agent loop](book/part-3-tools-and-agents/02-the-agent-loop/index.md) | 🔲 |
| 11 | [Long-running agents](book/part-3-tools-and-agents/03-long-running-agents/index.md) | 🔲 |
| 12 | [Context and memory](book/part-3-tools-and-agents/04-context-and-memory/index.md) | 🔲 |
| 13 | [Multi-agent systems](book/part-3-tools-and-agents/05-multi-agent-systems/index.md) | 🔲 |
| 14 | [Design: an agent that upgrades a dependency and opens a pull request](book/part-3-tools-and-agents/06-design-dependency-upgrade-agent/index.md) | 🔲 |

### Part 4: Trust

| # | Chapter | Status |
|---|---|---|
| 15 | [Evals](book/part-4-trust/01-evals/index.md) | 🔲 |
| 16 | [Security and guardrails](book/part-4-trust/02-security-and-guardrails/index.md) | 🔲 |
| 17 | [Design: an eval and guardrail gate for every prompt change](book/part-4-trust/03-design-release-gate/index.md) | 🔲 |

### Part 5: Production

| # | Chapter | Status |
|---|---|---|
| 18 | [The request path](book/part-5-production/01-the-request-path/index.md) | 🔲 |
| 19 | [Routing and gateways](book/part-5-production/02-routing-and-gateways/index.md) | 🔲 |
| 20 | [Cost and latency](book/part-5-production/03-cost-and-latency/index.md) | 🔲 |
| 21 | [Observability and reliability](book/part-5-production/04-observability-and-reliability/index.md) | 🔲 |
| 22 | [Shipping changes](book/part-5-production/05-shipping-changes/index.md) | 🔲 |
| 23 | [Design: from prototype to a fixed cost and latency budget](book/part-5-production/06-design-prototype-to-budget/index.md) | 🔲 |

## What this book leaves out

It covers core applied AI only. General backend and deployment topics appear only where they touch LLMs. Fine-tuning internals, model serving internals and tours of specific frameworks get a glossary line at most.

## Reading the book

- **On GitHub:** open any chapter from the contents above.
- **As a website:** <https://drtechie.github.io/ai-engineering/>. It updates on every push.
- **As an epub:** build it yourself with the steps below.

## Building the book

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run tools/build.py
```

This writes the website to `_book/index.html` and the epub to `_book/ai-engineering.epub`.

### Teaching slides

A chapter can have a deck for teaching it live: `slides/<chapter-number>-<chapter-name>.html`, for example `slides/01-how-an-llm-works.html`. Each scene builds step by step on click, with notes on what to say. The decks are plain HTML, written by hand, and share one stylesheet and two scripts: `slides/deck.css`, `slides/deck.js` for the clicks and notes, and `slides/diagram.js`, which draws the system diagrams from a list of boxes and arrows.

To use one, open the file in a browser. The website build copies the decks into the site, lists them at [`/slides/`](https://drtechie.github.io/ai-engineering/slides/) and adds a link to each chapter's page.

| Key | What it does |
|---|---|
| `→`, space or click | Next step |
| `←` | Back |
| `↑` `↓` | Previous or next scene |
| `N` | Show what to say |
| `D` | Pen on or off, for drawing on the slide. `C` clears it. |
| `F` | Full screen |
| `?` | All the keys |

A deck is written separately from its chapter. When a chapter changes, its deck has to be changed by hand.

## How the repo is organised

| Path | What it holds |
|---|---|
| `book/part-N-name/NN-chapter/index.md` | One chapter. Its runnable Python goes in a `code/` folder beside it, and its figures in `images/`. |
| `index.md` | The book's opening page. Its figure is in `images/`. |
| `glossary.md` | Short entries for topics without a chapter. |
| `templates/` | Starting points for a concept chapter and a design chapter. |
| `_quarto.yml` | Chapter order and output formats. |
| `tools/build.py` | Converts the chapters for [Quarto](https://quarto.org) and builds the website and epub. |
| `slides/` | The teaching slides: one HTML file per chapter, plus the stylesheet and scripts they share. |
| `tools/figures.py` | Draws the figures as SVG files into each chapter's `images/` folder. Run it with `uv run tools/figures.py`. |
| `theme.scss` | The website's fonts, colours and spacing. |

Chapters are plain GitHub Markdown. Boxes are GitHub alerts (`> [!TIP]`, `> [!WARNING]`). Figures are SVG images drawn by `tools/figures.py`, which holds the rules they all follow. In a system diagram, our code is a light box, a model call is black, a store is a cylinder, an outside system has a grey outline, and a dashed outline means not built in this book. The one accent colour marks what changed, or what the figure is about.
