# A RAG pipeline end to end

**Retrieval-augmented generation** (RAG) means: find a few pieces of text that may answer the question, put them in the prompt, and let the model write the answer from them. This is the whole system:

![Basic RAG has two paths. Ahead of time: documents are cut into chunks, an embedding model turns each chunk into a vector, and chunks and vectors go into an index. For each question: the same embedding model turns the question into a vector, the search takes the nearest chunks from the index, a prompt is built from rules, chunks and question, and a language model writes the answer](images/basic.svg)

In this chapter we build that version first. It is one file, and it works. Then we look at six ways it goes wrong, and for each one we add a part to the diagram. By the end you will have the version you would put in front of users, and you will know which parts your own system can do without.

The documents are the ones from chapters 5 and 6: 311 pages of GitLab's public support handbook. The user is a support engineer with a question.

## Basic RAG

Two paths, as in the figure. They run at different times, and it helps to keep them apart in the code too.

**Ahead of time**, `build_index` loads the pages, cuts them into chunks at their headings, and turns every chunk into a vector. Chapter 5 explains both steps. The result is a list of chunks and a matrix with one row per chunk.

**For each question**, `search` embeds the question with the same model and takes the closest chunks. `build_prompt` lays them out as numbered excerpts. `answer` makes one call to a language model.

```python
# Ahead of time
def build_index() -> tuple[list[Chunk], np.ndarray]:
    chunks = chunk_all(load_pages(), by_heading, size=256, lead_ins=True)
    vectors = embed([chunk.to_embed(with_heading=True) for chunk in chunks])   # one row per chunk
    return chunks, vectors


# For each question
def search(question: str, chunks: list[Chunk], vectors: np.ndarray, k: int = 5) -> list[Chunk]:
    scores = vectors @ embed([question])[0]          # one similarity score per chunk
    return [chunks[i] for i in np.argsort(-scores)[:k]]


def build_prompt(question: str, found: list[Chunk]) -> str:
    excerpts = "\n\n".join(f'<excerpt number="{n}" from="{chunk.heading}">\n{chunk.text}\n</excerpt>'
                           for n, chunk in enumerate(found, 1))
    return f"{excerpts}\n\nQuestion: {question}"


def answer(question: str, found: list[Chunk]) -> str:
    response = anthropic.Anthropic().messages.create(
        model=MODEL, max_tokens=1000, thinking={"type": "disabled"},
        system=RULES, messages=[{"role": "user", "content": build_prompt(question, found)}])
    return "".join(block.text for block in response.content if block.type == "text")
```

The full file is [code/basic_rag.py](code/basic_rag.py). Run it:

```text
$ basic_rag.py "Can I promise a customer a refund?"

[1] Feedback and Complaints > Refunds
[2] Billing, invoice and payments requests > [...] > Refunds
[3] Billing, invoice and payments requests > [...] > Cancellations
[4] Billing, invoice and payments requests > [...] > Refunds
[5] Incorrect SaaS or Self-Managed purchase > [...] > Recent purchase or mid-term subscription

No, you shouldn't promise a refund. Refund requests go to the Billing/Accounts Receivable
team, which decides whether a refund is appropriate, so tell the customer that Billing will
review the request and advise them. [...]
```

That is a correct answer, in under two seconds, for a small fraction of a cent. For an internal tool with forgiving users, this may be all you need. Ship it, log what people ask, and read on when something goes wrong.

## What the model receives

Most RAG bugs become obvious when you look at the actual prompt, so let us look at one.

![What the model receives in one request. The system prompt holds the rules. The user message holds numbered excerpts, each with the heading it came from, and the question comes last](images/prompt.svg)

- **The rules** are the same for every question. They live in a file, under version control (chapter 2).
- **The excerpts** are different every time. A chunk that has been placed in a prompt is an *excerpt*. Each has a number, so the answer can point at it, and the headings above it, so the model knows what the text is about.
- **The question** goes last. Anthropic's prompting guide recommends this order for long inputs.

The model has no access to the index. It cannot tell that a better chunk existed, and it cannot tell that the search found nothing useful. It gets five excerpts either way. Whatever goes wrong in the search arrives here looking like a normal prompt.

> [!WARNING]
> **Gotcha**
> The excerpts are text from outside, pasted into markup. A heading with a double quote in it ends the `from` attribute early, and a page containing `</excerpt>` can end its own excerpt and write what follows as if it were yours. Escape both before you go to production. A page can also contain instructions aimed at the model. Part 4 covers that.

## Six things that go wrong, and what to add

Start from what you see, and add the one part that fixes it.

![Which technique for which symptom. Exact names and codes are missed: hybrid search, a few milliseconds. Users word it differently from the documents: query rewriting, 1.4 seconds. The right chunk is found but low in the list: send more chunks, or re-rank. It answers when it should not: a grounded prompt with a found field, no extra call. Nobody can check the answer: a quote checked by code. The wrong person or an old version: filter before the search](images/choose.svg)

The first three improve the search. Chapter 6 builds them one by one, so here we only place them in the pipeline. The next two change the answer step. The last one changes the data.

### 1. It misses error codes, tags and names

**You see:** someone asks when to tag the manager in `#support_assigned-support-eng`, and the answer is about something else. The right chunk was result 28 in the vector search. In a keyword search it was result 1.

**Why:** an embedding captures what a text is about. An exact string is a few odd characters to it.

**Add:** a keyword search beside the vector search, and merge the two result lists. This is **hybrid search**.

![Step 1, hybrid search. The question goes to the vector search and, new, to a keyword search. Their two lists are fused into one before the prompt is built](images/step-hybrid.svg)

```python
def both(question: str) -> list[int]:
    return fuse(by_meaning(question), by_words(question))
```

([code/hybrid.py](code/hybrid.py) has `fuse` and both searches.) It costs a few milliseconds and no model call. Add it first. **Skip it** only if your documents contain no codes, product names or identifiers, which is rare in a company.

### 2. It misses when users use other words

**You see:** the user writes "Amazon's store" and the page says "AWS Marketplace".

**Why:** neither search knows that these are the same thing. A language model does.

**Add:** one call to a small model that writes three other wordings of the question. Search with all four and merge the lists. This is **query rewriting**, or multi-query.

![Step 2, query rewriting. A small model writes three other wordings of the question. The original and the three variants are each searched, and all the lists are fused](images/step-rewrite.svg)

```python
def variants(search):
    def method(question: str) -> list[int]:
        queries = [question] + [line.strip() for line in ask("variants", question).splitlines() if line.strip()][:3]
        return fuse(*[search(query) for query in queries])
    return method
```

This is [code/rewrite.py](code/rewrite.py). Always keep the original question in the search. A rewrite can drift, and the original is your safety net. The cost is time: about 1.4 seconds in front of every answer. **Skip it** when your users and your documents share a vocabulary, or when the wait matters more than the misses.

### 3. The right chunk is found, but too low in the list

**You see:** the chunk with the answer came back at place 12, say, and you sent five.

**Try first:** send more chunks. We tried 1 to 20 excerpts on the handbook. At 20 the most answers were correct and the fewest were wrong, and an answer still cost less than a tenth of a cent with a small model. Twenty excerpts of this size are about 5,500 tokens. I would not assume the same holds for 200.

**Then add:** a **re-ranker**, a model that reads the question and one chunk together and scores the pair. It is too slow for the whole index, so it only reorders the first 50.

![Step 3, re-ranking. The search returns 50 candidates. A re-ranking model reads each one together with the question and puts them in a new order. Only the first few go into the prompt](images/step-rerank.svg)

**Skip it** if you can afford to send 20 chunks. Order matters a lot to a person who reads only the first result. It matters much less to a model that reads all twenty. Our pipeline has no re-ranker for that reason.

### 4. It answers when it should refuse

**You see:** a confident answer to a question the documents do not cover.

This one is the most dangerous, because nothing looks broken. To see how common it is, we hid the page with the answer and asked anyway. With the plain prompt, the model gave a wrong or misleading answer to 43% of the questions. The excerpts were about the right subject and the prompt said to use them, so it did.

**Add:** a **grounded** prompt, which says where the excerpts came from and gives the model a way out.

```text
Answer only from the excerpts. Do not use anything you know from elsewhere, even if
you are sure of it. The excerpts were found by a search, and some or all of them may
have nothing to do with the question.
```

In the same test, that took wrong answers from 43% to 14%. It is a few lines of text and costs nothing.

Then make the refusal something your code can read. If you ask for a fixed sentence such as "the excerpts do not answer this", the model will often say it in its own words, and a string match will miss it. Ask for a field instead, using chapter 3's structured outputs:

![Step 4, a grounded prompt with a found field. The prompt says the excerpts may not hold the answer. The model replies with a record. If found is false, our code says so and offers the search results instead](images/step-grounded.svg)

```python
QUOTE = {"type": "object", "additionalProperties": False, "required": ["found", "source", "quote", "answer"],
         "properties": {"found": {"type": "boolean"}, "source": {"type": "integer"},
                        "quote": {"type": "string"}, "answer": {"type": "string"}}}
```

When `found` is false, do not show an empty screen. Say that the handbook does not cover it, and list the pages the search returned. A person can often finish the job from there.

**Skip it:** never.

### 5. Nobody can check the answer

**You see:** users ask "where does it say that?", or they stop trusting the tool after one bad answer.

**Add:** a **citation**. The other two fields in that record are for this. `source` is the number of an excerpt, and `quote` is a sentence copied from it. Our code then checks that the quote really is in that excerpt, and shows it to the user with a link to the page.

![Step 5, checked citations. The model returns the number of an excerpt and a quote copied from it. Plain code looks for the quote in that excerpt. If it is there, the user sees the answer with the quoted sentence and a link. If it is not, the user is told that the handbook does not say](images/step-cite.svg)

The check is a string match that ignores spacing. This version is from [chapter 8's service](../04-design-policy-archive-qa/code/answering.py):

```python
def quoted(reply: dict, found: list[Chunk]) -> bool:
    """Is the quote really in the excerpt it names? Line breaks and runs of spaces are ignored."""
    chunk = cited(reply, found)
    return chunk is not None and bool(reply["data"]["quote"].strip()) and squeeze(reply["data"]["quote"]) in squeeze(chunk.text)
```

The Claude API can also do this for you: send each excerpt as a document with citations switched on, and the reply comes back with the cited text attached. It cannot be combined with structured outputs in one request, so you choose between the API's citations and your own `found` field. [code/cite.py](code/cite.py) has both.

> [!WARNING]
> **Gotcha**
> A checked quote proves that the source exists. It does not prove that the answer is right. We asked how long a *U.S. Government* case stays pending, with that page hidden. The model quoted a real sentence, "If the user does not respond for 20 days", from the page about ordinary cases. The quote passed the check. The right answer is 14 days. What a visible quote gives you is a user who can spot this in five seconds.

That gotcha has been to court. In 2022 Air Canada's website chatbot told a grieving customer that they could claim a bereavement fare after the flight, and linked to a page that said the opposite. In 2024 a tribunal made the airline pay. The decision does not say how the chatbot worked, but the lesson holds for any of them: a link next to a wrong answer makes it look checked.

### 6. It uses a page this person may not see, or an old one

**You see:** an answer from a confidential document, or last year's rule.

**Why:** the index holds text and vectors. It knows nothing about who may read a page or whether a newer version exists. A prompt that says "prefer the newest" is a request, and the model sometimes ignores it.

**Add:** **metadata** on every chunk (owner, readers, version, in force or not) and a filter that runs *before* the search, so a forbidden chunk can never be a candidate.

![Step 6, filters before the search. The user's identity comes from the login, not from the question. It decides which documents may be searched, and only current versions are included. The search runs inside what is left](images/step-filter.svg)

The identity comes from the login system. Never take it from the question, and never ask the model to enforce it. **Skip it** only when everyone may read everything and old versions are deleted. Chapter 8 designs a system around this one step.

## The version for real users

Put the pieces together, add the parts every production service needs, and the diagram looks like this.

![A production RAG system. Ingestion: a change in the document source puts a job on a queue, a worker cuts and embeds the changed page, and replaces its rows in the index. Answering: the app calls the RAG service with the user's identity, the service rewrites the question, searches the index with a filter, builds the prompt, calls the model, checks the reply and returns it. Every step is written to a log, and bad answers from the log become test questions](images/production.svg)

I built and timed the solid boxes, some here and some in chapters 5, 6 and 8. The dashed ones are what I would add around them.

| Part | What it does | You could build it with | When it fails |
|---|---|---|---|
| Job queue | Holds pages that changed until they are re-indexed | Any queue; a Postgres table is fine to start | Answers go stale. Alert on the age of the oldest job |
| Index | Text, vector, keywords and metadata of every chunk | Postgres with pgvector; a dedicated vector database at larger scale | No search, so no answer. Say so; do not let the model answer from memory |
| Rewrite | Three other wordings | A small model with a short timeout | Search with the original question alone |
| Hybrid search | Filtered, fused, first 20 | Your code, or the database | As for the index |
| Model | Writes the record | A small model was enough for one-fact questions | Retry once, then show the search results |
| Checks | `found`, then the quote | Your code | Treat as "not in the handbook" |
| Trace log | Question, variants, chunk ids, prompt, reply, checks | A table; one row per question | Keep answering, and alert |

Look at the last column of the rewrite and model rows. RAG degrades well if you plan for it: without the rewriter you have a slightly worse search, and without the answering model you still have a search engine.

The time adds up like this: 1.4 seconds to rewrite, a few hundredths of a second to search, 1.1 seconds to answer. Nearly all of the wait is model calls, so that is where to look when it is too slow. Dropping the rewrite more than halves it.

**Keeping the index fresh** is the part that demos leave out. A page that changed must be cut and embedded again, and the rows of its old version must go. A deleted page must leave the index too, or the system will keep answering from it. Chapter 5's `sync` does both by comparing fingerprints of the text.

## When an answer is wrong

A user reports a bad answer. Before you touch the prompt, find out which half of the system failed. The question that splits them is: *was the right chunk in the prompt?*

![Debugging a wrong answer. First: does any document hold the answer? If not, the document is missing. Then: is that passage in one piece in the index? If not, fix the chunking. Is that chunk in the prompt we logged? If not, it is a retrieval miss: look at its rank. If it is in the prompt, the generation step went wrong: fix the prompt or the documents that disagree](images/debug.svg)

You can only answer that question if you logged the prompt or the ids of its chunks. If you add one thing to basic RAG today, add that log line.

In our tests of basic RAG, almost all the wrong answers were retrieval misses. When the right chunk was among the five, the model answered correctly 98% of the time. So the usual instinct, to try a bigger model, is usually the wrong one: we tried a model 45 times the price on the same excerpts and it was no better.

Turn every bad answer you diagnose into a test question with its expected passage. After a few weeks you have a test set made of your own users' problems, and you can run it before each change. Part 4 is about doing that properly.

## When this is not enough

Everything above answers a question whose answer sits in one or two passages. Three kinds of question need something else:

- **"How many of our contracts say this?"** Retrieval returns twenty passages, and the answer is in four hundred. This needs a query over structured data. Chapter 8 shows it.
- **"Compare our refund rules with what we told this customer in March."** One search cannot fetch both sides. Let the model search several times, deciding each time what to look for next. This is **agentic RAG**: an agent (Part 3) whose tool is the search you built here.
- **"What are the main themes across all these reports?"** No passage contains that. **GraphRAG** and similar methods extract entities and summaries ahead of time and search those. I have not built one for this book.

All three are slower and harder to debug. Build the pipeline in this chapter first, because each of them uses it.

> [!TIP]
> **Quick takeaway**
> Start with basic RAG and a log of every prompt. Add a part only when you see the symptom it fixes: hybrid search for exact strings, rewriting for different wording, more chunks before a re-ranker. Always tell the model that the excerpts may not hold the answer, read its refusal from a field, and filter before you search.

## Chapter test

Build these. Each one starts from [code/basic_rag.py](code/basic_rag.py).

1. Draw basic RAG from memory: both paths, with what flows along each arrow.
2. Print the full prompt for a question of your own. Then ask a question the handbook cannot answer and read what comes back.
3. Add the `found` field. Return the headings of the excerpts when it is false.
4. Add the quote check. Then break it on purpose: change one word of the quote and make sure the answer is held back.
5. Write one log line per question with everything the debugging figure needs. Use it to diagnose one wrong answer.
6. Add a second page that contradicts the first. See what the model does, then fix it with a filter and not with the prompt.

## Running the code

You need an Anthropic API key in a `.env` file at the repo root. These commands together cost less than a cent, apart from `cite.py`, which asks a few hundred questions and costs around ten cents.

```bash
CODE=book/part-2-retrieval/03-rag-pipeline-end-to-end/code

# Download the handbook pages, once (the same pages as chapters 5 and 6)
uv run $CODE/fetch_handbook.py

# Basic RAG. The first run embeds 4,308 chunks: about two minutes
uv run --env-file .env $CODE/basic_rag.py "Can I promise a customer a refund?"

# With hybrid search, query rewriting and both prompts, showing the whole prompt
uv run --env-file .env $CODE/rag.py "Can I promise a customer a refund?"

# Three ways to cite, and a check on each
uv run --env-file .env $CODE/cite.py
```

The folder also holds the scripts behind the numbers in this chapter: `grounding.py` (the hidden page), `how_many.py` (1 to 20 excerpts) and `bigger.py` (the larger model). They used 76 questions with known answers, and a model graded the replies, so read the percentages as rough.

## Sources

The documents are [GitLab's support handbook](https://handbook.gitlab.com/handbook/support/), used under the [Creative Commons BY-SA 4.0 licence](https://creativecommons.org/licenses/by-sa/4.0/). The pages below were read in December 2026.

- Air Canada's chatbot: [*Moffatt v. Air Canada*, 2024 BCCRT 149](https://decisions.civilresolutionbc.ca/crt/crtd/en/item/525448/index.do), Civil Resolution Tribunal of British Columbia, February 14, 2024
- Excerpts first, question last: [Anthropic, "Prompting best practices"](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices#long-context-prompting)
- The API's citations, and that they cannot be used with structured outputs: [Anthropic, "Citations"](https://platform.claude.com/docs/en/build-with-claude/citations)
- Irrelevant excerpts make a model less likely to refuse: [Joren and others, "Sufficient Context"](https://arxiv.org/abs/2411.06037), 2024
- The name: [Lewis and others, "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"](https://arxiv.org/abs/2005.11401), 2020

## What changed

- 2026-12-26: First published.
- 2026-12-28: Rewritten around diagrams and code. Starts with basic RAG in one file, then adds one technique per symptom. The experiment write-ups are gone; their scripts are still in `code/`.
