# Better retrieval

Chapter 5's search works well on plain questions. Then users arrive. One pastes a Slack channel name and gets a page about something else. Another writes "Amazon's store" when the page says "AWS Marketplace". A third gets results for the wrong product.

Each of these has a known fix, and each fix is one more part in the pipeline:

![The search this chapter builds. The question goes to a small model that writes three other wordings. Each of the four queries is searched by meaning and by words, inside a filter. The result lists are fused into one. If a person reads the first result, a re-ranker reorders the top 50. Each part fixes one kind of miss](images/pipeline.svg)

You do not need all of it. We add the parts one at a time, in the order I would try them, and say when to skip each one.

One convention makes them easy to combine: a **search method** is a function that takes a question and returns a list of chunk positions, best first. Chapter 5's search is the first one:

```python
def by_meaning(question: str) -> list[int]:
    """Chapter 5's search: every chunk, ordered by cosine similarity to the question."""
    scores = vectors() @ embed([question])[0]
    return np.argsort(scores)[::-1].tolist()
```

Everything below takes such lists and returns such lists, so you can stack the parts in any order.

## 1. Exact names and codes: add keyword search

**You see:** a question about `#support_assigned-support-eng` or error 5031 returns pages on the general subject.

**Why:** an embedding captures what a text is about. An unusual string barely changes that.

**The fix** is the oldest kind of text search, which matches words. Its standard form is **BM25**, and it is the default in Elasticsearch and Lucene. It keeps a map from every word to the chunks that contain it, called an **inverted index**:

![A keyword index is a map from each word to the chunks that contain it. For the question, What is the customer_log_requests ticket tag for, the word customer_log_requests is in 1 chunk and weighs 7.96, tag is in 62 and weighs 4.23, ticket is in 969 and weighs 1.49, and the is in 3,392 and weighs 0.24. The weights are added up for each chunk](images/inverted.svg)

A rare word is worth a lot and a common word almost nothing. Two more rules finish it: the tenth repeat of a word counts for less than the first, and a long chunk is marked down because it matches more by chance. The scoring is ten lines ([code/bm25.py](code/bm25.py)):

```python
def scores(self, question: str) -> dict[int, float]:
    """A BM25 score for every chunk that shares at least one word with the question."""
    found: dict[int, float] = {}
    for word in set(words(question)):   # a word asked twice counts once, as in most BM25 code
        rarity = self.rarity(word)
        for position in self.holding.get(word, ()):
            count = self.counts[position][word]
            long = self.lengths[position] / self.average
            squashed = count * (K1 + 1) / (count + K1 * (1 - B + B * long))
            found[position] = found.get(position, 0.0) + rarity * squashed
    return found
```

The channel name that the vector search put at place 28 is the first result here.

> [!WARNING]
> **Gotcha**
> How you split text into words matters more than the formula. A splitter that breaks at underscores turns `customer_log_requests` into three common words, and the exact match is gone. Test yours on your own error codes, ticket ids and product names.

### Merge the two lists

Keyword search cannot replace the vector search. It finds nothing for "money back" when the page says "refund". So run both and merge. That is **hybrid search**.

You cannot add the two scores, because they are in different units: cosine similarities sit between about 0.6 and 0.8, and a BM25 score can be 3 or 30. **Reciprocal rank fusion** (RRF) ignores the scores and uses only the places:

![Reciprocal rank fusion of two result lists. Search by meaning returns chunks A, B, C, D in that order. Search by words returns C, A, E, F. Each chunk gets 1 divided by 60 plus its place, from each list it is in. A and C are in both lists and come out on top; A wins because it was first and second, against third and first for C](images/fusion.svg)

```python
def fuse(*orders: list[int], k: int = K, depth: int = DEPTH) -> list[int]:
    """Reciprocal rank fusion of any number of ranked lists."""
    total: dict[int, float] = {}
    for order in orders:
        for place, position in enumerate(order[:depth], 1):
            total[position] = total.get(position, 0.0) + 1 / (k + place)
    return sorted(total, key=lambda position: -total[position])


def both(question: str) -> list[int]:
    return fuse(by_meaning(question), by_words(question))
```

`K` is 60, from the paper that introduced the method. You can leave it.

**Cost:** about 3 milliseconds and no model. **In production:** Postgres has full-text search built in (its ranking is not BM25, but it does this job), and Elasticsearch, OpenSearch and most vector databases can run both searches and fuse them for you. Keeping both in one database also saves you from two copies that drift apart.

**When to skip it:** almost never.

**What it can break:** fusion trusts both lists equally. When the user's words are nowhere on the right page, keyword search returns noise, and that noise pushes good results down. That is the next problem.

## 2. Different words: rewrite the question

**You see:** "A customer who launched our image from Amazon's store has outgrown the bundled headcount; who do they talk to?" finds nothing useful.

**Why:** the page says "AWS Marketplace" and "user license seats". A small embedding model does not know these are the same thing. A language model does.

**The fix:** before searching, ask a small, fast model for three other wordings. Search with all of them *and the original*, then fuse. This is **query rewriting**, or multi-query.

![Query rewriting on a real question. The user writes, a customer who launched our image from Amazon's store has outgrown the bundled headcount. A small model writes three versions that say AWS Marketplace, included user count and seat expansion, which are the words of the page. All four are searched and the lists are fused](images/rewrite.svg)

```python
def variants(search):
    def method(question: str) -> list[int]:
        queries = [question] + [line.strip() for line in ask("variants", question).splitlines() if line.strip()][:3]
        return fuse(*[search(query) for query in queries])
    return method
```

`variants` takes a search method and returns a better one, so `variants(both)` is hybrid search with rewriting. The prompt behind `ask` is short ([code/prompts/variants.txt](code/prompts/variants.txt)). It opens with two sentences on what the handbook covers, and then:

```text
Write three different search queries for the question below. Each should say the same thing in
different words, as such a handbook might put it. Keep every exact string from the question
(error messages, tags, channel names, numbers) unchanged. Do not answer the question.

Reply with the three queries only, one per line.
```

Tell the model what the documents are. That is how it knows to say "on-call escalation" when a user writes "my phone goes off".

**Cost:** 6 cents per 1,000 searches, and 1.3 seconds in front of every one. The wait is the real price. Set a timeout, and if the call is slow or fails, search with the original alone.

**When to skip it:** when users write in the documents' own vocabulary, or when results must appear as they type.

> [!WARNING]
> **Gotcha**
> Never search with the rewrite alone. A rewrite drops small words such as "not" and "unless", and sometimes the exact string you needed: ours turned `":escalate:"` into `escalate`. With the original in the mix, the worst case is that the rewrite adds nothing. Log the rewrites too, or you will not be able to explain a strange result.

A cousin of this idea is **HyDE**: ask the model to invent an answer, and search with that. On our handbook it was no better than variants and a little slower, so I would start with variants.

## 3. Wrong product, year or reader: filter

**You see:** a question about self-managed licenses returns pages about the SaaS product.

**Why:** the two products' pages say nearly the same things. Nothing in the text tells the search which one the user means.

**The fix:** store facts about each document beside its chunks (product, language, date, who may read it) and search only the chunks that match. Such facts are called **metadata**. What matters is where the filter goes:

![The same question with a filter on category. Filter after the search: ten results come back, six are from other categories and are dropped, four remain. Filter before the search: ten results, all from the right category](images/filter.svg)

Filter afterward and the results you wanted never made it into the top ten. With a narrow filter you can end up with nothing at all. So filter first, and make sure **both** searches do it:

```python
def before(allowed, k: int = K):
    """Filter before fusing, so that both lists hold only allowed chunks. Then fuse."""
    keep = lambda order: [p for p in order if allowed(chunks()[p])]
    return lambda question: fuse(keep(by_meaning(question)), keep(by_words(question)))[:k]
```

In SQL this is a `WHERE` clause. With an approximate index, check how your database handles it. Many of them search the index first and filter what comes back, which is the top row of the figure again. pgvector used to do this by default. Since version 1.0 its HNSW index keeps scanning until it has enough rows or reaches a limit.

**Where does the filter's value come from?** From something you already know: the login, the page the user is on, a drop-down. You can also have a model guess it from the question, but a wrong guess hides the right answer completely.

**When to skip it:** when the labels are bad. In our handbook, 1,655 of 4,308 chunks come from pages with no category. A filter on category would hide them all, with no warning. Count your labels before you filter on them.

**If the filter is about permissions,** it is no longer about quality and there is no skipping it. Chapter 8 covers that.

## 4. Right chunk, wrong order: re-rank

**You see:** the best chunk is in the results, at place 8.

**Why:** the embedding model never saw the question and the chunk together. It read each one alone, and we compared two summaries.

**The fix:** a **re-ranker**, also called a cross-encoder. It reads the question and one chunk as a single text and returns one score for the pair.

![Why a re-ranker is slower and sharper. An embedding model reads the question and the chunk separately, and we compare two vectors. The chunk vectors are made ahead of time, so 4,308 chunks take milliseconds. A re-ranker reads the question and one chunk together and returns a score. Nothing can be made ahead of time, so 50 chunks take about a second](images/rerank.svg)

It is far too slow for the whole index, so it only gets the first 50:

```python
def reranked(first, name: str = SMALL, candidates: int = CANDIDATES):
    """Turn a search method into one that re-ranks its first `candidates` results."""
    def method(question: str) -> list[int]:
        order = first(question)[:candidates]
        marks = scores(question, [chunks()[position].to_embed(True) for position in order], name)
        return [position for _, position in sorted(zip(marks, order), key=lambda pair: -pair[0])]
    return method
```

`scores` runs an 80 MB open model on the laptop ([code/rerank.py](code/rerank.py)). Hosted re-rankers from Cohere, Voyage AI and others do the same through an API.

**Cost:** about a second for 50 chunks on a laptop CPU, much less on a GPU. The time grows with every candidate, and sending 100 was no better than 10 on our questions.

**What it can break:** it has the last word, and it has its own blind spots. Ours pushed some of the answers that rewriting had found back down the list.

**When to skip it** depends on who reads the results:

![Who reads the results decides the last step. A person reads the first one or two: add a re-ranker, which puts the best result first. A model reads the first twenty: skip the re-ranker and send more chunks, because what matters is that the answer is among them](images/order.svg)

This is the question to ask before tuning anything. For a search page, the first result is what counts, and the re-ranker improved it. For RAG, what counts is whether the answer is anywhere in what you send, and the re-ranker did not help with that. Chapter 7 therefore leaves it out.

## Putting it together

Because every part takes a search and returns a search, the finished pipelines are one line each:

```python
for_a_model  = variants(both)              # RAG: send the first 20 chunks
for_a_person = reranked(variants(both))    # a search page: show the first 5
```

A filter goes inside `both`, on each of the two searches.

Time for one search on my laptop:

```text
by meaning             4 ms
by words               3 ms
rewriting          1,300 ms    one call to a small model
re-ranking 50        700 ms to 1,200 ms, on the CPU
```

The searches themselves cost nothing. Everything you can feel is a model call. So the order I would add things in is also the order of price: keyword search first, then filters where you have good labels, then rewriting if your users' words differ from your documents', and a re-ranker last, if people read the list.

On questions I had kept aside, the full pipeline put the right chunk first for 72% of them, against 47% for chapter 5's search. Your documents will give other numbers, and some of these parts will not pay for themselves.

### Know which part helped

So measure before and after each one. Take the 20 questions from chapter 5 and add a kind to each: exact string, other words, plain question. Then look at the kinds separately, because a total hides what is going on. Here, adding keyword search raised the overall score while it made the "other words" questions worse. I would not have known to add rewriting if I had looked only at the total.

Keep a few questions that you never look at while tuning, and run them once at the end. If the gain disappears, you had fitted the pipeline to your test questions.

## What breaks in production

- **The rewriter is down or slow.** Use the original question alone. The search still works.
- **The two indexes disagree.** If keywords and vectors live in two systems, a page can be deleted from one and not the other. Write both in one transaction, or keep both in one database.
- **A label is missing or misspelled.** The chunk is not ranked lower, it is gone. Alert when the share of documents without a label goes up.
- **The re-ranker cuts long input.** It has a token limit too, and the question and the chunk share it.
- **Nobody can explain a result.** Log the question, the rewrites, the place in each list and the final place. Then "why did it return this?" has an answer.

> [!TIP]
> **Quick takeaway**
> Add keyword search and fuse by rank: it is nearly free and it finds the exact strings that embeddings miss. Filter before the search. Rewrite when users and documents use different words, and always keep the original question. Re-rank only when a person will read the first result.

## Chapter test

Build these on top of chapter 5's search.

1. Write a keyword index: a dictionary from each word to the chunks that contain it. Search for an error code or tag from your own documents.
2. Write `fuse` from memory. A chunk is second in one list and missing from the other, another is twentieth in both. Which wins?
3. Write the rewriting prompt for your own documents. Try it on five questions that your search gets wrong.
4. Make the rewriter fail on purpose with a very short timeout. The search must still return results.
5. Add one label to your chunks and filter on it, before and after the search. Count the results you get back each way.
6. Decide for a system you know: does a person or a model read the results? Write down which parts you would leave out.

## Running the code

Keyword search, fusion, filters and re-ranking need no key. Rewriting calls the Claude API and needs a key in a `.env` file at the repo root. A full run costs about two cents.

```bash
CODE=book/part-2-retrieval/02-better-retrieval/code

# Download the handbook pages, once (the same pages as chapter 5)
uv run $CODE/fetch_handbook.py

# Keyword search on one question
uv run $CODE/bm25.py 'What is the "customer_log_requests" ticket tag for?'

# Both searches and their fusion. The first run embeds 4,308 chunks: about two minutes
uv run $CODE/hybrid.py

# Filtering before and after the search
uv run $CODE/filters.py

# Rewriting the question with a language model
uv run --env-file .env $CODE/rewrite.py

# Re-ranking. Downloads two models (80 MB and 1 GB) and takes several minutes the first time
uv run $CODE/rerank.py
```

These scripts also print the scores of each method on 76 test questions, by kind of question. `combine.py` compares the stacked pipelines and `held_back.py` scores them on questions kept aside. Rewrites and re-ranker scores are kept in `data/cache/`, so later runs take seconds.

## Sources

The documents are [GitLab's support handbook](https://handbook.gitlab.com/handbook/support/), used under the [Creative Commons BY-SA 4.0 licence](https://creativecommons.org/licenses/by-sa/4.0/). The pages below were read in December 2026.

- BM25 and its default settings: [Robertson and Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", 2009](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf), and the [Lucene documentation](https://lucene.apache.org/core/10_3_0/core/org/apache/lucene/search/similarities/BM25Similarity.html)
- Reciprocal rank fusion and the constant 60: [Cormack, Clarke and Büttcher, 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- Filters with an approximate index, and hybrid search in Postgres: the [pgvector README](https://github.com/pgvector/pgvector), version 1.0.0
- Two searches in two systems, then in one: [Instacart, "How Instacart Built a Modern Search Infrastructure on Postgres", May 29, 2025](https://company.instacart.com/tech-innovation/how-instacart-built-a-modern-search-infrastructure-on-postgres)
- Cross-encoders: [Sentence Transformers documentation](https://sbert.net/examples/cross_encoder/applications/README.html). The re-ranker: [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2), run through [fastembed](https://github.com/qdrant/fastembed)
- More candidates can hurt: [Jacob and others, "Drowning in Documents", 2024](https://arxiv.org/abs/2411.11767)
- HyDE: [Gao, Ma, Lin and Callan, "Precise Zero-Shot Dense Retrieval without Relevance Labels", 2022](https://arxiv.org/abs/2212.10496)

## What changed

- 2026-12-26: First published.
- 2026-12-27: Fixed errors found in review.
- 2026-12-28: Rewritten as one pipeline that grows a part at a time: the miss, the fix, the code, and when to skip it. The experiment write-ups are gone; their scripts are still in `code/`.
