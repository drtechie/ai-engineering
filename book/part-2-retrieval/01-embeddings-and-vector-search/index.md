# Embeddings and vector search

A support engineer types "Can I get my money back?" The handbook page that answers says "refund" and never says "money back". A search that matches words finds nothing. **Semantic search** finds it, because it compares what the texts are about.

This is what we build in this chapter:

![Semantic search has two paths. Indexing: pages are cut into chunks, an embedding model turns each chunk into 384 numbers, and chunks and vectors are stored. Searching: the same model turns the question into 384 numbers, the stored vectors are compared with it, and the five closest chunks are returned with their pages](images/flows.svg)

There are four parts: something that cuts pages into pieces, a model that turns text into numbers, a place to keep the numbers, and a comparison. We build each one, on 311 real pages of GitLab's public support handbook. Everything runs on a laptop with no API key.

Search like this is also the first half of RAG (chapter 7), where a language model reads the results and writes an answer. One tip before you build any of it: Anthropic's advice is that a collection under about 200,000 tokens can go into the prompt whole. If your documents fit, you may not need a search. Our handbook is 578,000.

## The whole thing in a page of code

Here is the search from the diagram, complete, from [code/search.py](code/search.py):

```python
@dataclass
class Index:
    chunks: list[Chunk]
    vectors: np.ndarray  # one row per chunk, each of length 1

    def search(self, question: str, k: int = 5) -> list[tuple[float, Chunk]]:
        asked = embed([question])[0]
        scores = self.vectors @ asked            # cosine similarity with every chunk
        best = np.argsort(scores)[::-1][:k]      # positions of the k highest scores
        return [(float(scores[i]), self.chunks[i]) for i in best]


def build(cut=by_heading, with_heading: bool = True, name: str = MODEL, **settings) -> Index:
    chunks = chunk_all(load_pages(), cut, **settings)
    return Index(chunks, embed([chunk.to_embed(with_heading) for chunk in chunks], name=name))
```

`build` is the top row of the diagram and `search` is the bottom row. Run it:

```text
$ search.py "Can I promise a customer a refund?"

0.76  Feedback and Complaints > Refunds
0.74  Billing, invoice and payments requests > [...] > Refunds
0.73  Billing, invoice and payments requests > [...] > Cancellations
0.73  Billing, invoice and payments requests > [...] > Refunds
0.71  Incorrect SaaS or Self-Managed purchase > [...] > Recent purchase or mid-term subscription
```

There is no database and no framework here, and for a few thousand chunks you do not need either. The rest of the chapter opens the three functions this code calls, then shows what to change when it grows.

## `embed`: text in, numbers out

An **embedding model** reads a text and returns a fixed-length list of numbers, a **vector**. Ours is `BAAI/bge-small-en-v1.5`, a small open model that returns 384 numbers whether the text is one word or a whole paragraph. The numbers mean nothing on their own. What matters is where they put the text, compared with other texts:

![The question, Can I get my money back, at the centre, with five sentences around it. The closer a sentence, the higher its score. The sentence about refunds is closest at 0.74, though it shares no word with the question. Then invoices 0.60, a customer's email 0.55, passwords 0.50 and trials 0.48](images/space.svg)

The model learned this from a very large number of pairs that belong together, such as a question and the passage that answers it. Training moved the two vectors of each pair closer and pushed unrelated ones apart.

Closeness is measured with **cosine similarity**: the angle between two vectors, where 1 means the same direction. Our vectors all have length 1, so cosine similarity is just the dot product, multiply position by position and add up. That is why the whole search is one matrix multiplication, `self.vectors @ asked`.

In code, `embed` is a thin wrapper around a library that runs the model on your CPU:

```python
from fastembed import TextEmbedding

model = TextEmbedding("BAAI/bge-small-en-v1.5")      # a 67 MB download, once
vectors = list(model.embed(["How do I get my money back?"]))
```

You can swap in a hosted model by changing this one function. Anthropic does not offer an embedding model; Voyage AI, OpenAI, Google and others do. Before you choose, look up four things: how many tokens it reads, how many numbers it returns, whether questions and documents need different treatment (many models want an instruction in front of the question), and whether it covers your languages. Ours reads English only.

> [!WARNING]
> **Gotcha**
> A score is not a percentage and not a confidence. With our model, two unrelated sentences score about 0.35 to 0.40. "Refunds are allowed after 45 days" and "Refunds are **not** allowed after 45 days" score 0.96. They are about the same thing, and that is all the model measures. Use scores to rank results. Do not show them to users as "76% match", and do not expect a fixed cut-off to separate right from wrong.

## `chunk`: where you cut decides what can be found

You cannot embed a whole page, for two reasons. The first is a hard limit: our model reads 512 tokens and silently drops the rest. Our longest page has 20,155. We added a sentence to the end of that page, and its vector did not change at all.

The second is that one vector for a long page is an average of everything on it. So the page is cut into **chunks**, and each gets its own vector.

![One long page cut three ways, with the passage that answers a question marked. Left whole, the model reads only the first 512 tokens and never reaches the answer. Cut into equal windows, a cut can fall inside the answer. Cut at the page's own headings, the answer stays in one piece](images/chunks.svg)

**Start by cutting at the headings.** The author has already divided the page into subjects. A section that is longer than 256 tokens is packed paragraph by paragraph up to that size. This is the loop, from [code/chunking.py](code/chunking.py), with the packing of long sections left out:

```python
def by_heading(page: Page, size: int = 256, lead_ins: bool = False) -> list[Chunk]:
    chunks = []
    for start, heading, text in sections(page):
        if count_tokens(text) <= size:
            chunks.append(Chunk(page.path, start, text.strip(), heading))
            continue
        ...   # a longer section is packed paragraph by paragraph, up to `size` tokens
    return chunks
```

**Put the heading path in front of each chunk before you embed it.** A chunk that says "This must be done within 14 days" is useless alone. With `Billing > Cancellations > Refunds` in front, both the search and the model that reads it later know what "this" is.

**Keep the source with it.** `Chunk` holds the page and the position. Without them you cannot link to the page, update it or delete it.

If your documents have no headings, use equal windows that overlap by a quarter, so that a passage cut in one window is whole in the next.

### A cut that reverses the meaning

I found this one by reading results, not by any test:

![A page says: Do not, then a list that begins with Promise a refund. Cut between the two, the second chunk says the opposite of the page. Kept together, it says what the page says](images/opposite.svg)

The search returned a chunk that began "- Promise a refund or cancellation." The line above it on the page was "Do not:", and it had ended up in the chunk before. The fix is one rule: a line that ends in a colon stays with what follows it. That is the `lead_ins` option, and the next chapters use it.

> [!TIP]
> Before you trust an index, print 50 random chunks and read them with no context, as the model will. Look for lists without their first line, table rows without the header, and sentences that begin with "it" or "this".

## `store`: what a vector database adds

Our `Index` is rebuilt on every run. Real documents change every day, so you need somewhere to keep the vectors and a way to keep them right. That is a **vector store**. [code/store.py](code/store.py) is a small one, written out so you can see that nothing in it is mysterious.

![Inside a vector store. Each row holds an id, the page, the text, a fingerprint of the text, the vector and the name of the model that made it. When pages change, every chunk's fingerprint is compared with the store. Same: keep the row. New: embed it and write it. No longer on the page: delete the row](images/store.svg)

**It keeps up with changes.** Every chunk's text is hashed. On each sync, a chunk with a known hash is left alone, a new one is embedded, and a row whose chunk is gone is deleted. Here is one folder of the handbook, 592 chunks, with one page edited and then deleted:

```text
first sync (embedded, kept, removed): (592, 0, 0)
after editing one page: (1, 591, 1)
after deleting that page: (0, 590, 2)
```

The delete is the one people forget. If a page is taken down and its rows stay, the search keeps returning it, with a good score.

**It filters.** "Only pages about SaaS", "only this customer's documents". The filter runs before the comparison:

```python
keys = [key for key, row in self.rows.items() if where(row)]
```

When the filter decides who may see a document, it has to run inside every search, without exception. Chapter 8 is about that.

**It refuses the wrong model.** Vectors from two models cannot be compared, even when both have 384 numbers. The arithmetic runs without an error and returns nonsense. So the store keeps the model's name and checks it:

```python
if model != self.model:
    raise ValueError(f"these vectors were made by {self.model}, and the question by {model}")
```

> [!WARNING]
> **Gotcha**
> One day your embedding model will be retired. One of Google's lasted 21 months. Every vector you own is then useless, and every document must be embedded again. Keep the original text next to the vectors. When you switch, build the new index beside the old one, compare them on real questions, and then change over.

### The same thing in Postgres

You would not run `store.py` in production. If you already have Postgres, its pgvector extension does the same jobs. I have not run this SQL for the book; it follows pgvector's documentation:

```sql
CREATE EXTENSION vector;

CREATE TABLE chunk (
  id          text PRIMARY KEY,        -- page + position
  page        text NOT NULL,
  heading     text,
  body        text NOT NULL,
  hash        text NOT NULL,
  embed_model text NOT NULL,
  embedding   vector(384) NOT NULL
);

-- the five closest chunks, on SaaS pages only; <=> is cosine distance, so smaller is closer
SELECT page, heading, body
FROM chunk
WHERE page LIKE '%/saas/%'
ORDER BY embedding <=> $1
LIMIT 5;
```

With no index on `embedding`, Postgres compares the question with every row that passes the filter. That is exact search, the same as our matrix. It is the right place to start.

## When it grows

![What to store vectors in, by size. Up to about 100,000 chunks: a matrix in memory, 3 milliseconds a search. When documents change, many users read or you need filters: Postgres with pgvector, exact search. When exact search is too slow, at tens of millions of chunks: add an approximate index such as HNSW and measure what it misses](images/grow.svg)

Comparing with every vector sounds wasteful, and most tutorials send you straight to a vector database with a special index. Measure first. On my laptop, comparing a question with 100,000 vectors takes 3 milliseconds, about as long as embedding the question. A handbook 20 times the size of ours would still fit in the first box.

The usual reason to leave the first box is not speed. It is that documents change, several servers need the same data, or you need filters and backups. Those are database reasons, so pick a database you already know how to run.

### What an approximate index does

At tens of millions of vectors, comparing with all of them is too slow. An **approximate index** looks at only some. The simplest kind sorts vectors into buckets of neighbors and opens only the nearest few:

![An approximate index groups vectors into buckets of neighbors. The question is compared only with the vectors in the nearest bucket. A close chunk just across the border is in a bucket that was not opened, so it is missed](images/buckets.svg)

```python
def search(self, asked: np.ndarray, k: int, probe: int) -> np.ndarray:
    """Look only inside the `probe` buckets whose centres are nearest to the question."""
    buckets = np.argsort(self.centres @ asked)[::-1][:probe]
    candidates = np.concatenate([self.members[bucket] for bucket in buckets])
    scores = self.vectors[candidates] @ asked
    return candidates[np.argsort(scores)[::-1][:k]]
```

The orange point is the price. It is one of the closest chunks, it is in a bucket nobody opened, and nothing reports that it was missed. With 16 of 64 buckets open, our version ([code/approximate.py](code/approximate.py)) did a quarter of the work and returned 94.5% of the right chunks.

Production systems mostly use a better design called **HNSW**, which links each vector to its neighbors and walks those links toward the question. In pgvector it is one line:

```sql
CREATE INDEX ON chunk USING hnsw (embedding vector_cosine_ops);
```

It makes the same bargain, and it has a setting like our `probe` that trades speed for missed results. So before you turn one on, save the exact results for a few hundred questions, and compare. Two limits to know: pgvector indexes the `vector` type up to 2,000 numbers, and some popular models return 3,072.

## What breaks in production

- **It always returns something.** Ask about a subject the handbook does not cover and you still get five chunks with decent scores. Whatever reads them has to cope with that. Chapter 7 shows how.
- **It misses exact strings and unusual wording.** Our model put the right chunk for one Slack channel name at place 28. And it did not know that "Amazon's store" is the AWS Marketplace. Chapter 6 fixes both.
- **Text is dropped without an error.** Count tokens with the embedding model's own tokenizer, after adding the heading, and log a warning when a chunk is over the limit.
- **Old pages keep answering.** Sync deletes as well as edits, and alert when the last sync is too old.
- **The memory bill.** 10 million pages cost about $480 to embed at $0.06 per million tokens, once. The 20 million vectors take 82 GB at 1,024 numbers each, for as long as the system runs.
- **Vectors leak text.** They look like noise, but researchers have rebuilt short texts from them almost word for word. Protect the vectors as you protect the documents.

And check that it works. Write 20 questions whose answers you know, with the page each one is on, and count how often that page is in the first five results. Run it after every change to the chunking or the model. It takes an hour to make and will settle most arguments. Ours is [code/measure.py](code/measure.py).

> [!TIP]
> **Quick takeaway**
> Cut at the headings, put the heading in front, embed, and compare with everything. That is a complete semantic search and it is fast up to about 100,000 chunks. Move to a database when documents change, and to an approximate index only when you have measured that exact search is too slow. Closest means "about the same thing". It does not mean "right".

## Chapter test

Build these. Start from an empty file and use `embed` from [code/embed.py](code/embed.py).

1. Embed ten sentences of your own and search them. Add the opposite of one of them and see where it ranks.
2. Write a chunker that cuts a Markdown file at its headings and puts the heading path in front of each chunk.
3. Print 50 random chunks from your own documents. Find one that means something different when read alone, and write the rule that fixes it.
4. Write `sync`: hash each chunk, embed only what is new, delete what is gone. Test it by editing one page and deleting another.
5. Write 20 questions with known pages and count how many are in the first five results. Change the chunk size and count again.
6. Move your store to Postgres with pgvector, with no index. Check that the results are the same as your matrix gives.

## Running the code

Nothing here calls a paid API or needs a key. The first run downloads the handbook (under 1 MB) and the model (67 MB).

```bash
CODE=book/part-2-retrieval/01-embeddings-and-vector-search/code

# Download the handbook pages, once
uv run $CODE/fetch_handbook.py

# Search the handbook. The first run embeds 4,296 chunks: about two minutes
uv run $CODE/search.py "Can I promise a customer a refund?"

# What scores mean: near, unrelated and opposite sentences
uv run $CODE/what_scores_mean.py

# Text past the limit is dropped, and a cut that reverses the meaning
uv run $CODE/truncation.py
uv run $CODE/opposite.py

# The small vector store, the timing by size, and the approximate index
uv run $CODE/store.py
uv run $CODE/brute_force.py
uv run $CODE/approximate.py
```

Vectors are kept in `data/cache/`, so later runs take seconds. Timings are from one laptop. The folder also has `similarity_from_scratch.py` (search by counting words, with no model), `measure.py` (60 test questions against several ways of cutting) and `cost.py` (the arithmetic for larger archives).

## Sources

All read in December 2026.

- The documents: [GitLab, Support handbook](https://handbook.gitlab.com/handbook/support/), from [its public repository](https://gitlab.com/gitlab-com/content-sites/handbook) at commit `98290013`, used under the [Creative Commons BY-SA 4.0 licence](https://creativecommons.org/licenses/by-sa/4.0/)
- No embedding model from Anthropic, and the 200,000-token rule of thumb: [Anthropic, embeddings](https://platform.claude.com/docs/en/build-with-claude/embeddings) and ["Introducing Contextual Retrieval", September 19, 2024](https://www.anthropic.com/news/contextual-retrieval)
- The embedding model: [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5). The library that runs it: [fastembed](https://github.com/qdrant/fastembed)
- Exact search by default, HNSW and the 2,000-number limit: [pgvector, README](https://github.com/pgvector/pgvector)
- Retirement of an embedding model: [Google, Gemini API deprecations](https://ai.google.dev/gemini-api/docs/deprecations)
- The price used in the arithmetic: [MongoDB, Voyage AI billing](https://www.mongodb.com/docs/voyageai/management/billing/)
- Text rebuilt from vectors: [Morris, Kuleshov, Shmatikov and Rush, "Text Embeddings Reveal (Almost) As Much As Text", 2023](https://arxiv.org/abs/2310.06816)

## What changed

- 2026-12-16: First published.
- 2026-12-27: Fixed errors found in review.
- 2026-12-28: Rewritten around the system: the two paths, then each part with its code, then what changes as it grows. The experiment write-ups are gone; their scripts are still in `code/`.
