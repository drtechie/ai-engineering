# Design: question answering over a large policy and contract archive

Chapter 7 built RAG over one handbook that everyone may read. Now a company wants the same thing over its whole archive: 400,000 signed contracts and a few thousand policy pages. Many documents look alike, most people may read only some of them, and old versions were never deleted.

![The archive assistant and what surrounds it. Lawyers, buyers, sales and finance ask questions in a web app. The assistant reads documents from the contract store and the policy wiki, gets the asker's identity and permissions from the company's login system, and calls an embedding model and a small language model](images/context.svg)

The box in the middle is what we design here. I built a slice of it and ran it on 510 real contracts and two yearly copies of GitLab's handbook. In the diagrams, a dashed outline marks a part I did not build.

## What it must do

| Requirement | Target | Why it shapes the design |
|---|---|---|
| Answer from the right document | The contract the question names, and no other | Hundreds of contracts contain nearly the same clause |
| Show nothing the asker may not read | Zero, including by the way it refuses | An answer shown to the wrong person cannot be taken back |
| Answer from the version in force | Unless the question is about the past | The archive keeps superseded policies |
| Say when it does not know | Always the same sentence | A missing answer costs ten minutes; a wrong one can cost money |
| Be fast and cheap | 95% under 5 s; under $1,000 a month for models | 20,000 questions a day from 3,000 people |

The first three are new. Chapter 7's pipeline asks only "is this text similar to the question?" An archive needs three more questions answered: *whose document is it, may this person see it, and is it still true?* None of them can be answered from the text of a chunk.

## The components

So the design adds one part to RAG, and most of this chapter follows from it: a **register**. A law office keeps one too. It is a table with one row per document that says what it is, who signed it, when, who may read it, and whether it is in force.

![The components. Filing side: document sources feed a queue, a filing worker reads each document, writes a row in the register and chunks in the index. A permission sync copies readers into the register. Answering side: the web app calls the answer service, which asks the register who may read what and which contract is named, searches the index inside that set, calls the small model, checks the reply and writes a log line](images/components.svg)

**Filing** runs in the background.

- **File queue.** Every new or changed document becomes a job. If the model provider is down, jobs wait and nothing is lost.
- **Filing worker.** Extracts the text, fills in the register row with a small model, cuts the document into chunks, embeds them, and writes both stores. It can be run twice on the same document without harm, because rows are replaced by key.
- **ACL sync.** An access control list (ACL) says who may read a document. The company's real permissions live elsewhere. This job copies them, and it runs far more often than filing does.

**The stores** are two sets of tables. One Postgres database with the pgvector extension can hold both to start with, which means a document's row and its chunks change in one transaction.

**Answering** has four steps, and only one of them calls a language model.

1. **Scope.** Work out which documents this question may touch. This is plain code reading the register.
2. **Search.** Chapter 6's hybrid search, inside that scope.
3. **Answer.** Chapter 7's grounded prompt, with the reply as a record: `found`, `source`, `quote`, `answer`.
4. **Check.** Plain code again. Is the quote in the excerpt it names? Is that excerpt from the contract that was asked about?

That split is the most important idea in the design. *Every decision about what a person may see is made by code, before the model is called.* The model only reads what is left.

## How a contract gets in

![Filing one contract. The text is extracted and checked. A small model reads the beginning and the end and fills in title, parties and date. The contract is cut into about 54 chunks. The register line is put in front of every chunk, and each is embedded and stored](images/filing.svg)

Look at the chunk in the middle. In the contract itself it says only this:

```text
6.9      Governing Law.  This Agreement is to be construed according to
the laws of the State of Illinois.
```

Whose agreement? The chunk does not say, and the archive holds hundreds like it. A question names a party *and* a clause, and in a contract those two are on different pages. So plain hybrid search found the right contract and then the wrong pages of it: the right clause was among its first 20 chunks for only 39% of our test questions.

The fix is the orange text. The register row, written as one line, goes in front of every chunk of that contract before it is embedded:

```python
@property
def line(self) -> str:
    """The record as one line, to put in front of each chunk of the contract."""
    between = " and ".join(self.parties) or "parties not named"
    return f"{self.title or 'Agreement'} between {between}" + (f", {self.date}" if self.date else "")
```

Now one chunk can match both halves of the question, and 39% became 88%. It costs one small model call per document, about 16 cents for our 510 contracts. If you take one trick from this chapter into your own RAG system, take this one: **every chunk should say what document it belongs to.**

The model reads only the first 5,000 and last 1,500 characters, because that is where a contract states its title, parties and date. It fills in a schema (chapter 3), and it is not always right. Three of our 510 contracts ended up with no party, so no question naming a party will ever find them. In production, send rows like that to a person.

## What happens to one question

A buyer in the supply department asks: "Which law governs our distributor agreement with Electric City?"

![One question, in order. The web app sends the question with the asker's login. The service asks the register which documents this person may read and which contract the question names. It searches the index inside that one contract, sends 20 excerpts to the small model, checks that the quote is in the excerpt and from the right contract, and returns the answer. The search takes 0.05 seconds and the model 1.4](images/sequence.svg)

This is the code for it, from [code/service.py](code/service.py), with the log fields left out:

```python
def serve(asker: str, question: str) -> dict:
    index, may = archive(True), readable(asker)
    about = named(question)
    if about and not about & may:
        return {"reply": REFUSED, "checks": "refused before the search"}
    found = [index.chunks[p] for p in index.search(question, (about & may) or may)[:K]]
    reply = answer(question, found)
    data, source = reply["data"], cited(reply, found)
    if not data["found"] or source is None:
        return {"reply": NOTHING, "checks": "the model found no answer"}
    if not quoted(reply, found):
        return {"reply": NOTHING, "checks": "the quote is not in the excerpt it names"}
    if about and source.page not in about:
        return {"reply": NOTHING, "checks": "the quote comes from a contract the question did not name"}
    return {"reply": data["answer"], "quote": data["quote"], "source": source.heading}
```

`may` is the set of contracts this person can read. `about` is the set the question names. The search is given `(about & may) or may`: the named contracts that are readable, or else everything readable. No path passes it anything outside `may`, and you can verify that by reading one line.

The buyer gets this:

```text
The Distributor Agreement is governed by the laws of the State of Illinois,
per its Governing Law clause in Section 6.9.

  "6.9      Governing Law.  This Agreement is to be construed according to
   the laws          of the State of Illinois."
  Distributor Agreement between Electric City Corp. and Electric City of
  Illinois LLC, 1999-09-07
```

Someone in the corporate department asks the same question and gets this, without any search or model call:

```text
Nothing among the documents you may read answers this.
```

> [!WARNING]
> **Gotcha**
> `REFUSED` and `NOTHING` are the same sentence, and they must be. My first version said "No contract by that name is among those you may read" for one case and something else for the other. By comparing the two, anyone could find out which contracts exist. Timing still leaks a little: a refusal comes back at once, and a search takes over a second.

## The data model

![The data model. A document has many versions and many readers. A version has many chunks. An answer log row points at the version and chunk it quoted. The filter reads the columns document readers and version valid_to](images/data-model.svg)

- **Permissions are not on the chunk.** They sit in `reader`, one row per document and group. When someone's access changes, one small row changes. If you copy the reader list onto every chunk, one change means 54 updates for one contract.
- **`valid_to` makes "in force" a fact.** It is empty for the current version. A new policy version sets it on the old one. A question about the past changes the filter and leaves the prompt alone.
- **`embed_model` is on every chunk,** because vectors from two models cannot be compared (chapter 5).
- **`answer_log` stores the scope,** so that you can later answer "why could this person see that?"

In Postgres, the vector half of the search would look like this. My slice does the same with sets in Python, so treat this query as a sketch that I have not run:

```sql
SELECT c.id, c.text
FROM chunk c
JOIN version v ON v.id = c.version_id
WHERE v.valid_to IS NULL                                   -- in force
  AND EXISTS (SELECT 1 FROM reader r
              WHERE r.document_id = v.document_id
                AND r.group_id = ANY($1))                  -- readable by the asker's groups
  AND ($2::bigint[] IS NULL OR v.document_id = ANY($2))    -- the contract named, if any
ORDER BY c.embedding <=> $3                                -- cosine distance to the question
LIMIT 100;
```

## The decisions

### Filter before the search

There are two places to apply permissions, and they look equivalent.

![Filter after the search, or before. After: the search returns the 20 best chunks of the whole archive, the filter removes the ones this person may not read, and often none are left. Before: the filter first keeps only the documents this person may read, and the search returns 20 chunks from those](images/filter.svg)

**Chosen:** before. We tested general questions ("What audit rights do our agreements give?") from people who may read five contracts. With the filter after the search, three times in four the model received nothing, although those five contracts held an answer.

The stronger reason is what happens on a bad day. With the filter after, forbidden text is fetched on every question, and one line of code stands between it and the prompt.

**What would change it:** nothing, for permissions.

### Look the contract up, even though search finds it

**Options:** trust the search to find the named contract, or find it in the register first and search inside it.

**Chosen:** look it up. This did *not* make answers more accurate, because the line on every chunk had already done that job. It earns its place in other ways. The service can refuse before searching. The check step can reject a quote from any other contract. And a question that names a contract searches 54 chunks, not 21.6 million.

**What it costs:** a wrong match hides the right contract completely, which happened for 3 of 225 questions.

**What would change it:** a supplier with forty agreements. Then the name matches many contracts and the service has to ask which one.

### Keep old versions out of the search

**Options:** index everything and tell the model that the newest wins, or search only what is in force.

**Chosen:** search only what is in force. With both yearly copies of the handbook in the index, the answers gave last year's rule about as often as this year's. Putting a date on each excerpt and a rule in the prompt helped, and the old rule still won one time in six. A rule in a prompt is a request. A `WHERE` clause is not.

**What would change it:** contract amendments. An amendment replaces one clause and leaves the rest in force, so "current only" does not work on whole documents. I have not solved that here.

### Send counting questions somewhere else

"How many of our contracts are under New York law?" looks like any other question. The search dutifully returned 20 New York clauses from 20 contracts, and the model reported 20. The real number was about a hundred.

No prompt fixes this. The question is about every document, and retrieval returns a few passages. The answer belongs in the register.

![Two kinds of question. One about a document goes to search and the small model. One about all documents, such as how many contracts are under New York law, goes to a query over the register](images/routes.svg)

I added a `governing_law` column by running the search inside each contract and having the small model write down the law. That took 510 calls and eight cents. The count is then one line of SQL. It came to 89 against a labeled 100, so the column still needs work, but its errors can be found and fixed one row at a time.

I did not build the router that tells the two kinds apart. Letting a model query a table is tool use, which is Part 3.

### Use the small model

**Chosen:** the small model for filing and for answering. In chapter 7 a model 45 times the price did no better at reading one fact from one passage. I did not repeat that test on contracts, so test it before you rely on it. **What would change it:** questions that need two clauses weighed against each other.

## How it fails

![Where each step can fail and what happens then. Filing: scan is unreadable; flag it and list it for a person. Permission copy: asker has just changed teams; ask the source again for the document quoted. Look-up: name matches no contract; search everything the asker may read. Look-up: name matches forty contracts; ask which one. Search: index is down; say so. Model: slow, down, or reply cut off; retry once, then list the excerpts found. Check: quote is not in the excerpt; the fixed refusal. Answer: pasted into a shared chat; outside our control, cache per person only](images/failures.svg)

Four of these deserve more than a row.

**The permission copy is stale.** The filter reads a copy, so someone who changed teams on Monday keeps their old access until the next sync. Two things narrow the gap: sync permissions often, since each change is one small row, and ask the source system again about the one document you are about to quote. A document with unknown readers is readable by nobody.

**The permissions were wrong all along.** In 2024, companies that switched on Microsoft 365 Copilot found employees reading executives' email and HR files. Nothing was hacked. The files had been shared with everyone for years, and nobody had noticed because nobody could find them. A good search removes that accident. Before launch, list the documents that everyone may read and have someone look at the list.

**The scan is unreadable.** Thirty years of archives contain bad scans and faxes. Their chunks are noise, the search never returns them, and the service truthfully says it found nothing. The only place to catch this is filing: measure the share of real words and set `text_ok` to false. I would build this before most of what I did build.

**The contract contains instructions.** A counterparty's contract goes into our prompt, and a sentence in it could address the model. Here the model can do nothing except write, and its quote is checked. That is all the protection this design has. Part 4 goes further.

## What changes with size

You do not build the 400,000-contract version first. The logic stays the same at every size. What changes is where the chunks live.

![How the design changes with size. A thousand chunks: a matrix in memory in one process. One million chunks: Postgres with pgvector, exact search inside the filter, 30 milliseconds and 1.5 gigabytes. Twenty-two million chunks: one partition and one approximate index for each department, 33 gigabytes of vectors, with exact search kept for a question that names its contract](images/scaling.svg)

The jump to the third column is the hard one. An **approximate index** such as HNSW is fast because it looks at only part of the vectors, and it works badly with a filter that rules most of them out. The pgvector documentation suggests partial indexes when a filter has a few distinct values, and partitioning when it has many. Departments fit that well. Before trusting any approximate index, compare its results with an exact search on a few hundred questions.

The arithmetic behind the third column, from [code/estimate.py](code/estimate.py):

```text
chunks     400,000 contracts × 54               = 21.6 million
memory     21.6 million × 384 numbers × 4 bytes = 33 GB, before the index's own overhead
filing     400,000 small-model calls            = $123, once
           4.9 billion tokens embedded          = $296, once, with a hosted model
answering  20,000 a day × (7,748 in, 169 out)   = $17 a day, $516 a month
```

The models are cheap. If an answer saves ten minutes of opening PDFs, which is my guess, 20,000 answers a day save more than 3,000 hours. So spend effort where a mistake is expensive: permissions, versions and checks. Answer time was 2.2 seconds or less for 95 in 100 model calls on the slice, which leaves room inside the 5-second target.

## How good was it?

On 214 questions about contracts that I had not used while building it, asked by people allowed to read them, the slice answered 69% correctly, declined 19%, and got 13% wrong (rounded, so they add up to 101). Asked by people who were *not* allowed, it refused or found nothing every time.

Treat the 13% with care. A model did the grading, some of the "wrong" answers quoted the right clause, and no lawyer looked at any of them. Before a real launch, people who read contracts for a living have to grade a few hundred answers. Part 4 covers how to use their time well.

> [!TIP]
> **Quick takeaway**
> Decide what the search may see before it searches: which document, readable by whom, in force or not. Keep those facts in a register, one row per document, and put that row in front of every chunk. Let code make those decisions and let the model do the reading.

## Chapter test

1. Draw the four answering steps. Mark which ones call a model and which one decides what a person may see.
2. In `serve`, change the search to receive `about or may`. Who can now read what they should not? Write a test that catches it.
3. Take a RAG system you know. Which facts about a document are missing from its chunks? Write the line you would put in front of them.
4. A new version of a policy is published. List every row that changes in the data model, in order.
5. Redo the memory estimate for 1,024-number vectors and for an archive twice the size.
6. Design the "which one?" step: a supplier has forty agreements. What does the service show, and what must it not show?

## Running the code

You need an Anthropic API key in a `.env` file at the repo root. The first run embeds 27,509 chunks, which took my laptop about 23 minutes, and makes 510 register calls, which cost 16 cents.

```bash
CODE=book/part-2-retrieval/04-design-policy-archive-qa/code

# Download the 510 contracts
uv run $CODE/fetch_contracts.py

# Fill in the register: title, parties and date for each contract
uv run --env-file .env $CODE/register.py

# One question end to end: who is asking, then the question
uv run --env-file .env $CODE/service.py supply "Which law governs our distributor agreement with Electric City?"
uv run --env-file .env $CODE/service.py corporate "Which law governs our distributor agreement with Electric City?"

# The arithmetic for the full archive. Calls no model
uv run $CODE/estimate.py
```

The folder also holds the scripts behind the numbers above: `wrong_contract.py` (the line on every chunk), `permissions.py` (filter before or after), `versions.py` (old and new handbook), `counting.py` (New York law) and `held_back.py` (the final score). Running all of them costs two to three dollars.

## Sources

All read in December 2026.

- The contracts: [Hendrycks, Burns, Chen and Ball, "CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review", 2021](https://arxiv.org/abs/2103.06268), published under CC BY 4.0 by [the Atticus Project](https://www.atticusprojectai.org/cuad)
- The handbook, both copies: [GitLab, The Handbook](https://handbook.gitlab.com), CC BY-SA 4.0
- Copilot and overshared files: [Ashley Stewart, "Microsoft's Copilot has an oversharing problem", Business Insider, November 21, 2024](https://www.businessinsider.com/microsoft-copilot-oversharing-problem-fix-customers-2024-11), which quotes unnamed Microsoft employees, and [Microsoft Learn on Copilot's data protection](https://learn.microsoft.com/en-us/copilot/microsoft-365/microsoft-365-copilot-architecture-data-protection-auditing)
- A line of context in front of each chunk: [Reuter and others, "Towards Reliable Retrieval in RAG Systems for Large Legal Datasets", 2025](https://arxiv.org/abs/2510.06999), and [Anthropic, "Introducing Contextual Retrieval", 2024](https://www.anthropic.com/research/contextual-retrieval)
- Filters, partial indexes and partitioning: [pgvector README](https://github.com/pgvector/pgvector#filtering)
- Filtering before the search, from a company that does this for law firms: [Harvey, "How Harvey Secures Embeddings at Scale", April 30, 2026](https://www.harvey.ai/blog/how-harvey-secures-embeddings-at-scale)
- Permissions updated without re-embedding: [Notion, "Two years of vector search at Notion", February 19, 2026](https://www.notion.com/blog/two-years-of-vector-search-at-notion)

## What changed

- 2026-12-27: First published.
- 2026-12-28: Rewritten as a system design, with diagrams for the context, components, filing, one request, data model, failures and scaling. The experiment write-ups are gone; their scripts are still in `code/`.
