# Better retrieval

Chapter 5 built a search that turns text into vectors and returns the closest chunks. It found exact strings and plain questions well, and it found questions asked in other words than the page badly. This chapter adds the things people reach for next: a second search that matches words and a way to merge the two result lists, filters, a slower model that reorders the best candidates, and a language model that rewrites the question before we search.

Every one of them is added to the same pipeline and measured on the same questions. Each one helped something. Merging, re-ranking and rewriting each made something else worse as well, and the tables show where.

## Two searches, bolted together

Instacart runs search for grocery shopping. In May 2025 its engineers wrote up how that search had changed over several years, and the account covers most of this chapter in order.

They began with keyword search, and described its limit with an example:

> "For example, a specific query like "pesto pasta sauce 8oz" is best served by keyword retrieval while a more ambiguous query like "healthy foods" is better served by semantic search."

So they added a second search, by embeddings, as a separate service next to the first, and merged the two result lists in their application code. They report that this "yielded significant improvements in overall search quality". They also report what it cost them. The vector service could not narrow a search to, say, the products one shop has in stock. So they asked it for far more results than they needed and threw away the ones that did not qualify:

> "This resulted in some relevant documents not being fetched and was also wasteful from a system resources perspective."

And two systems held two copies of the data, which, they write, "led to inconsistencies". In the end they moved both searches into one database, where the stock filter is applied as part of the search. In a test on live users:

> "We saw a 6% drop in the number of searches with zero results due to better recall."

A caution on that number. It compares two searches in one engine against two searches in two engines. It is not keyword search against hybrid search, and the post gives no figure for that first step.

What I take from the story is its shape. A second search helped. Merging the two brought new problems. The filter mattered as much as either search, and where it was applied decided whether products went missing. We will meet all three on our own handbook.

## Where chapter 5 left us

We keep the documents, the model and the code of chapter 5: GitLab's public support handbook, 311 pages, cut at headings into chunks of up to 256 tokens, embedded with the small model `BAAI/bge-small-en-v1.5`, and searched by comparing the question's vector with every chunk's.

One change. Chapter 5 found a chunk that began with a list of things to do, cut off from the line above it that said "Do not:". The repair, keeping a line that ends in a colon with the list it introduces, was left as an option. From here on it is switched on, which makes 4,308 chunks where there were 4,296.

[code/pipeline.py](code/pipeline.py) holds the parts every script shares. It also fixes one idea for the whole chapter: a search method is a function from a question to a list of chunk positions, best first.

```python
def by_meaning(question: str) -> list[int]:
    """Chapter 5's search: every chunk, ordered by cosine similarity to the question."""
    scores = vectors() @ embed([question])[0]
    return np.argsort(scores)[::-1].tolist()
```

Everything below takes such lists and returns such lists. That is what lets us stack the steps in any order and measure each stack the same way.

## More questions, and half of them locked away

Chapter 5 had 60 test questions. That was enough to see that paraphrases fail. It is not enough to compare several techniques, when one question is worth 1.7 points. It also had a flaw that I pointed out then: the paraphrased questions were written to avoid the page's words on purpose, so they are harder than real ones, and there was nothing in the set that looked like an ordinary question.

So the set is now 150 questions ([code/questions.json](code/questions.json)). The 90 new ones were drafted the same way, by a language model reading the pages, with every answer passage checked by script to appear on its own page and on no other. They include a fifth kind, **natural**: written the way a support engineer would type it, with no rule about wording.

```text
should I STAR a ticket that still has hours left on the SLA
incident.io API key: one per person or one per tool?
Customer wants to record our call and I'm not comfortable with that. What should I do?
```

There is a second change, and it matters more than the size. In this chapter we will choose things: how many candidates to re-rank, which rewriting prompt, which steps to keep. Each choice is made by looking at scores. If we then report those same scores, we report how well we fitted our choices to these particular questions. The standard textbook on search, by Manning, Raghavan and Schütze, is blunt about it:

> "It is wrong to report results on a test collection which were obtained by tuning these parameters to maximize performance on that collection."

Their remedy is to tune on one set of questions and report on another. [code/questions.py](code/questions.py) deals the questions of each kind into two piles:

```text
150 questions on 143 pages, each passage found once, on its own page

kind            all  tuning  held back
natural          25      13         12
same-words       30      15         15
paraphrase       40      20         20
identifier       35      18         17
exception        20      10         10
                150      76         74
```

The 76 **tuning** questions are for looking at as often as we like. The 74 **held-back** questions are scored once, near the end of the chapter, after every choice is fixed. Every table until then is on the tuning questions. With 76 questions, one question is 1.3 points, and one paraphrased question is 5 points of its own row. Keep that in mind at every small difference.

The questions were split one by one, not page by page. Seven pages have two questions each, and for two of them one question went to each pile, so the held-back set is not quite unseen: two of its answers sit on pages the tuning questions also point at. That is small next to 74 questions, but a stricter split deals out pages, not questions.

## Search by words: BM25

Chapter 5 ended with a clue. A search that only counted words, with no model, found more of the exact-string questions than the embedding model did. Counting words has been the main way to search text for decades, and its standard form is called **BM25**. It came out of research in the 1970s and 1980s, and Lucene's documentation credits a 1994 paper with introducing it. Lucene and Elasticsearch, two of the most widely used search engines, still use it by default.

A search that matches words is called **keyword** or **lexical** search. BM25 is chapter 5's weighted word count with two repairs.

Start from what we had. Each word of the question gives points to every chunk that contains it, and a rare word gives more points than a common one. How rare a word is, measured over all chunks, is its **inverse document frequency**. Here it is for one question, from [code/bm25.py](code/bm25.py):

```text
What is the "customer_log_requests" ticket tag for?

how rare each word of the question is (chunks that contain it, weight):
  customer_log_requests        1   7.96
  tag                         62   4.23
  what                       458   2.24
  ticket                     969   1.49
  is                        1930   0.80
  for                       2497   0.55
  the                       3392   0.24

BM25 score, and the chunk:
 14.1  Log and audit requests > Log requests for GitLab.com > What we can provide
 11.3  How to Perform CMOC Duties > Incident Management > **Stage 2: Manage** > Zendesk Tag
```

One chunk in 4,308 contains `customer_log_requests`, so that word is worth 7.96. The word "the" is in 3,392 chunks and is worth 0.24. Nobody had to write a list of words to ignore. The counting does it. The formula our code uses is `log(1 + (N - n + 0.5) / (n + 0.5))`, where `N` is the number of chunks and `n` the number that contain the word: for `customer_log_requests`, `log(1 + 4,307.5 / 1.5)` = 7.96.

**The first repair** is about repeats. A chunk that says "ticket" ten times is probably more about tickets than a chunk that says it once, but not ten times more. BM25 squashes the count: the first occurrence counts for a lot, the second for less, and soon more repeats add almost nothing. A setting called `k1` says how soon.

**The second repair** is about length. A long chunk contains more words, so it matches more questions by chance. BM25 judges each count against the chunk's length compared with the average chunk. A setting called `b` says how strongly.

```python
def scores(self, question: str) -> dict[int, float]:
    """A BM25 score for every chunk that shares at least one word with the question."""
    found: dict[int, float] = {}
    for word in set(words(question)):
        rarity = self.rarity(word)
        for position in self.holding.get(word, ()):
            count = self.counts[position][word]
            long = self.lengths[position] / self.average
            squashed = count * (K1 + 1) / (count + K1 * (1 - B + B * long))
            found[position] = found.get(position, 0.0) + rarity * squashed
    return found
```

`self.holding` maps each word to the chunks that contain it. This is an **inverted index**, and it is how keyword search stays fast on large collections: a question touches only the chunks that share a word with it, and its rare words touch very few. On our small handbook one search takes about 3 milliseconds in plain Python.

> [!WARNING]
> **Gotcha**
> BM25 is not one fixed formula. Lucene and Elasticsearch use `k1` = 1.2. Two widely used Python libraries use 1.5, and the libraries differ in how they compute rarity too. How the text is split into words matters at least as much: our splitter keeps `customer_log_requests` and `#support_leadership` in one piece, and a splitter that breaks at every underscore would not find them as strings. Two systems that both say "BM25" can rank differently. Note which one you measured.

Our code uses 1.2 and 0.75, Lucene's values, and I did not tune them.

Now the two searches side by side, from [code/hybrid.py](code/hybrid.py). The first three columns are recall at 1, 5 and 10: the share of questions whose answer is in the first result, the first five, the first ten.

```text
                             @1   @5  @10   MRR        natural  same-words  paraphrase  identifier   exception
                                                                               (answer in the top 10, by kind)
by meaning (chapter 5)      53%  72%  78%  0.62            85%        100%         40%         89%         90%
by words (BM25)             55%  68%  70%  0.61            77%        100%          5%        100%         90%
```

Overall they are close. Underneath they are different searches. BM25 found every question that quotes an exact string, where the model missed two. And BM25 found one paraphrased question in twenty, where the model found eight. This is Instacart's example on our own data: "pesto pasta sauce 8oz" for one, "healthy foods" for the other.

One of the strings the model missed:

```text
How many ASEs have to be out at once before I must tag the ASE manager in
"#support_assigned-support-eng" ahead of booking leave?

  by meaning: the answer is result 28        by words: the answer is result 1
```

To BM25, that channel name is a word that two chunks in four thousand contain. My guess at the other side is that to the embedding model it is a few odd tokens among many.

## Merging two lists

We have two lists and want one. The obvious way is to add the two scores of each chunk. The trouble is the units. Cosine similarities for our model sit in a narrow band: the tenth result for our tuning questions scores between 0.63 and 0.79. BM25 scores have no ceiling: the top result above scored 14.1, and the top result for a longer question can score 40 or more. Add them up and BM25 decides everything. We could rescale both to run from 0 to 1, but then one freak score at the top squeezes all the others together.

The method most systems start with avoids scores altogether. **Reciprocal rank fusion**, or RRF, looks only at the place of each chunk in each list. A chunk gets `1 / (k + place)` from every list it appears in, and the sums are sorted.

![Reciprocal rank fusion of two result lists. Search by meaning returns chunks A, B, C, D in that order. Search by words returns C, A, E, F. Each chunk gets 1 divided by 60 plus its place, from each list it is in. A and C are in both lists and come out on top; A wins because it was first and second, against third and first for C](images/fusion.svg)

```python
def fuse(*orders: list[int], k: int = K, depth: int = DEPTH) -> list[int]:
    """Reciprocal rank fusion of any number of ranked lists."""
    total: dict[int, float] = {}
    for order in orders:
        for place, position in enumerate(order[:depth], 1):
            total[position] = total.get(position, 0.0) + 1 / (k + place)
    return sorted(total, key=lambda position: -total[position])
```

The constant `k` is 60. It comes from the 2009 paper that introduced the method, where the authors tried a range of values in a pilot experiment and reported that 60 "was near-optimal, but that the choice was not critical". A larger `k` flattens the difference between first place and tenth. This `k` is not the `k` of recall@k or of "the top `k` results". It is a constant inside the formula, and the name is a coincidence of the papers. I kept 60 and read each list 100 results deep.

Searching both ways and merging the results is called **hybrid search**.

```text
                             @1   @5  @10   MRR        natural  same-words  paraphrase  identifier   exception
by meaning (chapter 5)      53%  72%  78%  0.62            85%        100%         40%         89%         90%
by words (BM25)             55%  68%  70%  0.61            77%        100%          5%        100%         90%
both, fused                 61%  75%  80%  0.68            92%        100%         30%        100%        100%

answer in the top 10:
  both searches    51
  meaning only      8
  words only        2
  neither          15

found by one search and lost in the merge: 2
```

The fused search is better than either alone on the first result, 61% against 53% and 55%. It keeps all of BM25's exact strings. For the handbook this is a clear gain, for 3 milliseconds and no new model.

Now the paraphrase column. It went down, from 40% to 30%. Two questions that search by meaning had found were lost in the merge. Here is one:

```text
Is it OK to let the assistant write my whole answer and forward it to the client as-is?

  by meaning: result 2      by words: result 305      fused: result 18
```

The page says "Never send a response generated entirely by an LLM." The question shares almost no word with it, so BM25 put it 305th. BM25 still returned a full list, of chunks that happen to contain "answer", "client" and "forward". RRF cannot know that one of its two lists is noise for this question. It rewards chunks that appear in both lists. Seventeen chunks finished ahead of the right one, and fifteen of them were chunks that both searches had returned somewhere in their first hundred.

> [!WARNING]
> **Gotcha**
> Fusion treats its lists as equally trustworthy for every question. When one search has nothing useful to say, its results still push good ones down. Hybrid search is a vote between two opinions. It lifts the questions where the two agree or where one is merely weak, and it costs you on the questions where one of them is wrong. Look at the result by kind of question, not only at the total.

RRF is also not the settled best way to merge. Two search vendors' own benchmarks put it a few percent behind merging rescaled scores, while several other engines ship RRF as their default. One of the two says of its ways of rescaling scores: "Evaluate the techniques against your own data and judgment lists rather than choosing one from these results."

## Filters, and where to put them

The handbook's pages carry a little information that is not their text. Some name a category in the settings block at the top: "GitLab.com", "Handling tickets", "Self-managed". Information about a document, as opposed to its content, is **metadata**. A **filter** uses it to rule chunks in or out before meaning or words are looked at: only this product, only this year, only what this user may read.

There are two places to apply a filter. **After** the search: take the top 10, then drop the ones the filter rejects. **Before** the search: drop the chunks the filter rejects, then let both searches rank only what is left. [code/filters.py](code/filters.py) does both for one question and one category:

```text
How do I resend a license to a customer?
filter: category is "GitLab Self-Managed licenses", 130 chunks

  filter after the top 10:   4 results (dropped: {'(none)': 2, 'CustomersDot': 1, 'Handling tickets': 2, 'On-call': 1})
  filter before the search: 10 results
```

Filtering after the search returned 4 results where 10 were asked for. The other six places had been taken by chunks from other categories, or from pages with no category. With a narrower filter it can return none. This is what Instacart described: fetch too many, discard, and lose relevant items. Fetching more first helps and does not cure it, because you never know how many is enough.

The script then pretends that every question arrives with the right category attached:

```text
40 of 76 tuning questions are answered by a page that has a category.
For those, filtering to the right category:

                            results    @1    @5   @10
no filter                      10.0   60%   75%   80%
filter after the top 10         5.0   65%   80%   80%
filter before the search       10.0   65%   78%   80%

The other 36 tuning questions are answered by a page with no category at all.
Any filter on category hides those answers, whatever the search behind it.
```

A correct filter helped a little: two questions more at the first result, and no more in the top ten. The fused search was already finding most of these. The two ways of filtering scored within one question of each other. What separates them is the second column: filtering afterward handed back five results on average where ten were asked for.

The last two lines of that output are the larger lesson. Of our 4,308 chunks, 1,655 come from pages with no category. A filter on category removes all of them, including the answers to 36 of our 76 questions. And the labels that exist are not tidy: two different categories, "GitLab Self-Managed licenses" and "Self-managed", overlap, and a question about a self-managed license could belong to either.

> [!WARNING]
> **Gotcha**
> A filter is only as good as the labels. A chunk with a missing or misspelled label is not ranked lower. It is gone, and no score records that it was ever a candidate. Before filtering on a field, count how many documents have it and list the distinct values it takes.

Two more things about filters, which this chapter does not measure.

With an approximate index, filtering after the search is the natural thing for the index to do, and it fails in the same way. The pgvector documentation, up to its last version before 1.0, explained that if a filter matches 10% of the rows, then with the HNSW index and its default settings "only 4 rows will match on average". Version 1.0, released this month, changes the default for that index so that it keeps scanning until it has enough results or reaches a limit.

And when the filter is who may see a document, it is no longer about quality. In early 2026 Microsoft confirmed that its Copilot Chat had been summarizing emails labeled confidential, from users' own drafts and sent folders, which a policy was supposed to keep out. By Microsoft's account nobody saw mail they had no right to see. But a label that was meant to exclude documents from retrieval did not exclude them, for weeks. Part 4 returns to this.

## A slower model for the top of the list

An embedding model reads the question alone and each chunk alone. It has to, because the chunks were embedded once, ahead of time, before any question existed. That is what makes vector search fast, and it is also its limit: the model never sees the question and the chunk together.

A **cross-encoder** does. It takes the question and one chunk as a single text, reads them together, and returns one number: how well this chunk answers this question. The models of chapter 5, which encode each text separately, are called **bi-encoders** when the two need telling apart. The Sentence Transformers documentation puts the trade plainly: cross-encoders "achieve higher performance than Bi-Encoders, however, they do not scale well for large datasets". Nothing can be computed ahead of time. At the speed measured below, scoring all 4,308 chunks for one question would take the small model more than a minute on my laptop.

So it is used in two stages. A cheap search fetches a few dozen candidates. The cross-encoder scores only those and reorders them. Used this way it is called a **re-ranker**.

A cross-encoder has a length limit too, and chapter 5's silent cutting applies to it. Both of ours read at most 512 tokens, and the question and the chunk share them. Each counts with its own tokenizer, not the embedding model's: our longest chunk with our longest question is 335 tokens for the small re-ranker and 538 for the larger one, which splits words differently. So for the larger one a single pair in 4,308 loses its end without a warning. Count with the re-ranker's tokenizer, and count the question in.

```python
def reranked(first, name: str = SMALL, candidates: int = CANDIDATES):
    """Turn a search method into one that re-ranks its first `candidates` results."""
    def method(question: str) -> list[int]:
        order = first(question)[:candidates]
        marks = scores(question, [chunks()[position].to_embed(True) for position in order], name)
        return [position for _, position in sorted(zip(marks, order), key=lambda pair: -pair[0])]
    return method
```

[code/rerank.py](code/rerank.py) tries two open models that run on a laptop: a small one of 80 MB, and one of 1 GB from the makers of our embedding model.

```text
76 tuning questions. Each search hands its first 50 chunks to the re-ranker.

                             @1   @5  @10   MRR        natural  same-words  paraphrase  identifier   exception
by meaning (chapter 5)      53%  72%  78%  0.62            85%        100%         40%         89%         90%
meaning, small re-ranker    64%  76%  80%  0.70            92%        100%         30%        100%        100%
meaning, larger re-ranker   64%  76%  79%  0.71            92%        100%         25%        100%        100%
both, fused                 61%  75%  80%  0.68            92%        100%         30%        100%        100%
fused, small re-ranker      66%  75%  80%  0.71            92%        100%         30%        100%        100%
fused, larger re-ranker     63%  74%  78%  0.69            92%        100%         20%        100%        100%
```

The re-ranker did what it is for. On top of plain vector search, the share of questions answered by the very first result went from 53% to 64%. It also recovered the two exact strings the embedding model had missed, with no keyword search at all.

Three other things in that table are less welcome.

It did nothing for the top ten after fusion: 80% before, 80% after. A re-ranker reorders what it is given. An answer that is not among the candidates stays lost.

The paraphrases got worse again, from 40% to 30% and 25%. I have not established why. My guess is that a small re-ranker still leans on words the question and the chunk share, and our paraphrases were built to share none. Here is what the small model put first for a question about what kinds of test question can be built on the e-learning platform:

```text
External Training Recommendations > Quick reference: access methods by platform
```

That chunk is about training and platforms, and it does not answer the question. The right chunk, which says "only single or multi-select answer questions are available", was fifth in the vector search and 41st after re-ranking.

And the model more than ten times the size was not better. Chapter 5 found the same with embedding models.

Then there is time. The same script times the re-ranking of one question's candidates:

```text
  Xenova/ms-marco-MiniLM-L-6-v2     10 chunks      263 ms
  Xenova/ms-marco-MiniLM-L-6-v2     50 chunks     1184 ms
  Xenova/ms-marco-MiniLM-L-6-v2    100 chunks     2101 ms
  BAAI/bge-reranker-base            10 chunks     1943 ms
  BAAI/bge-reranker-base            50 chunks     9100 ms
  BAAI/bge-reranker-base           100 chunks    18753 ms
```

Everything before this cost a few milliseconds. The small re-ranker takes about a second for 50 chunks on a laptop CPU, and the larger one nine seconds. On a graphics card or through a hosted service these numbers are far smaller. The shape stays: the time grows with every candidate, and it is spent on every search.

Would more candidates help? The published advice ranges from 10 to 150.

```text
how many candidates to re-rank (fused search, small re-ranker):
candidates    answer among them  in the top 5 after
10                          80%                 79%
20                          83%                 78%
50                          86%                 75%
100                         89%                 78%
```

With 100 candidates the answer is among them for 89% of questions, against 80% with 10. The re-ranker did not turn that into better results: the top five was no better at 100 than at 10. More candidates also means more chunks that look right to the re-ranker and are not. A 2024 study that scaled this up on many datasets found the same and gave such chunks a name, "phantom hits":

> "the best existing rerankers provide initial improvements when scoring progressively more documents, but their effectiveness gradually declines and can even degrade quality beyond a certain limit."

> [!WARNING]
> **Gotcha**
> A re-ranker is a model with its own training and its own blind spots, and it has the last word on the order. It can push a right answer down as easily as pull one up. Measure the top of the list before and after, by kind of question. And measure how many candidates you need: more is slower and was not better here.

## Rewriting the question

Nothing so far has helped the paraphrased questions. Fusion and re-ranking each made them worse. That makes sense: the question and the page use different words, and every tool we have added compares the question's words with the page's, more or less cleverly.

The remaining idea is to change the question. A large language model knows that "Amazon's store" is the AWS Marketplace, and that a phone going off for an urgent case is a page to the engineer on call. We can ask it to rewrite the question before we search. [code/rewrite.py](code/rewrite.py) tries three versions with the small Claude model from Part 1, each with a short prompt kept in [code/prompts/](code/prompts/).

**Rewrite.** One new query, in the words a handbook would use. The prompt says what the handbook is, and to keep every exact string unchanged:

```text
[paraphrase] When my phone goes off for an urgent case, how long have I got before it rolls
             over to the backup person?
      -> on-call urgent ticket page acknowledgement timeout escalation to backup on-call engineer

[identifier] What is the "customer_log_requests" ticket tag for?
      -> customer_log_requests ticket tag purpose
```

**Variants.** Three different queries for one question. We search with the question and with each variant, and fuse all the lists. This is often called multi-query. With the fused search, the fusing happens twice: each of the four queries gets its own fused list of meaning and words, and then those four lists are fused. Each list counts the same, so the question as asked carries a quarter of the weight and the three variants together carry three quarters.

**Imagine.** Ask the model to write the handbook passage that would answer the question, inventing the facts, and search with that passage in place of the question. The idea, known as HyDE, is that an invented answer looks more like the real answer than a question does. Its authors are clear that the text "is not real" and "can contain factual errors". It is used only to search and is never shown to anyone.

```text
                             @1   @5  @10   MRR        natural  same-words  paraphrase  identifier   exception
by meaning (chapter 5)      53%  72%  78%  0.62            85%        100%         40%         89%         90%
meaning, rewritten          45%  79%  84%  0.58            85%        100%         65%         89%         90%
meaning, imagined answer    41%  74%  78%  0.55            85%         93%         55%         83%         80%
both, fused                 61%  75%  80%  0.68            92%        100%         30%        100%        100%
fused, rewritten            53%  76%  82%  0.64            85%        100%         45%         94%        100%
fused, original + rewrite   63%  78%  84%  0.71            85%        100%         50%        100%        100%
fused, three variants       61%  79%  86%  0.70            92%        100%         55%        100%         90%
fused, imagined answer      55%  78%  82%  0.65            85%         93%         55%        100%         80%
```

The paraphrase column finally moves. Rewriting the question took vector search from 40% to 65%.

Look at the first column of the same row, though. The share of questions answered by the first result fell from 53% to 45%. The rewrite helps the questions that were worded unlike the handbook and harms others. The losses were not where I expected. Questions in the page's own words did not suffer. The exception questions did: eight had their answer first before the rewrite, and four after. The identifier and natural questions lost two each. My guess at the reason: a rewrite such as "ticket tag purpose" drops the small words, and in an exception question the small words, "not", "unless", "without", are the question. A study of this across many models and datasets reached the same conclusion, that expansion "improves scores for weaker models, but generally harms stronger models", and suggested why: the added words bring in "additional noise that makes it difficult to discern between the top relevant documents".

The repair is in the rows below the fused search. Do not replace the question. Search with the original and the rewrite, and fuse. Against the fused search, the first result is then no worse, 63% against 61%, and the paraphrases rise from 30% to 50%. Three variants were level with that: one question better in the top ten, two worse at the first result.

The imagined answer did not earn its extra cost. With vector search alone it had the worst first-result score of the rows, and it was the only method that lost same-words questions. It lost exception questions too. I did not look into why. One guess is that an invented passage states a rule with confidence, and our exception questions ask about the cases where the rule does not hold. Our version is also simpler than the original method, which invents several passages and averages their vectors.

What it costs:

```text
what each kind of call costs (per question):
  rewrite      76 calls     230 in    24 out   $0.035 per 1,000 questions   typical 1.3 s
  variants     76 calls     201 in    80 out   $0.060 per 1,000 questions   typical 1.3 s
  imagine      76 calls     201 in   127 out   $0.084 per 1,000 questions   typical 1.7 s
```

Six cents for a thousand searches. The money is nothing. The 1.3 seconds is the cost, added in front of every search, with the model's thinking turned off to keep it that short.

> [!WARNING]
> **Gotcha**
> A rewritten question is a different question. Keep the original in the search and fuse the two, or a rewrite that drifts will lose answers you used to find. Tell the model to leave exact strings alone, and check that it did. Ours did not always: on the tuning questions, `rewrite` turned `"@spt-pod_$name"` into `spt-pod_$name` and `":escalate:"` into plain `escalate`, and both rewrites still read as sensible queries. [code/rewrite.py](code/rewrite.py) now prints a warning when a quoted string does not survive. Log both the question and the rewrite, because when a search goes wrong you will need to know which one was searched.

## Putting it together

[code/combine.py](code/combine.py) stacks the steps, still on the tuning questions:

```text
                             @1   @5  @10   MRR        natural  same-words  paraphrase  identifier   exception
by meaning (chapter 5)      53%  72%  78%  0.62            85%        100%         40%         89%         90%
+ words, fused              61%  75%  80%  0.68            92%        100%         30%        100%        100%
+ rewrite, fused in         63%  78%  84%  0.71            85%        100%         50%        100%        100%
+ three variants instead    61%  79%  86%  0.70            92%        100%         55%        100%         90%
fused, then re-ranked       66%  75%  80%  0.71            92%        100%         30%        100%        100%
rewrite, then re-ranked     66%  76%  82%  0.71            92%        100%         35%        100%        100%
variants, then re-ranked    66%  76%  83%  0.72           100%        100%         35%        100%        100%
```

I chose the row "variants, then re-ranked". Three rows tie for the best first result, and of those it has the highest MRR, the measure from chapter 5 that rewards putting the answer near the top. The margin is 0.72 against 0.71, which is well inside the noise of 76 questions. I wanted the answer first, and took the row that did that best. The pipeline is this:

![The pipeline this chapter builds, with the time each step takes for one question. A language model writes three variants of the question, about 1.3 seconds. Each of the four questions is searched by meaning and by words, a few thousandths of a second, and its two lists are fused. The four fused lists are fused again into one. A re-ranker reads the question with each of the first 50 chunks, about one second. The top 5 are returned](images/pipeline.svg)

Having chosen, I ran [code/held_back.py](code/held_back.py), once, on the 74 questions that had played no part in any choice.

```text
74 held-back questions. One question is 1.4%.

                             @1   @5  @10   MRR        natural  same-words  paraphrase  identifier   exception
by meaning (chapter 5)      47%  72%  76%  0.57            92%         93%         20%        100%        100%
+ words, fused              58%  72%  74%  0.64            92%        100%         10%        100%        100%
+ three variants            65%  82%  88%  0.73           100%        100%         55%        100%        100%
+ re-ranker (chosen)        72%  78%  82%  0.75            92%        100%         40%        100%        100%
```

![Two charts of the same four pipelines on the 74 held-back questions. First result is the answer: 47% by meaning alone, 58% with word search fused in, 65% with three variants of the question, 72% with a re-ranker. Paraphrased questions with the answer in the top 10: 20%, then 10% with word search fused in, 55% with three variants, and 40% after the re-ranker](images/steps.svg)

The pattern held on questions the pipeline had never been tuned on. The first result is the answer for 72% of questions, up from 47% for chapter 5's search. Paraphrased questions in the top ten went from 20% to 40%, by way of 55%. The main effects seen on the tuning questions appear again: fusion and the re-ranker each raise the first result and push paraphrased answers out, and the variants bring them in. One did not repeat. Fusion had added a little to the top ten on the tuning questions, and here it took a little away.

The numbers themselves moved, some by a lot. Plain vector search found 40% of the tuning paraphrases and 20% of the held-back ones. That is four questions out of twenty, and it is the size of the noise in a test set this small. It is also why the direction of each effect is worth more here than its size.

And the held-back table shows that I chose badly. I picked the pipeline for its first result. But look at the columns for the top five and top ten. The re-ranker lowered both: 82% to 78%, and 88% to 82%. The tuning table said the same, 79% to 76%, and I looked past it. In the next chapter we hand the top five chunks to a language model to write an answer. For that, the row above my choice is the better pipeline: it puts the answer in front of the model more often, and it skips a second of re-ranking.

That is the most useful thing this chapter measured. "Better retrieval" has no meaning until you say what the results are for. If a person will read only the first result, optimize the first result, and a re-ranker earns its second. If a model will read the top five, optimize whether the answer is among the five, and the order inside them matters much less.

What one search costs with everything on:

```text
what one search costs, step by step (typical time on this machine):
  by meaning                               4 ms   no charge, runs here
  by words                                 3 ms   no charge, runs here
  three variants (one model call)       1339 ms   $0.06 per 1,000 searches
  re-rank 50 chunks                      714 ms   no charge, runs here
```

Chapter 5's search answered in 4 milliseconds, counting the embedding of the question. This one takes about two seconds, nearly all of it in the two steps that call a model. The re-ranking time varied between 0.7 and 1.2 seconds from run to run on my laptop. For a support engineer waiting on a search box, two seconds is long. For the service of chapter 4, where a draft takes several seconds anyway, it may not matter. That, too, depends on what the results are for.

## What to try, in what order

Here is an order to try things in, with what each step costs. The first three steps are where our measurements and most published accounts agree.

1. **Build the test set first,** and hold part of it back. Everything below is a guess without it.
2. **Add keyword search and fuse.** Milliseconds, no model, and it raised the first-result score on both sets of questions. Check the questions where the two searches disagree.
3. **Add filters only on labels you have counted.** Apply them before the search or inside it.
4. **Rewrite the question when users and documents use different words,** and keep the original in the search. One model call per search.
5. **Add a re-ranker when the first result matters,** and measure whether it helps at the depth you will use. One slower model call per candidate.

Most published accounts put the re-ranker before query rewriting, and one vendor teaches it first of all. On this handbook, with this small re-ranker, it came last. Yours may differ, which is the point of step 1.

One thing this chapter did not try is changing what is stored. Anthropic has described adding a short piece of context to every chunk before embedding it and before building the keyword index, written by a language model that is shown the whole document, and reported that this with keyword search and a re-ranker cut the share of failed retrievals by 67% on its own test sets. It works on the same gap as query rewriting, from the other side, and it pays its cost once, when the index is built, where rewriting pays on every search.

> [!TIP]
> **Quick takeaway**
> Search by words finds exact strings that search by meaning misses, and merging the two is cheap. A re-ranker improves the first result, and a rewritten question finds pages that use other words. Merging, re-ranking and rewriting each also made some kind of question worse on our handbook. So decide what the results are for, measure by kind of question, and score your final choice on questions you did not tune on.

## Chapter test

Try these without looking back.

- Explain BM25 to a colleague as chapter 5's weighted word count with two repairs. What does each repair fix?
- Why does a question touch only a few chunks in keyword search? What is the structure called?
- Two systems both say they use BM25 and rank the same documents differently. Give two reasons.
- Why can we not simply add a cosine similarity and a BM25 score? How does reciprocal rank fusion get around it?
- A chunk is second in one list and absent from the other. Another is twentieth in both. With `k` = 60, which wins, and what does that tell you about fusion?
- Which kind of question lost most when the rewrite replaced the question, and why might that be?
- Fusing the two searches raised the first-result score and lowered the paraphrase score. Explain both with one mechanism.
- A filter applied after the top 10 returned 4 results. Why, and why does fetching more first not fully solve it?
- 36 of 76 questions were answered by pages with no category. What happens to them under any category filter, and how would you have found out before shipping?
- What does a cross-encoder see that an embedding model does not? Why can it not replace the embedding model?
- Re-ranking 100 candidates was no better than re-ranking 10. Give one reason from our data and one from the published study.
- Replacing the question with a rewrite raised paraphrase recall and lowered the first-result score. What fixed the second without losing the first?
- Why was the invented answer the worst of the three rewriting methods on exception questions?
- I chose a pipeline on the tuning questions. What did the held-back questions confirm, and what mistake of mine did they show?
- For each purpose, say which column of the table you would optimize: a search box for people; five chunks handed to a model; a compliance check that must not miss a document.
- From an empty file: write `fuse`, give it two lists of ten letters, and check the result by hand for three of them.
- Add five natural questions of your own to `questions.json`. Before running anything, predict for each whether keyword search or vector search will rank its answer higher.

## Running the code

Keyword search, fusion, filters and re-ranking run on your machine with no key. The scripts that rewrite questions call the Claude API and need an Anthropic key in a `.env` file at the repo root. One full run of them costs about two cents.

```bash
CODE=book/part-2-retrieval/02-better-retrieval/code

# Download the handbook pages, once (the same pages as chapter 5)
uv run $CODE/fetch_handbook.py

# The 150 questions and how they are split
uv run $CODE/questions.py

# Keyword search on one question, then both searches and their fusion.
# The first run embeds 4,308 chunks: about two minutes
uv run $CODE/bm25.py 'What is the "customer_log_requests" ticket tag for?'
uv run $CODE/hybrid.py

# Filtering before and after the search
uv run $CODE/filters.py

# Re-ranking. Downloads two models (80 MB and 1 GB) and takes several minutes the first time
uv run $CODE/rerank.py

# Rewriting the question with a language model
uv run --env-file .env $CODE/rewrite.py

# The steps stacked, on the tuning questions
uv run --env-file .env $CODE/combine.py

# The final score on the held-back questions
uv run --env-file .env $CODE/held_back.py
```

Vectors, re-ranker scores and the model's rewrites are kept in `data/cache/`, so later runs take seconds and make no API calls. The recall numbers for keyword search, fusion, filters and re-ranking should match mine exactly. The rewriting numbers will differ a little on a fresh run, because the language model does not write the same variants twice. The timings are from one laptop.

## Sources

The documents are the same as in chapter 5: [GitLab's support handbook](https://handbook.gitlab.com/handbook/support/), used under the [Creative Commons BY-SA 4.0 licence](https://creativecommons.org/licenses/by-sa/4.0/). The answer passages in `questions.json` are short quotations from it. The pages below were read in December 2026.

- Instacart's search: [Instacart, "How Instacart Built a Modern Search Infrastructure on Postgres", May 29, 2025](https://company.instacart.com/tech-innovation/how-instacart-built-a-modern-search-infrastructure-on-postgres)
- "It is wrong to report results on a test collection": Manning, Raghavan and Schütze, [*Introduction to Information Retrieval*](https://nlp.stanford.edu/IR-book/html/htmledition/irbook.html), online edition of 2009, the chapter on evaluation, [section 8.1](https://nlp.stanford.edu/IR-book/html/htmledition/information-retrieval-system-evaluation-1.html), read from an Internet Archive copy
- BM25's origin and its settings: [Robertson and Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", 2009](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf), and the [Lucene documentation for BM25](https://lucene.apache.org/core/10_3_0/core/org/apache/lucene/search/similarities/BM25Similarity.html), which gives the 1994 paper and the defaults 1.2 and 0.75
- Reciprocal rank fusion and "near-optimal, but that the choice was not critical": [Cormack, Clarke and Büttcher, "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods", 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- The vendors' fusion comparisons, and "Evaluate the techniques against your own data": [OpenSearch, "Introducing reciprocal rank fusion for hybrid search", February 12, 2025](https://opensearch.org/blog/introducing-reciprocal-rank-fusion-hybrid-search/) and its [documentation](https://docs.opensearch.org/latest/search-plugins/search-pipelines/normalization-processor/), and Weaviate's account of its own fusion default, ["Unlocking the Power of Hybrid Search"](https://weaviate.io/blog/hybrid-search-fusion-algorithms)
- "Only 4 rows will match on average", and the change in version 1.0: the [pgvector README](https://github.com/pgvector/pgvector) at version 0.8.7 and at 1.0.0, released December 8, 2026
- Copilot Chat and confidential email: [The Register, February 18, 2026](https://www.theregister.com/2026/02/18/microsoft_copilot_data_loss_prevention/), which quotes Microsoft's notice and statement. I did not read the notice itself
- Cross-encoders and bi-encoders: [Sentence Transformers documentation](https://sbert.net/examples/cross_encoder/applications/README.html). The two re-rankers: [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2), in the converted copy `Xenova/ms-marco-MiniLM-L-6-v2`, and [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base), run through [fastembed](https://github.com/qdrant/fastembed)
- "Their effectiveness gradually declines" and phantom hits: [Jacob and others, "Drowning in Documents: Consequences of Scaling Reranker Inference", 2024](https://arxiv.org/abs/2411.11767)
- The invented answer, "is not real" and "can contain factual errors": [Gao, Ma, Lin and Callan, "Precise Zero-Shot Dense Retrieval without Relevance Labels", 2022](https://arxiv.org/abs/2212.10496)
- "Improves scores for weaker models, but generally harms stronger models" (abstract): [Weller and others, "When do Generative Query and Document Expansions Fail?", 2023](https://arxiv.org/abs/2309.08541)
- Context added to every chunk, and the 67%: [Anthropic, "Introducing Contextual Retrieval", September 19, 2024](https://www.anthropic.com/news/contextual-retrieval)
- The model's price: [Anthropic, pricing](https://platform.claude.com/docs/en/about-claude/pricing)

## What changed

- 2026-12-26: First published.
- 2026-12-27: Fixed errors found in review: the variants timing counts only this chapter's questions again (a later chapter had added one to the shared cache); `rewrite.py` now warns when a rewrite loses a quoted string, and the gotcha names the two it lost; added the rarity formula, the nested fusion and its 1:3 weighting, that fusion's `k` is not top `k`, the two pages shared by the tuning and held-back questions, and the re-rankers' own length limit; clearer docstrings, safer cache writes, and links for the Manning and Weaviate sources.
