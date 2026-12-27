# Embeddings and vector search

A model can only use what is in its prompt. When the answer to a question sits somewhere in a few hundred pages of company documents, something has to find the right paragraph and put it there. This part of the book is about that step, which is called **retrieval**.

This chapter builds the most common way of doing it. We turn every piece of text into a list of numbers, called an **embedding**, in such a way that texts with similar meanings get similar lists. Then finding a paragraph for a question becomes arithmetic: which list is closest to the question's list? We build that search from an empty file, run it on a real company handbook, and then measure how often the closest paragraph is the one that answers the question.

## Similar is not the same as right

In May 2024, researchers at Stanford tested legal research tools from two large legal publishers. These tools do what this part of the book teaches: before the model answers a lawyer's question, the tool searches a database of real cases and statutes, and the model writes its answer from what the search returned. The paper is titled "Hallucination-Free?", after the kind of claim it set out to test. The researchers wrote more than 200 legal questions and checked the answers by hand.

Many answers were wrong, and the paper sorted the wrong answers by likely cause. One cause it named was the search itself:

> "Many failures in the three systems stem from poor retrieval—failing to find the most relevant sources available to address the user's query."

Two of their examples need no legal training. Asked to define the "moral wrong doctrine", one tool built its answer on a source that defines "moral turpitude", which the paper calls "a legal term of art with a seemingly similar but actually unrelated meaning". And when the researchers asked for notable opinions by "Judge Luther A. Wilgarten", a judge they had made up, a tool answered with a real case, *Luther v. Locke*. A footnote gives their guess at why:

> "This retrieval error likely reflects the similarity in the embedding space between "Judge Luther A. Wilgarten" and the terms "judge" (mentioned 9 times in the 900-some word order) and "William Luther," the plaintiff in the case."

Some care is needed here. These products are closed, and the authors say so: "we are not able to clearly identify a single point of failure for each hallucination". The embedding explanation is their inference. These were also test questions, and the paper documents no client who was harmed. I read the preprint and Stanford's summary of it, and not the publishers' replies.

But look at the two examples as a search engineer would. Nothing broke. The search was asked for the text most similar to "moral wrong doctrine" and returned text about moral turpitude, which is similar. It was asked about a judge named Luther and returned a document full of the words "judge" and "Luther". A search by similarity always returns something, and what it returns always looks related.

That is the sentence to carry through this chapter: **the closest text is not always the right text**. We will build the search, and then we will count.

## A handbook too long to send

Chapter 4 ended with a weakness. Our service drafted replies to support tickets, and all the drafting model knew about the company was five sentences per label. A real support team has a handbook, and the right paragraph depends on the ticket.

Why not send the whole handbook with every ticket? Because of what chapter 1 taught us about tokens. The handbook we use in this chapter is about 300,000 words. The tokenizer of our embedding model counts 578,000 tokens in it; another model's tokenizer would give a somewhat different number. In chapter 4 one triage call read 1,106 input tokens. With the handbook attached, every call would read more than five hundred times as much, and at a million tickets a month the bill for the small model would go from a few hundred dollars to tens of thousands. The calls would also be slower, and chapter 1 noted that a model uses a very long prompt less well than a short one.

So we send only the part that matters. The plan has a name, **retrieval-augmented generation**, or RAG: retrieve a few relevant pieces of text, add them to the prompt, generate the answer. This chapter and the next are about the first word. Chapter 7 does the rest.

One note on scale. Anthropic wrote in 2024 that a collection under about 200,000 tokens can simply be put in the prompt whole. Below that size, the simplest retrieval system is none.

## The documents and the test set

Earlier chapters used an invented company. For retrieval we need real documents, with their real mess, so this part of the book uses a public one: the support handbook of GitLab, a company that publishes its internal handbook on the web under a Creative Commons licence.

[code/fetch_handbook.py](code/fetch_handbook.py) downloads the support team's pages as they were on 16 December 2026, and [code/handbook.py](code/handbook.py) loads and counts them:

```text
311 pages, 298,438 words
shortest 0, typical 564, longest 11,105
```

These pages tell a support engineer what to do: when a refund is possible, how to handle a customer who bought the wrong product, who to page in an emergency, what must never be promised. They are written in Markdown and they are not tidy. There are tables, long lists of links, diagrams written as code, pages of eleven thousand words and eight pages with no text at all. That is what a search has to work on.

Now the part that most tutorials skip. Before building anything, we need a way to know whether it works. In chapter 2 that was a set of tickets with the right label for each. Here it is a set of questions with the right passage for each. [code/questions.json](code/questions.json) holds 60 of them:

```text
question  How long is the activation token in a confirmation email valid?
page      workflows/confirmation_emails.md
answer    The activation token in a confirmation email will only be valid for 24 hours.
```

The answer is copied exactly from the page. A search result counts as a hit when the text it returns contains that passage. I did not write these questions by hand. A language model read the handbook and drafted them, and a script then checked every one: the passage must appear on its page, and nowhere else in all 311 pages. Writing test questions from the documents with a model's help is common practice, and it has a known weakness that we will meet in a moment.

The questions come in four kinds:

| Kind | How many | Example |
|---|---|---|
| The page's own words | 15 | How many accounts does each ASE work with? |
| Other words | 20 | Can a customer stack two separately bought keys on the same server? |
| An exact string | 15 | What is the "customer_log_requests" ticket tag for? |
| An exception | 10 | Can a customer claim downtime credits for several months in a single ticket? |

The second kind matters most. The page that answers the example says "Only one license can be used on a GitLab instance at a time". The question says "keys" for licenses and "server" for instance, as a customer might. These 20 questions were written on purpose to share as few words with the page as possible. That makes them harder than most real questions. Keep that in mind when the numbers come.

## Meaning as a list of numbers

Start with the simplest idea that could work, with no model at all. Take five sentences. List every word that appears in them: 34 words. Now each sentence can be written as 34 numbers, one per word, saying how many times that word appears in it.

```text
vocabulary: 34 words, so every sentence becomes 34 numbers
first sentence: [0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1]
```

A list of numbers like this is a **vector**. To compare two vectors we use **cosine similarity**. Think of each vector as an arrow from the origin. Cosine similarity measures the angle between two arrows: 1 when they point the same way, 0 when they have nothing in common. (Counts are never negative, so these scores stay between 0 and 1. For vectors in general, cosine similarity runs from -1 to 1.) In code it is three sums:

```python
def cosine(a: list[float], b: list[float]) -> float:
    """1.0 when two lists point the same way, 0.0 when they share nothing."""
    dot = sum(x * y for x, y in zip(a, b))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))
    if length_a == 0 or length_b == 0:
        return 0.0
    return dot / (length_a * length_b)
```

The first sum, `dot`, is the **dot product**: multiply the two lists position by position and add up. It is large when both lists have large numbers in the same places. Dividing by the two lengths removes the effect of one text simply being longer than the other.

Now we ask two questions and rank the five sentences by their score ([code/similarity_from_scratch.py](code/similarity_from_scratch.py)):

```text
How many days do I have to request a refund?
  0.45  A refund must be requested within 45 days of the purchase.
  0.42  Do not share a customer's email address in a public issue.
  0.20  The trial ends after 30 days.
  0.00  Reset the password from the sign-in page.
  0.00  An invoice can be downloaded from the billing page.

Can I get my money back?
  0.33  An invoice can be downloaded from the billing page.
  0.00  A refund must be requested within 45 days of the purchase.
  0.00  Reset the password from the sign-in page.
  0.00  The trial ends after 30 days.
  0.00  Do not share a customer's email address in a public issue.
```

The first question works, though only just. The sentence about email addresses comes a close second because it shares the words "do" and "a" with the question. Counting words cannot tell an important word from a filler word.

The second question fails completely. "Can I get my money back?" is about refunds, and the refund sentence scores zero, because the two share no word. The sentence that wins does so because both contain "can".

This is the whole problem in small. We want vectors where "money back" and "refund" land close together even though they share no word. Word counts cannot do that. For that we need a model.

## A model that makes the numbers

In chapter 1 we saw that the first thing a language model does is swap each token for a vector, and that the layers after that mix those vectors so that each one comes to reflect its context. An **embedding model** is a small model of the same kind with a different last step. It does not predict a next token. It combines what it has computed into a single vector for the whole text, and returns that.

What makes the vectors useful is the training. The model is shown a very large number of pairs of texts that belong together, such as a question and a passage that answers it, and its weights are adjusted so that the two vectors of a pair come out close and the vectors of unrelated texts come out far apart. Nobody decides what each of the numbers means. Only the distances between vectors are trained.

Chapters 1 to 4 called Claude through an API. Anthropic does not offer an embedding model. Its documentation says so, "Anthropic does not offer its own embedding model", and points to another company's API. For this chapter we use a small open model that runs on a laptop, so the code needs no account and no key. The model is `BAAI/bge-small-en-v1.5`. It has 33 million weights, which is tiny next to a chat model, and it was trained on English only. The `fastembed` library downloads a compressed copy of it (67 MB) and runs it on the CPU. [code/embed.py](code/embed.py) wraps it in one function:

```text
model       BAAI/bge-small-en-v1.5
shape       (1, 384)
first five  -0.0330, -0.0358, 0.0493, -0.0138, -0.0208
length      1.0000
```

One sentence went in and 384 numbers came out. A text of one word and a text of five hundred words both come out as 384 numbers. The last line matters too: the vector has length 1. This model scales every vector to length 1, which means the division in our `cosine` function does nothing, and cosine similarity is just the dot product.

Here are the same five sentences and two questions, scored with these vectors ([code/what_scores_mean.py](code/what_scores_mean.py)):

```text
How many days do I have to request a refund?
  0.85  A refund must be requested within 45 days of the purchase.
  0.59  The trial ends after 30 days.
  0.58  An invoice can be downloaded from the billing page.
  0.50  Do not share a customer's email address in a public issue.
  0.45  Reset the password from the sign-in page.

Can I get my money back?
  0.74  A refund must be requested within 45 days of the purchase.
  0.60  An invoice can be downloaded from the billing page.
  0.55  Do not share a customer's email address in a public issue.
  0.50  Reset the password from the sign-in page.
  0.48  The trial ends after 30 days.
```

![One question, Can I get my money back, scored against five sentences in two ways. Counting shared words gives the sentence about refunds a score of 0.00. An embedding model gives it 0.74, the highest of the five. The model's other four scores lie between 0.48 and 0.60, not near zero](images/scores.svg)

"Can I get my money back?" now finds the refund sentence, with no word in common. The second place is sensible too: an invoice is nearer to money than a password is. This is what people mean by **semantic search**, or search by meaning.

## What the scores do not mean

Look again at the bottom of that list. A password reset scores 0.50 against a question about money. With word counts, unrelated sentences scored 0. Here nothing scores near 0. The same script tries pairs that have nothing to do with each other:

```text
Unrelated sentences
  0.35  The trial ends after 30 days.  |  My cat sleeps on the radiator.
  0.35  Reset the password from the sign-in page.  |  The recipe needs two eggs and a lemon.
  0.40  An invoice can be downloaded from the billing page.  |  The river froze in January.
```

In these few examples, "nothing in common" scores about 0.35 to 0.50 with this model, and a good match about 0.75 to 0.85. Another model has another range. The authors of a different popular model answer the question "Why does the cosine similarity scores distribute around 0.7 to 1.0?" on its page, and their answer ends: "what matters is the relative order of the scores instead of the absolute values".

> [!WARNING]
> **Gotcha**
> A similarity score is not a percentage and not a probability. A rule such as "use the result only if it scores above 0.8" works for one model on one kind of text, and means something else on the next model. If you need a cutoff, find it from your own test questions, and find it again whenever the model changes.

Two more experiments from the same script. First, opposites:

```text
A sentence and its opposite
  0.96  Refunds are allowed after 45 days.  |  Refunds are not allowed after 45 days.
  0.84  Share the customer's email address in the issue.  |  Do not share the customer's email address in the issue.
  0.90  The license has expired.  |  The license has not expired.
```

A rule and its opposite score 0.96. That is higher than any question scored against its correct answer above. It makes sense once we remember how the model was trained: both sentences are about the same subject, and being about the same subject is what closeness means. The model was never asked to say whether two texts agree. A study of this, called NevIR, tested search models on pairs of documents that differ by a negation, and found that most models did "the same or worse than a random ranking".

Second, texts that differ by one or two characters:

```text
One or two characters apart
  0.87  The export failed with error code 5031.  |  The export failed with error code 5013.
  0.98  Invoice INV-2041 shows a total of $0.  |  Invoice INV-2042 shows a total of $0.
  0.88  A refund must be requested within 45 days.  |  A refund must be requested within 14 days.
```

To the model, invoice 2041 and invoice 2042 are almost the same text. For a person reading about invoices, that is right. For a customer asking about invoice 2041, it is exactly wrong.

So the vectors capture what a text is about. They capture much less of what it says about it: yes or no, 45 or 14, this invoice or the next one. That is the Stanford examples again, in three lines of output each.

## The whole search

We now have everything needed to search the handbook. The work splits in two.

![Vector search in two parts. Once, ahead of time: the pages are cut into chunks, a model turns each chunk into a vector, and the vectors are kept as the rows of a matrix. For each question: the same model turns the question into a vector, the matrix is multiplied by it to give one score per chunk, and the chunks with the highest scores are returned](images/pipeline.svg)

**Once, ahead of time**, we cut every page into pieces called **chunks** (the next section is about how), embed every chunk, and stack the vectors as the rows of one table of numbers, a **matrix**. This is called building an **index**.

**For each question**, we embed the question with the same model and compute its dot product with every row. One matrix multiplication gives one score per chunk. We take the highest.

That second part is this much code ([code/search.py](code/search.py)):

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
```

`@` is matrix multiplication in `numpy`, the standard Python library for arrays of numbers. `k` is how many results we want. Finding the `k` vectors closest to a given one is called **nearest-neighbor search**, and when we do it by comparing against every vector, as here, it is **exact** or **brute-force** search.

Here it is on the handbook. Embedding the 4,296 chunks took about two minutes on my laptop, once. The question is the kind that Tallybook's customers sent in chapter 3:

```text
4,296 chunks searched
embedding a question takes 2.8 ms, comparing it with every chunk 0.04 ms

A customer bought the wrong plan by mistake. Can they get their money back?

0.72  Billing, invoice and payments requests > Paying invoices > Renewal reversal
      ### Renewal reversal When a customer has accidentally renewed twice or mistakenly. 1. Determine the reason tha

0.72  Incorrect SaaS or Self-Managed purchase > Web direct purchase > Recent purchase or mid-term subscription
      ### Recent purchase or mid-term subscription If the purchase is recent (close to the start date), route the re

0.70  Incorrect SaaS or Self-Managed purchase > Sales-assisted or reseller purchase
      ## Sales-assisted or reseller purchase For a sales-assisted purchase or a reseller purchase, route the request
```

The question says "wrong plan", "mistake" and "money back". The pages say "incorrect purchase", "accidentally renewed" and "reversal". The search found them anyway, in a collection of 300,000 words. This is the result that makes people fall for vector search. The rest of the chapter is about how far to trust it. The fifth result, not shown here, will get a section of its own.

## Cutting pages into chunks

Why cut the pages at all? There are two reasons, and the first one is a trap.

Every embedding model has a limit on how much text it reads. Ours reads 512 tokens. The typical page in our handbook has 1,169 tokens and the longest has 20,155. What does the model do with a text that is too long? [code/truncation.py](code/truncation.py) takes the longest page and embeds it twice. The second time, a new sentence has been added at the very end.

```text
page     workflows/customer_emergencies_workflows.md
tokens   20,155 (the model's limit is 512)
read     the first 2.5% of the page

same vector with a sentence added at the end?  True

score of the question against the added sentence alone   0.90
score of the question against the page that contains it  0.54
```

The two vectors are identical, number for number. The model read the first 512 tokens, stopped, and returned a vector. There was no error and no warning. For this page, 97.5% of the text is simply not in the index, and nothing tells us.

The last two lines show what that costs. The added sentence says who must approve a refund. Embedded alone, it scores 0.90 against the question "Who has to approve a refund before the customer is told?". The page that contains it scores 0.54, because the model never reached it.

> [!WARNING]
> **Gotcha**
> Text past the model's limit is dropped in silence. This was the default in the libraries and in most of the vendor APIs whose documentation I read: one vendor's documentation says its system "silently truncates inputs that exceed this limit", and two others cut by default unless a setting is changed. Count the tokens of every chunk with the model's own tokenizer before embedding, and treat a chunk over the limit as a bug.

I walked into a small version of this myself. My first chunks were windows of 512 tokens, to match the limit. The check reported 987 chunks over the limit. The model adds a marker token at each end of every text, so the longest window that fits is 510. Each of those chunks would have lost its last two tokens, silently.

The second reason to cut is that one vector has to stand for the whole chunk. A page about ten subjects gets a vector somewhere in the middle of all ten, close to none of them. A chunk about one subject gets a vector that a question about that subject can find.

[code/chunking.py](code/chunking.py) has three ways to cut:

- **Whole page.** No cutting. One vector per page.
- **Fixed windows.** Count off a fixed number of tokens, cut, and repeat. With **overlap**, each window starts a little before the previous one ended, so that a sentence cut by one boundary is whole in the neighboring chunk.
- **By heading.** Cut where the author did: at the page's own headings. A section that is still too long is packed paragraph by paragraph up to the size we want.

```text
how the pages are cut         chunks  typical  longest  over the limit
whole page                       303    1,169   20,155             228
fixed, 512 tokens              1,290      514      515             987
fixed, 500 tokens              1,317      502      503               0
fixed, 256 tokens              2,412      258      259               0
fixed, 128 tokens              4,663      130      131               0
fixed, 256, overlap 64         3,059      258      259               0
by heading, up to 256          4,296      137      256               0
by heading, heading added      4,296      155      298               0
```

The last row counts the chunk with its heading line in front, which is what the model will read when we add it (more on that below). The heading makes a chunk longer, so the count has to be done on the text we embed, not the text we cut.

![One long page cut three ways, with the passage that answers a question marked. Left whole, the model reads only the first 512 tokens, and the answers to 33 of our 60 questions lie in the part it never reads. Cut into equal windows of 128 tokens, 6 of 60 answers are cut in two. Cut at the page's own headings, every answer stays in one piece](images/chunks.svg)

A chunk also remembers where it came from: its page, its position, and the headings above it, such as "Incorrect SaaS or Self-Managed purchase > Web direct purchase". We can put that heading line in front of the chunk's text before embedding it. A section that says only "Route the request to Billing" says very little alone. With its headings in front, it says what request.

Which way is best? The published advice does not agree. Recommended sizes run from about 130 tokens to over 1,000, some vendors overlap by half and some not at all, and the few studies that measure the choices against each other do not agree either. So we measure on our own documents.

## Measuring the search

[code/measure.py](code/measure.py) builds an index for each way of cutting and asks all 60 questions. The main number is **recall@k**: the share of questions whose answer passage is inside one of the top `k` chunks. Recall@5 says how often the answer would be in the prompt if we sent the model five chunks. The last column, **MRR** (mean reciprocal rank), rewards a higher position: a question scores 1 if its answer is the first result, 1/2 if second, 1/3 if third, 0 if it is not found, and the scores are averaged.

```text
how the pages are cut        chunks  whole  read    @1    @5   @10    MRR
whole page                      303     60    27   37%   60%   67%   0.46
fixed, 500 tokens             1,317     57    57   43%   58%   65%   0.51
fixed, 256 tokens             2,412     57    57   37%   58%   63%   0.47
fixed, 128 tokens             4,663     54    54   30%   53%   62%   0.41
fixed, 256, overlap 64        3,059     60    60   47%   67%   73%   0.55
by heading, up to 256         4,296     60    60   45%   67%   72%   0.55
by heading, heading added     4,296     60    60   48%   68%   73%   0.57
```

Two columns come before the scores. **whole** counts the questions for which some chunk contains the whole answer passage. With fixed windows of 128 tokens that is 54 of 60: six answers were cut in two by a boundary, and no chunk holds them. No search can then return them. Overlap and cutting at headings both bring this back to 60.

**read** counts the questions whose answer the model read at all. With whole pages it is 27 of 60. The other 33 answers lie past the first 512 tokens of their page. The whole-page index still finds many of those pages, from their opening lines, which is why its recall is not terrible. But a hit there means handing a model a page of a thousand tokens or more, and for the longest page, twenty thousand.

Now the comparison. Cutting at headings with the heading added is at the top, with overlapping windows level with it. Plain fixed windows are about ten points behind at recall@10, and the smallest windows are worst. But be careful how much to read into this. With 60 questions, one question is 1.7 points. The top three rows differ by one question at recall@5 and recall@10, and by two at recall@1. What the table supports is this much: do not cut blindly through the text without overlap, and very small chunks did not help. It does not tell us that headings beat overlap.

We continue with the last row. Here it is by kind of question:

```text
by heading, heading added, by kind of question
kind           questions    @1    @5   @10
same-words            15   60%   93%  100%
paraphrase            20   15%   20%   30%
identifier            15   60%   87%   87%
exception             10   80%  100%  100%
```

![Share of questions whose answer was among the top 10 chunks, by kind of question: 100% when the question used the page's words, 100% for questions about exceptions, 87% for questions quoting an exact string, and 30% when the question was written in other words than the page](images/kinds.svg)

This is not the result I expected. The usual account of embeddings says they are good at meaning and bad at exact strings. Here the questions that quote an exact string did well, 13 of 15. The questions about exceptions did perfectly. And the questions in other words, the kind embeddings are supposed to exist for, found their answer in the top ten only 6 times in 20.

Here is one that missed. `search.py` prints the top results for any question, and `measure.py` prints the rank and score of the right chunk for every miss. Put together:

```text
Q: A customer who launched our image from Amazon's store has outgrown the bundled
   headcount; who do they talk to?

  0.67  Incorrect SaaS or Self-Managed purchase > Sales-assisted or reseller purchase
  0.67  Incorrect SaaS or Self-Managed purchase > Sales-assisted or reseller purchase
  0.66  Incorrect SaaS or Self-Managed purchase > Check the purchase route

  the right chunk: rank 625, score 0.56
  AWS Marketplace license > AWS Marketplace License Overview
```

The page says "AWS Marketplace" and "5 users license seats". The question says "Amazon's store" and "bundled headcount". A person who knows the product sees at once that these are the same. This small model does not know that AWS is Amazon's, or it does not weigh it enough. The chunks it returned are about purchases and who to contact, which is also what the question is about. They are similar. They are not right.

Notice the scores as well: 0.67 for the wrong chunk and 0.56 for the right one. The right chunk lost by about a tenth, and 624 other chunks fit into that gap.

Three things have to be said about that 30%.

The paraphrased questions were built to be hard. They avoid the page's words on purpose and swap product names for descriptions. Real questions fall between these and the same-words kind, and a real mix would score higher. This is the known weakness of questions written from the documents: whoever writes them has just read the page, so the questions lean either toward the page's words or, when told to avoid them, away from how people talk.

The exception questions did well for a reason that is not flattering. We saw that the model cannot tell a rule from its opposite. But in a handbook, the page about a rule is also the page about its exceptions. The search found the right subject, and the exception was there. If the handbook had two pages that disagreed, this search would not know which one we wanted.

And 60 questions is a small test. The gap between 30% and 100% is far too large to be chance. The gap between 87% and 100% is two questions.

## What helps, and what does not

When a search misses, there are some standard things to try. [code/what_helps.py](code/what_helps.py) tries three, on the same chunks and the same questions.

**The instruction.** Many embedding models are trained with a fixed phrase in front of each question, and their authors say to add it when searching. For ours the phrase is "Represent this sentence for searching relevant passages: ". The library we use does not add it for this model.

**A larger model.** `BAAI/bge-base-en-v1.5` is from the same family, about three times the size, and returns 768 numbers.

**No model.** The word-count vectors from earlier in the chapter, improved in two ways: a rare word counts for more than a common one, and a string such as `customer_log_requests` or `#support_leadership` is kept as one word. This is roughly what a keyword search does, and it is the subject of the next chapter.

```text
                                     @1   @10    same-words  paraphrase  identifier   exception
                                                         (the four kinds: answer in the top 10)
small model                         48%   73%          100%         30%         87%        100%
small model, instruction added      50%   75%          100%         35%         87%        100%
model three times the size          42%   70%           93%         20%         93%        100%
word counts, no model               38%   60%           87%          0%         93%         90%
either one finds it                 58%   77%          100%         30%        100%        100%
```

The instruction moved one question. The model's page says that leaving it out costs only "a slight degradation", and that is what we see.

The larger model was not better. It was two questions worse on the paraphrases. I would not conclude that larger models are worse. I conclude that "use a bigger model" is a guess until it is measured on your own questions.

> [!WARNING]
> **Gotcha**
> Some models need a fixed phrase in front of every question, or a different one in front of questions and documents, and lose accuracy without it. Some libraries add it for you and some do not. Ours did not: for this model, `fastembed`'s `query_embed()` (for questions) returned the same vector as its `embed()` (for documents). Read the model's own page, put the phrases in the one function that calls the model, and measure with and without.

Word counts found none of the paraphrased questions. That is what the questions were built to do, so it tells us little. The other columns are the interesting ones. On exact strings, counting words was one question ahead of the model, 14 of 15 against 13. And the last row asks: for how many questions did at least one of the two methods put the answer in its top ten? Every exact-string question, and 77% overall. Word counts found two questions that the model missed, both of them exact strings. The model found ten that word counts missed.

That last row is not a search we have built. It is the reason for the next chapter, which combines the two. Companies that have written about their search systems say the same thing. Stack Overflow wrote, on adding semantic search: "If you're looking for a specific error code or unique keyword, then semantic search may not do as well." Dropbox built its search product on keyword search first, with embeddings used afterward to reorder the results.

And nothing in this table fixed the paraphrases. A different cut, an instruction, a larger model: none of them taught the search that Amazon's store is the AWS Marketplace. That needs something that knows more about language than a small embedding model, and chapter 6 brings one in.

## A chunk that says the opposite

I said the fifth result of our first search would get its own section. Here it is, exactly as the search returned it ([code/opposite.py](code/opposite.py)):

```text
A customer bought the wrong plan by mistake. Can they get their money back?

result 5, score 0.70: Incorrect SaaS or Self-Managed purchase > How to move the ticket forward

    - Promise a refund or cancellation.
    - Manually transfer a subscription between SaaS and Self-Managed.
    - Tell a Community Program customer to contact general Billing or Sales.
    - Ask a sales-assisted or reseller customer to repurchase without first involving the Account Owner/Sales team.
    - Rely solely on Salesforce Initial Source to determine the purchase route.
```

Under the heading "How to move the ticket forward" it lists five things, and the first is to promise a refund. Now the page itself. Just above that list are two words:

```text
Do not:

- Promise a refund or cancellation.
```

My way of cutting packs paragraphs into a chunk until 256 tokens are used. "Do not:" was the last paragraph that fit in one chunk, and the list began the next. Each chunk is embedded and returned by itself. The second one, alone, says the opposite of the handbook, on the exact point where chapter 4's drafting model must not go wrong. Give that chunk to a model with a customer's request for a refund, and Sam's email from chapter 4 writes itself, this time with a source.

I found this by reading the results of one search, and not from any number. The script counts how often it happens:

```text
4,296 chunks. 200 begin right after a line that ends in a colon.
In 23 of them that line contains a word such as 'not' or 'never'. Two of those:
    'You are not ready to use AI when:'  then a chunk that starts  '1. Knowledge gaps'
    'Do not:'  then a chunk that starts  '- Promise a refund or cancellation.'
```

The repair is one rule: a line that ends in a colon stays with the paragraph it introduces. With that rule the same search returns the list with "Do not:" on top. And the measurement?

```text
                          @1    @5   @10
as run                   48%   68%   73%
lead-ins kept            48%   68%   73%
```

Identical. Our test asks whether the returned chunks contain the answer passage. It does not ask whether a chunk still means what the page meant. Every by-heading result above was computed on an index holding a chunk that tells the reader to promise refunds, and no number moved when it was repaired. I left the other tables as I ran them, with the first way of cutting. The repair is an option in `chunking.py`, and the next chapter starts from it. It changes the count from 4,296 chunks to 4,308. Even then, 32 chunks still begin after a colon, because the list they belong to was too long to fit in one chunk with its first line.

> [!WARNING]
> **Gotcha**
> A cut can do worse than lose an answer. It can remove the "not" from it. No recall number will show this, because the chunk is still found. Before trusting an index, read some of its chunks alone, as the model will: a few hundred taken at random, and every chunk your test searches return. Look for lists without their first line, tables without their header row, and sentences that begin with "it" or "this".

## How long can we go without an index?

Our search compares the question with every chunk. That sounds wasteful, and most introductions move straight to a vector database with a special index. Before doing that, measure. [code/brute_force.py](code/brute_force.py) times one search against matrices of made-up vectors of the same shape as ours:

```text
   vectors    memory   one search
     3,000       5 MB      0.05 ms
    10,000      15 MB      0.14 ms
   100,000     154 MB      2.95 ms
 1,000,000   1,536 MB     29.75 ms
```

A hundred thousand vectors are searched in three thousandths of a second. On the same laptop, `search.py` reports that turning a question into a vector takes about three. So even at a hundred thousand vectors, the search costs no more than embedding the question, and for our handbook it is a rounding error.

A handbook of 10,000 pages like ours, thirty-two times the size, would be around 140,000 chunks and would still not need anything but this. The published advice on where brute force stops being enough ranges from ten thousand vectors to a million, depending on the source. The measurement says: for one company's documents, on one machine, you may never get there. The first limit you would meet is memory. A million vectors of 384 numbers are 1.5 GB, and many models return 1,024 numbers or more.

## An approximate index, and what it loses

At tens of millions of vectors, comparing with every one is too slow, and an index is needed. Every such index rests on the same bargain, so we build the simplest one and look at the bargain directly ([code/approximate.py](code/approximate.py)).

Before any question arrives, group the vectors into buckets of neighbors. We pick 64 center points, put each vector in the bucket of its nearest center, move each center to the middle of its bucket, and repeat a few times. This grouping method is called k-means. When a question arrives, we compare it with the 64 centers, choose the few nearest buckets, and search only the vectors inside them.

```python
def search(self, asked: np.ndarray, k: int, probe: int) -> np.ndarray:
    """Look only inside the `probe` buckets whose centres are nearest to the question."""
    buckets = np.argsort(self.centres @ asked)[::-1][:probe]
    candidates = np.concatenate([self.members[bucket] for bucket in buckets])
    scores = self.vectors[candidates] @ asked
    return candidates[np.argsort(scores)[::-1][:k]]
```

The catch is at the edges. A chunk that is close to the question may sit just across the border, in a bucket we did not open. Then it is not returned, and nothing says so. This is why such an index is called **approximate**. We measure it against the exact search:

```text
4,296 chunks in 64 buckets: smallest 7, typical 62, largest 169

buckets searched    chunks compared  recall of top 10  answers in top 10
all (exact)                   4,296            100.0%           44 of 60
1                                76            32.8%           19 of 60
2                               157            53.5%           27 of 60
4                               306            72.0%           36 of 60
8                               595            82.8%           37 of 60
16                            1,179            94.5%           41 of 60
32                            2,361            99.3%           44 of 60
```

"Recall" has a second meaning here, and the two are easy to mix up. In the last section it meant: did we find the passage that answers the question? Here "recall of top 10" means: of the ten chunks the exact search returns, how many did the approximate search also return? It measures the index against brute force, not against the truth.

Opening one bucket compares the question with 76 chunks, not 4,296, and returns a third of the right top ten. Opening 16 buckets does a quarter of the work and returns 94.5%. That sounds fine. The last column says what it costs: three questions that the exact search answered are now unanswered. The index did not get slower or raise an error. It quietly returned different chunks.

Our handbook does not need this index. With 4,296 chunks the exact search takes four hundredths of a millisecond. Real systems use better designs than buckets. The most common is called HNSW, which links each vector to its near neighbors and walks that graph toward the question. But every one of them has a dial like our `probe`, trading missed results for speed, and every one ships with a default setting that somebody else chose. The documentation of pgvector, which adds vector search to the PostgreSQL database, puts it plainly: an approximate index "trades some recall for speed", and "you will see different results for queries after adding an approximate index".

> [!WARNING]
> **Gotcha**
> An approximate index returns fewer of the right results than exact search, and never tells you. Keep a set of questions whose exact results you have saved, and compare after every change to the index or its settings. Start with exact search, and add an index only when you have measured that you need one.

## What a vector store adds

Our index lives in memory and is rebuilt on every run. A **vector store**, or vector database, is what you get when you add the ordinary duties of a database. [code/store.py](code/store.py) writes four of them out in about fifty lines, to show that none of them is mysterious.

**Remember.** Save the vectors, the text of each chunk, and where it came from.

**Keep up.** Documents change. Our store keeps a fingerprint of each chunk's text. When the pages are handed to it again, it embeds only the chunks whose fingerprint is new and removes the ones that no longer exist. Rows are keyed by where the chunk sits (its page and position), not by the fingerprint, so the same paragraph on two pages stays two rows and is embedded once:

```text
first sync (embedded, kept, removed): (592, 0, 0)
after editing one page: (1, 591, 1)
after deleting that page: (0, 590, 2)
```

One page was edited: one chunk was embedded again and 591 were left alone. Then the page was deleted, and its two chunks left the store. Before the deletion, a question about that page returned it first. After, it returned the next best thing with a score of 0.75, looking just as confident. A store that does not remove deleted pages keeps answering from them. Notion, which runs this at very large scale, wrote that checking fingerprints before embedding gave "a 70% reduction in data volume".

**Filter.** Search only some of the chunks: one product, one language, one customer's documents. Our store takes a function that says which rows count. The same question, limited to pages about one product, gets answers from those pages only. Where the filter is who is allowed to see a document, it must be applied inside the search, every time. The next chapter returns to filters.

**Refuse.** A vector is only comparable with vectors from the same model. Our store records which model made its vectors:

```text
the same store, after someone switches the embedding model:
  refused: these vectors were made by BAAI/bge-small-en-v1.5, and the question by sentence-transformers/all-MiniLM-L6-v2
```

Both of those models return 384 numbers. Without the check, the dot product would run without error and return five chunks, chosen by nothing. Do not count on a store to make this check for you. Keep the model's name next to the vectors, and compare it yourself.

Real stores do all this for collections too large for memory, for many users at once, and with the approximate indexes of the last section. Two details of the real ones are worth knowing before you choose.

The first is how they measure closeness. Besides cosine similarity and the dot product there is **Euclidean distance**, the straight-line distance between the tips of two arrows. For vectors of length 1, all three put results in the same order. Two popular stores, Chroma and LanceDB, use Euclidean distance unless told otherwise, which is harmless as long as your vectors have length 1, and gives a different order when they do not. Some models let you keep only the first part of each vector to save space (they are trained for it, under the name **Matryoshka** embeddings). Vectors cut that way no longer have length 1, and must be scaled again.

The second is size limits. pgvector can index vectors of up to 2,000 numbers in its standard type. Two widely used embedding models return 3,072 by default.

## Cost, and the day the model is retired

Embedding with a hosted model is cheap. [code/cost.py](code/cost.py) does the arithmetic for one vendor's mid-priced model, at $0.06 per million tokens. It uses round figures from the vendors' own pages, 800 tokens a page and chunks of 400 tokens, and not the ratios of our handbook, whose pages are longer:

```text
handbook: 10,000 pages
  tokens   10,000 × 800 = 8,000,000
  chunks   8,000,000 ÷ 400 = 20,000
  price    8 million × $0.06 = $0.48
  time     8,000,000 ÷ 8,000,000 a minute = 1 minute
  vectors  20,000 × 1024 × 4 bytes = 0.08 GB

archive: 10,000,000 pages
  tokens   10,000,000 × 800 = 8,000,000,000
  chunks   8,000,000,000 ÷ 400 = 20,000,000
  price    8,000 million × $0.06 = $480.00
  time     8,000,000,000 ÷ 8,000,000 a minute = 16.7 hours
  vectors  20,000,000 × 1024 × 4 bytes = 81.92 GB
```

Forty-eight cents for a large handbook. For an archive of ten million pages, the $480 is the small part. The embedding takes most of a day at that vendor's first paid rate limit, and the vectors take 82 GB, which has to sit in memory or in an index on fast disks for as long as the system runs. Notion wrote of one stage of its own system: "our annual run rate was still millions per year for vector database costs alone."

There is a cost that the arithmetic hides, and it comes from the rule in the last section: vectors from different models cannot be compared. So when you change the embedding model, every vector you have is useless, and every document must be embedded again. And you do not always choose when. Embedding models are retired like any other model. Google's documentation lists one of its embedding models as released on April 9, 2024 and shut down on January 14, 2026, twenty-one months later. The same documentation says of two of its newer models:

> "The embedding spaces between `gemini-embedding-001` and `gemini-embedding-2` are **incompatible**. [...] If you are upgrading to `gemini-embedding-2`, you must re-embed all of your existing data."

A model on your own machine is not retired by anyone. That is a point in favor of the small open model we used, to set against its 512 tokens and its trouble with Amazon.

Whatever you choose, plan for the change on the first day:

- Keep the original text. The vectors can always be made again from it. The text cannot be made again from the vectors.
- Store the name of the model beside the vectors.
- When the model changes, build the new index next to the old one, run your test questions against both, and then switch.

One last property of vectors, for the security chapter in Part 4. They look like meaningless numbers, and it is tempting to treat them as safe to store anywhere. A 2023 paper trained a model to turn embeddings back into text, and recovered "92% of 32-token text inputs exactly". Protect a vector store the way you protect the documents it was made from.

## What vector search is not

A short list to keep, each line earned somewhere above.

- **It is not a filter for truth.** It returns the closest text. There is always a closest text.
- **Its scores are not confidence.** 0.67 for a wrong chunk, 0.56 for the right one.
- **It does not read to the end.** Past the token limit, text is dropped without a word.
- **It does not know yes from no,** or invoice 2041 from invoice 2042.
- **It does not keep a text's surroundings.** A chunk is returned alone. If its first line was "Do not:", that line may be in another chunk.
- **It does not know what it does not know.** A deleted page, a missing page, a question the handbook cannot answer: each still gets five results.
- **It is not finished when it runs.** It is finished when it has been measured on questions with known answers.

> [!TIP]
> **Quick takeaway**
> An embedding turns a text into a list of numbers so that texts about the same thing lie close together, and vector search returns the closest ones. Close means "about the same subject", which is often the right text and sometimes only a similar one. So build a set of questions with known answers before you build the search, and count how often the answer comes back.

## Chapter test

Try these without looking back.

- Explain to a colleague what an embedding is, how the search uses it, and why the scores are not percentages. Five sentences.
- Why did word counts give "Can I get my money back?" a score of zero against the refund sentence? What did the embedding model do differently, and how was it trained to?
- Our model's vectors have length 1. What does that make equal to what, and when would it stop being true?
- The longest page was embedded twice, once with an extra sentence at the end. What happened, and how would you catch it in your own code?
- Why were 987 of my first chunks over the limit when I had cut them at exactly the limit?
- One chunk told the reader to promise a refund. How did that happen, why did recall not change when it was repaired, and how would you look for more like it?
- With windows of 128 tokens, six questions could never be answered. Why not? Name two ways of cutting that fixed it.
- What is recall@5? What is the other thing called "recall" in the section on indexes, and how do the two differ?
- Which kind of question did our search do worst on? Give two reasons why that 30% overstates the problem and one reason it is still a real problem.
- We tried three repairs. Which helped, which did not, and what did the "either one finds it" row suggest?
- At 100,000 vectors, which took longer: searching, or embedding the question? What does that say about when to add an index?
- Opening 16 of 64 buckets returned 94.5% of the exact results. What did that cost in answered questions, and how would you notice in production?
- Your embedding vendor retires your model. List what you need to have kept, and the steps you take.
- From an empty file: write `cosine`, build an index over ten sentences of your own with `embed`, and search it. Then add a sentence that is the opposite of one already there and see where it ranks.
- Add five questions of your own to `questions.json`, about pages you have read. Before running `measure.py`, write down which you expect to miss.

## Running the code

Nothing in this chapter calls a paid API or needs a key. The first run downloads the handbook (under 1 MB) and the model (67 MB).

```bash
CODE=book/part-2-retrieval/01-embeddings-and-vector-search/code

# Download the handbook pages, once, then count them
uv run $CODE/fetch_handbook.py
uv run $CODE/handbook.py

# Word counts and cosine similarity, with no model
uv run $CODE/similarity_from_scratch.py

# One sentence to 384 numbers, then what the scores do and do not mean
uv run $CODE/embed.py
uv run $CODE/what_scores_mean.py

# What happens to a text longer than the model's limit
uv run $CODE/truncation.py

# Three ways of cutting the pages
uv run $CODE/chunking.py

# Search the handbook. The first run embeds 4,296 chunks: about two minutes
uv run $CODE/search.py "How long is a password reset link valid?"

# Check the test set, then measure every way of cutting. About ten minutes the first time
uv run $CODE/questions.py
uv run $CODE/measure.py

# The instruction, a larger model, and word counts. About ten minutes more
uv run $CODE/what_helps.py

# The chunk that lost its "Do not:", and the repair
uv run $CODE/opposite.py

# Brute-force timing, the approximate index, the small store, the arithmetic
uv run $CODE/brute_force.py
uv run $CODE/approximate.py
uv run $CODE/store.py
uv run $CODE/cost.py
```

Vectors are kept in `data/cache/` after the first run, so later runs take seconds. The timings are from one laptop and will differ on yours. The recall numbers should not: the model, the pages and the questions are fixed.

## Sources

The handbook, the study, the model and the vendor documentation in this chapter come from these pages, all read in December 2026.

- The documents: [GitLab, Support handbook](https://handbook.gitlab.com/handbook/support/), from [its public repository](https://gitlab.com/gitlab-com/content-sites/handbook) at commit `98290013`. The text is GitLab's, used under the [Creative Commons BY-SA 4.0 licence](https://creativecommons.org/licenses/by-sa/4.0/). The answer passages in `questions.json` are short quotations from it
- The legal research tools: [Magesh, Surani, Dahl, Suzgun, Manning and Ho, "Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools", preprint, May 30, 2024](https://arxiv.org/abs/2405.20362), and [Stanford HAI's summary, May 23, 2024](https://hai.stanford.edu/news/ai-trial-legal-models-hallucinate-1-out-6-or-more-benchmarking-queries)
- "Anthropic does not offer its own embedding model", and the 200,000-token rule of thumb: [Anthropic, embeddings](https://platform.claude.com/docs/en/build-with-claude/embeddings) and [Anthropic, "Introducing Contextual Retrieval", September 19, 2024](https://www.anthropic.com/news/contextual-retrieval)
- The embedding model, its instruction and "a slight degradation": [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5). The library that runs it: [fastembed](https://github.com/qdrant/fastembed)
- "Why does the cosine similarity scores distribute around 0.7 to 1.0?": [intfloat/e5-base-v2, model page](https://huggingface.co/intfloat/e5-base-v2)
- Negation, "the same or worse than a random ranking" (abstract): [Weller, Lawrie and Van Durme, "NevIR", 2023](https://arxiv.org/abs/2305.07614)
- "Silently truncates", the incompatible embedding spaces and the retirement dates: [Google, Gemini API embeddings](https://ai.google.dev/gemini-api/docs/embeddings) and [deprecations](https://ai.google.dev/gemini-api/docs/deprecations)
- The one measured study of chunking: [Chroma, "Evaluating Chunking Strategies for Retrieval", July 3, 2024](https://research.trychroma.com/evaluating-chunking)
- "If you're looking for a specific error code": [Stack Overflow, "Ask like a human: Implementing semantic search on Stack Overflow", July 31, 2023](https://stackoverflow.blog/2023/07/31/ask-like-a-human-implementing-semantic-search-on-stack-overflow/)
- Keyword search first, embeddings to reorder: [Dropbox, "Building Dash: How RAG and AI agents help us meet the needs of businesses", April 24, 2025](https://dropbox.tech/machine-learning/building-dash-rag-multi-step-ai-agents-business-users)
- "Trades some recall for speed", and the 2,000-number index limit: [pgvector, README](https://github.com/pgvector/pgvector)
- Fingerprints, "a 70% reduction in data volume" and the yearly bill: [Notion, on two years of vector search, February 19, 2026](https://www.notion.com/blog/two-years-of-vector-search-at-notion)
- The price and rate limit used in the arithmetic: [MongoDB, Voyage AI billing](https://www.mongodb.com/docs/voyageai/management/billing/) and [rate limits](https://www.mongodb.com/docs/voyageai/management/rate-limits/). The 800 tokens a page: [OpenAI, embeddings guide](https://developers.openai.com/api/docs/guides/embeddings)
- "92% of 32-token text inputs exactly" (abstract): [Morris, Kuleshov, Shmatikov and Rush, "Text Embeddings Reveal (Almost) As Much As Text", 2023](https://arxiv.org/abs/2310.06816)

## What changed

- 2026-12-16: First published.
- 2026-12-27: Fixed errors found in review: MRR is defined before the first table that uses it; the chunk table adds a row counted with the heading in front, which is what the model reads; the store keys rows by place, so the same text on two pages is no longer dropped; named `query_embed()` and Matryoshka embeddings; the cost table says "1 minute" instead of "0.0 hours"; safer handbook download and cache writes; a link for the Dropbox source.
