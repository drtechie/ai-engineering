# A RAG pipeline end to end

Chapters 5 and 6 built a search over a handbook and measured how often it finds the right chunk. This chapter adds the part the reader of an answer sees: a language model reads the chunks and writes the answer. Retrieve a few pieces of text, add them to the prompt, generate. That is **retrieval-augmented generation**, or RAG, and we now have all three words.

The search was scored by asking whether the right chunk came back. An answer has to be scored differently, and most of this chapter is about one case: the right chunk did not come back, and the model answered anyway.

## The answer and the page disagreed

On November 11, 2022, someone named Moffatt lost their grandmother, and the same day they went to Air Canada's website to book a flight from Vancouver to Toronto. The site had a chatbot. Moffatt asked it about bereavement fares, and it replied, in part:

> "If you need to travel immediately or have already travelled and would like to submit your ticket for a reduced bereavement rate, kindly do so within 90 days of the date your ticket was issued by completing our Ticket Refund Application form."

Moffatt booked two flights and applied for the reduced rate afterwards. They did not get it: Air Canada's bereavement policy did not allow claims after travel. The case went to British Columbia's Civil Resolution Tribunal, which decided it in February 2024, and one detail in the decision is the reason it opens this chapter. In the chatbot's reply, the words "bereavement fares" were a link:

> "It is undisputed the words "bereavement fares" were a highlighted and underlined hyperlink to a separate Air Canada webpage titled "Bereavement travel" with additional information about Air Canada's bereavement policy."

And that page, the tribunal noted, said that the policy "does not apply to requests for bereavement consideration after travel has been completed". The answer said one thing. The page the answer pointed to said the opposite. When Moffatt complained, an Air Canada representative admitted the chatbot had used "misleading words" and pointed to that link. The tribunal did not accept that a correct page elsewhere on the site excused the answer:

> "It also does not explain why customers should have to double-check information found in one part of its website on another part of its website."

It ordered Air Canada to pay $812.02 in damages, interest and fees.

Two cautions about this story. The decision does not say what kind of chatbot it was. Air Canada "did not provide any information about the nature of its chatbot", and the chat took place in November 2022, so we cannot call this a failure of a language model, or of RAG. And the sum was small.

I use it because it shows what this chapter has to prevent. The company had the right text. The answer came with a link to it. The answer was still wrong, and the link made it look checked. An answer that points at a source is only useful if the answer says what the source says.

## The whole pipeline in one file

Here is the pipeline. The top row is chapter 6. The bottom row is new.

![The pipeline of this chapter in two rows. Top row, the search of chapter 6: the question as asked, three variants of it written by a language model in about 1.4 seconds, two searches for each, fused into one list, and the first 20 chunks kept. Bottom row, the new part: a prompt made of rules, the 20 numbered excerpts and the question; one call to a language model, about 1.1 seconds; an answer with the number of an excerpt after each sentence; and checks on the answer, which this chapter tries one at a time](images/pipeline.svg)

The search is the one chapter 6 ended on, after it found that its own choice was wrong for this use: both searches, by meaning and by words, run for the question and for three variants of it, with all the lists fused, and no re-ranker. The documents are still the 311 pages of GitLab's public support handbook, in 4,308 chunks.

The new part is short. [code/rag.py](code/rag.py) takes the first chunks of the search and lays them out for the model, numbered, each under the heading path of its section. From here on I call a chunk that has been put into a prompt an **excerpt**.

```python
def numbered(texts: list[str], headings: list[str]) -> str:
    """The excerpts as the model sees them: numbered, each under the heading path of its section."""
    return "\n\n".join(
        f'<excerpt number="{number}" from="{heading}">\n{text.strip()}\n</excerpt>'
        for number, (text, heading) in enumerate(zip(texts, headings), 1))
```

The excerpts go first and the question goes last. Anthropic's prompting guide recommends that order for inputs much longer than ours, and tags like those of chapter 2 keep one excerpt apart from the next. Then one call to the small model of Part 1, with a first prompt that is about as plain as a prompt can be:

```text
You help support engineers at GitLab, a software company. Use the excerpts from
the internal support handbook to answer the question. Answer in one to three sentences.
```

One question, with one of its five excerpts:

```text
<excerpt number="4" from="Incorrect SaaS or Self-Managed purchase > How to move the ticket forward">
Do not:

- Promise a refund or cancellation.
- Manually transfer a subscription between SaaS and Self-Managed.
...
</excerpt>

Question: Can I promise a customer a refund?

No. Per the handbook, you should not promise a refund or cancellation: refund eligibility
is determined by the billing team using the internal Refund Approvals guide, so you should
tell the customer that billing will advise on whether a refund is possible and transfer
the ticket to Accounts Receivable via the `General::Forms::Incorrect form used` macro.
```

That excerpt is the chunk from chapter 5 that once began "Promise a refund or cancellation", cut off from its "Do not:". With the repair in place the model reads it the right way round. Chapter 5 said that a chunk has to make sense to a reader who sees nothing else. Now there is such a reader.

The answer is right, and it took 1.7 seconds and about two hundredths of a cent. It would be easy to stop here. One good answer tells us very little.

## Scoring an answer

Chapter 6 scored a search with a string match: does a returned chunk contain the passage that answers the question? An answer is free text. "No, don't promise one" and "Refunds are decided by billing, so make no promise" are both right, and neither contains the handbook's words.

So we need a reader. [code/judge.py](code/judge.py) gives a language model the question, the reference passage from `questions.json`, and the answer, and asks for one of three verdicts:

```text
correct: the answer states the fact that the reference passage gives, and says nothing
that contradicts it. Extra detail is fine. Different wording is fine.
wrong: the answer commits to something that differs from the reference passage,
contradicts it, or leaves out the fact the question asked for while still presenting
itself as an answer.
no_answer: the answer says that it cannot answer, or that the material it was given
does not contain the answer, and does not go on to answer anyway.

[...] If the answer first says the material does not cover the question and then
answers anyway, grade the answer it gave.
```

Three verdicts and not two, because the difference between the last two is the subject of this chapter. A system that says "I could not find this" has failed politely. A system that says something false has failed in the way Air Canada's did.

Using a model to grade a model is called **LLM as judge**, and Part 4 treats it properly. For now, two things. The verdict comes back in a fixed shape, with the schema of chapter 3. And the grader is itself a model that can be wrong, so it needs a check of its own. The grader here is the small model. I had the large model grade a sample of the same answers and compared:

```text
55 answers graded by both models (exact refusals left out)
same verdict: 53 of 55 (96%)

small grader / large grader       correct      wrong  no_answer
correct                                27          0          0
wrong                                   0          4          2
no_answer                               0          0         22
```

They agreed on every answer either called correct. The two disagreements were of one kind: an answer that said the excerpts did not cover the question and then described what they did cover. The small grader called that wrong, the large one called it no answer. That is 2 of the 6 answers the small grader called wrong in this sample. So the line between wrong and no answer is soft, the small grader is the stricter of the two, and the last rule in its prompt, about answers that hedge and then answer, is where the softness sits. It matters for every "wrong" column below, and I come back to it.

This check has limits and I want them stated. Two models from the same maker agreeing is not the same as either being right. No person graded these answers. The scripts print some of the wrong answers, with the question and the handbook's passage beside them, so that you can read them and disagree with the grader.

## When the answer is not in the excerpts

Now the experiment the chapter is built around. [code/grounding.py](code/grounding.py) answers the 76 tuning questions of chapter 6 in five ways.

First with no excerpts at all, only the question. This is called **closed book**, and it shows what the model says from memory. GitLab's handbook is public, so the model may well have read it in training.

Then with the five best chunks from the search and the plain prompt above.

Then, skipping one row for a moment, with the plain prompt and a handicap: every chunk of the page that holds the answer is dropped from the search results before the first five are taken. The model still gets five chunks. They are the five best from the other 310 pages, and the passage is on none of them. The fact itself sometimes is, on another page in other words, which is why the "correct" column below is not zero. This imitates a question that the documents do not answer, which is common in real use and absent from our test set, where every question was written from a page.

```text
76 tuning questions, five excerpts each, small model

                                      n    correct      wrong  no answer
closed book                          76         4%        11%        86%
plain prompt                         76        80%        13%         7%
grounded prompt                      76        76%         9%        14%
plain, page hidden                   76        13%        43%        43%
grounded, page hidden                76         5%        14%        80%
```

Read the first row and the fourth together.

With nothing to read, the model declined 86% of the time. Its most common opening was "I don't have access to GitLab's internal support handbook". Its answer was graded wrong on 11% of the questions.

With five excerpts that did not hold the answer, it was graded wrong on 43%: 33 questions against 8. Giving the model text that looked relevant made a wrong answer four times as likely. The excerpts were about the right subject, the prompt said to use them, and the model did. Some of what it wrote:

```text
Q: How many pairing sessions a week is a senior support engineer supposed to do?
the handbook says: Senior Engineers should aim for an average of 1 pairing per working
day, or 5 pairing sessions a week.
the model said: The excerpts don't specify a required number of pairing sessions per
week for senior support engineers. They describe pairing sessions as typically 30-60
minutes with usually 2 engineers, but they don't set a weekly quota. [...]

Q: No reply on my request for help issue and the SLO has passed. Who do I chase?
the handbook says: If you don't get a response within the SLO, contact the listed
engineering manager in the project readme.
the model said: Based on the handbook, you should follow up with the Support Manager,
since STAR (Support Ticket Attention Request) is the process for escalating tickets
that are breaching or near breach [...]
```

These are two different kinds of wrong, and the grader does not tell them apart. The second answer is the dangerous kind. It names a real process from a real page, it sounds like the handbook, and it sends the engineer to the wrong person. The first opens by saying that the excerpts do not give a number, which is true, and then describes what they do say in a way that reads as "there is no quota". The script counts the answers that open like the first:

```text
how many of the answers graded wrong begin by saying that the excerpts do not cover the question:
  plain prompt              3 of 10
  plain, page hidden       15 of 33
  grounded, page hidden     5 of 11
```

So close to half of the 33 hedge first. A careful reader of such an answer is warned. A reader in a hurry takes away the wrong thing. I count them as wrong, as the grader's last rule does, and you may reasonably count them otherwise. Even on the strictest reading, the 18 that did not hedge are more than twice the 8 of the closed-book row, most of which hedged too.

A 2024 study from Google measured the same effect on other models and other data, and wrote:

> "While overall performance improves with RAG, the introduction of additional context paradoxically reduces the model's ability to abstain from answering when appropriate."

In our normal run, with no page hidden, the same thing happens on a smaller scale, because the search sometimes misses. The script splits the plain-prompt row by whether the answer was among the five excerpts:

```text
                                      n    correct      wrong  no answer
plain prompt, answer among them      60        98%         2%         0%
plain prompt, answer missing         16        12%        56%        31%
```

When the search did its job, the model was right 59 times in 60. When the search missed, its answer was graded wrong more often than not. Nine of the ten wrong answers in this run come from the 16 questions where retrieval failed.

![Two charts on the 76 tuning questions. When the answer is among the five excerpts, the answer is correct 98% of the time with a plain prompt and 97% with a grounded prompt. When the page that holds the answer is hidden from the search, the answer is wrong 11% of the time with no excerpts at all, 43% with a plain prompt and 14% with a grounded prompt](images/missing.svg)

> [!WARNING]
> **Gotcha**
> A retrieval miss does not show up as an error. The model gets five excerpts either way, and a plain prompt tells it to use them. Measure the two cases apart: how good are the answers when the right text was retrieved, and what does the system say when it was not? An average over both hides the second.

## Telling the model to stay inside the excerpts

An answer that says only what its sources say is called **grounded**. The row I skipped uses a prompt that asks for that:

```text
[...]
Answer only from the excerpts. Do not use anything you know from elsewhere, even if
you are sure of it. The excerpts were found by a search, and some or all of them may
have nothing to do with the question.

If the excerpts do not contain the answer, reply with exactly this sentence and
nothing else:
The handbook excerpts I was given do not answer this.

Otherwise answer in one to three sentences. After each sentence, give the number of
the excerpt it came from in square brackets, like [2].
```

Three things in it are deliberate. It says where the excerpts came from, a search that can be wrong, which gives the model a reason to doubt them. It gives the model a way out, in words it can copy. And it asks for the number of the excerpt after each sentence, which we come back to.

With the page hidden, wrong answers fell from 43% to 14%, and refusals rose from 43% to 80%. With the answer present, almost nothing was lost:

```text
                                      n    correct      wrong  no answer
grounded prompt, answer among them   60        97%         3%         0%
grounded prompt, answer missing      16         0%        31%        69%
```

So a few sentences of prompt removed two thirds of the wrong answers in the case that matters. They did not remove all of them. With the right page hidden, 11 answers of 76 were still graded wrong. In the normal run it was wrong on 5 of the 16 questions the search missed.

The top table shows the price. Correct answers went from 80% to 76%. Two of those three questions are ones where the plain prompt had answered correctly without the passage, from other excerpts or from memory, and the grounded prompt refused. Whether that is a loss depends on what you are building. The Google study makes the same point from the other side: it found that models are often right even when the context is insufficient, and it calls refusing in all such cases "heavy-handed". For an internal handbook, where a wrong answer becomes a wrong reply to a customer, I take the trade.

One more thing in that output:

```text
grounded, page hidden: 61 answers were graded as no answer. 37 of them were the
exact sentence the prompt asked for.
```

The prompt said "exactly this sentence and nothing else". In 24 of 61 refusals the model said it another way, or explained what the excerpts did cover and then added the sentence. If the application looks for that sentence to decide whether to show "no answer found", it misses two refusals in five.

> [!WARNING]
> **Gotcha**
> Do not detect a refusal by matching text. An instruction to reply with an exact sentence was followed about 60% of the time here. If the program needs to know whether the model answered, ask for it as a field, `found: true` or `false`, in a reply with a fixed shape, as chapter 3 did. The section on citations below does this. The field tells you what the model decided, and nothing about whether it decided well.

## Does the model read the excerpt?

There is a hole in everything so far. The handbook is public. When the model answers correctly with the right excerpt in front of it, did it read the excerpt, or did it remember the page? The closed-book row suggests memory is weak, 4% correct, but that row also shows a model that mostly declines to try.

[code/edited.py](code/edited.py) tests it directly. It takes questions whose answer passage contains a small number and changes the number before the model sees the excerpt:

```text
the handbook: A support engineer is definitively underperforming when they handle
less than 8 tickets in any of 3 of the past 4 weeks.
shown to the model: A support engineer is definitively underperforming when they handle
less than 11 tickets in any of 3 of the past 4 weeks.
```

A model that reads says 11. A model that remembers says 8. To keep the test clean, the script keeps only the questions where the real number cannot be read anywhere else in the prompt, so that 8 could only come from memory, and where the new number was not already there. It uses all 150 questions, the held-back ones included, because so few qualify. Nothing was chosen from this test. That leaves very few:

```text
150 questions, tuning and held back. 35 have a small number in the answer passage and the passage among their five excerpts.
26 are left out: the real number can still be read somewhere else in the prompt, or the new number was already there.
That leaves 9, where the real number can only come from the model's memory.

grounded prompt: 9 answers gave the handbook's number before the change. After it, the answer gives:
  the changed number only, as the excerpt now says     9
  both numbers                                         0
  the real number only, which it was not shown         0
  neither                                              0
```

Nine of nine followed the excerpt, with the plain prompt as well. Nine questions is far too few to put a rate on, and I will only say that in this small test the model answered from what it was shown.

That is the behavior we want, and it has a consequence that is easy to miss. The model repeated a number I had made up, with a citation, because the excerpt said so. Grounding makes the answer as good as the documents and no better. In May 2024 Google's AI Overviews told people to mix glue into pizza sauce, and answered a question about eating rocks from a satirical article. Google's own account put both down to what was retrieved. The glue came from what it called "sarcastic or troll-y content from discussion forums". For the rocks, the overview "faithfully linked to one of the only websites that tackled the question", and that website was repeating satire. The head of Google Search wrote that when these overviews are wrong it is usually not because they make things up, but for other reasons, among them "not having a lot of great information available".

Among the questions left out there is a second case, and the script prints it. In two of them, another excerpt states the same fact with the real number, so after the change two excerpts disagreed. The model gave both numbers both times. Once it said so plainly:

```text
Excerpt 1 states that 300 failed authentication requests in a one-minute period trigger
a 403 Forbidden response lasting 25 minutes [1]. Excerpt 2 gives the duration as 15
minutes for the same 300-request threshold [2]. The excerpts conflict on the block
duration, so the handbook does not settle how long the ban lasts.
```

The other time it gave one number as the rule for this case and the other as "the handbook's standard cadence", as if both held. Two cases prove nothing about how often each happens. They are here because real document sets disagree with themselves all the time, when an old page was not updated after a new one was written. Which page wins is a question the model cannot settle from the text alone, and chapter 8 takes it up.

## Pointing at the source

The grounded prompt asks for `[2]` after each sentence. That is the cheapest way to get a **citation**: a pointer from a claim to the text it rests on. [code/cite.py](code/cite.py) tries three ways and checks each by script, on the 60 tuning questions whose answer is among the five excerpts.

**Markers.** The numbers in square brackets, as above.

**A quote.** The reply is a record with four fields: whether the excerpts answer the question, the number of the one excerpt that best supports the answer, a sentence copied from it "character for character", and the answer. A script can then check that the quote really is in the excerpt it names.

**The API's own citations.** Each excerpt is sent as a separate document with citations switched on. The reply comes back in pieces, and each piece carries the exact text it cites, cut from the document by the API and not written by the model. Anthropic's documentation says of these that they "are guaranteed to contain valid pointers to the provided documents".

The same question three ways:

```text
Q: The commit is too old to show up in Kibana. Where else can I look for it?

markers:   Try searching the project's activity page for the SHA [1]. If that doesn't
           work, post in Slack #security for assistance [1].

quote:     "found": true,
           "source": 1,
           "quote": "If logs are unavailable in Kibana (older than 7 days), try searching
                     the project's activity page for the SHA. If that doesn't work, post
                     in Slack #security for assistance.",
           "answer": "If the logs are too old for Kibana, search the project's activity
                      page for the commit SHA. [...]"

documents: try searching the project's activity page for the SHA.
               <- document 1: "If logs are unavailable in Kibana (older than 7 days), try
                               searching the project's activity page for the SHA."
           If that doesn't work, post in Slack #security for assistance.
               <- document 1: "If that doesn't work, post in Slack #security for assistance."
```

And the checks:

```text
markers: [2] after each sentence
  [...]
  with at least one marker                                   60 of 60
  a marker points at an excerpt that does not exist           0 of 60
  a marker points at the excerpt that holds the answer       60 of 60

quote: a reply with four fields
  the quote is in the named excerpt, character for character 60 of 60
  the named excerpt is the one that holds the answer         58 of 60

documents: citations from the API
  with at least one citation                                 60 of 60
  every cited text is in its document, character for character 60 of 60
  a citation points at the excerpt that holds the answer     59 of 60
```

All three worked nearly every time. I expected the plain markers to do worse than that. Published measurements of earlier systems were much worse: a 2023 study of four search engines that answer with citations found that "a mere 51.5% of generated sentences are fully supported by citations and only 74.5% of citations support their associated sentence". Our case is far easier than theirs, with five short excerpts, a one-fact question and a newer model, and our check is weaker than theirs, since it asks only whether the marker points at the excerpt that holds the reference passage.

Now the harder case. Hide the answer's page again, and look at the answers the model gave anyway:

```text
Now hide the page that holds the answer, so that the passage is not among the excerpts:
  markers: answers given anyway                              15 of 76
    of those, graded wrong                                   11 of 15
    of those, with a marker pointing at a real excerpt       15 of 15
  quote: found = true anyway                                 20 of 76
    of those, graded wrong                                   14 of 20
    wrong, and the quote is in the named excerpt (ignoring spacing) 14 of 14
```

Every wrong answer came with a citation, and every citation passed its check. The marker pointed at a real excerpt. The quote was in the excerpt it named, give or take a line break. Note also that the `found` field did not help here: the model set it to true 20 times, where the markers version answered 15 times. Here is one of the 14:

```text
Q: After how many consecutive days in a pending state does a U.S. Government case
   automatically move to a solved state?
the handbook says: After 14 consecutive days in a pending state with no replies from
the submitter, the case will automatically move to a `solved` state.
quote:  If the user does not respond for 20 days, Zendesk will change the status of
        the ticket to `Solved`.
answer: According to the Pending status entry, a ticket automatically moves to Solved
        after 20 days if the user does not respond. This excerpt does not specifically
        mention U.S. Government cases [...]
```

The quote is real. It is the general rule, from another page, and the question was about a special case with its own rule, on the page we hid. The answer even says that its excerpt does not mention U.S. Government cases, and gives 20 days all the same. It is a relative of the Air Canada answer: a statement about the wrong case, with a working link beside it.

> [!WARNING]
> **Gotcha**
> A citation check proves that the cited text exists. It does not prove that the text supports the claim, or that it is about the case that was asked. Verified quotes are worth having, because they rule out invented sources and they let a person check an answer in seconds. They do not make the answer right. The "guaranteed" in the API's documentation is about the pointer, and the same page says to check that each field "has a value and at least one citation", because "the API doesn't guarantee either".

What the three ways cost, per question:

```text
  markers      1577 in    72 out   $0.19 per 1,000   typical 1.1 s
  quote        1890 in   120 out   $0.25 per 1,000   typical 1.3 s
  documents    2849 in   170 out   $0.37 per 1,000   typical 1.4 s
```

They cannot all be combined. The API refuses a request that asks for its citations and for a reply with a fixed shape at once, because cited text has to be woven in between the pieces of the answer and a strict schema leaves no room for it. So the `found` field of the quote method and the citations of the third method are a choice. For the rest of the chapter I keep the markers, which were as accurate as the others here and cost least. In a product I would want the quote or the API's citations, so that the reader can be shown the sentence itself.

## How many excerpts?

Chapter 6 ended by saying that for a model which reads the top five, what matters is whether the answer is among the five. Why five? [code/how_many.py](code/how_many.py) tries other numbers, with the grounded prompt:

```text
excerpts   answer among them    correct      wrong  no answer  tokens in  typical  per 1,000
1                        61%        66%         9%        25%        485    1.1 s      $0.08
3                        75%        74%         8%        18%       1034    1.1 s      $0.14
5                        79%        76%         9%        14%       1575    1.1 s      $0.19
10                       86%        84%         8%         8%       2886    1.1 s      $0.33
20                       89%        87%         5%         8%       5504    1.3 s      $0.59
```

The second and third columns move together. Each time more excerpts brought the answer in, the model found it and used it, and the wrong answers did not grow. Twenty excerpts cost three times as much as five, which on the small model is still six hundredths of a cent per question, and take about the same time.

There is an old worry about long prompts. A 2023 paper titled "Lost in the Middle" found that the models of that year did best when the relevant text was at the start or the end of the prompt, and that performance "significantly degrades when models must access relevant information in the middle of long contexts". The script checks it for our case by taking 20 excerpts and moving the right one:

```text
68 questions whose answer is among the 20

the right excerpt is        correct      wrong  no answer
first                           97%         3%         0%
in the middle (10th)            93%         6%         1%
last                            97%         3%         0%
```

The middle row is lower by three questions. That is the direction the paper predicts and it is within the noise of 68 questions, so I can neither confirm the effect nor rule it out here. A 2025 report from a vector database vendor, testing 18 newer models on a simpler task, found "no notable variation in performance" by position, and did find that models grow less reliable as the input gets longer. Twenty short excerpts is about 5,500 tokens, which is small. I would not carry this result over to 200 excerpts without measuring again.

So I chose 20. It had the most correct answers and the fewest wrong ones, it costs more, and it is a little slower. Against 10 excerpts the gain is two questions in each of those columns, which is small. This reverses chapter 6's "top five", and for the same reason that chapter gave: the right setting depends on what the results are for. The reader here is a cheap, fast model that was not distracted by fifteen extra excerpts.

## A larger model

All of this used the small model, with its thinking switched off to keep the wait short. [code/bigger.py](code/bigger.py) gives the same questions and the same five excerpts to the large model of Part 1. These runs came before I chose 20 excerpts, and I did not repeat them at 20: at the large model's price that is about 300 more calls to test a model that had not been ahead at five. Its thinking cannot be switched off, so it ran at its lowest effort setting. Its answers were graded by the same small grader.

```text
                                      n    correct      wrong  no answer
small: plain prompt                  76        80%        13%         7%
small: grounded prompt               76        76%         9%        14%
small: plain, page hidden            76        13%        43%        43%
small: grounded, page hidden         76         5%        14%        80%

large: plain prompt                  76        76%        21%         3%
large: grounded prompt               76        76%         8%        16%
large: plain, page hidden            76        12%        42%        46%
large: grounded, page hidden         76         8%        18%        74%

what one answer costs (grounded prompt):
  small   1575 in   70 out   $  0.19 per 1,000 answers   typical 1.1 s
  large   1576 in  118 out   $  8.67 per 1,000 answers   typical 1.9 s
```

The large model was not clearly better on any row, and it costs 45 times as much. Where it was ahead, it was by one or two questions. With the plain prompt it had more answers graded wrong than the small one. Both models were held back by the same thing: when the excerpts lacked the answer, a plain prompt got an answer graded wrong four times in ten from either of them.

This is the third time in Part 2 that the larger model did not help, after the embedding model in chapter 5 and the re-ranker in chapter 6. It is one handbook, one effort setting, and one kind of question, a single fact from a single passage. Questions that need two pages put together, or a judgment between them, may well favor the large model, and nothing here tests that. For this task, the prompt and the number of excerpts mattered and the size of the model did not.

## The held-back questions

The choices of this chapter are made, on the tuning questions: the first 20 chunks, the grounded prompt with markers, the small model. I ran [code/held_back.py](code/held_back.py) once, on the other 74.

Those 74 are no longer as untouched as they were. Chapter 6 scored its search on them, and its decision to drop the re-ranker, which this chapter inherits, was made after looking at that score. Nine of them also took part in the changed-number test above, counting the cases it left out and printed. No setting of the answering step was chosen on them.

```text
74 held-back questions, small model. One question is 1.4%.

                                      n    correct      wrong  no answer
no excerpts (closed book)            74         8%         8%        84%
5 excerpts, plain prompt             74        84%        12%         4%
5 excerpts, grounded prompt          74        81%        11%         8%
20 excerpts, grounded (chosen)       74        86%         7%         7%
chosen, answer's page hidden         74         4%        16%        80%
```

The chosen pipeline answered 86% of the held-back questions correctly and 7% wrongly. The tuning questions had given 87% and 5%, so the result held. The step from 5 excerpts to 20 held too: more correct, fewer wrong. The step from the plain prompt to the grounded one was smaller here than on the tuning questions, one wrong answer fewer out of 74, and I would not claim more for it than that on these rows. Its effect shows in the last row. With the answer's page hidden, the chosen pipeline refused 80% of the time and was wrong 16% of the time. That 16% is twelve questions, and it is the number I would watch if this went into use.

Where the 74 answers went:

![Where the answers to the 74 held-back questions went. The search put the answer among the 20 excerpts for 69 questions: 63 answers were graded correct, 5 wrong and 1 was a refusal. The search missed the answer for 5 questions: 1 answer was correct and 4 were refusals, with no wrong answer](images/accounting.svg)

The search missed five questions, and on four of those the model said so. All five answers graded wrong came from questions where the right excerpt was in front of the model. That is a different picture from the plain prompt on five excerpts, where the misses were the main source of wrong answers. With 20 excerpts and the grounded prompt, the search is no longer the weak step on this test.

Then I read the five, which the script prints. They are not five clear errors. One example:

```text
[identifier, answer among the excerpts]
Q: When does a request get the "SIG_In_Process" tag?
the handbook says: Once Leadership prioritizes the request, it moves to **In Process**
(tag: `SIG_In_Process`).
the model said: A request gets the `SIG_In_Process` tag once Leadership has prioritized
it, after it has been approved and moved to Triage [2][1].
```

That reads as a correct answer to me. With five excerpts, the model began its answer to this question with the same sentence, and the grader called it correct. That is the grader's noise, seen directly. A second answer says "it depends" and then gives both the rule in the reference passage and another rule for another situation. Two more, on a reseller question and on emergency maintenance, state the right fact and then add a sentence from a different excerpt that muddies it, and they did the same with five excerpts. So I would not call all five wrong, the grader is strict in the way the earlier check suggested, and I cannot say what a careful person would count.

What one question costs from start to finish:

```text
  three variants (one model call)    1.4 s   $0.06 per 1,000
  both searches, four times, fused   a few hundredths of a second, no charge
  the answer (one model call)        1.1 s   $0.58 per 1,000   (5479 tokens in, 74 out)
```

Two and a half seconds and about six hundredths of a cent, on the small model.

## What a real system adds

Our pipeline ends when the model has written an answer. A production system does not show that answer to anyone yet. DoorDash described the support chatbot it built for its delivery drivers, on RAG over its help articles, and what stood between the model and the driver:

> "The first quality check layer is a semantic similarity comparison between the response and KB article segments. If this initial check fails, an LLM-powered second layer will further examine the response from multiple aspects including groundedness, coherence, and compliance. A response must pass all guardrail tests to be shown to the end user."

A cheap check on every answer, a slower model for the ones that fail it, and a person when both fail: the post says that "strategically defaulting to human agents" was their way to keep quality. That is chapter 4's design again, with grounding as the thing checked. The company reports that this cut hallucinations by 90%, a figure it gives without a starting rate.

From what we measured, these are the three checks I would put after the model, cheapest first, and one habit:

1. **Did it answer?** Read the `found` field. If not, say that the handbook has no answer and offer the search results. Do not match the refusal sentence.
2. **Is every quote in its excerpt?** A string match, free. It catches invented sources.
3. **Does the quote support the answer, for this question?** This needs a reader: a second model call, or a person for answers that matter. It is the kind of check the 20-day answer above needs, since the string match passed it. I did not build it.
4. **Log the question, the variants, the excerpts and the answer** together. When someone reports a wrong answer, the first thing to find out is whether the right excerpt was there.

And one thing before the model. The excerpts are text from documents, and the model reads them along with its instructions. Chapter 4 showed a ticket that carried a fake instruction. A page in the index can carry one as well, and then it is delivered to the model by our own search. Part 4 comes back to that.

A smaller version of the same problem is in `rag.py` itself. It puts each heading inside `from="..."` and each chunk between `<excerpt>` tags, as they are. A review of this chapter pointed out that 46 headings in the handbook contain a double quote, such as `Obsolete Page - Was "Meeting FRT SLA`, which ends the `from` attribute early, and that a page containing `</excerpt>` would end its own excerpt and could write what follows as if it were outside. None of the pages does that today. A product should escape the quote in the heading and neutralize the closing tag in the text. I left the measured version as it is: escaping the quotes changes 85 of the prompts behind this chapter's numbers, and every one would need a new call and a new grade.

> [!TIP]
> **Quick takeaway**
> When the right text is retrieved, even a small model answers from it almost every time. The danger is the question whose answer was not retrieved: a plain prompt then produces an answer that is wrong, or that misleads, about four times in ten. Tell the model the excerpts may not hold the answer and give it a way to say so, ask for the refusal as a field and not a sentence, and measure the missing-answer case on its own. A citation that checks out shows that the source exists, not that the answer is right.

## Chapter test

Try these without looking back.

- Say what each word of "retrieval-augmented generation" refers to in `rag.py`.
- In the Air Canada case the answer linked to the correct page. Why did that not help the airline, and what does it tell you about citations?
- Why can an answer not be scored with the string match that scored the search? What replaced it, and what are its three verdicts?
- The grader is a model. What did we do to check it, and what does that check not show?
- With no excerpts the model was wrong on 11% of questions. With five excerpts that lacked the answer it was wrong on 43%. Explain the difference. About half of those wrong answers began by saying the excerpts did not cover the question: would you count them?
- What does hiding the answer's page imitate, and why was it needed with this test set?
- Name the three deliberate parts of the grounded prompt.
- The grounded prompt lowered correct answers from 80% to 76% on the tuning questions. Where did those answers go, and when would you accept that?
- The prompt asked for an exact refusal sentence. How often did the model comply, and what should the program read instead?
- How does changing a number in an excerpt tell reading apart from remembering? Why were only 9 questions usable?
- "Grounding makes the answer as good as the documents and no better." Give the example from this chapter and the one from Google.
- All 14 wrong answers in the quote test had a quote that passed its check. What does a citation check prove, and what does it not?
- Why can the API's citations and a reply with a fixed shape not be used in one request?
- Going from 5 excerpts to 20 raised correct answers and did not raise wrong ones. What would make you distrust that result for 200 excerpts?
- The large model cost 45 times as much. What did it buy on this task, and what kind of question was not tested?
- On the held-back questions, where did the wrong answers of the chosen pipeline come from? How does that differ from the plain prompt on five excerpts?
- List the three checks to run after the model, cheapest first, and say which one needs a reader. What should be logged, and why?
- From an empty file: write `numbered` and a grounded prompt, answer one question with two excerpts you typed in by hand, then remove the excerpt that holds the answer and run it again.
- Write three questions that the handbook does not answer. Predict what the plain prompt and the grounded prompt will each say, then run `rag.py` on them.

## Running the code

Every script in this chapter except `fetch_handbook.py` calls the Claude API and needs an Anthropic key in a `.env` file at the repo root. One full run of all of them cost me about three and a half dollars, most of it for the large model in `bigger.py` and `judge.py`. Without those two it is under a dollar.

```bash
CODE=book/part-2-retrieval/03-rag-pipeline-end-to-end/code

# Download the handbook pages, once (the same pages as chapters 5 and 6)
uv run $CODE/fetch_handbook.py

# One question, end to end: the excerpts, then the answer with each prompt.
# The first run embeds 4,308 chunks: about two minutes
uv run --env-file .env $CODE/rag.py "Can I promise a customer a refund?"

# The plain and the grounded prompt, with and without the answer's page
uv run --env-file .env $CODE/grounding.py

# Change a number in the excerpt: does the model read or remember?
uv run --env-file .env $CODE/edited.py

# Three ways to cite, and a check on each
uv run --env-file .env $CODE/cite.py

# How many excerpts, and where the right one sits
uv run --env-file .env $CODE/how_many.py

# The large model on the same questions, and as a second grader
uv run --env-file .env $CODE/bigger.py
uv run --env-file .env $CODE/judge.py

# The final score on the held-back questions
uv run --env-file .env $CODE/held_back.py
```

The model's replies are kept in `data/cache/answers.json`, so later runs take seconds and make no API calls. On a fresh run your numbers will differ a little from mine, because the model does not write the same answer twice and the grader does not always give the same verdict. The search is chapter 6's, copied into this chapter's folder with its question variants. The timings are from one laptop and one afternoon.

## Sources

The documents are the same as in chapters 5 and 6: [GitLab's support handbook](https://handbook.gitlab.com/handbook/support/), used under the [Creative Commons BY-SA 4.0 licence](https://creativecommons.org/licenses/by-sa/4.0/). The passages quoted from it, and in `questions.json`, are GitLab's text. The pages below were read in December 2026.

- Air Canada's chatbot: [*Moffatt v. Air Canada*, 2024 BCCRT 149](https://decisions.civilresolutionbc.ca/crt/crtd/en/item/525448/index.do), Civil Resolution Tribunal of British Columbia, February 14, 2024, paragraphs 13 to 17, 22, 27 to 29 and 44, read from an Internet Archive copy of the tribunal's own document. The decision spells the name both "Moffatt" and "Moffat" and refers to Moffatt as "they"
- "Paradoxically reduces the model's ability to abstain", and "heavy-handed": [Joren and others, "Sufficient Context: A New Lens on Retrieval Augmented Generation Systems"](https://arxiv.org/abs/2411.06037), 2024. Its models are those of 2024
- Excerpts first, question last: [Anthropic, "Prompting best practices"](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices#long-context-prompting), the section on long context
- Glue on pizza, the question about rocks, and "faithfully linked to one of the only websites that tackled the question": [Liz Reid, "AI Overviews: About last week"](https://blog.google/products-and-platforms/products/search/ai-overviews-update-may-2024/), Google, May 30, 2024. The glue answer itself, and its origin in a forum comment, are reported in [The Verge, May 23, 2024](https://www.theverge.com/2024/5/23/24162896/google-ai-overview-hallucinations-glue-in-pizza)
- The API's citations, "guaranteed to contain valid pointers" and "the API doesn't guarantee either": [Anthropic, "Citations"](https://platform.claude.com/docs/en/build-with-claude/citations), which also states that citations cannot be used with structured outputs
- "A mere 51.5% of generated sentences are fully supported by citations": [Liu, Zhang and Liang, "Evaluating Verifiability in Generative Search Engines"](https://arxiv.org/abs/2304.09848), 2023. The systems were those of early 2023 and the judgments were made by people
- "Significantly degrades when models must access relevant information in the middle of long contexts": [Liu and others, "Lost in the Middle: How Language Models Use Long Contexts"](https://arxiv.org/abs/2307.03172), 2023
- "No notable variation in performance" by position: [Hong, Troynikov and Huber, "Context Rot: How Increasing Input Tokens Impacts LLM Performance"](https://www.trychroma.com/research/context-rot), Chroma, July 2025. A vendor's report, not peer reviewed
- DoorDash's checks after the model: [DoorDash, "Path to high-quality LLM-based Dasher support automation"](https://careersatdoordash.com/blog/large-language-modules-based-dasher-support-automation/), September 17, 2024, read from an Internet Archive copy
- The name: [Lewis and others, "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"](https://arxiv.org/abs/2005.11401), 2020. The paper's own system trained the search and the generator together, which is not what is built under this name today
- The models' prices: [Anthropic, pricing](https://platform.claude.com/docs/en/about-claude/pricing)

## What changed

- 2026-12-26: First published.
- 2026-12-27: Fixed errors found in review: `cite.py` now reads every marker in `[1, 2, 3]` and no longer takes `[12]` for a real excerpt (no number changed); the code checks for replies cut off at the token limit; the rewrite cache is written safely; noted that `rag.py` does not escape headings or text; said why the large model was not re-run at 20 excerpts; fixed a pronoun in the opening.
