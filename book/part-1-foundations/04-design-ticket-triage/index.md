# Design: a support-ticket triage and reply-drafting service

This is the first design chapter. We take prompts, structured outputs and token arithmetic from chapters 1 to 3 and build them into a service. It reads each support ticket, labels it, sends it to the right team, and writes a draft reply for a support agent to approve.

![The triage service and what surrounds it. Customers write tickets into the help desk. The help desk sends each new ticket to the triage service, which calls a small language model and writes a label and a draft back. A support agent reads the draft in the help desk and sends the reply. Urgent tickets also page the on-call engineer](images/context.svg)

The company is Tallybook, the invented invoicing app from chapters 2 and 3. I built the two model calls, the checks and the routing, and ran them on 31 test tickets. In the diagrams, a dashed outline marks a part I did not build.

## What it must do

- **Label and route** a million tickets a month. Urgent ones (lost data, wrong amounts) must reach the on-call engineer within a minute.
- **Draft a reply** within 30 seconds, before an agent opens the ticket.
- **Never send anything itself.** A person approves every reply.
- **Handle several languages.** Our test tickets are in English, German and Spanish.
- **Cost less than $1,000 a month** in model calls.

One sentence drives the design: *a wrong label costs a customer a wait, and a wrong reply can cost us the customer.* In April 2025 the support bot of Cursor, a code editor, told a user that the product was limited to one device per subscription. No such policy existed. The bot had made it up to explain a login bug. The reply spread, and users wrote that they were canceling. So the draft gets much more care than the label.

## The components

![The components. The help desk calls a webhook, which stores the ticket and puts its id on a queue. A triage worker calls the small model for a record, checks it, and routes it: urgent pages the on-call engineer at once, other goes to a daily list, the rest go on to a draft queue. A draft worker calls the model again with the policy for that label, checks the draft and posts it to the help desk. Every step is written to a log](images/components.svg)

**Webhook.** The help desk calls it for each new ticket. It saves the ticket, puts the id on a queue and answers at once. It never calls the model, so a slow model cannot make the help desk time out.

**Triage worker.** Takes a ticket id and asks the small model to fill in a **record**: chapter 3's schema, with the label, a summary, the refund amount and so on. Our code checks the record. The router is a plain lookup:

```python
def route(record: dict | None) -> str:
    if record is None:
        return "person, no record"
    if record["label"] == "urgent":
        return "on-call engineer, then agent"
    if record["label"] in NO_DRAFT:
        return "no reply needed"
    return f"{record['label']} team"
```

**Draft worker.** Makes a second call with three things: the ticket, the record, and the policy text for that label. Our code checks the draft and posts it to the help desk as a private note.

**Policy text.** Two to five sentences per label, such as "Only an agent can approve a refund, after checking the charge in the billing system." This is everything the model knows about the company. A real handbook would not fit, and Part 2 replaces this box with a search.

**Step log.** One row per step: each model call, and the page to the on-call engineer.

The two workers both follow the same pattern: *the model writes, plain code checks, and only a checked result moves on.* The model never touches the queue, the help desk or the billing system. The worst it can do is write a bad draft.

## What happens to one ticket

![One urgent ticket, in order. The help desk sends the ticket and the service stores it and answers at once. A worker asks the small model for a record, which takes 1.9 seconds, checks it, and pages the on-call engineer. Only then does it ask for a draft, which takes 1.4 seconds, checks the draft, and posts it as a private note. The agent reads and sends](images/sequence.svg)

The page goes out in the middle, before the draft exists. An engineer with data loss on their hands does not wait for a polite email to be written.

This is the core, from [code/service.py](code/service.py), with its options left out:

```python
def handle(ticket_text: str) -> Handled:
    record, calls, reason = triage(ticket_text)
    done = Handled(ticket_text, route(record), record, None, reason, calls=calls)
    if record is None or record["label"] in NO_DRAFT:
        return done
    done.draft, draft_calls, done.draft_problems, done.rejected_drafts = write_draft(ticket_text, record)
    done.calls += draft_calls
    return done
```

Every early exit leaves the agent with *less*: no record, or no draft. None of them ends with a guess. Here is one ticket through it:

```text
TICKET  I was charged $29 twice on November 3. Please refund one of the charges.
RECORD  {"label": "billing", "refund_requested": true, "refund_amount": 29,
         "invoice_numbers": [], "happened_on": "2026-11-03", "summary": "[...]"}
ROUTE   billing team
DRAFT   Hello,

        Thank you for telling us about the two $29 charges on November 3. We
        understand why this needs fixing quickly. An agent will check both
        charges in our billing system. If the second charge is confirmed as a
        duplicate, it is refunded in full, and the refund goes back to your
        original payment method within 10 business days of approval. We will
        write to you once the check is done.

        Tallybook Support
USED    2 calls, 3.8s, $0.00040
```

It states a policy that exists, with its condition, and it does not explain why the charge happened, because nothing it was given says why.

## The data model

![The data model. A ticket has one record, one or two drafts, and one row in the step log for each step: every model call, and the page. The status column on the ticket and the key of ticket id plus step make a repeated job harmless](images/data-model.svg)

**Jobs run twice.** Queues deliver a message again when a worker crashes halfway. So before each step, the worker looks for its row in `step_log` by ticket, step and attempt. If the row is there, the step is skipped. Without this, a retry pages the engineer twice. One gap is left: the worker can crash after it sends the page and before it writes the row. A second page is better than none, so we accept that.

**`sent_text` is the most valuable column here.** The difference between the draft and what the agent sent is a free example of a wrong draft, corrected by someone who knows the job. Part 4 builds a test set from it.

**`prompt_version` and `model`** let you answer "what changed on Tuesday?"

Tickets contain card numbers and home addresses, because people type them in. Decide who may read these tables, and when rows are deleted, before the first ticket arrives.

## The decisions

### Two calls, not one

**Options:** one call that returns the record and the draft together, or two.

**Chosen:** two. The page does not wait for the draft. A bad draft can be redone alone. Each step can have its own model and prompt. And the drafter is given one policy, not all six.

I expected one call to be cheaper. It was not. When I ran both on the same tickets, one call came to $562 a month and two came to $452, because every ticket had to carry the policies for all labels.

**What would change it:** a service that only labels, or a provider with very high latency per call.

### The small model for both

**Options:** a small model at $0.10 and $0.50 per million tokens in and out, or a large one at $4 and $20.

**Chosen for triage:** small. It filled in 92 of 93 records correctly, and the large one 93, at 28 times the price.

**Chosen for drafts:** small, for now. Our checks could not tell the two models' drafts apart, but they do not measure whether a draft is *good*. The large model would cost $8,365 a month. The log will show whether agents rewrite most drafts, and that would change the choice.

**A cascade** is the tempting third option: use the small model, and ask the large one when something looks wrong. It needs a signal that something *is* wrong. Our signal was a failed check, and the small model's wrong record passed every check. The large model was never called.

### Leave thinking on for triage

These models can reason before they answer, and you pay for that text as output. It was 58% of our output tokens. Turning it off cut the bill by 38% and halved the slowest times.

It also broke one ticket, in all three runs. "The invoice numbers skip from 104 to 106" is a bug report. Without thinking it was labeled `other`, the label for thank-you notes, which gets no draft and no team. The customer would never have heard from us.

**Chosen:** on. **What would change it:** a better prompt that fixes that ticket, shown by the test set. Because of this failure, the design also sends `other` to a list that a person skims once a day. A label that ends in silence needs someone looking at it.

### Checks on every draft

A draft has no right answer to compare with, so code can catch only a few specific faults ([code/draft_checks.py](code/draft_checks.py)):

```python
# Every number in the draft must come from somewhere we can point to.
known = numbers_in(ticket_text) | numbers_in(policy) | numbers_in(str(record))
strangers = sorted(numbers_in(draft) - known)
if strangers:
    problems.append(f"the draft contains a number that is not in the ticket, the record or the policy: {', '.join(strangers)}")
```

It also looks for links that are not in the policy, refunds stated as done, gaps such as `[name]`, the wrong language, and drafts that are too long. A draft that fails goes back once with the list of problems. If it fails again, it is withheld.

Do not trust these too far. My refund check first flagged "if the charge is confirmed as a duplicate, it is refunded in full", which is our policy, stated correctly. After I fixed that, it misses "we refunded your charge today". And it reads only English. Checks like these reduce the number of bad drafts. They do not show that a draft is good.

## How it fails

![Where the service can fail and what happens then. Queue: the model's API is down; tickets wait and agents work as before. Record: reply is cut off or not valid; one more try, then a person. Record: label is wrong but looks fine; the team passes it on and the edit is logged. Route: a real ticket labeled other; a person skims the other list every day. Draft: states a policy we lack; checks catch some, the agent is the last stop. Draft: fails the checks twice; withheld. Agent: approves without reading; plant wrong drafts and count the catches](images/failures.svg)

### The provider is down

A 429 error means you hit a limit, and a 529 means the provider is overloaded. The Python library retries both twice, within seconds. That helps with a short spike and does nothing for a monthly spending cap. The queue is the real protection. Tickets wait, agents can still open them, and the support team works as it did before the service existed. *When this service fails, it should fail back to the old way of working.*

### The customer writes instructions

A ticket is text from a stranger, pasted into your prompt. We put tags around the ticket and the policy. One of my test customers typed those tags:

![A customer writes a closing ticket tag and then a policy tag of their own. Pasted into the prompt as it is, the customer's text looks like our policy. With the angle brackets swapped for look-alikes, it stays inside the ticket](images/injection.svg)

In one run the small model believed it and drafted "Tallybook gives 12 months free to every customer who asks for it." That draft passed every check. The first defense is one line, which swaps the brackets before the text goes into the prompt:

```python
def no_tags(ticket_text: str) -> str:
    return ticket_text.replace("<", "‹").replace(">", "›")
```

It closes this one hole. It does not solve the problem, which is called **prompt injection** and has no complete solution. What protects us more is the shape of the design: the model that reads strangers' text can only write text, and a person reads what it writes. Show drafts to that person as plain text, never as HTML. Part 4 has a chapter on this.

### The agent stops reading

"A person approves everything" sounds safe. In a 2025 study, twenty doctors reviewed AI-drafted replies to patients, some with planted errors. Between 35% and 45% of the wrong drafts were sent with no edits at all. After a hundred good drafts, people stop checking.

So help the reviewer. Keep drafts short, since ours average 75 words. Show the policy text beside the draft. And now and then, plant a draft with a known mistake and count how often it is caught. That turns "a person checks" into a number.

While I was rewriting this chapter, the service drafted a reply that asked the customer for the last four digits of their card. Nothing in the policy asks for that. Every check passed it. Only a person who was really reading would have stopped it.

> [!WARNING]
> **Gotcha**
> The output limit covers the model's thinking as well as its answer. I allowed 600 tokens for a 110-word draft, and three drafts were cut off halfway, because the thinking had used the allowance. Set `max_tokens` from what you measure, thinking included, and check `stop_reason` on every reply.

## What changes with size

![How the design changes with volume. Hundreds a day: a script on a timer, no queue. Tens of thousands a month: a webhook, one queue and a worker. A million a month: two queues, several workers, limits watched. The two model calls and the checks are the same at every size](images/scaling.svg)

Start on the left. `handle(ticket)` is the same function in all three columns, and only what surrounds it grows. The arithmetic for the right-hand column, from [code/estimate.py](code/estimate.py):

```text
tickets    1,000,000 a month       = 23 a minute on average, 116 at a peak of 5 times that
triage     1,106 tokens in, 280 out × $0.10 and $0.50 a million   = $251
drafts       656 tokens in, 273 out, for 97 tickets in 100        = $209
total                                                               $460 a month
workers    116 a minute × 1.9 s    = 4 triage calls running at once, so 5 workers
```

The total is a little above the $452 from earlier because it uses the token counts of a different run. The peak of five times the average is a guess. The per-minute limits are far away, but the provider's first paid tier stops at $500 a month, and $460 sits just under it. Check the monthly cap before launch, because no retry gets past that one.

Now compare with the people. At three minutes a ticket, which is also a guess, a million tickets are 50,000 hours of work a month. The model bill hardly matters. What matters is whether the drafts save time, and what one bad reply costs.

> [!TIP]
> **Quick takeaway**
> Let the model write, let plain code check, and let only checked results move on. Put a queue in front, so that an outage means the old way of working. Decide what each kind of mistake costs, and spend your care there: a cheap model for the label, and for the reply, a short draft, checks, and a person who is helped to say no.

## Chapter test

1. Draw the components from memory. Mark each place where a ticket can wait, and what happens if that part stops.
2. Add an eighth label to the service. List every file and box that changes.
3. Write the "have I done this step already?" check against `step_log`. Then run the same ticket twice.
4. Add a check that catches a draft asking for card details. Write two harmless drafts that it must not flag.
5. Add a hostile ticket to `hostile_tickets.py`. Before running it, write down what you expect.
6. Redo the monthly arithmetic for tickets of 1,000 tokens. Does the design still fit the budget?

## Running the code

You need an Anthropic API key in a `.env` file at the repo root.

```bash
CODE=book/part-1-foundations/04-design-ticket-triage/code

# One ticket end to end, then all 31 tickets, with small and then large drafts. About 80 cents
uv run --env-file .env $CODE/service.py

# The arithmetic for a million tickets. Calls no model
uv run $CODE/estimate.py

# Six tickets that try to give the model instructions
uv run --env-file .env $CODE/hostile_tickets.py
```

The folder also holds the scripts behind the decisions: `one_call_or_two.py`, `cascade.py` and `thinking_off.py`. Running everything costs about two dollars. Your numbers will differ a little, for the reasons chapter 2 gives.

## Sources

All read in December 2026.

- The invented policy and the company's reply: [r/cursor, April 14, 2025, archived copy](http://web.archive.org/web/20250416013747/https://old.reddit.com/r/cursor/comments/1jyy5am/psa_cursor_now_restricts_logins_to_a_single/), and [The Register, April 18, 2025](https://www.theregister.com/2025/04/18/cursor_ai_support_bot_lies/)
- Planted errors that reviewers missed (abstract only): [Biro et al., npj Digital Medicine, 2025](https://pubmed.ncbi.nlm.nih.gov/40275104/)
- A support bot whose output ran in the agent's browser, which is why drafts are shown as plain text: [Cybernews, August 18, 2025, archived copy](http://web.archive.org/web/2025/https://cybernews.com/security/lenovo-chatbot-lena-plagued-by-critical-vulnerabilities/)
- [Anthropic's prices](https://platform.claude.com/docs/en/about-claude/pricing), [rate limits and monthly caps](https://platform.claude.com/docs/en/api/rate-limits), [errors and retries](https://platform.claude.com/docs/en/api/errors), and [thinking](https://platform.claude.com/docs/en/build-with-claude/thinking)

## What changed

- 2026-12-13: First published.
- 2026-12-27: Fixed errors found in review.
- 2026-12-28: Rewritten as a system design, with diagrams for the context, components, one ticket, data model, failures and scaling. The experiment write-ups are gone; their scripts are still in `code/`.
