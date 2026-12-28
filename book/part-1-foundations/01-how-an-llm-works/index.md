# How an LLM works

You send some text to a large language model (LLM) and a reply comes back. This is what happens in between:

![One request to a language model. On your side, your code builds a request from instructions, the history in your own database and the new message. On the provider's side, the API checks the key and limits, a tokenizer flattens everything to one text and cuts it into tokens, the model scores every possible next token, one is picked and added, and the model runs again until it stops. The response holds the text, a stop reason and the token counts](images/request.svg)

The left side is yours to build. The right side is a service you call. Most bugs in LLM applications come from expecting the right side to do something it does not do: remember the last message, know today's date, or notice that it is wrong.

In this chapter we make one call, then follow it through the right side of the picture, so that you know why the model behaves as it does. Then we build the left side one problem at a time, and end with a small chat program that behaves well.

## One call

```python
response = client.messages.create(
    model="claude-haiku-5-5",
    max_tokens=2000,                                # the most it may write
    system="You are a helpful geography tutor.",    # our instructions
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)

print("".join(block.text for block in response.content if block.type == "text"))
print(response.stop_reason)
print(response.usage.input_tokens, "tokens in,", response.usage.output_tokens, "tokens out")
```

```text
The capital of France is **Paris**.
end_turn
29 tokens in, 14 tokens out
```

The full file is [code/first_call.py](code/first_call.py). Three things in the response matter in every application:

- **The text.** It arrives as a list of blocks, because a response can also hold other things, such as thinking or a tool call.
- **`stop_reason`.** Why the model stopped. `end_turn` means it finished. Anything else needs handling.
- **`usage`.** What you pay for: tokens in and tokens out.

## Inside the model

Now the right side of the picture, with one prompt all the way through.

![The journey of one prompt: the text is cut into tokens, each token becomes a vector, attention mixes the vectors, the model scores every possible next token, one token is picked and added to the text, and the loop runs again](images/journey.svg)

The model does one small thing: it predicts the next piece of text. That piece is added to the end, and the model predicts again. A full reply is this loop running a few hundred times.

### The model is a frozen file

A **model** is a very large file of numbers, called **weights**. There is no database of facts in it and there are no rules written by a person. The numbers come from training:

![Training in stages: pretraining on a huge amount of text produces a base model, post-training produces a chat model, and the released model is the same file with its weights frozen](images/training.svg)

**Pretraining** hides the next piece of a text, asks the model to predict it, and nudges the numbers when it is wrong. **Post-training** does more of this with examples of good answers, so that the model replies to a question and does not simply continue it.

Then the weights are **frozen**. The model does not learn from your calls, and it knows nothing that happened after its training data was collected.

### Tokens: what goes in

A model does not read letters or words. A **tokenizer** cuts the text into pieces from a fixed list, and each piece, a **token**, gets a number. Common words are one token. Rare words fall apart into several.

You can see why by building one. Start from single characters, find the two neighbors that appear together most often, merge them, and repeat:

```python
def learn_merges(text: str, how_many: int) -> list[tuple[str, str]]:
    """Find the most common neighboring pairs, one merge at a time."""
    words = [list(word) + ["_"] for word in text.split()]  # "_" marks the end of a word
    merges = []
    for _ in range(how_many):
        pairs = Counter()
        for word in words:
            pairs.update(zip(word, word[1:]))
        if not pairs:
            break
        best = pairs.most_common(1)[0][0]
        merges.append(best)
        words = [apply_merge(word, best) for word in words]
    return merges
```

Trained on five sentences about tokens and models, [our version](code/tokens_from_scratch.py) keeps `tokens` whole and cuts `zebra`, which it never saw, into five pieces. It never fails on a new word. It only uses more tokens.

What this means for you:

- **You pay per token, and limits are in tokens.** Never count words. Ask the API:

  ```python
  client.messages.count_tokens(model=MODEL, messages=[{"role": "user", "content": text}]).input_tokens
  ```

- **Every message has overhead.** `Hello` on its own counts as 11 tokens on Claude Opus 5.5, because the API adds the markers around a message.
- **Languages differ.** A Hindi greeting of 13 characters took 19 tokens where an English one of the same length took 14. Measure with your users' text.
- **Tokenizers change between models.** Anthropic says its models from Opus 4.7 on produce about 30% more tokens for the same text than earlier ones. Count again when you upgrade.
- **Letters are hidden.** The model sees `strawberry` as numbered pieces, not ten letters. Counting letters and exact arithmetic are jobs for code.

### Attention: how the pieces affect each other

Each token becomes a **vector**, a list of numbers that stands for its meaning. But "bank" has the same vector beside a river and beside money. **Attention** fixes that. Each token looks at the tokens before it, decides how relevant each one is, and mixes in some of their numbers.

![Attention in the sentence "the river bank": bank pays 5% of its attention to "the", 36% to "river" and 58% to itself, and its numbers move from money 0.60, nature 0.60 to money 0.36, nature 0.72](images/attention.svg)

The whole idea fits in one function. This toy uses vectors of two numbers, "about money" and "about nature":

```python
def attend(sentence: list[str], position: int) -> tuple[list[float], list[float]]:
    """Return the attention weights and the new vector for one word."""
    me = VECTORS[sentence[position]]
    others = [VECTORS[word] for word in sentence]
    weights = softmax([SHARPNESS * dot(me, other) for other in others])
    new_vector = [
        sum(weight * other[i] for weight, other in zip(weights, others))
        for i in range(len(me))
    ]
    return weights, new_vector
```

Score how similar the words are, turn the scores into weights that add up to 1, and mix. (`softmax` does the middle step.) A real model has vectors of hundreds or thousands of numbers, learns what to compare, and does this in many layers. The toy is [code/toy_attention.py](code/toy_attention.py).

You will never write attention for work, but three of its properties reach your application:

- **It is a fixed budget.** The weights always add up to 1, so every word you add takes a share from the others. This is one way to picture why a long, padded prompt can do worse than a short one.
- **It compares every token with every token before it.** Twice the input is about four times the comparing. Long inputs are slower.
- **It does not know who wrote a token.** Your instructions, the user's message and a pasted web page are mixed by the same rule. There is no wall between instructions and data. Part 4 is about living with that.

### Picking the next token

After the last layer, the model gives a **score** to every token it knows. It has not chosen anything yet. Choosing is a few lines of ordinary code, called **sampling**:

```python
def probabilities(scores: dict[str, float], temperature: float) -> dict[str, float]:
    """Softmax with temperature: divide each score, then normalize to sum to 1."""
    scaled = {token: score / temperature for token, score in scores.items()}
    biggest = max(scaled.values())
    exps = {token: math.exp(value - biggest) for token, value in scaled.items()}
    total = sum(exps.values())
    return {token: value / total for token, value in exps.items()}


def sample(probs: dict[str, float], rng: random.Random) -> str:
    """Pick one token at random, weighted by its probability."""
    return rng.choices(list(probs), weights=list(probs.values()))[0]
```

Yes, it rolls a dice. "Paris" is very likely after "The capital of France is", and "London" is unlikely but on the list.

**Temperature** divides the scores first. A low temperature makes the best token win almost every time, and a high one gives the others a chance. You can play with it in [code/temperature_from_scratch.py](code/temperature_from_scratch.py), along with **top-k** and **top-p**, which cut off the unlikely tokens before the pick.

> [!WARNING]
> **Gotcha**
> Many tutorials tell you to set `temperature=0`. On current models you often can't. Claude Opus 5.5 rejects the field with an error, OpenAI's guide for its current model says to leave it out, and current Gemini models ignore it. If you use it at all, keep it in the configuration of each model, so that an upgrade does not break your calls.

> [!TIP]
> **Quick takeaway**
> A model is a frozen function. A sequence of tokens goes in, and a score for every possible next token comes out. Everything it knows about your request is in that sequence.

## Your side: six things the model does not do

Each of these follows from the loop above. For each one: what you will see, why it happens, and what to build.

### 1. It does not remember

**You see:** "What is the capital of France?" works. "And of Italy?" gets a confused reply.

**Why:** a call starts from nothing. Before the model runs, your list of messages is flattened into one text with markers in it, and that text is all there is:

```python
def render(messages: list[dict[str, str]]) -> str:
    """Flatten a list of messages into the one document the model continues."""
    document = ""
    for message in messages:
        document += f"<|{message['role']}|>\n{message['content']}\n<|end|>\n"
    return document + "<|assistant|>\n"  # "your turn": the model writes from here
```

(The markers are invented. Every model family has its own.)

**Build:** store the conversation yourself, and send all of it on every turn, including the model's own replies.

![Three requests in one chat: the first sends the instructions and question 1, the second sends those again with reply 1 and question 2, the third sends everything again with reply 2 and question 3](images/resend.svg)

The feeling that a chatbot remembers you is made entirely by the application.

### 2. It does not manage its own window

**You see:** long chats become slow and expensive, and one day a request is rejected.

**Why:** the **context window** is the most tokens a model can handle in one request, and everything shares it: instructions, history, pasted files and the reply. Since each turn sends all the earlier ones again, the total grows much faster than the conversation:

```python
def input_tokens(turn: int, attachment: int = 0) -> int:
    """Tokens we send on a given turn: instructions, all earlier turns, the new message."""
    earlier_turns = (turn - 1) * (USER_MESSAGE + attachment + REPLY)
    return SYSTEM_PROMPT + earlier_turns + USER_MESSAGE + attachment
```

With 2,000 tokens of instructions, questions of 150 and replies of 400, a chat of 100 turns is 55,000 tokens long. You will have sent nearly three million to get there. Paste a 20,000-token file on every turn, and even a window of a million tokens is full after 47:

![The 1,000,000-token context window on turn 47, drawn to scale: pasted files take 940,000 tokens, 32,550 are still free for the reply, earlier replies take 18,400, our questions 7,050 and our instructions 2,000](images/window.svg)

**Build:** a budget in tokens, set by you and well below the window. When a conversation goes over it, drop or summarize the oldest turns. Send the part of a file that matters, not the file (that is Part 2). Prompt caching makes repeated text cheaper (Part 5).

> [!WARNING]
> **Gotcha**
> Fitting in the window does not mean the model will use it well. Studies keep finding that accuracy drops as the input grows, and that material in the middle is used least. Put the important parts first or last. Also check that nothing was cut: some tools for running models on your own machine, such as Ollama, drop what does not fit with only a line in a log. Compare `usage.input_tokens` with what you meant to send.

### 3. It does not tell you loudly that a reply is incomplete

**You see:** half a sentence, broken JSON, or an empty reply that you were still billed for. No exception.

**Why:** the reply reached `max_tokens`. That is a normal response as far as the API is concerned. Current models also **think** before they answer: they write hidden tokens first, which are billed as output and count toward the same limit. If the limit is tight, all of it can go to thinking.

**Build:** read `stop_reason` before you use a reply.

- `end_turn`: use it.
- `max_tokens`: the reply is cut off. Raise the limit, or show it marked as incomplete. Sending the same request again will not help.
- `refusal`: the model declined. Tell the user.
- `tool_use`: the model wants your code to do something. That is Part 3.

Set `max_tokens` well above the length you expect. You pay for what is written, not for the limit.

### 4. It does not give the same answer twice

**You see:** a test that compares the reply with an exact string fails one run in twenty.

**Why:** the dice, first. But even with the dice removed, replies differ. Computers round decimal numbers, so adding the same numbers in another order gives a very slightly different total. A busy server groups requests differently each time, and that changes the order. When two tokens are nearly tied, a tiny difference picks the other one, and every token after it follows a different text. One lab sent a prompt 1,000 times at temperature 0 and got 80 different replies. ([code/float_order.py](code/float_order.py) shows the effect in a few lines.)

**Build:** tests that check what matters: the parsed value, the fields that must be present, the facts that must appear. Run each more than once. Chapter 2 builds such a test.

### 5. It does not know the date, or your data

**You see:** "I don't have access to real-time information", or an answer about last year's version of a library.

**Why:** the weights were frozen on some past date. Even the months just before that date are covered thinly. Your prices, your users and your documents were never in the training data at all. Chat apps hide the first problem by quietly adding today's date to the conversation. A plain API call does not.

**Build:** put what the model needs into the request. The date is one line in the instructions. Finding the right pieces of your own documents is Part 2.

### 6. It does not check whether it is right

**You see:** a confident answer that is false. This is called a **hallucination**.

In 2024, a researcher noticed that models kept telling people to run `pip install huggingface-cli`. No such package existed. The researcher registered the name with an empty package, and it was downloaded more than 15,000 times in three months. Someone else could have put anything in it.

**Why:** look at the loop again. There is no step where a fact is looked up. The model writes *likely* text, and after `pip install` the likely text was the name everybody calls that tool. The same mistake comes back again and again, because the weights that produce it are frozen. Asking the model not to hallucinate does not add the missing step.

You can watch this happen in a model small enough to read. It counts which word followed which in six sentences:

```python
def learn(text: str) -> dict[str, Counter]:
    """For every word, count the words that came right after it."""
    table: dict[str, Counter] = defaultdict(Counter)
    words = text.split()
    for word, following in zip(words, words[1:]):
        table[word][following] += 1
    return table
```

Then it writes by picking a next word, over and over. Given "the capital of france is", it writes "rome" almost half the time, with a full stop at the end. It only looks one word back, and after "is" both cities are equally likely. A real model looks much further back and is wrong far less often, but the wrong answer comes out in the same calm tone. The file is [code/bigram_model.py](code/bigram_model.py).

**Build:** the missing step. Anything the model *names*, such as a package, a link, a citation or a quote, gets checked against a source you trust before anyone uses it.

![Checking what a model names. The reply says pip install huggingface-cli. Your code takes the name out and looks it up in a source you trust. If it is there, the command is shown. If not, it is held back, with the reason](images/verify.svg)

"Exists" is not enough for a trusted source, as the package story shows. For packages, use the list your team has approved.

Two more things help. Give the model the facts in the request, so that the likely text is also the true text. And tell it that "I don't know" is an acceptable answer.

## Putting it together: a chat that behaves

Here is one turn of a chat with all of this in place:

![One turn of a chat, in order. The browser sends a message to your server. The server loads the history from its messages table, drops the oldest turns if the budget is exceeded, and sends instructions, history and the new message to the model API. Tokens stream back through the server to the browser. The server checks the stop reason and saves the question and the reply](images/turn.svg)

And in code, with a Python list in place of the messages table:

```python
def instructions() -> str:
    return f"You are a helpful geography tutor. Today is {datetime.date.today():%A, %d %B %Y}."


def fit(history: list[dict]) -> list[dict]:
    """Drop the oldest question and reply until the request is within budget."""
    while len(history) > 1:
        size = client.messages.count_tokens(model=MODEL, system=instructions(), messages=history).input_tokens
        if size <= BUDGET:
            break
        history = history[2:]
    return history


def turn(history: list[dict], text: str) -> list[dict]:
    """Send one message, print the reply as it arrives, and return the new history."""
    history = fit(history + [{"role": "user", "content": text}])
    with client.messages.stream(model=MODEL, max_tokens=2000, system=instructions(), messages=history) as stream:
        for piece in stream.text_stream:
            print(piece, end="", flush=True)
        reply = stream.get_final_message()
    print()
    if reply.stop_reason == "max_tokens":
        print("[the reply was cut off at the limit]")
    answer = "".join(block.text for block in reply.content if block.type == "text")
    if not answer:
        print(f"[no answer: {reply.stop_reason}]")
        return history[:-1]  # forget the question too, so roles keep alternating
    return history + [{"role": "assistant", "content": answer}]
```

```text
> What is the capital of France?
The capital of France is **Paris**.
> And of Italy?
The capital of Italy is **Rome**.
> What day is it today?
Today is **Monday, 28 December 2026**.
```

This is [code/chat.py](code/chat.py). It uses **streaming**: the text is shown as it is written, so the user is not left looking at an empty screen. `stop_reason` only arrives at the end of the stream, so by the time you learn that a reply was cut off, the user has already read it. Show a note; do not pretend it did not happen.

## What breaks in production

- **The provider is slow or down.** Set a timeout and retry with growing pauses. The SDK retries a little on its own. Decide what the user sees when that is not enough.
- **You reach a rate limit.** Limits count requests and tokens per minute, so one user with huge files can block the others. Put a budget on each user.
- **History is dropped, and the user notices.** `fit` forgets the oldest turns silently. If the first message says "my order number is 4721", it goes first. Keep such facts outside the history and add them to the instructions.
- **The model is replaced.** A new version means new token counts, new accepted settings and new behavior. Name the exact model in configuration and test before switching.
- **You cannot explain last Tuesday.** Log the model, the token counts, the stop reason and the time for every call. Take care with the text itself: it is your users' data.

> [!TIP]
> **Quick takeaway**
> The model turns a sequence of tokens into a score for the next one, and the loop repeats. It sees only what you send, it keeps nothing, and no step checks for truth. So your code keeps the history, controls its size, supplies the facts, reads `stop_reason`, and checks whatever the model names.

## Chapter test

1. Draw the first figure from memory. Mark which side each box is on, and what you would log at each one.
2. Rebuild the word-pair model from an empty file. Then let it look two words back. Does "the capital of france is" still end in "rome"?
3. Run `chat.py` with `BUDGET = 200` and tell it your name. After how many turns does it forget? Change it so that it doesn't.
4. Set `max_tokens` to 15 in `chat.py`. What does the user see, and what goes into the history?
5. Write a test for `chat.py` that passes however the reply is worded, and fails if the date is missing from the instructions.
6. Write the `verify` step for Python packages: take the names out of a reply, and compare them with your project's own dependencies.

## Running the code

The from-scratch files need only Python. The three that call a model need an Anthropic API key in a `.env` file at the repo root. All of them together cost a few cents at most.

```bash
CODE=book/part-1-foundations/01-how-an-llm-works/code

uv run --env-file .env $CODE/first_call.py
uv run --env-file .env $CODE/chat.py

# The parts of the model, from scratch
uv run $CODE/bigram_model.py
uv run $CODE/tokens_from_scratch.py
uv run $CODE/toy_attention.py
uv run $CODE/temperature_from_scratch.py

# Why replies differ, what a chat really sends, how fast the window fills
uv run $CODE/float_order.py
uv run $CODE/chat_as_one_document.py
uv run $CODE/context_budget.py

# Token counts, limits, memory, the date and thinking, against a real model
uv run --env-file .env $CODE/ask_claude.py
```

## Sources

All read in December 2026. Limits, prices and parameters change often, so check the vendor pages before relying on them.

- The `huggingface-cli` package: [The Register, March 2024](https://www.theregister.com/2024/03/28/ai_bots_hallucinate_software_packages/)
- Knowledge cutoffs are fuzzy: [Cheng et al., "Dated Data"](https://arxiv.org/abs/2403.12958) and [Anthropic's models overview](https://platform.claude.com/docs/en/about-claude/models/overview)
- Byte-pair encoding for text: [Sennrich et al., 2015](https://arxiv.org/abs/1508.07909)
- Token counts change between models: [Anthropic, token counting](https://platform.claude.com/docs/en/build-with-claude/token-counting)
- The transformer: [Vaswani et al., "Attention Is All You Need"](https://arxiv.org/abs/1706.03762)
- Sampling settings on current models: [Anthropic](https://platform.claude.com/docs/en/build-with-claude/working-with-messages), [OpenAI](https://developers.openai.com/api/docs/guides/latest-model), [Google](https://ai.google.dev/gemini-api/docs/prompting-strategies)
- 1,000 runs, 80 replies: [Thinking Machines, "Defeating Nondeterminism in LLM Inference"](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- Chat templates: [Hugging Face, chat templating](https://huggingface.co/docs/transformers/en/chat_templating)
- The API keeps no conversation: [Anthropic, working with messages](https://platform.claude.com/docs/en/build-with-claude/working-with-messages)
- Long inputs: [Liu et al., "Lost in the Middle"](https://arxiv.org/abs/2307.03172), [Chroma, "Context Rot"](https://www.trychroma.com/research/context-rot) (Chroma sells a search database, so read it as evidence from an interested party) and [Anthropic, context windows](https://platform.claude.com/docs/en/build-with-claude/context-windows)
- Silent truncation in Ollama: [issue 7043](https://github.com/ollama/ollama/issues/7043) and [context length docs](https://docs.ollama.com/context-length)
- Stop reasons: [Anthropic, handling stop reasons](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons)
- Thinking tokens: [Anthropic, thinking](https://platform.claude.com/docs/en/build-with-claude/thinking)

## What changed

- 2026-12-08: First published.
- 2026-12-13: Redrew the diagrams.
- 2026-12-27: Fixed errors found in review.
- 2026-12-28: Rewritten around one request and the application that sends it, ending in a small chat program. The formulas, result tables and most of the measurements are gone; the scripts are still in `code/`.
