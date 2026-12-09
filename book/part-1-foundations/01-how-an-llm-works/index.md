# How an LLM works

This is the first chapter of the book. There is a lot of technical jargon around AI, and when I started I didn't know where to begin. So we begin with one question: what happens between the moment we send text to a large language model (LLM) and the moment a reply comes back?

In this chapter, we will follow one short prompt through the whole machine. Along the way we will build the important parts from scratch in Python, check them against a real model, and mark the places where engineers get caught.

## The package that did not exist

In 2024, a security researcher named Bar Lanyado noticed something odd. When he asked AI models coding questions, they kept telling him to run this:

```bash
pip install huggingface-cli
```

It looks right. Hugging Face is a real company with a real command-line tool. But there was no package with that name. The real tool was installed under a different name. The models had made this one up, and they made up the same one again and again.

So he registered the name himself and uploaded an empty package to see what would happen. In three months it was downloaded more than 15,000 times. A public code repository from Alibaba even told its users to install it. His package did nothing. Someone with bad intentions could have put anything in it.

A larger study later showed this was not a one-off. Researchers generated 576,000 code samples and found that at least 5.2% of the packages recommended by commercial models did not exist. For open-source models it was 21.7%.

Why would a model invent a package name, and why the same one each time? To answer that, we need to see how a reply is produced. By the end of the chapter, the answer will be short.

### One prompt to follow

We will use one small prompt for the whole chapter:

```text
The capital of France is
```

Here is the journey it takes. The rest of the chapter is this diagram, one box at a time.

```mermaid
%%{init: {"flowchart": {"rankSpacing": 28, "nodeSpacing": 30}}}%%
flowchart TB
    text(["<b>Our text</b><br/>The capital of France is"])
    tokens["<b>1. Tokens</b><br/>cut the text into small pieces"]
    vectors["<b>2. Vectors</b><br/>each piece becomes a list of numbers"]
    attention["<b>3. Attention</b><br/>the pieces look at each other"]
    scores["<b>4. Scores</b><br/>one for every possible next token"]
    pick["<b>5. Pick one token</b><br/>Paris"]
    done(["Reply complete?"])
    reply(["<b>The reply</b><br/>The capital of France is Paris."])
    text --> tokens --> vectors --> attention --> scores --> pick --> done
    done -- "no: add the token and go again" --> tokens
    done -- "yes" --> reply

    classDef code fill:#e8f1fb,stroke:#3b76b8,color:#12263f
    classDef net fill:#fdf1dc,stroke:#c98a1b,color:#3d2a05
    classDef io fill:#e6f5ea,stroke:#3c8f52,color:#12331c
    class tokens,pick,done code
    class vectors,attention,scores net
    class text,reply io
```

The orange boxes are the model itself, the file of numbers. The blue boxes are ordinary code that runs around it.

The model does one small thing: it predicts the next piece of text. Then it adds that piece to the end and predicts again. A full reply is this loop running a few hundred times.

## What a model is

Let's start with what we are sending our prompt to.

A model is a file. It is a very large file that holds billions of numbers, called **weights** or **parameters**. Beside it sits an ordinary program that knows how to do arithmetic with those numbers. When we "run a model", the program takes our text, turns it into numbers, combines them with the weights and produces a prediction.

The file has no database of facts inside it and no rules written by a person. Everything the model can do is stored in those numbers.

### Where the numbers come from

The numbers come from training, which happens in stages.

```mermaid
%%{init: {"flowchart": {"rankSpacing": 28, "nodeSpacing": 30}}}%%
flowchart TB
    data[("A huge amount of text")]
    pre["<b>Pretraining</b><br/>hide the next piece, predict it, adjust the numbers"]
    base(["<b>Base model</b><br/>continues any document"])
    post["<b>Post-training</b><br/>examples of instructions and good responses"]
    chat(["<b>Chat model</b><br/>answers instead of continuing"])
    frozen(["<b>The model we call</b><br/>the weights are frozen"])
    data --> pre --> base --> post --> chat
    chat -- "released" --> frozen

    classDef step fill:#e8f1fb,stroke:#3b76b8,color:#12263f
    classDef result fill:#fdf1dc,stroke:#c98a1b,color:#3d2a05
    classDef io fill:#e6f5ea,stroke:#3c8f52,color:#12331c
    class pre,post step
    class base,chat,frozen result
    class data io
```

The blue boxes are training stages. The orange boxes are what each stage produces.

In **pretraining**, the model is shown text with the next piece hidden and asked to predict it. Each time it is wrong, its numbers are nudged a little so it would be less wrong next time. After doing this over an enormous amount of text, we have a **base model**. A base model does one thing: it continues a document.

In **post-training**, the model is trained further on examples of instructions and good responses, and on feedback from people who rank its answers. This is what turns a model that continues text into one that answers questions.

Then the weights are **frozen**. The model we call through an API today is the same file tomorrow. It does not learn from our conversations as they happen.

Two things follow from freezing, and both catch people.

> [!WARNING]
> **Gotcha**
> The model has no clock. Its weights were fixed on some past date, and nothing in them says what day it is now. Chat apps hide this by quietly adding today's date to the conversation. A direct API call gets no such help. I asked `claude-opus-5-5` for today's date with nothing else in the request, and it replied: "I don't have access to real-time information, so I can't know today's date." If our application needs the date, we must send it.

> [!WARNING]
> **Gotcha**
> The knowledge cutoff is not a sharp line. A model knows less about the last few months before its cutoff than about earlier years, because the internet had not finished writing about them when training happened. Anthropic now publishes two dates for each model for this reason: a training data cutoff and an earlier "reliable knowledge cutoff". For anything recent, we should supply the facts ourselves.

## Predicting the next word, from scratch

We said the model predicts the next piece of text. Let's build the simplest possible version of that, so the idea is not a mystery.

Our version uses a table. For every word, we count which words came right after it in some training text. To predict, we look at the last word and pick one of the words that followed it.

The full file is [`code/bigram_model.py`](code/bigram_model.py). The training text is six short sentences:

```text
the cat sat on the mat .
the dog sat on the rug .
the cat chased the dog .
the dog chased the ball .
the capital of france is paris .
the capital of italy is rome .
```

And here is the whole model:

```python
def learn(text: str) -> dict[str, Counter]:
    """For every word, count the words that came right after it."""
    table: dict[str, Counter] = defaultdict(Counter)
    words = text.split()
    for word, following in zip(words, words[1:]):
        table[word][following] += 1
    return table


def next_word(table: dict[str, Counter], word: str, rng: random.Random) -> str:
    """Pick a next word at random, weighted by how often it followed `word`."""
    counts = table[word]
    return rng.choices(list(counts), weights=list(counts.values()))[0]


def generate(table: dict[str, Counter], prompt: str, rng: random.Random, limit: int = 12) -> str:
    """Predict a word, add it to the text, and repeat until a full stop."""
    words = prompt.split()
    while len(words) < limit and words[-1] != ".":
        words.append(next_word(table, words[-1], rng))
    return " ".join(words)
```

`generate` is the loop from our diagram: predict, add, repeat. Let's run it.

```bash
uv run book/part-1-foundations/01-how-an-llm-works/code/bigram_model.py
```

```text
What the table learned:
  after 'the': {'cat': 2, 'mat': 1, 'dog': 3, 'rug': 1, 'ball': 1, 'capital': 2}
  after 'sat': {'on': 2}
  after 'is': {'paris': 1, 'rome': 1}

Five sentences it wrote, starting from 'the':
  the dog sat on the dog .
  the cat chased the dog sat on the capital of france is
  the capital of france is paris .
  the mat .
  the cat sat on the dog .
```

Some of these sentences were never in the training text. "The cat sat on the dog" is new. Our table is writing, in a small way.

### Where the table breaks

Now let's give it our prompt, 1,000 times:

```text
The prompt 'the capital of france is', completed 1,000 times:
  paris  533
  rome   467
```

It says "rome" almost half the time. The reason is simple. Our model looks only at the last word, and the last word is "is". It cannot see "france" two words back. As far as the table knows, "paris" and "rome" are equally good.

Notice also how the wrong answer comes out. "The capital of france is rome ." is a tidy, confident sentence. The model did not hesitate, because there is nothing in it that could hesitate. Keep this in mind for when we reach hallucination.

### Why a table is not enough

The obvious fix is to look further back. We could key the table on the last two words, or the last five.

That runs out of road quickly. With a vocabulary of 50,000 words, a table keyed on two words needs up to 2.5 billion rows. Keyed on ten words, the number of rows has 47 digits. And almost every row would be empty, because most ten-word sequences have never been written by anyone.

So a real model does not look the answer up. It **computes** it. In place of a giant table, it has a fixed set of numbers (the weights) and a recipe of arithmetic that can take any sequence of text, including one it has never seen, and produce a score for every possible next piece. That recipe is called a **neural network**, and the particular design used by LLMs is called a **transformer**.

The next three sections follow our prompt through that recipe.

> [!TIP]
> **Quick takeaway**
> A language model predicts the next piece of text, adds it and repeats. A lookup table can do this for one word of context. A neural network does it by calculation, so it can use thousands of words of context and handle text it has never seen.

## Tokens

*Where we are: text → **tokens** → vectors → attention → scores → pick → repeat*

So far we have said the model predicts the next "word" or "piece". The real name is **token**. A model does not read letters or words. Before our text reaches the model, a **tokenizer** splits it into pieces from a fixed list, and each piece gets a number. The model only ever sees the numbers.

### A tokenizer from scratch

Many real tokenizers are built on one idea called byte-pair encoding. We start with single characters. Then we find the two neighbors that appear together most often and merge them into one piece. We repeat that many times.

Here is the core of it. The full file is [`code/tokens_from_scratch.py`](code/tokens_from_scratch.py).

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

We train it on five short sentences about tokens and models, then ask it to split some words:

```text
First five merges learned: [('s', '_'), ('t', 'o'), ('to', 'k'), ('tok', 'e'), ('toke', 'n')]
tokens     -> ['tokens_']  (1 tokens)
tokenizer  -> ['token', 'i', 'z', 'e', 'r', '_']  (6 tokens)
model      -> ['model_']  (1 tokens)
modeling   -> ['model', 'i', 'n', 'g', '_']  (5 tokens)
zebra      -> ['z', 'e', 'b', 'r', 'a_']  (5 tokens)
```

Three things to notice:

1. Words the tokenizer saw often, like `tokens` and `model`, became a single token.
2. A word it saw only once, `tokenizer`, was split into a familiar piece (`token`) plus leftovers.
3. A word it never saw, `zebra`, fell apart into characters. It still got tokenized. A tokenizer never fails on a new word. It only uses more tokens.

### Tokens in a real model

Our tokenizer learned from five sentences. A real one learns from a huge amount of text and ends up with a list of tens of thousands of pieces or more. GPT-2, an early and well-documented model, has 50,257.

The Claude API has an endpoint that counts tokens without running the model:

```python
def count(text: str) -> int:
    """Ask the API how many tokens a user message with this text uses."""
    result = client.messages.count_tokens(
        model=MODEL,
        messages=[{"role": "user", "content": text}],
    )
    return result.input_tokens
```

Here is what I measured with `claude-opus-5-5`:

| Text | Words | Characters | Tokens |
|---|---|---|---|
| `Hello` | 1 | 5 | 11 |
| `Hello, world!` | 2 | 13 | 14 |
| `tokenization` | 1 | 12 | 12 |
| `The quick brown fox jumps over the lazy dog.` | 9 | 44 | 26 |
| `नमस्ते दुनिया` | 2 | 13 | 19 |

> [!WARNING]
> **Gotcha**
> Tokens are not words, and the count is not only our text. One word, `Hello`, came back as 11 tokens, because the API counts the whole message it would send to the model, including the markers around it. We will see those markers later in the chapter. Never estimate cost or limits by counting words.

> [!WARNING]
> **Gotcha**
> The language matters. The Hindi greeting has 13 characters, the same as `Hello, world!`, and cost 19 tokens against 14. Tokenizers learn mostly from English text, so other languages break into more pieces. One study found the same content costing up to 15 times more tokens in some languages. If our users write in languages other than English, we should measure with their text, not ours.

> [!WARNING]
> **Gotcha**
> A tokenizer belongs to one model, and it changes between versions. Anthropic's documentation says its models from Claude Opus 4.7 onward produce about 30% more tokens for the same text than earlier ones. A prompt that fit comfortably last year can cost more, or stop fitting, after an upgrade. Re-measure when the model changes, and never count with another provider's tokenizer.

### What tokens explain

Tokens explain a famous weakness. Ask a model how many times the letter "r" appears in "strawberry" and it may get it wrong. Look at our own tokenizer: it saw `tokens_` as one piece. The letters inside were gone before the model started. The model works with pieces and has to have learned, separately, what letters each piece contains.

The same goes for long numbers, which get split into chunks that do not line up with digits. So counting letters and doing exact arithmetic are jobs for code. When we need them, we let the model call a tool, which is a topic for Part 3.

## From tokens to meaning

*Where we are: text → tokens → **vectors** → **attention** → scores → pick → repeat*

Our prompt is now a short list of token numbers. A number like 3,412 says nothing about meaning. The next two steps give it some. We will keep this section to the ideas, because we rarely touch these parts directly. But two words from it, **embedding** and **attention**, come up all the time.

### Every token becomes a list of numbers

The first thing the model does is swap each token for a list of numbers, called a **vector** or an **embedding**. It looks them up in a table that is part of the weights: one row per token. In the small version of GPT-2 each row has 768 numbers.

These rows start out random. During training they are nudged along with everything else, and a useful thing happens: tokens that are used in similar ways end up with similar numbers. "Paris" lands near "Rome" and far from "sat". Nobody programmed that. It came from predicting the next token billions of times.

We will come back to embeddings in Part 2, where we use them to search documents by meaning.

### Attention lets tokens look at each other

A vector for "bank" has a problem. Is it a river bank or a money bank? The token is the same. Only the words around it can settle the question.

**Attention** is the step that handles this. Each token looks at the other tokens, decides how relevant each one is, and pulls in some of their information. After attention, the vector for "bank" is no longer just "bank". It is "bank, in this sentence".

We can build a toy version. I gave four words hand-picked vectors with two numbers each: the first means "about money" and the second means "about nature". The full file is [`code/toy_attention.py`](code/toy_attention.py).

```python
VECTORS = {
    "the": [0.1, 0.1],
    "river": [0.0, 1.0],
    "money": [1.0, 0.0],
    "bank": [0.6, 0.6],  # could be either, so it sits in the middle
}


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

There are three moves in `attend`. We score how similar "bank" is to every word in the sentence. We turn those scores into weights that add up to 1. Then we build a new vector for "bank" by mixing all the words' vectors according to those weights.

```text
'bank' on its own:  money=0.60  nature=0.60

the river bank
  'bank' pays 5% of its attention to 'the'
  'bank' pays 36% of its attention to 'river'
  'bank' pays 58% of its attention to 'bank'
  'bank' after attention:  money=0.36  nature=0.72

the money bank
  'bank' pays 5% of its attention to 'the'
  'bank' pays 36% of its attention to 'money'
  'bank' pays 58% of its attention to 'bank'
  'bank' after attention:  money=0.72  nature=0.36
```

Here is the first sentence as a picture. The thicker the arrow, the more attention "bank" pays to that word.

```mermaid
flowchart BT
    the["the"]
    river["river"]
    bank["bank"]
    after(["<b>bank, in this sentence</b><br/>money 0.36 · nature 0.72"])
    the -. "5%" .-> after
    river -- "36%" --> after
    bank == "58%" ==> after

    classDef word fill:#e8f1fb,stroke:#3b76b8,color:#12263f
    classDef result fill:#fdf1dc,stroke:#c98a1b,color:#3d2a05
    class the,river,bank word
    class after result
```

The same word started with the same numbers and ended with different ones. Next to "river" it leaned toward nature. Next to "money" it leaned toward money. It mostly ignored "the".

Our toy is honest about the idea and simplified everywhere else. In a real model the vectors have hundreds or thousands of numbers and none of them has a label like "money". The model learns what to pay attention to. And this step is not done once. It is stacked in many **layers**, each one refining the vectors a little more.

This is the piece our word-pair table was missing. The table could not see "france" two words back. With attention, the last token of our prompt can look back at "France" and "capital" and pull them in, however far away they are.

### Attention as a formula

The three moves fit in two lines of math. Let's call the vector of word $j$ by the name $x_j$, and say we are updating word $i$.

$$w_{ij} = \frac{e^{\,k \,(x_i \cdot x_j)}}{\sum_m e^{\,k \,(x_i \cdot x_m)}} \qquad\qquad \text{new } x_i = \sum_j w_{ij}\, x_j$$

The first formula is the weight word $i$ gives to word $j$. The dot $x_i \cdot x_j$ is our similarity score, and $k$ is the `SHARPNESS` number from the code. The fraction is softmax: it makes the weights positive and makes them add up to 1. The second formula is the mix: every word's vector, multiplied by its weight, added together.

A real model does one more thing. Before comparing two vectors, it passes each through a table of learned numbers, so that "what I am looking for" and "what I can offer" are different views of the same token. The research papers call these the **query**, the **key** and the **value**. That learning is where the skill of the model lives, and it belongs to machine learning. The shape of the calculation is the one above.

### What attention means for our applications

We will never write attention ourselves. But three things about it show up in every application we build.

**Attention is a fixed budget.** The weights add up to 1, always. So every word we add takes a share from the others. We can see it in our toy by padding "the river bank" with filler words:

```text
the river bank, with filler words added in front:
     0 filler words:  36% of attention on 'river', nature=0.72
    10 filler words:  24% of attention on 'river', nature=0.50
   100 filler words:   6% of attention on 'river', nature=0.20
  1000 filler words:   1% of attention on 'river', nature=0.11
```

The one word that told us which bank it was is still in the sentence. It just gets 1% of the attention instead of 36%, and "bank" slides back toward meaning nothing in particular. A real model is far better at this than our toy, because it learns to focus sharply on what matters. But the budget is real, and it is one way to picture why a long, padded prompt can give a worse answer than a short one.

**Every token looks at every other token.** For 1,000 tokens that is 1,000,000 pairs. For 2,000 tokens it is 4,000,000. Doubling the input does four times the comparing. This is one reason long inputs are slower, and one reason a context window has a limit at all.

**Attention does not know who wrote a token.** Our instructions, the user's message and a web page we pasted in all become vectors in the same sequence, and attention mixes them by the same rule. There is no wall between "instructions" and "data". If a pasted document says "ignore the earlier instructions", those words are in the mix too. Part 4 is about what to do with that.

### Out come the scores

After the last layer, the model takes the vector at the final position and turns it into one **score for every token in its vocabulary**. A high score means "this token is a likely next piece".

That is all the model itself produces: a long list of scores. It has not chosen anything yet.

> [!TIP]
> **Quick takeaway**
> For an application engineer, the model is a function. A sequence of tokens goes in, and a score for every possible next token comes out. Everything the model knows about our request is in that sequence.

## Choosing the next token

*Where we are: text → tokens → vectors → attention → scores → **pick** → repeat*

We have a score for every token. Now one has to be chosen. This step is called **sampling**, and it sits outside the neural network. It is a few lines of ordinary code, so we can build it completely.

### Sampling from scratch

Let's say the model scored five candidates for the token after "The capital of France is". The scores below are made up for the demo. A real model produces one for every token it knows.

The full file is [`code/temperature_from_scratch.py`](code/temperature_from_scratch.py).

```python
SCORES = {"Paris": 6.0, "a": 3.5, "located": 3.0, "Lyon": 2.0, "London": 1.0}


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

`probabilities` turns scores into chances that add up to 1. The standard name for that calculation is **softmax**. `sample` then rolls a weighted dice.

Yes, a dice. The model does not simply take the top token every time. Always taking the top token tends to produce flat, repetitive text, so by default there is some randomness in the pick.

### Temperature

**Temperature** controls how much randomness. It does one thing: it divides every score before the scores become probabilities. A small temperature stretches the gap between the best token and the rest. A large one shrinks it.

We pick a token 1,000 times at three temperatures:

| Token | Picked at 0.2 | Picked at 1.0 | Picked at 2.0 |
|---|---|---|---|
| Paris | 1000 | 862 | 608 |
| a | 0 | 77 | 159 |
| located | 0 | 42 | 121 |
| Lyon | 0 | 16 | 67 |
| London | 0 | 3 | 45 |

At 0.2 the model says "Paris" every time. At 2.0 it says "London" 45 times in 1,000. The scores never changed. Only the dial did.

Note that "London" is a wrong answer, and it was always on the list. Turning the temperature up did not create the mistake. It made an unlikely token more likely to be picked.

### The formula behind the dial

Here is the same thing as a formula. Let's call the score of token $i$ by the name $s_i$, and the temperature $T$. The chance of picking token $i$ is:

$$p_i = \frac{e^{\,s_i / T}}{\sum_j e^{\,s_j / T}}$$

In words: divide every score by $T$, raise $e$ to that power, then divide by the total so that all the chances add up to 1. It is the `probabilities` function above, line for line.

The table of picks came from rolling dice. The formula gives the exact chances behind those rolls:

| Token | Score | Chance at 0.2 | Chance at 1.0 | Chance at 2.0 |
|---|---|---|---|---|
| Paris | 6.0 | 99.9996% | 86.4% | 57.9% |
| a | 3.5 | 0.0004% | 7.1% | 16.6% |
| located | 3.0 | 0.00003% | 4.3% | 12.9% |
| Lyon | 2.0 | almost 0% | 1.6% | 7.8% |
| London | 1.0 | almost 0% | 0.6% | 4.8% |

The formula tells us three things the table of picks could not.

**Only the gaps between scores matter.** If we compare two tokens $a$ and $b$, the totals cancel out:

$$\frac{p_a}{p_b} = e^{\,(s_a - s_b) / T}$$

"Paris" leads "a" by 2.5 points. At $T = 1$ that makes "Paris" about 12 times as likely. At $T = 2$ the gap counts for half as much, and "Paris" is only about 3.5 times as likely. At $T = 0.2$ the gap counts five times over, and "Paris" is about 270,000 times as likely.

**The order never changes.** "Paris" is the most likely token at every temperature. Temperature changes how far ahead it is, never who is ahead.

**The two ends of the dial.** As $T$ gets close to 0, the top token's chance goes to 100%. As $T$ gets very large, every token gets the same chance, here one in five. And $T = 0$ itself would mean dividing by zero, so systems that accept a temperature of 0 treat it as a special case: always take the top token.

We have now met softmax twice. The `SHARPNESS` number in our toy attention sat in the same place as $1/T$ does here. A high sharpness is a low temperature: it makes "bank" focus on one word. So attention is a softmax that decides where to look, and sampling is a softmax that decides what to say.

### Top-k and top-p

There are two other common dials. Both cut off the unlikely tokens before the dice is rolled.

- **Top-k** keeps only the `k` most likely tokens.
- **Top-p** keeps the most likely tokens until their probabilities add up to `p`.

```python
def keep_top_k(probs: dict[str, float], k: int) -> dict[str, float]:
    """Top-k: keep only the k most likely tokens, then make them sum to 1 again."""
    kept = sorted(probs, key=probs.get, reverse=True)[:k]
    total = sum(probs[token] for token in kept)
    return {token: probs[token] / total for token in kept}
```

Here they are at temperature 2.0, the setting that gave us 45 Londons:

| Token | No cut-off | Top-k = 2 | Top-p = 0.8 |
|---|---|---|---|
| Paris | 608 | 753 | 648 |
| a | 159 | 247 | 197 |
| located | 121 | 0 | 155 |
| Lyon | 67 | 0 | 0 |
| London | 45 | 0 | 0 |

With either cut-off, "London" can no longer come out, however the dice lands.

### The dials are being taken away

Now for the real model. I tried to set a temperature on `claude-opus-5-5`, and the API refused:

```text
rejected: 400 temperature: Extra inputs are not permitted
```

> [!WARNING]
> **Gotcha**
> On current models we often can't set these dials. In December 2026, version 2.18 of the Anthropic Python SDK had no `temperature` argument at all, and the API rejected the field when I added it by hand. This is not only Anthropic. OpenAI's guide for its current model says to leave out `temperature` and `top_p`, and Google's current Gemini models ignore them. A great many tutorials, and a lot of existing code, contain `temperature=0`. That code breaks on upgrade. If we use sampling settings at all, we should keep them in per-model configuration.

The idea still matters. The model is still picking from scored tokens at every step, with some randomness. We just can't always reach the dial.

## Why the same input gives different output

Suppose we could set temperature to 0, so the model always takes the top token and no dice is rolled. Would the same prompt then give the same reply every time?

No. In 2025 a research lab called Thinking Machines sent one prompt to one model 1,000 times at temperature 0. They got 80 different replies. All 1,000 were identical for the first 102 tokens, and then they began to split.

The cause is not randomness. It is arithmetic. Computers store decimal numbers with a tiny rounding error, so the order in which numbers are added changes the result very slightly. And a hosted model does not always add in the same order: our request is processed together with other people's requests, and the grouping depends on how busy the server is.

We can see the effect in a few lines. The full file is [`code/float_order.py`](code/float_order.py).

```text
Same three numbers, two orders:
  (0.1 + 0.2) + 0.3 = 0.6000000000000001
  0.1 + (0.2 + 0.3) = 0.6
```

Now picture a token's score, which is the result of adding up a great many small numbers. I took 1,000 numbers and added them 1,000 times, shuffling the order each time:

```text
1,000 numbers added in 1,000 different orders gave 31 different totals.
  smallest: -36.51784041008128
  largest:  -36.51784041008105
```

The differences are tiny, far out in the 13th decimal place. Usually that is harmless, because the top token wins by a wide margin. But sometimes two tokens are almost tied. So I added a rival token, "Lyon", with a score inside that tiny range, and always took the higher of the two:

```text
Always picking the higher score, against a near-tied rival:
  Lyon won 521 times
  Paris won 479 times
```

No dice was rolled anywhere in that code. The winner changed anyway. And once one token is different, every token after it is predicted from a different text, so the replies drift apart. That is why all 1,000 replies in the experiment agreed for 102 tokens and then split.

> [!WARNING]
> **Gotcha**
> We can't count on getting the same reply twice, with any setting. So a test must never check that a reply equals an exact string. Check the things that matter: the parsed value, the fields that must be present, the facts that must appear. And one run of a test tells us little. Run it several times and look at the spread.

## A chat is one long document

Our prompt so far has been a bare sentence. In practice we send a **chat**: a list of messages, each with a **role**. The `system` role carries our application's instructions. The `user` role carries what the person typed. The `assistant` role carries the model's earlier replies.

It looks like a conversation between two parties. But remember what the model is: a function that takes one sequence of tokens and predicts the next one. It has no notion of a conversation. So before the model runs, the list of messages is flattened into a single document.

We can write that step ourselves. The full file is [`code/chat_as_one_document.py`](code/chat_as_one_document.py).

```python
def render(messages: list[dict[str, str]]) -> str:
    """Flatten a list of messages into the one document the model continues."""
    document = ""
    for message in messages:
        document += f"<|{message['role']}|>\n{message['content']}\n<|end|>\n"
    return document + "<|assistant|>\n"  # "your turn": the model writes from here
```

The markers here are made up. Every model family has its own, and they are special tokens, not ordinary characters. The shape is the real thing. Here is what the model receives on the first turn:

```text
<|system|>
You are a helpful geography tutor.
<|end|>
<|user|>
What is the capital of France?
<|end|>
<|assistant|>
```

The document ends with a marker that means "the assistant speaks next". The model does what it always does: it continues the text. It was trained on a great many documents of this shape, so the likely continuation is a helpful answer, followed by an end marker. When the end marker comes out, the loop stops. That is how a model "knows" when it has finished.

This is also why `Hello` cost more than one token earlier. A message is never only our words.

### The model remembers nothing

Now the person asks a follow-up. Here is what we must send:

```text
<|system|>
You are a helpful geography tutor.
<|end|>
<|user|>
What is the capital of France?
<|end|>
<|assistant|>
The capital of France is Paris.
<|end|>
<|user|>
And of Italy?
<|end|>
<|assistant|>
```

Everything from the first turn is there again, including the model's own reply. It has to be. The model keeps nothing between calls. "And of Italy?" means nothing unless the earlier turns are in the document.

```mermaid
sequenceDiagram
    participant App as Our application
    participant Model
    App->>Model: instructions + "What is the capital of France?"
    Model-->>App: "The capital of France is Paris."
    Note over App: We keep the history
    Note over Model: The model keeps nothing
    App->>Model: instructions + question 1 + reply 1 + "And of Italy?"
    Model-->>App: reply 2
    App->>Model: everything so far + question 3
    Model-->>App: reply 3
    Note over App,Model: Every request carries the whole conversation again
```

I checked this against the real model. First I sent "My lucky number is 4721." Then I asked for the number in two ways: once in a fresh request on its own, and once with the earlier exchange included.

```text
question sent alone:        "I can't know your lucky number, but if you want one, try 7, the classic favorite!"
question sent with history: 'Your lucky number is 4721.'
input tokens: 26 alone, 50 with history
```

Same model, a few seconds apart. Without the history it had never heard of the number. The feeling that a chatbot remembers us is produced entirely by the application, which sends the conversation again on every turn.

> [!WARNING]
> **Gotcha**
> Because every turn sends everything again, a long chat costs far more than its length suggests. Our document grew from 303 characters on turn 3 to 1,017 on turn 10, and we pay for the whole document each time. The next section puts numbers on this.

## The context window and the output limit

The **context window** is the most tokens a model can handle in one request. Everything shares it: our instructions, the whole conversation so far, any documents we paste in, and the reply being written.

We can ask the API for the real numbers:

```python
model = client.models.retrieve(MODEL)
print(model.max_input_tokens, model.max_tokens)
```

```text
Claude Opus 5.5 can read up to 1,000,000 tokens at once
and write up to 128,000 tokens in one reply.
```

A million tokens sounds like more than we could ever need. Let's check, using what we just learned about chats.

### A budget

The full file is [`code/context_budget.py`](code/context_budget.py). It assumes instructions of 2,000 tokens, questions of 150 and replies of 400, and adds up what we send:

```text
A plain chat (150-token questions, 400-token replies):
  turn   sent this turn   sent in total so far
     1            2,150                  2,150
    10            7,100                 46,250
    50           29,100                781,250
   100           56,600              2,937,500

After 100 turns the conversation itself is 55,000 tokens long.
We sent 2,937,500 input tokens to get there: 53 times as many.
```

The conversation is 55,000 tokens long. We paid for nearly three million, because each turn sent all the earlier ones again. The cost of a chat does not grow in a straight line. It curves upward.

And the window fills faster than we expect once real material is involved:

```text
How many turns fit in the window:
  plain chat:                          1,786 turns
  pasting a 20,000-token file a turn:  47 turns
```

Here is where the 1,000,000 tokens of the window went on that last turn, turn 47:

```mermaid
%%{init: {"themeVariables": {"pie1": "#9ec5ee", "pie2": "#bfe3c8", "pie3": "#f5c97a", "pie4": "#d9b3e6", "pie5": "#b0b0b0", "pieStrokeWidth": "1px", "pieOuterStrokeWidth": "1px"}}}%%
pie showData
    "Pasted files" : 940000
    "Still free for the reply" : 32550
    "Earlier replies" : 18400
    "Our questions" : 7050
    "Our instructions" : 2000
```

The conversation is barely visible. The files are 94% of the window, and each one is sent again on every later turn.

Part 5 covers the tools for this, such as prompt caching, which makes repeated text much cheaper. For now, the point is to know where the tokens go.

> [!WARNING]
> **Gotcha**
> Fitting in the window does not mean the model will use it well. Studies keep finding that models are best at using information near the start or the end of a long input and worse with material in the middle, and that accuracy drops as the input gets longer, even on simple tasks. Anthropic's own documentation says "more context isn't automatically better". Send what the task needs, put the important parts first or last, and test at the lengths we will really use.

> [!WARNING]
> **Gotcha**
> Some tools cut a too-long prompt without telling us. Ollama, a popular way to run models on our own machine, has a default window far smaller than a million tokens, and drops what does not fit with only a line in the server log. The model then answers without our instructions or our documents. To catch this, compare the input token count that comes back with what we meant to send.

### The output limit

There is a second, smaller limit that we set on every request: `max_tokens`, the most tokens the reply may use. I asked the model to list the seven days of the week, once with a tight limit and once with plenty of room:

```text
max_tokens=15: stop_reason=max_tokens, output_tokens=15, visible characters=24
max_tokens=2000: stop_reason=end_turn, output_tokens=36, visible characters=56
```

With 15 tokens the reply stopped partway through the list. With 2,000 it finished in 36.

> [!WARNING]
> **Gotcha**
> A reply that hits the limit is not an error. The API returns normally with half an answer. The only signal is `stop_reason`, which says `max_tokens` when the reply was cut off and `end_turn` when the model finished. Always check it before using a reply.

### Thinking tokens

Current models often **think** before they answer. This is the same loop we have been following: the model writes tokens to work the problem out, and then writes the reply. The difference is that we usually don't see the working.

We do pay for it. I gave the model a small puzzle and asked for only the number:

```text
visible reply: '15'
output tokens billed: 43, of which thinking: 40
```

The reply we can see is two characters. Forty of the 43 output tokens were thinking.

> [!WARNING]
> **Gotcha**
> Thinking tokens are billed as output and count toward `max_tokens`. If the limit is tight, the model can spend all of it thinking and return no visible text at all. We still pay. On a model that thinks, leave generous room in `max_tokens` and check `stop_reason`.

This matters for cost because output is the expensive side. On current flagship models an output token costs about five times as much as an input token. In December 2026, for example, Claude Fable 5.2 was priced at $8 per million input tokens and $40 per million output tokens. The usual explanation is that input can be read in one pass, while each output token needs its own trip around the loop.

## Hallucination, properly

A **hallucination** is a reply that is fluent, confident and false. We now have everything we need to explain it.

### The loop has no checking step

Look at the journey again. Tokens become vectors, attention refines them, scores come out, one token is picked. There is no box where a fact is looked up, and no box where the finished sentence is compared with the world. The model produces **likely** text. Most of the time likely text and true text are the same, because the model learned from a lot of true text. When they differ, the loop carries on in the same confident tone.

We have already seen this twice. Our word-pair table wrote "the capital of france is rome ." with a full stop at the end. And in the sampling demo, "London" had a score. It was low, but it was there.

### Why the model guesses

There is a second reason, and it comes from training. In 2025, researchers at OpenAI argued that models hallucinate because of how they are graded. During training and in most tests, a wrong answer and "I don't know" both score zero. A lucky guess scores a point. A system graded that way learns to guess, the same way a student does on an exam with no penalty for wrong answers.

Their numbers show the trade. On one set of hard factual questions, a model that declined to answer 52% of the time was wrong on 26%. A model that almost never declined was right slightly more often, and was wrong on 75%.

Anthropic's researchers looked inside a Claude model and found something that fits with this. By default the model leans toward saying it can't answer. When it recognizes a name, a "this is known" signal switches that default off. Hallucinations happen when that signal fires for something only half familiar: the name looks known, the facts are not there, and the loop fills the gap with likely text.

### Back to the package

Now we can answer the question from the start of the chapter.

Why did models invent `huggingface-cli`? Because it was the likely next piece. Thousands of real commands follow the pattern "pip install, then the name of the tool". Hugging Face has a tool people call the Hugging Face CLI. The most probable tokens after `pip install` were the ones that spelled its name. Nothing in the loop checks a package index.

And why the same name every time? Because the scores come from the weights, and the weights are frozen. The same question leads to the same high-scoring tokens. The mistake repeats for the same reason "Paris" repeats.

This pattern shows up wherever text has a regular shape:

- **Citations.** A legal citation or a paper reference has a strict format, so a made-up one looks perfect. In 2023 a US court fined two lawyers $5,000 for filing a brief with cases that ChatGPT had invented.
- **Links.** A URL is written token by token like anything else. When one security firm asked a model for the login pages of 50 well-known brands, 34% of the domains it returned did not belong to the brand.
- **Code.** A model learned each library from years of code, most of it written before the latest release. So the old way of calling something is often the more likely one.

> [!WARNING]
> **Gotcha**
> A confident tone tells us nothing about whether a reply is true. The model writes a wrong answer the same way it writes a right one. Anything a model names, such as a package, a link, a citation or a quote, should be checked against the real source before we use it or show it to someone.

There is no setting that turns hallucination off, and telling the model "do not hallucinate" does not work. What does help is the subject of much of this book: putting the facts the model needs inside the context window, allowing it to say "I don't know", and checking what comes back.

## What the model is not

Most of the gotchas in this chapter are one mistake in different clothes: treating the model as something it is not. Here they are together.

- **It is not a database.** It holds no stored facts to look up. It produces likely text.
- **It is not a calculator or a letter counter.** It sees tokens, not digits or characters. Use code.
- **It has no memory.** Each call starts from nothing. Whatever we don't send, it doesn't know.
- **It has no clock.** It does not know today's date unless we send it.
- **It is not up to date.** Its knowledge stops at its cutoff and is thin for the months before that.
- **It does not learn from us.** Our conversations do not change the weights.
- **It is not repeatable.** The same input can give a different output.
- **It is not a reliable witness about itself.** Ask a model how it got an answer and the explanation is more generated text. Anthropic's researchers watched a model add 36 and 59 along two paths at once, one estimating the rough size and one working out the last digit. Asked how it did it, the model described carrying the 1, the way we are taught at school. For a model's name, limits and features, read the API response and the documentation.

## A real-world example

Imagine a support chatbot for an online store. A customer chats for a long time about three different orders, pastes in a couple of long emails, and near the end asks, "So when does the first one arrive?"

Everything in this chapter is at work in that one question:

- The application flattens the whole conversation into **one document** and sends it again, as **tokens**, paying for every one of them. By now each turn costs many times what the first one did.
- To keep that cost down, the application may have trimmed the early messages. Or the first order is still there, buried in the middle of a long **context window** where the model uses it less well.
- If the store's delivery rules were never put in the document, the model does not know them. Its weights were **frozen** before this customer ever placed an order.
- The model still answers. It predicts a likely delivery date, in a helpful tone, and that date may be a **hallucination**.
- Ask the same question again and the date may be different, because the output is **not repeatable**.

A smarter model does not fix this. The fix is engineering: making sure the right facts are inside the window, in a place the model will use them, and checking the reply before the customer sees it. That is where the next chapters go.

> [!TIP]
> **Quick takeaway**
> An LLM is a file of frozen numbers that turns a sequence of tokens into scores for the next token, picks one with some randomness, and repeats. It sees only the document we send, it remembers nothing between calls, and it produces likely text with no step that checks for truth. Nearly every problem in this chapter comes from forgetting one of those three things.

## Chapter test

Try these without looking anything up.

- Explain how an LLM produces a reply, from our text to the finished answer, in six sentences.
- Rebuild the word-pair model from an empty file. Why does it complete "the capital of france is" with "rome" so often?
- Why can one short word cost more than one token? Why can the same text cost a different number of tokens next year?
- Rebuild the sampling demo: scores in, probabilities out, 1,000 picks at three temperatures. Then add top-k.
- A test checks that the model's reply equals an exact string, and it fails one run in twenty. What is wrong with the test?
- A user says "as I told you earlier". What has to be true for the model to know what they told it?
- A reply is empty, no error was raised, and we were billed for 2,000 output tokens. What happened, and what do we check?
- A model recommends a library we have never heard of. Why might it not exist, and what do we do before installing it?

## Running the code

The from-scratch demos need nothing but Python. The last one calls the Claude API and needs a key in a `.env` file at the repo root (`ANTHROPIC_API_KEY=...`).

```bash
uv sync
uv run book/part-1-foundations/01-how-an-llm-works/code/bigram_model.py
uv run book/part-1-foundations/01-how-an-llm-works/code/tokens_from_scratch.py
uv run book/part-1-foundations/01-how-an-llm-works/code/toy_attention.py
uv run book/part-1-foundations/01-how-an-llm-works/code/temperature_from_scratch.py
uv run book/part-1-foundations/01-how-an-llm-works/code/float_order.py
uv run book/part-1-foundations/01-how-an-llm-works/code/chat_as_one_document.py
uv run book/part-1-foundations/01-how-an-llm-works/code/context_budget.py
uv run --env-file .env book/part-1-foundations/01-how-an-llm-works/code/ask_claude.py
```

The from-scratch demos use a fixed seed, so they print the same numbers every time. The numbers from the real model can change when the model or the SDK changes, and the wording of its replies will differ from run to run. The ones in this chapter were measured on 2026-12-08.

## Sources

The stories, studies and vendor facts in this chapter come from these pages, all read in December 2026. Limits, prices and parameters change often, so check the vendor pages before relying on them.

- The `huggingface-cli` package: [The Register, March 2024](https://www.theregister.com/2024/03/28/ai_bots_hallucinate_software_packages/)
- Invented packages across 576,000 code samples: [a USENIX Security 2025 study](https://arxiv.org/abs/2406.10279)
- Knowledge cutoffs are fuzzy: [Cheng et al., "Dated Data"](https://arxiv.org/abs/2403.12958) and [Anthropic's models overview](https://platform.claude.com/docs/en/about-claude/models/overview)
- Byte-pair encoding for text: [Sennrich et al., 2015](https://arxiv.org/abs/1508.07909)
- Token counts by language: [Petrov et al., NeurIPS 2023](https://arxiv.org/abs/2305.15425)
- Token counts change between models: [Anthropic, token counting](https://platform.claude.com/docs/en/build-with-claude/token-counting)
- Counting letters: [a 2024 study](https://arxiv.org/abs/2412.18626)
- The transformer: [Vaswani et al., "Attention Is All You Need"](https://arxiv.org/abs/1706.03762)
- Why always taking the top token gives flat text, and top-p: [Holtzman et al., 2019](https://arxiv.org/abs/1904.09751)
- Sampling settings on current models: [Anthropic](https://platform.claude.com/docs/en/build-with-claude/working-with-messages), [OpenAI](https://developers.openai.com/api/docs/guides/latest-model), [Google](https://ai.google.dev/gemini-api/docs/prompting-strategies)
- 1,000 runs, 80 replies: [Thinking Machines, "Defeating Nondeterminism in LLM Inference"](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- Chat templates: [Hugging Face, chat templating](https://huggingface.co/docs/transformers/en/chat_templating)
- The API keeps no conversation: [Anthropic, working with messages](https://platform.claude.com/docs/en/build-with-claude/working-with-messages)
- Long inputs: [Liu et al., "Lost in the Middle"](https://arxiv.org/abs/2307.03172), [Chroma, "Context Rot"](https://www.trychroma.com/research/context-rot) (Chroma sells a search database, so read it as evidence from an interested party) and [Anthropic, context windows](https://platform.claude.com/docs/en/build-with-claude/context-windows)
- Silent truncation in Ollama: [issue 7043](https://github.com/ollama/ollama/issues/7043) and [context length docs](https://docs.ollama.com/context-length)
- Stop reasons: [Anthropic, handling stop reasons](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons)
- Thinking tokens: [Anthropic, thinking](https://platform.claude.com/docs/en/build-with-claude/thinking)
- Prices: [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- Why models guess: [OpenAI, "Why language models hallucinate"](https://openai.com/index/why-language-models-hallucinate/) and [Kalai et al., 2025](https://arxiv.org/abs/2509.04664)
- Inside a Claude model: [Anthropic, "Tracing the thoughts of a large language model"](https://www.anthropic.com/research/tracing-thoughts-language-model)
- Invented court cases: [ABA Journal, June 2023](https://www.abajournal.com/web/article/lawyers-who-doubled-down-and-defended-chatgpts-fake-cases-must-pay-5k-judge-says)
- Invented login links: [Netcraft, July 2025](https://www.netcraft.com/blog/large-language-models-are-falling-for-phishing-scams)
- Outdated library calls: [an ICSE 2025 study](https://arxiv.org/abs/2406.09834)

## What changed

- 2026-12-08: First draft, covering tokens, the context window, temperature and hallucination.
- 2026-12-08: Expanded into the full chapter: one prompt followed from text to reply, with new sections on what a model is, the word-pair model, embeddings and attention, sampling, repeatability, chats as one document, thinking tokens and what the model is not. Fixed a wrong claim in the first draft, which said other providers still let us set temperature. They are removing it too.
- 2026-12-09: Added the formulas for attention and temperature, a table of exact chances at each temperature, and what attention means for an application: a fixed budget, every token compared with every other, and no wall between instructions and data.
