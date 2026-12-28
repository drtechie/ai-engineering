# Glossary

Short entries for terms the chapters use, with the chapter that explains each one properly. Topics that do not need a chapter of their own are explained here in full. Entries are added as chapters are written.

**ACL (access control list).** A list, kept for each document, of who may read it. A search over private documents must respect it. [Ch 8](book/part-2-retrieval/04-design-policy-archive-qa/index.md)

**Approximate index.** A structure that finds most of the nearest vectors without comparing the question with every one. It is fast, and it trades away some of the right results. See also *HNSW*. [Ch 5](book/part-2-retrieval/01-embeddings-and-vector-search/index.md)

**BM25.** A keyword score: a weighted count of the question's words in a chunk, with two repairs. Repeated words count for less each time, and long chunks do not win just by being long. [Ch 6](book/part-2-retrieval/02-better-retrieval/index.md)

**Byte-pair encoding.** A way to build a tokenizer. Start with single characters and repeatedly merge the pair of neighbors that appears together most often. [Ch 1](book/part-1-foundations/01-how-an-llm-works/index.md)

**Cascade.** Try a cheap model first and send the input to an expensive model only when the cheap one is unsure or fails a check. [Ch 4](book/part-1-foundations/04-design-ticket-triage/index.md)

**Chunk.** A piece of a document cut small enough to embed and to put in a prompt. [Ch 5](book/part-2-retrieval/01-embeddings-and-vector-search/index.md)

**Constrained decoding.** At each step, the tokens that a schema does not allow are removed before one is picked, so the reply cannot break the schema. [Ch 3](book/part-1-foundations/03-structured-outputs/index.md)

**Context window.** The most tokens a model can take in one request: the prompt, the earlier turns and the reply together. [Ch 1](book/part-1-foundations/01-how-an-llm-works/index.md)

**Cosine similarity.** A score for how closely two vectors point the same way: 1 for the same direction, 0 for unrelated. It is not a percentage or a probability. [Ch 5](book/part-2-retrieval/01-embeddings-and-vector-search/index.md)

**Cross-encoder.** A model that reads the question and one chunk together and returns one relevance score. It is more accurate than comparing embeddings and too slow to run on every chunk, so it re-ranks the top of a list. [Ch 6](book/part-2-retrieval/02-better-retrieval/index.md)

**Effort.** A request setting that says how much the model may think before it answers, from `low` to `max`. Higher effort costs more output tokens and more time. [Ch 2](book/part-1-foundations/02-prompting-reliably/index.md)

**Embedding.** A list of numbers that a model produces for a piece of text, so that texts with similar meaning get similar lists. [Ch 5](book/part-2-retrieval/01-embeddings-and-vector-search/index.md)

**Few-shot examples.** Solved cases placed inside a prompt to show the model what is wanted. [Ch 2](book/part-1-foundations/02-prompting-reliably/index.md)

**Grounded prompt.** A prompt that tells the model to answer only from the excerpts it is given, and how to say when they do not hold the answer. [Ch 7](book/part-2-retrieval/03-rag-pipeline-end-to-end/index.md)

**Hallucination.** A fluent answer that is not true. It comes from the same next-token prediction as every other answer. [Ch 1](book/part-1-foundations/01-how-an-llm-works/index.md)

**HNSW.** The most common approximate index. It links each vector to its near neighbors and walks that graph toward the question. [Ch 5](book/part-2-retrieval/01-embeddings-and-vector-search/index.md)

**Hybrid search.** A keyword search and a vector search run side by side, with their two lists merged into one. [Ch 6](book/part-2-retrieval/02-better-retrieval/index.md)

**Inverted index.** A map from each word to the chunks that contain it. It keeps keyword search fast, because a question touches only the chunks that share a word with it. [Ch 6](book/part-2-retrieval/02-better-retrieval/index.md)

**JSON Schema.** A standard way to describe the shape of JSON data, written in JSON itself. Structured outputs take one. [Ch 3](book/part-1-foundations/03-structured-outputs/index.md)

**Knowledge cutoff.** The date after which a model's training data stops. It is not a sharp line: the model knows less about the last months before it. [Ch 1](book/part-1-foundations/01-how-an-llm-works/index.md)

**MRR (mean reciprocal rank).** For each question, take 1 divided by the place of the first right result, or 0 if it is missing. Average over the questions. It rewards putting the answer first, not just somewhere in the list. The search scripts of chapters 5 and 6 print it.

**pgvector.** An extension that adds vector columns and vector search, exact and approximate, to the PostgreSQL database. [Ch 5](book/part-2-retrieval/01-embeddings-and-vector-search/index.md), [Ch 8](book/part-2-retrieval/04-design-policy-archive-qa/index.md)

**Prompt caching.** A provider feature that charges much less for the start of a prompt when the same start was sent recently. It helps only with text that repeats exactly. Covered in Part 5.

**Prompt injection.** Text in the input, such as a ticket or a retrieved document, that the model follows as if it were an instruction. Covered in Part 4.

**Pydantic.** A Python library that checks data against a class we describe once. The Anthropic SDK accepts such a class as the schema for a reply. [Ch 3](book/part-1-foundations/03-structured-outputs/index.md)

**Query rewriting.** Asking a small model for other wordings of a question, then searching with all of them. [Ch 6](book/part-2-retrieval/02-better-retrieval/index.md)

**RAG (retrieval-augmented generation).** Retrieve a few pieces of text, add them to the prompt, and have the model generate an answer from them. [Ch 7](book/part-2-retrieval/03-rag-pipeline-end-to-end/index.md)

**Recall@k.** The share of questions whose answer is in the top `k` results. Not the same as an approximate index's recall, which is the share of the exact top results the index also returned. The search scripts of chapters 5 and 6 print it.

**Reciprocal rank fusion (RRF).** A way to merge ranked lists using only places, not scores: each item gets `1 / (k + place)` from each list it is in. This `k` is a constant, usually 60, and not the `k` of recall@k. [Ch 6](book/part-2-retrieval/02-better-retrieval/index.md)

**Register.** In the archive design, a table with one entry for each document: its title, parties and date, and in a real archive who owns it, who may read it and whether it is still in force. It answers questions about documents that a search over passages cannot. [Ch 8](book/part-2-retrieval/04-design-policy-archive-qa/index.md)

**Regression check.** A test that fails when a new version does worse than the one in use. [Ch 2](book/part-1-foundations/02-prompting-reliably/index.md)

**Repair loop.** Check a model's reply, tell the model what was wrong, ask again a limited number of times, then give up and say so. [Ch 3](book/part-1-foundations/03-structured-outputs/index.md)

**Softmax.** Turns a list of scores into probabilities that add up to 1, with higher scores getting more of the share. Used in attention and when picking the next token. [Ch 1](book/part-1-foundations/01-how-an-llm-works/index.md)

**`stop_reason`.** The field of an API response that says why the reply ended: `end_turn` normally, `max_tokens` if it was cut off, `refusal` if the model declined. Check it before using the reply. [Ch 1](book/part-1-foundations/01-how-an-llm-works/index.md), [Ch 3](book/part-1-foundations/03-structured-outputs/index.md)

**Streaming.** Receiving a reply piece by piece while the model writes it, so that the user is not left waiting. [Ch 1](book/part-1-foundations/01-how-an-llm-works/index.md)

**Temperature.** A setting that sharpens or flattens the probabilities before the next token is picked. Newer models no longer let us set it. [Ch 1](book/part-1-foundations/01-how-an-llm-works/index.md)

**Test set.** A fixed list of inputs with known right answers, used to measure a prompt or a pipeline. Examples in a prompt must never come from it. [Ch 2](book/part-1-foundations/02-prompting-reliably/index.md)

**Thinking tokens.** Output tokens the model writes before its answer. We pay for them even when we do not see them. [Ch 1](book/part-1-foundations/01-how-an-llm-works/index.md)

**Token.** The unit a model reads and writes: a word, part of a word, or a symbol. Prices and limits are counted in tokens. [Ch 1](book/part-1-foundations/01-how-an-llm-works/index.md)

**Top-k and top-p.** Two ways to cut off unlikely tokens before one is picked: keep the `k` most likely, or the most likely ones until their probabilities add up to `p`. [Ch 1](book/part-1-foundations/01-how-an-llm-works/index.md)
