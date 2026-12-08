"""Tokens, the context window and temperature, checked against a real model.

Needs an Anthropic API key in a .env file at the repo root:
    ANTHROPIC_API_KEY=...

Run:  uv run --env-file .env book/part-1-foundations/01-how-an-llm-works/code/ask_claude.py
"""

import anthropic

MODEL = "claude-opus-5-5"
client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment


def count(text: str) -> int:
    """Ask the API how many tokens a user message with this text uses."""
    result = client.messages.count_tokens(
        model=MODEL,
        messages=[{"role": "user", "content": text}],
    )
    return result.input_tokens


def show_token_counts() -> None:
    print("1. Tokens are not words")
    for text in [
        "Hello",
        "Hello, world!",
        "tokenization",
        "The quick brown fox jumps over the lazy dog.",
        "नमस्ते दुनिया",
    ]:
        print(f"   {count(text):3} tokens, {len(text.split()):2} words, {len(text):2} characters: {text!r}")


def show_context_window() -> None:
    print("\n2. The context window")
    model = client.models.retrieve(MODEL)
    print(f"   {model.display_name} can read up to {model.max_input_tokens:,} tokens at once")
    print(f"   and write up to {model.max_tokens:,} tokens in one reply.")


def show_output_limit() -> None:
    print("\n3. Running out of room for the reply")
    for limit in (15, 2000):
        response = client.messages.create(
            model=MODEL,
            max_tokens=limit,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": "List the seven days of the week, one per line."}],
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        print(f"   max_tokens={limit}: stop_reason={response.stop_reason}, "
              f"output_tokens={response.usage.output_tokens}, visible characters={len(text)}")


def show_temperature() -> None:
    print("\n4. Asking for a temperature")
    # This version of the SDK has no `temperature` argument at all, so we add
    # the field to the request by hand to see what the API itself says.
    try:
        client.messages.create(
            model=MODEL,
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello."}],
            extra_body={"temperature": 0.2},
        )
        print("   accepted")
    except anthropic.BadRequestError as error:
        print(f"   rejected: {error.message.split(' (request_id')[0]}")


def ask(messages: list[dict[str, str]], max_tokens: int = 2000) -> anthropic.types.Message:
    """Send a conversation and return the whole response."""
    return client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        output_config={"effort": "low"},
        messages=messages,
    )


def text_of(response: anthropic.types.Message) -> str:
    return "".join(block.text for block in response.content if block.type == "text").strip()


def show_no_memory() -> None:
    print("\n5. The model remembers nothing between calls")
    first = {"role": "user", "content": "My lucky number is 4721. Reply with just OK."}
    reply = ask([first])
    question = {"role": "user", "content": "What is my lucky number? Answer in one short sentence."}

    alone = ask([question])
    print(f"   question sent alone:        {text_of(alone)!r}")

    history = [first, {"role": "assistant", "content": text_of(reply)}, question]
    with_history = ask(history)
    print(f"   question sent with history: {text_of(with_history)!r}")
    print(f"   input tokens: {alone.usage.input_tokens} alone, {with_history.usage.input_tokens} with history")


def show_no_clock() -> None:
    print("\n6. The model has no clock")
    response = ask([{"role": "user", "content": "What is today's date? Answer in one short sentence."}])
    print(f"   {text_of(response)!r}")


def show_thinking() -> None:
    print("\n7. Thinking uses output tokens we never see")
    puzzle = ("A farmer has 17 sheep. All but 9 run away, then 4 come back and 2 more are bought. "
              "How many sheep does the farmer have? Reply with just the number.")
    response = client.messages.create(
        model=MODEL,
        max_tokens=4000,
        thinking={"type": "adaptive"},
        messages=[{"role": "user", "content": puzzle}],
    )
    details = getattr(response.usage, "output_tokens_details", None)
    thinking = getattr(details, "thinking_tokens", None)
    print(f"   visible reply: {text_of(response)!r}")
    print(f"   output tokens billed: {response.usage.output_tokens}, of which thinking: {thinking}")


if __name__ == "__main__":
    show_token_counts()
    show_context_window()
    show_output_limit()
    show_temperature()
    show_no_memory()
    show_no_clock()
    show_thinking()
