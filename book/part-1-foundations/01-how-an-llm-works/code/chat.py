"""A chat in the terminal: the smallest version that behaves well.

It does the five things the model does not do for us: keeps the history,
sends it again on every turn, drops the oldest turns when it gets too long,
says what day it is, and checks why the reply stopped.

Run:  uv run --env-file .env book/part-1-foundations/01-how-an-llm-works/code/chat.py
      (type a message and press Enter; an empty line ends the chat)
"""

import datetime

import anthropic

MODEL = "claude-haiku-5-5"
BUDGET = 20_000  # most input tokens we are willing to pay for on one turn
client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment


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


if __name__ == "__main__":
    history: list[dict] = []
    while text := input("> ").strip():
        history = turn(history, text)
