"""A chat is one long document.

A chat looks like messages going back and forth. What the model receives
is a single piece of text with markers in it, ending where its next reply
should begin. This file builds that text.

The markers below are made up for the demo. Every model family has its
own, and they are special tokens, not ordinary characters.

Run:  uv run book/part-1-foundations/01-how-an-llm-works/code/chat_as_one_document.py
"""


def render(messages: list[dict[str, str]]) -> str:
    """Flatten a list of messages into the one document the model continues."""
    document = ""
    for message in messages:
        document += f"<|{message['role']}|>\n{message['content']}\n<|end|>\n"
    return document + "<|assistant|>\n"  # "your turn": the model writes from here


if __name__ == "__main__":
    messages = [
        {"role": "system", "content": "You are a helpful geography tutor."},
        {"role": "user", "content": "What is the capital of France?"},
    ]
    print("What the model receives on turn 1:\n")
    print(render(messages))

    # The model replied. To ask a follow-up, we have to send everything again.
    messages.append({"role": "assistant", "content": "The capital of France is Paris."})
    messages.append({"role": "user", "content": "And of Italy?"})
    print("What the model receives on turn 2:\n")
    print(render(messages))

    # Keep chatting and watch the document grow.
    print("Size of the document we send, turn by turn:")
    for turn in range(3, 11):
        messages.append({"role": "assistant", "content": "The capital of Italy is Rome."})
        messages.append({"role": "user", "content": "Tell me one more thing about it."})
        if turn in (3, 5, 10):
            print(f"  turn {turn:2}: {len(render(messages)):5} characters")
