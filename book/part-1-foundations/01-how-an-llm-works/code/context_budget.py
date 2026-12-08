"""A context budget: what a long chat really sends.

Every turn sends the whole conversation again. This file adds up what
that costs in tokens, and when a conversation stops fitting in the window.

The sizes below are assumptions for the demo. Measure your own.

Run:  uv run book/part-1-foundations/01-how-an-llm-works/code/context_budget.py
"""

WINDOW = 1_000_000  # tokens the model can take in one request
RESERVED_FOR_REPLY = 16_000  # room we keep free for the reply

SYSTEM_PROMPT = 2_000  # our instructions, sent on every turn
USER_MESSAGE = 150
REPLY = 400


def input_tokens(turn: int, attachment: int = 0) -> int:
    """Tokens we send on a given turn: instructions, all earlier turns, the new message."""
    earlier_turns = (turn - 1) * (USER_MESSAGE + attachment + REPLY)
    return SYSTEM_PROMPT + earlier_turns + USER_MESSAGE + attachment


def turns_that_fit(attachment: int = 0) -> int:
    """The last turn whose input still leaves room for the reply."""
    turn = 1
    while input_tokens(turn + 1, attachment) <= WINDOW - RESERVED_FOR_REPLY:
        turn += 1
    return turn


if __name__ == "__main__":
    print("A plain chat (150-token questions, 400-token replies):")
    print("  turn   sent this turn   sent in total so far")
    total = 0
    for turn in range(1, 101):
        total += input_tokens(turn)
        if turn in (1, 10, 50, 100):
            print(f"  {turn:4}   {input_tokens(turn):14,}   {total:20,}")

    written = 100 * (USER_MESSAGE + REPLY)
    print(f"\nAfter 100 turns the conversation itself is {written:,} tokens long.")
    print(f"We sent {total:,} input tokens to get there: {total / written:.0f} times as many.")

    print("\nHow many turns fit in the window:")
    print(f"  plain chat:                          {turns_that_fit():,} turns")
    print(f"  pasting a 20,000-token file a turn:  {turns_that_fit(20_000):,} turns")
