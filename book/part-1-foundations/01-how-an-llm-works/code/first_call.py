"""One call to a language model, and the three things to read in the response.

Run:  uv run --env-file .env book/part-1-foundations/01-how-an-llm-works/code/first_call.py
"""

import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment

response = client.messages.create(
    model="claude-haiku-5-5",
    max_tokens=2000,                                # the most it may write
    system="You are a helpful geography tutor.",    # our instructions
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)

print("".join(block.text for block in response.content if block.type == "text"))
print(response.stop_reason)
print(response.usage.input_tokens, "tokens in,", response.usage.output_tokens, "tokens out")
