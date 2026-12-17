"""What the model does with a text that is too long: it stops reading, and says nothing.

We take the longest page in the handbook and embed it twice. The second copy
has a sentence added at the very end that the first does not have. If the
model read the whole page, the two vectors would differ.

Run:  uv run book/part-2-retrieval/01-embeddings-and-vector-search/code/truncation.py
"""

import numpy as np

from embed import MAX_TOKENS, count_tokens, embed
from handbook import load_pages

ADDED = "\n\nA refund of any amount must be approved by the Billing team before the customer is told."

if __name__ == "__main__":
    page = max(load_pages(), key=lambda page: len(page.text))
    tokens = count_tokens(page.text)
    print(f"page     {page.path}")
    print(f"tokens   {tokens:,} (the model's limit is {MAX_TOKENS})")
    print(f"read     the first {MAX_TOKENS / tokens:.1%} of the page")

    first, second = embed([page.text, page.text + ADDED], use_cache=False)
    print(f"\nsame vector with a sentence added at the end?  {np.array_equal(first, second)}")

    question = embed(["Who has to approve a refund before the customer is told?"])[0]
    alone = embed([ADDED.strip()])[0]
    print(f"\nscore of the question against the added sentence alone   {question @ alone:.2f}")
    print(f"score of the question against the page that contains it  {question @ second:.2f}")
