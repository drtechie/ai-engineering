"""The arithmetic of embedding: tokens, dollars, hours and bytes. Calls no model.

Two collections: a handbook of 10,000 pages, and an archive of 10 million.
The token count per page and the prices were read from the vendors' pages on
16 December 2026 and will change.

Run:  uv run book/part-2-retrieval/01-embeddings-and-vector-search/code/cost.py
"""

TOKENS_PER_PAGE = 800      # the figure OpenAI's embeddings guide assumes
CHUNK_TOKENS = 400         # two chunks per page
PRICE_PER_MILLION = 0.06   # dollars, voyage-4
TOKENS_PER_MINUTE = 8_000_000  # voyage-4, the first paid tier
DIMENSIONS = 1024
BYTES_PER_NUMBER = 4       # a 32-bit float

for name, pages in [("handbook", 10_000), ("archive", 10_000_000)]:
    tokens = pages * TOKENS_PER_PAGE
    chunks = tokens // CHUNK_TOKENS
    dollars = tokens / 1_000_000 * PRICE_PER_MILLION
    hours = tokens / TOKENS_PER_MINUTE / 60
    gigabytes = chunks * DIMENSIONS * BYTES_PER_NUMBER / 1_000_000_000
    print(f"{name}: {pages:,} pages")
    print(f"  tokens   {pages:,} × {TOKENS_PER_PAGE} = {tokens:,}")
    print(f"  chunks   {tokens:,} ÷ {CHUNK_TOKENS} = {chunks:,}")
    print(f"  price    {tokens / 1_000_000:,.0f} million × ${PRICE_PER_MILLION} = ${dollars:,.2f}")
    took = f"{hours:,.1f} hours" if hours >= 1 else f"{hours * 60:,.0f} minute{'s' if round(hours * 60) != 1 else ''}"
    print(f"  time     {tokens:,} ÷ {TOKENS_PER_MINUTE:,} a minute = {took}")
    print(f"  vectors  {chunks:,} × {DIMENSIONS} × {BYTES_PER_NUMBER} bytes = {gigabytes:,.2f} GB\n")
