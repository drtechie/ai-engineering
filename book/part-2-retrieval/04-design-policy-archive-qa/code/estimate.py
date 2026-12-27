"""The arithmetic for the full archive. Calls no model.

The ratios come from the slice: 510 contracts measured, multiplied up.

Run:  uv run book/part-2-retrieval/04-design-policy-archive-qa/code/estimate.py
"""

CONTRACTS = 400_000            # the archive in the scenario
QUESTIONS_A_DAY = 20_000

# Measured on the slice (see pieces.py, register.py, wrong_contract.py)
CHUNKS_EACH = 27_509 / 510     # chunks per contract
TOKENS_A_CHUNK = 6_291_609 / 27_509   # mean tokens embedded per chunk, register line included (229)
REGISTER_IN, REGISTER_OUT = 1_387_048 / 510, 37_052 / 510   # tokens to file one contract
LAPTOP_CHUNKS_A_SECOND = 20    # 27,509 chunks in 1,365 seconds on my laptop
ANSWER_IN, ANSWER_OUT = 7_748, 169   # tokens for one answer, last design

SMALL = (0.10, 0.50)           # dollars per million tokens, in and out
EMBED = 0.06                   # dollars per million tokens, a hosted mid-priced embedding model (chapter 5)
BRUTE_MS_PER_MILLION = 29.75   # one exact search over a million 384-number vectors (chapter 5, one laptop)


def money(amount: float) -> str:
    return f"${amount:,.0f}" if amount >= 10 else f"${amount:,.2f}"


if __name__ == "__main__":
    chunks = CONTRACTS * CHUNKS_EACH
    tokens = chunks * TOKENS_A_CHUNK
    print(f"the archive: {CONTRACTS:,} contracts")
    print(f"  chunks     {CONTRACTS:,} × {CHUNKS_EACH:.0f} = {chunks / 1e6:.1f} million")
    print(f"  tokens     {chunks / 1e6:.1f} million × {TOKENS_A_CHUNK:.0f} = {tokens / 1e9:.1f} billion\n")
    print("filing it, once:")
    register = CONTRACTS * (REGISTER_IN * SMALL[0] + REGISTER_OUT * SMALL[1]) / 1e6
    print(f"  register   {CONTRACTS:,} calls × ({REGISTER_IN:,.0f} in, {REGISTER_OUT:.0f} out) = {money(register)}")
    print(f"  vectors    {tokens / 1e9:.1f} billion tokens × ${EMBED} a million = {money(tokens / 1e6 * EMBED)} with a hosted model")
    if LAPTOP_CHUNKS_A_SECOND:
        print(f"             or {chunks / LAPTOP_CHUNKS_A_SECOND / 86400:.0f} days on the laptop, at {LAPTOP_CHUNKS_A_SECOND:.0f} chunks a second")
    print("\nkeeping it in memory:")
    for numbers in (384, 1024):
        print(f"  {chunks / 1e6:.1f} million vectors × {numbers} numbers × 4 bytes = {chunks * numbers * 4 / 1e9:.0f} GB")
    print("\none exact search (comparing the question with every chunk it is allowed to see):")
    print(f"  the whole archive       {chunks / 1e6:.1f} million vectors × {BRUTE_MS_PER_MILLION} ms a million = {chunks / 1e6 * BRUTE_MS_PER_MILLION / 1000:.2f} s")
    print(f"  one department, a tenth {chunks / 1e7:.1f} million vectors = {chunks / 1e7 * BRUTE_MS_PER_MILLION:.0f} ms")
    print(f"  one contract            {CHUNKS_EACH:.0f} vectors = no time at all")
    if ANSWER_IN:
        one = (ANSWER_IN * SMALL[0] + ANSWER_OUT * SMALL[1]) / 1e6
        print(f"\nanswering: {QUESTIONS_A_DAY:,} questions a day × ({ANSWER_IN:,} in, {ANSWER_OUT} out) = "
              f"{money(one * QUESTIONS_A_DAY)} a day, {money(one * QUESTIONS_A_DAY * 30)} a month, "
              f"{money(one * QUESTIONS_A_DAY * 365)} a year")
