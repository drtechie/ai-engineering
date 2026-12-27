"""The back-of-envelope estimate for a million tickets a month. No model is called.

The token counts are the ones service.py and thinking_off.py measured on the
31 test tickets, per call. The prices and limits are from Anthropic's pricing
and rate-limit pages, read on December 13, 2026. Change any number and run again.

Run:  uv run book/part-1-foundations/04-design-ticket-triage/code/estimate.py
"""

TICKETS_A_MONTH = 1_000_000
PEAK = 5                      # our guess: the busiest minute has five times the average
DRAFTS_PER_TICKET = 0.97      # thank-you notes get no draft. From 31 test tickets, one of them `other`

# dollars per million tokens: (input, output)
SMALL, LARGE = (0.10, 0.50), (4.00, 20.00)
BATCH = 0.5                   # the batch API costs half

# measured tokens per call: (input, output). Output includes the model's thinking.
TRIAGE = (1106, 280)
TRIAGE_NO_THINKING = (1105, 84)
TRIAGE_LARGE = (1106, 136)    # the large model thought less on this task
# drafts also carry the measured calls per draft: some drafts need a second try
DRAFT = (656, 273, 96 / 90)
DRAFT_NO_THINKING = (634, 149, 88 / 87)
DRAFT_LARGE = (643, 273, 94 / 90)

# the provider's limits for these models: requests, input tokens, output tokens a minute; dollars a month
TIERS = {"Start": (4_000, 2_000_000, 400_000, 500),
         "Build": (10_000, 5_000_000, 1_000_000, 1_000),
         "Scale": (13_000, 10_000_000, 2_000_000, 200_000)}


def dollars(tokens: tuple[int, int], price: tuple[float, float], calls: float) -> float:
    return calls * (tokens[0] * price[0] + tokens[1] * price[1]) / 1_000_000


def month(triage, triage_price, draft, draft_price, draft_discount: float = 1.0) -> tuple[float, float]:
    draft_calls = TICKETS_A_MONTH * DRAFTS_PER_TICKET * draft[2]
    return (dollars(triage, triage_price, TICKETS_A_MONTH),
            dollars(draft, draft_price, draft_calls) * draft_discount)


if __name__ == "__main__":
    per_minute = TICKETS_A_MONTH / (30 * 24 * 60)
    print(f"{TICKETS_A_MONTH:,} tickets a month is {per_minute:.0f} a minute on average, "
          f"{per_minute * PEAK:.0f} at a peak of {PEAK} times that\n")

    designs = [
        ("small model for both steps", month(TRIAGE, SMALL, DRAFT, SMALL)),
        ("the same, thinking off", month(TRIAGE_NO_THINKING, SMALL, DRAFT_NO_THINKING, SMALL)),
        ("the same, drafts by batch", month(TRIAGE, SMALL, DRAFT, SMALL, BATCH)),
        ("small triage, large drafts", month(TRIAGE, SMALL, DRAFT_LARGE, LARGE)),
        ("small triage, large drafts by batch", month(TRIAGE, SMALL, DRAFT_LARGE, LARGE, BATCH)),
        ("large model for both steps", month(TRIAGE_LARGE, LARGE, DRAFT_LARGE, LARGE)),
    ]
    print(f"{'design':38}{'triage':>10}{'drafts':>10}{'a month':>10}")
    for name, (triage, draft) in designs:
        print(f"{name:38}{triage:>10,.0f}{draft:>10,.0f}{triage + draft:>10,.0f}")

    thinking = (TRIAGE[1] - TRIAGE_NO_THINKING[1] + DRAFT[1] - DRAFT_NO_THINKING[1]) / (TRIAGE[1] + DRAFT[1])
    print(f"\nshare of output tokens that is thinking: {thinking:.0%}")

    calls = per_minute * PEAK * (1 + DRAFTS_PER_TICKET * DRAFT[2])
    draft_calls = DRAFTS_PER_TICKET * DRAFT[2]  # draft calls per ticket, second tries included
    tokens_in = per_minute * PEAK * (TRIAGE[0] + draft_calls * DRAFT[0])
    tokens_out = per_minute * PEAK * (TRIAGE[1] + draft_calls * DRAFT[1])
    print(f"\nat the peak: {calls:,.0f} requests, {tokens_in:,.0f} input tokens, {tokens_out:,.0f} output tokens a minute")
    for tier, (requests, inputs, outputs, cap) in TIERS.items():
        print(f"  {tier:6} allows {requests:>6,} / {inputs:>10,} / {outputs:>9,} a minute, and ${cap:,} a month")
