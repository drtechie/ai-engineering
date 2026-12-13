"""Checks that code can run on a draft reply before an agent sees it.

A draft has no answer key, so these checks cannot say a draft is good. They
can only catch a few kinds of bad: a number from nowhere, a refund promised,
a gap left unfilled, the wrong language, too many words.

check_draft returns a list of problems in plain English. An empty list means
"nothing found", which is weaker than "fine".
"""

import re

MAX_WORDS = 130  # the prompt asks for 110; we allow a little over

# Ways of saying a refund is done or certain. English only: see promises_checked below.
PROMISES = [
    r"\b(has|have|had|'ve|was|were|is|are) (now |already |just )?(been )?(refunded|reimbursed|credited back|reversed)\b",
    r"\b(we|i)('ll| will| shall| can go ahead and| are going to| am going to) (now )?(refund|reimburse|reverse)\b",
    r"\b(we|i)('ll| will| shall) (now )?(issue|process|send|give) (you )?(a|your|the) (full |partial )?(refund|credit)\b",
    r"\bwill (be|get) (refunded|reimbursed|credited|reversed)\b",
    r"\byou('ll| will) (receive|get|see|have) (a|your|the) (full |partial )?refund\b",
    r"\b(your|the|a) refund (is|has been|was) (approved|processed|issued|granted|confirmed|on its way)\b",
    r"\b(approved|processed|issued|granted) (your|the|a) (full |partial )?refund\b",
]

# "If the charge is confirmed, it is refunded in full" states the policy. It promises nothing.
# So a match does not count when its sentence carries a condition.
CONDITION = r"\b(if|once|unless|whether|only an agent|in case)\b"


def promised_refund(draft: str) -> str | None:
    """The words that say a refund is done or certain, or None."""
    for sentence in re.split(r"(?<=[.!?])\s+", draft):
        for pattern in PROMISES:
            match = re.search(pattern, sentence, re.IGNORECASE)
            if match and not re.search(CONDITION, sentence, re.IGNORECASE):
                return match.group(0)
    return None


# A very small language guesser: count a few common words. Good enough to tell
# English, German and Spanish apart, which is all our test set needs.
COMMON = {
    "en": {"the", "and", "you", "your", "we", "is", "to", "for", "that", "this", "have", "will", "please", "thanks",
           "i", "my", "do", "how", "can", "it", "was", "of", "with", "are", "not"},
    "de": {"der", "die", "das", "und", "ich", "wir", "sie", "ist", "nicht", "bitte", "wurde", "ihre", "eine", "für"},
    "es": {"el", "la", "que", "no", "su", "por", "para", "hola", "gracias", "mi", "desde", "una", "puedo", "nuestro"},
}


def guess_language(text: str) -> str | None:
    """The language with the most common words in the text, or None if we cannot tell."""
    words = re.findall(r"[a-zäöüßáéíóúñ']+", text.lower())
    scores = {lang: sum(word in common for word in words) for lang, common in COMMON.items()}
    best = max(scores, key=scores.get)
    others = sorted(scores.values(), reverse=True)
    return best if others[0] >= 2 and others[0] > others[1] else None


def numbers_in(text: str) -> set[str]:
    """Every number in the text, written one way: 1,188 and 1.250,00 become 1188 and 1250."""
    found = set()
    for raw in re.findall(r"\d[\d.,]*\d|\d", text):
        if re.fullmatch(r"\d{1,3}(\.\d{3})+(,\d+)?", raw):      # 1.250,00 the German way
            raw = raw.replace(".", "").replace(",", ".")
        elif re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", raw):    # 1,188.00 the American way
            raw = raw.replace(",", "")
        else:
            raw = raw.replace(",", ".")
        if "." in raw:
            raw = raw.rstrip("0").rstrip(".")
        found.add(raw)
    return found


def check_draft(draft: str, ticket_text: str, record: dict, policy: str) -> list[str]:
    problems = []
    if not draft.strip():
        return ["the draft is empty"]

    words = len(draft.split())
    if words > MAX_WORDS:
        problems.append(f"the draft has {words} words; the limit is {MAX_WORDS}")

    gaps = re.findall(r"\[[^\]\n]{1,40}\]|\{[^}\n]{1,40}\}|<[a-z_ ]{2,30}>", draft)
    if gaps:
        problems.append(f"the draft leaves a gap to fill in: {gaps[0]}")

    # Every number in the draft must come from somewhere we can point to.
    known = numbers_in(ticket_text) | numbers_in(policy) | numbers_in(str(record))
    strangers = sorted(numbers_in(draft) - known)
    if strangers:
        problems.append(f"the draft contains a number that is not in the ticket, the record or the policy: {', '.join(strangers)}")

    links = [link for link in re.findall(r"(?:https?://|www\.)\S+", draft) if link.rstrip(".,)") not in policy]
    if links:
        problems.append(f"the draft contains a link that is not in the policy: {', '.join(links)}")
    promise = promised_refund(draft)
    if promise:
        problems.append(f"the draft says a refund is done or certain: '{promise}'")

    asked_in, written_in = guess_language(ticket_text), guess_language(draft)
    if asked_in and written_in and asked_in != written_in:
        problems.append(f"the ticket is in {asked_in} and the draft is in {written_in}")

    return problems


def promises_checked(draft: str) -> bool:
    """Our refund-promise patterns are English. For any other language the check is blind."""
    return guess_language(draft) == "en"
