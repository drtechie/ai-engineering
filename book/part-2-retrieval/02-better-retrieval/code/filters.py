"""Filtering: search only the chunks that carry a certain label.

Some of the handbook's pages name a category in their settings block:
"GitLab.com", "Self-managed", "Handling tickets". Data about a document that
is not its text is called metadata. A filter uses it to rule chunks in or out
before meaning or words are considered at all.

Two places to apply a filter, and they are not the same:

  after   search everything, take the top k, then drop what the filter rejects
  before  drop what the filter rejects, then search what is left

Run:  uv run book/part-2-retrieval/02-better-retrieval/code/filters.py
"""

from collections import Counter

from handbook import load_pages
from hybrid import both, by_words, fuse
from pipeline import by_meaning, chunks, rank, recall
from questions import TUNE

CATEGORY = {page.path: page.category for page in load_pages()}
K = 10


def after(allowed, k: int = K):
    """Search everything with both searches, fuse, take the top k, then apply the filter."""
    return lambda question: [p for p in both(question)[:k] if allowed(chunks()[p])]


def before(allowed, k: int = K):
    """Filter before fusing, so that both lists hold only allowed chunks. Then fuse.

    This simulates filtering inside each search: both searches here rank every chunk exactly, and
    we drop the others from the full ranking, which gives the same order. An approximate index
    or a store that filters after its own top k would not; check how yours does it.
    """
    keep = lambda order: [p for p in order if allowed(chunks()[p])]
    return lambda question: fuse(keep(by_meaning(question)), keep(by_words(question)))[:k]


if __name__ == "__main__":
    labels = Counter(CATEGORY[chunk.page] or "(none)" for chunk in chunks())
    print(f"{len(chunks()):,} chunks, {len(labels) - 1} categories. The largest:")
    for label, count in labels.most_common(6):
        print(f"  {count:>5}  {label}")
    spellings = sorted(label for label in labels if "self" in label.lower())
    print(f"\ncategories that mean self-managed: {spellings}\n")

    question = "How do I resend a license to a customer?"
    wanted = "GitLab Self-Managed licenses"
    allowed = lambda chunk: CATEGORY[chunk.page] == wanted
    print(f'{question}\nfilter: category is "{wanted}", {labels[wanted]} chunks\n')
    dropped = Counter(CATEGORY[chunks()[p].page] or "(none)" for p in both(question)[:K] if not allowed(chunks()[p]))
    print(f"  filter after the top {K}:   {len(after(allowed)(question))} results "
          f"(dropped: {dict(dropped)})")
    print(f"  filter before the search: {len(before(allowed)(question))} results\n")

    # Suppose every question came with the right category: that of the page that answers it.
    labelled = [item for item in TUNE if CATEGORY[item.page]]
    print(f"{len(labelled)} of {len(TUNE)} tuning questions are answered by a page that has a category.")
    print("For those, filtering to the right category:\n")
    print(f"{'':<26}{'results':>9}{'@1':>6}{'@5':>6}{'@10':>6}")
    for name, apply in (("no filter", None), ("filter after the top 10", after), ("filter before the search", before)):
        found, sizes = [], []
        for item in labelled:
            same = lambda chunk, item=item: CATEGORY[chunk.page] == CATEGORY[item.page]
            order = both(item.question)[:K] if apply is None else apply(same)(item.question)
            found.append(rank(order, item)), sizes.append(len(order))
        print(f"{name:<26}{sum(sizes) / len(sizes):>9.1f}{recall(found, 1):>6.0%}{recall(found, 5):>6.0%}"
              f"{recall(found, 10):>6.0%}")

    # And the other way: a filter can only keep what has a label.
    bare = len(TUNE) - len(labelled)
    print(f"\nThe other {bare} tuning questions are answered by a page with no category at all.")
    print("Any filter on category hides those answers, whatever the search behind it.")
