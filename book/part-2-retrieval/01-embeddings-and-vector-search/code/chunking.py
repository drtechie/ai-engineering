"""Cut pages into chunks: three ways.

  whole_page   no cutting at all: one chunk per page
  fixed        a window of N tokens, moved along the page, with or without overlap
  by_heading   cut at the page's own headings, then pack paragraphs up to N tokens

A chunk remembers which page it came from and where in the page it starts, so
that a search result can point back to its source.

Run:  uv run book/part-2-retrieval/01-embeddings-and-vector-search/code/chunking.py
"""

import re
from dataclasses import dataclass

from embed import MAX_TOKENS, count_tokens, tokenizer
from handbook import Page, load_pages


@dataclass
class Chunk:
    page: str        # path of the page it came from
    start: int       # position of its first character in the page text
    text: str        # the words of the page, unchanged
    heading: str = ""  # "Page title > Section > Subsection", when we know it

    def to_embed(self, with_heading: bool = False) -> str:
        """The text we hand to the model. Optionally the heading path goes first."""
        return f"{self.heading}\n\n{self.text}" if with_heading and self.heading else self.text


def whole_page(page: Page) -> list[Chunk]:
    return [Chunk(page.path, 0, page.text, page.title)] if page.text else []


def fixed(page: Page, size: int = 256, overlap: int = 0) -> list[Chunk]:
    """Windows of `size` tokens. Each window starts `size - overlap` tokens after the last.

    The model adds a marker token at each end of a text, so a window of 510
    tokens is the longest that fits in its limit of 512.
    """
    spans = [span for span in tokenizer().encode(page.text).offsets if span != (0, 0)]
    chunks, step = [], size - overlap
    for first in range(0, len(spans), step):
        window = spans[first:first + size]
        begin, end = window[0][0], window[-1][1]
        chunks.append(Chunk(page.path, begin, page.text[begin:end], page.title))
        if first + size >= len(spans):
            break
    return chunks


HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", flags=re.M)


def sections(page: Page) -> list[tuple[int, str, str]]:
    """Split a page at its Markdown headings: (start, heading path, text) for each part."""
    marks = [m for m in HEADING.finditer(page.text) if not inside_code(page.text, m.start())]
    starts = [0] + [m.start() for m in marks] + [len(page.text)]
    path: list[tuple[int, str]] = []
    found = []
    for index in range(len(starts) - 1):
        if index > 0:
            mark = marks[index - 1]
            level = len(mark.group(1))
            path = [(lvl, name) for lvl, name in path if lvl < level] + [(level, mark.group(2))]
        text = page.text[starts[index]:starts[index + 1]]
        if text.strip():
            heading = " > ".join([page.title] + [name for _, name in path])
            found.append((starts[index], heading, text))
    return found


def inside_code(text: str, position: int) -> bool:
    """A line starting with # inside a ``` block is a comment, not a heading."""
    return text.count("```", 0, position) % 2 == 1


def pieces(text: str, size: int) -> list[tuple[int, int, int]]:
    """Cut a section into (start, end, tokens) pieces, none longer than `size` tokens.

    Paragraphs first. A paragraph that is too long (a table, a code block) is cut
    into lines, and a line that is still too long into windows of tokens.
    """
    found = []
    for paragraph in re.finditer(r"\S.*?(?=\n\s*\n|\Z)", text, flags=re.S):
        if count_tokens(paragraph.group()) <= size:
            found.append((paragraph.start(), paragraph.end()))
            continue
        for line in re.finditer(r"[^\n]+", paragraph.group()):
            begin = paragraph.start() + line.start()
            if count_tokens(line.group()) <= size:
                found.append((begin, begin + len(line.group())))
                continue
            spans = [span for span in tokenizer().encode(line.group()).offsets if span != (0, 0)]
            for first in range(0, len(spans), size - 2):
                window = spans[first:first + size - 2]
                found.append((begin + window[0][0], begin + window[-1][1]))
    return [(begin, end, count_tokens(text[begin:end])) for begin, end in found]


def keep_lead_ins(text: str, found: list[tuple[int, int, int]], size: int) -> list[tuple[int, int, int]]:
    """Join a piece that ends in a colon ("Do not:") to the piece it introduces, if the two fit."""
    joined: list[tuple[int, int, int]] = []
    for begin, end, tokens in found:
        if joined and text[joined[-1][0]:joined[-1][1]].rstrip().endswith(":") and joined[-1][2] + tokens <= size:
            first, _, before = joined.pop()
            joined.append((first, end, before + tokens))
        else:
            joined.append((begin, end, tokens))
    return joined


def by_heading(page: Page, size: int = 256, lead_ins: bool = False) -> list[Chunk]:
    """One chunk per section. A section longer than `size` tokens is packed piece by piece.

    With `lead_ins`, a line that introduces a list is never separated from the start of that list.
    """
    chunks = []
    for start, heading, text in sections(page):
        if count_tokens(text) <= size:
            chunks.append(Chunk(page.path, start, text.strip(), heading))
            continue
        begin, end, current = None, None, 0
        found = pieces(text, size)
        for piece_begin, piece_end, tokens in keep_lead_ins(text, found, size) if lead_ins else found:
            if begin is not None and current + tokens > size:
                chunks.append(Chunk(page.path, start + begin, text[begin:end], heading))
                begin, current = None, 0
            if begin is None:
                begin = piece_begin
            end, current = piece_end, current + tokens
        if begin is not None:
            chunks.append(Chunk(page.path, start + begin, text[begin:end], heading))
    return chunks


def chunk_all(pages: list[Page], cut, **settings) -> list[Chunk]:
    return [chunk for page in pages for chunk in cut(page, **settings)]


if __name__ == "__main__":
    pages = load_pages()
    print(f"{'how the pages are cut':<28}{'chunks':>8}{'typical':>9}{'longest':>9}{'over the limit':>16}")
    for name, cut, with_heading, settings in [
        ("whole page", whole_page, False, {}),
        ("fixed, 512 tokens", fixed, False, {"size": 512}),
        ("fixed, 500 tokens", fixed, False, {"size": 500}),
        ("fixed, 256 tokens", fixed, False, {"size": 256}),
        ("fixed, 128 tokens", fixed, False, {"size": 128}),
        ("fixed, 256, overlap 64", fixed, False, {"size": 256, "overlap": 64}),
        ("by heading, up to 256", by_heading, False, {"size": 256}),
        ("by heading, heading added", by_heading, True, {"size": 256}),
    ]:
        chunks = chunk_all(pages, cut, **settings)
        # Count what the model will read: with the heading in front, if we add it.
        sizes = sorted(count_tokens(chunk.to_embed(with_heading)) for chunk in chunks)
        over = sum(size > MAX_TOKENS for size in sizes)
        print(f"{name:<28}{len(chunks):>8,}{sizes[len(sizes) // 2]:>9,}{sizes[-1]:>9,}{over:>16,}")
    print(f"\nThe model reads {MAX_TOKENS} tokens of a chunk. Anything after that is dropped without a warning.")
