"""Load the handbook pages that fetch_handbook.py downloaded.

A page is one Markdown file. Each begins with a few lines of settings between
two "---" lines (the page's title, description and sometimes a category), then
the text. We keep the title, the category and the text, and leave the Markdown exactly as GitLab wrote it: links,
tables, headings and all. Real documents are not clean, and a search has to
work on them anyway.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from fetch_handbook import DATA, OLD  # noqa: F401  (the two copies: current, and a year earlier)

SITE = "https://handbook.gitlab.com/handbook/support/"


@dataclass
class Page:
    path: str   # for example "workflows/working-on-tickets.md"
    title: str
    text: str   # the Markdown after the settings block
    category: str = ""   # from the settings block. Many pages have none.

    @property
    def url(self) -> str:
        return SITE + re.sub(r"(_index)?\.md$", "", self.path)


def read_page(file: Path, folder: Path = DATA) -> Page:
    raw = file.read_text(encoding="utf-8")
    title, category, text = "", "", raw
    block = re.match(r"---\n(.*?)\n---\n", raw, flags=re.S)
    if block:
        text = raw[block.end():]
        found = re.search(r"^title:\s*(.+)$", block.group(1), flags=re.M)
        if found:
            title = found.group(1).strip().strip("\"'")
        found = re.search(r"^category:\s*(.+)$", block.group(1), flags=re.M)
        if found:
            category = found.group(1).strip().strip("\"'")
    return Page(file.relative_to(folder).as_posix(), title or file.stem, text.strip(), category)


def load_pages(folder: Path = DATA) -> list[Page]:
    """Every page of one copy of the handbook, in a fixed order."""
    if not folder.exists():
        raise SystemExit("No handbook found. Run fetch_handbook.py first.")
    return [read_page(file, folder) for file in sorted(folder.rglob("*.md"))]


def words(text: str) -> int:
    return len(text.split())


if __name__ == "__main__":
    pages = load_pages()
    counts = sorted(words(page.text) for page in pages)
    print(f"{len(pages)} pages, {sum(counts):,} words")
    print(f"shortest {counts[0]}, typical {counts[len(counts) // 2]}, longest {counts[-1]:,}")
