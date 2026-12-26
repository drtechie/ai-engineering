"""Build the book: a website and an epub in _book/.

Chapters are written in plain GitHub Markdown so they read well on GitHub:
figures are SVG images drawn by tools/figures.py, Mermaid diagrams use
```mermaid fences and boxes use GitHub alerts (> [!TIP], > [!WARNING], ...).
Quarto needs its own syntax for these, so this script copies the sources into
.build/, converts them, and runs Quarto there.

Links to code files (code/example.py) are relative in the sources, so they
open the file on GitHub. In the built book they are rewritten to point at the
same file on GitHub, because a website would download the file instead.

A chapter can have teaching slides: slides/<chapter number>-<chapter name>.html,
for example slides/05-embeddings-and-vector-search.html. They are copied into the website as they are, the chapter's page
gets a link to them, and slides/index.html lists them all.

Usage:  uv run tools/build.py
"""

from __future__ import annotations

import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / ".build"
OUT = ROOT / "_book"

SOURCES = ["_quarto.yml", "theme.scss", "index.md", "glossary.md", "images", "book", "slides"]

ALERT = re.compile(r"^> \[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$")
BOLD_LINE = re.compile(r"^\*\*(.+?)\*\*$")
FENCE = re.compile(r"^(`{3,}|~{3,})(.*)$")
MD_LINK = re.compile(r"\]\((?!https?://|mailto:|#)([^)\s#]+)\.md(#[^)\s]*)?\)")
CODE_LINK = re.compile(r"\]\((?!https?://|mailto:|#|/)([^)\s#]+\.(?:py|json|txt|csv|toml|ya?ml|sh))\)")
REPO_FILES = "https://github.com/drtechie/ai-engineering/blob/main"
CODE_FOLDER = re.compile(r"\]\((?!https?://|mailto:|#|/)(code/(?:[^)\s#]*/)?)\)")
REPO_FOLDERS = "https://github.com/drtechie/ai-engineering/tree/main"
FIGURE = re.compile(r"^!\[([^\]]*)\]\(([^)\s]+\.svg)\)\s*$")
SITE = "https://drtechie.github.io/ai-engineering"
CHAPTER_ENTRY = re.compile(r"^\s*-\s+(book/\S+)/index\.md\s*$", re.M)


def convert_alert(lines: list[str]) -> list[str]:
    """Turn one GitHub alert blockquote into a Quarto callout."""
    kind = ALERT.match(lines[0]).group(1).lower()
    body = [line[2:] if line.startswith("> ") else line[1:] for line in lines[1:]]
    title = ""
    if body and (m := BOLD_LINE.match(body[0].strip())):
        title = f' title="{m.group(1)}"'
        body = body[1:]
    return [f"::: {{.callout-{kind}{title}}}", *body, ":::"]


def convert(text: str, *, unnumbered: bool = False, folder: str = "") -> str:
    """Convert GitHub Markdown to Quarto Markdown, leaving code blocks alone.

    `folder` is the file's folder inside the repository, used to turn a
    relative link to a code file into a link to that file on GitHub.
    """

    def on_github(match: re.Match[str]) -> str:
        path = posixpath.normpath(posixpath.join(folder, match.group(1)))
        return f"]({REPO_FILES}/{path})"

    def folder_on_github(match: re.Match[str]) -> str:
        path = posixpath.normpath(posixpath.join(folder, match.group(1)))
        return f"]({REPO_FOLDERS}/{path})"

    out: list[str] = []
    lines = text.split("\n")
    fence = None  # the marker that opened the current code block
    first_heading_done = False
    i = 0
    while i < len(lines):
        line = lines[i]
        m = FENCE.match(line)
        if fence:
            if m and m.group(1).startswith(fence) and not m.group(2).strip():
                fence = None
            out.append(line)
        elif m:
            fence = m.group(1)
            info = m.group(2).strip()
            out.append(f"{fence}{{mermaid}}" if info == "mermaid" else line)
        elif ALERT.match(line):
            block = [line]
            while i + 1 < len(lines) and lines[i + 1].startswith(">"):
                i += 1
                block.append(lines[i])
            out.extend(convert_alert(block))
        else:
            if unnumbered and not first_heading_done and line.startswith("# "):
                line += " {.unnumbered}"
                first_heading_done = True
            if m := FIGURE.match(line):
                # The text in the brackets is for screen readers, not a caption.
                alt = m.group(1).replace('"', "'")
                line = f'![]({m.group(2)}){{fig-alt="{alt}" fig-align="center"}}'
            line = CODE_LINK.sub(on_github, line)
            line = CODE_FOLDER.sub(folder_on_github, line)
            out.append(MD_LINK.sub(lambda k: f"]({k.group(1)}.qmd{k.group(2) or ''})", line))
        i += 1
    return "\n".join(out)


def deck_names() -> dict[str, str]:
    """The slides file name for each chapter folder, numbered by chapter.

    "book/part-2-retrieval/01-embeddings-and-vector-search" is chapter 5, so
    its slides are "05-embeddings-and-vector-search".
    """
    folders = CHAPTER_ENTRY.findall((ROOT / "_quarto.yml").read_text(encoding="utf-8"))
    return {
        folder: f"{number:02d}-" + re.sub(r"^\d+-", "", Path(folder).name)
        for number, folder in enumerate(folders, 1)
    }


def link_slides(text: str, name: str) -> str:
    """Add a link to the chapter's slides under its title."""
    link = f"[Slides for teaching this chapter]({SITE}/slides/{name}.html)"
    return re.sub(r"(?m)^(# .+)$", lambda m: f"{m.group(1)}\n\n{link}", text, count=1)


def slides_index() -> str:
    """The page that lists every deck, in chapter order."""
    items = []
    for number, name in enumerate(deck_names().values(), 1):
        deck = ROOT / "slides" / f"{name}.html"
        if deck.exists():
            title = re.search(r"<title>(.*?) · slides</title>", deck.read_text(encoding="utf-8")).group(1)
            items.append(f'<li><a href="{name}.html"><span>Chapter {number}</span>{title}</a></li>')
    return (ROOT / "slides" / "index.html").read_text(encoding="utf-8").replace("<!-- decks -->", "\n".join(items))


def prepare() -> None:
    shutil.rmtree(BUILD, ignore_errors=True)
    BUILD.mkdir()
    for name in SOURCES:
        src = ROOT / name
        if src.is_dir():
            shutil.copytree(src, BUILD / name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, BUILD / name)

    (BUILD / "slides" / "index.html").write_text(slides_index(), encoding="utf-8")

    decks = deck_names()
    for md in BUILD.rglob("*.md"):
        text = convert(
            md.read_text(encoding="utf-8"),
            unnumbered=md == BUILD / "index.md",
            folder=md.parent.relative_to(BUILD).as_posix().removeprefix("."),
        )
        deck = decks.get(md.parent.relative_to(BUILD).as_posix())
        if md.name == "index.md" and deck and (BUILD / "slides" / f"{deck}.html").exists():
            text = link_slides(text, deck)
        md.with_suffix(".qmd").write_text(text, encoding="utf-8")
        md.unlink()

    config = BUILD / "_quarto.yml"
    config.write_text(
        re.sub(r"(?m)^(\s*-\s+\S+)\.md\s*$", r"\1.qmd", config.read_text(encoding="utf-8")),
        encoding="utf-8",
    )


def main() -> int:
    prepare()
    result = subprocess.run(["quarto", "render", *sys.argv[1:]], cwd=BUILD)
    if result.returncode != 0:
        return result.returncode
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(BUILD / "_book", OUT)
    print(f"\nBuilt: {OUT / 'index.html'}")
    for epub in OUT.glob("*.epub"):
        print(f"Built: {epub}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
