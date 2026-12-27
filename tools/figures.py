"""Draw the book's figures as SVG files.

Every figure follows the same few rules, so the book looks like one hand drew it:

- one ink colour, one grey for secondary labels, one light fill
- one accent colour, used once per figure, on the thing the figure is about
- square corners and 1.5px lines
- text in IBM Plex Sans at 14px, the same family as the page
- drawn at its real size, never stretched to fill the column

Text is converted to outlines, so a figure looks the same on GitHub, on the
website and in the epub, whether or not the reader has the font.

Usage:  uv run tools/figures.py
"""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parent.parent
FONTS = ROOT / "tools" / "fonts"

INK = "#1b1b18"
GREY = "#74756e"
RULE = "#b9b9b3"
FILL = "#f3f3ef"
WHITE = "#ffffff"
ACCENT = "#d9480f"

SIZE = 14  # labels
SMALL = 12.5  # secondary labels


@cache
def font(weight: int, mono: bool) -> tuple:
    name = f"ibm-plex-mono-{weight}.ttf" if mono else f"ibm-plex-sans-{weight}.ttf"
    ttf = TTFont(FONTS / name)
    return ttf.getGlyphSet(), ttf.getBestCmap(), ttf["head"].unitsPerEm


def text_width(s: str, size: float = SIZE, weight: int = 400, mono: bool = False) -> float:
    glyphs, cmap, em = font(weight, mono)
    return sum(glyphs[cmap[ord(ch)]].width for ch in s) * size / em


def n(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


class Figure:
    def __init__(self, width: float, height: float, title: str) -> None:
        self.width, self.height, self.title = width, height, title
        self.parts: list[str] = []

    # --- text ---------------------------------------------------------------

    def text(self, x, y, s, *, size=SIZE, weight=400, fill=INK, anchor="start", mono=False) -> float:
        """Draw one line of text with its baseline at y. Returns its width."""
        glyphs, cmap, em = font(weight, mono)
        width = text_width(s, size, weight, mono)
        if anchor == "middle":
            x -= width / 2
        elif anchor == "end":
            x -= width
        pen = SVGPathPen(glyphs)
        advance = 0
        for ch in s:
            glyph = glyphs[cmap[ord(ch)]]
            glyph.draw(TransformPen(pen, (1, 0, 0, 1, advance, 0)))
            advance += glyph.width
        scale = size / em
        self.parts.append(
            f'<path fill="{fill}" transform="translate({n(x)} {n(y)}) scale({scale:.5f} {-scale:.5f})" '
            f'd="{pen.getCommands()}"/>'
        )
        return width

    def lines(self, x, y, rows, *, leading=None, **style) -> None:
        """Several lines of text, the first with its baseline at y."""
        leading = leading or style.get("size", SIZE) * 1.3
        for i, row in enumerate(rows):
            self.text(x, y + i * leading, row, **style)

    # --- shapes -------------------------------------------------------------

    def rect(self, x, y, w, h, *, fill=FILL, stroke=INK, sw=1.5, dash=None) -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        stroke_attr = f' stroke="{stroke}" stroke-width="{n(sw)}"' if stroke else ""
        self.parts.append(
            f'<rect x="{n(x)}" y="{n(y)}" width="{n(w)}" height="{n(h)}" fill="{fill}"{stroke_attr}{extra}/>'
        )

    def line(self, x1, y1, x2, y2, *, stroke=INK, sw=1.5) -> None:
        self.parts.append(
            f'<line x1="{n(x1)}" y1="{n(y1)}" x2="{n(x2)}" y2="{n(y2)}" stroke="{stroke}" stroke-width="{n(sw)}"/>'
        )

    def path(self, d, *, stroke=INK, sw=1.5, fill="none", cap="butt") -> None:
        self.parts.append(
            f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{n(sw)}" '
            f'stroke-linecap="{cap}" stroke-linejoin="miter"/>'
        )

    def head(self, x, y, angle, *, fill=INK, size=7) -> None:
        """A small solid arrowhead with its tip at (x, y), pointing along angle."""
        pts = []
        for back, side in ((0, 0), (-size, size * 0.45), (-size, -size * 0.45)):
            px = x + back * math.cos(angle) - side * math.sin(angle)
            py = y + back * math.sin(angle) + side * math.cos(angle)
            pts.append(f"{n(px)},{n(py)}")
        self.parts.append(f'<polygon points="{" ".join(pts)}" fill="{fill}"/>')

    def arrow(self, x1, y1, x2, y2, *, stroke=INK, sw=1.5) -> None:
        angle = math.atan2(y2 - y1, x2 - x1)
        self.line(x1, y1, x2 - 5 * math.cos(angle), y2 - 5 * math.sin(angle), stroke=stroke, sw=sw)
        self.head(x2, y2, angle, fill=stroke)

    def box(self, cx, cy, label, *, w=None, h=30, pad=10, fill=FILL, stroke=INK, color=INK,
            size=SIZE, weight=400, dash=None, sw=1.5) -> float:
        """A labelled box centred on (cx, cy). Returns its width."""
        w = w or text_width(label, size, weight) + 2 * pad
        self.rect(cx - w / 2, cy - h / 2, w, h, fill=fill, stroke=stroke, dash=dash, sw=sw)
        self.text(cx, cy + size * 0.35, label, size=size, weight=weight, fill=color, anchor="middle")
        return w

    def cells(self, x, y, shades, *, cell=13, stroke=INK, sw=1) -> None:
        """A row of small shaded squares: a list of numbers, drawn."""
        for i, shade in enumerate(shades):
            self.rect(x + i * cell, y, cell, cell, fill=shade, stroke=stroke, sw=sw)

    # --- output -------------------------------------------------------------

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        w, h = n(self.width), n(self.height)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'role="img" aria-labelledby="title"><title id="title">{self.title}</title>'
            f'<rect width="{w}" height="{h}" fill="{WHITE}"/>' + "".join(self.parts) + "</svg>\n"
        )
        path.write_text(svg, encoding="utf-8")
        print(f"Drew: {path.relative_to(ROOT)}")


def grey(level: float) -> str:
    """A grey from 0 (white) to 1 (ink)."""
    lo, hi = (0xF3, 0xF3, 0xEF), (0x1B, 0x1B, 0x18)
    return "#" + "".join(f"{round(a + (b - a) * level):02x}" for a, b in zip(lo, hi))


# =============================================================================
# Chapter 1: How an LLM works
# =============================================================================

CH1 = ROOT / "book" / "part-1-foundations" / "01-how-an-llm-works" / "images"


def ch1_journey() -> None:
    fig = Figure(680, 560, "The journey of one prompt: the text is cut into tokens, each token becomes "
                           "a vector, attention mixes the vectors, the model scores every possible next "
                           "token, one token is picked and added to the text, and the loop runs again")
    words = ["The", "capital", "of", "France", "is"]
    cx = [196 + i * 66 for i in range(6)]
    mid = (cx[0] + cx[4]) / 2

    def step(y, name, *about):
        fig.text(0, y, name, weight=600)
        fig.lines(0, y + 18, about, size=SMALL, fill=GREY)

    # Our text
    step(28, "Our text")
    fig.text(cx[0] - 29, 28, "The capital of France is", mono=True)
    fig.arrow(mid, 42, mid, 68, stroke=GREY, sw=1)

    # 1. Tokens
    step(90, "1. Tokens", "cut the text into", "small pieces")
    for x, word in zip(cx, words):
        fig.box(x, 94, word, w=58)
    fig.box(cx[5], 94, "Paris", w=58, fill=WHITE, stroke=ACCENT, color=ACCENT, dash="4 3")

    # 2. Vectors
    step(166, "2. Vectors", "each piece becomes", "a list of numbers")
    before = [[.2, .7, .4, .1], [.8, .3, .6, .2], [.1, .2, .5, .3], [.6, .9, .2, .7], [.3, .1, .4, .2]]
    for x, shades in zip(cx, before):
        fig.arrow(x, 112, x, 152, stroke=GREY, sw=1)
        fig.cells(x - 26, 155, [grey(s) for s in shades])

    # 3. Attention
    step(256, "3. Attention", "the pieces look", "at each other")
    after = before[:4] + [[.7, .8, .3, .6]]
    top = 250
    for i, weight in zip(range(4), (0.75, 2.25, 0.75, 4)):
        span = cx[4] - cx[i]
        fig.path(f"M{n(cx[4] - 6 + i * 3)} {top - 3} Q{n(cx[i] + span / 2)} {n(top - 14 - span * 0.2)} {n(cx[i])} {top - 3}",
                 stroke=INK if weight > 1 else GREY, sw=weight)
    for x, shades in zip(cx, after):
        fig.cells(x - 26, top, [grey(s) for s in shades])

    # 4. Scores
    step(340, "4. Scores", "one for every", "possible next token")
    fig.arrow(cx[4], 268, cx[4], 318, stroke=GREY, sw=1)
    scores = [("Paris", 6.0), ("a", 3.5), ("located", 3.0), ("Lyon", 2.0), ("London", 1.0)]
    for row, (token, score) in enumerate(scores):
        y = 326 + row * 19
        top_pick = row == 0
        fig.text(cx[1] + 20, y + 11, token, size=SMALL, anchor="end", weight=600 if top_pick else 400)
        fig.rect(cx[1] + 28, y, score * 30, 13, fill=INK if top_pick else RULE, stroke=None)
        fig.text(cx[1] + 34 + score * 30, y + 11, f"{score:.1f}", size=SMALL, fill=GREY)
    fig.text(cx[1] + 28, 326 + 5 * 19 + 11, "and tens of thousands more", size=SMALL, fill=GREY)

    # 5. Pick one token
    step(470, "5. Pick one token")
    fig.arrow(cx[1] + 28 + 90, 440, cx[1] + 28 + 90, 454, stroke=GREY, sw=1)
    pick_x = cx[1] + 28 + 90
    fig.box(pick_x, 471, "Paris", w=58, fill=ACCENT, stroke=ACCENT, color=WHITE, weight=600)
    fig.path(f"M{n(pick_x + 29)} 471 H{n(cx[5])} V116", stroke=ACCENT)
    fig.head(cx[5], 110, -math.pi / 2, fill=ACCENT)
    fig.text(cx[5] - 9, 464, "add it and go again", size=SMALL, fill=ACCENT, anchor="end")

    # The reply
    step(540, "The reply")
    fig.arrow(pick_x, 488, pick_x, 518, stroke=GREY, sw=1)
    fig.text(cx[0] - 29, 540, "The capital of France is Paris.", mono=True)
    fig.text(pick_x + 8, 507, "when the reply is complete", size=SMALL, fill=GREY)

    # What is the model, and what is ordinary code
    bx = 574
    fig.path(f"M{bx - 6} 146 H{bx} V438 H{bx - 6}", stroke=INK, sw=1)
    fig.text(bx + 10, 288, "the model", weight=600)
    fig.lines(bx + 10, 306, ["a file of", "numbers"], size=SMALL, fill=GREY)
    fig.path(f"M{bx - 6} 76 H{bx} V124 H{bx - 6}", stroke=RULE, sw=1)
    fig.lines(bx + 10, 97, ["ordinary", "code"], size=SMALL, fill=GREY)
    fig.path(f"M{bx - 6} 452 H{bx} V496 H{bx - 6}", stroke=RULE, sw=1)
    fig.lines(bx + 10, 471, ["ordinary", "code"], size=SMALL, fill=GREY)

    fig.save(CH1 / "journey.svg")


def ch1_training() -> None:
    fig = Figure(680, 176, "Training in stages: pretraining on a huge amount of text produces a base model, "
                           "post-training produces a chat model, and the released model is the same file "
                           "with its weights frozen")
    y = 62

    def grid(cx, shades, stroke=INK, sw=1.5):
        for r in range(4):
            fig.cells(cx - 28, y - 28 + r * 14, [grey(s) for s in shades[r]], cell=14, stroke=WHITE, sw=1)
        fig.rect(cx - 28, y - 28, 56, 56, fill="none", stroke=stroke, sw=sw)

    def product(cx, name, *about, color=INK):
        fig.text(cx, y + 50, name, weight=600, anchor="middle", fill=color)
        fig.lines(cx, y + 67, about, size=SMALL, fill=GREY, anchor="middle")

    def stage(x1, x2, name, *about):
        fig.arrow(x1, y, x2, y)
        fig.text((x1 + x2) / 2, y - 10, name, anchor="middle", size=SMALL if not about else SIZE)
        fig.lines((x1 + x2) / 2, y + 19, about, size=SMALL, fill=GREY, anchor="middle")

    # A huge amount of text
    for i, w in enumerate((44, 36, 44, 28, 40, 44, 32)):
        fig.line(20, y - 24 + i * 8, 20 + w, y - 24 + i * 8, stroke=GREY, sw=2)
    fig.lines(42, y + 50, ["A huge amount", "of text"], size=SMALL, fill=GREY, anchor="middle")

    base = [[.2, .6, .1, .8], [.5, .3, .9, .2], [.7, .1, .4, .6], [.3, .8, .2, .5]]
    chat = [[.2, .7, .1, .8], [.4, .3, .9, .4], [.7, .2, .4, .6], [.3, .8, .1, .6]]

    stage(80, 206, "Pretraining", "hide the next piece,", "predict it, adjust", "the numbers")
    grid(244, base)
    product(244, "Base model", "continues any", "document")

    stage(282, 418, "Post-training", "examples of", "instructions and", "good responses")
    grid(456, chat)
    product(456, "Chat model", "answers instead", "of continuing")

    stage(494, 576, "released")
    grid(614, chat, stroke=ACCENT, sw=2.5)
    product(614, "The model we call", "the weights", "are frozen", color=ACCENT)

    fig.save(CH1 / "training.svg")


def ch1_attention() -> None:
    fig = Figure(640, 200, "Attention in the sentence the river bank: bank pays 5% of its attention to the, "
                           "36% to river and 58% to itself, and its numbers move from money 0.60, nature 0.60 "
                           "to money 0.36, nature 0.72")
    y = 150
    the, river, bank = 44, 136, 240
    fig.box(the, y, "the", w=52, h=32, fill=WHITE)
    fig.box(river, y, "river", w=60, h=32, fill=WHITE)
    fig.box(bank, y, "bank", w=60, h=32, fill=INK, color=WHITE, weight=600)

    top = y - 16
    fig.path(f"M{bank - 16} {top} Q{(bank + the) / 2} {top - 92} {the} {top}", stroke=GREY, sw=1)
    fig.path(f"M{bank - 6} {top} Q{(bank + river) / 2} {top - 62} {river} {top}", stroke=ACCENT, sw=4)
    fig.path(f"M{bank + 4} {top} C{bank - 22} {top - 48} {bank + 50} {top - 48} {bank + 24} {top}", stroke=INK, sw=5)
    fig.text(the - 8, top - 22, "5%", size=SMALL, fill=GREY, anchor="end")
    fig.text(river - 12, top - 22, "36%", size=SMALL, fill=ACCENT, anchor="end", weight=600)
    fig.text(bank + 40, top - 30, "58%", size=SMALL, weight=600)
    fig.text(the - 26, 30, "how much attention bank pays to each word", size=SMALL, fill=GREY)

    fig.arrow(bank + 42, y, 352, y, stroke=GREY, sw=1)

    def numbers(x, y0, name, money, nature, *, strong):
        fig.text(x, y0, name, weight=600 if strong else 400, fill=INK if strong else GREY,
                 size=SIZE if strong else SMALL)
        for row, (label, value) in enumerate((("money", money), ("nature", nature))):
            yy = y0 + 12 + row * 19
            lifted = strong and label == "nature"
            fig.text(x, yy + 11, label, size=SMALL, fill=INK if strong else GREY)
            fig.rect(x + 54, yy, value * 190, 13, fill=ACCENT if lifted else (INK if strong else RULE), stroke=None)
            fig.text(x + 60 + value * 190, yy + 11, f"{value:.2f}", size=SMALL,
                     fill=ACCENT if lifted else GREY, weight=600 if lifted else 400)

    numbers(372, 40, "bank on its own", 0.60, 0.60, strong=False)
    numbers(372, 128, "bank, in this sentence", 0.36, 0.72, strong=True)

    fig.save(CH1 / "attention.svg")


def ch1_resend() -> None:
    fig = Figure(680, 204, "Three requests in one chat: the first sends the instructions and question 1, the "
                           "second sends those again with reply 1 and question 2, the third sends everything "
                           "again with reply 2 and question 3")
    fig.text(0, 14, "Request", size=SMALL, fill=GREY)
    fig.text(64, 14, "What our application sends", size=SMALL, fill=GREY)
    fig.text(680, 14, "What comes back", size=SMALL, fill=GREY, anchor="end")

    history = ["instructions"]
    ends = []
    for turn in (1, 2, 3):
        y = 30 + (turn - 1) * 44
        fig.text(0, y + 19, str(turn), weight=600)
        x = 64
        for label in history:
            w = text_width(label, SMALL) + 16
            fig.rect(x, y, w, 28, fill=FILL, stroke=RULE, sw=1)
            fig.text(x + 8, y + 18.5, label, size=SMALL, fill=GREY)
            x += w + 4
        ends.append(x - 4)
        question = f"question {turn}"
        w = text_width(question, SMALL) + 16
        fig.rect(x, y, w, 28, fill=WHITE, stroke=INK)
        fig.text(x + 8, y + 18.5, question, size=SMALL)
        x += w
        reply = f"reply {turn}"
        rw = text_width(reply, SMALL) + 16
        fig.arrow(x + 8, y + 14, 680 - rw - 6, y + 14, stroke=GREY, sw=1)
        fig.rect(680 - rw, y, rw, 28, fill=WHITE, stroke=INK)
        fig.text(680 - rw + 8, y + 18.5, reply, size=SMALL)
        history += [question, reply]

    by = 30 + 2 * 44 + 36
    fig.path(f"M64 {by} V{by + 6} H{n(ends[-1])} V{by}", stroke=ACCENT)
    fig.text(64, by + 26, "the whole conversation so far, sent again and paid for again",
             size=SMALL, fill=ACCENT, weight=600)
    fig.text(680, by + 26, "the model keeps nothing", size=SMALL, fill=GREY, anchor="end")

    fig.save(CH1 / "resend.svg")


def ch1_window() -> None:
    fig = Figure(680, 150, "The 1,000,000-token context window on turn 47, drawn to scale: pasted files take "
                           "940,000 tokens, 32,550 are still free for the reply, earlier replies take 18,400, "
                           "our questions 7,050 and our instructions 2,000")
    total = 1_000_000
    scale = 680 / total
    fig.path("M0.5 6 V16 M0.5 11 H679.5 M679.5 6 V16", stroke=GREY, sw=1)
    label = "the context window: 1,000,000 tokens"
    lw = text_width(label, SMALL) + 16
    fig.rect(340 - lw / 2, 2, lw, 18, fill=WHITE, stroke=None)
    fig.text(340, 15.5, label, size=SMALL, fill=GREY, anchor="middle")

    top, height = 30, 40
    parts = [("Our instructions", 2_000, INK), ("Our questions", 7_050, GREY), ("Earlier replies", 18_400, RULE),
             ("Pasted files", 940_000, ACCENT), ("Still free for the reply", 32_550, WHITE)]
    x = 0.0
    spans = {}
    for name, tokens, fill in parts:
        w = tokens * scale
        fig.rect(x, top, w, height, fill=fill, stroke=None)
        spans[name] = (x, w)
        x += w
    fig.rect(0.75, top, 678.5, height, fill="none", stroke=INK)

    fx, fw = spans["Pasted files"]
    fig.text(fx + 14, top + 25, "Pasted files", weight=600, fill=WHITE)
    fig.text(fx + fw - 14, top + 25, "940,000 tokens, 94% of the window", fill=WHITE, anchor="end")

    for row, name in enumerate(("Earlier replies", "Our questions", "Our instructions")):
        tokens = dict((p[0], p[1]) for p in parts)[name]
        sx, sw_ = spans[name]
        mid, y = max(sx + sw_ / 2, 1), top + height + 20 + row * 19
        fig.path(f"M{n(mid)} {top + height} V{y - 4} H{n(mid + 8)}", stroke=GREY, sw=1)
        w = fig.text(mid + 13, y, name, size=SMALL)
        fig.text(mid + 13 + w + 6, y, f"{tokens:,}", size=SMALL, fill=GREY)

    sx, sw_ = spans["Still free for the reply"]
    mid, y = sx + sw_ / 2, top + height + 20
    fig.path(f"M{n(mid)} {top + height} V{y - 4} H{n(mid - 8)}", stroke=GREY, sw=1)
    w = fig.text(mid - 13, y, "32,550", size=SMALL, fill=GREY, anchor="end")
    fig.text(mid - 13 - w - 6, y, "Still free for the reply", size=SMALL, anchor="end")

    fig.save(CH1 / "window.svg")


# =============================================================================
# Shared pieces
# =============================================================================


def titled(fig: Figure, cx, cy, label, *, h=32, pad=14, fill=FILL, stroke=INK, color=INK, w=None) -> tuple:
    """A box with a bold label. Returns its left and right edges."""
    w = w or text_width(label, SIZE, 600) + 2 * pad
    fig.box(cx, cy, label, w=w, h=h, fill=fill, stroke=stroke, color=color, weight=600)
    return cx - w / 2, cx + w / 2


def bar_chart(fig: Figure, title, rows, *, left=130, unit=4.2, top=34) -> dict:
    """Horizontal bars for percentages. Returns the y of each row and the x scale."""
    fig.text(0, top - 20, title, size=SMALL, fill=GREY)
    ys = {}
    for i, (label, value) in enumerate(rows):
        y = top + i * 26
        ys[label] = y
        fig.text(left - 10, y + 12.5, label, size=SMALL, anchor="end")
        fig.rect(left, y, 100 * unit, 16, fill=FILL, stroke=None)
        if value:
            fig.rect(left, y, value * unit, 16, fill=INK, stroke=None)
        fig.text(left + 100 * unit + 10, y + 12.5, f"{value}%", size=SMALL, weight=600)
    fig.line(left, top - 6, left, top + len(rows) * 26 - 4, stroke=INK, sw=1)
    return ys


# =============================================================================
# About this book
# =============================================================================


def book_parts() -> None:
    fig = Figure(640, 92, "The five parts of the book in order: Foundations, Retrieval, Tools and agents, "
                          "Trust, Production. Each part ends with a design chapter")
    names = ["Foundations", "Retrieval", "Tools and agents", "Trust", "Production"]
    for i, name in enumerate(names):
        x = i * 131
        fig.text(x, 14, f"Part {i + 1}", size=SMALL, fill=GREY)
        fig.text(x, 34, name, weight=600)
        fig.line(x, 52, x + 96, 52)
        fig.rect(x + 96, 46, 12, 12, fill=ACCENT, stroke=None)
        if i < 4:
            fig.head(x + 124, 52, 0, fill=GREY, size=6)
    fig.rect(0, 76, 10, 10, fill=ACCENT, stroke=None)
    fig.text(18, 85.5, "each part ends with a design chapter: one production-scale system",
             size=SMALL, fill=GREY)
    fig.save(ROOT / "images" / "parts.svg")


# =============================================================================
# Chapter 2: Prompting reliably
# =============================================================================

CH2 = ROOT / "book" / "part-1-foundations" / "02-prompting-reliably" / "images"


def ch2_prompt() -> None:
    fig = Figure(640, 338, "A prompt has two parts. The system prompt is written by us, once. The user "
                           "message is built by our code for every request, with one support ticket put "
                           "into a template. Both go to the model, and our code checks that the reply is "
                           "one of our seven labels")
    top, h = 26, 112
    # System prompt
    fig.text(0, 15, "System prompt", weight=600)
    fig.text(300, 15, "written by us, once", size=SMALL, fill=GREY, anchor="end")
    fig.rect(0.75, top, 299.25, h, fill=FILL)
    fig.lines(14, top + 24, ["You sort incoming support tickets for",
                             "Tallybook, an invoicing app.",
                             "Give each ticket exactly one label.",
                             "1. urgent   2. retention   3. billing  …"], size=SMALL, leading=21)
    # User message
    fig.text(340, 15, "User message", weight=600)
    fig.text(639, 15, "built by our code, every request", size=SMALL, fill=GREY, anchor="end")
    fig.rect(340, top, 299.25, h, fill=FILL)
    fig.text(354, top + 24, "our template, with one ticket put in:", size=SMALL, fill=GREY)
    fig.rect(354, top + 38, 271, 58, fill=WHITE, stroke=ACCENT)
    fig.lines(366, top + 61, ["I was charged twice for the Pro plan", "this month. Please refund one of them."],
              size=SMALL, leading=20, fill=ACCENT)

    # Into the model
    fig.path(f"M150 {top + h} V164 H490 V{top + h}", stroke=INK)
    fig.arrow(320, 164, 320, 182)
    titled(fig, 320, 199, "The model")
    fig.arrow(320, 216, 320, 242)
    fig.box(320, 259, "billing", w=86, h=32, fill=WHITE)
    fig.text(376, 264, "the reply", size=SMALL, fill=GREY)
    fig.arrow(320, 276, 320, 302)
    left, right = titled(fig, 320, 319, "Is it one of our seven labels?", fill=WHITE)
    fig.text(right + 13, 324, "our code checks it", size=SMALL, fill=GREY)

    fig.save(CH2 / "prompt.svg")


def ch2_loop() -> None:
    fig = Figure(640, 232, "The loop for every prompt change: change one thing in the prompt, run the test "
                           "set, compare with the version in use, then keep the change as a new version or "
                           "throw it away and read the misses, and start again")
    y = 34
    l1, r1 = titled(fig, 98, y, "Change one thing", fill=WHITE, stroke=ACCENT, color=ACCENT)
    fig.text(98, y + 36, "in the prompt", size=SMALL, fill=GREY, anchor="middle")
    l2, r2 = titled(fig, 296, y, "Run the test set")
    fig.text(296, y + 36, "every ticket, several times", size=SMALL, fill=GREY, anchor="middle")
    l3, r3 = titled(fig, 487, y, "Compare")
    fig.lines(r3 + 12, y - 4, ["better than the", "version in use?"], size=SMALL, fill=GREY)
    fig.arrow(r1 + 6, y, l2 - 6, y)
    fig.arrow(r2 + 6, y, l3 - 6, y)

    y2 = 150
    lk, rk = titled(fig, 408, y2, "Keep it", fill=INK, color=WHITE)
    fig.lines(408, y2 + 36, ["save it as a", "new version"], size=SMALL, fill=GREY, anchor="middle")
    lt, rt = titled(fig, 566, y2, "Throw it away", fill=WHITE)
    fig.lines(566, y2 + 36, ["and read", "the misses"], size=SMALL, fill=GREY, anchor="middle")
    fig.path(f"M487 {y + 16} V108 H408 V{y2 - 22}", stroke=INK)
    fig.head(408, y2 - 16, math.pi / 2)
    fig.path(f"M487 108 H566 V{y2 - 22}", stroke=INK)
    fig.head(566, y2 - 16, math.pi / 2)
    fig.text(408 + 8, 126, "yes", size=SMALL, fill=GREY)
    fig.text(566 + 8, 126, "no", size=SMALL, fill=GREY)

    # and around again
    fig.path(f"M{lk - 6} {y2} H98 V{y + 62}", stroke=GREY, sw=1)
    fig.head(98, y + 56, -math.pi / 2, fill=GREY)
    fig.path(f"M566 {y2 + 62} V222 H98 V{y2}", stroke=GREY, sw=1)
    fig.text(110, y2 - 8, "then the next change", size=SMALL, fill=GREY)

    fig.save(CH2 / "loop.svg")


def ch2_small_model() -> None:
    fig = Figure(640, 178, "Correct labels on the small model by prompt version: v1 one line 0%, v2 clear "
                           "100%, v3 tags 79%, v4 examples 95%. The gap between v2 and v4 is smaller than "
                           "the 13 points that count as a real difference")
    rows = [("v1 one line", 0), ("v2 clear", 100), ("v3 tags", 79), ("v4 examples", 95)]
    ys = bar_chart(fig, "Correct labels on the small model, by prompt version", rows)
    left, unit = 130, 4.2
    x87, x100 = left + 87 * unit, left + 100 * unit
    bottom = ys["v4 examples"] + 16
    fig.path(f"M{n(x87)} {bottom + 4} V{bottom + 10} H{n(x100)} V{bottom + 4}", stroke=ACCENT)
    fig.text(x100, bottom + 30, "within 13 points of the best: not a real difference",
             size=SMALL, fill=ACCENT, weight=600, anchor="end")
    fig.save(CH2 / "small-model.svg")


# =============================================================================
# Chapter 3: Structured outputs
# =============================================================================

CH3 = ROOT / "book" / "part-1-foundations" / "03-structured-outputs" / "images"


def ch3_questions() -> None:
    fig = Figure(640, 286, "Four questions about a reply, each harder than the one before. Does it parse, "
                           "and is it the right shape: the API can guarantee both. Is it plausible: our own "
                           "code can check, in part. Is it correct: only a test set can estimate this")
    fig.text(0, 14, "A reply from the model: so far, only text", size=SMALL, fill=GREY)
    rows = [("1. Does it parse?", "is it JSON at all"),
            ("2. Is it the right shape?", "the keys and types we expect"),
            ("3. Is it plausible?", "could these values be true for this input"),
            ("4. Is it correct?", "are the values the right ones")]
    w, h, gap, top = 330, 50, 14, 30
    for i, (question, about) in enumerate(rows):
        y = top + i * (h + gap)
        hard = i >= 2
        fig.rect(0.75, y, w, h, fill=WHITE if hard else FILL, stroke=ACCENT if hard else INK)
        fig.text(14, y + 21, question, weight=600, fill=ACCENT if hard else INK)
        fig.text(14, y + 39, about, size=SMALL, fill=GREY)
        if i:
            fig.arrow(28, y - gap + 1, 28, y - 1, stroke=GREY, sw=1)

    bx = w + 16
    y1, y2 = top, top + 2 * h + gap
    fig.path(f"M{bx} {y1} H{bx + 6} V{y2} H{bx}", stroke=INK, sw=1)
    fig.text(bx + 18, (y1 + y2) / 2 - 4, "the API can guarantee this", weight=600)
    fig.text(bx + 18, (y1 + y2) / 2 + 14, "form: a machine can check it fully", size=SMALL, fill=GREY)
    y3 = top + 2 * (h + gap)
    fig.path(f"M{bx} {y3} H{bx + 6} V{y3 + h} H{bx}", stroke=ACCENT, sw=1)
    fig.text(bx + 18, y3 + 21, "our own code, in part", weight=600)
    fig.text(bx + 18, y3 + 39, "it catches some mistakes", size=SMALL, fill=GREY)
    y4 = top + 3 * (h + gap)
    fig.path(f"M{bx} {y4} H{bx + 6} V{y4 + h} H{bx}", stroke=ACCENT, sw=1)
    fig.text(bx + 18, y4 + 21, "only a test set can estimate this", weight=600)
    fig.text(bx + 18, y4 + 39, "never for a single reply", size=SMALL, fill=GREY)

    fig.save(CH3 / "questions.svg")


def ch3_parses() -> None:
    fig = Figure(640, 178, "Replies from the small model that the parser accepted as they arrived: 1% when "
                           "the format was not mentioned, 10% when JSON was asked for, 99% with an example, "
                           "100% when the API enforced a schema")
    rows = [("1 not mentioned", 1), ("2 asked", 10), ("3 with example", 99), ("4 enforced", 100)]
    ys = bar_chart(fig, "Replies the parser accepted as they arrived, small model", rows)
    left, unit = 130, 4.2
    y = ys["3 with example"]
    fig.rect(left + 99 * unit, y, unit, 16, fill=ACCENT, stroke=None)
    x = left + 99.5 * unit
    bottom = ys["4 enforced"] + 16
    fig.path(f"M{n(x)} {y + 16} V{y + 21} H{n(x - 30)} V{bottom + 14}", stroke=ACCENT, sw=1)
    fig.text(x - 24, bottom + 30, "1 reply in 93 still came back in a code fence",
             size=SMALL, fill=ACCENT, weight=600, anchor="end")
    fig.save(CH3 / "parses.svg")


def ch3_constrained() -> None:
    fig = Figure(640, 276, "Constrained decoding, one step: the model scores every token, the schema removes "
                           "the tokens that cannot come next, and one token is picked from the ones that "
                           "are left. Here the reply so far ends in the label field, so only the seven "
                           "label words survive")
    fig.text(0, 15, "The reply so far", size=SMALL, fill=GREY)
    fig.text(112, 15, '{"label": "', mono=True)

    tokens = [("Billing", 0.95, False), ("billing", 0.8, True), ("refund", 0.62, False),
              ("urgent", 0.45, True), ("payment", 0.34, False), ("account", 0.2, True)]
    cols = [0, 226, 468]
    heads = [("1. The model scores", "every token in its vocabulary"),
             ("2. The schema removes", "tokens that cannot come next"),
             ("3. One token is picked", "from the ones that are left")]
    for x, (name, about) in zip(cols, heads):
        fig.text(x, 56, name, weight=600)
        fig.text(x, 74, about, size=SMALL, fill=GREY)

    top = 92
    for i, (token, score, legal) in enumerate(tokens):
        y = top + i * 22
        # as scored
        fig.text(cols[0], y + 12, token, size=SMALL, mono=True)
        fig.rect(cols[0] + 70, y, score * 110, 14, fill=RULE, stroke=None)
        # after the schema
        x = cols[1]
        if legal:
            fig.text(x, y + 12, token, size=SMALL, mono=True)
            fig.rect(x + 70, y, score * 110, 14, fill=INK, stroke=None)
        else:
            w = fig.text(x, y + 12, token, size=SMALL, mono=True, fill=RULE)
            fig.line(x - 3, y + 8, x + w + 3, y + 8, stroke=ACCENT)
            fig.text(x + 70, y + 12, "not one of the seven labels", size=SMALL, fill=ACCENT)
    fig.text(cols[0], top + 6 * 22 + 12, "…and every other token", size=SMALL, fill=GREY)
    fig.arrow(cols[0] + 186, top + 62, cols[1] - 12, top + 62, stroke=GREY, sw=1)
    fig.arrow(cols[1] + 204, top + 62, cols[2] - 12, top + 62, stroke=GREY, sw=1)
    fig.box(cols[2] + 44, top + 62, "billing", w=88, h=32, fill=INK, color=WHITE, weight=600)

    fig.line(0, 252, 640, 252, stroke=RULE, sw=1)
    fig.text(0, 271, "The reply grows by one token, and the three steps repeat until the object is closed.",
             size=SMALL, fill=GREY)
    fig.save(CH3 / "constrained.svg")


def ch3_repair() -> None:
    fig = Figure(640, 384, "The repair loop: ask the model, then check the reply in order. If it was cut "
                           "off or refused, give up and send the ticket to a person. If it does not parse, "
                           "has the wrong shape or is not plausible, tell the model what was wrong and ask "
                           "again while tries are left. Otherwise return the record")
    cx, rx, gx = 262, 520, 82
    ya, ys_, yf, ym, yr = 22, 90, 174, 244, 314

    la, ra = titled(fig, cx, ya, "Ask the model")
    ls, rs = titled(fig, cx, ys_, "Cut off or refused?", fill=WHITE)
    fig.text(cx, ys_ + 34, "read the stop reason", size=SMALL, fill=GREY, anchor="middle")
    lf, rf = titled(fig, cx, yf, "Parses, and the right shape?", fill=WHITE)
    lm, rm = titled(fig, cx, ym, "Plausible for this ticket?", fill=WHITE)
    lr, rr = titled(fig, cx, yr, "Return the record", fill=INK, color=WHITE)

    def down(y1, y2, label=None):
        fig.arrow(cx, y1, cx, y2)
        if label:
            fig.text(cx + 9, (y1 + y2) / 2 + 5, label, size=SMALL, fill=GREY)

    down(ya + 16, ys_ - 17)
    down(ys_ + 42, yf - 17, "no")
    down(yf + 16, ym - 17, "yes")
    down(ym + 16, yr - 17, "yes")

    # Tell the model what was wrong
    lt, rt = titled(fig, rx, 209, "Tell the model what was wrong", fill=WHITE, pad=10)
    fig.path(f"M{rf} {yf} H{rx - 40} V187", stroke=INK)
    fig.head(rx - 40, 193, math.pi / 2)
    fig.text(rf + 10, yf - 7, "no", size=SMALL, fill=GREY)
    fig.path(f"M{rm} {ym} H{rx - 40} V231", stroke=INK)
    fig.head(rx - 40, 225, -math.pi / 2)
    fig.text(rm + 10, ym - 7, "no", size=SMALL, fill=GREY)
    fig.path(f"M{rx + 50} 193 V{ya} H{ra + 6}", stroke=INK)
    fig.head(ra, ya, math.pi)
    fig.text(rx + 42, 100, "tries left:", size=SMALL, fill=GREY, anchor="end")
    fig.text(rx + 42, 117, "ask again", size=SMALL, fill=GREY, anchor="end")

    # Give up
    lg, rg = titled(fig, gx, yr, "Give up", fill=WHITE, stroke=ACCENT, color=ACCENT)
    fig.lines(gx, yr + 36, ["send the ticket", "to a person"], size=SMALL, fill=GREY, anchor="middle")
    fig.path(f"M{ls} {ys_} H{gx} V{yr - 22}", stroke=ACCENT)
    fig.head(gx, yr - 16, math.pi / 2, fill=ACCENT)
    fig.text(ls - 10, ys_ - 7, "yes", size=SMALL, fill=GREY, anchor="end")
    fig.path(f"M{rx + 50} 225 V374 H{lg - 16} V{yr} H{lg - 6}", stroke=ACCENT)
    fig.head(lg, yr, 0, fill=ACCENT)
    fig.text(rx + 42, 290, "no tries left", size=SMALL, fill=GREY, anchor="end")

    fig.save(CH3 / "repair.svg")


# =============================================================================
# Chapter 4: Design, a support-ticket triage and reply-drafting service
# =============================================================================

CH4 = ROOT / "book" / "part-1-foundations" / "04-design-ticket-triage" / "images"


def ch4_architecture() -> None:
    fig = Figure(640, 668, "The service, following one ticket. The ticket waits in a queue. A small model "
                           "fills in a record, and our code checks it; a record that fails goes to a person. "
                           "The label routes the ticket: urgent ones also alert the on-call engineer, and "
                           "thank-you notes need no reply. A second call writes a draft from the ticket, "
                           "the record and the policy for that label, and our code checks the draft; a draft "
                           "that fails is withheld. A support agent reads, edits and sends every reply")
    w, cx, side = 392, 196, 424

    def note(y, *rows, color=GREY):
        fig.arrow(w + 4, y, side - 6, y, stroke=color, sw=1)
        fig.lines(side, y - 4 if len(rows) > 1 else y + 4.5, rows, size=SMALL, fill=color)

    def down(y1, y2):
        fig.arrow(cx, y1, cx, y2, stroke=GREY, sw=1)

    def step(y, name, about, fill=FILL, stroke=INK, color=INK, h=48):
        fig.rect(0.75, y, w, h, fill=fill, stroke=stroke)
        fig.text(14, y + 20, name, weight=600, fill=color)
        fig.text(14, y + 38, about, size=SMALL, fill=GREY if color == INK else color)

    def data(y, label, *rows, mono=False):
        fig.text(0, y + 11, label, size=SMALL, fill=GREY)
        fig.path(f"M0.5 {y + 18} V{y + 26 + len(rows) * 18}", stroke=RULE, sw=2)
        fig.lines(14, y + 34, rows, size=SMALL if not mono else 12, leading=18, mono=mono)

    data(0, "a ticket arrives", "I was charged $29 twice on November 3.", "Please refund one of the charges.")
    down(64, 82)
    fig.rect(0.75, 84, w, 30, fill=WHITE, stroke=INK)
    fig.text(14, 104, "Queue", weight=600)
    fig.text(68, 104, "tickets wait here when the model is slow or down", size=SMALL, fill=GREY)
    down(114, 132)

    step(134, "1. Fill in the record", "small model, held to a schema by the API")
    data(190, "the record", 'label: billing    refund_requested: true', 'refund_amount: 29  happened_on: 2026-11-03', mono=True)
    down(254, 272)
    step(274, "Check the record", "cut off? right shape? could it be true?", fill=WHITE)
    note(298, "fails: to a person,", "with no record")
    down(322, 340)
    step(342, "Route by label", "billing goes to the billing team", fill=WHITE)
    note(366, "urgent: also alert on-call", "other: no reply needed")
    down(390, 408)

    step(410, "2. Write a draft", "from the ticket, the record and the billing policy")
    data(466, "the draft", "An agent will check both charges in our", "billing system. If the second charge is…")
    down(530, 548)
    step(550, "Check the draft", "a number from nowhere? a refund promised? a gap?", fill=WHITE)
    note(574, "fails: the agent gets", "the ticket with no draft")
    down(598, 616)
    step(618, "A support agent reads, edits and sends", "nothing reaches the customer without this step",
         fill=WHITE, stroke=ACCENT, color=ACCENT)

    fig.save(CH4 / "architecture.svg")


def ch4_cost() -> None:
    fig = Figure(640, 176, "Model cost a month for a million tickets, to scale. Small model for both steps "
                           "with thinking off: 288 dollars. Small model for both steps: 460 dollars. Small "
                           "model for triage and large model for drafts: 8,388 dollars. Large model for "
                           "both: 15,281 dollars")
    fig.text(0, 14, "Model cost a month for a million tickets, from measured token counts", size=SMALL, fill=GREY)
    rows = [("small for both, thinking off", 288, INK), ("small for both", 460, ACCENT),
            ("small triage, large drafts", 8388, INK), ("large for both", 15281, INK)]
    left, unit, top = 196, 360 / 15281, 34
    for i, (label, value, color) in enumerate(rows):
        y = top + i * 26
        fig.text(left - 10, y + 12.5, label, size=SMALL, anchor="end", fill=color,
                 weight=600 if color == ACCENT else 400)
        fig.rect(left, y, max(value * unit, 2), 16, fill=color, stroke=None)
        fig.text(left + value * unit + 10, y + 12.5, f"${value:,}", size=SMALL, weight=600, fill=color)
    fig.line(left, top - 6, left, top + len(rows) * 26 - 4, stroke=INK, sw=1)
    fig.text(left, top + len(rows) * 26 + 20, "In accent: the design this chapter chooses.",
             size=SMALL, fill=ACCENT, weight=600)
    fig.save(CH4 / "cost.svg")


# =============================================================================
# Chapter 5: Embeddings and vector search
# =============================================================================

CH5 = ROOT / "book" / "part-2-retrieval" / "01-embeddings-and-vector-search" / "images"


def ch5_scores() -> None:
    fig = Figure(640, 300, "One question, Can I get my money back, scored against five sentences in two ways. "
                           "Counting shared words gives the sentence about refunds a score of 0.00. An "
                           "embedding model gives it 0.74, the highest of the five. The model's other four "
                           "scores lie between 0.48 and 0.60, not near zero")
    fig.text(0, 14, "The question:", size=SMALL, fill=GREY)
    fig.text(86, 14, "Can I get my money back?", weight=600)
    rows = [("A refund must be requested within 45 days of the purchase.", 0.00, 0.74),
            ("An invoice can be downloaded from the billing page.", 0.33, 0.60),
            ("Do not share a customer's email address in a public issue.", 0.00, 0.55),
            ("Reset the password from the sign-in page.", 0.00, 0.50),
            ("The trial ends after 30 days.", 0.00, 0.48)]
    left, unit, top = 106, 300, 40
    for i, (sentence, counted, model) in enumerate(rows):
        y = top + i * 50
        first = i == 0
        fig.text(0, y + 12, sentence, size=SMALL, weight=600 if first else 400)
        for j, (name, value) in enumerate((("word counts", counted), ("model", model))):
            by = y + 20 + j * 12
            color = ACCENT if first and j == 1 else (INK if j == 1 else GREY)
            fig.text(left - 8, by + 8.5, name, size=11, fill=GREY, anchor="end")
            fig.rect(left, by, unit, 9, fill=FILL, stroke=None)
            if value:
                fig.rect(left, by, value * unit, 9, fill=color, stroke=None)
            fig.text(left + unit + 10, by + 8.5, f"{value:.2f}", size=11, fill=color,
                     weight=600 if j == 1 else 400)
    for i in range(5):
        fig.line(left, top + i * 50 + 18, left, top + i * 50 + 43, stroke=INK, sw=1)
    fig.text(left + unit + 50, top + 40, "no shared word,", size=SMALL, fill=ACCENT, weight=600)
    fig.text(left + unit + 50, top + 56, "and still the top score", size=SMALL, fill=ACCENT, weight=600)
    fig.save(CH5 / "scores.svg")


def ch5_pipeline() -> None:
    fig = Figure(640, 232, "Vector search in two parts. Once, ahead of time: the pages are cut into chunks, a "
                           "model turns each chunk into a vector, and the vectors are kept as the rows of a "
                           "matrix. For each question: the same model turns the question into a vector, the "
                           "matrix is multiplied by it to give one score per chunk, and the chunks with the "
                           "highest scores are returned")
    def stage(y, title, about, steps, accent_at=None):
        fig.text(0, y, title, weight=600)
        fig.text(0, y + 18, about, size=SMALL, fill=GREY)
        x = 0
        cy = y + 52
        for i, (label, note) in enumerate(steps):
            hot = i == accent_at
            w = max(text_width(label, SIZE, 600), text_width(note, SMALL)) + 26
            fig.rect(x + 0.75, cy - 22, w, 44, fill=WHITE if hot else FILL, stroke=ACCENT if hot else INK)
            fig.text(x + w / 2, cy - 3, label, weight=600, anchor="middle", fill=ACCENT if hot else INK)
            fig.text(x + w / 2, cy + 14, note, size=SMALL, fill=GREY, anchor="middle")
            x += w
            if i < len(steps) - 1:
                fig.arrow(x + 4, cy, x + 22, cy, stroke=GREY, sw=1)
                x += 26

    stage(14, "Once, ahead of time", "about two minutes for our handbook",
          [("311 pages", "the handbook"), ("4,296 chunks", "cut at headings"),
           ("the model", "text to 384 numbers"), ("a matrix", "4,296 rows of 384")])
    stage(132, "For each question", "a few thousandths of a second",
          [("a question", "plain words"), ("the same model", "it must be the same"),
           ("multiply", "one score per chunk"), ("top 5 chunks", "highest scores")], accent_at=1)
    fig.save(CH5 / "pipeline.svg")


def ch5_chunks() -> None:
    fig = Figure(640, 252, "One long page cut three ways, with the passage that answers a question marked. "
                           "Left whole, the model reads only the first 512 tokens, and the answers to 33 of our "
                           "60 questions lie in the part it never reads. Cut into equal windows of 128 tokens, "
                           "6 of 60 answers are cut in two. Cut at the page's own headings, every answer stays "
                           "in one piece")
    x0, w, h = 0.75, 440, 26
    answer_at, answer_w = 250, 30
    note_x = x0 + w + 16

    def strip(y, title, cuts, read_to=None):
        fig.text(0, y, title, weight=600)
        top = y + 10
        fig.rect(x0, top, w, h, fill=FILL if read_to is None else WHITE, stroke=INK,
                 dash=None if read_to is None else "4 3")
        if read_to is not None:
            fig.rect(x0, top, read_to, h, fill=FILL, stroke=INK)
        for cut in cuts:
            fig.line(x0 + cut, top, x0 + cut, top + h, stroke=INK, sw=1.5)
        fig.rect(x0 + answer_at, top + 7, answer_w, h - 14, fill=ACCENT, stroke=None)
        return top

    top = strip(14, "Left whole", [], read_to=44)
    fig.text(4, top + h + 16, "read", size=SMALL, fill=GREY)
    fig.text(52, top + h + 16, "never read: past the model's 512 tokens", size=SMALL, fill=GREY)
    fig.text(note_x, top + 12, "27 of 60 answers", weight=600)
    fig.text(note_x, top + 28, "were read at all", size=SMALL, fill=GREY)

    top = strip(96, "Equal windows of 128 tokens", [i * 44 for i in range(1, 10)])
    fig.text(4, top + h + 16, "a cut can fall inside the answer", size=SMALL, fill=GREY)
    fig.text(note_x, top + 12, "54 of 60 answers", weight=600)
    fig.text(note_x, top + 28, "in one piece", size=SMALL, fill=GREY)

    top = strip(178, "Cut at the page's headings", [58, 96, 170, 236, 318, 352, 405])
    fig.text(4, top + h + 16, "sections of different lengths, each about one subject", size=SMALL, fill=GREY)
    fig.text(note_x, top + 12, "60 of 60 answers", weight=600)
    fig.text(note_x, top + 28, "in one piece", size=SMALL, fill=GREY)
    fig.save(CH5 / "chunks.svg")


def ch5_kinds() -> None:
    fig = Figure(640, 178, "Share of questions whose answer was among the top 10 chunks, by kind of question: "
                           "100% when the question used the page's words, 100% for questions about exceptions, "
                           "87% for questions quoting an exact string, and 30% when the question was written "
                           "in other words than the page")
    rows = [("page's own words", 100), ("an exception", 100), ("an exact string", 87), ("other words", 30)]
    ys = bar_chart(fig, "Answer among the top 10 chunks, by kind of question (60 questions)", rows)
    left, unit = 130, 4.2
    y = ys["other words"]
    fig.rect(left, y, 30 * unit, 16, fill=ACCENT, stroke=None)
    fig.text(left + 30 * unit + 12, y + 12.5, "14 of 20 paraphrased questions missed",
             size=SMALL, fill=ACCENT, weight=600)
    fig.save(CH5 / "kinds.svg")


# ---------------------------------------------------------------------------
# Chapter 6
# ---------------------------------------------------------------------------

CH6 = ROOT / "book" / "part-2-retrieval" / "02-better-retrieval" / "images"
CH7 = ROOT / "book" / "part-2-retrieval" / "03-rag-pipeline-end-to-end" / "images"


def ch6_fusion() -> None:
    fig = Figure(640, 248, "Reciprocal rank fusion of two result lists. Search by meaning returns chunks A, B, C, D "
                           "in that order. Search by words returns C, A, E, F. Each chunk gets 1 divided by 60 plus "
                           "its place, from each list it is in. A and C are in both lists and come out on top; "
                           "A wins because it was first and second, against third and first for C")
    def column(x, title, about, items, hot=()):
        fig.text(x, 14, title, weight=600)
        fig.text(x, 32, about, size=SMALL, fill=GREY)
        for i, (name, note) in enumerate(items):
            y = 46 + i * 44
            on = name in hot
            fig.rect(x + 0.75, y, 44, 34, fill=WHITE if on else FILL, stroke=ACCENT if on else INK)
            fig.text(x + 22.75, y + 22, name, weight=600, anchor="middle", fill=ACCENT if on else INK)
            fig.text(x + 56, y + 22, note, size=SMALL, fill=GREY, mono=True)

    column(0, "By meaning", "its scores: 0.6 to 0.8",
           [("A", "place 1"), ("B", "place 2"), ("C", "place 3"), ("D", "place 4")], hot=("A", "C"))
    column(170, "By words", "its scores: 3 to 30",
           [("C", "place 1"), ("A", "place 2"), ("E", "place 3"), ("F", "place 4")], hot=("A", "C"))
    fig.arrow(318, 112, 352, 112, stroke=GREY, sw=1)
    column(370, "Fused", "only the places are used",
           [("A", "1/61 + 1/62 = 0.0325"), ("C", "1/63 + 1/61 = 0.0323"),
            ("B", "1/62        = 0.0161"), ("E", "1/63        = 0.0159")], hot=("A", "C"))
    fig.text(0, 242, "A chunk that both searches return beats a chunk that one search puts first.",
             size=SMALL, fill=GREY)
    fig.save(CH6 / "fusion.svg")


def ch6_pipeline() -> None:
    fig = Figure(640, 118, "The pipeline this chapter builds, with the time each step takes for one question. "
                           "A language model writes three variants of the question, about 1.3 seconds. Each of the "
                           "four questions is searched by meaning and by words, a few thousandths of a second, "
                           "and its two lists are fused. The four fused lists are fused again into one. A re-ranker reads the question with each of the first 50 "
                           "chunks, about one second. The top 5 are returned")
    steps = [("a question", "as asked"), ("3 variants", "1.3 s"), ("2 searches", "a few ms"),
             ("fuse", "to one list"), ("re-rank 50", "about 1 s"), ("top 5", "returned")]
    fig.text(0, 14, "For each question", weight=600)
    fig.text(0, 32, "the two steps in orange take almost all of the time", size=SMALL, fill=GREY)
    x, cy = 0, 70
    for i, (label, note) in enumerate(steps):
        hot = i in (1, 4)
        w = max(text_width(label, SIZE, 600), text_width(note, SMALL)) + 22
        fig.rect(x + 0.75, cy - 22, w, 44, fill=WHITE if hot else FILL, stroke=ACCENT if hot else INK)
        fig.text(x + w / 2, cy - 3, label, weight=600, anchor="middle", fill=ACCENT if hot else INK)
        fig.text(x + w / 2, cy + 14, note, size=SMALL, fill=GREY, anchor="middle")
        x += w
        if i < len(steps) - 1:
            fig.arrow(x + 3, cy, x + 15, cy, stroke=GREY, sw=1)
            x += 18
    fig.save(CH6 / "pipeline.svg")


def ch6_steps() -> None:
    fig = Figure(640, 284, "Two charts of the same four pipelines on the 74 held-back questions. First result is "
                           "the answer: 47% by meaning alone, 58% with word search fused in, 65% with three "
                           "variants of the question, 72% with a re-ranker. Paraphrased questions with the answer "
                           "in the top 10: 20%, then 10% with word search fused in, 55% with three variants, "
                           "and 40% after the re-ranker")
    names = ["by meaning", "+ words, fused", "+ three variants", "+ re-ranker"]
    bar_chart(fig, "The first result is the answer (74 held-back questions)",
              list(zip(names, [47, 58, 65, 72])), left=140)
    ys = bar_chart(fig, "Paraphrased questions: answer in the top 10 (20 of the 74)",
                   list(zip(names, [20, 10, 55, 40])), left=140, top=176)
    for name, value, note in (("+ words, fused", 10, "word search pushed answers out"),
                              ("+ re-ranker", 40, "so did the re-ranker")):
        y = ys[name]
        fig.rect(140, y, value * 4.2, 16, fill=ACCENT, stroke=None)
        fig.text(140 + value * 4.2 + 12, y + 12.5, note, size=SMALL, fill=ACCENT, weight=600)
    fig.save(CH6 / "steps.svg")


# =============================================================================
# Chapter 7
# =============================================================================


def ch7_pipeline() -> None:
    fig = Figure(640, 244, "The pipeline of this chapter in two rows. Top row, the search of chapter 6: the "
                           "question as asked, three variants of it written by a language model in about 1.4 "
                           "seconds, two searches for each, fused into one list, and the first 20 chunks kept. "
                           "Bottom row, the new part: a prompt made of rules, the 20 numbered excerpts and the "
                           "question; one call to a language model, about 1.1 seconds; an answer with the number "
                           "of an excerpt after each sentence; and checks on the answer, which this chapter tries one at a time")

    def row(cy, title, about, steps, hot=()):
        fig.text(0, cy - 44, title, weight=600)
        fig.text(0, cy - 27, about, size=SMALL, fill=GREY)
        x = 0
        for i, (label, note) in enumerate(steps):
            w = max(text_width(label, SIZE, 600), text_width(note, SMALL)) + 22
            fig.rect(x + 0.75, cy - 14, w, 44, fill=WHITE if i in hot else FILL, stroke=ACCENT if i in hot else INK)
            fig.text(x + w / 2, cy + 5, label, weight=600, anchor="middle", fill=ACCENT if i in hot else INK)
            fig.text(x + w / 2, cy + 22, note, size=SMALL, fill=GREY, anchor="middle")
            x += w
            if i < len(steps) - 1:
                fig.arrow(x + 3, cy + 8, x + 15, cy + 8, stroke=GREY, sw=1)
                x += 18

    row(62, "Retrieve", "chapter 6, unchanged, without the re-ranker",
        [("a question", "as asked"), ("3 variants", "1.4 s"), ("2 searches each", "a few ms"),
         ("fuse", "to one list"), ("first 20", "chunks")])
    row(180, "Generate", "this chapter: the prompt decides what the model may say",
        [("prompt", "rules, excerpts, question"), ("language model", "1.1 s"),
         ("answer", "cites its excerpts"), ("checks", "tried one by one")], hot=(0,))
    fig.save(CH7 / "pipeline.svg")


def ch7_missing() -> None:
    fig = Figure(640, 258, "Two charts on the 76 tuning questions. When the answer is among the five excerpts, "
                           "the answer is correct 98% of the time with a plain prompt and 97% with a grounded "
                           "prompt. When the page that holds the answer is hidden from the search, the answer is "
                           "wrong 11% of the time with no excerpts at all, 43% with a plain prompt and 14% with "
                           "a grounded prompt")
    bar_chart(fig, "Correct answers when the answer is among the five excerpts (60 questions)",
              [("plain prompt", 98), ("grounded prompt", 97)], left=140)
    ys = bar_chart(fig, "Wrong answers when the page that holds the answer is hidden (76 questions)",
                   [("no excerpts at all", 11), ("plain prompt", 43), ("grounded prompt", 14)], left=140, top=150)
    y = ys["plain prompt"]
    fig.rect(140, y, 43 * 4.2, 16, fill=ACCENT, stroke=None)
    fig.text(140 + 43 * 4.2 + 12, y + 12.5, "the excerpts did not hold the answer", size=SMALL, fill=ACCENT, weight=600)
    fig.save(CH7 / "missing.svg")


def ch7_accounting() -> None:
    fig = Figure(640, 236, "Where the answers to the 74 held-back questions went. The search put the answer "
                           "among the 20 excerpts for 69 questions: 63 answers were graded correct, 5 wrong and "
                           "1 was a refusal. The search missed the answer for 5 questions: 1 answer was correct "
                           "and 4 were refusals, with no wrong answer")
    fig.text(0, 14, "74 held-back questions", weight=600)
    fig.text(0, 32, "each answer graded against the handbook's own passage", size=SMALL, fill=GREY)
    unit = 640 / 74

    def strip(y, parts):
        x = 0
        for count, label, fill, color in parts:
            w = count * unit
            fig.rect(x + 0.75, y, w - 1.5, 30, fill=fill, stroke=color)
            if label:
                fig.text(x + w / 2, y + 20, label, weight=600, anchor="middle", fill=color)
            x += w

    fig.text(0, 70, "The search put the answer among the 20 excerpts: 69 questions", size=SMALL, fill=GREY)
    fig.text(640, 70, "1 refusal", size=SMALL, fill=GREY, anchor="end")
    strip(78, [(63, "63 correct", FILL, INK), (5, "", WHITE, ACCENT), (1, "", WHITE, INK)])
    fig.text(65.5 * unit, 126, "5 wrong", size=SMALL, fill=ACCENT, weight=600, anchor="middle")
    fig.text(0, 170, "The search missed it: 5 questions", size=SMALL, fill=GREY)
    strip(178, [(1, "", FILL, INK), (4, "", WHITE, INK)])
    fig.text(5 * unit + 12, 198, "1 correct, 4 refusals, no wrong answer", size=SMALL)
    fig.save(CH7 / "accounting.svg")


# =============================================================================
# Chapter 8
# =============================================================================

CH8 = ROOT / "book" / "part-2-retrieval" / "04-design-policy-archive-qa" / "images"


def ch8_architecture() -> None:
    fig = Figure(640, 560, "The design in two parts. Filing, once for each document: a small model writes a "
                           "register entry with the title, the parties and the date; the entry also records who "
                           "owns the document and whether it is still in force; the document is cut into chunks, "
                           "the register line is put in front of each, and the chunks go into two indexes. "
                           "Answering, for each question: find out which documents the asker may read; look up "
                           "the document the question names in the register, and refuse if the asker may not "
                           "read it; search only inside the documents that are allowed, in force and named; send "
                           "20 excerpts to a small model; check the reply; show the answer with its quote and source")
    fig.text(0, 14, "Filing", weight=600)
    fig.text(52, 14, "once for each document, and again when it changes", size=SMALL, fill=GREY)
    x = 0
    steps = [("a document", "contract or policy"), ("register entry", "a small model writes"), ("chunks", "register line"),
             ("two indexes", "by meaning,")]
    second = ["", "title, parties, date", "in front of each", "by words"]
    for i, (label, note) in enumerate(steps):
        w = max(text_width(label, SIZE, 600), text_width(note, SMALL), text_width(second[i], SMALL)) + 24
        fig.rect(x + 0.75, 28, w, 62, fill=FILL if i else WHITE)
        fig.text(x + w / 2, 48, label, weight=600, anchor="middle")
        fig.text(x + w / 2, 66, note, size=SMALL, fill=GREY, anchor="middle")
        fig.text(x + w / 2, 82, second[i], size=SMALL, fill=GREY, anchor="middle")
        x += w
        if i < len(steps) - 1:
            fig.arrow(x + 4, 59, x + 24, 59, stroke=GREY, sw=1)
            x += 28

    fig.text(0, 132, "Answering", weight=600)
    fig.text(84, 132, "for each question", size=SMALL, fill=GREY)
    w, cx, side = 392, 196, 424

    def note(y, *rows, color=GREY):
        fig.arrow(w + 4, y, side - 6, y, stroke=color, sw=1)
        fig.lines(side, y - 4 if len(rows) > 1 else y + 4.5, rows, size=SMALL, fill=color)

    def step(y, name, about, fill=FILL, stroke=INK, color=INK):
        fig.rect(0.75, y, w, 48, fill=fill, stroke=stroke)
        fig.text(14, y + 20, name, weight=600, fill=color)
        fig.text(14, y + 38, about, size=SMALL, fill=GREY if color == INK else color)

    rows = [
        ("1. Who is asking?", "the documents this person may read", WHITE, INK, None),
        ("2. Look up the document the question names", "in the register, by the names of the parties", FILL, INK,
         ("named, but off limits:", "a fixed sentence, no search")),
        ("3. Search inside what is left", "allowed, in force, named: first 20 chunks", WHITE, ACCENT,
         ("the search never sees", "anything else")),
        ("4. Answer from the excerpts", "small model: found, source, quote, answer", FILL, INK, None),
        ("5. Check the reply", "is the quote in the excerpt? from the named document?", WHITE, INK,
         ("fails: the same fixed", "sentence as a refusal")),
        ("6. Show the answer, its quote and its source", "and write one line to the log", WHITE, INK, None),
    ]
    y = 146
    for i, (name, about, fill, stroke, aside) in enumerate(rows):
        step(y, name, about, fill=fill, stroke=stroke, color=stroke)
        if aside:
            note(y + 24, *aside, color=ACCENT if stroke == ACCENT else GREY)
        if i < len(rows) - 1:
            fig.arrow(cx, y + 48, cx, y + 68, stroke=GREY, sw=1)
        y += 70
    fig.save(CH8 / "architecture.svg")


def ch8_results() -> None:
    fig = Figure(640, 284, "Two charts. On the 225 tuning questions about contracts, the right clause is among the "
                           "20 excerpts 39% of the time with chapter 6's hybrid search as it was, 88% with the register "
                           "line in front of every chunk, and 89% when the contract is also looked up first. On 230 "
                           "questions about handbook rules that changed, the answer gives the old rule 29% of the "
                           "time with both copies in the index, 16% when each excerpt shows its date, and 11% "
                           "when only the current copy is searched")
    bar_chart(fig, "The right clause is among the 20 excerpts (225 questions about contracts)",
              [("search as it was", 39), ("register line on chunks", 88), ("and look up first", 89)], left=170, unit=3.9)
    ys = bar_chart(fig, "The answer gives the old rule (230 questions about rules that changed in a year)",
                   [("both copies indexed", 29), ("each excerpt dated", 16), ("current copy only", 11)],
                   left=170, unit=3.9, top=176)
    y = ys["both copies indexed"]
    fig.rect(170, y, 29 * 3.9, 16, fill=ACCENT, stroke=None)
    fig.text(170 + 29 * 3.9 + 12, y + 12.5, "nothing tells the copies apart", size=SMALL, fill=ACCENT, weight=600)
    fig.save(CH8 / "results.svg")


FIGURES = [book_parts, ch1_journey, ch1_training, ch1_attention, ch1_resend, ch1_window,
           ch2_prompt, ch2_loop, ch2_small_model,
           ch3_questions, ch3_parses, ch3_constrained, ch3_repair,
           ch4_architecture, ch4_cost,
           ch5_scores, ch5_pipeline, ch5_chunks, ch5_kinds,
           ch6_fusion, ch6_pipeline, ch6_steps,
           ch7_pipeline, ch7_missing, ch7_accounting,
           ch8_architecture, ch8_results]


def main() -> None:
    for draw in FIGURES:
        draw()


if __name__ == "__main__":
    main()
