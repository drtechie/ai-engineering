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


FIGURES = [ch1_journey, ch1_training, ch1_attention, ch1_resend, ch1_window]


def main() -> None:
    for draw in FIGURES:
        draw()


if __name__ == "__main__":
    main()
