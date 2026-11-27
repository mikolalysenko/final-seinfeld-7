"""FF7's dialog font: measure and render text as the game draws it.

INIT/WINDOW.BIN section 1 is the font: a 4bpp TIM, 256x252, glyphs in
text-codec order (byte b) on a 21-per-row grid of 12x12 cells. Section 2
holds one byte per glyph: low 5 bits = width, high 3 bits = left padding.
The game steps the pen by padding + width and draws the glyph at the pen +
padding (T150, in the emulator: ten "!" (width 5, padding 2) sit 7 px apart,
and the narrowest window that holds them on one row is 70 + 11 px). A
dialog window wraps a row whose width passes w - 11 (`dialog.WRAP`).
Measured widths are validated against the original script's dialog windows
(tests/test_font.py).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from PIL import Image

from . import text
from .kernel import Kernel
from .tim import scan

CELL = 12
PER_ROW = 21
TAB_SPACES = 4             # {TAB} indents continuation lines under the opening quote
NAME_TOKENS = {"{CLOUD}", "{BARRET}", "{TIFA}", "{AERIS}", "{RED XIII}", "{YUFFIE}", "{CAIT SITH}",
               "{VINCENT}", "{CID}", "{PARTY 1}", "{PARTY 2}", "{PARTY 3}"}
_TOKEN = re.compile(r"\{\{|\}\}|\{[^{}]*\}")


COLOURS = ["{GRAY}", "{BLUE}", "{RED}", "{PURPLE}", "{GREEN}", "{CYAN}", "{YELLOW}", "{WHITE}"]  # = CLUT rows
WHITE = 7
ORIGINAL_NAMES = dict(zip(["{CLOUD}", "{BARRET}", "{TIFA}", "{AERIS}", "{RED XIII}", "{YUFFIE}", "{CAIT SITH}",
                           "{VINCENT}", "{CID}"],
                          ["Cloud", "Barret", "Tifa", "Aeris", "Red XIII", "Yuffie", "Cait Sith", "Vincent", "Cid"]))


def party_names(mod) -> dict[str, str]:
    """{CLOUD}-style token -> the cast sheet's name (what the game will print)."""
    import tomllib
    try:
        party = tomllib.loads((mod / "cast.toml").read_text()).get("party", {})
    except (OSError, tomllib.TOMLDecodeError):
        return dict(ORIGINAL_NAMES)
    keys = ["cloud", "barret", "tifa", "aeris", "red_xiii", "yuffie", "cait_sith", "vincent", "cid"]
    return {tok: party.get(k, ORIGINAL_NAMES[tok]) for tok, k in zip(ORIGINAL_NAMES, keys)}


@dataclass
class Font:
    sheets: list[Image.Image]   # RGBA glyph sheet per CLUT row (text colour)
    widths: bytes

    @classmethod
    def from_disc(cls, disc) -> "Font":
        k = Kernel(disc.read("INIT/WINDOW.BIN"))
        tim = scan(k.sections[1].raw)[0][1]
        return cls([tim.to_image(row).convert("RGBA") for row in range(tim.clut_h)], k.sections[2].raw)

    def advance(self, b: int) -> int:
        """How far the game moves the pen for glyph b: padding + width."""
        return (self.widths[b] & 0x1F) + (self.widths[b] >> 5) if b < len(self.widths) else 0

    def pad(self, b: int) -> int:
        return self.widths[b] >> 5 if b < len(self.widths) else 0

    def glyph(self, b: int, colour: int = WHITE) -> Image.Image:
        x, y = (b % PER_ROW) * CELL, (b // PER_ROW) * CELL
        sheet = self.sheets[min(colour, len(self.sheets) - 1)]
        return sheet.crop((x, y, x + CELL, y + CELL))


def layout(s: str, names: dict[str, str] | None = None) -> list[list[list[tuple[str, int]]]]:
    """Pages (split at {NEW}) of lines of (character, colour) as the game
    prints them. Party names come from `names` (token -> name); without it
    the worst case (9 wide letters) is used, a safe upper bound."""
    names = names or {}
    pages: list[list[list[tuple[str, int]]]] = [[[]]]
    colour = WHITE
    pos = 0

    def put(chars: str) -> None:
        pages[-1][-1].extend((c, colour) for c in chars)

    for m in list(_TOKEN.finditer(s)) + [None]:
        chunk = s[pos:m.start()] if m else s[pos:]
        for i, part in enumerate(chunk.split("\n")):
            if i:
                pages[-1].append([])
            put(part)
        if m is None:
            break
        tok = m.group(0)
        pos = m.end()
        if tok == "{NEW}":
            pages.append([[]])
            colour = WHITE
        elif tok in ("{{", "}}"):
            put(tok[0])
        elif tok == "{TAB}":
            put(" " * TAB_SPACES)
        elif tok == "{CHOOSE}":
            put(" " * 10)
        elif tok == "{, }":
            put(", ")
        elif tok == '{."}':
            put('."')
        elif tok == '{…"}':
            put('…"')
        elif tok in NAME_TOKENS:
            put(names.get(tok, "W" * 9))
        elif tok in ("{CIRCLE}", "{TRIANGLE}", "{SQUARE}", "{CROSS}"):
            put("W")
        elif tok in COLOURS:
            colour = COLOURS.index(tok)
        # waits, flashes and other effects print nothing
    return pages


def expand(s: str, names: dict[str, str] | None = None) -> list[list[str]]:
    return [["".join(c for c, _ in line) for line in page] for page in layout(s, names)]


def line_width(font: Font, line: str) -> int:
    width = 0
    for ch in line:
        try:
            b = text.encode(ch, terminate=False)[0]
        except text.EncodeError:
            b = 0
        width += font.advance(b)
    return width


def measure(font: Font, s: str, names: dict[str, str] | None = None) -> list[list[int]]:
    return [[line_width(font, line) for line in page] for page in expand(s, names)]


def render(font: Font, s: str, names: dict[str, str] | None = None, width: int | None = None,
           scale: int = 2) -> Image.Image:
    """A dialog box like the game's (blue gradient, white text), one page per
    {NEW}, stacked. `width` = the window width when known (red line = edge)."""
    pages = layout(s, names)
    widths = [[line_width(font, "".join(c for c, _ in l)) for l in p] for p in pages]
    inner = max([w for p in widths for w in p] + [40])
    box_w = max(width or 0, inner + 2 * 8)
    page_h = [max(1, len(p)) * 16 + 2 * 6 for p in pages]
    img = Image.new("RGBA", (box_w, sum(page_h) + 4 * (len(pages) - 1)), (0, 0, 0, 0))
    y0 = 0
    for p, h in zip(pages, page_h):
        grad = Image.linear_gradient("L").resize((box_w, h))
        top, bottom = Image.new("RGBA", (box_w, h), (0, 24, 128, 255)), Image.new("RGBA", (box_w, h), (24, 40, 64, 255))
        img.alpha_composite(Image.composite(bottom, top, grad), (0, y0))
        for li, line in enumerate(p):
            x = 8
            for ch, colour in line:
                try:
                    b = text.encode(ch, terminate=False)[0]
                except text.EncodeError:
                    b = 0
                img.alpha_composite(font.glyph(b, colour), (x + font.pad(b), y0 + 6 + li * 16))
                x += font.advance(b)
        if width and width < img.width:
            for yy in range(y0, y0 + h):
                img.putpixel((width - 1, yy), (255, 64, 64, 255))
        y0 += h + 4
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)
