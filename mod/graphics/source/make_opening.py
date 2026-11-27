"""Rebuild Final Seinfeld's FFVII-style opening assets (T366).

uv run python mod/graphics/source/make_opening.py
Original developer lettering is imported directly from the player's disc by
fs7.opening; only new cast/mod lettering and generated artwork live here.
"""

from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SCALE = 4


def font(size, handwritten=False):
    candidates = (
        [
            Path("/System/Library/Fonts/MarkerFelt.ttc"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
        ]
        if handwritten
        else [
            Path("/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"),
        ]
    )
    return ImageFont.truetype(str(next(p for p in candidates if p.exists())), round(size * SCALE))


def line(s, size, width, handwritten=False, colour="white"):
    f = font(size, handwritten)
    box = f.getbbox(s)
    im = Image.new("RGBA", (box[2] - box[0] + 4, box[3] - box[1] + 4))
    ImageDraw.Draw(im).text((2 - box[0], 2 - box[1]), s, font=f, fill=colour)
    im.thumbnail((width * SCALE, 17 * SCALE), Image.Resampling.LANCZOS)
    return im


def studio_cards(folder):
    """Draw the two boot idents at their respective framebuffer and sprite sizes."""
    pub = Image.new("RGBA", (232 * SCALE, 44 * SCALE))
    ink = ImageDraw.Draw(pub)
    # Folded red V. Keep the fold and the white type clear of each other at 1x.
    ink.polygon([(x * SCALE, y * SCALE) for x, y in [(6, 4), (15, 4), (21, 18), (18, 25)]], fill="#b62935")
    ink.polygon([(x * SCALE, y * SCALE) for x, y in [(18, 25), (29, 4), (38, 4), (24, 25)]], fill="#ff6661")
    word = line("VANDELAYSOFT", 25, 184)
    pub.alpha_composite(word, (41 * SCALE, 14 * SCALE - word.height // 2))
    ink.text((116 * SCALE, 36 * SCALE), "NOT ENDORSED BY SQUARESOFT", font=font(10), anchor="mm", fill="#d7d7d7")
    pub.resize((232, 44), Image.Resampling.LANCZOS).save(folder / "publisher.png")

    # The first card is a full interlaced screen: plain white lettering on black, the house style of
    # the native "Presents" card.
    card = Image.new("RGB", (640, 480), "black")
    draw = ImageDraw.Draw(card)
    white = "white"

    def face(mac, linux, size):
        paths = [Path("/System/Library/Fonts/Supplemental") / mac,
                 Path("/usr/share/fonts/truetype/dejavu") / linux]
        return ImageFont.truetype(str(next(p for p in paths if p.exists())), size)

    name = face("Arial.ttf", "DejaVuSans.ttf", 46)
    word = face("Arial.ttf", "DejaVuSans.ttf", 30)
    draw.text((320, 200), "ChatGPT and Claude", font=name, fill=white, anchor="mm")
    draw.text((320, 262), "Present", font=word, fill=white, anchor="mm")
    # Four spot inks keep the lettering at full resolution and fit the fixed startup file.
    card.quantize(4, method=Image.Quantize.MAXCOVERAGE, dither=Image.Dither.NONE).convert("RGB").save(
        folder / "presenter.png"
    )


def main():
    folder = ROOT / "opening"
    source = ROOT / "source" / "opening"
    Image.open(source / "ff7-style-background.png").convert("RGB").resize(
        (320, 240), Image.Resampling.LANCZOS
    ).save(folder / "credits-background.png")
    title = Image.open(source / "ff7-style-title.png").convert("RGB")
    title.resize((320, 240), Image.Resampling.LANCZOS).save(folder / "title-card.png")

    studio_cards(folder)

    credits = json.loads((folder / "credits.json").read_text())
    cast = [pair for page in credits["cast"] for pair in page]
    cast += [
        ("Overthinking", "Claude"),
        ("Second Opinion", "ChatGPT"),
        ("Fan parody - not endorsed", "by Squaresoft"),
    ]
    sheet = Image.new("RGBA", (144 * SCALE, len(cast) * 36 * SCALE))
    for i, pair in enumerate(cast):
        for j, s in enumerate(pair):
            im = line(s, 20, 144, handwritten=True)
            sheet.alpha_composite(im, (0, (36 * i + 18 * j) * SCALE))
    sheet.resize((144, len(cast) * 36), Image.Resampling.LANCZOS).save(folder / "cast-credits.png")

    mic = Image.open(source / "microphone.png").convert("RGB")
    fitted = Image.new("RGB", (150, 150))
    fitted.paste(mic.resize((138, 138), Image.Resampling.LANCZOS), (6, 0))
    fitted.quantize(colors=256).save(ROOT / "tim/MENU/SAVEMENU.MNU/004edc-150x150-8bpp.png")


if __name__ == "__main__":
    main()
