"""Crop and grade the Seinfeld cast photos into FF7 menu portraits.

Run from any directory:

    python -I mod/graphics/source/prepare_portraits.py

The normalized source photos live beside this script in ``photos/``; see
``PORTRAIT_SOURCES.md`` for their origins and credits. The crop rectangles are
in source-image pixels. Foreground masks in ``masks/`` cut each cropped photo
out onto a plain white background. Outputs are 384px RGB masters, 48px indexed
game portraits, and the source contact sheet. Only Pillow is required.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "source"
PHOTOS = MASTER / "photos"
MASKS = MASTER / "masks"
MENU = ROOT / "menu"

# Keep faces large enough to survive the 48px conversion. A little shoulder or
# a signature prop (Kramer's pigeon, George's thumbs-up) anchors each silhouette.
CROPS = {
    "CLOUD": (45, 0, 285, 240),
    "PCLOUD": (100, 80, 430, 410),
    "BARRE": (45, 0, 330, 285),
    "TIFA": (55, 10, 275, 230),
    "EARITH": (190, 40, 950, 800),
    "RED": (165, 95, 585, 515),
    "YUFI": (165, 165, 345, 345),
    "KETC": (45, 15, 225, 195),
    "BINS": (20, 15, 180, 175),
    "CIDO": (75, 0, 230, 155),
    "PCEFI": (35, 15, 215, 195),
}


def prepare(slot: str, crop: tuple[int, int, int, int]) -> Image.Image:
    source = ImageOps.exif_transpose(Image.open(PHOTOS / f"{slot}.png")).convert("RGB")
    if not (0 <= crop[0] < crop[2] <= source.width and 0 <= crop[1] < crop[3] <= source.height):
        raise ValueError(f"{slot}: crop {crop} is outside source image {source.size}")
    if crop[2] - crop[0] != crop[3] - crop[1]:
        raise ValueError(f"{slot}: crop must be square, got {crop}")

    master = source.crop(crop).resize((384, 384), Image.Resampling.LANCZOS)
    master = ImageEnhance.Contrast(master).enhance(1.06)
    master = ImageEnhance.Color(master).enhance(1.04)
    master = master.filter(ImageFilter.UnsharpMask(radius=1.3, percent=70, threshold=3))

    mask = Image.open(MASKS / f"{slot}.png").convert("L")
    if mask.size != master.size:
        raise ValueError(f"{slot}: mask size {mask.size} does not match master {master.size}")
    white = Image.new("RGB", master.size, "white")
    master = Image.composite(master, white, mask)
    master.save(MASTER / f"{slot}.png", optimize=True)

    small = master.resize((48, 48), Image.Resampling.LANCZOS)
    small = small.filter(ImageFilter.UnsharpMask(radius=0.45, percent=55, threshold=2))
    small = small.quantize(
        colors=128,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.FLOYDSTEINBERG,
    )
    small.save(MENU / f"{slot}.png", optimize=True)
    return master


def contact_sheet(images: dict[str, Image.Image]) -> Image.Image:
    sheet = Image.new("RGB", (840, 684), "#242a30")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    for i, (slot, master) in enumerate(images.items()):
        x, y = (i % 4) * 210 + 9, (i // 4) * 228 + 8
        sheet.paste(master.resize((192, 192), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 96, y + 204), slot, font=font, fill="#f2eee2", anchor="mm")
    return sheet


def main() -> None:
    MASTER.mkdir(parents=True, exist_ok=True)
    MENU.mkdir(parents=True, exist_ok=True)
    images = {slot: prepare(slot, crop) for slot, crop in CROPS.items()}
    contact_sheet(images).save(MASTER / "contact-sheet.png", optimize=True)
    for slot in images:
        print(f"{slot}: 384px master + 48px indexed portrait")
    print(f"Art written to {ROOT}")


if __name__ == "__main__":
    main()
