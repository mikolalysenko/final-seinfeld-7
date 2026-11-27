"""Export the native PS1 logo and its concept sheet from the checked-in title master.

Run with: uv run python -I mod/graphics/source/make_title.py
"""

from pathlib import Path

from PIL import Image, ImageChops, ImageOps

GRAPHICS = Path(__file__).resolve().parents[1]
RESAMPLE = Image.Resampling.LANCZOS


def main() -> None:
    master = Image.open(GRAPHICS / "source/title.png").convert("RGB")
    if master.size != (1280, 896):
        raise ValueError("expected a 1280 x 896 title master")
    master.resize((320, 224), RESAMPLE).save(GRAPHICS / "title.png", optimize=True)

    # Give future movie and art passes the same mark in colour, grey and reverse.
    bounds = ImageChops.difference(master, Image.new("RGB", master.size, "white")).getbbox()
    mark = master.crop(bounds)
    sheet = Image.new("RGB", (1024, 683), "white")
    large = ImageOps.contain(mark, (890, 450), RESAMPLE)
    sheet.paste(large, ((sheet.width - large.width) // 2, (495 - large.height) // 2))
    small = ImageOps.contain(mark, (260, 150), RESAMPLE)
    grey = ImageOps.grayscale(small)
    for x, version in zip((170, 512, 854), (small, grey, ImageOps.invert(grey))):
        if x == 854:
            sheet.paste("black", (x - 150, 505, x + 150, 670))
        sheet.paste(version, (x - small.width // 2, 587 - small.height // 2))
    sheet.save(GRAPHICS / "concept/CA-04-title.png", optimize=True)


if __name__ == "__main__":
    main()
