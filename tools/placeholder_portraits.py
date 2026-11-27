"""Generate labelled 48x48 placeholder portraits for mod/graphics/menu/.

Real art replaces these; they exist so the graphics pipeline is exercised
end to end and so it is obvious in-game which slot is which.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SLOTS = {  # MENU/<TIM> -> (label, background)
    "CLOUD": ("JERRY", (52, 92, 170)),
    "PCLOUD": ("JERRY", (52, 92, 170)),
    "BARRE": ("GEORGE", (120, 84, 50)),
    "TIFA": ("ELAINE", (170, 60, 90)),
    "EARITH": ("SUSAN", (200, 140, 160)),
    "RED": ("LIL\nJERRY", (190, 80, 30)),
    "YUFI": ("KRAMER", (60, 140, 70)),
    "KETC": ("PETER\nMAN", (130, 110, 60)),
    "BINS": ("UNCLE\nLEO", (90, 40, 40)),
    "CIDO": ("FRANK", (70, 70, 120)),
    "PCEFI": ("NEWMAN", (40, 40, 40)),
}


def main() -> None:
    out = ROOT / "mod" / "graphics" / "menu"
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=11)
    for slot, (label, bg) in SLOTS.items():
        img = Image.new("RGB", (48, 48), bg)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 47, 47], outline=(255, 255, 255))
        d.multiline_text((24, 24), label, fill=(255, 255, 255), font=font, anchor="mm", align="center")
        img.quantize(colors=16).save(out / f"{slot}.png")
    print(f"{len(SLOTS)} placeholders -> {out}")


if __name__ == "__main__":
    main()
