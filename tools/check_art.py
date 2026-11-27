"""Check menu portrait art and render a contact sheet.

    uv run python tools/check_art.py            # checks mod/graphics/menu
    uv run python tools/check_art.py --sheet out.png

Rules (see docs/ART.md): 48x48, at most 256 colours, opaque. Prints one line
per slot and exits non-zero if anything is wrong or missing.
"""

import argparse
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SLOTS = {"CLOUD": "Jerry", "PCLOUD": "Jerry (flashback, 1980s)", "BARRE": "George", "TIFA": "Elaine",
         "EARITH": "Susan", "RED": "Lil Jerry", "YUFI": "Kramer", "KETC": "Peterman",
         "BINS": "Uncle Leo", "CIDO": "Frank", "PCEFI": "Newman"}


def check(path: Path) -> list[str]:
    problems = []
    img = Image.open(path)
    if img.size != (48, 48):
        problems.append(f"size {img.size}, need 48x48")
    if img.mode == "P":
        colours = len(set(img.get_flattened_data()))
    else:
        colours = len(img.convert("RGBA").getcolors(1 << 16) or []) or 99999
        if colours > 256:
            problems.append(f"{colours} colours, need <= 256 (save as indexed PNG)")
    rgba = img.convert("RGBA")
    if any(a < 255 for *_, a in rgba.get_flattened_data()):
        problems.append("has transparent pixels; portraits must be opaque")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "mod" / "graphics" / "menu"))
    ap.add_argument("--sheet", help="write a 4x contact sheet PNG here")
    args = ap.parse_args()
    folder = Path(args.dir)
    bad = 0
    tiles = []
    for slot, who in SLOTS.items():
        path = folder / f"{slot}.png"
        if not path.exists():
            print(f"MISSING {slot}.png ({who})")
            bad += 1
            continue
        problems = check(path)
        bad += bool(problems)
        print(f"{'ok     ' if not problems else 'PROBLEM'} {slot}.png ({who})" + (": " + "; ".join(problems) if problems else ""))
        tiles.append(Image.open(path).convert("RGB").resize((192, 192), Image.NEAREST))
    title = folder.parent / "title.png"
    if title.exists():
        img = Image.open(title)
        ok = img.size == (320, 224)
        bad += not ok
        print(f"{'ok     ' if ok else 'PROBLEM'} title.png (FINAL SEINFELD VII)" + ("" if ok else f": size {img.size}, need 320x224"))
    else:
        print("missing title.png (optional until the logo is drawn)")
    if args.sheet and tiles:
        sheet = Image.new("RGB", (4 * 200, ((len(tiles) + 3) // 4) * 200), (30, 30, 30))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % 4) * 200 + 4, (i // 4) * 200 + 4))
        sheet.save(args.sheet)
        print(f"contact sheet -> {args.sheet}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
