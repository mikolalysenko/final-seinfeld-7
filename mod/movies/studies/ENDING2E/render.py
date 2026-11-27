"""Render selected finale development frames without installing a movie."""

import argparse
import json
from pathlib import Path
import subprocess
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--post-only",
        action="store_true",
        help="Rebuild display sheets from existing raw renders",
    )
    parser.add_argument(
        "--scene",
        choices=[
            "newman",
            "lifestream",
            "susan_reach",
            "elaine_ledge",
            "jerry_boots",
            "jerry_fall",
        ],
        required=True,
    )
    parser.add_argument("--frames", type=int, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[4]
    source = Path(__file__).resolve().parent
    first, last = {
        "newman": (0, 150),
        "lifestream": (151, 794),
        "susan_reach": (795, 914),
        "elaine_ledge": (915, 969),
        "jerry_boots": (970, 991),
        "jerry_fall": (991, 1022),
    }[args.scene]
    frames = sorted(set(args.frames or range(first, last + 1)))
    if not all(first <= f <= last for f in frames):
        parser.error("Frame outside the scene range")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cast = (root / "work/movie-cast/cine").resolve()
    job = {
        "script": str(source / f"{args.scene}.py"),
        "path": [str(root / "mod/movies/cine"), str(source)],
        "frames": [first, last],
        "only": frames,
        "size": [640, 448],
        "step": 1,
        "engine": "eevee",
        "samples": 96,
        "cast": str(cast),
        "out": str(out),
        "blend": str(out / "scene.blend"),
        "poses_file": None,
        "roots": [str(root), str(root / "work")],
        "recipes": str(root / "mod/movies/cast"),
        "skip": [str(out), str(cast)],
    }
    path = out / "job.json"
    path.write_text(json.dumps(job, indent=2) + "\n")
    blender = (
        shutil.which("blender") or "/Applications/Blender.app/Contents/MacOS/Blender"
    )
    if not args.post_only:
        subprocess.run(
            [
                blender,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(root / "tools/cine/stage.py"),
                "--",
                str(path),
            ],
            check=True,
            cwd=root,
        )
    # These display previews apply the exact native crop and subtitle-band blank.
    # Encoding/subtitles and native playback require separate evidence.
    from fs7.cine.render import composite
    from fs7.cine.plates import from_canvas
    import numpy as np
    from PIL import Image, ImageDraw

    stage = json.loads((out / "stage.json").read_text())
    rendered = stage["per_frame"]
    dest = out / "display"
    dest.mkdir(exist_ok=True)
    for frame in frames:
        pf = rendered[str(frame)]
        color = np.asarray(Image.open(out / "color" / f"{frame:04}.png"))
        rgb = composite(
            color,
            np.zeros((448, 640, 3), np.uint8),
            pf["flash"],
            pf["exposure"],
            0.26,
            pf.get("plate", 1),
            pf.get("opacity", 1),
        )
        rgb[336:] = 0
        native = from_canvas(rgb, 640, 192)
        Image.fromarray(native).resize((320, 192), Image.Resampling.LANCZOS).save(
            dest / f"{frame:04}.png"
        )
    for start in range(0, len(frames), 24):
        page = frames[start : start + 24]
        im = Image.new("RGB", (1280, 212 * ((len(page) + 3) // 4)))
        draw = ImageDraw.Draw(im)
        for i, f in enumerate(page):
            x = i % 4 * 320
            y = i // 4 * 212
            im.paste(Image.open(dest / f"{f:04}.png"), (x, y + 20))
            draw.text((x + 4, y + 3), f"{args.scene} {f}", fill="white")
        im.save(out / f"review-{start // 24 + 1:02}.jpg", quality=95)


if __name__ == "__main__":
    main()
