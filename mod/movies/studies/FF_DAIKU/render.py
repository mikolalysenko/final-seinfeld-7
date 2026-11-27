"""Render the unfinished FF_DAIKU deck study without installing a movie cut."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene", choices=["deck", "crew", "departure"], default="deck"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="NAS-backed output folder"
    )
    parser.add_argument(
        "--frames", nargs="+", type=int, help="Selected frames within the chosen scene"
    )
    parser.add_argument("--blender", help="Blender executable")
    args = parser.parse_args()
    first, last = {"crew": (391, 440), "deck": (661, 796), "departure": (875, 1070)}[
        args.scene
    ]
    frames = sorted(set(args.frames or range(first, last + 1)))
    if not all(first <= f <= last for f in frames):
        parser.error(f"frames must be within {first}–{last}")
    blender = args.blender or shutil.which("blender")
    if not blender:
        mac = Path("/Applications/Blender.app/Contents/MacOS/Blender")
        if mac.is_file():
            blender = str(mac)
    if not blender:
        parser.error("Blender was not found; pass --blender")
    root = Path(__file__).resolve().parents[4]
    source = root / "mod/movies/cine/FF_DAIKU"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cast = (root / "work/movie-cast/cine").resolve()
    job = {
        "script": str(
            source
            / {"crew": "crew.py", "deck": "study.py", "departure": "departure.py"}[
                args.scene
            ]
        ),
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


if __name__ == "__main__":
    main()
