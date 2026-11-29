"""Marketing media: the title card, its animation, screenshots and short gameplay GIFs (T634).

    uv run python tools/media.py [--out release/github/media]

Everything comes from the game as filmed, nothing is painted over:

* title.png, title.gif: the re-made opening's title shot (the logo over Midgar), from its render
  ($FS7_WORK/movies/OPENINGE/cine/s05_title/frames: `fs7 cine render OPENINGE`), or from the
  pinned movie when the render isn't here.
* screens/NN-*.png: frames of the trailer's pinned takes ($FS7_OUT/trailer/footage: filmed with
  tools/trailer/film.py from mod/trailer/scenes.toml, the Cameo with `fs7 summons record`), at
  the moments in SHOTS: early game to late, no ending, no final boss.
* gifs/*.gif: a few seconds of play (CLIPS), and the promo GIFs for posts (PROMO, T672; `--promo` makes only
  those): the J/G/E fight and the chicken ride were filmed for them (gif-fight-jge in mod/trailer/scenes.toml;
  gif-chicken-ride by out/task-T672/ride.py).

Needs ffmpeg.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fs7 import config  # noqa: E402

FOOTAGE = config.OUT / "trailer" / "footage"
TITLE_FRAMES = config.WORK / "movies" / "OPENINGE" / "cine" / "s05_title" / "frames"
TITLE_MOVIE = FOOTAGE / "movies" / "OPENINGE-cine.mp4"
TITLE_HOLD = 48                   # the title shot's frame for the still: the logo settled
TITLE_SPAN = (84.85, 92.75)       # the same shot in the pinned movie (seconds)

# (file, take under footage/, second): early game to late
SHOTS = [
    ("01-muffin-stumps", "scenes/reactor-slogan", 32.2),          # the first reactor: "What's the deal with muffin stumps?"
    ("02-muffin-stumper", "scenes/fight-jge", 11.1),               # Jerry, George, Elaine vs the Muffin Stumper
    ("03-headliner", "scenes/snap-headliner", 14.6),               # Jerry's Snap!: the brick wall and the spotlight
    ("04-puffy-shirt", "scenes/puffy-shirt", 27.2),                # Wall Market: "I don't wanna be a pirate!!"
    ("05-scooter-chase", "scenes/highway-chase", 57.6),            # the scooter and the golf cart on the highway
    ("06-tops-only", "scenes/snap-tops", 34.4),                    # Elaine's Snap!: the stump lands on its head
    ("07-make-your-own-pizza", "scenes/snap-pizza", 15.9),         # Kramer's Snap!
    ("08-soup-nazi", "battles/cameos-38/ifrit/mod", 9.6),          # a Cameo: the Soup Nazi
    ("09-gold-saucer", "scenes/gondola", 121.4),                   # the Gold Saucer from the gondola
    ("10-rocket-town", "scenes/rocket-frank", 17.4),               # Frank in the rocket
    ("11-big-hug", "scenes/leo-hello", 38.6),                      # Uncle Leo's level-4 Snap!
    ("12-par-five", "scenes/fight-mulligan", 11.0),                # Mulligan, under the sea
]

# (file, take, from, seconds)
CLIPS = [
    ("headliner", "scenes/snap-headliner", 13.4, 3.0),
    ("scooter-chase", "scenes/highway-chase", 56.0, 3.0),
]

# Promo GIFs for posts (T672, T674), hot-linked from the public repo & gh-pages at native PS1 320x240:
# (file, take, spans (from, to) in seconds joined in order, width, fps, colours, crop w:h:x:y of the 640x480 take)
PROMO = [
    ("jerry-george-elaine-fight", "scenes/gif-fight-jge",           # Jerry's hit, Elaine's Cold 1, George's The Fire, the win
     [(11.4, 13.6), (16.6, 19.2), (23.0, 29.6), (31.8, 36.6)], 320, 15, 128, None),
    ("soup-nazi", "battles/cameos-38/ifrit/mod", [(9.0, 20.5)], 320, 15, 128, None),   # the Cameo: the pot, the ladle, the fire
    ("highway-chase", "scenes/highway-chase", [(50.0, 57.0)], 320, 12, 128, None),    # the scooter and the golf-cart pack
    ("chicken-ride", "scenes/gif-chicken-ride", [(8.5, 14.0)], 320, 12, 128, "480:360:80:40"),  # world map, low camera
]


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def gif_filter(width: int, fps: int, colors: int, pad_height: int | None = None) -> str:
    scale = f"fps={fps},scale={width}:-1:flags=lanczos"
    if pad_height is not None:
        scale += f",pad={width}:{pad_height}:(ow-iw)/2:(oh-ih)/2:black"
    return (f"{scale},split[a][b];[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
            f"[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle")


def title(out: Path) -> None:
    frames = sorted(p for p in TITLE_FRAMES.glob("*.png") if not p.name.startswith(".")) if TITLE_FRAMES.is_dir() else []
    if frames:
        with tempfile.TemporaryDirectory() as tmp:
            for i, p in enumerate(frames):
                shutil.copyfile(p, Path(tmp) / f"{i:04d}.png")
            ffmpeg("-i", str(frames[TITLE_HOLD]), "-vf", "scale=1280:896:flags=lanczos", str(out / "title.png"))
            ffmpeg("-framerate", "15", "-i", f"{tmp}/%04d.png", "-vf", gif_filter(320, 12, 128, pad_height=240), "-loop", "0", str(out / "title.gif"))
    else:   # the pinned movie (320x224)
        a, b = TITLE_SPAN
        ffmpeg("-ss", f"{a + TITLE_HOLD / 15:.3f}", "-i", str(TITLE_MOVIE), "-frames:v", "1", "-vf", "scale=1280:896:flags=lanczos",
               str(out / "title.png"))
        ffmpeg("-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(TITLE_MOVIE), "-vf", gif_filter(320, 12, 128, pad_height=240), "-loop", "0",
               str(out / "title.gif"))


def screens(out: Path) -> None:
    d = out / "screens"
    d.mkdir(parents=True, exist_ok=True)
    for name, take, t in SHOTS:
        ffmpeg("-ss", f"{t:.3f}", "-i", str(FOOTAGE / f"{take}.mp4"), "-frames:v", "1", str(d / f"{name}.png"))


def gifs(out: Path) -> None:
    d = out / "gifs"
    d.mkdir(parents=True, exist_ok=True)
    for name, take, t, dur in CLIPS:
        ffmpeg("-ss", f"{t:.3f}", "-t", f"{dur:.3f}", "-i", str(FOOTAGE / f"{take}.mp4"), "-vf", gif_filter(320, 15, 128), "-loop", "0",
               str(d / f"{name}.gif"))


def promo(out: Path) -> None:
    d = out / "gifs"
    d.mkdir(parents=True, exist_ok=True)
    for name, take, spans, width, fps, colors, crop in PROMO:
        cut = "".join(f"[0:v]trim={a}:{b},setpts=PTS-STARTPTS[s{i}];" for i, (a, b) in enumerate(spans))
        cut += "".join(f"[s{i}]" for i in range(len(spans))) + f"concat=n={len(spans)}:v=1:a=0"
        cut += f",crop={crop}" if crop else ""
        ffmpeg("-i", str(FOOTAGE / f"{take}.mp4"), "-filter_complex", f"{cut},{gif_filter(width, fps, colors)}",
               "-loop", "0", str(d / f"{name}.gif"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "release" / "github" / "media")
    ap.add_argument("--promo", action="store_true", help="only the promo GIFs (PROMO), leaving the rest as it is")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.promo:
        title(a.out)
        screens(a.out)
        gifs(a.out)
    promo(a.out)
    for p in sorted(a.out.rglob("*")):
        if p.name.startswith("._"):
            p.unlink()                 # macOS AppleDouble files on a network volume
        elif p.is_file():
            print(f"{p.stat().st_size / 1e6:6.2f} MB  {p.relative_to(a.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
