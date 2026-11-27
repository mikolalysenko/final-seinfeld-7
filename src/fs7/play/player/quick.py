"""Quick starts for the release player (T302): prepared moments in a release.

The release player runs PCSX ReARMed with the core's HLE BIOS (no BIOS file
reaches the browser). A save state embeds the BIOS image, so the scene
library's cached states (made with the real BIOS for `fs7 play`) can't be
used; this makes the same scenes again on the native core of the same
commit with ``pcsx_rearmed_bios=HLE``, in a cache of their own
(out/scenario-cache-hle/), and writes them into a release:

    <release>/quick/<id>.state.gz   the state (gzip; the player inflates it)
    <release>/quick/<id>.jpg        160x120 picture of the moment
    -> manifest "quick": [{id, title, note, group, kind: "state", state, thumb, disc}]

What goes in (QUICK below): the intro (just before New Game plays it), the
reactor approach, every working Cameo of the Playtest tour (fs7.play.tour,
e.g. Junior Mint), Kramer's weapon, and a few re-made movies. The Demo:
Reactor is a memory card (fs7.demo, T294), added by fs7.release.

    uv run python -m fs7.play.player.quick make --build release-src --out out/release/0.1.0/quick
    uv run python -m fs7.play.player.quick list --build main
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
import time
from pathlib import Path

from ... import config

HLE = {"pcsx_rearmed_bios": "HLE"}
CHAPTER = [("scenario:scenes-chapter-1/reactor-bridge", "Reactor approach (MD1_1)", "Chapter 1, at the bridge into the reactor"),
           ("scenario:scenes-chapter-2/sector-7", "Sector 7 slums (MDS7)", "Chapter 2")]
GROUPS = {"Intro": 99, "Cameos": 99, "Kramer": 2, "Re-made movies": 4, "Conditions": 0, "Party leads": 0, "Demo disc": 0}


def hle_cache() -> Path:
    return config.OUT / "scenario-cache-hle"


def pick(build: str) -> list[dict]:
    """The quick starts for a build: chapter scenes + the tour's working entries, by group."""
    from .. import tour as TOUR
    from .. import library as LIB
    rows = []
    try:
        image1 = str(LIB.resolve_build(build, 1))
    except LIB.SceneError:
        image1 = None
    seen: dict[str, int] = {}
    for e in TOUR.entries(build):
        g = e["group"]
        if e.get("broken") or e.get("wip") or e.get("leader") or not e.get("image"):
            continue
        if seen.get(g, 0) >= GROUPS.get(g, 0):
            continue
        seen[g] = seen.get(g, 0) + 1
        title = "Start of the game: the intro" if g == "Intro" else e["title"]
        if g == "Cameos":     # the battle starts on Jerry's open command menu (to_menu)
            e["note"] = "Guard Scorpion. Jerry's turn: Cameo, then scroll down to " + e["title"].split(" (")[0]
        rows.append({"id": LIB.slug(e["scene"]), "scene": e["scene"], "title": title, "note": e.get("note", ""),
                     "group": "Story" if g == "Intro" else g, "disc": e["disc"], "image": e["image"]})
        if g == "Intro" and image1:
            for scene, t, note in CHAPTER:
                rows.append({"id": LIB.slug(scene), "scene": scene, "title": t, "note": note, "group": "Story",
                             "disc": 1, "image": image1})
    return rows


def to_menu(m, image: Path, state: bytes, toggles: dict, limit: int = 1800):
    """A battle scene made with fs7 play's battle toggles (freeze, immortal, full ATB, applied every frame
    there) hands over before anyone can act; the player has no toggles. Run on, toggles applied, until a
    party member's command menu is open, and hand over there instead."""
    from ...emu import battle as B
    if Path(getattr(m, "image", "") or "").resolve() != image.resolve():
        m.load(image)
    m.load_state(state)
    on = [B.TOGGLES[k] for k, v in toggles.items() if v and k in B.TOGGLES]
    for _ in range(limit):
        if B.loaded(m):
            for t in on:
                t(m)
        m.run(1)
        if m.u16(B.MENU) == B.MENU_IDS["command"]:
            m.run(20)
            return m.save_state(), m.frame
    return state, None


def say(msg: str) -> None:
    print(msg, flush=True)


def make(build: str, out: Path, log=say, only: list[str] | None = None) -> list[dict]:
    """Make every quick start's state on the HLE core and write them to `out`."""
    from ... import scenario as SC
    from .. import library as LIB
    from ...emu.boot import Machine
    SC.CACHE = hle_cache()                  # never mix with the real-BIOS caches of fs7 play
    rows = [r for r in pick(build) if not only or r["id"] in only]
    out.mkdir(parents=True, exist_ok=True)
    by_image: dict[str, list[dict]] = {}
    for r in rows:
        by_image.setdefault(r["image"], []).append(r)
    done = []
    m = None
    try:
        for image, items in by_image.items():
            if m is None:
                m = Machine(Path(image), options=HLE)
            for r in items:
                t = time.time()
                try:
                    hit = LIB.cached(Path(image), r["scene"])
                    if not hit:
                        state, info, frame = LIB.build_state(m, Path(image), r["scene"], log=lambda s: None)
                        LIB.store(Path(image), r["scene"], state, info, frame)
                        hit = LIB.cached(Path(image), r["scene"])
                    state, info = hit
                    frame = None
                    if info.get("toggles"):
                        state, frame = to_menu(m, Path(image), state, info["toggles"])
                except Exception as e:      # noqa: BLE001 (one bad scene must not sink a release)
                    log(f"  quick start {r['id']}: failed ({type(e).__name__}: {e})")
                    continue
                (out / f"{r['id']}.state.gz").write_bytes(gzip.compress(state, 6))
                key = LIB.image_key_or_none(Path(image))
                jpg = SC.CACHE / key / f"{LIB.cache_name(r['scene'], None)}.jpg" if key else None
                thumb = None
                if frame is not None:
                    from PIL import Image
                    im = Image.fromarray(frame)
                    im.thumbnail((160, 120))
                    im.convert("RGB").save(out / f"{r['id']}.jpg", quality=80)
                    thumb = f"{r['id']}.jpg"
                elif jpg and jpg.exists():
                    shutil.copy2(jpg, out / f"{r['id']}.jpg")
                    thumb = f"{r['id']}.jpg"
                done.append({"id": r["id"], "title": r["title"], "note": r["note"], "group": r["group"], "kind": "state",
                             "state": f"{r['id']}.state.gz", "thumb": thumb, "disc": r["disc"], "scene": r["scene"],
                             "toggles": info.get("toggles") or {}})
                log(f"  quick start {r['id']}: {time.time() - t:.1f} s")
    finally:
        if m is not None:
            m.close()
    (out / "quick.json").write_text(json.dumps(done, indent=1))
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m fs7.play.player.quick", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "make"])
    ap.add_argument("--build", default="main", help="out/<build>/ (fs7.release uses release-src)")
    ap.add_argument("--out", type=Path, help="make: the release's quick/ folder")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for r in pick(a.build):
            print(f"{r['group']:16} disc {r['disc']}  {r['scene']:48} {r['title']}")
        return 0
    if not a.out:
        ap.error("make needs --out")
    rows = make(a.build, a.out, only=a.only)
    print(f"{len(rows)} quick starts in {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
