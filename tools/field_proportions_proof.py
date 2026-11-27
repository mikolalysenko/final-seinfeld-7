"""In-game proof for field model proportions (T145): feet on the floor, talk range.

For each map and each party member who can lead there (T087's leader
switch), boots a clone of the newest build per variant: FF7's model, the
short and tall test models (tools/field_proportions_testmodels.py) patched
in as the build would (that map's BSX only, like `fs7 model try`), a
control (the short skeleton on FF7's hip heights: no refit), and an empty
model (every polygon deleted: the background). The leader stands at the
map's entry, then walks up a little and stands again; the runs are
deterministic, so at each stop a variant's frame minus the empty run's is
its silhouette (the largest blob of changed pixels). The lowest silhouette
row is the feet: it should match FF7's with the refit and not without it. On
maps with a talk target the leader then walks up to it and presses Circle
(fs7.emu.walk.talk): the talk script must start, and the model's collision
and talk radii (RAM) must be FF7's.

    uv run python tools/field_proportions_proof.py --models out/task-T145/testmodels \\
        --out out/task-T145/proof MD1_1:CLOUD,BALLET MDS7:TIFA ELM:CLOUD@boy NVMKIN22:CLOUD

Writes report.json and a sheet per map (crops of every variant at each stop).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from fs7 import config, lzss
from fs7.emu import walk
from fs7.preview import ingame, sheets

VARIANTS = ("empty", "ff7", "short", "tall", "short-norefit")
SHOTS = 5                          # frames kept at each stop (a load a frame longer: the closest one is used)
IDS = ingame.FIELD_IDS


def patch(img: Path, name: str, glb: Path | None, map_name: str, refit: bool = True) -> list[str]:
    """The model into `img` as `fs7 model try` puts it (the try map's BSX only); without
    `refit`, the new skeleton plays FF7's hip heights (BCX only)."""
    if glb is None:
        return []
    if glb.name == "empty":
        glb = empty_model(name, img.parent)
    if refit:
        return ingame.patch_field(img, name, glb, map_name, stand_in=False)
    from fs7.disc import Disc
    from fs7.fieldmodel import Library
    from fs7.fieldmodel.importer import import_all
    from fs7.fieldmodel.psx import ModelFile
    from fs7.preview.sources import named_as
    d = Disc.open(img, writable=True)
    try:
        with named_as(glb, name) as src:
            res = import_all(Library(d), [src], party_maps=[])
        path = f"FIELD/{name}.BCX"
        orig = ModelFile.parse(lzss.decompress(d.read(path)))
        new = ModelFile.parse(res.files[path])
        new.animations = orig.animations           # FF7's stand/walk/run: the hip where FF7's is
        d.replace(path, lzss.compress(new.build()), "no-refit control")
        d.finish()
    finally:
        d.close()
    return ["control: new bone lengths, FF7's hip heights"]


def empty_model(name: str, folder: Path) -> Path:
    """A glTF of `name` with no polygons: the importer deletes them all, the game draws nothing."""
    from dataclasses import replace

    from fs7.disc import Disc
    from fs7.fieldmodel import Library, gltf, views
    path = folder / f"{name}-empty" / f"{name}.glb"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    d = Disc.open(config.base_bin(1))
    try:
        lib = Library(d)
        [v] = views(lib, name)
        meshes = [replace(x, polys=[]) for x in v.file.meshes]
        gltf.export(replace(v, file=replace(v.file, meshes=meshes)), path, lib.normals)
    finally:
        d.close()
    return path


def stop(m) -> dict:
    """SHOTS frames of the leader standing, and its model's position and radii."""
    from fs7.emu.leader import player
    p = player(m)
    md = walk.model(m, p["model"])
    frames = []
    for _ in range(SHOTS):
        m.run(1)
        frames.append(m.frame[..., :3].copy())
    return {"radius": md["radius"], "talk": md["talk"], "x": round(md["x"]), "y": round(md["y"]),
            "z": round(md["z"]), "frames": frames}


def blob(mask: np.ndarray, reach: int = 3) -> np.ndarray:
    """The largest group of set pixels, pixels within `reach` of each other joined (union-find)."""
    ys, xs = np.nonzero(mask)
    n = len(ys)
    if not n:
        return mask
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    order = np.lexsort((xs, ys))
    pts = list(zip(ys[order], xs[order]))
    index = {pt: k for k, pt in enumerate(pts)}
    for k, (y, x) in enumerate(pts):
        for dy in range(0, reach + 1):
            for dx in range(-reach, reach + 1):
                j = index.get((y + dy, x + dx))
                if j is not None and j != k:
                    a, b = find(k), find(j)
                    if a != b:
                        parent[a] = b
    roots = np.array([find(k) for k in range(n)])
    big = np.bincount(roots).argmax()
    out = np.zeros_like(mask)
    sel = roots == big
    out[np.array([p[0] for p in pts])[sel], np.array([p[1] for p in pts])[sel]] = True
    return out


def silhouette(s: dict, bg: dict) -> dict:
    """The variant's model at a stop: its frames against the empty run's (closest pair)."""
    best = None
    for a in s["frames"]:
        for b in bg["frames"]:
            d = np.abs(a.astype(int) - b.astype(int)).max(-1) > 20
            if best is None or d.sum() < best[0].sum():
                best = (d, a)
    mask = blob(best[0])
    ys, xs = np.nonzero(mask)
    if len(ys) < 10:
        return {"found": False}
    return {"found": True, "bottom": int(ys.max()), "top": int(ys.min()), "left": int(xs.min()),
            "right": int(xs.max()), "pixels": int(mask.sum()), "frame": best[1], "mask": mask}


def run_case(m, img: Path, name: str, map_name: str, talk_to: str | None) -> dict:
    from fs7.emu.leader import set_leader
    ingame.boot(m, img)
    if name != "CLOUD":
        set_leader(m, IDS[name])
    fid, (x, y, tri, d) = ingame.entry_point(map_name)
    if map_name.upper() != ingame.FIELD_MAP:
        hop, (hx, hy, ht, hd) = ingame.entry_point(ingame.FIELD_MAP)
        m.warp(hop, hx, hy, ht, hd, settle=10)
    m.warp(fid, x, y, tri, d, settle=0)
    t = m.frames
    while m.brightness() < 12 and m.frames - t < 300:
        m.run(2)
    m.run(60)
    out = {"field": m.field_id(), "stops": []}
    out["stops"].append(stop(m))
    m.run(16, "up")
    m.run(40)
    out["stops"].append(stop(m))
    if talk_to:
        try:
            r = walk.talk(m, talk_to, limit=2400)
            out["talk"] = {"started": r["script_pos"] is not None, "spot": r["spot"], "tries": r["tries"],
                           "windows": [w.get("text", "")[:60] for w in r["windows"]]}
        except Exception as e:      # noqa: BLE001 - recorded, the report says it failed
            out["talk"] = {"started": False, "error": str(e)[:300]}
        out["talk"]["frame"] = m.frame.copy()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cases", nargs="+", help="MAP:NAME[,NAME…][@talk target]")
    ap.add_argument("--models", required=True, help="folder with <NAME>-short.glb and <NAME>-tall.glb")
    ap.add_argument("--out", required=True)
    ap.add_argument("--image", help="the build to patch (default: the newest, as fs7 model try)")
    args = ap.parse_args(argv)
    from fs7.emu.boot import Machine
    src, what = ingame.find_build(args.image)
    base = ingame.local_copy(src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    folder = ingame.try_dir()
    report = {"base": f"{src} ({what})", "maps": {}}
    m = None
    try:
        for case in args.cases:
            spec, _, talk_to = case.partition("@")
            map_name, _, names = spec.partition(":")
            rows = []
            for name in names.split(","):
                for variant in VARIANTS:
                    t0 = time.time()
                    img = ingame.clone(base, folder / f"proof-{name}-{variant}.bin")
                    glb = None if variant == "ff7" else (Path("empty") if variant == "empty" else
                                                         Path(args.models) / f"{name}-{variant.split('-')[0]}.glb")
                    notes = patch(img, name, glb, map_name, refit=not variant.endswith("norefit"))
                    if m is None:
                        m = Machine(img.with_suffix(".cue"))
                    r = run_case(m, img, name, map_name, talk_to or None)
                    for p in (img, img.with_suffix(".cue")):
                        p.unlink(missing_ok=True)
                    r["notes"] = notes
                    r["seconds"] = round(time.time() - t0, 1)
                    key = f"{map_name}/{name}/{variant}"
                    if variant == "empty":
                        bg = r
                        continue
                    for k, st in enumerate(r["stops"]):
                        st.update(silhouette(st, bg["stops"][k]))
                        st["same_spot_as_empty"] = (st["x"], st["y"]) == (bg["stops"][k]["x"], bg["stops"][k]["y"])
                    rows.append((key, r))
                    print(key, " | ".join(f"feet {s.get('bottom')} head {s.get('top')} radius {s.get('radius')} "
                                          f"talk {s.get('talk')}" for s in r["stops"]),
                          f"| talked {r['talk']['started']}" if "talk" in r else "", flush=True)
            for key, r in rows:
                ff7 = next(x for k, x in rows if k.split("/")[1] == key.split("/")[1] and k.endswith("/ff7"))
                for s, s0 in zip(r["stops"], ff7["stops"]):
                    if s.get("found") and s0.get("found"):
                        s["feet_vs_ff7_px"] = s["bottom"] - s0["bottom"]
                        s["height_vs_ff7"] = round((s["bottom"] - s["top"]) / max(1, s0["bottom"] - s0["top"]), 2)
            _sheet(rows, out / f"{map_name}.png")
            for key, r in rows:
                rec = {k: v for k, v in r.items() if k != "stops"}
                rec["stops"] = [{k: v for k, v in s.items() if k not in ("frame", "frames", "mask")}
                                for s in r["stops"]]
                if "talk" in rec:
                    rec["talk"] = {k: v for k, v in rec["talk"].items() if k != "frame"}
                report["maps"][key] = rec
    finally:
        if m is not None:
            m.close()
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(f"{out}/report.json")
    return 0


def _sheet(rows, path: Path) -> None:
    """Per variant: the same window at each stop (round FF7's model), FF7's feet row in yellow,
    this variant's in cyan; then the frame after talking."""
    from PIL import ImageDraw
    tiles = []
    for key, r in rows:
        ff7 = next(x for k, x in rows if k.split("/")[1] == key.split("/")[1] and k.endswith("/ff7"))
        ims = []
        for s, s0 in zip(r["stops"], ff7["stops"]):
            if not s.get("found") or not s0.get("found"):
                ims.append(Image.new("RGB", (96 * 3, 130 * 3), (40, 0, 0)))
                continue
            cx = (s0["left"] + s0["right"]) // 2
            box = (cx - 48, s0["bottom"] - 105, cx + 48, s0["bottom"] + 25)
            crop = Image.fromarray(s["frame"].astype(np.uint8)).convert("RGB").crop(box)
            crop = sheets.scaled(crop, 3)
            dr = ImageDraw.Draw(crop)
            for row, colour in ((s0["bottom"], (255, 230, 0)), (s["bottom"], (0, 230, 255))):
                y = (row - box[1]) * 3 + 2
                dr.line([(0, y), (crop.width, y)], fill=colour, width=1)
            ims.append(crop)
        if "talk" in r and r["talk"].get("frame") is not None:
            ims.append(sheets.scaled(Image.fromarray(r["talk"]["frame"][..., :3].astype(np.uint8)).convert("RGB"),
                                     1).resize((96 * 3 * 4 // 3, 130 * 3 * 3 // 4 * 4 // 3)))
        label = key + "".join(f"  feet {s.get('bottom')} ({s.get('feet_vs_ff7_px', 0):+d} px), height "
                              f"x{s.get('height_vs_ff7', 0)}" for s in r["stops"]) + \
            (f"  talk {'ok' if r['talk']['started'] else 'FAILED'}" if "talk" in r else "")
        tiles.append(sheets.label(sheets.beside(*ims), label, 12))
    sheets.stack(*tiles, pad=4).save(path)


if __name__ == "__main__":
    sys.exit(main())
