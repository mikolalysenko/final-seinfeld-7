"""Templates from FF7's originals: what concept artists draw over and
modellers build on (docs/ART.md "Templates").

The mod gives re-cast characters new meshes and textures on FF7's skeletons
and animations, so FF7's own models are the templates. Everything here is a
render of game data, so it lives on the NAS, never in git:

    $FS7_WORK/templates/<key>/            key = <kind>-<NAME>
      index.json                what is in the folder (schema below), for the review board

    field-CLOUD/  battle-CLOUD/  battle-ENEMY022/  summon-SIVA/
      turnaround.png            front, three-quarter, side, back: orthographic, one scale, with
                                proportion guides (head heights or eighths, floor, bounding boxes,
                                joint markers with bone numbers)
      turnaround-model.png      the views alone on transparency (to draw over)
      turnaround-guides.png     the guides alone on transparency
      keyposes.png (-2, -3 …)   key poses of every animation, in place, one scale
      uv-<id>.png               each texture page: UV wireframe by bone, its palette, size/bpp limits
      uv-<id>-texture.png       the page itself (battle: indexed with its palette row; paint on this)
      colours.png               the vertex colours the model's untextured polygons use
      starter.glb               Blender starter: FF7's skeleton, animations and mesh, plus the mesh
                                again as `ref_*` nodes (a reference layer the importers skip)
      thumb.png
    portrait-CLOUD/   portrait.png (8x: pixel grid, safe area, palette), original.png, guides.png
    naming-NAMEMENU/  one sheet per naming-screen copy (<SLOT>.png), sheet.png
    movie-EARITHDD/   shotNN.png (each shot's first frame at 2x with layout guides and the subtitle
                      band where FF7 letters one), guides.png (native size, transparent), sheet.png

index.json: {schema, version, key, kind, name, title, source, generated (= made), seconds,
thumb, preview, facts: {...}, sheets: [{id, file, title, role, size: [w, h], layers?: {name: file},
shot?, frame?}], images: [{file, label, role}] (the sheets again, as the review board names them),
files: [{id, file, title, label, role}]}; paths relative to the folder.

Python API (the review board, T093). Keys are case-insensitive; summon-shiva
means the summon's first creature file (summon-SIVA); shot-EARITHDD-03 is one
shot of movie-EARITHDD (its folder, the movie's index cut to that shot):

    from fs7 import templates
    templates.keys_for(asset)           # review.Asset -> ["battle-CLOUD"]
    templates.folder("battle-CLOUD")    # Path
    templates.index("battle-CLOUD")     # dict, or None if not generated yet
    templates.generate("battle-CLOUD")  # (re)make one; returns its index
    templates.check_animation("battle", "CLOUD", mod=snapshot_dir)   # {status ok|warn|fail|none, summary,
                                        #  items, overlay (PIL image), report}, cached by glTF content
    templates.check("battle", "CLOUD", gltf)          # animation template check (fs7.preview.animcheck), as JSON
    templates.cached_check("battle", "CLOUD", gltf)   # the same, cached by the glTF's content

CLI: `fs7 template NAME …` (a key, a model or slot name, a review subject or
asset id: CLOUD, jerry, battle-ENEMY022, shiva, EARITHDD) and `fs7 template
--all-in-scope` (everything on the review board; prints timings).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import config

VERSION = 2
KINDS = ("field", "battle", "summon", "portrait", "naming", "movie")
KEY = (1, 2, 3)                     # background key: the rasteriser never writes this colour
PAPER = (236, 236, 232)
INK = (40, 44, 52)
GUIDE = (40, 110, 220)
HEADS = (220, 60, 60)
JOINT = (255, 140, 0)
BOX = (120, 120, 130)
NAMING_SLOTS = ("CLOUD", "BARRE", "TIFA", "EARITH", "RED", "YUFI", "KETC", "BINS", "CIDO", "CHOCO")
FIELD_OWN = ("stand", "walk", "run")          # a party BCX's own animations (docs/ART.md)


def root() -> Path:
    return config.WORK / "templates"


SHOT = re.compile(r"shot-(.+)-(\d+)", re.I)     # shot-EARITHDD-03: one shot of movie-EARITHDD


def canonical(key_: str) -> str:
    """battle-cloud -> battle-CLOUD; summon-shiva (a summon) -> summon-SIVA (its first
    creature file); shot-earithdd-3 -> shot-EARITHDD-03."""
    m = SHOT.fullmatch(key_)
    if m:
        return f"shot-{m.group(1).upper()}-{int(m.group(2)):02d}"
    kind, name = parse_key(key_)
    if kind == "summon":
        try:
            name = summon_file(name).split(".")[0]
        except KeyError:
            from .summons import MODEL_AT, find
            try:
                files = [f for f in find(name.lower()).files if f in MODEL_AT]
                name = files[0].split(".")[0] if files else name
            except KeyError:
                pass
    return key(kind, name)


def folder(key_: str) -> Path:
    """The template folder; a shot key's folder is its movie's."""
    m = SHOT.fullmatch(key_)
    if m:
        return root() / f"movie-{m.group(1).upper()}"
    return root() / canonical(key_)


def parse_key(key: str) -> tuple[str, str]:
    m = re.fullmatch(r"(field|battle|summon|portrait|naming|movie)-(.+)", key, re.I)
    if not m:
        raise KeyError(f"{key}: a template key is <kind>-<NAME> ({', '.join(KINDS)})")
    return m.group(1).lower(), m.group(2).upper()


def key(kind: str, name: str) -> str:
    return f"{kind}-{name.upper()}"


def index(key_: str) -> dict | None:
    """index.json of a template (None = not generated yet). A shot key
    (shot-EARITHDD-03) gives the movie's index cut down to that shot, with
    paths relative to folder(key) (the movie's folder)."""
    try:
        doc = json.loads((folder(key_) / "index.json").read_text())
    except (OSError, ValueError, KeyError):
        return None
    m = SHOT.fullmatch(key_)
    if not m:
        return doc
    n = int(m.group(2))
    sheets_ = [s for s in doc.get("sheets", []) if s.get("shot") == n]
    if not sheets_:
        return None
    doc.update(key=canonical(key_), kind="shot", name=f"{m.group(1).upper()}-{n:02d}", sheets=sheets_,
               images=[_image(s) for s in sheets_], preview=sheets_[0]["file"], thumb=sheets_[0]["file"],
               title=f"{doc.get('title', '')}: shot {n}")
    return doc


def _image(sheet: dict) -> dict:
    return {"file": sheet["file"], "label": sheet.get("title", sheet["id"]), "role": sheet.get("role", "")}


def keys_for(asset) -> list[str]:
    """Template keys of a review.Asset (a shot maps to its movie's key)."""
    v = asset.view or {}
    if asset.kind == "field-model":
        return [key("field", v["model"]["name"])]
    if asset.kind == "battle-model":
        return [key("battle", v["model"]["name"])]
    if asset.kind == "summon":
        return [key("summon", f) for f in (v.get("model") or {}).get("files", [])]
    if asset.kind == "portrait":
        return [key("portrait", asset.id.split("/", 1)[1])]
    if asset.id == "portrait/naming":
        return ["naming-NAMEMENU"]
    if asset.kind == "movie":
        return [key("movie", v["movie"]["name"])]
    if asset.kind == "shot":
        return [key("movie", v["shot"]["movie"])]
    return []


def in_scope() -> list[str]:
    """Every template key on the review board, in board order, once."""
    from .review import inventory
    out: list[str] = []
    for a in inventory():
        for k in keys_for(a):
            if k not in out:
                out.append(k)
    return out


def resolve(spec: str) -> list[str]:
    """A key, a model/slot/movie name, a review subject (jerry), an asset id
    or glob (jerry/battle/*), or a summon (shiva) -> template keys."""
    import fnmatch
    try:
        return [canonical(spec)]
    except KeyError:
        pass
    from .review import inventory
    s = spec.strip()
    out: list[str] = []
    for a in inventory():
        ks = keys_for(a)
        hit = (a.subject.lower() == s.lower() or a.id.lower() == s.lower() or fnmatch.fnmatch(a.id, s)
               or a.subject.lower() == f"summon/{s.lower()}" or any(parse_key(k)[1] == s.upper() for k in ks))
        for k in ks if hit else []:
            if k not in out:
                out.append(k)
    from .review import PEOPLE
    for w in PEOPLE:                     # a cast member's portraits belong to them too
        if w.key == s.lower():
            out += [key("portrait", p) for p in w.portraits if key("portrait", p) not in out]
    return out


# -- loading the originals --------------------------------------------------------------

@dataclass
class Original:
    kind: str
    name: str
    model: object               # PreviewModel
    raw: object                 # battlemodel.BattleModel or fieldmodel View
    file: str                   # where it lives on the disc
    lib: object = None          # field: the Library


def summon_file(name: str) -> str:
    from .summons import MODEL_AT
    name = name.upper()
    if name in MODEL_AT:
        return name
    for f in MODEL_AT:
        if f.split(".")[0] == name:
            return f
    raise KeyError(f"{name}: no summon creature file of that name (MAGIC/SIVA.BIN -> summon-SIVA)")


def load_original(kind: str, name: str, disc: int = 1) -> Original:
    from . import battlemodel as bm
    from .preview.model import from_battle, from_field
    from .preview.sources import _DISCS, _field_view
    d = _DISCS.get(None, disc)
    src = f"base disc {disc}"
    if kind == "field":
        from .fieldmodel import Library
        lib = Library(d)
        v = _field_view(lib, name, "own")
        return Original(kind, v.name, from_field(v, lib.normals, f"{v.name} ({src})"), v, v.source, lib)
    if kind == "battle":
        model = bm.load(d, name)
        return Original(kind, model.name, from_battle(model, f"{model.name} ({src})", 0), model, bm.resolve(d, name))
    if kind == "summon":
        from . import lzss, summons
        f = summon_file(name)
        data = d.read(f"MAGIC/{f}")
        blob = lzss.decompress(data) if f.endswith(".LZS") else data
        model = summons.load_model(summons.model_slot(f, blob), blob)
        return Original(kind, f.split(".")[0], from_battle(model, f"MAGIC/{f} ({src})", None, "summon"), model,
                        f"MAGIC/{f}")
    raise KeyError(f"{kind}: not a model kind")


# cast models whose bodies are not people (head-height guides make no sense): Red XIII, Vincent's
# beast forms, Jenova's forms, Dark Nation, Bizarro Sephiroth's parts, Safer, Hojo's later forms
NOT_HUMANOID = {"RED", "RED13", "GALL", "DEATHGIG", "HELLMASK", "CHAOS", "ENEMY069", "ENEMY095", "ENEMY196",
                "ENEMY234", "ENEMY324", "ENEMY325", "ENEMY326", "ENEMY327", "ENEMY328", "ENEMY329", "ENEMY330",
                "ENEMY331", "ENEMY307", "ENEMY308", "ENEMY309"}


def _humanoid(kind: str, name: str) -> bool:
    if name.upper() in NOT_HUMANOID:
        return False
    if kind == "field":
        return True
    if kind != "battle":
        return False
    from .review import BOSSES, CAST, PARTY
    people = {b.model for w in PARTY + CAST for b in w.battle} | {c for w in PARTY + CAST for b in w.battle
                                                                  for c in b.copies}
    monsters = {b.model for w in BOSSES for b in w.battle}
    return name in people or (name not in monsters and not name.startswith("ENEMY"))


# -- drawing helpers ---------------------------------------------------------------------

def _font(size: int = 12):
    from .preview.sheets import font
    return font(size)


def _keyed(img: Image.Image) -> Image.Image:
    """A render on the KEY background -> RGBA with that background transparent."""
    a = np.asarray(img.convert("RGB"))
    alpha = np.where((a == KEY).all(-1), 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([a, alpha]), "RGBA")


def _over(base: Image.Image, layer: Image.Image) -> Image.Image:
    out = base.convert("RGBA")
    out.alpha_composite(layer)
    return out.convert("RGB")


def _dashed(d: ImageDraw.ImageDraw, box, fill, dash: int = 6) -> None:
    x0, y0, x1, y1 = box
    for a, b, horiz in (((x0, y0), (x1, y0), True), ((x0, y1), (x1, y1), True), ((x0, y0), (x0, y1), False),
                        ((x1, y0), (x1, y1), False)):
        length = (b[0] - a[0]) if horiz else (b[1] - a[1])
        for s in range(0, int(length) + 1, dash * 2):
            e = min(length, s + dash)
            if horiz:
                d.line([(a[0] + s, a[1]), (a[0] + e, a[1])], fill=fill)
            else:
                d.line([(a[0], a[1] + s), (a[0], a[1] + e)], fill=fill)


def _label_strip(width: int, text: str, size: int = 14, color=INK, bg=PAPER) -> Image.Image:
    img = Image.new("RGB", (width, size + 10), bg)
    ImageDraw.Draw(img).text((8, 4), text, fill=color, font=_font(size))
    return img


def _stack(*imgs: Image.Image, bg=PAPER, pad: int = 0) -> Image.Image:
    w = max(i.width for i in imgs)
    h = sum(i.height for i in imgs) + pad * (len(imgs) - 1)
    out = Image.new(imgs[0].mode if imgs[0].mode == "RGBA" else "RGB", (w, h),
                    (0, 0, 0, 0) if imgs[0].mode == "RGBA" else bg)
    y = 0
    for i in imgs:
        out.paste(i, (0, y))
        y += i.height + pad
    return out


def _beside(*imgs: Image.Image, bg=PAPER, pad: int = 0) -> Image.Image:
    w = sum(i.width for i in imgs) + pad * (len(imgs) - 1)
    h = max(i.height for i in imgs)
    out = Image.new(imgs[0].mode if imgs[0].mode == "RGBA" else "RGB", (w, h),
                    (0, 0, 0, 0) if imgs[0].mode == "RGBA" else bg)
    x = 0
    for i in imgs:
        out.paste(i, (x, 0))
        x += i.width + pad
    return out


# -- model templates -------------------------------------------------------------------------

VIEWS = (("front", 0.0), ("three-quarter", 45.0), ("side", 90.0), ("back", 180.0))
PANEL_H = 640


def proportions(m, humanoid: bool) -> dict:
    """Rest-pose measurements (PS1 units, y down): mesh top/bottom, the head
    (the bone carrying the topmost vertex) and how many head heights tall."""
    from .preview.render import posed
    mats = m.poses(None)[0]
    pts = posed(m, mats)
    body = np.ones(len(m.tris), bool) if m.weapon_bone is None else m.tris.bone != m.weapon_bone
    p = pts[body].reshape(-1, 3) if body.any() else pts.reshape(-1, 3)
    top, bottom = float(p[:, 1].min()), float(p[:, 1].max())
    out = {"top": top, "bottom": bottom, "height": bottom - top, "floor": 0.0,
           "metres": round((bottom - top) / 512, 2)}
    if humanoid and len(p):
        tri = int(np.argmin(pts[:, :, 1].min(1) + np.where(body, 0, 1e9)))
        hb = int(m.tris.bone[tri])
        hp = pts[m.tris.bone == hb].reshape(-1, 3)
        head = float(hp[:, 1].max() - hp[:, 1].min())
        heads = (bottom - top) / head if head > 1 else 0
        if 1.8 <= heads <= 9:
            out.update(head_bone=hb, head=head, heads=round(heads, 2))
    return out


def _panel_layout(m) -> tuple[float, float, float, int]:
    """(scale px/unit, centre x, centre z, panel width) shared by all views."""
    from .preview.render import posed
    p = posed(m, m.poses(None)[0]).reshape(-1, 3)
    cx, cz = (p[:, 0].min() + p[:, 0].max()) / 2, (p[:, 2].min() + p[:, 2].max()) / 2
    r = float(np.hypot(p[:, 0] - cx, p[:, 2] - cz).max()) if len(p) else 1.0
    h = max(float(p[:, 1].max() - p[:, 1].min()), 1.0) if len(p) else 1.0
    scale = (PANEL_H - 120) / max(h, r * 1.2)
    width = int(max(300, min(900, 2 * r * scale + 100)))
    return scale, float(cx), float(cz), width


def turnaround(m, rig, props: dict) -> tuple[Image.Image, Image.Image, Image.Image, list[dict]]:
    """(composite, model layer, guides layer, per-view boxes)."""
    from .preview.raster import ortho
    from .preview.render import draw, posed
    scale, cx, cz, w = _panel_layout(m)
    mats = m.poses(None)[0]
    pts = posed(m, mats).reshape(-1, 3)
    cy = (props["top"] + props["bottom"]) / 2
    models, guides, boxes = [], [], []
    f = _font(12)
    for label, yaw in VIEWS:
        cam = ortho((cx, cy, cz), m.front + yaw, scale, (w, PANEL_H), centre=(w / 2, PANEL_H / 2 + 14))
        img = draw(m, mats, cam, floor=False, dither=False, background=KEY)
        models.append(_keyed(img))
        g = Image.new("RGBA", (w, PANEL_H), (0, 0, 0, 0))
        d = ImageDraw.Draw(g)
        scr = cam.project(pts)
        x0, y0 = scr[:, :2].min(0)
        x1, y1 = scr[:, :2].max(0)
        _dashed(d, (x0, y0, x1, y1), BOX + (255,))
        bw, bh = (x1 - x0) / scale, (y1 - y0) / scale
        d.text((x0, y1 + 4), f"{bw:.0f} x {bh:.0f} units ({bw / 512:.2f} x {bh / 512:.2f} m)", fill=BOX + (255,),
               font=f)
        boxes.append({"view": label, "box": [round(float(v), 1) for v in (x0, y0, x1, y1)],
                      "units": [round(float(bw), 1), round(float(bh), 1)]})
        # floor and centre line
        fy = float(cam.project(np.array([[cx, 0.0, cz]]))[0, 1])
        if -10 <= fy <= PANEL_H + 10:
            d.line([(0, fy), (w, fy)], fill=GUIDE + (255,), width=2)
            d.text((w - 70, fy + 3), "floor y=0", fill=GUIDE + (255,), font=f)
        ox = float(cam.project(np.array([[0.0, cy, 0.0]]))[0, 0])
        d.line([(ox, 30), (ox, PANEL_H - 6)], fill=GUIDE + (110,), width=1)
        # head heights or eighths, from the top of the mesh down
        top = float(cam.project(np.array([[cx, props["top"], cz]]))[0, 1])
        bottom = float(cam.project(np.array([[cx, props["bottom"], cz]]))[0, 1])
        step, n, unit = (props["head"] * scale, int(math.ceil(props["heads"])), "head") if "heads" in props \
            else ((bottom - top) / 8, 8, "eighth")
        for k in range(n + 1):
            y = top + k * step
            text = str(k) if unit == "head" else f"{k}/8"
            if y > bottom + 2 and k:
                y, text = bottom, f"{props['heads']:.1f}"
            d.line([(4, y), (w - 4, y)], fill=HEADS + (150 if k else 255,), width=1)
            d.text((6, y + 2), text, fill=HEADS + (255,), font=f)
            if y >= bottom - 0.5:
                break
        # joints (rest pose) and bones
        jp = cam.project(rig.rest)[:, :2]
        idx = {b: i for i, b in enumerate(rig.bones)}
        for i, p in enumerate(rig.parents):
            if p in idx:
                d.line([tuple(jp[idx[p]]), tuple(jp[i])], fill=JOINT + (170,), width=1)
        for i, (x, y) in enumerate(jp):
            d.ellipse([x - 3, y - 3, x + 3, y + 3], outline=JOINT + (255,), fill=(255, 255, 255, 200))
            if label in ("front", "side"):
                d.text((x + 4, y - 6), str(rig.bones[i]), fill=JOINT + (255,), font=_font(10))
        d.text((8, 8), label, fill=INK + (255,), font=_font(16))
        guides.append(g)
    model_layer = _beside(*models, pad=8)
    guide_layer = _beside(*guides, pad=8)
    bg = Image.new("RGB", model_layer.size, PAPER)
    comp = _over(_over(bg, model_layer), guide_layer)
    if "heads" in props:
        head = (f"{props['heads']:.1f} heads tall (head = bone{props['head_bone']:02d}, {props['head']:.0f} units; "
                f"target: field ~3, battle ~6, docs/ART_PLAN.md CA-01)")
    else:
        head = "guides in eighths of the height (no head to measure)"
    pose = "rest pose (frame 0 of the first animation)" if m.anims else \
        "no animations in the file: every part sits unposed at the origin"
    title = (f"{m.kind} {m.name}: {props['height']:.0f} units tall ({props['metres']:.2f} m at 512 units/m), "
             f"{head}; {pose}, orthographic, one scale ({scale:.3f} px/unit); orange: joints (bone numbers)")
    comp = _stack(_label_strip(comp.width, title, 13), comp)
    return comp, model_layer, guide_layer, boxes


def key_frames(pos: np.ndarray, k: int = 6) -> list[int]:
    """Up to k frames that differ most (farthest-point sampling on the pose,
    root removed, at least frames/2k apart), always frame 0, in time order."""
    f = len(pos)
    if f <= k:
        return list(range(f))
    x = (pos - pos[:, :1]).reshape(f, -1)
    gap = max(1, f // (2 * k))
    pick = [0]
    dist = np.linalg.norm(x - x[0], axis=1)
    near = np.zeros(f, bool)
    while len(pick) < k:
        near[max(0, pick[-1] - gap + 1):pick[-1] + gap] = True
        cand = np.where(near, -1.0, dist)
        j = int(np.argmax(cand))
        if cand[j] <= 1e-6:
            break
        pick.append(j)
        dist = np.minimum(dist, np.linalg.norm(x - x[j], axis=1))
    return sorted(pick)


def anim_role(kind: str, raw_name: str, i: int, own: int, model: str = "") -> str:
    """What animation i plays in game: a party BCX's stand/walk/run; for a
    battle model the role of its slot (raw_name animNN = slot NN) seen in the
    emulator (fs7.battleanims, docs/FORMATS.md "Battle animation roles"),
    else idle for slot 0 (every battle model idles on slot 0)."""
    if kind == "field" and own == 3 and i < 3:
        return FIELD_OWN[i]
    if kind == "battle" and re.fullmatch(r"anim\d+", raw_name):
        from . import battleanims
        slot = int(raw_name[4:])
        found = battleanims.role(model, slot) if model else ""
        return found or ("idle" if slot == 0 else "")
    return ""


CELL = (150, 190)
ROWS_PER_PAGE = 12


def keypose_pages(m, rig, props: dict) -> tuple[list[Image.Image], list[dict]]:
    from .preview.raster import ortho
    from .preview.render import draw
    rows, info = [], []
    height = max(props["height"], 1.0)
    scale = CELL[1] * 0.64 / height
    f = _font(11)
    for i, a in enumerate(m.anims):
        pos = np.asarray(rig.positions(i), float)
        keys = key_frames(pos)
        poses = m.poses(i)
        r = rig.bones.index(rig.root) if rig.root in rig.bones else 0
        travel = float(np.linalg.norm(pos[:, r, [0, 2]] - pos[0, r, [0, 2]], axis=1).max()) / rig.height
        cells = []
        for fr in keys:
            rx, rz = pos[fr, r, 0], pos[fr, r, 2]
            cam = ortho((rx, 0.0, rz), m.front + 30.0, scale, CELL, centre=(CELL[0] / 2, CELL[1] * 0.88))
            img = draw(m, poses[fr], cam, floor=False, dither=False, background=(250, 250, 248))
            d = ImageDraw.Draw(img)
            d.line([(0, CELL[1] * 0.88), (CELL[0], CELL[1] * 0.88)], fill=GUIDE, width=1)
            d.text((4, 3), f"f{fr}", fill=INK, font=f)
            cells.append(img)
        role = anim_role(m.kind, a.name, i, len(m.anims), m.name)
        text = (f"{i}: {a.name}{f' ({role})' if role else ''}, {a.frames} frames, {a.frames / a.fps:.1f} s; "
                f"key frames {', '.join(map(str, keys))}" + (f"; root travels {travel:.1f} H" if travel > 0.05 else ""))
        row = _stack(_label_strip(max(len(cells), 6) * (CELL[0] + 2), text, 12), _beside(*cells, pad=2))
        rows.append(row)
        info.append({"index": i, "name": a.name, "role": role, "frames": a.frames, "seconds": round(a.frames / a.fps, 2),
                     "keys": keys, "root_travel": round(travel, 3)})
    pages = []
    for k in range(0, len(rows), ROWS_PER_PAGE):
        pages.append(_stack(*rows[k:k + ROWS_PER_PAGE], pad=6))
    return pages, info


@dataclass
class Page:
    id: str
    image: np.ndarray              # RGBA (h, w, 4) as the renderer uses it
    bpp: int
    palette: list[tuple[int, int, int, int]]
    rows: int                      # palette rows sharing these pixels (battle)
    note: str
    indexed: Image.Image | None    # battle: the page as an indexed PNG with its palette row


def texture_pages(o: Original) -> list[Page]:
    """One Page per texture the PreviewModel uses (same order as model.textures)."""
    from .tim import to_rgba
    m = o.model
    pages = []
    if o.kind in ("battle", "summon"):
        tex = o.raw.texture()
        for k, arr in enumerate(m.textures):
            row = 0
            if tex is not None:
                for r in range(max(1, tex[0].clut_h)):
                    if np.array_equal(arr, np.asarray(tex[0].to_image(r).convert("RGBA"), np.uint8)):
                        row = r
                        break
            t = tex[0] if tex else None
            pal = [to_rgba(c) for c in t.palette(row)] if t is not None and t.bpp in (4, 8) else []
            note = (f"palette row {row} of {t.clut_h}; every row shares these pixels (rows recolour them)"
                    if t is not None else "")
            pages.append(Page(f"pal{row}", arr, t.bpp if t else 16, pal, t.clut_h if t else 1, note,
                              t.to_image(row) if t is not None and t.bpp in (4, 8) else None))
        return pages
    from .fieldmodel.scene import flag_fields
    tms = o.raw.texmaps
    for k, arr in enumerate(m.textures):
        flag = next((fl for fl, tm in tms.items() if tm.image is not None
                     and np.array_equal(arr, np.asarray(tm.image.convert("RGBA"), np.uint8))), None)
        ff = flag_fields(flag) if flag is not None else {"bpp": 4, "type": 2}
        what = {0: "eyes (FIELD.TDB)", 1: "mouth (FIELD.TDB)"}.get(ff["type"], "texture (the BSX's VRAM upload)")
        cols = sorted({tuple(int(v) for v in c) for c in arr.reshape(-1, 4)})
        pages.append(Page(f"tex{k}", arr, ff["bpp"], cols, 1, what, None))
    return pages


BONE_COLOURS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 200, 200),
                (240, 50, 230), (160, 160, 20), (0, 128, 128), (170, 110, 40), (128, 0, 0), (0, 0, 128),
                (128, 128, 0), (90, 90, 90)]


def uv_sheet(m, k: int, page: Page) -> tuple[Image.Image, Image.Image, dict]:
    """(composite, wire layer at the same scale, facts) for texture k."""
    h, w = page.image.shape[:2]
    s = int(max(2, min(8, math.ceil(768 / max(w, h, 1)))))
    sel = np.nonzero(m.tris.tex == k)[0]
    check = ((np.indices((h * s, w * s)) // 8).sum(0) % 2)[..., None]
    bg = np.where(check, 205, 235).astype(np.uint8).repeat(3, -1)
    tex = np.asarray(Image.fromarray(page.image, "RGBA").resize((w * s, h * s), Image.NEAREST))
    a = tex[..., 3:4] / 255.0
    img = Image.fromarray((tex[..., :3] * a + bg * (1 - a)).astype(np.uint8))
    wire = Image.new("RGBA", (w * s, h * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(wire)
    # a quad's two triangles share their diagonal: skip edges seen twice within a polygon
    edges: dict[tuple, int] = {}
    for t in sel:
        for e in ((0, 1), (1, 2), (2, 0)):
            a_, b_ = m.tris.vid[t, e[0]], m.tris.vid[t, e[1]]
            kk = (int(m.tris.poly[t]), min(a_, b_), max(a_, b_))
            edges[kk] = edges.get(kk, 0) + 1
    outside = 0
    bones_used = sorted({int(m.tris.bone[t]) for t in sel})
    for t in sel:
        uv = m.tris.uv[t] * s
        if (m.tris.uv[t] < 0).any() or (m.tris.uv[t][:, 0] > w).any() or (m.tris.uv[t][:, 1] > h).any():
            outside += 1
        col = BONE_COLOURS[int(m.tris.bone[t]) % len(BONE_COLOURS)] + (255,)
        for e in ((0, 1), (1, 2), (2, 0)):
            a_, b_ = m.tris.vid[t, e[0]], m.tris.vid[t, e[1]]
            if edges[(int(m.tris.poly[t]), min(a_, b_), max(a_, b_))] > 1:
                continue
            d.line([tuple(uv[e[0]]), tuple(uv[e[1]])], fill=col, width=1)
    comp = _over(img, wire)
    # palette, limits, legend
    sw = 22
    ncol = len(page.palette)
    per = 16
    pal = Image.new("RGB", (max(comp.width, per * (sw + 2) + 8), 8 + ((ncol + per - 1) // per) * (sw + 14) + 4), PAPER)
    pd = ImageDraw.Draw(pal)
    f = _font(10)
    for i, c in enumerate(page.palette):
        x, y = 8 + (i % per) * (sw + 2), 6 + (i // per) * (sw + 14)
        pd.rectangle([x, y, x + sw, y + sw], fill=tuple(c[:3]), outline=INK)
        if c[3] == 0:
            pd.line([(x, y), (x + sw, y + sw)], fill=(220, 0, 0), width=2)
        pd.text((x + 2, y + sw + 1), str(i), fill=INK, font=f)
    limit = {4: 16, 8: 256}.get(page.bpp)
    used = len({tuple(c) for c in page.image.reshape(-1, 4)})
    lines = [f"texture {page.id}: {w} x {h} px, {page.bpp} bpp"
             + (f": at most {limit} colours per palette" if limit else "") + (f"; {page.note}" if page.note else ""),
             f"uses {used} colours; 5 bits per channel (32 levels); a pixel is opaque or fully transparent "
             f"(colour 0x0000, crossed out above); keep the size: the import keeps {w} x {h}",
             f"wireframe: {len(sel)} triangles on bones " + ", ".join(f"{b:02d}" for b in bones_used)
             + (f" (bone {m.weapon_bone:02d} = the weapon)" if m.weapon_bone in bones_used else "")
             + (f"; {outside} reach outside the page" if outside else ""),
             f"drawn at {s}x; uv-{page.id}-texture.png is the page at 1x"
             + (" (indexed with this palette: paint with it and keep the indices)" if page.indexed is not None else "")]
    text = Image.new("RGB", (pal.width, 16 * len(lines) + 8), PAPER)
    td = ImageDraw.Draw(text)
    for i, ln in enumerate(lines):
        td.text((8, 4 + 16 * i), ln, fill=INK, font=_font(12))
    legend = Image.new("RGB", (pal.width, 22), PAPER)
    ld = ImageDraw.Draw(legend)
    x = 8
    for b in bones_used:
        ld.rectangle([x, 6, x + 10, 16], fill=BONE_COLOURS[b % len(BONE_COLOURS)])
        ld.text((x + 13, 5), f"bone{b:02d}", fill=INK, font=f)
        x += 62
        if x > legend.width - 60:
            break
    sheet = _stack(_label_strip(pal.width, f"{m.kind} {m.name}: texture {page.id}", 14), comp, legend, pal, text)
    facts = {"id": page.id, "size": [w, h], "bpp": page.bpp, "max_colours": limit, "colours": used,
             "palette": ["#%02x%02x%02x%02x" % tuple(c) for c in page.palette], "palette_rows": page.rows,
             "triangles": len(sel), "bones": bones_used, "outside": outside, "scale": s, "what": page.note}
    return sheet, wire, facts


def colour_sheet(m) -> tuple[Image.Image | None, list[str]]:
    """The vertex colours of untextured polygons, most used first."""
    sel = m.tris.tex == -1
    if not sel.any():
        return None, []
    cols, counts = np.unique(m.tris.rgb[sel].reshape(-1, 3), axis=0, return_counts=True)
    order = np.argsort(-counts)[:64]
    sw = 26
    per = 16
    img = Image.new("RGB", (8 + per * (sw + 30), 8 + ((len(order) + per - 1) // per) * (sw + 16)), PAPER)
    d = ImageDraw.Draw(img)
    out = []
    for i, j in enumerate(order):
        c = tuple(int(v) for v in cols[j])
        x, y = 8 + (i % per) * (sw + 30), 6 + (i // per) * (sw + 16)
        d.rectangle([x, y, x + sw, y + sw], fill=c, outline=INK)
        hx = "#%02x%02x%02x" % c
        d.text((x, y + sw + 2), hx, fill=INK, font=_font(9))
        out.append(hx)
    head = _label_strip(img.width, f"{m.kind} {m.name}: vertex colours of untextured polygons (gouraud), "
                                   f"{len(cols)} distinct, most used first", 13)
    return _stack(head, img), out


# -- the Blender starter -----------------------------------------------------------------------

def _read_glb(path: Path) -> tuple[dict, bytes]:
    import struct
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20 + n])
    o = 20 + n
    blob = b""
    if o + 8 <= len(raw):
        bl = struct.unpack_from("<I", raw, o)[0]
        blob = raw[o + 8:o + 8 + bl]
    return doc, blob


def _write_glb(path: Path, doc: dict, blob: bytes) -> None:
    import struct
    blob = bytes(blob) + b"\0" * (-len(blob) % 4)
    doc["buffers"] = [{"byteLength": len(blob)}]
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(blob))
                     + struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


REF_NOTE = ("ref_* nodes are FF7's original mesh, a reference layer: fs7's importers skip them. Hide them or move "
            "them to their own collection; edit or replace the boneNN/partNN meshes, keep the bone nodes and the "
            "animations (docs/ART.md, Templates)")


def add_reference_layer(doc: dict) -> int:
    """Duplicate every mesh node as ref_<name> (own mesh entry, same
    accessors and materials, same parent/skin). Returns how many."""
    nodes = doc.get("nodes", [])
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    scene = doc["scenes"][doc.get("scene", 0)]
    added = 0
    for n in list(range(len(nodes))):
        node = nodes[n]
        if "mesh" not in node or str(node.get("name", "")).startswith("ref_"):
            continue
        mesh = json.loads(json.dumps(doc["meshes"][node["mesh"]]))
        base = re.sub(r"_mesh$", "", node.get("name") or mesh.get("name") or f"mesh{n}")
        mesh["name"] = f"ref_{base}"
        doc["meshes"].append(mesh)
        new = {"name": f"ref_{base}", "mesh": len(doc["meshes"]) - 1, "extras": {"fs7_reference": True}}
        for k in ("skin", "translation", "rotation", "scale", "matrix"):
            if k in node:
                new[k] = node[k]
        nodes.append(new)
        i = len(nodes) - 1
        if n in parent:
            nodes[parent[n]].setdefault("children", []).append(i)
        else:
            scene["nodes"].append(i)
        added += 1
    ex = doc.setdefault("extras", {})
    ex["fs7_template"] = {"reference": REF_NOTE, "version": VERSION}
    return added


def blender_starter(o: Original, out: Path) -> dict:
    import tempfile
    with tempfile.TemporaryDirectory(prefix="fs7-template-") as tmp:
        tmp = Path(tmp)
        if o.kind == "field":
            from .fieldmodel.gltf import export
            path = tmp / f"{o.name}.glb"
            export(o.raw, path, o.lib.normals)
        else:
            from .battlemodel import export
            path = export(o.raw, tmp, weapon=0 if o.kind == "battle" else None, glb=True)
        doc, blob = _read_glb(path)
    refs = add_reference_layer(doc)
    dest = out / "starter.glb"
    _write_glb(dest, doc, blob)
    return {"file": dest.name, "bytes": dest.stat().st_size, "reference_nodes": refs,
            "animations": len(doc.get("animations", []))}


# -- one model -------------------------------------------------------------------------------

def make_model(kind: str, name: str, out: Path, disc: int = 1) -> dict:
    from .preview import sheets
    from .preview.animcheck import rig_from_model
    from .preview.render import render_frame
    t0 = time.time()
    o = load_original(kind, name, disc)
    m = o.model
    rig = rig_from_model(m)
    props = proportions(m, _humanoid(kind, o.name))
    out.mkdir(parents=True, exist_ok=True)
    sheets_ = []
    comp, layer, guides, boxes = turnaround(m, rig, props)
    comp.save(out / "turnaround.png")
    layer.save(out / "turnaround-model.png")
    guides.save(out / "turnaround-guides.png")
    sheets_.append({"id": "turnaround", "file": "turnaround.png", "role": "turnaround", "size": list(comp.size),
                    "title": "turnaround: front, three-quarter, side, back (orthographic, proportion guides)",
                    "layers": {"model": "turnaround-model.png", "guides": "turnaround-guides.png"}})
    pages, anims = keypose_pages(m, rig, props)
    for k, pg in enumerate(pages):
        f = "keyposes.png" if k == 0 else f"keyposes-{k + 1}.png"
        pg.save(out / f)
        sheets_.append({"id": "keyposes" if k == 0 else f"keyposes-{k + 1}", "file": f, "role": "keyposes",
                        "size": list(pg.size), "title": f"key poses, animations {k * ROWS_PER_PAGE}-"
                        f"{min(len(anims), (k + 1) * ROWS_PER_PAGE) - 1}"})
    textures = []
    for k, page in enumerate(texture_pages(o)):
        sheet, wire, facts = uv_sheet(m, k, page)
        sheet.save(out / f"uv-{page.id}.png")
        wire.save(out / f"uv-{page.id}-wire.png")
        (page.indexed if page.indexed is not None else Image.fromarray(page.image, "RGBA")).save(
            out / f"uv-{page.id}-texture.png")
        textures.append(facts)
        sheets_.append({"id": f"uv-{page.id}", "file": f"uv-{page.id}.png", "role": "uv", "size": list(sheet.size),
                        "title": f"texture {page.id}: UV wireframe, palette, limits",
                        "layers": {"texture": f"uv-{page.id}-texture.png", "wire": f"uv-{page.id}-wire.png"}})
    csheet, colours = colour_sheet(m)
    if csheet is not None:
        csheet.save(out / "colours.png")
        sheets_.append({"id": "colours", "file": "colours.png", "role": "colours", "size": list(csheet.size),
                        "title": "vertex colours of the untextured polygons"})
    starter = blender_starter(o, out)
    thumb = sheets.thumbs([render_frame(m, None, 0, yaw=30)], (160, 120))[0]
    thumb.save(out / "thumb.png")
    facts = {"file": o.file, "bones": len(rig.bones), "parents": rig.parents, "polygons": m.polygons,
             "triangles": len(m.tris), "animations": len(m.anims), "frames": sum(a.frames for a in m.anims),
             "fps": m.anims[0].fps if m.anims else None, "height_units": round(props["height"], 1),
             "height_m": props["metres"], "skeleton_height": round(rig.height, 1),
             "heads": props.get("heads"), "head_bone": props.get("head_bone"), "views": boxes,
             "textures": textures, "untextured_colours": len(colours), "anims": anims,
             "weapon_bone": m.weapon_bone, "starter": starter}
    title = {"field": "field model", "battle": "battle model", "summon": "summon creature"}[kind]
    return _index(out, key(kind, o.name), kind, o.name, f"{title} {o.name} ({o.file})", f"base disc {disc}",
                  sheets_, [{"id": "starter", "file": "starter.glb", "role": "blender",
                             "title": "Blender starter: FF7 skeleton + animations + mesh, ref_* reference layer"}],
                  facts, time.time() - t0)


def _index(out: Path, key_: str, kind: str, name: str, title: str, source: str, sheets_: list, files: list,
           facts: dict, seconds: float, thumb: str | None = "thumb.png") -> dict:
    made = _dt.datetime.now().isoformat(timespec="seconds")
    preview = next((s["file"] for s in sheets_ if s.get("role") in ("turnaround", "portrait")),
                   sheets_[0]["file"] if sheets_ else thumb)
    # "images", "preview", "made" and the files' "label" are the names the review board (T093) reads
    doc = {"schema": 1, "version": VERSION, "key": key_, "kind": kind, "name": name, "title": title,
           "source": source, "generated": made, "made": made, "seconds": round(seconds, 2), "thumb": thumb,
           "preview": preview, "facts": facts, "sheets": sheets_, "images": [_image(s) for s in sheets_],
           "files": [dict(f, label=f.get("title", f["id"])) for f in files]}
    (out / "index.json").write_text(json.dumps(doc, indent=1, default=_json))
    return doc


def _json(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


# -- portraits ---------------------------------------------------------------------------------

PORTRAIT = 48
ZOOM = 8
MARGIN = 3             # recommended inner margin (px): a guide, not a game limit


def _tim_image(disc, path: str, offset: int | None = None):
    from .tim import Tim, scan
    data = disc.read(path)
    if offset is None:
        return Tim.parse(data)
    return dict(scan(data))[offset]


def portrait_sheet(tim, title: str) -> tuple[Image.Image, Image.Image, Image.Image, dict]:
    """(sheet, original at 1x, guides layer at 8x, facts)."""
    from .tim import to_rgba
    img = tim.to_image(0)
    rgba = img.convert("RGBA")
    big = rgba.resize((PORTRAIT * ZOOM, PORTRAIT * ZOOM), Image.NEAREST)
    g = Image.new("RGBA", big.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(g)
    for i in range(PORTRAIT + 1):
        a = 160 if i % 8 == 0 else 60
        d.line([(i * ZOOM, 0), (i * ZOOM, big.height)], fill=(0, 0, 0, a))
        d.line([(0, i * ZOOM), (big.width, i * ZOOM)], fill=(0, 0, 0, a))
    for i in (16, 32):         # thirds of 48
        d.line([(i * ZOOM, 0), (i * ZOOM, big.height)], fill=GUIDE + (200,), width=2)
        d.line([(0, i * ZOOM), (big.width, i * ZOOM)], fill=GUIDE + (200,), width=2)
    m = MARGIN * ZOOM
    _dashed(d, (m, m, big.width - m, big.height - m), HEADS + (255,), 8)
    comp = _over(big, g)
    pal = [to_rgba(c) for c in tim.palette(0)] if tim.bpp in (4, 8) else []
    used = len(rgba.getcolors(1 << 16) or [])
    sw = 14
    per = 32
    ps = Image.new("RGB", (comp.width + 8 + per * (sw + 1), comp.height), PAPER)
    ps.paste(comp, (0, 0))
    pd = ImageDraw.Draw(ps)
    for i, c in enumerate(pal):
        x, y = comp.width + 8 + (i % per) * (sw + 1), 4 + (i // per) * (sw + 1)
        pd.rectangle([x, y, x + sw, y + sw], fill=tuple(c[:3]))
    lines = [f"{title}: {tim.width} x {tim.height} px, {tim.bpp} bpp ({1 << tim.bpp} palette entries), uses {used} "
             "colours",
             "spec (docs/ART.md): 48 x 48, opaque, full-bleed, at most 256 colours (indexed PNG keeps the palette), "
             "5 bits per channel",
             "grid: 1 px (8 px darker); blue: thirds; red dashes: a 3 px inner margin (a suggestion for eyes and "
             "mouth, not a game limit: the whole tile shows)"]
    txt = Image.new("RGB", (ps.width, 16 * len(lines) + 8), PAPER)
    td = ImageDraw.Draw(txt)
    for i, ln in enumerate(lines):
        td.text((8, 4 + 16 * i), ln, fill=INK, font=_font(12))
    facts = {"size": [tim.width, tim.height], "bpp": tim.bpp, "colours": used, "max_colours": 256, "opaque": True,
             "safe": {"visible": [0, 0, PORTRAIT, PORTRAIT], "suggested": [MARGIN, MARGIN, PORTRAIT - MARGIN,
                                                                            PORTRAIT - MARGIN]},
             "palette": ["#%02x%02x%02x" % c[:3] for c in pal]}
    return _stack(ps, txt), img, g, facts


def make_portrait(slot: str, out: Path, disc: int = 1) -> dict:
    from .preview.sources import _DISCS
    t0 = time.time()
    d = _DISCS.get(None, disc)
    tim = _tim_image(d, f"MENU/{slot}.TIM")
    out.mkdir(parents=True, exist_ok=True)
    sheet, orig, guides, facts = portrait_sheet(tim, f"menu portrait {slot}")
    sheet.save(out / "portrait.png")
    orig.save(out / "original.png")
    guides.save(out / "guides.png")
    orig.convert("RGBA").convert("RGB").resize((96, 96), Image.NEAREST).save(out / "thumb.png")
    facts["file"] = f"MENU/{slot}.TIM"
    return _index(out, key("portrait", slot), "portrait", slot, f"menu portrait {slot} (MENU/{slot}.TIM)",
                  f"base disc {disc}", [{"id": "portrait", "file": "portrait.png", "role": "portrait",
                                         "size": list(sheet.size), "title": "8x with pixel grid, thirds, palette",
                                         "layers": {"original": "original.png", "guides": "guides.png"}}],
                  [{"id": "original", "file": "original.png", "role": "original", "title": "FF7's portrait, 1x"}],
                  facts, time.time() - t0)


NAMING_FIRST, NAMING_STRIDE = 7804, 2852      # docs/FORMATS.md "Naming screen"


def make_naming(out: Path, disc: int = 1) -> dict:
    from .preview.sources import _DISCS
    from .tim import scan
    t0 = time.time()
    d = _DISCS.get(None, disc)
    found = dict(scan(d.read("MENU/NAMEMENU.MNU")))
    out.mkdir(parents=True, exist_ok=True)
    sheets_, smalls, copies = [], [], []
    for i, slot in enumerate(NAMING_SLOTS):
        off = NAMING_FIRST + NAMING_STRIDE * i
        tim = found.get(off)
        if tim is None:
            continue
        sheet, orig, guides, facts = portrait_sheet(tim, f"naming-screen copy {i} ({slot}) at 0x{off:x}")
        sheet.save(out / f"{slot}.png")
        orig.save(out / f"{slot}-original.png")
        guides.save(out / "guides.png")
        smalls.append(orig.convert("RGBA").convert("RGB").resize((96, 96), Image.NEAREST))
        sheets_.append({"id": slot, "file": f"{slot}.png", "role": "portrait", "size": list(sheet.size),
                        "title": f"naming-screen portrait {slot}", "layers": {"original": f"{slot}-original.png",
                                                                               "guides": "guides.png"}})
        copies.append({"slot": slot, "offset": off, **{k: facts[k] for k in ("size", "bpp", "colours")}})
    if smalls:
        _beside(*smalls, pad=4).save(out / "sheet.png")
        smalls[0].save(out / "thumb.png")
        sheets_.insert(0, {"id": "sheet", "file": "sheet.png", "role": "portrait", "title": "all ten copies",
                           "size": list(Image.open(out / "sheet.png").size)})
    facts = {"file": "MENU/NAMEMENU.MNU", "copies": copies, "max_colours": 256,
             "note": "the naming screen draws these copies, not MENU/*.TIM (docs/FORMATS.md; T051 patches them)"}
    return _index(out, "naming-NAMEMENU", "naming", "NAMEMENU", "naming-screen portraits (MENU/NAMEMENU.MNU)",
                  f"base disc {disc}", sheets_, [], facts, time.time() - t0)


# -- movies ------------------------------------------------------------------------------------

def _subtitle_band(name: str) -> dict | None:
    import tomllib
    p = config.MOD / "movies" / f"{name}.toml"
    try:
        sub = tomllib.loads(p.read_text()).get("subtitles") or {}
    except (OSError, tomllib.TOMLDecodeError):
        return None
    if "band" not in sub:
        return None
    return {"rows": list(sub["band"]), "baseline": sub.get("baseline"), "blank": sub.get("blank", "none"),
            "source": f"mod/movies/{name}.toml"}


def picture_rows(frames: list[np.ndarray]) -> tuple[int, int]:
    """First and last row with picture in any of the frames (letterbox bars are black)."""
    h = frames[0].shape[0]
    bright = np.max([f[..., :3].max(-1).max(-1) for f in frames if f.shape[0] == h], axis=0)
    rows = np.nonzero(bright > 24)[0]
    if not len(rows):
        return 0, h - 1
    return int(rows[0]), int(rows[-1])


def movie_guides(size: tuple[int, int], pic: tuple[int, int], band: dict | None, scale: int = 1) -> Image.Image:
    w, h = size
    g = Image.new("RGBA", (w * scale, h * scale), (0, 0, 0, 0))
    d = ImageDraw.Draw(g)
    y0, y1 = pic[0] * scale, (pic[1] + 1) * scale
    W = w * scale
    if pic != (0, h - 1):
        for yy in (y0, y1):
            d.line([(0, yy), (W, yy)], fill=(255, 255, 255, 140))
    for k in (1, 2):
        x = W * k / 3
        y = y0 + (y1 - y0) * k / 3
        d.line([(x, y0), (x, y1)], fill=(80, 200, 255, 170), width=max(1, scale // 2))
        d.line([(0, y), (W, y)], fill=(80, 200, 255, 170), width=max(1, scale // 2))
    cx, cy = W / 2, (y0 + y1) / 2
    d.line([(cx - 6 * scale, cy), (cx + 6 * scale, cy)], fill=(255, 255, 255, 200))
    d.line([(cx, cy - 6 * scale), (cx, cy + 6 * scale)], fill=(255, 255, 255, 200))
    for frac, col in ((0.9, (255, 220, 80, 170)), (0.8, (255, 140, 60, 170))):
        mx, my = W * (1 - frac) / 2, (y1 - y0) * (1 - frac) / 2
        _dashed(d, (mx, y0 + my, W - mx, y1 - my), col, 4 * scale)
    if band:
        b0, b1 = band["rows"]
        d.rectangle([0, b0 * scale, W, (b1 + 1) * scale], fill=(255, 60, 60, 70), outline=(255, 60, 60, 220))
        if band.get("baseline"):
            yb = band["baseline"] * scale
            d.line([(0, yb), (W, yb)], fill=(255, 60, 60, 255))
    return g


def make_movie(name: str, out: Path) -> dict:
    t0 = time.time()
    src = config.WORK / "movies" / name
    info = json.loads((src / "info.json").read_text())
    shots = info.get("shots", [])
    frames, files = [], []
    for s in shots:
        p = src / "shots" / f"{s['first']:04d}.png"
        if p.exists():
            frames.append(np.asarray(Image.open(p).convert("RGB")))
            files.append((s, p))
    if not frames:
        raise FileNotFoundError(f"{src}/shots: no first frames (run `fs7 movie extract {name}`)")
    h, w = frames[0].shape[:2]
    pic = picture_rows(frames)
    band = _subtitle_band(name)
    if band and band["blank"] == "band":          # a letterbox band: the lettering is not picture
        pic = (pic[0], min(pic[1], band["rows"][0] - 1))
    out.mkdir(parents=True, exist_ok=True)
    movie_guides((w, h), pic, band).save(out / "guides.png")
    g2 = movie_guides((w, h), pic, band, 2)
    sheets_, smalls = [], []
    for (s, p), arr in zip(files, frames):
        img = Image.fromarray(arr).resize((w * 2, h * 2), Image.NEAREST)
        comp = _over(img, g2)
        text = (f"{name} shot {s['shot']}: frames {s['first']}-{s.get('last', s['first'])} "
                f"({s.get('seconds', 0):.1f} s); first frame")
        comp = _stack(_label_strip(comp.width, text, 13), comp)
        f = f"shot{s['shot']:02d}.png"
        comp.save(out / f)
        smalls.append(_stack(_label_strip(w, f"shot {s['shot']}", 11), _over(Image.fromarray(arr), movie_guides(
            (w, h), pic, band))))
        sheets_.append({"id": f"shot{s['shot']:02d}", "file": f, "role": "shot", "shot": s["shot"],
                        "frame": s["first"], "size": list(comp.size), "title": f"shot {s['shot']} first frame, "
                        "layout guides", "layers": {"guides": "guides.png"},
                        "source_frame": f"movies/{name}/shots/{s['first']:04d}.png"})
    cols = 4
    rows = [_beside(*smalls[k:k + cols], pad=4, bg=(20, 20, 24)) for k in range(0, len(smalls), cols)]
    sheet = _stack(*rows, pad=4, bg=(20, 20, 24))
    sheet.save(out / "sheet.png")
    smalls[0].resize((160, int(160 * smalls[0].height / smalls[0].width))).save(out / "thumb.png")
    sheets_.insert(0, {"id": "sheet", "file": "sheet.png", "role": "shot", "size": list(sheet.size),
                       "title": "every shot's first frame with the guides"})
    facts = {"size": [w, h], "fps": info.get("fps"), "frames": info.get("frames"), "shots": len(sheets_) - 1,
             "picture_rows": list(pic), "subtitle_band": band,
             "guides": "blue: rule of thirds (inside the picture area); yellow dashes: 90% action safe, orange: 80% "
                       "title safe (TV conventions, not measured on FF7); white: picture area and centre; red: "
                       "FF7's subtitle band (and baseline) where the movie letters one"}
    return _index(out, key("movie", name), "movie", name, f"movie {name}: shot keyframe templates",
                  f"$FS7_WORK/movies/{name} (fs7 movie extract)", sheets_, [], facts, time.time() - t0)


# -- generate --------------------------------------------------------------------------------

def generate(key_: str, disc: int = 1, out: Path | None = None) -> dict:
    m = SHOT.fullmatch(key_)
    key_ = f"movie-{m.group(1)}" if m else canonical(key_)
    kind, name = parse_key(key_)
    dest = out or folder(key_)
    if kind in ("field", "battle", "summon"):
        return make_model(kind, name, dest, disc)
    if kind == "portrait":
        return make_portrait(name, dest, disc)
    if kind == "naming":
        return make_naming(dest, disc)
    return make_movie(name, dest)


def up_to_date(key_: str) -> bool:
    idx = index(key_)
    return bool(idx) and idx.get("version") == VERSION


# -- the animation template check, for the board ------------------------------------------------

def _creature(name: str) -> str:
    """A summon creature file (SIVA.BIN) from its stem, file name or summon key (shiva)."""
    return summon_file(parse_key(canonical(key("summon", name)))[1])


def check(kind: str, name: str, gltf, out: Path | None = None, disc: int = 1) -> dict:
    """fs7.preview.animcheck on `gltf` against the original, as JSON."""
    from .preview import animcheck
    if kind == "summon":
        name = _creature(name)
        return animcheck.run(kind, name, Path(gltf), out, disc, name).to_json()
    return animcheck.run(kind, name, Path(gltf), out, disc).to_json()


def mod_gltf(kind: str, name: str, mod: Path) -> Path | None:
    """The glTF a mod/-like folder (the repo's mod/, a review snapshot) holds for a model."""
    name = name.upper()
    if kind == "field":
        for suffix in (".glb", ".gltf"):
            p = mod / "models" / "field" / f"{name}{suffix}"
            if p.exists():
                return p
        return None
    if kind == "battle":
        d = mod / "models" / "battle" / name
        found = sorted(p for p in d.glob("*") if p.suffix.lower() in (".glb", ".gltf")) if d.is_dir() else []
        return found[0] if found else None
    if kind == "summon":
        from .summons import load
        try:
            patches, _ = load(mod)
        except (ValueError, KeyError, OSError):
            return None
        f = _creature(name)
        return next((p.gltf[f] for p in patches if f in p.gltf), None)
    return None


def check_animation(kind: str, name: str, mod: Path | None = None, disc: int = 1) -> dict:
    """For the review board: the animation template check of whatever glTF
    `mod` (a folder laid out like mod/; default the repo's) holds for this
    model. {"status": ok|warn|fail|none, "summary", "items": [str],
    "overlay": PIL image or None, "report": the full JSON}; "none" when there
    is no mod glTF. Cached by the glTF's content (cached_check)."""
    if kind not in ("field", "battle", "summon"):
        return {"status": "none", "summary": "", "items": [], "overlay": None, "report": None}
    gltf = mod_gltf(kind, name, Path(mod) if mod else config.MOD)
    if gltf is None:
        return {"status": "none", "summary": "no mod glTF", "items": [], "overlay": None, "report": None}
    rep = cached_check(kind, name, gltf, disc)
    overlay = None
    if rep.get("ghost"):
        try:
            overlay = Image.open(rep["ghost"]).convert("RGB")
        except OSError:
            pass
    return {"status": {"ok": "ok", "warn": "warn", "error": "fail"}.get(rep["level"], rep["level"]),
            "summary": rep["summary"], "items": [f"{i['level']} {i['what']}: {i['text']}" for i in rep["issues"]],
            "overlay": overlay, "report": rep}


def cached_check(kind: str, name: str, gltf, disc: int = 1) -> dict:
    """check(), kept under <key>/checks/<sha1>/ so an unchanged glTF is not checked twice."""
    from .preview.animcheck import VERSION as CHECK_VERSION
    from .review import _gltf_files
    h = hashlib.sha1(f"{CHECK_VERSION}".encode())
    for f in _gltf_files(Path(gltf)):
        try:
            h.update(f.read_bytes())
        except OSError:
            pass
    out = folder(canonical(key(kind, name))) / "checks" / h.hexdigest()[:16]
    try:
        return json.loads((out / "animcheck.json").read_text())
    except (OSError, ValueError):
        return check(kind, name, gltf, out, disc)


# -- CLI ---------------------------------------------------------------------------------------

def _job(job: tuple) -> tuple[dict | None, float, str | None]:
    k, disc, out = job
    t = time.time()
    try:
        return generate(k, disc, Path(out) if out else None), time.time() - t, None
    except (KeyError, FileNotFoundError, ValueError, OSError) as e:
        return None, time.time() - t, str(e)


def cli(args) -> int:
    keys: list[str] = []
    if args.all_in_scope:
        keys = in_scope()
    for spec in args.names or []:
        got = resolve(spec)
        if not got:
            print(f"fs7 template: nothing matches {spec!r} (a key like battle-CLOUD, a name, a cast member, "
                  "an asset id)", file=sys.stderr)
            return 2
        keys += [k for k in got if k not in keys]
    if args.kind:
        want = set(args.kind.split(","))
        keys = [k for k in keys if parse_key(k)[0] in want]
    if not keys:
        print("fs7 template: name a model (CLOUD, jerry, battle-ENEMY022, shiva, EARITHDD) or --all-in-scope",
              file=sys.stderr)
        return 2
    t0 = time.time()
    times: dict[str, list[float]] = {}
    failed = []
    todo = [k for k in keys if not (args.all_in_scope and not args.force and up_to_date(k))]
    skipped = len(keys) - len(todo)
    jobs = [(k, args.disc, str(Path(args.out) / k) if args.out else None) for k in todo]
    if args.jobs > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.jobs) as pool:
            results = pool.map(_job, jobs)
            done = list(zip(todo, results))
    else:
        done = ((k, _job(j)) for k, j in zip(todo, jobs))
    for k, (idx, dt, err) in done:
        if err:
            failed.append((k, err))
            print(f"  {k}: FAILED {err}")
            continue
        times.setdefault(parse_key(k)[0], []).append(dt)
        if not args.quiet:
            print(f"  {k}: {len(idx['sheets'])} sheets, {dt:.1f}s -> {Path(args.out) / k if args.out else folder(k)}",
                  flush=True)
    total = time.time() - t0
    made = sum(len(v) for v in times.values())
    print(f"{made} templates in {total:.1f}s" + (f" with {args.jobs} jobs" if args.jobs > 1 else "")
          + (f" ({skipped} up to date, --force to redo)" if skipped else "")
          + (f", {len(failed)} failed" if failed else ""))
    for kind, ts in sorted(times.items()):
        print(f"  {kind:8} {len(ts):4} x {sum(ts) / len(ts):5.2f}s (max {max(ts):.1f}s), {sum(ts):6.1f}s")
    if args.all_in_scope:
        (root() / "timings.json").write_text(json.dumps(
            {"generated": _dt.datetime.now().isoformat(timespec="seconds"), "total": round(total, 1), "jobs": args.jobs,
             "made": made, "skipped": skipped, "failed": failed,
             "kinds": {k: {"count": len(v), "seconds": round(sum(v), 1), "max": round(max(v), 2)}
                       for k, v in times.items()}}, indent=1))
    return 1 if failed else 0
