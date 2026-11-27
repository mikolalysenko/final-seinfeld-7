"""Rig proxies (T118): a re-cast design's body plan fitted onto FF7's skeleton.

The build imports meshes and textures only, so every re-cast model plays
FF7's own animations. When the new design has another body plan than the
FF7 model it replaces (a rooster on Red XIII's four legs, a rider on a
tiger on Cait Sith's moogle, a whale on Leviathan's serpent), the mapping
"which FF7 bone carries which part of the new design" decides how it moves.
docs/RIGS.md records the mapping per case; mod/rigs/<case>.toml holds a
crude proxy of it (blocky stand-in geometry, our own) that this module
builds on the T094 Blender starter and runs through the preview checks:

    uv run python -m fs7.preview.rigs list
    uv run python -m fs7.preview.rigs build lil-jerry-battle [--no-preview] [--anims own|all|0,3]
    uv run python -m fs7.preview.rigs build --all
    uv run python -m fs7.preview.rigs bones battle RED13 [--pose ANIM:FRAME]   # joints to author against
    uv run python -m fs7.preview.rigs gait battle RED13 --front 20,21,26,27 --hind 32,33,45,46 --chest 4 --pelvis 1
    uv run python -m fs7.preview.rigs pairs lil-jerry-battle        # wrong-bone findings to review for [skin]
    uv run python -m fs7.preview.rigs compare A B --rows "2:0,24;3:0,4" --out sheet.png   # FF7 | A | B
    uv run python -m fs7.preview.rigs ingame lil-jerry-battle --anims 2,3   # emulator: each as the idle
    uv run python -m fs7.preview.rigs cast rusty-choco choco-mog            # emulator: cast the summon

Output: out/<branch>/rigs/<case>/proxy.glb plus fs7 preview's turntable,
clips, skin check and animation template check in out/<branch>/rigs/<case>/
preview/. Proxies are game data once built (they carry FF7's skeleton and
animations), so they stay in out/; only the specs are in git.

Spec (TOML), FF7 units (PS1, y down, the model faces -z), in model space
at the authoring pose (`pose = [anim, frame]`, default the rest pose):

    title = "..."; kind = "battle"; model = "RED13"; template = "battle-RED13"
    case = "lil-jerry"; option = "a"; pose = [0, 0]
    [colours]  body = "#7a2e1c" ...
    [mirror]   bones = [[17, 23], [18, 24]]   # left/right pairs for `mirror = true`
    [[part]]
    bone = 5                                   # the FF7 bone that carries it (rigid)
    what = "head"                              # label for docs/RIGS.md
    colour = "body"
    box  = { c = "j5", d = [0, -40, -60], s = [90, 80, 110], rot = [0, 0, 0] }
    limb = { a = "j29", b = "j30", r = [24, 18], flat = 1.0 }
    fan  = { o = "j35", pts = [[x, y, z], ...] }      # flat, two-sided
    mirror = true

A point is [x, y, z], "jN" (bone N's joint at the authoring pose) or
{ j = N, d = [dx, dy, dz] }. Battle bones whose FF7 mesh gets no proxy part
get a 2-unit tetrahedron at their joint (the importer keeps a bone's
original mesh when the glTF has none for it); `hide` lists them on purpose.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import config

C = np.diag([1.0, -1.0, -1.0])          # FF7 (y down) <-> glTF (y up)
SCALE = 512.0
LIGHT = np.array([0.35, -0.8, -0.5])     # baked shading: from above, in front (FF7 space, y down)


def rigs_dir() -> Path:
    return config.MOD / "rigs"


def out_root() -> Path:
    from ..tasks import channel
    return config.OUT / channel() / "rigs"


def cases() -> list[str]:
    return sorted(p.stem for p in rigs_dir().glob("*.toml"))


@dataclass
class Spec:
    case: str
    data: dict
    path: Path

    @property
    def kind(self) -> str:
        return self.data["kind"]

    @property
    def model(self) -> str:
        return self.data["model"]

    @property
    def template(self) -> str:
        return self.data.get("template", f"{self.kind}-{self.model}")

    @classmethod
    def load(cls, case: str) -> "Spec":
        """A spec; `include = "other-case"` starts from that case's colours,
        mirror pairs and parts, `drop = ["what", ...]` removes parts by label
        (prefix), then this file's own parts are added."""
        p = Path(case)
        if not p.suffix:
            p = rigs_dir() / f"{case}.toml"
        data = tomllib.loads(p.read_text())
        if "include" in data:
            base = cls.load(data["include"]).data
            drop = tuple(data.get("drop", []))
            merged = {k: v for k, v in base.items() if k not in ("part", "chosen", "title", "option")}
            merged["colours"] = {**base.get("colours", {}), **data.get("colours", {})}
            merged.update({k: v for k, v in data.items() if k not in ("part", "colours", "include", "drop")})
            merged["part"] = [q for q in base.get("part", []) if not str(q.get("what", "")).startswith(drop)] \
                + data.get("part", [])
            data = merged
        return cls(p.stem, data, p)


# -- geometry -----------------------------------------------------------------

def _hex(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def _rot(deg) -> np.ndarray:
    ax, ay, az = (math.radians(float(v)) for v in deg)
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return ry @ rx @ rz


def _hexahedron(corners: np.ndarray) -> list[np.ndarray]:
    """12 outward triangles of a (possibly tapered) box; corners indexed
    by bits (x, y, z) = (i & 1, i >> 1 & 1, i >> 2 & 1) of a right-handed frame."""
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    out = []
    centre = corners.mean(0)
    for a, b, c, d in faces:
        q = [corners[a], corners[b], corners[c], corners[d]]
        for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
            t = np.array(t)
            n = np.cross(t[1] - t[0], t[2] - t[0])
            if np.dot(n, t.mean(0) - centre) < 0:      # keep every face outward whatever the frame's handedness
                t = t[[0, 2, 1]]
            out.append(t)
    return out


def box(c: np.ndarray, s, rot=(0, 0, 0), taper=(1.0, 1.0)) -> list[np.ndarray]:
    """Box of size s about c; `taper` scales the -z end (x, y)."""
    r = _rot(rot)
    s = np.asarray(s, float) / 2
    pts = []
    for i in range(8):
        sx, sy, sz = (1 if i & 1 else -1), (1 if i >> 1 & 1 else -1), (1 if i >> 2 & 1 else -1)
        k = taper if sz < 0 else (1.0, 1.0)
        pts.append(c + r @ np.array([sx * s[0] * k[0], sy * s[1] * k[1], sz * s[2]]))
    return _hexahedron(np.array(pts))


def limb(a: np.ndarray, b: np.ndarray, r=(20.0, 15.0), flat: float = 1.0, up=(0.0, -1.0, 0.0)) -> list[np.ndarray]:
    """Square prism from a to b, half-widths r[0] at a and r[1] at b; `flat`
    scales the side-to-side width (x-ish) against the depth."""
    axis = b - a
    length = np.linalg.norm(axis)
    if length < 1e-6:
        return box(a, (2 * r[0],) * 3)
    w = axis / length
    u = np.asarray(up, float)
    if abs(np.dot(u, w)) > 0.95:
        u = np.array([0.0, 0.0, -1.0]) if abs(w[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    side = np.cross(w, u)
    side /= np.linalg.norm(side)
    up_ = np.cross(side, w)
    pts = []
    for i in range(8):
        sx, sy, end = (1 if i & 1 else -1), (1 if i >> 1 & 1 else -1), i >> 2 & 1
        rr = r[end]
        pts.append((b if end else a) + side * sx * rr * flat + up_ * sy * rr)
    return _hexahedron(np.array(pts))


def fan(o: np.ndarray, pts: list[np.ndarray]) -> list[np.ndarray]:
    """Flat fan from o through pts, both sides (the PS1 culls back faces)."""
    out = []
    for p, q in zip(pts, pts[1:]):
        t = np.array([o, p, q])
        out += [t, t[[0, 2, 1]]]
    return out


def tetra(c: np.ndarray, size: float = 2.0) -> list[np.ndarray]:
    p = c + size * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / 2
    out = []
    for i in range(4):
        t = np.delete(p, i, 0)
        n = np.cross(t[1] - t[0], t[2] - t[0])
        if np.dot(n, t.mean(0) - p.mean(0)) < 0:
            t = t[[0, 2, 1]]
        out.append(t)
    return out


@dataclass
class Built:
    spec: Spec
    bones: dict[int, tuple[list[np.ndarray], list[tuple]]] = field(default_factory=dict)   # FF7 bone-local
    labels: dict[int, list[str]] = field(default_factory=dict)
    hidden: list[int] = field(default_factory=list)


FLIP = np.array([-1.0, 1.0, 1.0])


def _point(v, joints: np.ndarray, mirror: bool = False) -> np.ndarray:
    """A spec point; mirrored parts flip literal coordinates and offsets in x
    (their joint references were already swapped for the paired bones)."""
    k = FLIP if mirror else 1.0
    if isinstance(v, str) and v.startswith("j"):
        return joints[int(v[1:])].copy()
    if isinstance(v, dict):
        base = joints[int(v["j"])] if "j" in v else np.zeros(3)
        return base + np.asarray(v.get("d", (0, 0, 0)), float) * k
    return np.asarray(v, float) * k


def _shape(part: dict, joints: np.ndarray, mirror: bool) -> list[np.ndarray]:
    def P(v):
        return _point(v, joints, mirror)
    out = []
    if "box" in part:
        b = part["box"]
        c = P(b["c"]) + np.asarray(b.get("d", (0, 0, 0)), float) * (FLIP if mirror else 1.0)
        rot = list(b.get("rot", (0, 0, 0)))
        if mirror:
            rot = [rot[0], -rot[1], -rot[2]]
        out += box(c, b["s"], rot, tuple(b.get("taper", (1.0, 1.0))))
    if "limb" in part:
        lb = part["limb"]
        r = lb.get("r", 20)
        r = (float(r), float(r)) if not isinstance(r, list) else (float(r[0]), float(r[1]))
        out += limb(P(lb["a"]), P(lb["b"]), r, float(lb.get("flat", 1.0)))
    if "fan" in part:
        fb = part["fan"]
        out += fan(P(fb["o"]), [P(q) for q in fb["pts"]])
    return out


def _shade(t: np.ndarray, rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    n = np.cross(t[1] - t[0], t[2] - t[0])
    ln = np.linalg.norm(n)
    k = 0.8 if ln < 1e-9 else 0.62 + 0.38 * max(0.0, float(np.dot(n / ln, LIGHT / np.linalg.norm(LIGHT))))
    return tuple(int(min(255, round(c * k))) for c in rgb)


def build_geometry(spec: Spec, model) -> Built:
    """Every part, in its bone's frame (FF7 units) at the authoring pose."""
    d = spec.data
    pose = d.get("pose", [0, 0])
    mats = model.poses(int(pose[0]))[int(pose[1])]
    joints = mats[:, :3, 3]
    colours = {k: _hex(v) for k, v in d.get("colours", {}).items()}
    pairs = {}
    for a, b in d.get("mirror", {}).get("bones", []):
        pairs[int(a)] = int(b)
        pairs[int(b)] = int(a)
    built = Built(spec)
    for part in d.get("part", []):
        for mirrored in ((False, True) if part.get("mirror") else (False,)):
            bone = int(part["bone"])
            if mirrored:
                if bone not in pairs:
                    raise ValueError(f"{spec.case}: part {part.get('what')!r} mirrors bone {bone}, which has no pair")
                bone = pairs[bone]
            # joints named in a mirrored part move to their pair too
            pj = joints
            if mirrored:
                pj = joints.copy()
                for a, b in pairs.items():
                    pj[a] = joints[b]
            tris = _shape(part, pj, mirrored)
            if not tris:
                raise ValueError(f"{spec.case}: part {part.get('what')!r} has no shape (box, limb or fan)")
            rgb = colours.get(part.get("colour", ""), None) or _hex(part.get("colour", "#808080"))
            inv = np.linalg.inv(mats[bone])
            local = [(inv[:3, :3] @ t.T).T + inv[:3, 3] for t in tris]
            cols = [(_shade(t, rgb),) * 3 for t in tris]
            tl, cl = built.bones.setdefault(bone, ([], []))
            tl += local
            cl += cols
            built.labels.setdefault(bone, []).append(part.get("what", "?") + (" (mirror)" if mirrored else ""))
    return built


def _orig_meshed(model) -> set[int]:
    return set(int(b) for b in np.unique(model.tris.bone)) - ({model.weapon_bone} if model.weapon_bone is not None else set())


def _starter(spec: Spec) -> Path:
    from .. import templates
    p = templates.folder(spec.template) / "starter.glb"
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: run `uv run fs7 template {spec.template}` first")
    return p


def _srgb_lin(c: int) -> float:
    x = c / 255
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def job(spec: Spec, built: Built, model, out: Path) -> dict:
    """The Blender job: triangles in glTF coordinates per bone."""
    bind = model.poses(0)[0]
    bones = {}
    meshed = _orig_meshed(model)
    tris_by_bone = dict(built.bones)
    if spec.kind != "field":
        from .skin import _signed_volume
        volume = _signed_volume(model)
        for b in sorted(meshed - set(tris_by_bone)):
            t = tetra(np.zeros(3))
            if volume.get(b, -1.0) > 0:       # FF7 meshes are negative (docs/FORMATS.md); a few wind the other
                t = [x[[0, 2, 1]] for x in t]   # way, and the skin check compares the sign: match theirs
            tris_by_bone[b] = (t, [((96, 96, 96),) * 3] * 4)
            built.hidden.append(b)
    for b, (tris, cols) in sorted(tris_by_bone.items()):
        if spec.kind == "field":
            pts = [(bind[b][:3, :3] @ t.T).T + bind[b][:3, 3] for t in tris]     # FF7 model space at the bind pose
        else:
            pts = tris
        gl = [((C @ t.T).T / SCALE).round(6).tolist() for t in pts]
        bones[str(b)] = {"tris": gl, "colours": [[[_srgb_lin(c) for c in rgb] for rgb in tc] for tc in cols]}
    return {"starter": str(_starter(spec)), "out": str(out), "kind": "field" if spec.kind == "field" else "battle",
            "keep_weapon": bool(spec.data.get("keep_weapon", True)), "fps": 30 if spec.kind == "field" else 15,
            "bones": bones}


def blender() -> Path:
    from ..previs.render import find_blender
    exe = find_blender()
    if exe is None:
        raise SystemExit("no Blender: set FS7_BLENDER or install /Applications/Blender.app (docs/FMV.md)")
    return exe


def load_original(spec: Spec):
    from .sources import load
    kw = {"weapon": None} if spec.kind == "battle" else {}
    if spec.kind == "field":
        kw["anims"] = "own"
    return load(spec.kind, spec.model, **kw).model


def build(case: str, out: Path | None = None, preview: bool = True, anims: str = "own", log=print) -> dict:
    spec = Spec.load(case)
    out = out or out_root() / spec.case
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = load_original(spec)
    built = build_geometry(spec, model)
    glb = out / "proxy.glb"
    j = job(spec, built, model, glb)
    (out / "job.json").write_text(json.dumps(j))
    script = Path(__file__).resolve().parents[3] / "tools" / "blender" / "rig_proxy.py"
    r = subprocess.run([str(blender()), "-b", "--factory-startup", "-P", str(script), "--", str(out / "job.json")],
                       capture_output=True, text=True)
    if r.returncode or not glb.exists():
        raise RuntimeError(f"Blender failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    (out / "job.json").unlink()
    polys = sum(len(t) for t, _ in built.bones.values())
    rep = {"case": spec.case, "title": spec.data.get("title", ""), "kind": spec.kind, "model": spec.model,
           "glb": str(glb), "triangles": polys, "bones": {str(b): built.labels.get(b, []) for b in sorted(built.bones)},
           "hidden": built.hidden, "blender_seconds": round(time.time() - t0, 1)}
    log(f"{spec.case}: {polys} proxy triangles on {len(built.bones)} bones, {len(built.hidden)} bones hidden -> {glb}")
    if preview:
        rep["preview"] = run_preview(spec, glb, out / "preview", anims, log)
    (out / "rig.json").write_text(json.dumps(rep, indent=1))
    return rep


def run_preview(spec: Spec, glb: Path, out: Path, anims: str = "own", log=print) -> dict:
    """fs7 preview on the proxy (turntable, clips, skin check with the spec's
    by-design pairs, animation template check)."""
    from types import SimpleNamespace
    from .cli import run
    args = SimpleNamespace(kind=spec.kind, name=spec.model, gltf=str(glb), no_mod=False, image=None, disc=1,
                           out=str(out), anims=anims, weapon=int(spec.data.get("weapon", 0)), file=spec.data.get("file"),
                           views=8, yaw=30.0, scale=2, mp4=False, no_clips=False, check_only=False, rig=spec.case)
    t0 = time.time()
    rc = run(args)
    res = {"returncode": rc, "seconds": round(time.time() - t0, 1)}
    for name in ("skin", "animcheck"):
        p = out / f"{name}.json"
        if p.exists():
            doc = json.loads(p.read_text())
            issues = doc.get("issues", [])
            res[name] = {"errors": sum(i.get("level") == "error" for i in issues),
                         "warnings": sum(i.get("level") == "warn" for i in issues),
                         "info": sum(i.get("level") == "info" for i in issues)}
            if doc.get("summary"):
                res[name]["summary"] = doc["summary"]
    log(f"  preview: {out}: skin {res.get('skin')}, animcheck {res.get('animcheck')}")
    return res


def by_design(kind: str, name: str, case: str | None = None) -> dict | None:
    """The deliberate wrong-bone pairs of a rig (skin.check): the named case's,
    else those of the spec for this model marked `chosen = true`."""
    specs = []
    if case:
        try:
            specs = [Spec.load(case)]
        except OSError:
            return None
    else:
        for c in cases():
            try:
                sp = Spec.load(c)
            except (OSError, tomllib.TOMLDecodeError):
                continue
            if sp.kind == kind and sp.model.upper() == str(name).upper() and sp.data.get("chosen"):
                specs.append(sp)
    for sp in specs:
        pairs = sp.data.get("skin", {}).get("by_design", [])
        if pairs:
            return {"pairs": {(int(a), int(b)) for a, b in pairs},
                    "source": str(sp.path.relative_to(config.ROOT)) if sp.path.is_relative_to(config.ROOT) else str(sp.path)}
    return None


def wrong_bone_pairs(case: str) -> list[tuple[int, int, float]]:
    """(riding bone, original bone, worst distance) of the built proxy's wrong-bone
    findings, to review and list under [skin] by_design."""
    from .skin import check
    from .sources import load
    spec = Spec.load(case)
    glb = out_root() / spec.case / "proxy.glb"
    kw = {"weapon": int(spec.data.get("weapon", 0))} if spec.kind == "battle" else {}
    orig = load(spec.kind, spec.model, **kw).model
    cur = load(spec.kind, spec.model, glb, **kw)
    rep = check(cur.model, orig, cur, glb, spec.kind)
    out = []
    for i in rep.issues:
        if i.what == "wrong-bone":
            import re
            m = re.search(r"ride bone(\d+) but sit on bone(\d+)", i.text)
            out.append((int(m.group(1)), int(m.group(2)), i.amount))
    return out


def compare(cases_: list[str], rows: list[tuple[int, list[int]]], out: Path, yaw: float = 60.0,
            labels: list[str] | None = None) -> Path:
    """A sheet for Mikola: per (animation, frames) row, FF7's original and each
    case's proxy side by side, one camera per row, no highlights."""
    from PIL import Image
    from . import sheets
    from .render import Camera, all_points, draw
    from .raster import fit_camera
    from .sources import load
    specs = [Spec.load(c) for c in cases_]
    kind, name = specs[0].kind, specs[0].model
    kw = {"weapon": int(specs[0].data.get("weapon", 0))} if kind == "battle" else {}
    if kind == "field":
        kw["anims"] = "own"
    models = [load(kind, name, **kw).model]
    titles = ["FF7"] + (labels or [s.data.get("title", s.case) for s in specs])
    for s in specs:
        models.append(load(s.kind, s.model, out_root() / s.case / "proxy.glb", **kw).model)
    size = (320, 240)
    blocks = []
    for anim, frames in rows:
        pts = np.concatenate([all_points(m, anim) for m in models])
        cam = fit_camera(pts, models[0].front + yaw, 12.0, size, margin=1.02)
        shots = []
        for m in models:
            p = m.poses(anim)
            shots.append([draw(m, p[min(f, len(p) - 1)], cam, background=(30, 33, 40)) for f in frames])
        box = sheets.union_box([im for line in shots for im in line], 6)
        lines = []
        for line, title in zip(shots, titles):
            cells = [sheets.scaled(im.crop(box) if box else im, 2) for im in line]
            lines.append(sheets.label(sheets.grid(cells, len(cells), pad=2), title, 13))
        blocks.append(sheets.label(sheets.stack(*lines, pad=4),
                                   f"{models[0].anims[anim].name}: frames {', '.join(map(str, frames))}", 15))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheets.stack(*blocks, pad=8).save(out)
    return out


def _swap_into_idle(model, k: int) -> None:
    """Make battle animation slot k play as the idle (slot 0), the weapon's too."""
    slots = model.animation_slots()
    body, _, _ = model.animations()
    model.sections[slots[0]] = model.sections[slots[k]]
    raw_weapon = [s for s, i in enumerate(slots) if model.kinds[i] == "anim" and s not in body]
    if model.weapons and raw_weapon and min(raw_weapon) + k < len(slots):
        first = min(raw_weapon)
        model.sections[slots[first]] = model.sections[slots[first + k]]


def ingame(case: str, anims: list[int], out: Path | None = None, log=print) -> list[Path]:
    """Battle proxies in the emulator through their big animations: for each
    animation (index as fs7 preview lists them), the proxy imported into a
    copy of the base disc with that animation swapped into the idle, battle
    300 with the enemies paralysed (fs7.preview.match), next to the same swap
    on the unpatched model. Writes ingame-<anim>.png (one capture per screen
    update, mod above FF7) and .gif. Party battle models (the savemap party
    is set to that character alone, as fs7 battlemodel try does)."""
    from .ingame import local_copy
    from .sources import load
    spec = Spec.load(case)
    if spec.kind != "battle":
        raise ValueError("ingame: battle models only (summons: fs7 summons cast)")
    out = out or out_root() / spec.case
    glb = out_root() / spec.case / "proxy.glb"
    path = f"ENEMY6/{spec.model.upper()}.LZS"
    base = local_copy(config.base_bin(1))
    order = load("battle", spec.model, weapon=None).model.stats["slots"]
    return _ingame_runs(spec, anims, order, base, glb, path, out, log)


def _ingame_runs(spec, anims, order, base, glb, path, out, log):
    from PIL import Image
    from .. import battlemodel as bm, lzss
    from ..disc import Disc
    from ..emu.boot import Machine
    from . import sheets
    from .ingame import clone, try_dir
    from .match import _record
    written = []
    mach = None
    for ai in anims:
        k = order[ai]
        imgs = []
        for tag, use in (("mod", True), ("ff7", False)):
            img = clone(base, try_dir() / f"rig-{spec.case}-{tag}.bin")
            d = Disc.open(img, writable=True)
            try:
                m = bm.BattleModel.parse(lzss.decompress(d.read(path)), spec.model.upper())
                frames = len(m.animations()[0][k].frames)
                if use:
                    m, _ = bm.import_gltf(m, glb)
                _swap_into_idle(m, k)
                d.replace(path, lzss.compress(m.encode()), "rig")
                d.finish()
            finally:
                d.close()
            imgs.append(img)
        party = _party_setup(spec.model)
        if mach is None:                       # one emulator per process; it loads each image in turn
            mach = Machine(imgs[0].with_suffix(".cue"))
        runs = [_record(mach, im, 700, max(160, 4 * frames * 2))[0] if party is None else
                _record_party(mach, im, party, max(160, 4 * frames * 2)) for im in imgs]
        a, b = (r[:, :170].astype(np.int16) for r in runs)
        diff = np.abs(a - b).max(-1) > 24
        ys, xs = np.nonzero(diff.any(0))
        box = (max(0, xs.min() - 12), max(0, ys.min() - 12), min(320, xs.max() + 12), min(170, ys.max() + 12)) \
            if len(xs) else (0, 0, 320, 170)
        upd = list(range(1, min(len(runs[0]), 4 * frames + 1), 4))
        mod_f = [Image.fromarray(runs[0][u]).crop(box) for u in upd]
        ff7_f = [Image.fromarray(runs[1][u]).crop(box) for u in upd]
        step = max(1, len(upd) // 10)
        sheet = sheets.stack(sheets.label(sheets.grid([sheets.scaled(f, 2) for f in mod_f[::step]], 10), "mod (proxy)", 12),
                             sheets.label(sheets.grid([sheets.scaled(f, 2) for f in ff7_f[::step]], 10), "FF7", 12))
        name = f"ingame-anim{ai:02d}"
        sheets.label(sheet, f"{spec.case}: animation {ai} (slot {k}, {frames} frames) played as the idle in "
                     f"battle 300, one capture per screen update", 13).save(out / f"{name}.png")
        sheets.write_gif([sheets.beside(sheets.scaled(x, 2), sheets.scaled(y, 2)) for x, y in zip(mod_f, ff7_f)],
                         out / f"{name}.gif", 15)
        written += [out / f"{name}.png", out / f"{name}.gif"]
        for im in imgs:
            im.unlink(missing_ok=True)
            im.with_suffix(".cue").unlink(missing_ok=True)
        log(f"{spec.case}: animation {ai} in the emulator -> {out / name}.png")
    if mach is not None:
        mach.close()
    return written


def _party_setup(model: str) -> int | None:
    """The savemap character id that puts this battle model alone in the party
    (fs7 battlemodel try's), None for Cloud (the new game's own party)."""
    from .ingame import BATTLE_IDS
    if model.upper() == "CLOUD":
        return None
    if model.upper() not in BATTLE_IDS:
        raise ValueError(f"ingame: {model} is not a party battle model")
    return BATTLE_IDS[model.upper()]


def _record_party(mach, image: Path, party: int, n: int) -> np.ndarray:
    """match._record with the savemap party set to `party` alone, as fs7 battlemodel try does."""
    import struct
    from ..emu import ram as R
    from .ingame import PARTY_AT
    from .match import ACTORS, PARALYSIS
    mach.load(image.with_suffix(".cue"))
    mach.new_game()
    mach.wait_field(116, 3000)
    mach.run(60)
    mach.poke(R.SAVEMAP + PARTY_AT, bytes([party, 0xFF, 0xFF]))
    for a, data in R.battle_request(300):
        mach.poke(a, data)
    out = []
    for t in range(700 + n):
        mach.run(1)
        for k in (4, 5, 6):
            a = ACTORS + 0x68 * k
            if 0 < mach.u32(a + 0x30) < 100000:
                mach.poke(a, struct.pack("<I", mach.u32(a) | PARALYSIS))
        if t >= 700:
            out.append(mach.frame.copy())
    return np.array(out)


def cast(case: str, summon: str, out: Path | None = None, frames: int = 2400, every: int = 60,
         keep: list[int] = (), log=print) -> dict:
    """A summon creature proxy in battle: imported into a copy of the base
    disc (the creature keeps its slot in the overlay), then `fs7 summons cast`
    on that copy and on an unpatched one (battle 324, the Guard Scorpion).
    Writes cast/mod/, cast/ff7/ and cast/sheet.png (mod above FF7)."""
    from PIL import Image
    from .. import battlemodel as bm, lzss, summons
    from ..disc import Disc
    from . import sheets
    from .ingame import clone, local_copy, try_dir
    spec = Spec.load(case)
    if spec.kind != "summon":
        raise ValueError("cast: summon creatures only")
    out = (out or out_root() / spec.case) / "cast"
    glb = out_root() / spec.case / "proxy.glb"
    f = spec.model.upper()
    s = summons.find(summon)
    base = local_copy(config.base_bin(1))
    report = {}
    for tag, use in (("mod", True), ("ff7", False)):
        img = clone(base, try_dir() / f"rig-{spec.case}-{tag}.bin")
        if use:
            d = Disc.open(img, writable=True)
            try:
                raw = d.read(f"MAGIC/{f}")
                blob = lzss.decompress(raw) if f.endswith(".LZS") else raw
                slot = summons.model_slot(f, blob)
                new, rep = bm.import_gltf(summons.load_model(slot, blob), glb)
                data = summons.encode_model(slot, blob, new)
                d.replace(f"MAGIC/{f}", lzss.compress(data) if f.endswith(".LZS") else data, "rig")
                d.finish()
            finally:
                d.close()
            report["changed"] = rep.changed
        # one emulator per process (PCSX ReARMed): each cast runs as its own `fs7 summons cast`
        cmd = [sys.executable, "-m", "fs7.cli", "summons", "cast", s.key, "--image", str(img.with_suffix(".cue")),
               "--out", str(out / tag), "--frames", str(frames), "--every", str(every)]
        if keep:
            cmd += ["--keep", ",".join(map(str, keep))]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=config.ROOT)
        if r.returncode:
            raise RuntimeError(f"fs7 summons cast failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
        report[tag] = json.loads((out / tag / "report.json").read_text())
        img.unlink(missing_ok=True)
        img.with_suffix(".cue").unlink(missing_ok=True)
    pics = [sheets.label(Image.open(out / tag / f"{s.key}-sheet.png"), f"{label}: {s.cameo} ({s.ff7}) cast in battle 324",
                         13) for tag, label in (("mod", "proxy"), ("ff7", "FF7"))]
    sheets.stack(*pics).save(out / "sheet.png")
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    log(f"{spec.case}: cast {s.cameo} -> {out / 'sheet.png'}")
    return report


# -- analysis -------------------------------------------------------------------

def bones_table(kind: str, name: str, pose=(0, 0)) -> str:
    """Joints, parents and the original mesh's extent per bone (model space at `pose`)."""
    from .sources import load
    kw = {"weapon": None} if kind == "battle" else {}
    m = load(kind, name, **kw).model
    mats = m.poses(pose[0])[pose[1]]
    t = m.tris
    lines = [f"{name} ({kind}), pose anim {pose[0]} frame {pose[1]}; FF7 units, y down, front -z"]
    for b, p in enumerate(m.parents):
        sel = t.bone == b
        o = mats[b, :3, 3]
        ext = ""
        if sel.any():
            w = np.einsum("ij,nj->ni", mats[b, :3, :3], t.pos[sel].reshape(-1, 3)) + o
            lo, hi = w.min(0), w.max(0)
            ext = (f"  mesh {int(sel.sum()):3d} tris  x {lo[0]:5.0f}..{hi[0]:5.0f}  y {lo[1]:5.0f}..{hi[1]:5.0f}"
                   f"  z {lo[2]:5.0f}..{hi[2]:5.0f}")
        lines.append(f"j{b:<2d} parent {p:3d}  ({o[0]:5.0f}, {o[1]:5.0f}, {o[2]:5.0f}){ext}")
    return "\n".join(lines)


def gait(kind: str, name: str, groups: dict[str, list[int]], tol: float = 0.06) -> dict:
    """Which feet carry the body, per animation: a foot group is down when its
    lowest geometry is within tol x H of the rest floor; pitch is the angle of
    pelvis -> chest above the horizontal. Field: every distinct animation of
    the character on the disc."""
    from .skin import to_model, vertices
    from .sources import load
    kw = {"anims": "all"} if kind == "field" else ({"weapon": None} if kind == "battle" else {})
    m = load(kind, name, **kw).model
    _, bone, pos = vertices(m)
    rest = to_model(m.poses(0)[0], bone, pos)
    h = float(rest[:, 1].max() - rest[:, 1].min())
    floor = float(rest[:, 1].max())
    keys = ("both", "hind_only", "front_only", "airborne", "upright")
    rows, tot = [], dict.fromkeys(keys, 0)
    frames_total = 0
    front, hind = np.isin(bone, groups["front"]), np.isin(bone, groups["hind"])
    for ai, a in enumerate(m.anims):
        poses = m.poses(ai)
        c = dict.fromkeys(keys, 0)
        pitch = []
        for f in range(len(poses)):
            w = to_model(poses[f], bone, pos)
            fr = w[front, 1].max() > floor - tol * h
            hi = w[hind, 1].max() > floor - tol * h
            v = poses[f, groups["chest"][0], :3, 3] - poses[f, groups["pelvis"][0], :3, 3]
            ang = math.degrees(math.atan2(-v[1], math.hypot(v[0], v[2])))
            pitch.append(ang)
            c["both" if fr and hi else "hind_only" if hi else "front_only" if fr else "airborne"] += 1
            c["upright"] += ang > 45
        for k in keys:
            tot[k] += c[k]
        frames_total += len(poses)
        rows.append({"anim": a.name, "frames": len(poses), **c, "pitch": [round(min(pitch)), round(max(pitch))]})
    return {"model": name, "kind": kind, "height": round(h), "animations": len(m.anims), "frames": frames_total,
            "total": tot, "share": {k: round(v / max(1, frames_total), 3) for k, v in tot.items()}, "rows": rows}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m fs7.preview.rigs", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("cases", nargs="*")
    b.add_argument("--all", action="store_true")
    b.add_argument("--no-preview", action="store_true")
    b.add_argument("--anims", default="own")
    b.add_argument("--out")
    sub.add_parser("list")
    pr = sub.add_parser("pairs")
    pr.add_argument("case")
    ca = sub.add_parser("cast")
    ca.add_argument("case")
    ca.add_argument("summon", help="FF7 name or Cameo name: leviathan, The Whale")
    ca.add_argument("--frames", type=int, default=2400)
    ca.add_argument("--keep", default="", help="frames to save in full: 600,900")
    ig = sub.add_parser("ingame")
    ig.add_argument("case")
    ig.add_argument("--anims", required=True, help="animation indices as fs7 preview lists them: 2,3")
    cp = sub.add_parser("compare")
    cp.add_argument("cases", nargs="+")
    cp.add_argument("--rows", required=True, help="anim:frame,frame;anim:frame,...")
    cp.add_argument("--out", required=True)
    cp.add_argument("--yaw", type=float, default=60.0)
    t = sub.add_parser("bones")
    t.add_argument("kind")
    t.add_argument("name")
    t.add_argument("--pose", default="0:0")
    g = sub.add_parser("gait")
    g.add_argument("kind")
    g.add_argument("name")
    for k in ("front", "hind", "chest", "pelvis"):
        g.add_argument(f"--{k}", required=True)
    g.add_argument("--json")
    a = p.parse_args(argv)
    if a.cmd == "list":
        for c in cases():
            s = Spec.load(c)
            print(f"{c:28} {s.kind:7} {s.model:9} {s.data.get('title', '')}")
        return 0
    if a.cmd == "pairs":
        found = wrong_bone_pairs(a.case)
        print("[skin]\nby_design = [" + ", ".join(f"[{b}, {o}]" for b, o, _ in sorted(found)) + "]")
        for b, o, d in sorted(found):
            print(f"#  bone{b:02d} on bone{o:02d}'s place: up to {d:.0f} units apart")
        return 0
    if a.cmd == "cast":
        cast(a.case, a.summon, frames=a.frames, keep=[int(x) for x in a.keep.split(",") if x])
        return 0
    if a.cmd == "ingame":
        for p_ in ingame(a.case, [int(x) for x in a.anims.split(",")]):
            print(p_)
        return 0
    if a.cmd == "compare":
        rows = []
        for item in a.rows.split(";"):
            an, fr = item.split(":")
            rows.append((int(an), [int(x) for x in fr.split(",")]))
        print(compare(a.cases, rows, Path(a.out), a.yaw))
        return 0
    if a.cmd == "bones":
        an, fr = (int(x) for x in a.pose.split(":"))
        print(bones_table(a.kind, a.name, (an, fr)))
        return 0
    if a.cmd == "gait":
        groups = {k: [int(x) for x in getattr(a, k).split(",")] for k in ("front", "hind", "chest", "pelvis")}
        r = gait(a.kind, a.name, groups)
        for row in r["rows"]:
            print(f"{row['anim']:16} {row['frames']:3}f  both {row['both']:3}  hind only {row['hind_only']:3}  "
                  f"front only {row['front_only']:3}  airborne {row['airborne']:3}  upright {row['upright']:3}  "
                  f"pitch {row['pitch'][0]}..{row['pitch'][1]}")
        print(f"total {r['frames']} frames in {r['animations']} animations: {r['share']}")
        if a.json:
            Path(a.json).write_text(json.dumps(r, indent=1))
        return 0
    todo = cases() if a.all else a.cases
    if not todo:
        p.error("name a case or --all")
    bad = 0
    for c in todo:
        rep = build(c, Path(a.out) / c if a.out else None, not a.no_preview, a.anims)
        pv = rep.get("preview", {})
        if pv and (pv.get("skin", {}).get("errors") or pv.get("animcheck", {}).get("errors")):
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
