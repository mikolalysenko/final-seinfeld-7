"""Crude test models for `fs7 model intake` (T124), made the way an outside tool
would hand them over, one per input path and kind:

* field  (jerry/field/CLOUD): an OBJ of Blender primitives, no skeleton, Z up and
  in centimetres, built around FF7's rest pose (boxes, cylinders and a head
  sphere fitted to each bone's original geometry, inflated, the head bigger),
  with a face texture and a striped shirt texture;
* battle (jerry/battle/CLOUD): an FBX with its own humanoid skeleton in a T-pose
  (Mixamo bone names), primitives skinned rigidly to it, at 2.5x scale, textured;
* summon (summon/choco-mog): a GLB made from the T094 starter: FF7's creature
  mesh recoloured (yellow chocobo -> chestnut), distorted and subdivided past
  its overlay slot, so intake has to decimate it.

    uv run python tools/intake_testmodels.py [--out out/<branch>/intake-tests] [--only field,battle,summon]

The geometry is ours (primitives), placed from FF7's bone layout; the summon is
FF7's mesh edited, so all of it stays in out/ (game data), never in git. Runs
Blender headless (tools/blender/intake_testmodels.py).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fs7 import config, intake  # noqa: E402

SKIN = (236, 196, 160)
HAIR = (52, 36, 28)
SHIRT = (150, 190, 230)
JEANS = (40, 56, 110)
SHOE = (240, 240, 236)


def textures(out: Path) -> dict[str, str]:
    """Face (eyes, brows, mouth, hair line) and a striped shirt, as PNGs."""
    face = Image.new("RGB", (128, 64), SKIN)
    d = ImageDraw.Draw(face)
    d.rectangle((0, 0, 127, 14), fill=HAIR)                   # hair round the top of the sphere
    for cx in (52, 76):                                      # u 0.5 faces the front (see the Blender script)
        d.ellipse((cx - 5, 22, cx + 5, 32), fill=(255, 255, 255))
        d.ellipse((cx - 2, 25, cx + 2, 30), fill=(30, 30, 40))
        d.line((cx - 6, 19, cx + 6, 18), fill=HAIR, width=2)
    d.arc((54, 34, 74, 46), 20, 160, fill=(150, 40, 40), width=2)
    face.save(out / "face.png")
    shirt = Image.new("RGB", (64, 64), SHIRT)
    d = ImageDraw.Draw(shirt)
    for x in range(0, 64, 8):
        d.rectangle((x, 0, x + 2, 63), fill=(70, 110, 170))
    d.rectangle((28, 0, 35, 63), fill=(245, 245, 245))      # the button placket
    for y in range(6, 64, 12):
        d.ellipse((30, y, 33, y + 3), fill=(90, 90, 90))
    shirt.save(out / "shirt.png")
    return {"face": str(out / "face.png"), "shirt": str(out / "shirt.png")}


def _pca(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = (pts.min(0) + pts.max(0)) / 2
    q = pts - pts.mean(0)
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    axes = vt.T
    if np.linalg.det(axes) < 0:          # keep the frame right-handed (a mirrored box is inside out)
        axes[:, 2] *= -1
    loc = (pts - c) @ axes
    half = np.maximum((loc.max(0) - loc.min(0)) / 2, 0.01)
    c = c + axes @ ((loc.max(0) + loc.min(0)) / 2)
    return c, axes, half


def field_spec(tex: dict) -> dict:
    """Primitives on FF7's field Cloud at its rest pose, one per meshed bone."""
    t = intake.resolve("jerry/field/CLOUD")
    ref = intake.load_reference(t)
    roles = intake.ff7_roles(ref)
    by_role = {v: k for k, v in roles.items() if k not in ("neck", "shoulder.L", "shoulder.R", "toe.L", "toe.R")}
    prims = []
    for b in sorted(ref.meshed):
        pts = ref.tris[ref.tri_bone == b].reshape(-1, 3)
        c, axes, half = _pca(pts)
        role = by_role.get(b, "")
        shape, mat, k = "cylinder", "shirt_plain", 0.85
        if role == "head":
            shape, mat, k = "sphere", "face", 1.25
            half = np.full(3, half.max() * 0.62)
            c = c + np.array([0, 0.03, 0])
        elif role in ("chest", "pelvis"):
            shape, mat = "box", "shirt" if role == "chest" else "jeans"
        elif role.startswith(("thigh", "shin")):
            mat = "jeans"
        elif role.startswith("foot"):
            shape, mat = "box", "shoe"
        elif role.startswith("hand"):
            shape, mat = "sphere", "skin"
        prims.append({"bone": int(b), "role": role, "shape": shape, "material": mat, "centre": c.tolist(),
                      "axes": axes.tolist(), "half": (half * k).tolist()})
    return {"kind": "field", "prims": prims, "textures": tex}


def battle_spec(tex: dict, scale: float = 2.5) -> dict:
    """A Mixamo-named humanoid in a T-pose with FF7 battle Cloud's segment lengths."""
    t = intake.resolve("jerry/battle/CLOUD")
    ref = intake.load_reference(t)
    r = intake.ff7_roles(ref)
    J = ref.joint
    seg = lambda a, b: float(np.linalg.norm(J(r[a]) - J(r[b])))   # noqa: E731
    thigh, shin = seg("thigh.L", "shin.L"), seg("shin.L", "foot.L")
    upper, fore = seg("upperarm.L", "forearm.L"), seg("forearm.L", "hand.L")
    d1, d2 = seg("pelvis", "chest"), seg("chest", "head")
    foot_h = max(0.05, J(r["foot.L"])[1] - ref.floor)
    hx = abs(J(r["thigh.L"])[0]) or 0.08
    sx = abs(J(r["upperarm.L"])[0]) or 0.15
    hz = foot_h + thigh + shin
    zs = hz + d1 + 0.75 * d2
    bones = {   # name: (head, tail, parent)  Blender space: Z up, the character faces -Y, its left is +X
        "Hips": ((0, 0, hz), (0, 0, hz + 0.5 * d1), None),
        "Spine": ((0, 0, hz + 0.5 * d1), (0, 0, hz + d1), "Hips"),
        "Spine1": ((0, 0, hz + d1), (0, 0, zs), "Spine"),
        "Neck": ((0, 0, zs), (0, 0, hz + d1 + d2), "Spine1"),
        "Head": ((0, 0, hz + d1 + d2), (0, 0, hz + d1 + d2 + 0.25), "Neck"),
    }
    for side, k in (("Left", 1), ("Right", -1)):
        bones[f"{side}Shoulder"] = ((k * 0.3 * sx, 0, zs), (k * sx, 0, zs), "Spine1")
        bones[f"{side}Arm"] = ((k * sx, 0, zs), (k * (sx + upper), 0, zs), f"{side}Shoulder")
        bones[f"{side}ForeArm"] = ((k * (sx + upper), 0, zs), (k * (sx + upper + fore), 0, zs), f"{side}Arm")
        bones[f"{side}Hand"] = ((k * (sx + upper + fore), 0, zs), (k * (sx + upper + fore + 0.1), 0, zs),
                                f"{side}ForeArm")
        bones[f"{side}UpLeg"] = ((k * hx, 0, hz), (k * hx, 0, hz - thigh), "Hips")
        bones[f"{side}Leg"] = ((k * hx, 0, hz - thigh), (k * hx, 0, foot_h), f"{side}UpLeg")
        bones[f"{side}Foot"] = ((k * hx, 0, foot_h), (k * hx, -0.16, 0.02), f"{side}Leg")
        bones[f"{side}ToeBase"] = ((k * hx, -0.16, 0.02), (k * hx, -0.22, 0.02), f"{side}Foot")
    prims = []

    def limb(name, mat, rad):
        h, tl, _ = bones[name]
        prims.append({"bone": name, "shape": "segment", "material": mat, "a": h, "b": tl, "radius": rad})
    for side in ("Left", "Right"):
        limb(f"{side}Arm", "shirt_plain", 0.055)
        limb(f"{side}ForeArm", "shirt_plain", 0.045)
        limb(f"{side}UpLeg", "jeans", 0.075)
        limb(f"{side}Leg", "jeans", 0.06)
        h = bones[f"{side}Hand"][0]
        prims.append({"bone": f"{side}Hand", "shape": "ball", "material": "skin",
                      "centre": [h[0] + (0.05 if side == "Left" else -0.05), 0, h[2]], "radius": 0.055})
        f = bones[f"{side}Foot"]
        prims.append({"bone": f"{side}Foot", "shape": "block", "material": "shoe",
                      "centre": [f[0][0], -0.06, 0.05], "size": [0.1, 0.26, 0.1]})
    prims.append({"bone": "Hips", "shape": "block", "material": "jeans", "centre": [0, 0, hz + 0.25 * d1],
                  "size": [2.6 * hx + 0.1, 0.2, 0.5 * d1 + 0.08]})
    prims.append({"bone": "Spine1", "shape": "block", "material": "shirt", "centre": [0, 0, hz + 0.5 * d1 + 0.5 * (zs - hz)],
                  "size": [2 * sx + 0.06, 0.24, zs - hz - 0.4 * d1 + 0.06]})
    prims.append({"bone": "Head", "shape": "ball", "material": "face", "centre": [0, 0, hz + d1 + d2 + 0.12],
                  "radius": 0.16})
    return {"kind": "battle", "bones": {k: [list(v[0]), list(v[1]), v[2]] for k, v in bones.items()},
            "prims": prims, "scale": scale, "textures": tex}


def summon_spec() -> dict:
    t = intake.resolve("summon/choco-mog")
    return {"kind": "summon", "starter": str(intake.starter_path(t)), "subdivide": 1, "inflate": 1.15}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", help="folder (default out/<branch>/intake-tests)")
    ap.add_argument("--only", default="field,battle,summon")
    a = ap.parse_args(argv)
    from fs7.tasks import channel
    out = Path(a.out) if a.out else config.OUT / channel() / "intake-tests"
    out.mkdir(parents=True, exist_ok=True)
    tex = textures(out)
    jobs = []
    for kind in a.only.split(","):
        spec = {"field": lambda: field_spec(tex), "battle": lambda: battle_spec(tex), "summon": summon_spec}[kind]()
        spec["out"] = str(out / {"field": "jerry-field.obj", "battle": "jerry-battle.fbx",
                                 "summon": "rusty-choco0.glb"}[kind])
        jobs.append(spec)
    job = out / "job.json"
    job.write_text(json.dumps({"jobs": jobs}))
    from fs7.previs.render import find_blender
    r = subprocess.run([str(find_blender()), "-b", "--factory-startup", "-P",
                        str(ROOT / "tools" / "blender" / "intake_testmodels.py"), "--", str(job)],
                       capture_output=True, text=True)
    print("\n".join(line for line in r.stdout.splitlines() if line.startswith("testmodels:")))
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        return 1
    for j in jobs:
        print(j["out"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
