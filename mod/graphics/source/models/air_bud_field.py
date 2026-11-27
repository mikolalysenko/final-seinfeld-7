"""Air Bud's field models: the party RED (BCX) and the Midgar close-up RED-CLOSEUP (MD8_5-04) (T562).

    uv run python mod/graphics/source/models/air_bud_field.py [--model RED|RED-CLOSEUP] [--revision r01]
    uv run fs7 model intake out/task-T562/models/air-bud-RED-r01.glb --as lil-jerry/field/RED
    uv run python mod/graphics/source/models/air_bud_field.py --set-eye mod/models/field/RED.glb
    (the close-up the same way: --model RED-CLOSEUP, --as lil-jerry/field/RED-CLOSEUP, MD8_5-04.glb)

A golden retriever on Red XIII's own field skeleton (a quadruped: no re-mapped rig), built as
deliberate low-detail surfaces at the field camera's scale, after lil_jerry_field.py (T156): a
golden-red coat, darker on the back and ears, paler on the chest, the backs of the thighs and the
tail plume; floppy ears, a broad skull, a square muzzle, a black nose, the mouth a little open on
a pink tongue; a red collar. Authored on frame 0 of his walk (on all fours); every part rides the
bone FF7 gave a part, and every one of those bones gets one (a field model can't gain or lose
parts).

Field budget (docs/MODELS.md): the RAM a map spends on him is what the maps were fitted to with
the rooster (296 polygons, ~11.7 KB), so the dog stays at that weight: about 420 triangles, which
the importer pairs into ~300 polygons. Gouraud vertex colours, lit by the map.

The eyes are the engine's: two quads on the starter's `eye` material (FIELD.TDB face 4, which
only Red XIII's models use), and the eye image redrawn as a dog's (dark brown, black rim, a
glint) in face 4's own palette: a glTF's `eye` texture repaints image 0 of the face (the open
eye) in FF7's colours. The close-up and sailor carry the same open eye. The field build then
installs face 4’s five retriever expressions from face_sheets.py on all three models.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

COAT = (218, 166, 74)                # warm golden retriever honey-gold (T579: not rust-orange)
COAT_DARK = (176, 124, 48)           # darker golden back and floppy ears
FEATHER = (242, 206, 128)            # pale sunlit cream-gold chest/britches/tail plume
MUZZLE = (232, 186, 96)              # lighter golden muzzle and paws
NOSE = (28, 22, 20)
TONGUE = (216, 102, 114)
MOUTH = (104, 34, 30)
COLLAR = (196, 28, 26)
TAG = (228, 186, 72)

# face 4's palette (FIELD.TDB, as the game shows it): the eye is drawn in these so nothing is lost to quantising
EYE_RIM, EYE_DARK, EYE_IRIS, EYE_LIGHT = (24, 8, 0), (49, 33, 8), (74, 57, 49), (165, 156, 123)


def eye_image() -> Image.Image:
    """The open eye, 32 x 32: a round dark-brown eye with a black rim and a glint, the rest see-through
    (the skull shows round it)."""
    img = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([5, 7, 26, 25], fill=(*EYE_RIM, 255))
    d.ellipse([8, 9, 23, 23], fill=(*EYE_IRIS, 255))
    d.ellipse([11, 12, 20, 21], fill=(*EYE_DARK, 255))
    d.ellipse([13, 14, 18, 19], fill=(0, 0, 0, 255))
    d.rectangle([18, 11, 20, 13], fill=(*EYE_LIGHT, 255))
    return img


def eye_png() -> bytes:
    buf = io.BytesIO()
    eye_image().save(buf, "PNG")
    return buf.getvalue()


def set_eye(path: Path) -> None:
    """Put the dog's eye picture on the file's `eye` material."""
    import face_pass as fp
    g = fp.Glb(path)
    g.material("eye", None, eye_png())
    g.save(path)


class Builder:
    """Triangles authored in FF7 units (y down, front -z) on a reference pose, emitted onto a target skeleton."""

    def __init__(self, author, target, pose):
        from fs7.preview import rigs
        self.rigs = rigs
        self.mats = author.original.poses(pose[0])[pose[1]]
        self.j = self.mats[:, :3, 3]
        self.ref = target
        self.parts, self.used = [], set()

    def emit(self, b, tris, rgb, uv=None, material="vertex colour"):
        from fs7 import intake
        t = np.asarray(tris, float)
        if not len(t):
            return
        good = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 1e-7
        t = t[good]
        if uv is not None:
            uv = np.asarray(uv, float)[good]
        inv = np.linalg.inv(self.mats[b])
        local = (t @ inv[:3, :3].T + inv[:3, 3]) @ self.rigs.C.T / 512
        world = local @ self.ref.bones[b][:3, :3].T + self.ref.bones[b][:3, 3]
        norm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        norm /= np.maximum(np.linalg.norm(norm, axis=1)[:, None], 1e-12)
        if callable(rgb):
            base = np.array([rgb(tri.mean(0), n) for tri, n in zip(t, norm)], float)
        else:
            base = np.tile(np.asarray(rgb, float), (len(t), 1))
        light = np.array([.35, -.8, -.5])
        light /= np.linalg.norm(light)
        colour = np.repeat(((.82 + .18 * np.maximum(0, norm @ light))[:, None] * base)[:, None, :], 3, axis=1)
        if uv is not None:
            colour = np.full_like(colour, 255)
        self.parts.append(intake.Part(b, world, colour, uv, material))
        self.used.add(b)


def ring(c, axis, rx, ry, n=6):
    """An open band (no caps) round `axis` at `c`: (rings of two) for a collar."""
    from geometry import loft
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    x = np.cross(axis, [0, -1.0, 0])
    x /= np.linalg.norm(x)
    z = np.cross(axis, x)
    tris = loft([np.asarray(c) - axis * 8, np.asarray(c) + axis * 8], [(rx, ry), (rx, ry)], x, z, n)
    return tris[:2 * n]


def prism(a, b, r, n=4, pad_a=24.0, pad_b=24.0):
    """A closed, capped leg segment from joint `a` to `b`, extending `pad_a`/`pad_b` FF7 units past each joint
    (absolute overlap rather than a fraction of short bones) so bending joints stay sealed across walk and run
    while keeping `RED` within its ~300-polygon field budget (no decimation needed)."""
    from geometry import loft
    a, b = np.asarray(a, float), np.asarray(b, float)
    w = b - a
    length = float(np.linalg.norm(w))
    wn = w / max(length, 1e-6)
    a2, b2 = a - wn * pad_a, b + wn * pad_b
    seed = np.array([0., -1, 0]) if abs(wn[1]) < .95 else np.array([0., 0, -1])
    x = np.cross(wn, seed)
    x /= np.linalg.norm(x)
    z = np.cross(wn, x)
    return loft([a2, b2], [(r[0], r[0]), (r[1], r[1])], x, z, n)


def rounded_snout(a, b, r0, r1, n=6, up=(0, -1, 0)):
    """A smooth rounded-oval loft from `a` to `b` (half-width, half-height) replacing sharp boxes (T579)."""
    from geometry import loft
    a, b = np.asarray(a, float), np.asarray(b, float)
    w = b - a
    wn = w / max(float(np.linalg.norm(w)), 1e-6)
    x = np.cross(wn, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, wn)
    return loft([a, b], [r0, r1], x, y, n)


def retriever_paw(anchor, length=84.0, width=36.0, height=26.0, n=4):
    """A compact, grounded golden retriever paw starting right at the wrist/ankle joint (no air gap)
    and sweeping forward along -z to the toes."""
    from geometry import loft
    p = np.asarray(anchor, float)
    c_ankle = np.array([p[0], p[1] - 10.0, p[2] + 10.0])
    c_mid = np.array([p[0], -height * .82, p[2] - length * .42])
    c_toe = np.array([p[0], -height * .62, p[2] - length])
    return loft([c_ankle, c_mid, c_toe],
                [(width * .78, width * .70), (width, height * .86), (width * .70, height * .56)],
                [1, 0, 0], [0, -1, 0], n)


def box(a, b, r0, r1, up=(0, -1, 0)):
    """Kept for callers (rounded_snout is preferred for organic shapes)."""
    return rounded_snout(a, b, r0, r1, n=6, up=up)


def build(args) -> Path:
    from fs7 import config, intake
    from geometry import feather, oval, taper
    hi = args.model == "RED-CLOSEUP"
    author = intake.load_reference(intake.resolve("lil-jerry/field/RED"))
    ref = intake.load_reference(intake.resolve("lil-jerry/field/" + args.model)) if hi else author
    B = Builder(author, ref, (1, 0))
    j, emit = B.j, B.emit
    ring_n = 8 if hi else 6

    def coat(top_y, low_y, front_z=None):
        """Darker on the back, paler underneath (and towards the front of the chest)."""
        def f(p, n):
            t = np.clip((p[1] - top_y) / (low_y - top_y), 0, 1)          # 0 on the back, 1 under the belly
            c = np.asarray(COAT_DARK, float) * (1 - t) * .9 + np.asarray(COAT, float) * min(1, t * 1.6)
            c = np.minimum(c, COAT) if t < .6 else np.asarray(COAT, float) * (1 - (t - .6) * 1.5) + np.asarray(FEATHER) * (t - .6) * 1.5
            if front_z is not None and p[2] < front_z and t > .35:
                c = np.asarray(FEATHER, float)
            return c
        return f

    # the body: generously overlapped rump (bone 1) and barrel/chest (bone 2) so the waist never splits on walk/sit
    emit(1, oval([0, -312, 170], [224, 212, 286], n=ring_n, rings=5 if hi else 4), coat(-415, -210))
    emit(2, oval([6, -298, -72], [238, 228, 468], n=ring_n, rings=5 if hi else 4), coat(-410, -185, front_z=-205))
    # the neck: rooted deep in the chest and extending well inside the skull past bone 3's pivot (zero neck gap!)
    neck0, neck1 = np.array([10, -298, -175]), np.array([31, -314, -352])
    emit(2, prism(neck0, neck1, [78, 66], n=ring_n, pad_a=12, pad_b=14),
         lambda p, n: COAT_DARK if n[1] < -.6 else FEATHER if n[1] > .5 else COAT)
    emit(2, ring(neck0 + (neck1 - neck0) * .62, neck1 - neck0, 76, 74, ring_n), COLLAR)
    emit(2, [[[26, -222, -280], [40, -204, -282], [26, -186, -284]], [[26, -222, -280], [26, -186, -284], [12, -204, -282]]], TAG)
    # the head: broad rounded golden retriever skull, soft rounded muzzle, domed nose, jaw+tongue, full floppy ears
    hx = 31
    emit(3, oval([hx, -334, -354], [176, 166, 178], n=ring_n, rings=5 if hi else 4),
         lambda p, n: COAT_DARK if p[1] < -404 else MUZZLE if p[2] < -412 else COAT)
    emit(3, rounded_snout([hx, -320, -396], [hx, -318, -514], (48, 42), (34, 28), n=6),
         lambda p, n: MOUTH if n[1] > .7 else MUZZLE)
    emit(3, oval([hx, -336, -522], [44, 34, 36], n=5, rings=3), NOSE)
    emit(3, rounded_snout([hx, -278, -408], [hx, -274, -496], (34, 12), (22, 9), n=5),
         lambda p, n: TONGUE if n[1] < -.55 else MUZZLE)
    for s in (-1, 1):
        emit(3, oval([hx + s * 78, -326, -334], [34, 128, 86], (0, 0, s * 14), n=4, rings=3), COAT_DARK)
    # the eyes: quads on the starter's eye material, seated snugly on the front of the rounded skull
    for s in (-1, 1):
        n = np.array([s * .60, -.10, -.79])
        n /= np.linalg.norm(n)
        u = np.array([-s * .79, 0, -.60])                   # in the quad's plane, towards the nose
        v = np.array([0, 1.0, 0])                           # down
        c = np.array([hx + s * 50, -352, -428]) + n * 5
        w, h = 18, 17
        quad = np.array([c - u * w - v * h, c + u * w - v * h, c + u * w + v * h, c - u * w + v * h])
        uv = np.array([[1, 0], [0, 0], [0, 1], [1, 1]], float)          # the picture's left towards the nose
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        t = quad[faces]
        nn = np.cross(t[0, 1] - t[0, 0], t[0, 2] - t[0, 0])
        if nn @ n < 0:
            faces = faces[:, [0, 2, 1]]
        emit(3, quad[faces], (255, 255, 255), uv[faces], "eye")
    # the forelegs: closed overlapping capsules tucked into the chest & sealed right down into compact paws
    leg_n = 5 if hi else 4
    for upper, elbow, wrist, paw, side in ((6, 7, 8, 9, 1), (12, 13, 14, 15, -1)):
        sh_in = j[upper] + np.array([-side * 28.0, -44.0, -8.0])
        emit(upper, prism(sh_in, j[elbow], [48, 34], n=leg_n, pad_a=18, pad_b=26), coat(-310, -120))
        emit(elbow, prism(j[elbow], j[wrist], [33, 30], n=leg_n, pad_a=26, pad_b=26), COAT)
        emit(wrist, prism(j[wrist], j[paw], [30, 28], n=leg_n, pad_a=24, pad_b=26), COAT)
        emit(paw, retriever_paw(j[paw], length=84.0, width=36.0, height=28.0, n=leg_n), MUZZLE)
    # the hind legs: broad plush thighs tucked into the rump, sealed knee/hock capsules, grounded paws
    for thigh, shank, hock, foot, side in ((17, 18, 19, 20, 1), (26, 27, 28, 29, -1)):
        hip_in = j[thigh] + np.array([-side * 24.0, -30.0, 10.0])
        emit(thigh, prism(hip_in, j[shank], [66, 40], n=leg_n, pad_a=20, pad_b=28), lambda p, n: FEATHER if n[2] > .55 else COAT)
        emit(shank, prism(j[shank], j[hock], [36, 32], n=leg_n, pad_a=26, pad_b=26), COAT)
        emit(hock, prism(j[hock], j[foot], [30, 28], n=leg_n, pad_a=24, pad_b=26), COAT)
        emit(foot, retriever_paw(j[foot], length=86.0, width=37.0, height=28.0, n=leg_n), MUZZLE)
    # the tail: thick root tucked into rump, then feathered plume in two overlapped pieces
    emit(22, prism(j[22] + [0, 6, -34], j[23], [30, 24], n=leg_n, pad_a=16, pad_b=22), COAT)
    emit(23, feather(j[23] + [0, -6, -18], j[24] + [0, 0, 14], 52, normal=(1, 0, .2)), FEATHER)
    emit(24, feather(j[24] + [0, -4, -18], j[24] + (j[24] - j[23]) * .90, 46, normal=(1, 0, .2)), FEATHER)
    missing = sorted(ref.meshed - B.used)
    if missing:
        raise ValueError(f"no part on bones {missing}: a field model can't lose parts")
    out = config.OUT / f"task-T579/models/air-bud-{args.model}-{args.revision}.glb"
    print(intake.write_gltf(ref, B.parts, out, None, {"author": "antigravity-airbud-polish", "status": "WIP", "task": "T579",
                                                     "recipe": "mod/graphics/source/models/air_bud_field.py",
                                                     "source": "polished golden retriever field surfaces with sealed joints (T579)"}))
    set_eye(out)
    print("triangles", sum(len(p.pos) for p in B.parts), "parts", len(B.used), "file", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", choices=("RED", "RED-CLOSEUP"), default="RED")
    ap.add_argument("--revision", default="r01")
    ap.add_argument("--set-eye", type=Path, metavar="GLB", help="only put the dog's eye on an installed file's eye material "
                    "(intake rebuilds from the starter and keeps FF7's picture: run this on mod/models/field/RED.glb after it)")
    a = ap.parse_args()
    if a.set_eye:
        set_eye(a.set_eye)
        return
    build(a)


if __name__ == "__main__":
    main()
