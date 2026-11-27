"""Field model proportions (T145): bone lengths from the glTF, and the hip
height refitted in every animation the model plays.

A field bone's length is the s16 in its bone record: where the bone starts,
along its parent's z (`rig.local`: T(t + (0, 0, length)) . R). The glTF
export writes it as the joint node's own translation, (0, 0, -length / 512)
in the parent joint's frame, so moving a joint along its parent's axis in
Blender changes that one bone's length (siblings are independent, unlike
battle skeletons, where a child starts at its parent's length).

Animations are rotations plus the root's translation: the hip height
(Cloud's -412), a constant or a track per animation. With other leg lengths
the hip has to move in every animation the model plays: the BCX's own
(stand, walk, run) and, for a party member, its extra animations in every
map's BSX (Cloud: ~2,400 animation slots in 683 files, ~500 distinct); a
named-cast model's are in its own BSX.

**Refit** (`Refit.apply`): per frame, the root's y moves by the difference
between FF7's lowest point (FF7's meshes on FF7's lengths) and the new
model's (its meshes on its lengths), as `battlemodel.refit_clips` does for
battle clips: standing, kneeling, lying and jumping keep FF7's floor contact,
the root's travel across the floor (x, z) is kept. A root height track takes
the per-frame values; a constant stays a constant (the middle of the lift's
range) while the lift varies by at most FLAT units over the animation, else
becomes a track (2 bytes per frame); an animation without a root height
(0xFF = 0) gets a constant. A block other models also play (NPCs share
them; a party member's map extras are sometimes shared with its costume
models) is copied first (`refit_file`). Without new lengths nothing changes,
so unchanged files stay byte for byte.

Limits: `battlemodel.LENGTH_RATIO` / `HEIGHT_RATIO` / `SMALL_BONE`, as for
battle models (`length_problems`). The root (bone00) keeps its place: the
animations put it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from ..battlemodel import HEIGHT_RATIO, LENGTH_RATIO, OFF_AXIS, SMALL_BONE
from . import rig
from .psx import Animation, Model, ModelFile

SCALE = rig.SCALE
FLAT = 4               # units: a constant hip height stays constant while the lift varies by at most this much
TY_TRACK = 0x20        # channel flag bit: the root's y translation is a track (else a constant index)
NONE = 0xFF            # constant index meaning 0
_JOINT = re.compile(r"bone(\d+)")


def _base(name: str) -> str:
    return re.sub(r"\.\d{3}$", "", name or "")


def node_local(node: dict) -> np.ndarray:
    """A glTF node's local 4x4 (matrix, or translation . rotation . scale)."""
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    m = np.eye(4)
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, :3] *= np.array(node.get("scale", [1, 1, 1]), float)
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


def gltf_lengths(doc: dict, bones: list[tuple[int, int, int]]) -> tuple[dict[int, int], list[str]]:
    """Bone number -> the length the glTF's joint nodes give it (every bone but the root
    whose parent joint is FF7's), and warnings. A bone's length is its joint's offset
    along the parent joint's axis; an off-axis part is ignored with a warning."""
    nodes = doc.get("nodes", [])
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    num = {}
    for i, n in enumerate(nodes):
        m = _JOINT.fullmatch(_base(n.get("name", "")))
        if m:
            num[i] = int(m.group(1))
    out, warnings = {}, []
    for i, b in sorted(num.items(), key=lambda x: x[1]):
        if not 0 < b < len(bones):
            continue
        chain = [i]
        j = parent.get(i)
        while j is not None and j not in num:
            chain.append(j)
            j = parent.get(j)
        if j is None or num[j] != bones[b][1]:
            continue              # hierarchy changed: the build keeps FF7's (the template check says so)
        m = np.eye(4)
        for k in reversed(chain):
            m = m @ node_local(nodes[k])
        x, y, z = m[:3, 3] * SCALE
        ln = -z                   # glTF z = -PS1 z
        off = math.hypot(x, y)
        if off > max(4.0, OFF_AXIS * abs(ln)):
            warnings.append(f"bone{b:02d}'s joint sits {off:.0f} units off its parent's axis; FF7 bones only "
                            f"start along it, so only the length ({ln:.0f}) is kept (move joints along the "
                            "parent's local axis in Blender)")
        out[b] = int(round(ln))
    return out, warnings


# -- the bodies the refit compares ----------------------------------------------------------

@dataclass
class Body:
    """A skeleton and its parts' vertices (bone frames, PS1 units, y down)."""
    bones: list[tuple[int, int, int]]
    bone: np.ndarray                    # (V,) bone of each vertex
    verts: np.ndarray                   # (V, 3)

    @classmethod
    def of(cls, mf: ModelFile, model: Model) -> "Body":
        bone, verts = [], []
        for p in model.parts:
            mesh = mf.meshes[p.mesh]
            # Lossless imports can retain old vertices after replacing their
            # polygons. Only rendered geometry determines floor contact.
            used = sorted({i for poly in mesh.polys for i in poly.v})
            v = np.array([mesh.vertices[i][:3] for i in used], float).reshape(-1, 3)
            bone += [p.bone] * len(v)
            verts.append(v)
        return cls(list(model.bones), np.array(bone, int),
                   np.concatenate(verts) if verts else np.zeros((0, 3)))

    def globals_(self, anim: Animation) -> np.ndarray:
        from ..preview.model import field_globals, field_tracks
        rot, tr = field_tracks(anim, len(self.bones))
        return field_globals(self.bones, rot, tr)

    def lowest(self, anim: Animation) -> np.ndarray:
        """(F,) the lowest point (largest y) of the meshes per frame; the joints' without meshes."""
        g = self.globals_(anim)
        if not len(self.verts):
            return g[:, :, 1, 3].max(1)
        m = g[:, self.bone, 1]                                   # (F, V, 4): the y row of each vertex's bone
        y = np.einsum("fvj,vj->fv", m[..., :3], self.verts) + m[..., 3]
        return y.max(1)

    def rest_points(self, pose) -> np.ndarray:
        mats = rig.globals_(self.bones, pose)
        if not len(self.verts):
            return np.array([m[:3, 3] for m in mats])
        g = np.array(mats)[self.bone]
        return np.einsum("vij,vj->vi", g[:, :3, :3], self.verts) + g[:, :3, 3]


def length_problems(body: Body, pose, lengths: dict[int, int]) -> list[str]:
    """Why these bone lengths are not sane for the model (empty: fine). `pose`: its rest
    pose (View.rest_pose(), frame 0 of its first animation). The limits are battle's."""
    out = []
    pts = body.rest_points(pose)
    h = float(np.ptp(pts[:, 1])) if len(pts) else 1.0
    h = h or 1.0
    for b, ln in sorted(lengths.items()):
        old = body.bones[b][0]
        if ln == old:
            continue
        if not -32768 <= ln <= 32767:
            out.append(f"bone{b:02d}: length {ln} is outside FF7's 16-bit range")
        elif abs(old) >= SMALL_BONE:
            if ln == 0 or (ln > 0) != (old > 0):
                out.append(f"bone{b:02d}: length {ln} points the other way from FF7's {old}")
            elif not 1 / LENGTH_RATIO <= abs(ln) / abs(old) <= LENGTH_RATIO:
                out.append(f"bone{b:02d}: length {ln} is {abs(ln) / abs(old):.2f}x FF7's {old} "
                           f"(the limit is {1 / LENGTH_RATIO:.2f}x-{LENGTH_RATIO:.0f}x)")
        elif abs(ln - old) > 0.1 * h:
            out.append(f"bone{b:02d}: FF7's joint sits at its parent ({old}); {ln} moves it more than 0.1 of "
                       f"the height ({h:.0f} units)")
    if not out:
        new = [(lengths.get(i, ln), p, f) for i, (ln, p, f) in enumerate(body.bones)]
        jn = np.array([m[:3, 3] for m in rig.globals_(new, pose)])
        jo = np.array([m[:3, 3] for m in rig.globals_(body.bones, pose)])
        hn, ho = float(np.ptp(jn[:, 1])), float(np.ptp(jo[:, 1]))
        if ho > 0 and not 1 / HEIGHT_RATIO <= hn / ho <= HEIGHT_RATIO:
            out.append(f"the skeleton stands {hn / ho:.2f}x FF7's height (the limit is "
                       f"{1 / HEIGHT_RATIO:.2f}x-{HEIGHT_RATIO:.0f}x)")
    return out


# -- the refit ----------------------------------------------------------------------------------

def _key(a: Animation) -> tuple:
    return (a.frames, tuple(a.channels), tuple(map(tuple, a.translations)), tuple(a.statics), tuple(a.rotations))


def _s16(v: int) -> int:
    return max(-32768, min(32767, int(v)))


@dataclass
class Refit:
    """FF7's body and the new one: how far the root moves in each frame of an animation."""
    old: Body
    new: Body
    flat: int = FLAT
    _lift: dict = field(default_factory=dict, repr=False)
    stats: dict = field(default_factory=lambda: {"blocks": 0, "tracks": 0, "constants": 0, "added": 0,
                                                 "copied": 0, "files": 0, "min": None, "max": None, "rest": 0})

    def lift(self, a: Animation) -> np.ndarray:
        """(F,) units to add to the root's y (y down: > 0 lowers the model) so its lowest point is FF7's."""
        k = _key(a)
        if k not in self._lift:
            d = self.old.lowest(a) - self.new.lowest(a)
            self._lift[k] = np.round(d).astype(int)
        return self._lift[k]

    def apply(self, a: Animation) -> Animation | None:
        """The animation with the root's height refitted; None when nothing changes."""
        if a.frames <= 0 or not a.channels:
            return None
        dy = self.lift(a)
        if not dy.any():
            return None
        flag, rx, ry, rz, tx, ty, tz, pad = a.channels[0]
        out = Animation(a.frames, list(a.channels), [list(t) for t in a.translations], list(a.statics),
                        list(a.rotations), a.head, a.tail, a.offset)
        lo, hi = int(dy.min()), int(dy.max())
        st = self.stats
        st["min"] = lo if st["min"] is None else min(st["min"], lo)
        st["max"] = hi if st["max"] is None else max(st["max"], hi)
        if flag & TY_TRACK:
            track = out.translations[ty]
            out.translations[ty] = [_s16(v + int(dy[min(i, len(dy) - 1)])) for i, v in enumerate(track)]
            self.stats["tracks"] += 1
        else:
            base = a.statics[ty] if ty != NONE else 0
            if hi - lo <= self.flat:
                c = _s16(base + int(round((lo + hi) / 2)))
                refs = sum(1 for ch in a.channels for ax in range(3)
                           if not ch[0] & (0x10 << ax) and ch[4 + ax] == ty) if ty != NONE else 0
                if refs == 1:
                    out.statics[ty] = c
                else:                   # 0xFF (no height yet), or a constant other axes use too
                    out.statics.append(c)
                    ty = len(out.statics) - 1
                self.stats["constants"] += 1
            else:
                out.translations.append([_s16(base + int(d)) for d in dy])
                ty = len(out.translations) - 1
                flag |= TY_TRACK
                self.stats["added"] += 1
            if max(len(out.translations), len(out.statics)) > 0xFE:
                raise ValueError("animation: more than 254 translation tracks or constants")
        out.channels[0] = (flag, rx, ry, rz, tx, ty, tz, pad)
        self.stats["blocks"] += 1
        return out


def refit_file(mf: ModelFile, targets: list[int], refit: Refit) -> int:
    """Refit every animation the models `targets` play, in place; a block another model
    also plays is copied first (the copy is shared by the targets). Returns the slots changed."""
    users: dict[int, set[int]] = {}
    for i, m in enumerate(mf.models):
        for a in m.animations:
            users.setdefault(a, set()).add(i)
    mine = set(targets)
    done: dict[int, int] = {}          # block -> the block the targets play instead (itself when refitted in place)
    changed: set[int] = set()
    n = 0
    for i in targets:
        m = mf.models[i]
        for slot, a in enumerate(m.animations):
            if a not in done:
                new = refit.apply(mf.animations[a])
                if new is None:
                    done[a] = a
                elif users[a] <= mine:
                    mf.animations[a] = new
                    done[a] = a
                    changed.add(a)
                else:
                    mf.animations.append(new)
                    done[a] = len(mf.animations) - 1
                    changed.add(done[a])
                    refit.stats["copied"] += 1
            m.animations[slot] = done[a]
            n += done[a] in changed
    return n


# -- test models -----------------------------------------------------------------------------

def stretched(view, lengths: dict[int, int]):
    """A copy of a scene.View with other bone lengths, every part stretched along its bone
    to its children's new joints (between the bone's origin and its longest child's joint
    the part scales with that child's length, beyond the joint it moves with it, behind the
    origin it stays): what moving joints and the parts with them in Blender gives. Its glTF export (gltf.export) is a script-made proportioned model,
    for tests and `fs7 model try` proofs."""
    from dataclasses import replace
    bones = [(lengths.get(b, ln), p, f) for b, (ln, p, f) in enumerate(view.bones)]
    kids: dict[int, list[int]] = {}
    for b, (_, p, _) in enumerate(view.bones):
        kids.setdefault(p, []).append(b)
    meshes = list(view.file.meshes)
    for _, part, mesh in view.parts():
        ks = [c for c in kids.get(part.bone, []) if c in lengths and abs(view.bones[c][0]) >= SMALL_BONE]
        if not ks:
            continue
        c = max(ks, key=lambda c: abs(view.bones[c][0]))
        old, new = view.bones[c][0], lengths[c]

        def along(z: int) -> int:
            if z * old <= 0:
                return z                                  # behind the bone's origin
            if abs(z) <= abs(old):
                return int(round(z * new / old))          # between the joints
            return z + new - old                          # past the child's joint: rides with it
        verts = [(x, y, along(z), w) for x, y, z, w in mesh.vertices]
        meshes[part.mesh] = replace(mesh, vertices=verts, polys=list(mesh.polys))
    mf = replace(view.file, meshes=meshes)
    model = replace(view.model, bones=bones)
    if view.file.models and view.index < len(view.file.models) and view.file.models[view.index] is view.model:
        mf.models = list(view.file.models)
        mf.models[view.index] = model
    return replace(view, file=mf, model=model)


def scaled(view, factors: dict[int, float]) -> dict[int, int]:
    """Bone lengths with some bones' scaled: {bone: factor} -> {bone: new length}."""
    return {b: int(round(view.bones[b][0] * k)) for b, k in factors.items() if view.bones[b][0]}


def leg_bones(bones) -> list[int]:
    """The last two joints (knee, ankle) of every chain of four or more bones hanging from the root."""
    kids: dict[int, list[int]] = {}
    for b, (_, p, _) in enumerate(bones):
        kids.setdefault(p, []).append(b)
    root = kids.get(-1, [0])[0]
    out = []
    for c in kids.get(root, []):
        chain = [c]
        while len(kids.get(chain[-1], [])) == 1:
            chain.append(kids[chain[-1]][0])
        if len(chain) >= 4 and not kids.get(chain[-1]):
            out += [b for b in chain[-2:] if abs(bones[b][0]) >= SMALL_BONE]
    return sorted(out)


def stretched_glb(src, dst, factors: dict[int, float]) -> dict[int, tuple[int, int]]:
    """A finished glTF (a production model with its intake extras, faces and imported clips)
    with some bones' lengths scaled, as moving those joints and the mesh with them in Blender
    gives: the joint node moves along its parent's axis, the parent's part stretches to it
    (as `stretched`), the bone's own vertices ride with it; inverse bind matrices follow.
    Writes a .glb to `dst`; returns {bone: (old length, new length)}. For tests and
    full-build fixtures (T153: a 0.6x-legs Jerry on top of mod/)."""
    import json
    import struct
    from pathlib import Path

    from .gltf import GLB_MAGIC, Gltf
    g = Gltf(Path(src))
    doc = json.loads(json.dumps(g.doc))
    if len(doc.get("buffers", [])) != 1 or g.glb_bin is None:
        raise ValueError(f"{src}: a .glb with one buffer is needed")
    buf = bytearray(g.glb_bin)
    nodes = doc["nodes"]
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    num = {}
    for i, n in enumerate(nodes):
        m = _JOINT.fullmatch(_base(n.get("name", "")))
        if m:
            num[int(m.group(1))] = i

    def globals_() -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}

        def of(i):
            if i not in out:
                p = parent.get(i)
                out[i] = (of(p) if p is not None else np.eye(4)) @ node_local(nodes[i])
            return out[i]
        for i in range(len(nodes)):
            of(i)
        return out

    changed: dict[int, tuple[int, int]] = {}
    ratio: dict[int, float] = {}             # node index of a moved joint -> new / old
    for b, k in factors.items():
        i = num[b]
        t = list(nodes[i].get("translation", [0.0, 0.0, 0.0]))
        old = -t[2] * SCALE
        if abs(old) < SMALL_BONE:
            continue
        nodes[i]["translation"] = [t[0], t[1], t[2] * k]
        ratio[i] = k
        changed[b] = (int(round(old)), int(round(old * k)))
    new_g = globals_()

    def write(acc: dict, arr: np.ndarray) -> None:
        bv = doc["bufferViews"][acc["bufferView"]]
        n = arr.shape[1]
        stride = bv.get("byteStride") or 4 * n
        o = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        for r, row in enumerate(arr.astype("<f4")):
            buf[o + r * stride:o + r * stride + 4 * n] = row.tobytes()

    done: set[int] = set()
    for node in nodes:
        if "mesh" not in node or "skin" not in node:
            continue
        skin = doc["skins"][node["skin"]]
        joints = skin["joints"]
        ibm = g.accessor(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        for pr in doc["meshes"][node["mesh"]]["primitives"]:
            pa = pr["attributes"]["POSITION"]
            if pa in done:
                continue
            done.add(pa)
            pos = g.accessor(pa).astype(float)
            jn = g.accessor(pr["attributes"]["JOINTS_0"]).astype(int)
            w = (g.accessor(pr["attributes"]["WEIGHTS_0"]) if "WEIGHTS_0" in pr["attributes"]
                 else np.tile([1.0, 0, 0, 0], (len(pos), 1)))
            best = jn[np.arange(len(pos)), np.argmax(w, axis=1)]
            out = pos.copy()
            for v, j in enumerate(best):
                ni = joints[j]
                local = ibm[j] @ np.r_[pos[v], 1.0]
                kids = [c for c in nodes[ni].get("children", []) if c in ratio]
                if kids:
                    c = max(kids, key=lambda c: abs(nodes[c]["translation"][2]))
                    old = nodes[c]["translation"][2] / ratio[c]
                    new = nodes[c]["translation"][2]
                    z = local[2]
                    if z * old > 0:
                        local[2] = z * new / old if abs(z) <= abs(old) else z + new - old
                out[v] = (new_g[ni] @ local)[:3]
            acc = doc["accessors"][pa]
            write(acc, out)
            acc["min"], acc["max"] = out.min(0).tolist(), out.max(0).tolist()
        ia = doc["accessors"][skin["inverseBindMatrices"]]
        write(ia, np.array([np.linalg.inv(new_g[j]).T.reshape(-1) for j in joints]))
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    bin_ = bytes(buf) + b"\0" * (-len(buf) % 4)
    total = 12 + 8 + len(js) + 8 + len(bin_)
    Path(dst).write_bytes(struct.pack("<III", GLB_MAGIC, 2, total) + struct.pack("<II", len(js), 0x4E4F534A)
                          + js + struct.pack("<II", len(bin_), 0x004E4942) + bin_)
    return changed
