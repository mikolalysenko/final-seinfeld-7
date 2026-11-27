"""A party member's Snap! choreography: new clips on their own battle skeleton (T315; docs/LIMITS.md "Snaps").

Mikola, 2026-11-14: "all the limit breaks will need custom animations/attacks"; "make them funnier and more
character specific, rather than simple text swaps". A Snap!'s look is three things the mod can now write
(fs7.snapkit, fs7.snaps): the attacker's clips in the limit's effect file (any pose, any root path, each clip as
long as it likes: the limit's script waits for it, the effect's own camera and hits keep their clock), the clip the
close-up before the Snap! plays (one of the party model's own slots), and the effect file's sheets.

This is the authoring half, on cameo_kit's maths (`keyed`, `ease`, `two_link`): a recipe makes key poses from the
member's own stance with a few verbs and eases between them; `write` saves the look file mod/limits/ points at.

    rig = Rig.party("CLOUD")                    # the installed model (mod/models/battle/CLOUD/CLOUD.glb)
    p = rig.pose()                              # the stance (slot 0, frame 0)
    p.face(CAMERA_LEFT)                         # turn the whole figure
    p.reach(R_ARM, rig.joint(p, HEAD) + ...)    # a hand to a place (two-bone IK; the elbow out)
    p.turn(HEAD, UP, 20)                        # a bone about a world axis (its children follow)
    clip = rig.clip([(0, p0), (6, p1), (14, p1)], frames=20, weapon=held(R_HAND))
    write(out, "cloud", "1-1", "BLAVER", clips={2: clip}, model={42: intro}, intro=42)

Frames and axes: FF7's model space, y down. A party member stands side-on: the enemy is at -z, the chest faces
+x, the right side (its right arm and leg) leads, towards the enemy. Units are FF7's (Jerry is about 830 tall).
Clips run at 15 frames a second.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cameo_kit import ROOT, ease, two_link  # noqa: E402

FPS = 15
UP, DOWN = np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0])
ENEMY, AWAY = np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])
CHEST, BACK = np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])      # the stance's chest faces +x

# CLOUD's skeleton (Jerry; HICLOUD shares it): bone numbers by role
PELVIS, SPINE, HEAD = 1, 2, 3
L_COLLAR, L_SHOULDER, L_UPPER, L_FORE, L_HAND = 4, 5, 6, 7, 8
R_COLLAR, R_SHOULDER, R_UPPER, R_FORE, R_HAND = 9, 10, 11, 12, 13
L_HIP, L_THIGH, L_SHIN, L_ANKLE, L_FOOT = 14, 15, 16, 17, 18
R_HIP, R_THIGH, R_SHIN, R_ANKLE, R_FOOT = 19, 20, 21, 22, 23
R_ARM, L_ARM, R_LEG, L_LEG = R_UPPER, L_UPPER, R_THIGH, L_THIGH


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def axis_angle(axis, deg: float) -> np.ndarray:
    """Rotation by `deg` degrees about `axis` (right hand, FF7 space)."""
    x, y, z = unit(axis)
    a = math.radians(deg)
    c, s, t = math.cos(a), math.sin(a), 1 - math.cos(a)
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def between(a, b) -> np.ndarray:
    """The smallest rotation taking direction `a` to direction `b`."""
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    c = float(np.clip(np.dot(a, b), -1, 1))
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        perp = unit(np.cross(a, [1, 0, 0] if abs(a[0]) < .9 else [0, 1, 0]))
        return axis_angle(perp, 180)
    return axis_angle(v, math.degrees(math.acos(c)))


def to_quat(m: np.ndarray) -> np.ndarray:
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1) * 2
        q = [s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4]
    return np.array(q)


def from_quat(q) -> np.ndarray:
    w, x, y, z = unit(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    qa, qb = to_quat(a), to_quat(b)
    if np.dot(qa, qb) < 0:
        qb = -qb
    d = float(np.clip(np.dot(qa, qb), -1, 1))
    if d > .9995:
        return from_quat(qa + t * (qb - qa))
    th = math.acos(d)
    return from_quat((math.sin((1 - t) * th) * qa + math.sin(t * th) * qb) / math.sin(th))


def angles(m: np.ndarray, ref) -> tuple[int, int, int]:
    """FF7's (x, y, z) in 1/4096 turns for `m` = Ry Rx Rz, on the branch nearest `ref` (cameo_kit._angles)."""
    from cameo_kit import _angles
    return _angles(m, ref)


@dataclass
class Pose:
    """A whole figure: the root's position and every bone's rotation relative to its parent (FF7 space)."""
    rig: "Rig"
    root: np.ndarray
    local: list[np.ndarray]

    def copy(self) -> "Pose":
        return Pose(self.rig, self.root.copy(), [r.copy() for r in self.local])

    def world(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Every bone's world rotation and joint (origin)."""
        n = len(self.local)
        rot, org = [None] * n, [None] * n
        rot[0], org[0] = self.local[0], self.root.astype(float)
        for i in range(1, n):
            p = self.rig.parents[i]
            org[i] = org[p] + rot[p] @ np.array([0.0, 0.0, self.rig.lengths[p]])
            rot[i] = rot[p] @ self.local[i]
        return rot, org

    def joint(self, bone: int) -> np.ndarray:
        return self.world()[1][bone]

    def tip(self, bone: int) -> np.ndarray:
        rot, org = self.world()
        return org[bone] + rot[bone] @ np.array([0.0, 0.0, self.rig.lengths[bone]])

    def direction(self, bone: int) -> np.ndarray:
        """Where the bone runs (from its joint to its tip)."""
        rot, _ = self.world()
        return unit(rot[bone] @ np.array([0.0, 0.0, self.rig.lengths[bone] or -1.0]))

    def body(self, v) -> np.ndarray:
        """A point given in the stance's frame (chest +x, up -y, the enemy -z; FF7 units from the root, which is
        the pelvis), wherever the figure stands and faces now."""
        rot, _ = self.world()
        return self.root + rot[0] @ np.asarray(v, float)

    def axis(self, v) -> np.ndarray:
        """A direction given in the stance's frame, as the figure faces now."""
        rot, _ = self.world()
        return rot[0] @ np.asarray(v, float)

    def hand(self, bone: int = R_HAND) -> np.ndarray:
        """The 4x4 of a hand bone (for `released`, `thrown`)."""
        rot, org = self.world()
        return _mat(rot[bone], org[bone])

    # -- verbs ---------------------------------------------------------------------------------------
    def spin(self, bone: int, r: np.ndarray) -> "Pose":
        """Apply world rotation `r` to `bone` about its joint (its children follow)."""
        rot, _ = self.world()
        parent = rot[self.rig.parents[bone]] if bone else np.eye(3)
        self.local[bone] = parent.T @ r @ rot[bone]
        return self

    def turn(self, bone: int, axis, deg: float) -> "Pose":
        """Turn `bone` (and what hangs from it) `deg` degrees about a world `axis`."""
        return self.spin(bone, axis_angle(axis, deg))

    def bend(self, bone: int, axis, deg: float) -> "Pose":
        """Turn `bone` about an axis in its own frame (e.g. a forearm's hinge, (1, 0, 0))."""
        self.local[bone] = self.local[bone] @ axis_angle(axis, deg)
        return self

    def aim(self, bone: int, direction) -> "Pose":
        """Point `bone` along a world direction by the smallest turn."""
        return self.spin(bone, between(self.direction(bone), direction))

    def face(self, direction, deg: float = 0.0) -> "Pose":
        """Turn the whole figure about the vertical so its chest faces `direction` (the stance's chest is +x),
        then `deg` more."""
        d = np.asarray(direction, float)
        yaw = math.degrees(math.atan2(-d[2], d[0]))   # +x -> 0, -z (the enemy) -> 90
        self.local[0] = axis_angle(UP, yaw + deg) @ self.local[0]
        return self

    def move(self, by) -> "Pose":
        self.root = self.root + np.asarray(by, float)
        return self

    def reach(self, upper: int, target, pole=None) -> "Pose":
        """Put the tip of `upper`'s child (a wrist, an ankle) at a world point: the upper and lower bones aimed by
        two-bone IK, the elbow or knee pushed towards `pole` (default: where it bends now)."""
        lower = next(i for i, p in enumerate(self.rig.parents) if p == upper and i != upper)
        start = self.joint(upper)
        la, lb = abs(self.rig.lengths[upper]), abs(self.rig.lengths[lower])
        if pole is None:
            mid = self.joint(lower)
            pole = mid - (start + self.tip(lower)) / 2
        da, db, _ = two_link(start, np.asarray(target, float), la, lb, np.asarray(pole, float))
        self.aim(upper, da)
        self.aim(lower, db)
        return self

    def look(self, target, weight: float = 1.0) -> "Pose":
        """Turn the head (about its joint) so the face looks at a world point (the stance's face looks along +x)."""
        rot, org = self.world()
        face = unit(rot[HEAD] @ self.rig.face_dir)
        want = unit(np.asarray(target, float) - org[HEAD])
        r = between(face, want)
        q = to_quat(r)
        return self.spin(HEAD, slerp(np.eye(3), from_quat(q), weight))


def upright(p: Pose, height: float = 560.0, width: float = 150.0, face=None, turn: float = 0.0,
            step: float = 0.0) -> Pose:
    """A person standing at ease instead of the battle stance (CLOUD's bones): the root `height` above the floor,
    the feet `width` apart under the hips (the left one `step` ahead), toes and chest towards `face` (default: the
    stance's chest, +x) turned `turn` degrees about the vertical, spine and head upright. A new pose."""
    q = p.copy()
    q.root = np.array([q.root[0], -height, q.root[2]])        # the floor is y = 0
    q.local[0] = np.eye(3)
    q.face(CHEST if face is None else face, turn)
    q.aim(PELVIS, UP)
    q.aim(SPINE, q.axis([0.06, -1, 0]))
    q.aim(HEAD, q.axis([0.08, -1, 0]))
    for upper, ankle, foot, side in ((L_THIGH, L_ANKLE, L_FOOT, 1), (R_THIGH, R_ANKLE, R_FOOT, -1)):
        target = q.body([step * (side + 1) / 2, height - 72, side * width / 2])
        q.reach(upper, target, pole=q.axis([1, 0, 0]))
        q.aim(ankle, q.axis([0.45, 1, 0]))
        q.aim(foot, q.axis([1, 0.02, 0]))
    return q


@dataclass
class Rig:
    name: str
    parents: list[int]
    lengths: list[int]
    model: object                     # the battle model (fs7.battlemodel.BattleModel), installed meshes
    face_dir: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))

    @classmethod
    def party(cls, name: str = "CLOUD", glb: Path | None = None) -> "Rig":
        """A party model as installed: FF7's file from the base disc with mod/models/battle/<name>/'s glTF."""
        from fs7 import battlemodel as bm, config
        from fs7.disc import Disc
        d = Disc.open(config.base_bin(1))
        try:
            model = bm.load(d, name)
        finally:
            d.close()
        glb = glb or ROOT / "mod" / "models" / "battle" / name / f"{name}.glb"
        if glb.exists():
            model, _ = bm.import_gltf(model, glb)
        bones = model.skeleton.bones
        rig = cls(name, [b.parent for b in bones], [b.length for b in bones], model)
        p = rig.pose()
        rot, _ = p.world()
        rig.face_dir = rot[HEAD].T @ CHEST          # the stance's face looks where its chest does
        return rig

    def frame(self, slot: int = 0, frame: int = 0):
        body, _, _ = self.model.animations()
        return body[slot].frames[min(frame, len(body[slot].frames) - 1)]

    def weapon_frame(self, slot: int = 0, frame: int = 0):
        _, weapon, _ = self.model.animations()
        return weapon[slot].frames[min(frame, len(weapon[slot].frames) - 1)]

    def pose(self, slot: int = 0, frame: int = 0) -> Pose:
        """The member's own pose in body slot `slot` (0: the idle stance)."""
        from fs7 import battlemodel as bm
        pos, rots = self.frame(slot, frame)
        return Pose(self, np.array(pos, float), [bm.rotation(r) for r in rots])

    def ff7(self, effect: str, entry: int) -> tuple[list[Pose], list[np.ndarray]]:
        """FF7's clip in container entry `entry` of MAGIC/<effect>.BIN (the base disc) on this rig: a pose and the
        weapon's 4x4 per frame. Start from it to keep FF7's root path and timing (the jump, the dash)."""
        from fs7 import battlemodel as bm, config, snapkit
        from fs7.disc import Disc
        d = Disc.open(config.base_bin(1))
        try:
            pack = snapkit.pack_of(effect, d.read(f"MAGIC/{effect.upper()}.BIN"), len(self.parents))
        finally:
            d.close()
        poses = [Pose(self, np.array(pos, float), [bm.rotation(r) for r in rots]) for pos, rots in pack.body[entry].frames]
        weapon = [_mat(bm.rotation(rots[0]), pos) for pos, rots in pack.weapon[entry].frames] if entry in pack.weapon else []
        return poses, weapon

    def grip(self, bone: int = R_HAND, slot: int = 0, frame: int = 0) -> np.ndarray:
        """The equipped weapon's place in `bone`'s frame, as the member's own clip holds it (4x4)."""
        from fs7 import battlemodel as bm
        pos, rots = self.weapon_frame(slot, frame)
        w = _mat(bm.rotation(rots[0]), pos)
        rot, org = self.pose(slot, frame).world()
        return np.linalg.inv(_mat(rot[bone], org[bone])) @ w


def _mat(r, p) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, p
    return m


# -- weapons: in a hand, or anywhere ----------------------------------------------------------------------

def held(bone: int = R_HAND, grip: np.ndarray | None = None):
    """A weapon track: the weapon in `bone` as the stance holds it (or at `grip`, 4x4 in the bone's frame)."""
    def at(pose: Pose, f: float) -> np.ndarray:
        g = grip if grip is not None else pose.rig.grip(bone)
        rot, org = pose.world()
        return _mat(rot[bone], org[bone]) @ g
    return at


def placed(keys: list[tuple[float, np.ndarray]]):
    """A weapon track keyed in the arena: (frame, 4x4) keys, eased between (rotation slerped)."""
    def at(pose: Pose, f: float) -> np.ndarray:
        return _key4(keys, f)
    return at


def switch(*parts: tuple[float, object]):
    """A weapon track made of others by frame: [(from frame, track), ...]."""
    def at(pose: Pose, f: float) -> np.ndarray:
        cur = parts[0][1]
        for f0, tr in parts:
            if f >= f0:
                cur = tr
        return cur(pose, f)
    return at


def _key4(keys, f):
    if f <= keys[0][0]:
        return keys[0][1]
    for (f0, a), (f1, b) in zip(keys, keys[1:]):
        if f <= f1:
            t = ease((f - f0) / max(f1 - f0, 1e-9))
            m = np.eye(4)
            m[:3, :3] = slerp(a[:3, :3], b[:3, :3], t)
            m[:3, 3] = a[:3, 3] * (1 - t) + b[:3, 3] * t
            return m
    return keys[-1][1]


def thrown(start: np.ndarray, end_pos, frames: float, spin_axis=(1, 0, 0), turns: float = 1.0, lift: float = 0.0):
    """A weapon track for an object let go at frame 0 from `start` (4x4): it travels to `end_pos` in `frames`
    frames along a parabola `lift` units high (0: a straight drop under gravity), turning `turns` times."""
    start = np.asarray(start, float)
    p0, p1 = start[:3, 3], np.asarray(end_pos, float)

    def at(pose: Pose, f: float) -> np.ndarray:
        t = min(max(f / max(frames, 1e-9), 0.0), 1.0)
        p = p0 + (p1 - p0) * (t * t if lift == 0 else t)
        if lift:
            p = p + UP * lift * 4 * t * (1 - t)
        m = np.eye(4)
        m[:3, :3] = axis_angle(spin_axis, 360 * turns * t) @ start[:3, :3]
        m[:3, 3] = p
        return m
    return at


def drop(start: np.ndarray, end: np.ndarray, frames: float, spin_axis=None, extra_turns: int = 0):
    """A weapon track for an object let go at frame 0 at `start` (4x4) that falls into `end` (4x4) at `frames`,
    gaining speed (the position goes as t squared), turning from one to the other (plus `extra_turns` about
    `spin_axis`), and stays there."""
    start, end = np.asarray(start, float), np.asarray(end, float)

    def at(pose: Pose, f: float) -> np.ndarray:
        t = min(max(f / max(frames, 1e-9), 0.0), 1.0)
        m = np.eye(4)
        m[:3, :3] = slerp(start[:3, :3], end[:3, :3], t)
        if extra_turns and spin_axis is not None:
            m[:3, :3] = axis_angle(spin_axis, 360 * extra_turns * t) @ m[:3, :3]
        m[:3, 3] = start[:3, 3] + (end[:3, 3] - start[:3, 3]) * t * t
        return m
    return at


def frame(r, p) -> np.ndarray:
    """A 4x4 from a rotation and a position."""
    return _mat(np.asarray(r, float), np.asarray(p, float))


def pointing(z_dir, at, x_hint=(1.0, 0.0, 0.0)) -> np.ndarray:
    """A 4x4 whose local +z runs along `z_dir`, its origin at `at` (a weapon's frame)."""
    z = unit(z_dir)
    x = np.asarray(x_hint, float) - np.dot(x_hint, z) * z
    x = unit(x) if np.linalg.norm(x) > 1e-6 else unit(np.cross([0, 1.0, 0], z))
    return _mat(np.column_stack([x, np.cross(z, x), z]), at)


def after(track, f0: float):
    """`track` with its clock starting at frame `f0`."""
    return lambda pose, f: track(pose, f - f0)


# -- clips -------------------------------------------------------------------------------------------------

def blend(a: Pose, b: Pose, t: float) -> Pose:
    return Pose(a.rig, a.root * (1 - t) + b.root * t, [slerp(x, y, t) for x, y in zip(a.local, b.local)])


def keyed_pose(keys: list[tuple[float, Pose]], f: float, linear: bool = False) -> Pose:
    if f <= keys[0][0]:
        return keys[0][1].copy()
    for (f0, a), (f1, b) in zip(keys, keys[1:]):
        if f <= f1:
            t = (f - f0) / max(f1 - f0, 1e-9)
            return blend(a, b, t if linear else ease(t))
    return keys[-1][1].copy()


@dataclass
class Clip:
    """A body clip and the weapon track that goes with it, sampled at 15 frames a second."""
    body: list                        # [(root (3 ints), [(x, y, z) per track])]
    weapon: list | None = None        # [((x, y, z), [(x, y, z)])]
    about: str = ""

    def frames(self) -> int:
        return len(self.body)

    def as_json(self) -> dict:
        out = {"body": {"key": 0, "frames": [list(p) + [v for r in rots for v in r] for p, rots in self.body]}}
        if self.weapon is not None:
            out["weapon"] = {"key": 0, "frames": [list(p) + list(rots[0]) for p, rots in self.weapon]}
        return out


def natural_neck(head: int, limit: float = 50, speed: float = 8):
    """Per-clip anatomy guard, in degrees from rest / per 15 fps frame.

    Applied after authored acting and before the weapon track. Deliberate
    mechanical gags such as Pez opt out; root flips remain untouched.
    """
    previous = None
    def apply(p, f):
        nonlocal previous
        rest, wanted = p.rig.pose().local[head], p.local[head]
        angle = math.degrees(math.acos(np.clip((np.trace(rest.T @ wanted)-1)/2,-1,1)))
        if angle > limit:
            wanted = slerp(rest,wanted,limit/angle)
        if previous is not None:
            step = math.degrees(math.acos(np.clip((np.trace(previous.T @ wanted)-1)/2,-1,1)))
            if step > speed:
                wanted = slerp(previous,wanted,speed/step)
        p.local[head] = wanted
        previous = wanted.copy()
        return p
    return apply


def clip(keys: list[tuple[float, Pose]], frames: int, weapon=None, extra=None, linear: bool = False,
         about: str = "") -> Clip:
    """Sample key poses (or `keys(f) -> Pose`) into a clip of `frames` frames; `extra(pose, f)` may change each sampled pose (a shake);
    `weapon(pose, f)` gives the weapon's 4x4 in model space each frame (`held`, `placed`, `thrown`, `switch`)."""
    body, wpn = [], []
    prev = None
    wprev = (0, 0, 0)
    for f in range(frames):
        p = keys(f) if callable(keys) else keyed_pose(keys, f, linear)
        if extra is not None:
            p = extra(p, f) or p
        rots = []
        for i, r in enumerate(p.local):
            a = angles(r, prev[i] if prev else (0, 0, 0))
            if prev is None:
                a = tuple((v + 2048) % 4096 - 2048 for v in a)
            else:                         # a half turn from the last frame is -2048, not 2048: the step must fit 12 bits
                a = tuple(v - 4096 if v - w == 2048 else v for v, w in zip(a, prev[i]))
            rots.append(a)
        prev = rots
        body.append((tuple(int(round(v)) for v in p.root), rots))
        if weapon is not None:
            w = weapon(p, f)
            a = angles(w[:3, :3], wprev)
            if not wpn:
                a = tuple((v + 2048) % 4096 - 2048 for v in a)
            else:
                a = tuple(v - 4096 if v - u == 2048 else v for v, u in zip(a, wprev))
            wprev = a
            wpn.append((tuple(int(round(v)) for v in w[:3, 3]), [a]))
    return Clip(body, wpn if weapon is not None else None, about)


# -- the look file -----------------------------------------------------------------------------------------

def write(out: Path, who: str, slot: str, effect: str, clips: dict[int, Clip] | None = None,
          model: dict[int, Clip] | None = None, intro: int | None = None, script: str | None = None,
          about: str = "", meshes: dict[int, dict] | None = None) -> Path:
    """The look file `mod/limits/<file>.toml` [snap."<slot>"] look = ... points at (fs7.snaps)."""
    data: dict = {"version": 1, "who": who, "slot": slot, "effect": effect.upper()}
    if about:
        data["about"] = about
    if clips:
        data["clips"] = {str(i): c.as_json() for i, c in sorted(clips.items())}
    if model:
        data["model"] = {str(i): c.as_json() for i, c in sorted(model.items())}
    if intro is not None:
        data["intro"] = intro
    if script is not None:
        data["script"] = script
    if meshes:
        data["meshes"] = {f"{at:#x}": m for at, m in sorted(meshes.items())}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # one frame per line: readable diffs, no indentation bloat
    text = json.dumps(data, separators=(",", ":"))
    text = text.replace("],[", "],\n[")
    out.write_text(text + "\n")
    return out


# -- looking at it -------------------------------------------------------------------------------------------

def preview(rig: Rig, c: Clip, out: Path, frames: list[int] | None = None, yaws=(0, 60, 120, 200),
            size=(220, 260), title: str = "", weapon: int = 0, close: bool = True, pitch: float = 6.0) -> Path:
    """A sheet of the clip on the installed model: each of `frames` (a row) from each of `yaws`."""
    import tempfile
    from dataclasses import replace

    from cameo_kit import preview as kit_preview
    from fs7 import battlemodel as bm
    m = replace(rig.model, sections=list(rig.model.sections))
    slots = m.animation_slots()
    m.sections[slots[0]] = bm.Animation(0, c.body, len(c.body)).encode()
    if c.weapon is not None:
        m.sections[slots[52]] = bm.Animation(0, c.weapon, len(c.weapon)).encode()
    with tempfile.TemporaryDirectory() as tmp:
        glb = bm.export(m, Path(tmp), weapon=weapon, glb=True)
        frames = frames if frames is not None else list(range(0, c.frames(), max(1, c.frames() // 6)))
        return kit_preview(glb, out, "anim00", frames, yaws=yaws, size=size, title=title, close=close, pitch=pitch)


# -- new geometry: the effect's own meshes (T322) -------------------------------------------------------------

def mesh_json(soup, like=None, note: str = "", *, combat_body: bool = False) -> dict:
    """A look file's mesh (fs7.snaps `meshes`) from a cameo_kit.Soup in the effect mesh's own frame (FF7 units,
    y down): flat-coloured (gouraud) triangles, paired into quads where they share an edge and its colours."""
    from fs7 import battlemodel as bm
    tris = []
    pos = np.rint(soup.pos).astype(int)
    col = np.clip(np.rint(soup.col), 0, 255).astype(int)
    for t in range(len(pos)):
        c = tuple((tuple(int(v) for v in pos[t, k]), tuple(int(v) for v in col[t, k])) for k in range(3))
        if len({p for p, _ in c}) == 3:
            tris.append(("color", 0, c))
    # Body props are culled and sorted by the combat renderer, like imported bones.
    m = bm.build_mesh(tris, like, min_cos=bm.QUAD_FOLD if combat_body else None)
    raw = m.encode()
    return {"hex": raw.hex(), "vertices": len(m.vertices), "polygons": len(m.polys), "bytes": len(raw),
            **({"about": note} if note else {})}


def effect_meshes(effect: str):
    """FF7's meshes in MAGIC/<effect>.BIN (base disc): [(offset, bytes, Mesh)] (fs7.snapkit.meshes)."""
    from fs7 import config, snapkit
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        return snapkit.meshes(d.read(f"MAGIC/{effect.upper()}.BIN"))
    finally:
        d.close()


# -- flat cards: signs, covers, notes, as polygons ----------------------------------------------------------

# a 3 x 5 block font: each glyph is rectangles (x0, y0, x1, y1) on a grid 3 wide, 5 high, y up
FONT = {
    "A": [(0, 0, 1, 4), (2, 0, 3, 4), (0, 4, 3, 5), (1, 2, 2, 3)], "B": [(0, 0, 1, 5), (1, 4, 2.6, 5), (1, 2, 2.6, 3), (1, 0, 2.6, 1), (2.3, 3, 3, 4), (2.3, 1, 3, 2)],
    "C": [(0, 0, 1, 5), (1, 4, 3, 5), (1, 0, 3, 1)], "D": [(0, 0, 1, 5), (1, 4, 2.4, 5), (1, 0, 2.4, 1), (2, 1, 3, 4)],
    "E": [(0, 0, 1, 5), (1, 4, 3, 5), (1, 2, 2.5, 3), (1, 0, 3, 1)], "F": [(0, 0, 1, 5), (1, 4, 3, 5), (1, 2, 2.5, 3)],
    "G": [(0, 0, 1, 5), (1, 4, 3, 5), (1, 0, 3, 1), (2, 1, 3, 2.5), (1.6, 2, 3, 2.8)], "I": [(1, 0, 2, 5), (0, 4, 3, 5), (0, 0, 3, 1)],
    "J": [(2, 1, 3, 5), (0, 0, 3, 1), (0, 1, 1, 2)], "K": [(0, 0, 1, 5), (1, 2, 2, 3), (2, 3, 3, 5), (2, 0, 3, 2)],
    "L": [(0, 0, 1, 5), (1, 0, 3, 1)], "M": [(0, 0, 1, 5), (2, 0, 3, 5), (1, 3, 2, 4.4)], "N": [(0, 0, 1, 5), (2, 0, 3, 5), (1, 2.2, 2, 3.8)],
    "O": [(0, 0, 1, 5), (2, 0, 3, 5), (1, 4, 2, 5), (1, 0, 2, 1)], "R": [(0, 0, 1, 5), (1, 4, 2.6, 5), (1, 2, 2.6, 3), (2.2, 3, 3, 4.2), (2, 0, 3, 2)],
    "S": [(0, 2, 1, 5), (1, 4, 3, 5), (1, 2, 3, 3), (2, 0, 3, 2), (0, 0, 2, 1)], "T": [(1, 0, 2, 4), (0, 4, 3, 5)],
    "U": [(0, 0, 1, 5), (2, 0, 3, 5), (1, 0, 2, 1)], "V": [(0, 1.5, 1, 5), (2, 1.5, 3, 5), (0.8, 0, 2.2, 1.6)],
    "Y": [(0, 3, 1, 5), (2, 3, 3, 5), (1, 0, 2, 3.2)], "Z": [(0, 4, 3, 5), (0, 0, 3, 1), (1, 2, 2, 3), (2, 3, 3, 4), (0, 1, 1, 2)],
    "0": [(0, 0, 1, 5), (2, 0, 3, 5), (1, 4, 2, 5), (1, 0, 2, 1)], "1": [(1, 0, 2, 5), (0.3, 3.8, 1, 4.6), (0.3, 0, 2.7, 0.8)],
    "$": [(0, 2, 1, 4.2), (0, 3.5, 3, 4.2), (0, 2, 3, 2.7), (2, 0.8, 3, 2.7), (0, 0.8, 3, 1.5), (1.2, 0, 1.8, 5)],
    ".": [(1, 0, 2, 1)], " ": [],
}


def text_rects(text: str, x: float, y: float, h: float, gap: float = 0.8) -> list[tuple[float, float, float, float]]:
    """Rectangles spelling `text` in the block font, `h` high, its bottom left at (x, y) (y up)."""
    s = h / 5
    out = []
    for ch in text.upper():
        for x0, y0, x1, y1 in FONT.get(ch, []):
            out.append((x + x0 * s, y + y0 * s, x + x1 * s, y + y1 * s))
        x += (3 + gap) * s
    return out


def text_width(text: str, h: float, gap: float = 0.8) -> float:
    return len(text) * (3 + gap) * h / 5 - gap * h / 5


def card_mesh(shapes: list, like, plane: str = "xy", flip: bool | None = None):
    """A flat card for an effect mesh that faces the camera: `shapes` are (colour, points) polygons of 3 or 4
    points in the card's (u, v), u right and v up, in FF7 units; `plane` the mesh's plane ("xy": u = x, v = -y;
    "xz": u = x, v = z). Drawn later in the list = on top: each later shape is lifted a little towards the
    viewer (the PS1 sorts by depth). One-sided, wound as most of `like`'s polygons are (`flip` overrides)."""
    from fs7 import battlemodel as bm
    if flip is None and like is not None:
        V = np.array(like.vertices, float)
        nz = []
        for p in like.polys:
            a, b, c = (V[i] for i in p.v[:3])
            n = np.cross(b - a, c - a)
            nz.append(n[2] if plane == "xy" else n[1])
        flip = float(np.sum(np.sign(nz))) > 0       # an unflipped card faces -z ("xy") or -y ("xz")
    verts, polys = [], []
    for k, (col, pts) in enumerate(shapes):
        lift = 2.0 * k
        base = len(verts)
        for u, v in pts:
            if plane == "xy":
                verts.append((int(round(u)), int(round(-v)), int(round(lift if not flip else -lift))))
            else:
                verts.append((int(round(u)), int(round(lift if not flip else -lift)), int(round(v))))
        idx = list(range(base, base + len(pts)))
        if len(pts) == 4:                      # (a, b, c, d) around: PSX quad order a, b, d, c
            q = (idx[0], idx[1], idx[3], idx[2])
            if flip:
                q = (q[1], q[0], q[3], q[2])
            polys.append(bm.Poly("cq", q, rgb=(tuple(col),) * 4, code=0x38))
        else:
            t = tuple(idx) if not flip else (idx[0], idx[2], idx[1])
            polys.append(bm.Poly("ct", t, rgb=(tuple(col),) * 3, code=0x30))
    m = bm.Mesh(verts, polys, like.pages if like is not None else (0x20, 0, 0, 0))
    raw = m.encode()
    return {"hex": raw.hex(), "vertices": len(verts), "polygons": len(polys), "bytes": len(raw)}


def recoloured(like, colour_of) -> dict:
    """An effect mesh with its geometry kept and every polygon flat-coloured by `colour_of(polygon, k)` (r, g, b):
    a ray or a streak in another colour. Textured polygons become flat ones, which grows them; refused by
    snapkit.put_mesh if it no longer fits."""
    from fs7 import battlemodel as bm
    polys = []
    for k, p in enumerate(like.polys):
        quad = len(p.v) == 4
        c = tuple(colour_of(p, k))
        polys.append(bm.Poly("cq" if quad else "ct", p.v, rgb=(c,) * len(p.v), code=p.code if p.kind in ("cq", "ct") else (0x38 if quad else 0x30)))
    m = bm.Mesh(like.vertices, polys, like.pages)
    raw = m.encode()
    return {"hex": raw.hex(), "vertices": len(m.vertices), "polygons": len(polys), "bytes": len(raw)}


def rect(col, x0, y0, x1, y1):
    return (col, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


# -- motion audit (T400) -------------------------------------------------------------------------------------

STEP_LIMIT = 30.0        # degrees a bone may turn between two 15 fps frames before it reads as a pop (outside a blow)
HOLD_FRAMES = 3          # frames in which no bone turns: a frozen statue (sliding, if the root moves)


def motion_audit(look: dict, limit: float = STEP_LIMIT, hold: int = HOLD_FRAMES) -> list[dict]:
    """Per clip of a look file (its `clips`, then its model-slot `model` clips): the largest bone turn between two
    frames, the frames over `limit` (frame, bone, degrees), runs of `hold`+ frames where no bone turns (start,
    length; a statue, or a slide if the root travels), and for container clips the turn across the seam from the previous entry. Rotations are compared
    as matrices, so an Euler wrap that lands on the same orientation costs nothing and a long-way turn shows."""
    from fs7 import battlemodel as bm

    def rots(fr):
        return [bm.rotation(fr[3 + 3 * b:6 + 3 * b]) for b in range((len(fr) - 3) // 3)]

    def turn(a, b):
        return math.degrees(math.acos(float(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))

    out, prev = [], None
    groups = [("clips", k, c) for k, c in sorted((look.get("clips") or {}).items(), key=lambda kv: int(kv[0]))]
    groups += [("model", k, c) for k, c in (look.get("model") or {}).items()]
    for group, key, c in groups:
        fr = c["body"]["frames"]
        R = [rots(f) for f in fr]
        over, steps, still, run = [], [], [], 0
        for i in range(1, len(fr)):
            per = [turn(a, b) for a, b in zip(R[i - 1], R[i])]
            steps.append(max(per))
            over += [(i, bone, round(d)) for bone, d in enumerate(per) if d > limit]
            moved = max(per) >= 0.3          # the root alone moving is a statue sliding, not life
            if moved:
                if run >= hold:
                    still.append((i - run, run))
                run = 0
            else:
                run += 1
        if run >= hold:
            still.append((len(fr) - 1 - run, run))
        seam = None
        if group == "clips":
            if prev is not None:
                seam = round(max(turn(a, b) for a, b in zip(prev, R[0])))
            prev = R[-1]
        out.append({"group": group, "key": key, "frames": len(fr), "max_step": round(max(steps or [0])),
                    "over": over, "holds": still, "seam": seam})
    return out


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "audit":
    import json as _json
    for _path in sys.argv[2:]:
        for _r in motion_audit(_json.loads(Path(_path).read_text())):
            print(Path(_path).name, _r["group"], _r["key"], f"{_r['frames']} f, max {_r['max_step']} deg, "
                  f"{len(_r['over'])} turns > {STEP_LIMIT:.0f}, holds {_r['holds']}, seam {_r['seam']}")


# -- smooth acting on top of FF7's clips (T392, Mikola 2026-11-18: "check all character animations in all snaps,
# make sure they are smooth and consistent with the movement") --------------------------------------------------

def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def offsets(ff7: list[Pose], mine: list[Pose]) -> list[list[np.ndarray]]:
    """Per frame, per bone: the acting on top of FF7's pose, as the local rotation O with mine = O @ FF7's."""
    return [[m @ f.T for m, f in zip(pm.local, pf.local)] for pm, pf in zip(mine, ff7)]


def smooth_offsets(seq: list[list[np.ndarray]], start=None, end=None, speed: float = 12.0,
                   skip: tuple[int, ...] = ()) -> list[list[np.ndarray]]:
    """The acting offsets of a run of frames (several clips back to back) limited to `speed` degrees a frame per
    bone, both ways: forward from `start` (the offsets of the frame before the run; None: as the run begins) and
    back from `end` (the frame after it; None: as it ends). FF7's own motion, root path and hit clock are not
    touched: only how fast the acting on top of it may change, so a clip blends in from the pose before it and
    out to the one after it instead of popping. Bones in `skip` keep their offsets (props that appear on cue)."""
    n = len(seq)
    if n == 0:
        return seq
    bones = len(seq[0])
    out = [list(f) for f in seq]

    def limit(prev, want):
        a = _angle(prev, want)
        return want if a <= speed else slerp(prev, want, speed / a)
    for b in range(bones):
        if b in skip or b == 0:
            continue
        prev = start[b] if start is not None else out[0][b]
        for f in range(n):
            out[f][b] = prev = limit(prev, out[f][b])
        if end is not None:
            nxt = end[b]
            for f in range(n - 1, -1, -1):
                out[f][b] = nxt = limit(nxt, out[f][b])
    return out


def apply_offsets(ff7: list[Pose], offs: list[list[np.ndarray]]) -> list[Pose]:
    return [Pose(f.rig, f.root.copy(), [o @ l for o, l in zip(of, f.local)]) for f, of in zip(ff7, offs)]


def motion_issues(ff7: list[Pose], mine: list[Pose], speed: float = 12.0, skip: tuple[int, ...] = (),
                  slack: float = 1.0) -> list[tuple[int, int, float]]:
    """(frame, bone, degrees) wherever the acting on top of FF7's clip changes faster than `speed` (+ `slack`)
    degrees in one frame: the pops, wrap-arounds and snaps a look must not add."""
    offs = offsets(ff7, mine)
    bad = []
    for f in range(1, len(offs)):
        for b in range(1, len(offs[f])):
            if b in skip:
                continue
            a = _angle(offs[f - 1][b], offs[f][b])
            if a > speed + slack:
                bad.append((f, b, round(a, 1)))
    return bad
