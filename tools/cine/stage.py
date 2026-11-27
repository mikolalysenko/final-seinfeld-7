"""Blender side of `fs7 cine render` (docs/FMV.md "Cine"): stage one cut of a movie and render it.

    blender -b --factory-startup -P tools/cine/stage.py -- job.json

A cut is a Python file, `mod/movies/cine/<MOVIE>/<cut>.py`, with a literal `CUT = {...}` (shot,
frames, plate: read by fs7 without Blender) and a `build(c)` that stages it through the `Stage`
below: actors (rigged cast models, tools/cine/rig.py), props, a camera and lights, all keyed on
movie frames. Nothing is left to Blender's own interpolation or constraints: the stage works
every frame out itself (poses blended bone by bone, hands and feet solved onto their targets,
props carried on bones) and keys the result, so what a cut says is what a frame shows, and a
cut can ask where a hand or a blade tip is at any frame (`actor.where`, `prop.point`).

Conventions. Metres, z up. A character faces -y at yaw 0 (yaw turns it anticlockwise seen from
above: 90 faces +x). Its left is +x. Pose turns are about the character's own axes, in degrees,
right-handed: `("x", 20)` bows a bone forward, `("z", 20)` turns it to the character's left,
`("y", 20)` rolls it clockwise seen from the front (the left side drops). The rest pose is a
T-pose, arms along ±x.

Output, in the job's `out` folder:
    color/NNNN.png   the frame (movie frame number), RGBA over a transparent film
    stage.json       per frame: flash, exposure and the points a cut asked to track; timings
    scene.blend      the staged scene
"""
import importlib.util
import json
import math
import os
import sys
import time

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fingerprint  # noqa: E402  (tools/cine/fingerprint.py: a cast model's part fingerprints)
import look  # noqa: E402  (tools/cine/look.py: the canonical look's texture retouches)
sys.path.pop(0)

AXES = {"x": Vector((1, 0, 0)), "y": Vector((0, 1, 0)), "z": Vector((0, 0, 1))}
SIDES = (("L", 1.0), ("R", -1.0))


def log(*a):
    print("cine:", *a, flush=True)


# ---- time ------------------------------------------------------------------------------------

def _bounce_out(t):
    n1, d1 = 7.5625, 2.75
    if t < 1 / d1:
        return n1 * t * t
    if t < 2 / d1:
        t -= 1.5 / d1
        return n1 * t * t + 0.75
    if t < 2.5 / d1:
        t -= 2.25 / d1
        return n1 * t * t + 0.9375
    t -= 2.625 / d1
    return n1 * t * t + 0.984375


def ease_fn(kind):
    if callable(kind):
        return kind
    if kind in (None, "smooth"):
        return lambda t: t * t * (3 - 2 * t)
    if kind == "linear":
        return lambda t: t
    if kind == "in":            # slow start (accelerating: a fall)
        return lambda t: t * t
    if kind == "out":           # fast start, settling (an impact, a stop)
        return lambda t: 1 - (1 - t) * (1 - t)
    if kind == "in3":
        return lambda t: t * t * t
    if kind == "out3":
        return lambda t: 1 - (1 - t) ** 3
    if kind == "hold":          # stay on the previous key until this one
        return lambda t: 0.0 if t < 1 else 1.0
    # -- Disney spacing curves (opt-in: existing cuts use only the kinds above) --
    if kind in ("snap", "out4"):          # brisk whip launch, long cushioned settle
        return lambda t: 1 - (1 - t) ** 4
    if kind in ("whip", "in4"):           # deep anticipation hold, explosive launch
        return lambda t: t ** 4
    if kind in ("in_out3", "ease3"):      # stronger slow-in / slow-out (longer moving holds)
        return lambda t: 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2
    if kind == "in_out4":                 # snappy hold-accent-hold
        return lambda t: 8 * (t ** 4) if t < 0.5 else 1 - ((-2 * t + 2) ** 4) / 2
    if kind in ("overshoot", "back_out"): # follow-through settle past target (~10%)
        return lambda t: 1 + 2.70158 * ((t - 1) ** 3) + 1.70158 * ((t - 1) ** 2)
    if kind == "overshoot_soft":          # restrained settle (~4%, solemn/dramatic beats)
        return lambda t: 1 + 2.0 * ((t - 1) ** 3) + 1.0 * ((t - 1) ** 2)
    if kind == "overshoot_big":           # broad comic overshoot (~20%)
        return lambda t: 1 + 3.6 * ((t - 1) ** 3) + 2.6 * ((t - 1) ** 2)
    if kind in ("antic", "back_in"):      # anticipation pull-back before launching (~10%)
        return lambda t: 2.70158 * (t ** 3) - 1.70158 * (t ** 2)
    if kind == "antic_soft":              # subtle pull-back (~4%)
        return lambda t: 2.0 * (t ** 3) - 1.0 * (t ** 2)
    if kind in ("antic_overshoot", "back"):  # pull-back, brisk travel, overshoot settle
        c2 = 1.70158 * 1.525
        return lambda t: (((2 * t) ** 2 * ((c2 + 1) * 2 * t - c2)) / 2 if t < 0.5
                          else (((2 * t - 2) ** 2 * ((c2 + 1) * (2 * t - 2) + c2) + 2) / 2))
    if kind == "pop":                     # lively snap with brief gentle rebound
        return lambda t: 1 - ((1 - t) ** 3) * math.cos(t * math.pi * 1.5)
    if kind == "elastic":                 # crisp comic quiver/twang settle
        return lambda t: 0.0 if t <= 0 else (1.0 if t >= 1 else 1.0 - (2 ** (-8 * t)) * math.cos(t * math.pi * 3.5))
    if kind == "bounce":                  # damped impact bounce
        return _bounce_out
    if kind == "spline":                  # handled by Track.at (fallback smoothstep if called directly)
        return lambda t: t * t * (3 - 2 * t)
    raise ValueError(f"unknown ease {kind!r}")


def _hermite_basis(u):
    u2 = u * u
    u3 = u2 * u
    return (2 * u3 - 3 * u2 + 1, u3 - 2 * u2 + u, -2 * u3 + 3 * u2, u3 - u2)


def _qlog(q):
    """Unit quaternion -> rotation vector (axis * angle) along the shortest arc."""
    q = q if q.w >= 0.0 else -q
    axis, angle = q.to_axis_angle()
    return axis * angle if angle > 1e-8 else Vector((0.0, 0.0, 0.0))


def _qexp(v):
    """Rotation vector (axis * angle) -> unit quaternion."""
    ang = v.length
    return Quaternion(v / ang, ang) if ang > 1e-8 else Quaternion()


def qslerp(qa, qb, t):
    """Shortest-arc slerp; extrapolates cleanly for t < 0 (anticipation) or t > 1 (overshoot)."""
    if 0.0 <= t <= 1.0:
        return qa.slerp(qb, t)
    q2 = qb if qa.dot(qb) >= 0.0 else -qb
    r = _qlog(qa.conjugated() @ q2)
    return (qa @ _qexp(r * t)).normalized()


def _qspline(q0, q1, q2, q3, f0, f1, f2, f3, u):
    """C1-continuous cubic Hermite spline on unit quaternions (BCH tangent space)."""
    h00, h10, h01, h11 = _hermite_basis(u)
    dt = f2 - f1
    r12 = _qlog(q1.conjugated() @ q2)
    if q0 is not None:
        r01 = _qlog(q0.conjugated() @ q1)
        m0 = ((r01 + r12) / (f2 - f0)) * dt
    else:
        m0 = Vector((0.0, 0.0, 0.0))
    if q3 is not None:
        r23 = _qlog(q2.conjugated() @ q3)
        w1 = ((r12 + r23) / (f3 - f1)) * dt
        m1 = w1 + 0.5 * r12.cross(w1)
    else:
        m1 = Vector((0.0, 0.0, 0.0))
    return (q1 @ _qexp(r12 * h01 + m0 * h10 + m1 * h11)).normalized()


def _vlerp(a, b, t):
    if 0.0 <= t <= 1.0:
        return a.lerp(b, t)
    return a + (b - a) * t


def _vspline(v0, v1, v2, v3, f0, f1, f2, f3, u):
    h00, h10, h01, h11 = _hermite_basis(u)
    dt = f2 - f1
    m0 = ((v2 - v0) / (f2 - f0)) * dt if v0 is not None else v1 * 0.0
    m1 = ((v3 - v1) / (f3 - f1)) * dt if v3 is not None else v1 * 0.0
    return v1 * h00 + m0 * h10 + v2 * h01 + m1 * h11


def _num_spline(prev, a, b, nxt, u):
    h00, h10, h01, h11 = _hermite_basis(u)
    f1, v1, _ = a
    f2, v2, _ = b
    dt = f2 - f1
    if isinstance(v1, (int, float)):
        m0 = ((v2 - prev[1]) / (f2 - prev[0])) * dt if prev is not None else 0.0
        m1 = ((nxt[1] - v1) / (nxt[0] - f1)) * dt if nxt is not None else 0.0
        return h00 * v1 + h10 * m0 + h01 * v2 + h11 * m1
    out = []
    for i in range(len(v1)):
        m0 = ((v2[i] - prev[1][i]) / (f2 - prev[0])) * dt if prev is not None else 0.0
        m1 = ((nxt[1][i] - v1[i]) / (nxt[0] - f1)) * dt if nxt is not None else 0.0
        out.append(h00 * v1[i] + h10 * m0 + h01 * v2[i] + h11 * m1)
    return tuple(out)


class Track:
    """Keys of anything that blends: numbers, tuples of numbers, quaternions (via `mix`)."""

    def __init__(self, mix=None, spline=None):
        self.keys = []          # (frame, value, ease into this key)
        self.mix = mix or lerp
        self.spline = spline if spline is not None else (_num_spline if mix is None else None)

    def key(self, frame, value, ease=None):
        self.keys = [k for k in self.keys if k[0] != frame] + [(frame, value, ease)]
        self.keys.sort(key=lambda k: k[0])
        return self

    def __bool__(self):
        return bool(self.keys)

    def span(self, frame):
        """(a, b, t): the keys around `frame` and the eased position between them."""
        ks = self.keys
        if frame <= ks[0][0]:
            return ks[0], ks[0], 0.0
        for a, b in zip(ks, ks[1:]):
            if frame <= b[0]:
                t = (frame - a[0]) / (b[0] - a[0])
                return a, b, ease_fn(b[2])(t)
        return ks[-1], ks[-1], 0.0

    def last_hold_at_or_before(self, frame):
        """Frame of the latest `hold` key <= `frame`, or None (keeps overlap from bleeding across cuts)."""
        found = None
        for f, _, ease in self.keys:
            if f > frame:
                break
            if ease == "hold":
                found = f
        return found

    def at(self, frame):
        ks = self.keys
        if frame <= ks[0][0]:
            return ks[0][1]
        if frame >= ks[-1][0]:
            return ks[-1][1]
        for i in range(len(ks) - 1):
            a, b = ks[i], ks[i + 1]
            if frame <= b[0]:
                if frame == a[0]:
                    return a[1]
                if frame == b[0]:
                    return b[1]
                u = (frame - a[0]) / (b[0] - a[0])
                if b[2] == "spline" and self.spline is not None:
                    prev = ks[i - 1] if i > 0 and a[2] == "spline" else None
                    nxt = ks[i + 2] if i + 2 < len(ks) and ks[i + 2][2] == "spline" else None
                    return self.spline(prev, a, b, nxt, u)
                t = ease_fn(b[2])(u)
                if t == 0.0:
                    return a[1]
                if t == 1.0:
                    return b[1]
                return self.mix(a[1], b[1], t)
        return ks[-1][1]


def lerp(a, b, t):
    if isinstance(a, (int, float)):
        return a + (b - a) * t
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def vec(p):
    return Vector((float(p[0]), float(p[1]), float(p[2])))


def rot_zxy(yaw=0.0, pitch=0.0, roll=0.0):
    """A body's rotation: yaw about z, then pitch about its own x (forward = nose down), then
    roll about its own y."""
    return (Matrix.Rotation(math.radians(yaw), 4, "Z") @ Matrix.Rotation(math.radians(pitch), 4, "X")
            @ Matrix.Rotation(math.radians(roll), 4, "Y"))


# ---- poses -----------------------------------------------------------------------------------

def expand_pose(pose, bones):
    """{bone or bone family: turns} -> {bone: [(axis vector, degrees)]}; a name without .L/.R
    covers both sides, mirrored (turns about y and z flip on the right)."""
    out = {}
    extra = {}
    for name, turns in pose.items():
        if name.startswith("_"):
            extra[name] = turns
            continue
        if name in bones:
            out[name] = [(_axis(a), d) for a, d in turns]
        elif f"{name}.L" in bones:
            for s, sign in SIDES:
                if f"{name}.{s}" in pose:
                    continue            # an explicit side wins
                out[f"{name}.{s}"] = [(_axis(a, sign), d) for a, d in turns]
        else:
            raise KeyError(f"pose names no bone {name!r}")
    return out, extra


def _axis(a, sign=1.0):
    v = AXES[a].copy() if isinstance(a, str) else vec(a)
    if sign < 0:                 # mirror in x: a rotation's axis is a pseudovector
        v = Vector((v.x, -v.y, -v.z))
    return v


class Skeleton:
    """The rig's rest pose and plain forward kinematics on it (no depsgraph)."""

    def __init__(self, arm):
        self.names = [b.name for b in arm.data.bones]            # parents come first
        self.parent = {b.name: b.parent.name if b.parent else None for b in arm.data.bones}
        self.rest = {b.name: b.matrix_local.copy() for b in arm.data.bones}
        self.length = {b.name: b.length for b in arm.data.bones}
        self.rel = {n: (self.rest[self.parent[n]].inverted() @ self.rest[n]) if self.parent[n] else self.rest[n]
                    for n in self.names}

    def identity(self):
        return {n: Quaternion() for n in self.names}, Vector((0, 0, 0))

    def fk(self, basis, move, upto=None):
        """Posed bone matrices in armature space. `move`: the hips' shift in armature units."""
        P = {}
        for n in self.names:
            par = self.parent[n]
            q = (P[par] @ self.rel[n]) if par else self.rel[n].copy()
            m = q @ basis[n].to_matrix().to_4x4()
            if par is None:
                m = Matrix.Translation(move) @ m
            P[n] = m
            if n == upto:
                break
        return P

    def solve(self, pose):
        """A pose (character-space turns, parents first) -> (basis quaternions, hips shift in
        fractions of the height)."""
        turns, extra = expand_pose(pose, self.names)
        basis, _ = self.identity()
        P = {}
        for n in self.names:
            par = self.parent[n]
            q = (P[par] @ self.rel[n]) if par else self.rel[n].copy()
            r = Quaternion()
            for axis, deg in turns.get(n, ()):
                r = Quaternion(axis, math.radians(deg)) @ r
            qr = q.to_quaternion()
            basis[n] = qr.conjugated() @ r @ qr
            P[n] = q @ basis[n].to_matrix().to_4x4()
        return basis, vec(extra.get("_shift", (0, 0, 0)))

    def aim(self, basis, move, bone, direction):
        """Turn `bone` (keeping its twist) so it points along `direction` (armature space)."""
        P = self.fk(basis, move, upto=bone)
        cur = (P[bone].to_3x3() @ Vector((0, 1, 0))).normalized()
        r = cur.rotation_difference(direction.normalized())
        new = r @ P[bone].to_quaternion()
        par = self.parent[bone]
        q = ((P[par] @ self.rel[bone]) if par else self.rel[bone]).to_quaternion()
        basis[bone] = q.conjugated() @ new

    def reach(self, basis, move, end, target, hint):
        """Two-bone IK: the joint at the head of `end` (a hand or a foot) goes to `target`,
        the middle joint bends toward `hint` (all armature space). Changes `basis`."""
        lower = self.parent[end]
        upper = self.parent[lower]
        P = self.fk(basis, move, upto=upper)
        s = P[upper].to_translation()
        l1, l2 = self.length[upper], self.length[lower]
        to = target - s
        d = max(min(to.length, (l1 + l2) * 0.999), abs(l1 - l2) * 1.001 + 1e-6)
        n = to.normalized() if to.length > 1e-9 else Vector((0, 0, -1))
        a = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
        h = math.sqrt(max(l1 * l1 - a * a, 0.0))
        side = hint - n * hint.dot(n)
        if side.length < 1e-6:
            side = n.orthogonal()
        elbow = s + n * a + side.normalized() * h
        self.aim(basis, move, upper, elbow - s)
        self.aim(basis, move, lower, (s + n * d) - elbow)


    def apply_layer(self, basis, move, pose_delta, weight=1.0):
        """Compose additive character-space turns and hips shift onto `basis`/`move` in place."""
        if not pose_delta or weight == 0.0:
            return move
        turns, extra = expand_pose(pose_delta, self.names)
        if "_shift" in extra:
            move = move + vec(extra["_shift"]) * (weight * 1.0)
        if not turns:
            return move
        P = {}
        for n in self.names:
            par = self.parent[n]
            q = (P[par] @ self.rel[n]) if par else self.rel[n].copy()
            t = turns.get(n)
            if t:
                r = Quaternion()
                for axis, deg in t:
                    r = Quaternion(axis, math.radians(deg * weight)) @ r
                qr = q.to_quaternion()
                basis[n] = (qr.conjugated() @ r @ qr) @ basis[n]
            P[n] = q @ basis[n].to_matrix().to_4x4()
        return move


def mix_pose(a, b, t):
    (qa, ma), (qb, mb) = a, b
    return {n: qslerp(qa[n], qb[n], t) for n in qa}, _vlerp(ma, mb, t)


def spline_pose(prev, a, b, nxt, u):
    f1, (q1, m1), _ = a
    f2, (q2, m2), _ = b
    f0, q0, m0 = (prev[0], prev[1][0], prev[1][1]) if prev is not None else (None, None, None)
    f3, q3, m3 = (nxt[0], nxt[1][0], nxt[1][1]) if nxt is not None else (None, None, None)
    qs = {n: _qspline(q0[n] if q0 is not None else None, q1[n], q2[n], q3[n] if q3 is not None else None,
                      f0, f1, f2, f3, u) for n in q1}
    mv = _vspline(m0, m1, m2, m3, f0, f1, f2, f3, u)
    return qs, mv


def _window_weight(frame, first, last, fade):
    if first is not None and frame < first:
        return 0.0
    if last is not None and frame > last:
        return 0.0
    w = 1.0
    if fade and fade > 0.0:
        if first is not None and frame < first + fade:
            u = (frame - first) / fade
            w = min(w, u * u * (3 - 2 * u))
        if last is not None and frame > last - fade:
            u = (last - frame) / fade
            w = min(w, u * u * (3 - 2 * u))
    return w


# ---- actors ----------------------------------------------------------------------------------

class Actor:
    def __init__(self, stage, name, path, height, head=None, canon=None):
        self.stage, self.name, self.height = stage, name, height
        canon = canon or {}
        self.overrides = {}                             # what this cut changes of the canonical character, and why
        self.missing_heads = []
        with bpy.data.libraries.load(path, link=False) as (frm, to):
            saved = list(frm.objects)
            to.objects = list(saved)
        new = [o for o in to.objects if o is not None]
        self.arm = next(o for o in new if o.type == "ARMATURE")
        self.meshes = [o for o in new if o.type == "MESH"]
        # what this model is, part by part (tools/cine/fingerprint.py), for the cut's record
        self.model = os.path.abspath(path)
        named = [(n, o) for n, o in zip(saved, to.objects) if o is not None and o.type == "MESH"]
        self.parts = fingerprint.of_objects(path, self.arm, named)
        # the character's canonical look (its recipe's "movie": {"look": ...}): the same retouch in every movie
        self.look = {k: v for k, v in (canon.get("look") or {}).items() if k in dict(named)}
        self.look_done = look.apply(self.arm, dict(named), self.look, float(canon.get("height") or height))
        for o in new:
            stage.scene.collection.objects.link(o)
            o.name = f"{name} {o.name}"
        model_h = self.model_h = float(self.arm.get("cine_height", 2.0))
        floor = float(self.arm.get("cine_floor", -1.0))
        self.scale = height / model_h
        # armature space -> the character's own space (metres, feet at z = 0)
        self.fit = Matrix.Translation((0, 0, -floor * self.scale)) @ Matrix.Scale(self.scale, 4)
        self.heads = {o.name.split("head.", 1)[1]: o for o in self.meshes if "head." in o.name}
        self.skel = Skeleton(self.arm)
        self.place_keys = Track()                       # (x, y, z, yaw, pitch, roll)
        self.pose_keys = Track(mix_pose, spline_pose)
        self.reaches = {}                               # end bone -> Track of (target, hint, weight, arc)
        self.aims = {}                                  # bone -> Track of (target or None, weight)
        self.head_keys = Track()
        self.default_head = arm.get("cine_primary") if (arm := self.arm).get("cine_primary") in self.heads \
            else (sorted(self.heads) or [None])[0]
        self.head_keys.key(-10 ** 6, self._head(head) if head else self.default_head, "hold")
        self.pivot = Vector((0, 0, 0))                  # pitch and roll turn about this point (character space)
        self.morphs = {}                                # shape name -> Track of its strength (0-1)
        self.squash_keys = Track()                      # vertical squash & stretch (0 = none; +stretch, -squash)
        self._layers = []                               # (fn, first, last, fade) additive pose layers before IK
        self._root_layers = []                          # (fn, first, last, fade) additive root offsets
        self._overlaps = []                             # ({bone: delay}, spring, first, last, fade)
        self._cache = {}
        self._solving = {}
        for pb in self.arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
        self.arm.rotation_mode = "QUATERNION"
        self.materials0 = self._materials()

    def _materials(self):
        """Each material's node set-up (not its textures): to tell when a cut changes the look."""
        return {m.name: fingerprint.material_hash(m, images=False) for o in self.meshes for m in o.data.materials if m}

    def override(self, what, why):
        """Declare that this cut shows the character other than its canonical definition, and why:
        `what` is "height", "material" (a cut's own shader: under water, dissolving), "outfit" or
        "head". `fs7 cine check` flags a difference that is not declared."""
        self.overrides[what] = why
        return self

    # -- keys ----------------------------------------------------------------------------------
    def place(self, frame, pos=None, yaw=None, pitch=None, roll=None, ease=None):
        """Where the character stands (its feet) and how its whole body is turned."""
        prev = self.place_keys.at(frame) if self.place_keys else (0, 0, 0, 0, 0, 0)
        v = list(prev)
        if pos is not None:
            v[:3] = [float(x) for x in pos]
        for i, a in ((3, yaw), (4, pitch), (5, roll)):
            if a is not None:
                v[i] = float(a)
        self.place_keys.key(frame, tuple(v), ease)
        self._cache.clear()
        return self

    def pose(self, frame, pose, ease=None, **changes):
        """Key a whole-body pose: a name from the stage's library or a dict; keyword changes
        replace bones' turns (`head=[("x", 20)]`); `_shift=(0, 0, -0.2)` moves the hips, in
        fractions of the character's height (so a pose fits every build)."""
        p = self.stage.pose(pose, **changes)
        self.pose_keys.key(frame, self.skel.solve(p), ease)
        self._cache.clear()
        return self

    def reach(self, end, frame, target, hint=None, weight=1.0, ease=None, arc=None):
        """From here on `end`'s joint (hand.L, foot.R: the wrist, the ankle) goes to `target`:
        a world point, or a function of the frame returning one. `hint`: where the elbow or
        knee points, in the character's space. `weight` blends from the keyed pose (0) to the
        target (1) between keys. `arc`: optional (dx, dy, dz) world-space midpoint bulge along
        the move into this key (zero at both endpoints)."""
        default = (0.4 if end.endswith("L") else -0.4, 0.3, -1.0) if "hand" in end else (0.0, -1.0, 0.1)
        val = (target, vec(hint or default), float(weight)) if arc is None else (target, vec(hint or default), float(weight), vec(arc))
        self.reaches.setdefault(end, Track(_mix_reach)).key(frame, val, ease)
        self._cache.clear()
        return self

    def aim(self, bone, frame, target, weight=1.0, ease=None):
        """Point `bone` (a hand along its fingers, the head's top) at a world point."""
        self.aims.setdefault(bone, Track(_mix_reach)).key(frame, (target, Vector((0, 0, 0)), float(weight)), ease)
        self._cache.clear()
        return self

    def squash(self, frame, amount, ease=None):
        """Volume-preserving squash & stretch about the feet (0 = normal, +0.06 = stretch tall,
        -0.06 = squash low and wide)."""
        self.squash_keys.key(frame, float(amount), ease)
        self._cache.clear()
        return self

    def layer(self, fn, first=None, last=None, fade=0.0):
        """Add a procedural pose delta layer `fn(frame) -> pose dict` (same bone-turn syntax plus
        optional `_shift`), evaluated before IK so hand/foot reaches keep exact contacts."""
        self._layers.append((fn, first, last, float(fade)))
        self._cache.clear()
        return self

    def root_layer(self, fn, first=None, last=None, fade=0.0):
        """Add a procedural root delta `fn(frame) -> (dx, dy, dz, dyaw, dpitch, droll)`."""
        self._root_layers.append((fn, first, last, float(fade)))
        self._cache.clear()
        return self

    def overlap(self, delays, spring=0.0, first=None, last=None, fade=0.0):
        """Follow-through & overlapping action: delay specific bones (or bone families like
        'forearm', 'hand', 'head') by float frames relative to the main pose track, with optional
        `spring` overshoot on stops. Evaluated before IK so reaches still lock onto targets."""
        expanded = {}
        for name, d in delays.items():
            if not d:
                continue
            if name in self.skel.names:
                expanded[name] = float(d)
            elif f"{name}.L" in self.skel.names:
                for s, _ in SIDES:
                    if f"{name}.{s}" not in delays:
                        expanded[f"{name}.{s}"] = float(d)
            else:
                raise KeyError(f"overlap names no bone {name!r}")
        if expanded:
            self._overlaps.append((expanded, float(spring), first, last, float(fade)))
            self._cache.clear()
        return self

    def head(self, frame, variant):
        self.head_keys.key(frame, self._head(variant), "hold")
        return self

    def morph(self, name, fn):
        """A shape the head can take, so one head does the acting: a jaw that drops, a cheek
        that fills. `fn(p)` gets every vertex of the head as an (N, 3) numpy array, in metres
        from the tip of the nose (x to the character's left, y back into the head, z up), and
        returns how far each moves at full strength (N, 3, metres). It becomes a shape key on
        every head the model has; `morph_key(frame, name, strength)` plays it."""
        import numpy as np
        nose = np.array(self.arm.get("cine_nose") or self.skel.rest["head"].to_translation(), np.float32)
        for o in self.heads.values():
            me = o.data
            if not me.shape_keys:
                o.shape_key_add(name="Basis")
            n = len(me.vertices)
            co = np.empty(n * 3, np.float32)
            me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            move = np.asarray(fn((co - nose) * self.scale), np.float32) / self.scale
            key = o.shape_key_add(name=name)
            key.data.foreach_set("co", (co + move).ravel())
            key.value = 0.0
        self.morphs[name] = Track()
        return self

    def morph_key(self, frame, name, strength, ease=None):
        """How far a `morph` shape is in at `frame` (0 = the head as modelled, 1 = all of it)."""
        self.morphs[name].key(frame, float(strength), ease)
        return self

    def _head(self, variant):
        """A head the model has; one it lacks (not generated yet, or a blocking model with its
        own head) falls back to its first, with a note in the cut's record."""
        if variant in self.heads:
            return variant
        self.missing_heads.append(variant)
        self.stage.notes.setdefault("missing heads", []).append(f"{self.name}: {variant}")
        log(f"{self.name} has no head {variant!r} (has {', '.join(sorted(self.heads)) or 'none'}): using its default")
        return self.default_head

    # -- every frame ---------------------------------------------------------------------------
    def _fit_at(self, frame):
        if not self.squash_keys:
            return self.fit
        s = self.squash_keys.at(frame)
        if abs(s) < 1e-6:
            return self.fit
        sy = max(0.55, 1.0 + s)
        sx = 1.0 / math.sqrt(sy)
        return Matrix.Diagonal((sx, sx, sy, 1.0)) @ self.fit

    def root(self, frame):
        """Character space -> world at `frame`."""
        x, y, z, yaw, pitch, roll = self.place_keys.at(frame) if self.place_keys else (0, 0, 0, 0, 0, 0)
        if self._root_layers:
            for fn, first, last, fade in self._root_layers:
                w = _window_weight(frame, first, last, fade)
                if w <= 0.0:
                    continue
                d = fn(frame)
                if d:
                    x += d[0] * w
                    y += d[1] * w
                    z += d[2] * w
                    yaw += d[3] * w
                    pitch += d[4] * w
                    roll += d[5] * w
        piv = Matrix.Translation(self.pivot)
        return (Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(yaw), 4, "Z") @ piv
                @ Matrix.Rotation(math.radians(pitch), 4, "X") @ Matrix.Rotation(math.radians(roll), 4, "Y")
                @ piv.inverted())

    def state(self, frame):
        """(root matrix, basis quaternions, hips shift, posed bone matrices in armature space)."""
        if frame in self._cache:
            return self._cache[frame]
        if frame in self._solving:
            # a target of this actor's own reach asked where the actor is (a prop on its head,
            # held in its hands): answer with the pose before any reach
            return self._solving[frame]
        root = self.root(frame)
        if self.pose_keys:
            basis, move = self.pose_keys.at(frame)
            basis = dict(basis)
        else:
            basis, move = self.skel.identity()
        if self._overlaps and self.pose_keys:
            hold = self.pose_keys.last_hold_at_or_before(frame)
            floor = hold if hold is not None else -1e9
            for delays, spring, first, last, fade in self._overlaps:
                w = _window_weight(frame, first, last, fade)
                if w <= 0.0:
                    continue
                cache_lag = {}
                for bone, d in delays.items():
                    f_lag = max(frame - d, floor)
                    if f_lag not in cache_lag:
                        cache_lag[f_lag] = self.pose_keys.at(f_lag)[0]
                    q_lag = cache_lag[f_lag][bone]
                    if spring > 0.0 and f_lag > floor + 1e-4:
                        f_prev = max(f_lag - min(d, 1.5), floor)
                        if f_prev not in cache_lag:
                            cache_lag[f_prev] = self.pose_keys.at(f_prev)[0]
                        q_prev = cache_lag[f_prev][bone]
                        vel = _qlog(q_prev.conjugated() @ q_lag)
                        q_lag = (q_lag @ _qexp(vel * spring)).normalized()
                    basis[bone] = q_lag if w >= 1.0 else qslerp(basis[bone], q_lag, w)
        if self._layers:
            for fn, first, last, fade in self._layers:
                w = _window_weight(frame, first, last, fade)
                if w <= 0.0:
                    continue
                delta = fn(frame)
                if delta:
                    move = self.skel.apply_layer(basis, move, delta, w)
        move = move * self.model_h                   # fractions of the height -> armature units
        fit = self._fit_at(frame)
        to_arm = (root @ fit).inverted()
        self._solving[frame] = (root, basis, move, self.skel.fk(basis, move))
        try:
            return self._solve(frame, root, basis, move, to_arm)
        finally:
            del self._solving[frame]

    def _solve(self, frame, root, basis, move, to_arm):
        for end, track in self.reaches.items():
            target, hint, w, *_ = track.at(frame)
            if w <= 0 or target is None:
                continue
            t = vec(target(frame) if callable(target) else target)
            solved = dict(basis)
            self.skel.reach(solved, move, end, to_arm @ t, hint)
            for n in (self.skel.parent[end], self.skel.parent[self.skel.parent[end]]):
                basis[n] = basis[n].slerp(solved[n], min(w, 1.0))
        for bone, track in self.aims.items():
            target, _, w, *_ = track.at(frame)
            if w <= 0 or target is None:
                continue
            t = vec(target(frame) if callable(target) else target)
            solved = dict(basis)
            P = self.skel.fk(solved, move, upto=bone)
            self.skel.aim(solved, move, bone, (to_arm @ t) - P[bone].to_translation())
            basis[bone] = basis[bone].slerp(solved[bone], min(w, 1.0))
        P = self.skel.fk(basis, move)
        self._cache[frame] = (root, basis, move, P)
        return self._cache[frame]

    def bone(self, frame, bone):
        """The space `bone` carries at `frame`: its origin at the bone's head, its axes the
        character's own (x left, -y forward, z up) as the bone has turned them, in metres. A
        prop keyed `on=(actor, "head")` at (0, -0.12, 0.08) sits in front of the face."""
        root, _, _, P = self.state(frame)
        rest = self.skel.rest[bone]
        head = Matrix.Translation(rest.to_translation())
        return root @ self._fit_at(frame) @ P[bone] @ rest.inverted() @ head @ Matrix.Scale(1.0 / self.scale, 4)

    def face(self, left=0.0, forward=0.0, up=0.0):
        """A point by the face, as coordinates in the head's carried space (for a prop keyed
        `on=(actor, "head")`, or `where(frame, "head", local=...)`): measured from the tip of
        the nose, in metres, to the character's left, forward and up. The lips are about
        `face(0, -0.02, -0.045)` on these heads."""
        nose = self.arm.get("cine_nose")
        rest = self.skel.rest["head"].to_translation()
        base = (Vector(nose) - rest) * self.scale if nose else Vector((0, -0.11, 0.1))
        return (base.x + left, base.y - forward, base.z + up)

    def where(self, frame, bone, along=0.0, offset=(0, 0, 0), local=(0, 0, 0)):
        """A world point on `bone` at `frame`: `along` 0 = its head, 1 = its tail; `local`
        metres in the bone's carried space (x left, -y forward, z up, turning with the bone);
        `offset` metres in the character's root space."""
        root, _, _, P = self.state(frame)
        p = P[bone] @ Vector((0, self.skel.length[bone] * along, 0))
        out = (root @ self._fit_at(frame) @ p) + root.to_3x3() @ vec(offset)
        if any(local):
            out = out + self.bone(frame, bone).to_3x3() @ vec(local)
        return out

    def bake(self, frames):
        arm = self.arm
        shown = None
        for f in frames:
            root, basis, move, _ = self.state(f)
            m = root @ self._fit_at(f)
            loc, rot, scl = m.decompose()
            arm.location, arm.rotation_quaternion, arm.scale = loc, rot, scl
            for path in ("location", "rotation_quaternion", "scale"):
                arm.keyframe_insert(path, frame=f)
            for pb in arm.pose.bones:
                pb.rotation_quaternion = basis[pb.name]
                pb.keyframe_insert("rotation_quaternion", frame=f)
            hips = arm.pose.bones[self.skel.names[0]]
            hips.location = self.skel.rest[hips.name].to_3x3().inverted() @ move
            hips.keyframe_insert("location", frame=f)
            for name, track in self.morphs.items():
                if track:
                    for o in self.heads.values():
                        kb = o.data.shape_keys.key_blocks[name]
                        kb.value = track.at(f)
                        kb.keyframe_insert("value", frame=f)
            want = self.head_keys.at(f)
            if want != shown:
                for name, o in self.heads.items():
                    o.hide_render = o.hide_viewport = name != want
                    o.keyframe_insert("hide_render", frame=f)
                    o.keyframe_insert("hide_viewport", frame=f)
                shown = want


def _mix_reach(a, b, t):
    ta, ha, wa = a[0], a[1], a[2]
    tb, hb, wb = b[0], b[1], b[2]
    arc = b[3] if len(b) > 3 else None
    w = max(0.0, min(1.0, wa + (wb - wa) * t))
    if ta is None or (wa <= 0 and wb > 0):
        return tb, hb, w
    if tb is None or (wb <= 0 and wa > 0):
        return ta, ha, w
    bump = arc * math.sin(math.pi * max(0.0, min(1.0, t))) if arc is not None else None
    if callable(ta) or callable(tb):
        fa = ta if callable(ta) else (lambda f, p=ta: p)
        fb = tb if callable(tb) else (lambda f, p=tb: p)
        if bump is not None:
            return (lambda f: _vlerp(vec(fa(f)), vec(fb(f)), t) + bump), _vlerp(ha, hb, t), w
        return (lambda f: _vlerp(vec(fa(f)), vec(fb(f)), t)), _vlerp(ha, hb, t), w
    p = _vlerp(vec(ta), vec(tb), t)
    if bump is not None:
        p = p + bump
    return tuple(p), _vlerp(ha, hb, t), w


# ---- props -----------------------------------------------------------------------------------

class Prop:
    """A mesh that rides in a space: the world, an actor (its root) or one of its bones."""

    def __init__(self, stage, obj):
        self.stage, self.obj = stage, obj
        self.keys = Track(self._mix, self._spline)
        self.points = {}
        self.show = Track()
        self.show.key(-10 ** 6, True, "hold")
        self.sizes = Track()
        obj.rotation_mode = "QUATERNION"

    @staticmethod
    def _mix(a, b, t):
        sa, pa, qa = a[0], a[1], a[2]
        sb, pb, qb = b[0], b[1], b[2]
        arc = b[3] if len(b) > 3 else None
        if sa != sb:
            raise ValueError("a prop can't blend between two spaces: key it in both at the change, with ease='hold'")
        p = _vlerp(pa, pb, t)
        if arc is not None:
            p = p + arc * math.sin(math.pi * max(0.0, min(1.0, t)))
        return sa, p, qslerp(qa, qb, t)

    @staticmethod
    def _spline(prev, a, b, nxt, u):
        f1, s1, p1, q1 = a[0], a[1][0], a[1][1], a[1][2]
        f2, s2, p2, q2 = b[0], b[1][0], b[1][1], b[1][2]
        arc = b[1][3] if len(b[1]) > 3 else None
        if s1 != s2:
            raise ValueError("a prop can't blend between two spaces: key it in both at the change, with ease='hold'")
        ok0 = prev is not None and prev[1][0] == s1
        ok3 = nxt is not None and nxt[1][0] == s1
        f0, p0, q0 = (prev[0], prev[1][1], prev[1][2]) if ok0 else (None, None, None)
        f3, p3, q3 = (nxt[0], nxt[1][1], nxt[1][2]) if ok3 else (None, None, None)
        p = _vspline(p0, p1, p2, p3, f0, f1, f2, f3, u)
        if arc is not None:
            p = p + arc * math.sin(math.pi * u)
        return s1, p, _qspline(q0, q1, q2, q3, f0, f1, f2, f3, u)

    def key(self, frame, pos=(0, 0, 0), rot=(0, 0, 0), on=None, aim=None, roll=0.0, ease=None, arc=None):
        """`on`: None (world), an Actor (its root space: feet at the origin, facing -y) or
        (Actor, bone) (the bone's carried space, `Actor.bone`). `rot`: degrees about x, y, z of
        that space, applied in that order; or `aim`: a point in that space the prop's +y
        points at, with `roll` degrees about that line (a blade's flat toward the camera).
        `arc`: optional (dx, dy, dz) midpoint bulge along the move into this key."""
        if aim is not None:
            q = (vec(aim) - vec(pos)).to_track_quat("Y", "Z") @ Quaternion((0, 1, 0), math.radians(roll))
        else:
            q = (Matrix.Rotation(math.radians(rot[2]), 3, "Z") @ Matrix.Rotation(math.radians(rot[1]), 3, "Y")
                 @ Matrix.Rotation(math.radians(rot[0]), 3, "X")).to_quaternion()
        space = on if on is None or isinstance(on, tuple) else (on, None)
        val = (space, vec(pos), q) if arc is None else (space, vec(pos), q, vec(arc))
        self.keys.key(frame, val, ease)
        return self

    def visible(self, frame, shown):
        self.show.key(frame, bool(shown), "hold")
        return self

    def size(self, frame, scale, ease=None):
        """The prop's size along its own x, y, z (1 = as built): a mouth that opens."""
        self.sizes.key(frame, tuple(float(v) for v in scale), ease)
        return self

    def matrix(self, frame):
        space, pos, q, *_ = self.keys.at(frame)
        local = Matrix.Translation(pos) @ q.to_matrix().to_4x4()
        if space is None:
            return local
        actor, bone = space
        return (actor.bone(frame, bone) if bone else actor.root(frame)) @ local

    def point(self, frame, name_or_local):
        """A world point on the prop at `frame`: a named point or prop-space coordinates."""
        p = self.points[name_or_local] if isinstance(name_or_local, str) else name_or_local
        return self.matrix(frame) @ vec(p)

    def at(self, name_or_local, offset=(0, 0, 0), of=None):
        """A reach target that follows the prop: `actor.reach("hand.R", f, opener.at("grip"))`.
        `offset` (metres) is in the space of actor `of` (so a wrist can sit behind the grip its
        hand closes on), or the world's."""
        off = vec(offset)
        if of is None:
            return lambda f: self.point(f, name_or_local) + off
        return lambda f: self.point(f, name_or_local) + of.root(f).to_3x3() @ off

    def bake(self, frames):
        shown = None
        for f in frames:
            loc, rot, _ = self.matrix(f).decompose()
            self.obj.location, self.obj.rotation_quaternion = loc, rot
            self.obj.keyframe_insert("location", frame=f)
            self.obj.keyframe_insert("rotation_quaternion", frame=f)
            if self.sizes:
                self.obj.scale = self.sizes.at(f)
                self.obj.keyframe_insert("scale", frame=f)
            want = self.show.at(f)
            if want != shown:
                self.obj.hide_render = not want
                self.obj.keyframe_insert("hide_render", frame=f)
                shown = want


def principled(name, color, roughness=0.5, metallic=0.0, emission=None, strength=0.0, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Roughness"].default_value = roughness
    b.inputs["Metallic"].default_value = metallic
    if emission:
        b.inputs["Emission Color"].default_value = (*emission, 1.0)
        b.inputs["Emission Strength"].default_value = strength
    if alpha < 1.0:
        b.inputs["Alpha"].default_value = alpha
        m.surface_render_method = "BLENDED"
    return m


def mesh_object(name, bm, materials, smooth=False):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in materials:
        me.materials.append(m)
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def lathe(bm, profile, segments=16, mat=0):
    """Revolve (radius, y) pairs about the y axis."""
    rings = []
    for r, y in profile:
        rings.append([bm.verts.new((r * math.cos(2 * math.pi * i / segments), y, r * math.sin(2 * math.pi * i / segments)))
                      for i in range(segments)])
    for a, b in zip(rings, rings[1:]):
        for i in range(segments):
            f = bm.faces.new((a[i], a[(i + 1) % segments], b[(i + 1) % segments], b[i]))
            f.material_index = mat
            f.smooth = True
    for ring, flip in ((rings[0], False), (rings[-1], True)):
        f = bm.faces.new(ring if flip else ring[::-1])
        f.material_index = mat


def build_opener(length=1.5, width=0.078, grip=0.24):
    """Newman's giant letter opener: +y runs from the pommel (y = 0) to the tip. A flat
    double-edged blade with a central ridge, a small oval guard and a wrapped grip, long enough
    for two hands. Points: pommel, grip (lower hand), grip2 (upper hand), guard, mid, tip."""
    bm = bmesh.new()
    steel = principled("opener steel", (0.62, 0.66, 0.72), roughness=0.3, metallic=0.75)
    brass = principled("opener brass", (0.72, 0.55, 0.22), roughness=0.35, metallic=1.0)
    wrap = principled("opener grip", (0.16, 0.07, 0.06), roughness=0.8)
    lathe(bm, [(0.0, -0.035), (0.026, -0.03), (0.032, -0.012), (0.022, 0.0)], mat=1)          # pommel
    lathe(bm, [(0.019, 0.0), (0.021, grip * 0.5), (0.018, grip)], mat=2)                      # grip
    g0 = grip
    lathe(bm, [(0.02, g0), (0.05, g0 + 0.006), (0.052, g0 + 0.018), (0.02, g0 + 0.026)], mat=1)   # guard
    b0, b1 = g0 + 0.026, length
    n = 14
    t_ridge, t_edge = 0.011, 0.0012
    rows = []
    for i in range(n + 1):
        u = i / n
        y = b0 + (b1 - b0) * u
        # a leaf shape: full width early, tapering to the point over the last third
        w = width / 2 * (min(1.0, 0.45 + u * 4.0) if u < 0.14 else 1.0 if u < 0.62 else max(0.0, 1 - ((u - 0.62) / 0.38) ** 1.6))
        tr = t_ridge * (1 - 0.75 * u)
        if i == n:
            rows.append([bm.verts.new((0, y, 0))])
        else:
            rows.append([bm.verts.new((-w, y, 0)), bm.verts.new((0, y, tr)), bm.verts.new((w, y, 0)),
                         bm.verts.new((0, y, -tr))])
    for a, b in zip(rows, rows[1:]):
        for i in range(4):
            if len(b) == 1:
                bm.faces.new((a[i], a[(i + 1) % 4], b[0]))
            else:
                bm.faces.new((a[i], a[(i + 1) % 4], b[(i + 1) % 4], b[i]))
    bm.faces.new(rows[0][::-1])
    o = mesh_object("letter opener", bm, [steel, brass, wrap])
    return o, {"pommel": (0, 0, 0), "grip": (0, grip * 0.3, 0), "grip2": (0, grip * 0.78, 0),
               "guard": (0, g0 + 0.013, 0), "mid": (0, (b0 + b1) / 2, 0), "tip": (0, length, 0)}


def build_envelope(w=0.19, h=0.125):
    """The last invitation: a cream envelope, face in the xz plane (thin along y), the flap's
    V on the +y side. Points: centre, top (the flap edge), left, right."""
    bm = bmesh.new()
    paper = principled("invitation", (0.93, 0.89, 0.78), roughness=0.75)
    flap = principled("invitation flap", (0.84, 0.78, 0.64), roughness=0.75)
    t = 0.004
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * w, v.co.y * t, v.co.z * h))
    # the flap: a shallow V laid on the back face
    y = t / 2 + 0.0006
    a, b, c = bm.verts.new((-w / 2, y, h / 2)), bm.verts.new((w / 2, y, h / 2)), bm.verts.new((0, y, -h * 0.08))
    f = bm.faces.new((a, c, b))
    f.material_index = 1
    o = mesh_object("invitation", bm, [paper, flap])
    return o, {"centre": (0, 0, 0), "top": (0, 0, h / 2), "left": (w / 2, 0, 0), "right": (-w / 2, 0, 0)}


def build_orb(radius=0.03, color=(0.45, 0.95, 0.8), strength=1.6):
    """The White Materia, the last postage-paid seal: a small glowing sphere."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=radius)
    o = mesh_object("seal", bm, [principled("seal", color, roughness=0.2, emission=color, strength=strength)], smooth=True)
    return o, {"centre": (0, 0, 0)}


def build_ribbon(length=0.3, width=0.045):
    """Susan's hair ribbon: a soft pink strip hanging along -z from its knot at the origin,
    its face to the sides (x)."""
    bm = bmesh.new()
    n = 8
    rows = []
    for i in range(n + 1):
        u = i / n
        z = -length * u
        y = 0.02 * math.sin(u * math.pi * 1.5)
        rows.append((bm.verts.new((0.004 * i, y - width / 2, z)), bm.verts.new((0.004 * i, y + width / 2, z))))
    for a, b in zip(rows, rows[1:]):
        bm.faces.new((a[0], a[1], b[1], b[0])).smooth = True
    m = principled("ribbon", (0.95, 0.62, 0.68), roughness=0.6)
    m.use_backface_culling = False
    o = mesh_object("ribbon", bm, [m], smooth=True)
    return o, {"knot": (0, 0, 0), "end": (0, 0, -length)}


def build_pool(radius=1.2, color=(1.0, 0.86, 0.62), strength=2.5):
    """A pool of light on the floor (the xy plane): bright at the middle, fading to nothing at
    its rim. For a figure seen from far above in the dark."""
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, segments=48, radius=radius)
    m = bpy.data.materials.new("pool of light")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    obj = nt.nodes.new("ShaderNodeObjectInfo")
    sub = nt.nodes.new("ShaderNodeVectorMath")
    sub.operation = "SUBTRACT"
    length = nt.nodes.new("ShaderNodeVectorMath")
    length.operation = "LENGTH"
    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.interpolation_type = "SMOOTHSTEP"
    ramp.inputs["From Min"].default_value, ramp.inputs["From Max"].default_value = 0.0, radius
    ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = 1.0, 0.0
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(geo.outputs["Position"], sub.inputs[0])
    nt.links.new(obj.outputs["Location"], sub.inputs[1])
    nt.links.new(sub.outputs["Vector"], length.inputs[0])
    nt.links.new(length.outputs["Value"], ramp.inputs["Value"])
    nt.links.new(ramp.outputs["Result"], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    m.surface_render_method = "BLENDED"
    o = mesh_object("pool of light", bm, [m])
    o.visible_shadow = False
    return o, {"centre": (0, 0, 0)}


BUILDERS = {"opener": build_opener, "envelope": build_envelope, "orb": build_orb, "ribbon": build_ribbon,
            "pool": build_pool}


# ---- camera and lights -------------------------------------------------------------------------

class Camera:
    def __init__(self, stage):
        self.stage = stage
        self.keys = Track()             # pos(3) + target(3) + zoom + roll
        self.obj = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
        stage.scene.collection.objects.link(self.obj)
        stage.scene.camera = self.obj
        d = self.obj.data
        d.sensor_fit, d.sensor_width = "HORIZONTAL", 36.0
        d.clip_start, d.clip_end = 0.03, 500.0
        self.obj.rotation_mode = "QUATERNION"

    def key(self, frame, pos, target, zoom=None, roll=0.0, ease=None):
        """`zoom`: the projection distance in pixels of the 320-wide picture (FF7's field
        camera unit): 300 is a normal lens (56 degrees across), 600 a long one."""
        z = zoom if zoom is not None else (self.keys.at(frame)[6] if self.keys else 300.0)
        self.keys.key(frame, (*map(float, pos), *map(float, target), float(z), float(roll)), ease)
        return self

    def matrix(self, frame):
        v = self.keys.at(frame)
        pos, target = Vector(v[0:3]), Vector(v[3:6])
        q = (target - pos).to_track_quat("-Z", "Y")
        return Matrix.Translation(pos) @ q.to_matrix().to_4x4() @ Matrix.Rotation(math.radians(-v[7]), 4, "Z"), v[6]

    def project(self, frame, p):
        """A world point -> (x, y) in the 320 x 224 picture and its distance in front."""
        m, zoom = self.matrix(frame)
        c = m.inverted() @ vec(p)
        if abs(c.z) < 1e-9:
            return (0, 0, 0)
        return (160 + zoom * c.x / -c.z, 112 - zoom * c.y / -c.z, -c.z)

    def bake(self, frames):
        for f in frames:
            m, zoom = self.matrix(f)
            loc, rot, _ = m.decompose()
            self.obj.location, self.obj.rotation_quaternion = loc, rot
            self.obj.keyframe_insert("location", frame=f)
            self.obj.keyframe_insert("rotation_quaternion", frame=f)
            self.obj.data.lens = zoom * 36.0 / 320.0
            self.obj.data.keyframe_insert("lens", frame=f)


class Light:
    def __init__(self, obj):
        self.obj = obj
        self.energy = Track()
        self.pos = Track()

    def key(self, frame, energy=None, pos=None, ease=None):
        if energy is not None:
            self.energy.key(frame, float(energy), ease)
        if pos is not None:
            self.pos.key(frame, tuple(map(float, pos)), ease)
        return self

    def bake(self, frames):
        for f in frames:
            if self.energy:
                self.obj.data.energy = self.energy.at(f)
                self.obj.data.keyframe_insert("energy", frame=f)
            if self.pos:
                self.obj.location = self.pos.at(f)
                self.obj.keyframe_insert("location", frame=f)


# ---- the stage ---------------------------------------------------------------------------------

class Stage:
    def __init__(self, job):
        self.job = job
        self.first, self.last = job["frames"]
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.scene = bpy.context.scene
        self.actors, self.props, self.lights = {}, {}, []
        self.poses = dict(job.get("poses", {}))
        self.camera = Camera(self)
        self.flash_keys = Track()
        self.exposure_keys = Track()
        self.plate_keys = Track()
        self.opacity_keys = Track()
        self.tracked = {}
        self.frame_hooks = []
        self.sun_dir = None
        self.world = bpy.data.worlds.new("world")
        self.scene.world = self.world
        self.world.use_nodes = True
        self.ambient(0.5)
        self.notes = {}
        self.poses_used = set()             # library poses the cut asked for (its record: fs7 cine uses)
        self.prop_kinds = {}                # prop name -> what built it
        self.lights_used = []               # the light rig as staged (fs7 cine check compares adjacent cuts)
        self._canon = {}

    # -- cast ---------------------------------------------------------------------------------
    def canon(self, cast):
        """The cast member's canonical definition for the movies: its recipe's "movie" section
        (mod/movies/cast/<cast>.cine.json: height, look)."""
        if cast not in self._canon:
            path = os.path.join(self.job.get("recipes") or "", f"{cast}.cine.json")
            try:
                with open(path) as fh:
                    self._canon[cast] = dict(json.load(fh).get("movie") or {})
            except (OSError, ValueError):
                self._canon[cast] = {}
        return self._canon[cast]

    def actor(self, name, cast=None, height=None, head=None, why=None):
        """A rigged cast member on stage, as its canonical definition has it (height, look). A cut
        that needs another height gives it with `why` ("a child's-eye view"), which its record keeps;
        an undeclared difference is a lint problem (fs7 cine check)."""
        cast = cast or name
        canon = self.canon(cast)
        h0 = canon.get("height")
        if height is None:
            height = float(h0) if h0 is not None else 1.7
        path = f"{self.job['cast']}/{cast}.blend"
        a = Actor(self, name, path, float(height), head, canon)
        a.height_from = "canon" if h0 is not None and abs(float(height) - float(h0)) < 1e-6 else "cut"
        if a.height_from == "cut":
            a.overrides["height"] = why
        elif why:
            a.overrides["note"] = why
        self.actors[name] = a
        return a

    def pose(self, pose, **changes):
        if isinstance(pose, str):
            self.poses_used.add(pose)
            if pose not in self.poses:
                raise KeyError(f"no pose {pose!r} (have {', '.join(sorted(self.poses))})")
            pose = self.poses[pose]
        p = dict(pose)
        base = p.pop("_base", None)
        if base:
            p = {**self.pose(base), **p}
        p.update(changes)
        return p

    # what a movie's own prop builders are made with (below)
    principled, mesh_object, lathe = staticmethod(principled), staticmethod(mesh_object), staticmethod(lathe)

    def prop(self, kind, name=None, **kw):
        """A prop: one of the stage's own (`BUILDERS`: opener, envelope, orb, ribbon, pool), or
        a movie's own: a function `kind(stage, **kw)` in the cut's folder that models it and
        returns (object, {point name: prop-space coordinates}), so a movie's things are scripts
        beside its cuts and can be edited there."""
        obj, points = kind(self, **kw) if callable(kind) else BUILDERS[kind](**kw)
        p = Prop(self, obj)
        p.points = points
        if name:
            obj.name = name
        key = name or (kind.__name__ if callable(kind) else kind)
        self.props[key] = p
        self.prop_kinds[key] = f"{kind.__module__}.{kind.__name__}" if callable(kind) else kind
        return p

    # -- light --------------------------------------------------------------------------------
    def sun(self, az=30.0, el=50.0, strength=3.0, color=(1, 1, 1), angle=6.0):
        """Azimuth: the compass direction the light comes FROM (0 = from -y, the default
        camera side; 90 = from +x; 180 = from behind a character facing the camera)."""
        self.lights_used.append(["sun", round(float(az), 1), round(float(el), 1), round(float(strength), 3),
                                 [round(float(c), 3) for c in color]])
        o = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        self.scene.collection.objects.link(o)
        o.data.energy, o.data.color, o.data.angle = strength, color, math.radians(angle)
        a, e = math.radians(az), math.radians(el)
        frm = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = frm.to_track_quat("Z", "Y")      # a sun shines along its -z
        light = Light(o)
        self.lights.append(light)
        if self.sun_dir is None:
            self.sun_dir, self.sun_strength = frm, strength
        return light

    def ambient(self, strength=0.5, color=(1, 1, 1)):
        if hasattr(self, "lights_used"):
            self.lights_used = [x for x in self.lights_used if x[0] != "ambient"]
            self.lights_used.append(["ambient", round(float(strength), 3), [round(float(c), 3) for c in color]])
        bg = self.world.node_tree.nodes.get("Background")
        bg.inputs["Color"].default_value = (*color, 1.0)
        bg.inputs["Strength"].default_value = strength
        self.ambient_level = strength * (0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2])

    def lamp(self, pos, energy=100.0, color=(1, 1, 1), radius=0.3, kind="POINT", target=None, spot=45.0):
        self.lights_used.append(["lamp", kind, round(float(energy), 2), [round(float(c), 3) for c in color]])
        o = bpy.data.objects.new("lamp", bpy.data.lights.new("lamp", kind))
        self.scene.collection.objects.link(o)
        o.location = pos
        o.data.energy, o.data.color = energy, color
        o.data.shadow_soft_size = radius
        if kind == "SPOT":
            o.data.spot_size = math.radians(spot)
        if target is not None:
            o.rotation_mode = "QUATERNION"
            o.rotation_quaternion = (vec(pos) - vec(target)).to_track_quat("Z", "Y")
        light = Light(o)
        self.lights.append(light)
        return light

    def ground(self, z=0.0, size=4.0, color=(0.35, 0.36, 0.38)):
        """A plain visible floor (pose sheets, tests): cuts use `floor`, the plate is their ground."""
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=size / 2)
        o = mesh_object("ground", bm, [principled("ground", color, roughness=0.9)])
        o.location = (0, 0, z)
        return o

    def floor(self, z=0.0, size=30.0, strength=0.6):
        """A ground that shows only the shadows cast on it (the plate is the ground)."""
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=size / 2)
        m = bpy.data.materials.new("shadow catcher")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
        diff.inputs["Color"].default_value = (1, 1, 1, 1)
        rgb = nt.nodes.new("ShaderNodeShaderToRGB")
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        ramp = nt.nodes.new("ShaderNodeMapRange")
        sun_part = (self.sun_strength * max(self.sun_dir.z, 0.05) / math.pi) if self.sun_dir is not None else 1.0
        lit = self.ambient_level + sun_part
        ramp.inputs["From Min"].default_value = self.ambient_level + 0.15 * sun_part
        ramp.inputs["From Max"].default_value = lit * 0.92
        ramp.inputs["To Min"].default_value = strength
        ramp.inputs["To Max"].default_value = 0.0
        ramp.clamp = True
        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        dark = nt.nodes.new("ShaderNodeEmission")
        dark.inputs["Color"].default_value = (0, 0, 0.02, 1)
        dark.inputs["Strength"].default_value = 1.0
        mix = nt.nodes.new("ShaderNodeMixShader")
        outn = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(diff.outputs[0], rgb.inputs[0])
        nt.links.new(rgb.outputs[0], bw.inputs[0])
        nt.links.new(bw.outputs[0], ramp.inputs["Value"])
        nt.links.new(ramp.outputs["Result"], mix.inputs[0])
        nt.links.new(transp.outputs[0], mix.inputs[1])
        nt.links.new(dark.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], outn.inputs["Surface"])
        m.surface_render_method = "BLENDED"
        o = mesh_object("floor", bm, [m])
        o.location = (0, 0, z)
        o.visible_shadow = False
        return o

    # -- the picture --------------------------------------------------------------------------
    def flash(self, frame, amount, ease=None):
        """White-out over the whole picture, plate included (0-1), applied by fs7 after the render."""
        self.flash_keys.key(frame, float(amount), ease)

    def exposure(self, frame, gain, ease=None):
        """Brightness of the rendered cast against the plate (1 = as lit)."""
        self.exposure_keys.key(frame, float(gain), ease)

    def plate(self, frame, gain, ease=None):
        """Brightness of the plate (1 = as it is): the light coming up or going out behind the cast."""
        self.plate_keys.key(frame, float(gain), ease)

    def opacity(self, frame, amount, ease=None):
        """How solid everything rendered is over the plate (1 = as rendered, 0 = not there): a
        face coming up out of the dark, a title fading. Applied by fs7 after the render."""
        self.opacity_keys.key(frame, float(amount), ease)

    def each_frame(self, fn):
        """Call `fn(frame)` just before each frame renders: for what a key can't carry (a
        material's value, a flame's phase). The scene is already at that frame."""
        self.frame_hooks.append(fn)

    def movie_camera(self, first, last, unit=1.0 / 57.0, origin=(0.0, 0.0, 0.0)):
        """Key the camera on every frame from FF7's own camera blocks (the extraction's
        camera.bin, 40 bytes a frame; docs/FORMATS.md "Movie camera"): a field point p is at
        R p + T in the camera's space (x right, y down, z forward), so the camera stands at
        -R^T T looking along R's third row. `unit`: metres to a field unit; `origin`: the field
        point that is the stage's origin. Returns {frame: (position, forward, up, zoom)} in
        stage units, for placing things by it (something far off along a line of sight)."""
        import struct
        from pathlib import Path
        raw = (Path(self.job["out"]).parents[1] / "camera.bin").read_bytes()
        out = {}
        for f in range(first, last + 1):
            b = raw[f * 40:f * 40 + 40]
            r = [v / 4096.0 for v in struct.unpack_from("<9h", b, 0)]
            t = struct.unpack_from("<3i", b, 20)
            zoom = struct.unpack_from("<H", b, 36)[0]
            rows = (r[0:3], r[3:6], r[6:9])
            pos = Vector([(-(rows[0][i] * t[0] + rows[1][i] * t[1] + rows[2][i] * t[2]) - origin[i]) * unit for i in range(3)])
            fwd, up = Vector(rows[2]).normalized(), -Vector(rows[1]).normalized()
            q = fwd.to_track_quat("-Z", "Y")
            roll = math.degrees(math.atan2(up.dot(q @ Vector((1, 0, 0))), up.dot(q @ Vector((0, 1, 0)))))
            self.camera.key(f, pos=pos, target=pos + fwd, zoom=zoom, roll=roll, ease="linear")
            out[f] = (pos, fwd, up, zoom)
        return out

    def track(self, name, fn):
        """Record a world point per frame in stage.json, with where it lands in the picture."""
        self.tracked[name] = fn

    def note(self, key, value):
        self.notes[key] = value

    # -- rendering ----------------------------------------------------------------------------
    def frames(self):
        f = self.job.get("only") or list(range(self.first, self.last + 1, self.job.get("step", 1)))
        return [x for x in f if self.first <= x <= self.last]

    def used(self):
        """What the cut used, for its record (docs/FMV.md "Consistency and rework"): per actor the
        model, its part fingerprints and which head is on screen over which frames."""
        cast = {}
        rng = range(self.first, self.last + 1)
        for n, a in self.actors.items():
            heads = {}
            for f in rng:
                h = a.head_keys.at(f)
                runs = heads.setdefault(h, [])
                if runs and runs[-1][1] == f - 1:
                    runs[-1][1] = f
                else:
                    runs.append([f, f])
            shown = {f"head.{h}" for h in heads if h}
            used = {k: v for k, v in a.parts.items() if not k.startswith("head.") or k in shown}
            shown_look = {k: look.digest(v) for k, v in a.look.items() if k in used}
            now = a._materials()
            changed = sorted(k for k, v in now.items() if a.materials0.get(k) != v)
            cast[n] = {"cast": os.path.splitext(os.path.basename(a.model))[0], "model": a.model, "height": a.height,
                       "height_from": a.height_from, "parts": used, "look": shown_look,
                       "heads": {h: r for h, r in heads.items() if h}, "fingerprint": fingerprint.VERSION,
                       "overrides": a.overrides, "materials_changed": changed, "missing_heads": sorted(set(a.missing_heads))}
        return cast

    def finish(self):
        job, scene = self.job, self.scene
        if job.get("dry"):                  # only what the cut uses: no bake, no render
            write_stage(job, {"blender": bpy.app.version_string, "engine": "", "frames": [], "per_frame": {},
                              "notes": self.notes, "actors": {n: {"height": a.height, "heads": sorted(a.heads)}
                                                              for n, a in self.actors.items()},
                              "props": sorted(self.props), "timings": {"bake": 0, "render": 0, "per_frame": 0},
                              "inputs": {"cast": self.used(), "poses": sorted(self.poses_used),
                                         "props": self.prop_kinds, "lights": self.lights_used, "dry": True}})
            return
        frames = self.frames()
        t0 = time.time()
        for a in self.actors.values():
            a.bake(frames)
        for p in self.props.values():
            if not p.keys:
                raise RuntimeError(f"prop {p.obj.name} has no keys")
            p.bake(frames)
        self.camera.bake(frames)
        for li in self.lights:
            li.bake(frames)
        t_bake = time.time() - t0
        scene.render.fps = 15
        scene.frame_start, scene.frame_end = self.first, self.last
        scene.render.resolution_x, scene.render.resolution_y = job["size"]
        scene.render.resolution_percentage = 100
        scene.render.film_transparent = True
        engine = job.get("engine", "eevee")
        if engine == "cycles":
            scene.render.engine = "CYCLES"
            scene.cycles.samples = job.get("samples", 48)
            scene.cycles.use_denoising = True
            try:
                prefs = bpy.context.preferences.addons["cycles"].preferences
                prefs.compute_device_type = "METAL"
                prefs.get_devices()
                for d in prefs.devices:
                    d.use = True
                scene.cycles.device = "GPU"
            except Exception as e:
                log("cycles on the CPU:", e)
        else:
            scene.render.engine = "BLENDER_EEVEE"
            scene.eevee.taa_render_samples = job.get("samples", 32)
            for name, v in (("use_shadows", True), ("use_raytracing", True)):
                if hasattr(scene.eevee, name):
                    setattr(scene.eevee, name, v)
        try:
            scene.view_settings.view_transform = "Standard"
        except TypeError:
            pass
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        out = job["out"]
        per_frame = {}
        t1 = time.time()
        for f in frames:
            scene.frame_set(f)
            for hook in self.frame_hooks:
                hook(f)
            scene.render.filepath = f"{out}/color/{f:04d}.png"
            bpy.ops.render.render(write_still=True)
            per_frame[f] = {
                "flash": self.flash_keys.at(f) if self.flash_keys else 0.0,
                "exposure": self.exposure_keys.at(f) if self.exposure_keys else 1.0,
                "plate": self.plate_keys.at(f) if self.plate_keys else 1.0,
                "opacity": self.opacity_keys.at(f) if self.opacity_keys else 1.0,
                "points": {n: [round(v, 3) for v in (*fn(f), *self.camera.project(f, fn(f)))]
                           for n, fn in self.tracked.items()},
            }
        t_render = time.time() - t1
        if job.get("blend"):
            scene.frame_set(frames[0])
            bpy.context.preferences.filepaths.save_version = 0
            bpy.ops.wm.save_as_mainfile(filepath=job["blend"], compress=True)
        info = {"blender": bpy.app.version_string, "engine": scene.render.engine, "frames": frames,
                "per_frame": per_frame, "notes": self.notes,
                "actors": {n: {"height": a.height, "heads": sorted(a.heads)} for n, a in self.actors.items()},
                "props": sorted(self.props),
                "timings": {"bake": round(t_bake, 2), "render": round(t_render, 2),
                            "per_frame": round(t_render / max(len(frames), 1), 3)},
                "inputs": {"cast": self.used(), "poses": sorted(self.poses_used), "props": self.prop_kinds,
                           "lights": self.lights_used}}
        write_stage(job, info)
        log("done", json.dumps(info["timings"]))


# ---- what a cut read ---------------------------------------------------------------------------

class Reads:
    """Every file the cut's code opened for reading, every module it imported, every image and
    library Blender loaded, under the job's `roots` (the repo, $FS7_WORK) and outside its `skip`
    folders (the cut's own output, the cast models, which `Stage.used` reports by their parts).
    An audit hook sees Python's opens; Blender's own loads are read off bpy.data at the end."""

    def __init__(self, job):
        both = lambda rs: sorted({v.rstrip(os.sep) + os.sep for r in rs for v in (os.path.abspath(r), os.path.realpath(r))})
        self.roots, self.skip = both(job.get("roots", [])), both(job.get("skip", []))
        self.paths = set()
        self.on = False

    def hook(self, event, args):
        if not self.on or event != "open":
            return
        try:
            path, mode, flags = args
            if isinstance(path, int) or path is None:
                return
            if isinstance(mode, str) and any(ch in mode for ch in "wax+"):
                return
            if mode is None and isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                return
            self.note(path)
        except Exception:
            pass

    def note(self, path):
        if not path:
            return
        on, self.on = self.on, False             # realpath must not report itself
        try:
            p = os.path.abspath(os.fsdecode(path))
            real = os.path.realpath(p)
        finally:
            self.on = on
        if p.endswith(".pyc") or "__pycache__" in p:
            return
        if any(x.startswith(s) for s in self.skip for x in (p, real)):
            return
        if any(x.startswith(r) for r in self.roots for x in (p, real)):
            self.paths.add(p)

    def collect(self, job):
        self.on = False
        for m in list(sys.modules.values()):
            self.note(getattr(m, "__file__", None))
        for p in (job.get("script"), job.get("poses_file")):
            self.note(p)
        for im in bpy.data.images:
            if im.packed_file is None and im.filepath:
                self.note(bpy.path.abspath(im.filepath))
        for lib in bpy.data.libraries:
            self.note(bpy.path.abspath(lib.filepath))
        out = {}
        for p in sorted(self.paths):
            if os.path.isfile(p):
                import hashlib
                with open(p, "rb") as fh:
                    out[p] = hashlib.sha256(fh.read()).hexdigest()[:16]
        return out


READS = None


def write_stage(job, info):
    if READS is not None:
        info.setdefault("inputs", {})["files"] = READS.collect(job)
    with open(f"{job['out']}/stage.json", "w") as fh:
        json.dump(info, fh, indent=1)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    global READS
    job = json.loads(open(sys.argv[sys.argv.index("--") + 1]).read())
    for p in job.get("path", []):
        if p not in sys.path:
            sys.path.insert(0, p)
    READS = Reads(job)
    sys.addaudithook(READS.hook)
    READS.on = True
    if job.get("poses_file"):
        job["poses"] = load_module(job["poses_file"], "cine_poses").POSES
    cut = load_module(job["script"], "cine_cut")
    stage = Stage(job)
    cut.build(stage)
    stage.finish()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
