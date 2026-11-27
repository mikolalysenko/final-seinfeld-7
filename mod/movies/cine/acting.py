"""Faces that act on one head, shared by every movie's cuts (`import acting`: mod/movies/cine is
on a cut's path; docs/FMV.md "What JENOVA_E taught").

A cast member keeps one head for a whole movie and the head is deformed (tools/cine/stage.py
`actor.morph`): swapped heads are different sculpts and pop. `Face` gives a head a jaw that
talks, a mouth that smiles and the dark of an open mouth, from a few numbers read off the head
(metres from the tip of the nose: x to the character's left, y back into the head, z up).

A movie whose cuts (or their common.py) import this file goes stale when it changes (a cut's
digest follows the shared modules its folder imports).

Reading a face's numbers: the mouth is in the texture, not in the mesh, so a profile of the mesh
does not show it. Render the head level and close with small markers beside it at known heights
(`actor.face(side, 0, z)` on the head bone) and read the lip line, the corners and the chin off
the picture: Newman's first numbers, from the profile, put his mouth 2 cm too low.
"""
import math

# name -> where the face's parts are. mouth: the line of the lips (z) and how far behind the tip
# of the nose their surface is (y); chin: its underside (z); half: half the face's width at the
# mouth; corner: half the mouth's width.
FACES = {
    # newman.blend's `calm` head at 1.60 m, read off a marked close-up: the lip line 2.5 cm under the nose
    # tip, 8.8 cm wide, the chin's crease at 8 cm
    "newman": dict(mouth_z=-0.025, mouth_y=0.022, chin_z=-0.080, half=0.115, corner=0.044, jaw_drop=0.026),
    # jerry.blend's `neutral` head at 1.78 m (T278), read off a marked close-up (front and profile): the
    # lip line 5.4 cm under the nose tip and 2.2 cm behind it, 8.4 cm wide, the face 20.8 cm across
    # there, the chin's underside at 10.8 cm
    "jerry": dict(mouth_z=-0.054, mouth_y=0.022, chin_z=-0.108, half=0.104, corner=0.042, jaw_drop=0.03),
}


def _smooth(t):
    import numpy as np
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _mouth_disc(stage):
    """The dark inside an open mouth: a disc in the xz plane, one metre across, sized per frame."""
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, segments=24, radius=0.5)
    for v in bm.verts:
        v.co = (v.co.x, 0.0, v.co.y)
    m = stage.principled("mouth dark", (0.05, 0.012, 0.012), roughness=0.9)
    m.use_backface_culling = False
    o = stage.mesh_object("mouth", bm, [m])
    o.visible_shadow = False
    return o, {"centre": (0, 0, 0)}


class Face:
    """One head that talks and smiles.

        face = acting.Face(c, newman, "newman")
        face.say(57, 27)            # a line of 27 characters typed on from frame 57: the jaw works
        face.smile(472, 0.0); face.smile(486, 1.0)
        face.finish(range(first, last + 1))     # last: lays the open mouth's dark at the lips
    """

    def __init__(self, c, actor, who=None, **numbers):
        n = {**FACES.get(who or actor.name, {}), **numbers}
        self.n, self.actor = n, actor
        mz, cz, half, corner, drop = n["mouth_z"], n["chin_z"], n["half"], n["corner"], n["jaw_drop"]
        my = n["mouth_y"]

        def front(p):
            import numpy as np
            return (1 - _smooth((np.abs(p[:, 0]) - half * 0.6) / (half * 0.35))) * (1 - _smooth((p[:, 1] - 0.07) / 0.04))

        def jaw(p):
            """Everything under the line of the lips, in the front of the face, goes down and a
            little back: the jaw hinged open."""
            import numpy as np
            w = _smooth((mz - p[:, 2]) / 0.012) * front(p)
            return np.stack([0 * w, 0.004 * w, -drop * w], 1)

        def smile(p):
            """The corners of the mouth go up, out and back, the cheeks over them lift and the
            lower lids come up a little: a closed, satisfied smile."""
            import numpy as np
            x, y, z = p[:, 0], p[:, 1], p[:, 2]
            out = np.zeros_like(p)
            for side in (1.0, -1.0):
                d = np.sqrt(((x - side * corner) / 0.030) ** 2 + ((z - mz) / 0.024) ** 2 + ((y - my - 0.012) / 0.05) ** 2)
                w = np.clip(1 - d * d, 0, 1) ** 2
                out += w[:, None] * np.array([side * 0.007, 0.004, 0.011], np.float32)
                d = np.sqrt(((x - side * (corner + 0.022)) / 0.04) ** 2 + ((z - mz - 0.035) / 0.03) ** 2 + ((y - my - 0.02) / 0.05) ** 2)
                w = np.clip(1 - d * d, 0, 1) ** 2
                out += w[:, None] * np.array([side * 0.003, -0.003, 0.006], np.float32)
            return out

        actor.morph("jaw", jaw)
        actor.morph("smile", smile)
        for name in ("jaw", "smile"):
            actor.morph_key(-10 ** 6, name, 0.0)
        self.dark = c.prop(_mouth_disc, name=f"{actor.name} mouth")
        self.gap = [(-10 ** 6, 0.0)]

    def jaw(self, frame, amount, ease=None):
        """The mouth open by `amount` (0-1 of the jaw's drop) at `frame`."""
        self.actor.morph_key(frame, "jaw", amount, ease)
        self.gap = [g for g in self.gap if g[0] != frame] + [(frame, amount)]

    def smile(self, frame, amount, ease=None):
        self.actor.morph_key(frame, "smile", amount, ease)

    def say(self, first, chars, cps=17.0, amount=0.75, beat=3, seed=0):
        """A line of `chars` characters typed on from `first` at `cps` characters a second (a
        movie's [subtitles] `reveal`): the jaw opens and half shuts every `beat` frames for as
        long as the line takes to appear, never the same twice, and shuts after it. Returns the
        frame it shuts on."""
        import random
        rnd = random.Random(seed * 131 + first)
        last = first + max(beat * 2, int(round(chars * 15.0 / cps)))
        self.jaw(first - 1, 0.0)
        f, n = first + 1, 0
        while f < last:
            self.jaw(f, amount * rnd.uniform(0.6, 1.0) if n % 2 == 0 else amount * rnd.uniform(0.1, 0.3))
            f += beat if n % 2 == 0 else rnd.choice((beat - 1, beat))
            n += 1
        self.jaw(max(f, last) + 1, 0.0)
        return max(f, last) + 1

    def lips(self):
        """The middle of the lips, in the head's carried space (for `where(.., local=)`)."""
        return self.actor.face(0.0, -self.n["mouth_y"], self.n["mouth_z"])

    def _gap(self, f):
        keys = sorted(self.gap)
        if f <= keys[0][0]:
            return keys[0][1]
        for (fa, va), (fb, vb) in zip(keys, keys[1:]):
            if f <= fb:
                t = (f - fa) / (fb - fa)
                t = t * t * (3 - 2 * t)
                return va + (vb - va) * t
        return keys[-1][1]

    def finish(self, frames):
        n = self.n
        for f in frames:
            g = self._gap(f)
            h = max(g * n["jaw_drop"] * 0.9, 0.0006)
            self.dark.key(f, pos=self.actor.face(0.0, -(n["mouth_y"] - 0.002), n["mouth_z"] - 0.0015 - h / 2),
                          on=(self.actor, "head"), ease="linear")
            self.dark.size(f, (n["corner"] * (1.3 + 0.3 * g), 1.0, h), ease="linear")
            self.dark.visible(f, g > 0.05)


def frame_point(c, frame, point, az, el, dist, px, zoom=300, ease=None):
    """The camera `dist` metres from the world `point`, on its compass (`az` 0 = in front of a
    character at yaw 0, 90 = at its left, 180 = behind; `el` degrees above the point's level),
    turned so the point lands on picture point `px` (320x224): how a cut is matched to FF7's
    framing of its own figure (from OPENINGE's common.py)."""
    point = tuple(point)
    at = list(point)
    a, e = math.radians(az), math.radians(el)
    pos = (point[0] + dist * math.sin(a) * math.cos(e), point[1] - dist * math.cos(a) * math.cos(e), point[2] + dist * math.sin(e))
    fwd = [h - p for h, p in zip(point, pos)]
    n = math.sqrt(sum(v * v for v in fwd))
    fwd = [v / n for v in fwd]
    rn = math.hypot(fwd[0], fwd[1]) or 1.0
    right = (fwd[1] / rn, -fwd[0] / rn, 0.0)
    up = (right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0])
    for _ in range(4):
        c.camera.key(frame, pos=pos, target=at, zoom=zoom, ease=ease)
        x, y, _d = c.camera.project(frame, point)
        dx, dy = (px[0] - x) / zoom * dist, (px[1] - y) / zoom * dist
        at = [t - right[i] * dx + up[i] * dy for i, t in enumerate(at)]
    c.camera.key(frame, pos=pos, target=at, zoom=zoom, ease=ease)


def frame_head(c, actor, frame, az, el, dist, px, zoom=300, ease=None):
    """`frame_point` on the middle of the actor's head."""
    frame_point(c, frame, actor.where(frame, "head", 0.45), az, el, dist, px, zoom, ease)
