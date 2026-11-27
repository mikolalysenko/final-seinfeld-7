"""METEOFIX's staging, shared by its cuts (Blender's side): the Final Package huge and still at
the origin, split and burning after Frank's rocket, and what tumbles in front of its face.

World: the Package is fp.package scaled by PS (its box 60 x 40 x 32 units; the front face, with
the label, the stamps and the cancellation ring, at y = -20, facing -y; z up). The debris field
is one list (DEBRIS), so every close cut sees the same stumps, torn kraft and peanuts drifting
and turning the same way. Cuts move the camera over the face."""
import math
import random

from mathutils import Matrix, Vector

import final_package as fp
import light
import props

PS = 40.0
FACE_Y = -20.0                     # the front face (lumps stand a unit or so off it)


def face(u, v, lift=0.0):
    """A point on the front face from the Package's own (u, v) (x across, z up, in box units)."""
    return Vector((u * PS, FACE_Y - lift, v * PS))


def package(c, glow=2.2):
    pk = c.prop(fp.package, name="package", glow=glow, cuts=64, cracks=7, crack_seed=11)
    pk.key(0, pos=(0, 0, 0), rot=(0, 0, 0))
    pk.size(0, (PS, PS, PS))
    fp.flicker(c, pk, glow=glow)
    return pk


def _debris_list(n=30, seed=5):
    rnd = random.Random(seed)
    out = []
    for k in range(n):
        kind = rnd.choices(("stump", "shard", "peanut"), (0.55, 0.3, 0.15))[0]
        pos = Vector((rnd.uniform(-34, 34), FACE_Y - rnd.uniform(3, 30), rnd.uniform(-22, 26)))
        if 2 < pos.x < 32 and pos.z < 6:                          # off the label: it has to be read
            pos.z += 22
        vel = Vector((rnd.uniform(-0.05, 0.05), -rnd.uniform(0.0, 0.03), rnd.uniform(-0.02, 0.06)))
        axis = Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1))).normalized()
        size = {"stump": rnd.uniform(9, 17), "shard": rnd.uniform(7, 13), "peanut": rnd.uniform(14, 22)}[kind]
        out.append({"kind": kind, "seed": k, "pos": pos, "vel": vel, "axis": axis, "spin": rnd.uniform(0.6, 2.2) * rnd.choice((-1, 1)),
                    "phase": rnd.uniform(0, 360), "size": size})
    return out


DEBRIS = _debris_list()
BUILD = {"stump": props.stump, "shard": props.shard, "peanut": props.peanut}


def tumble(item, f):
    """(position, rotation matrix) of a debris item at frame f."""
    pos = item["pos"] + item["vel"] * f
    rot = Matrix.Rotation(math.radians(item["phase"] + item["spin"] * f), 3, item["axis"])
    return pos, rot


def debris(c, first, last, keep=None):
    """The debris field over frames first..last (`keep(item)`: only some of it)."""
    made = []
    for it in DEBRIS:
        if keep and not keep(it):
            continue
        p = c.prop(BUILD[it["kind"]], name=f"debris {it['seed']}", seed=it["seed"])
        p.size(first, (it["size"],) * 3)
        for f in range(first, last + 1):
            pos, rot = tumble(it, f)
            p.key(f, pos=tuple(pos), rot=[math.degrees(a) for a in rot.to_euler("XYZ")], ease="linear")
        made.append(p)
    return made


def spin_along(prop, first, last, start, end, axis, turns, size=None, upright=None):
    """A prop flying from `start` to `end` over first..last, turning `turns` times about `axis`."""
    for f in range(first, last + 1):
        t = (f - first) / max(last - first, 1)
        pos = Vector(start).lerp(Vector(end), t)
        rot = Matrix.Rotation(2 * math.pi * turns * t, 3, Vector(axis).normalized())
        if upright is not None:
            rot = rot @ upright
        prop.key(f, pos=tuple(pos), rot=[math.degrees(a) for a in rot.to_euler("XYZ")], ease="linear")
    if size:
        prop.size(first, (size,) * 3)


def lights(c, first, last, key_az=-35.0, key_el=40.0):
    """Its own fire's light, the red glow all round, and a blue-white flash from FF7's lightning
    (light.LIGHT: the share of FF7's picture that is lightning, frame by frame)."""
    c.sun(az=key_az, el=key_el, strength=2.0, color=(1.0, 0.78, 0.55))
    c.sun(az=key_az + 170, el=-15, strength=1.4, color=(1.0, 0.3, 0.1))
    c.ambient(0.28, (1.0, 0.45, 0.35))
    blue = c.sun(az=key_az + 60, el=65, strength=0.0, color=(0.6, 0.75, 1.0))
    for f in range(first, last + 1):
        blue.key(f, energy=min(30.0 * light.at(f), 5.0), ease="linear")     # FF7's column (a quarter of the picture): 5


def along(cam, target, dist, right=0.0, up=0.0):
    """The world point `dist` along the camera's line of sight (from `cam` toward `target`),
    `right` and `up` across it: where a thing must be to be in the picture."""
    cam, target = Vector(cam), Vector(target)
    fwd = (target - cam).normalized()
    r = fwd.cross(Vector((0, 0, 1))).normalized()
    return cam + fwd * dist + r * right + r.cross(fwd) * up
