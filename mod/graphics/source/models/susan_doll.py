"""The Doll (Susan 2-2, T408): Susan's antique doll that looks exactly like George's mother.

Estelle as the mod draws her (estelle_cameo.py, the show stills in $FS7_WORK/art-ref/estelle): a teased copper-red
bouffant, a round face with pencilled brows and red lipstick, a purple cardigan over a teal blouse; here as a stiff
porcelain doll with a sour scowl (brows pulled down, a down-turned mouth) and her fists on her hips. One mesh for an
effect-file prop (susan_props), y down, the origin at the doll's waist (where Susan's hands hold it), its face to -z.
Kept small (about 50 polygons): the props live in the clip container's tail.
"""
from __future__ import annotations

import math

import numpy as np

import cameo_kit as C

HAIR, HAIR_DARK = (196, 74, 30), (150, 50, 22)
SKIN, CHEEK = (240, 198, 172), (226, 150, 140)
CARDIGAN, CARDIGAN_DARK, BLOUSE = (128, 70, 150), (92, 48, 112), (40, 140, 150)
SKIRT, SHOE, LIP, INK, WHITE = (70, 40, 90), (40, 30, 34), (200, 30, 40), (40, 26, 22), (250, 250, 246)

S = 0.72         # the doll's scale (about 240 units tall: a big doll, two thirds of Susan's torso and head)


def P(x, y, z):
    return (x * S, y * S, z * S)


def head(cy=-175.0, r=50.0):
    """A faceted round head: five sides, wide at the cheeks (the bouffant covers its top)."""
    ys = [cy - r * .8, cy, cy + r * .75]
    rs = [r * .8, r, r * .6]
    return C.tube([P(0, y, 0) for y in ys], [v * S for v in rs], SKIN, sides=5, caps=False, lit=(.4, .5),
                  twist=math.pi / 5)


def bouffant(cy=-190.0):
    """A teased copper-red bouffant: a tall shell over the top, sides and back of the head (open over the face)."""
    ys = [cy - 100, cy - 62, cy - 10, cy + 35]
    rs = [22, 72, 80, 58]
    hair = C.tube([P(0, y, 12) for y in ys], [v * S for v in rs], [HAIR, HAIR, HAIR_DARK, HAIR_DARK], sides=5,
                  caps=True, lit=(.5, .3), twist=math.pi / 5)
    keep = [not (t.mean(0)[2] < -15 * S and t.mean(0)[1] > (cy - 35) * S) for t in hair.pos]
    return hair.take(np.array(keep))


def face(cy=-175.0, z=-49.0):
    """Scowl features, proud of the face: pencilled brows slanting down to the nose, small dark eyes, a down-turned
    red mouth."""
    parts = []

    def flat(pts, col):
        tris = [(pts[0], pts[k], pts[k + 1]) for k in range(1, len(pts) - 1)]
        return C.facets(tris, col, centre=(0, cy * S, 0), lit=None)
    for sx in (-1, 1):
        parts.append(flat([P(sx * 8, cy - 10, 0), P(sx * 36, cy - 26, 0), P(sx * 36, cy - 17, 0), P(sx * 8, cy - 2, 0)],
                          INK))                                                  # the brow, angry
        parts.append(flat([P(sx * 14, cy + 2, 0), P(sx * 30, cy, 0), P(sx * 30, cy + 10, 0), P(sx * 14, cy + 10, 0)],
                          INK))                                                  # the eye
    parts.append(flat([P(-22, cy + 36, 0), P(0, cy + 25, 0), P(22, cy + 36, 0), P(0, cy + 31, 0)], LIP))   # the frown
    out = C.Soup.join(parts)
    out.pos[:, :, 2] = z * S - 8
    return out


def body():
    parts = [C.tube([P(0, -122, 0), P(0, 0, 0)], [S * 44, S * 46], [CARDIGAN, CARDIGAN_DARK], sides=4, caps=True,
                    lit=(.4, .4), twist=math.pi / 4),                                              # the cardigan
             C.tube([P(0, 0, 0), P(0, 135, 0)], [S * 44, S * 78], [SKIRT, CARDIGAN_DARK], sides=4, caps=True,
                    lit=(.3, .3), twist=math.pi / 4)]                                              # a long skirt
    parts.append(C.facets([(P(-28, -120, -46), P(28, -120, -46), P(0, -62, -50))], BLOUSE, centre=(0, -80, 0),
                          lit=None))                                                               # the blouse's V
    for sx in (-1, 1):                    # fists on her hips, elbows out
        sh, el, fi = P(sx * 44, -112, 0), P(sx * 96, -60, 0), P(sx * 48, -8, -6)
        parts.append(C.tube([sh, el, fi], [S * 16, S * 15, S * 15], [CARDIGAN, CARDIGAN, SKIN], sides=3, caps=False,
                            lit=(.4, .3), follow_path=True))
    return C.Soup.join(parts)


def doll_soup():
    return C.Soup.join([body(), head(), bouffant(), face()])


def doll_bytes() -> bytes:
    import snap_kit as K
    return bytes.fromhex(K.mesh_json(doll_soup())["hex"])


if __name__ == "__main__":
    import snap_kit as K
    j = K.mesh_json(doll_soup())
    print(j["vertices"], j["polygons"], j["bytes"])
