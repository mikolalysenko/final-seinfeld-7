"""Shot 2 (f146-200): wider, through the growth: blue lightning crawls over the sleeping Newman in
the crystal as the Black Mail takes. Authored arcs and mineral roots occupy the same world as the sleeper; the violet
stain glows on his chest."""

import math
import crystal
import disney
import props
import crystal_body
from mathutils import Vector
from gang import frame_point

CUT = {
    "shot": 2,
    "frames": [146, 200],
    "note": "lightning over Newman in the crystal as the Black Mail takes",
    "plate": {"fn": "reach:wide", "over": "reach:discharge"},
    "bloom": 0.3,
}


def build(c):
    man = crystal.newman(c)
    man.place(146, pos=(0, 0, 0), yaw=0)
    man.pose(146, "float", head=[("x", 12)])
    man.pose(174, "float", chest=[("x", -5)], neck=[("x", -2)], head=[("x", 15)], ease="in_out3")
    man.pose(200, "float", head=[("x", 16)], chest=[("x", -3)], ease="smooth")
    disney.overlap(man, "solemn", scale=0.85)
    disney.alive(man, 146, 200, style="sleeping", amp=0.85, sway=0.35, arms=0.5, hips=0.1, seed=3)
    # Subtle eerie current tremor as blue lightning crawls across the crystal
    man.layer(lambda f: {"chest": [("x", -1.6 * math.sin(f * 1.4))],
                         "shoulder.L": [("z", 2.2 * math.sin(f * 1.7))],
                         "shoulder.R": [("z", -2.2 * math.cos(f * 1.5))],
                         "head": [("y", 1.5 * math.sin(f * 1.1))]})
    crystal.eyelids(c, man, list(range(146, 201)))
    surface = crystal_body.chest_surface(man, range(146, 201))
    stain = c.prop(props.stain, glow=4.0)
    for f in range(146, 201):
        stain.key(f, pos=tuple(surface[f] + Vector((0, -0.003, 0))), ease="linear")
        stain.size(
            f,
            [0.06 + 0.02 * ((f * 7) % 5) / 4] * 1
            + [1]
            + [0.06 + 0.02 * ((f * 7) % 5) / 4],
            ease="linear",
        )
    crystal_body.fit_glow(man, stain, range(146, 201))
    eyes = lambda f: man.where(f, "head", local=man.face(0, 0, 0.035))
    frame_point(c, 146, eyes(146), 0, 8, 1.45, (160, 30), zoom=300)
    frame_point(c, 200, eyes(200), 0, 8, 1.38, (160, 30), zoom=300)
    crystal.light(c, key=1.22, fill=0.64)
    crystal.in_stone(
        man,
        0.55,
        0.95,
        tint=0.17,
        props=[c.props["newman lid 0"], c.props["newman lid 1"]],
    )
    c.exposure(146, 0.85)
    import crystal_chamber

    crystal_chamber.skin(c)
