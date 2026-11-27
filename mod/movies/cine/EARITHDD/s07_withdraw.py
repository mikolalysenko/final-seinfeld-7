"""Shot 7 (f561-605): wide on the altar. Susan sagging on her knees, Newman standing behind her
drawing the letter opener back out."""
import disney
from common import OPENER, altar_light, cast, grip, run_through, NEWMAN_STANDS

CUT = {
    "shot": 7, "frames": [561, 605],
    "note": "wide: Newman draws the letter opener back out",
    "plate": {"keys": "work:movie-cast/plates/EARITHDD", "use": [561, 572, 583, 594, 605],
              "erase": [[561, 118, 0, 268, 223], [605, 82, 0, 262, 223]]},
}


def build(c):
    susan = cast(c, "susan", head="pained")
    susan.place(561, pos=(0, 0, 0), yaw=0)
    susan.pose(561, "kneel_slump")
    susan.pose(574, "kneel_slump", spine=[("x", 10)], chest=[("x", 15)], head=[("x", 20), ("y", 6)], ease="in")
    susan.pose(586, "kneel_slump", spine=[("x", 6)], chest=[("x", 11)], head=[("x", 12), ("y", 4)], ease="out")  # blade leaving tugs her upright
    susan.pose(605, "kneel_dazed", ease="in_out3")
    disney.overlap(susan, "limp", scale=0.8, exclude=("legs",))
    disney.alive(susan, 561, 605, style="susan", amp=0.45, sway=0.25, arms=0.2, hips=0.05, seed=12)

    newman = cast(c, "newman", head="calm")
    opener = c.prop("opener", **OPENER)
    newman.place(561, pos=NEWMAN_STANDS, yaw=0)
    # Replace frozen ice-skate glide with two grounded backward steps!
    disney.step_back(newman, 572, 600, NEWMAN_STANDS, (NEWMAN_STANDS[0], NEWMAN_STANDS[1] + 0.8, 0.0),
                     yaw=0, steps=2, style="newman", amp=1.0, arms=0.0, fade=2.5)
    # Strained anticipation brace -> heavy pull back -> cold poised settle
    newman.pose(561, "thrust")
    newman.pose(571, "thrust", _shift=(0, -0.01, -0.03), spine=[("x", 14)], chest=[("x", 16)],
                head=[("x", 22)], ease="antic_soft")
    newman.pose(588, "thrust", _shift=(0, 0.02, -0.02), spine=[("x", 2)], chest=[("x", 4)],
                head=[("x", 17)], ease="spline")
    newman.pose(602, "over_her", spine=[("x", -1)], chest=[("x", 2)], head=[("x", 18)], ease="overshoot_soft")
    newman.pose(605, "over_her", chest=[("x", 3)], head=[("x", 19)], ease="smooth")
    disney.overlap(newman, "heavy", scale=0.8, exclude=("hand.L", "hand.R", "legs"))
    disney.alive(newman, 561, 605, style="newman", amp=0.7, arms=0.0, hips=0.15, seed=13)

    run_through(opener, 561)
    run_through(opener, 572, back=0.1, ease="in")
    run_through(opener, 600, back=0.98, ease="in_out3")
    run_through(opener, 605, back=1.0, ease="out")
    grip(c, newman, 561, opener)
    c.camera.key(561, pos=(1.32, -2.94, 1.14), target=(.03, .14, .89), zoom=325)
    c.camera.key(605, pos=(1.61, -2.84, 1.14), target=(.03, .14, .89))
    c.floor()
    altar_light(c, shaft=0.9)
