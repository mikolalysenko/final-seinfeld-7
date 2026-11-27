"""Shot 5, first part (f322-437): low at Susan's side. The letter opener's point slides out past
her waist; her arms fly up and drop; she sags onto the blade and her head comes down into the
frame, eyes half open. Played straight: her fingers keep the sealed invitation through the first bass note."""
import disney
from common import OPENER, altar_light, cast, grip, run_through, NEWMAN_STANDS

from stationery import invitation

CUT = {
    "shot": 5, "frames": [322, 437],      # on under s05c's dissolve (T354)
    "note": "the blade through her; she sags onto it",
    "plate": {"keys": "work:movie-cast/plates/EARITHDD", "still": 175,
              "pan": [[322, 2.3, 60, -30], [362, 2.3, 56, -30], [388, 2.3, 50, 8], [434, 2.3, 46, 10]],
              "gain": 0.6, "blur": 1.4},
}


def build(c):
    susan = cast(c, "susan", head="pained")
    susan.place(322, pos=(0, 0, 0), yaw=0)
    # Visceral shock arch -> breath drains out -> heavy overlapping fold & head roll toward camera
    susan.pose(322, "kneel_struck", spine=[("x", -5)], chest=[("x", -8)],
               **{"upper_arm.L": [("y", 42), ("z", -22)], "forearm.L": [("y", -96)],
                  "upper_arm.R": [("y", -36), ("z", 14)], "forearm.R": [("y", 104)]})
    susan.pose(329, "kneel_struck", spine=[("x", -10)], chest=[("x", -14)], neck=[("x", -12)],
               head=[("x", -20), ("y", -4)],
               **{"upper_arm.L": [("y", 34), ("z", -14)], "forearm.L": [("y", -84)],
                  "upper_arm.R": [("y", -28), ("z", 18)], "forearm.R": [("y", 96)]}, ease="snap")
    susan.pose(340, "kneel_struck", spine=[("x", -4)], chest=[("x", -6)], head=[("x", -12), ("y", -2)],
               **{"upper_arm.L": [("y", 56), ("x", -6)], "forearm.L": [("x", -48)],
                  "upper_arm.R": [("y", -58), ("x", 4)], "forearm.R": [("x", -42)]}, ease="in_out3")
    susan.pose(357, "kneel_sag", spine=[("x", 5)], chest=[("x", 8)], head=[("x", 10), ("z", 6)],
               **{"upper_arm.L": [("y", 76), ("x", 10)], "forearm.L": [("x", -20)],
                  "upper_arm.R": [("y", -78), ("x", 14)], "forearm.R": [("x", -14)]}, ease="in_out3")
    susan.pose(365, "kneel_sag", spine=[("x", 7)], chest=[("x", 10)], head=[("x", 15), ("z", 10)], ease="spline")
    susan.pose(384, "kneel_slump", spine=[("x", 13)], chest=[("x", 19)], neck=[("x", 15)],
               head=[("x", 16), ("z", 24), ("y", 10)], ease="in")
    susan.pose(398, "kneel_slump", spine=[("x", 14)], chest=[("x", 20)], neck=[("x", 11)],
               head=[("x", 7), ("z", 38), ("y", 16)], ease="out")
    susan.pose(434, "kneel_slump", spine=[("x", 14)], chest=[("x", 20)], neck=[("x", 12)],
               head=[("x", 8), ("z", 36), ("y", 15)], ease="smooth")
    disney.overlap(susan, "limp", scale=0.85, exclude=("legs",))
    disney.impulse(susan, 322, duration=15, forward=-14.0, side=4.0, squash=0.015, head_whip=1.1, arms=0.65)
    disney.alive(susan, 396, 437, style="susan", amp=0.45, sway=0.3, arms=0.2, hips=0.05, fade=8.0, seed=7)

    newman = cast(c, "newman", head="calm")
    opener = c.prop("opener", **OPENER)
    newman.place(322, pos=NEWMAN_STANDS, yaw=0)
    newman.pose(322, "thrust", chest=[("x", 10)])
    newman.pose(331, "thrust", chest=[("x", 14)], head=[("x", 22)], ease="out")
    newman.pose(434, "thrust", chest=[("x", 12)], head=[("x", 20)], ease="smooth")
    disney.overlap(newman, "heavy", scale=0.7, exclude=("hand.L", "hand.R"))
    disney.alive(newman, 322, 437, style="newman", amp=0.75, arms=0.0, hips=0.15, seed=8)
    run_through(opener, 322, back=0.42)             # the point just through her...
    run_through(opener, 331, back=0.0, ease="snap") # ...and all the way
    grip(c, newman, 322, opener)

    # The front corner stays in her fingers until the end of the bass pickup, then flutters down.
    env = invitation(c)
    for f in range(322, 356):
        tip = susan.where(f, "hand.L", .85)
        corner = (tip.x + .025, tip.y - .049, tip.z - .047)
        env.key(f, pos=corner, rot=(-8, -12, 56), ease="linear")
    x, y, z = corner
    env.key(362, pos=(x + .035, y - .038, z - .095), rot=(19, 14, 68), ease="in", arc=(0.018, 0.008, 0.015))
    env.key(372, pos=(x + .03, y - .095, .045), rot=(71, -8, 44), ease="spline", arc=(-0.022, -0.01, 0.01))
    env.key(377, pos=(x + .03, y - .10, .006), rot=(88, 0, 40), ease="bounce")

    c.camera.key(322, pos=(1.56, -.91, .59), target=(0, -.13, .70), zoom=378)
    c.camera.key(355, pos=(1.56, -.91, .59), target=(0, -.13, .70))
    c.camera.key(378, pos=(1.40, -.93, .45), target=(0, -.22, .73), ease="smooth")
    c.camera.key(403, pos=(1.18, -.91, .38), target=(0, -.32, .76), zoom=424, ease="smooth")
    c.camera.key(434, pos=(1.16, -.91, .38), target=(0, -.33, .76))
    altar_light(c, face=(60, 12, 1.1))
