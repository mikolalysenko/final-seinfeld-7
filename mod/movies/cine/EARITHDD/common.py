"""What EARITHDD's cuts share: the cast's sizes, the altar's layout, its light and the blow.

The altar's floor is z = 0 and Susan kneels at its middle, the origin, facing -y (toward Jerry
and most cameras). Newman comes down behind her (+y) and stands there.
"""

from gang import HEIGHT, cast  # noqa: F401  (the cast as every movie has it; the cuts import cast from here)

# the shaft of light: pale, from almost straight above and a little behind her
SHAFT = dict(az=170, el=72, strength=3.2, color=(0.86, 0.96, 1.0))
# the water's blue comes back from every side
FILL = (0.42, (0.45, 0.68, 1.0))

# The blow, as it stands from shot 5 until he draws it out in shot 7: the letter opener runs
# through her from behind, 20 degrees below level, its point out in front of her knees. He holds
# it low, like a man posting something through a slot.
OPENER = dict(length=1.5, grip=0.3)
TIP = (0.03, -0.62, 0.36)
POMMEL = (0.03, 0.79, 0.873)
NEWMAN_STANDS = (0.05, 1.27, 0.0)
CARRIED = dict(pos=(0, -0.42, 0.98), rot=(-97, 0, 0))    # the opener in his hands as he falls: point down, ahead of his feet


def altar_light(c, shaft=1.0, fill=1.0, rim=True, face=None):
    """The altar's light: the shaft from above, the blue fill, and a cool rim from behind.
    `face`: (azimuth it comes from, elevation, strength) of a soft pale light on a face the
    shaft leaves dark (a close-up from below or from the shadow side)."""
    s = dict(SHAFT)
    s["strength"] *= shaft
    key = c.sun(**s)
    c.ambient(FILL[0] * fill, FILL[1])
    if rim:
        c.sun(az=205, el=25, strength=1.3 * shaft, color=(0.6, 0.85, 1.0), angle=12)
    if face:
        c.sun(az=face[0], el=face[1], strength=face[2], color=(0.82, 0.92, 1.0), angle=25)
    return key


def hold_envelope(c, susan, frame, env):
    """Both hands on the envelope's lower corners, palms in."""
    for hand, side in (("hand.L", 1), ("hand.R", -1)):
        susan.reach(hand, frame, env.at((side * 0.085, 0.0, -0.04), (side * 0.02, 0.04, -0.05), susan),
                    hint=(side * 0.5, 0.3, -1.0))


def press_envelope(c, susan, frame, env):
    """The sealed envelope upright between her palms at her chest, edge to the camera: FF7's
    praying hands with something in them."""
    env.key(frame, pos=(0.0, -0.21, 0.865), rot=(-8, 0, 90), on=susan)
    for hand, side in (("hand.L", 1), ("hand.R", -1)):
        susan.reach(hand, frame, env.at((0.0, side * 0.012, -0.03), (side * 0.03, 0.05, -0.085), susan),
                    hint=(side * 0.6, 0.3, -1.0))


def grip(c, newman, frame, opener, weight=1.0):
    """Both of Newman's hands on the letter opener's grip, right above left."""
    newman.reach("hand.R", frame, opener.at("grip2", (-0.035, 0.07, 0.0), newman), hint=(-0.8, 0.3, -0.4), weight=weight)
    newman.reach("hand.L", frame, opener.at("grip", (0.035, 0.07, 0.0), newman), hint=(0.8, 0.3, -0.4), weight=weight)


def run_through(opener, frame, back=0.0, **kw):
    """The opener through Susan, drawn `back` metres out along its own line."""
    d = [t - p for t, p in zip(TIP, POMMEL)]
    n = sum(v * v for v in d) ** 0.5
    pos = [p - v / n * back for p, v in zip(POMMEL, d)]
    # its flat stands nearly on edge, toward the side cameras of shots 5 and 7
    opener.key(frame, pos=pos, aim=[a - v / n * back for a, v in zip(TIP, d)], roll=75, **kw)
