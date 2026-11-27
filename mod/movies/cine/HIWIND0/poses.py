"""Poses for HIWIND0's Jerry (tools/cine/stage.py; the base poses are gang.POSES). On the ladder
his hands and feet are reach targets on the rungs; these set the rest of him."""
from gang import POSES as GANG

POSES = {
    **GANG,
    # on the ladder, facing it: arms up to the rungs, knees a little bent, head up
    "climb": {"spine": [("x", 4)], "neck": [("x", -10)], "head": [("x", -14)],
              "upper_arm": [("y", -10), ("z", -40)], "forearm": [("x", -30)], "fingers": [("z", -90)], "hand": [("x", 0)],
              "thigh": [("x", -24)], "shin": [("x", 34)], "foot": [("x", -10)]},
    # Look over the shoulder, not straight backward through the neck: from this high rear
    # camera the old 88-degree back bend showed an upside-down face above the shoulders.
    "look_up": {"_base": "climb", "spine": [("x", -3)], "chest": [("x", -6), ("z", 10)],
                "neck": [("x", -18), ("z", 13)], "head": [("x", -14), ("z", 23)]},
    # Lower his body without pushing the head through the ladder.
    "duck": {"_base": "climb", "_shift": (0, 0.03, -0.06), "spine": [("x", 8)], "chest": [("x", 0)], "neck": [("x", -16)],
             "head": [("x", -24)], "shoulder": [("y", -14)], "thigh": [("x", -40)], "shin": [("x", 60)]},
    # ...peeking up over his shoulder
    "peek_up": {"_base": "look_up"},
}
