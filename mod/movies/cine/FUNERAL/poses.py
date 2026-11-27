"""Poses for FUNERAL (tools/cine/stage.py; the base poses are gang.POSES): turns in degrees about
the character's own axes, parents first. x = bow forward (a hanging limb swings back), z = turn
to the character's left, y = roll (left side down). A family name (upper_arm) is mirrored for the
right side. `_shift` moves the hips, in fractions of the height."""
from gang import POSES as GANG

KNEEL = {"_shift": (0, 0.01, -0.235), "thigh": [("x", -4)], "shin": [("x", 96)], "foot": [("x", 50)]}

POSES = {
    **GANG,
    # Susan on her back in the water (placed with pitch -90): legs straight, a little apart, the
    # head resting back; the hands are put on her middle by reach
    "float": {"thigh": [("y", -3)], "upper_arm": [("y", 70)], "forearm": [("x", -30)], "head": [("x", -4)],
              "foot": [("x", 30)]},
    # ...as she sinks: limbs a little loose, as if the water held them
    "drift": {"thigh.L": [("y", -6), ("x", -6)], "thigh.R": [("y", 4)], "shin": [("x", 8)],
              "upper_arm": [("y", 62)], "forearm": [("x", -24)], "head": [("x", -6)], "foot": [("x", 34)]},
    # George kneeling upright on the lake bed, leaning over her (his arms go under her by reach)
    "kneel_hold": {**KNEEL, "spine": [("x", 3)], "chest": [("x", 3)], "neck": [("x", 6)], "head": [("x", 10)],
                   "upper_arm": [("y", 60), ("z", -40)], "forearm": [("x", -30)], "fingers": [("y", 30)]},
    # ...and straightened up after letting her go, arms down, head bowed
    "kneel_up": {**KNEEL, "spine": [("x", 2)], "chest": [("x", 2)], "neck": [("x", 6)], "head": [("x", 16)],
                 "upper_arm": [("y", 74), ("x", -6)], "forearm": [("x", -14)], "fingers": [("y", 20)]},
}
