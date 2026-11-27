"""Poses for WH2E2's Susan (tools/cine/stage.py): turns in degrees about the character's own axes,
parents first. x = bow forward, z = turn to the character's left, y = roll (left side down). The
rest pose is a T-pose; a name without .L/.R is both sides, mirrored. `_shift` moves the hips, in
fractions of the character's height. The kneel is EARITHDD's."""

ARMS_DOWN = {"upper_arm": [("y", 76), ("x", 6)], "forearm": [("x", -10)], "fingers": [("y", 12)]}
KNEEL = {"_shift": (0, 0.01, -0.235), "thigh": [("x", -4)], "shin": [("x", 96)], "foot": [("x", 50)]}

POSES = {
    "t": {},
    "kneel": {**KNEEL, **ARMS_DOWN, "spine": [("x", 2)]},
    # praying, head bowed over the invitation at her chin (the hands are placed by reach)
    "pray": {"_base": "kneel", "chest": [("x", 2)], "neck": [("x", 6)], "head": [("x", 14)]},
    # praying, face lifted a little toward the light
    "pray_up": {"_base": "kneel", "chest": [("x", -2)], "neck": [("x", -4)], "head": [("x", -14)]},
}
