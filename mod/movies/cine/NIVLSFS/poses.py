"""Poses for NIVLSFS's Newman (tools/cine/stage.py): turns in degrees about the character's own
axes, parents first. x = bow forward (a hanging limb swings back), z = turn to the character's
left, y = roll (left side down). The rest pose is a T-pose; a name without .L/.R is both
sides, mirrored."""

ARMS_DOWN = {"upper_arm": [("y", 79), ("x", 8)], "forearm": [("x", -16)], "hand": [("x", -4)], "fingers": [("y", 34)]}

POSES = {
    "t": {},
    "stand": {**ARMS_DOWN},
    # in the fire, head down, calm: how both views find him
    "bowed": {"_base": "stand", "chest": [("x", 4)], "neck": [("x", 8)], "head": [("x", 18)]},
    # walking away: the body a little forward, head level (legs and sway are keyed by common.walk)
    "walk": {"_base": "stand", "spine": [("x", 3)], "chest": [("x", 2)], "neck": [("x", 2)], "head": [("x", 2)]},
}
