"""Poses for OPENINGE's cast (tools/cine/stage.py): turns in degrees about the character's own
axes, parents first. x = bow forward, z = turn to the character's left, y = roll (left side
down). The rest pose is a T-pose; a name without .L/.R is both sides, mirrored. `_shift` moves
the hips, in fractions of the character's height. Hands that hold something (Elaine's muffin,
its top, the bag on her arm) are placed by reach targets in the cuts."""

ARMS_DOWN = {"upper_arm": [("y", 76), ("x", 6)], "forearm": [("x", -10)], "fingers": [("y", 12)]}

POSES = {
    "t": {},
    # standing, arms hanging a little forward of the hips
    "stand": {**ARMS_DOWN},
    # Elaine with a muffin: easy, weight back, fingers closed round what she holds
    "snack": {"_base": "stand", "spine": [("x", -2)], "chest": [("x", -1)], "fingers": [("y", 38)]},
    # walking: the body a little forward (feet are placed by reach)
    "walk": {"_base": "stand", "_shift": (0, 0, -0.012), "spine": [("x", 3)], "chest": [("x", 2)], "head": [("x", -3)],
             "fingers": [("y", 38)]},
    # Jerry on the train's roof: feet apart, leaning into the wind, hands at his pockets
    # (T305: knees nearly straight; from the station camera above him bent knees read as a squat)
    "ride": {"_shift": (0, 0, -0.012), "thigh.L": [("y", -11), ("x", -5)], "thigh.R": [("y", 11), ("x", 3)],
             "shin.L": [("x", 6)], "shin.R": [("x", 4)], "spine": [("x", 6)], "chest": [("x", 5)], "head": [("x", -8)],
             "upper_arm": [("y", 83), ("x", -6)], "forearm": [("x", -24), ("z", 12)], "fingers": [("y", 60)]},
    # George on the train's roof: flat on his front, arms out ahead of him round a vent
    "cling": {"spine": [("x", -6)], "chest": [("x", -8)], "neck": [("x", -10)], "head": [("x", -14)],
              "upper_arm": [("z", -74), ("y", 8)], "forearm": [("z", -24)], "fingers": [("y", 50)],
              "thigh.L": [("y", -14)], "thigh.R": [("y", 14)], "foot": [("x", 55)]},
}
