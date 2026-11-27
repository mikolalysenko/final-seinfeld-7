"""Poses for JENOVA_E's Newman (tools/cine/stage.py): turns in degrees about the character's own
axes, parents first. x = bow forward, z = turn to the character's left, y = roll (left side
down). The rest pose is a T-pose; a name without .L/.R is both sides, mirrored."""

ARMS_DOWN = {"upper_arm": [("y", 74), ("x", 6)], "forearm": [("x", -10)], "fingers": [("y", 14)]}

POSES = {
    "t": {},
    "stand": {**ARMS_DOWN},
    # head down, talking to the floor: how shot 1 finds him
    "bowed": {"_base": "stand", "chest": [("x", 5)], "neck": [("x", 9)], "head": [("x", 20)]},
    # looking up at the figure over the door
    "up": {"_base": "stand", "chest": [("x", -3)], "neck": [("x", -8)], "head": [("x", -15)]},
    # both arms up and forward, hands on the figure (the hands themselves are reach targets)
    "seize": {"spine": [("x", 4)], "chest": [("x", 6)], "neck": [("x", -6)], "head": [("x", -10)],
              "upper_arm": [("y", 20), ("z", -70)], "forearm": [("z", -30)], "fingers": [("y", 40)]},
    # the heave: weight thrown to his left, knees bent, the body twisting after the hands
    "heave": {"_shift": (0, 0, -0.03), "spine": [("y", 5), ("x", -3)], "chest": [("y", 6), ("x", -4), ("z", 8)], "neck": [("x", -4)],
              "head": [("x", -6), ("z", 8)], "thigh": [("x", -10)], "shin": [("x", 20)], "foot": [("x", -10)],
              "upper_arm": [("y", 30), ("z", -60)], "forearm": [("z", -40)], "fingers": [("y", 50)]},
}
