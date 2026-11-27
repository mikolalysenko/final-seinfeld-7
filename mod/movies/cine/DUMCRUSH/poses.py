"""Poses for DUMCRUSH (tools/cine/stage.py; the base poses are gang.POSES). A family name is
mirrored for the right side; a side named by itself is not (on upper_arm.R ("y", 70) lifts)."""
from gang import POSES as GANG

POSES = {
    **GANG,
    # Jerry in the chair, catatonic: slumped, hands loose in his lap, knees together, chin down
    "slump": {"_shift": (0, 0.06, -0.24), "thigh": [("x", -86)], "shin": [("x", 84)], "foot": [("x", 4)],
              "spine": [("x", 14)], "chest": [("x", 8)], "neck": [("x", 12)], "head": [("x", 10), ("y", 8)],
              "upper_arm": [("y", 70), ("x", -18)], "forearm": [("x", -56)], "hand": [("x", 20)], "fingers": [("y", 30)]},
    # ...his head lolls the other way
    "slump_b": {"_base": "slump", "head": [("x", 14), ("y", -12)], "neck": [("x", 10), ("y", -6)]},
    # Elaine pushing hard, leaning into it (hands on the handles: reach targets; legs keyed by the cut)
    "push_a": {"_shift": (0, -0.03, -0.02), "spine": [("x", 22)], "chest": [("x", 10)], "neck": [("x", -10)], "head": [("x", -12)],
               "upper_arm": [("y", 40), ("z", -50)], "forearm": [("x", -30)], "fingers": [("y", 40)],
               "thigh.L": [("x", -40)], "shin.L": [("x", 40)], "thigh.R": [("x", 26)], "shin.R": [("x", 30)], "foot.R": [("x", 20)]},
    "push_b": {"_shift": (0, -0.03, -0.02), "spine": [("x", 22)], "chest": [("x", 10)], "neck": [("x", -10)], "head": [("x", -12)],
               "upper_arm": [("y", 40), ("z", -50)], "forearm": [("x", -30)], "fingers": [("y", 40)],
               "thigh.R": [("x", -40)], "shin.R": [("x", 40)], "thigh.L": [("x", 26)], "shin.L": [("x", 30)], "foot.L": [("x", 20)]},
    # braced, the ground going: knees bent, head up and round
    "brace": {"_shift": (0, 0, -0.08), "spine": [("x", 8)], "neck": [("x", -10), ("z", 20)], "head": [("x", -14), ("z", 24)],
              "upper_arm": [("y", 40), ("z", -50)], "forearm": [("x", -30)], "fingers": [("y", 40)],
              "thigh": [("x", -30), ("y", -8)], "shin": [("x", 44)], "foot": [("x", -14)]},
    # thrown: arms and legs out (falling)
    "thrown": {"spine": [("x", -14)], "chest": [("x", -10)], "neck": [("x", 10)], "head": [("x", 16)],
               "upper_arm": [("y", -30), ("x", 30)], "forearm": [("y", -30)], "fingers": [("y", -20)],
               "thigh.L": [("x", -50), ("y", -20)], "shin.L": [("x", 60)], "thigh.R": [("x", -10), ("y", 16)], "shin.R": [("x", 30)]},
    # sinking: limp, arms drifting up
    "sink": {"spine": [("x", 6)], "head": [("x", 10)], "upper_arm": [("y", 10), ("x", 20)], "forearm": [("x", -30)],
             "fingers": [("y", 20)], "thigh": [("x", -30)], "shin": [("x", 50)], "foot": [("x", 30)]},
}
