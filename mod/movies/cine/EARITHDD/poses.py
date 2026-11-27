"""Poses for EARITHDD's cast (tools/cine/stage.py): turns in degrees about the character's own
axes, parents first. x = bow forward, z = turn to the character's left, y = roll (left side
down). The rest pose is a T-pose; a name without .L/.R is both sides, mirrored. `_shift` moves
the hips, in fractions of the character's height."""

ARMS_DOWN = {"upper_arm": [("y", 76), ("x", 6)], "forearm": [("x", -10)], "fingers": [("y", 12)]}
KNEEL = {"_shift": (0, 0.01, -0.235), "thigh": [("x", -4)], "shin": [("x", 96)], "foot": [("x", 50)]}

POSES = {
    "t": {},
    # standing, arms hanging a little forward of the hips
    "stand": {**ARMS_DOWN},
    # Jerry, shot 2: looking down at her, slack
    "look_down": {"_base": "stand", "chest": [("x", 5)], "neck": [("x", 8)], "head": [("x", 16)]},

    # --- Susan -------------------------------------------------------------------------------
    # upright on her knees, shins flat behind her (the hands are placed by reach targets)
    "kneel": {**KNEEL, **ARMS_DOWN, "spine": [("x", 2)]},
    # head bowed over the envelope at her lips
    "kneel_seal": {"_base": "kneel", "chest": [("x", 4)], "neck": [("x", 6)], "head": [("x", 12)]},
    # looking up and out, calm
    "kneel_look": {"_base": "kneel", "chest": [("x", -2)], "neck": [("x", -4)], "head": [("x", -8)]},
    # run through: the chest thrown forward, head back, arms flung up
    "kneel_struck": {"_base": "kneel", "spine": [("x", -8)], "chest": [("x", -12)], "neck": [("x", -10)],
                     "head": [("x", -14)], "upper_arm": [("y", 32), ("z", -18)], "forearm": [("y", -105)],
                     "fingers": [("y", 40)]},
    # held up by the blade: sagging, arms dropped
    "kneel_sag": {"_base": "kneel", "spine": [("x", 4)], "chest": [("x", 6)], "neck": [("x", 8)],
                  "head": [("x", 10)], "upper_arm": [("y", 78), ("x", 10)], "forearm": [("x", -6)]},
    # slumped on the blade: folded forward, head hanging, arms loose
    "kneel_slump": {"_base": "kneel", "spine": [("x", 12)], "chest": [("x", 18)], "neck": [("x", 16)],
                    "head": [("x", 24), ("y", 8)], "upper_arm": [("y", 80), ("x", 18)], "forearm": [("x", -10)]},
    # upright again for a moment, emptied (shot 8)
    "kneel_dazed": {"_base": "kneel", "spine": [("x", 3)], "chest": [("x", 2)], "neck": [("x", 2)],
                    "head": [("x", -2), ("y", -4)], "upper_arm": [("y", 80), ("x", 8)]},
    # tipping forward off her knees (shot 8): the root supplies most of the fall;
    # avoid compounding an extra 86 degrees through the spine, neck and head.
    "kneel_fall": {"_base": "kneel", "spine": [("x", 12)], "chest": [("x", 14)], "neck": [("x", 8)],
                   "head": [("x", 6)], "upper_arm": [("y", 80), ("x", 30)], "forearm": [("x", -8)]},

    # --- Newman ------------------------------------------------------------------------------
    # coming down blade-first: legs trailing and apart, body arched over the letter opener
    "plunge": {"spine": [("x", 10)], "chest": [("x", 12)], "neck": [("x", 12)], "head": [("x", 18)],
               "thigh.L": [("y", -14), ("x", 24)], "thigh.R": [("y", 10), ("x", -8)],
               "shin.L": [("x", 50)], "shin.R": [("x", 30)], "foot": [("x", 40)],
               "upper_arm": [("y", 30), ("z", -50)], "forearm": [("z", -60)], "fingers": [("y", 55)]},
    # upright in the air, seen from the front and from below
    "descend": {"spine": [("x", 4)], "chest": [("x", 6)], "neck": [("x", 8)], "head": [("x", 16)],
                "thigh.L": [("y", -10), ("x", 8)], "thigh.R": [("y", 10), ("x", -6)],
                "shin.L": [("x", 26)], "shin.R": [("x", 14)], "foot": [("x", 35)],
                "upper_arm": [("y", 30), ("z", -50)], "forearm": [("z", -60)], "fingers": [("y", 55)]},
    # landed behind her, both hands on the hilt, leaning into it
    "thrust": {"_shift": (0, 0, -0.02), "spine": [("x", 10)], "chest": [("x", 12)], "neck": [("x", 8)],
               "head": [("x", 20)], "thigh.L": [("x", -22)], "shin.L": [("x", 30)], "foot.L": [("x", -8)],
               "thigh.R": [("x", 12)], "shin.R": [("x", 8)],
               "upper_arm": [("y", 50), ("z", -40)], "forearm": [("z", -50)], "fingers": [("y", 55)]},
    # standing over her, looking down, calm
    "over_her": {"_base": "stand", "chest": [("x", 6)], "neck": [("x", 10)], "head": [("x", 22)],
                 "fingers": [("y", 55)]},
}
