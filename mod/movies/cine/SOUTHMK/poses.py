"""Poses for SOUTHMK (tools/cine/stage.py; the base poses are gang.POSES): turns in degrees about
the character's own axes, parents first. For a limb that hangs down ("x", -20) swings it
forward; ("y", -70) on an upper arm lifts it overhead from the T-pose, ("z", -80) brings it round
to the front. A family name (upper_arm) is mirrored for the right side; a side named by itself is
not: on upper_arm.R it is ("y", 70) that lifts and ("z", 80) that brings it forward. `_shift`
moves the hips, in fractions of the height."""
from gang import POSES as GANG

POSES = {
    **GANG,
    # --- Jerry on the girder (shot 1): the right hand holds on overhead (a reach target) --------
    # hanging: the right arm up, the left down, legs loose and a little bent, chin up at Elaine
    "hang": {"upper_arm.R": [("y", 74)], "forearm.R": [("x", -6)], "upper_arm.L": [("y", 70), ("x", -6)],
             "forearm.L": [("x", -24)], "fingers": [("y", 30)], "spine": [("x", -4)], "neck": [("x", -10)],
             "head": [("x", -22), ("z", 8)], "fingers.R": [("y", -75)], "thigh.L": [("x", -14)], "shin.L": [("x", 22)], "thigh.R": [("x", -4)],
             "shin.R": [("x", 12)], "foot": [("x", 30)]},
    # ...the free hand at his lapel (a reach target does the hand): chin up, a little proud
    "hang_tug": {"_base": "hang", "head": [("x", -30), ("z", 18)], "chest": [("x", -6)]},
    # ...and the shrug, with one arm: elbow in, the forearm out and palm up, head on one side
    "hang_shrug": {"_base": "hang", "upper_arm.L": [("y", 58), ("x", -10)], "forearm.L": [("y", -84)],
                   "hand.L": [("y", -24)], "fingers.L": [("y", -16)], "shoulder.L": [("y", -14)],
                   "head": [("x", -18), ("z", 4), ("y", 16)]},
    # the grip has gone: both arms up, legs apart, still mid-shrug in the face
    "drop": {"upper_arm.R": [("y", -40)], "forearm.R": [("y", 30)], "upper_arm.L": [("y", 40), ("x", -10)],
             "forearm.L": [("y", -80)], "hand.L": [("y", -24)], "fingers": [("y", -14)], "head": [("x", -24), ("y", 12)],
             "thigh.L": [("x", -30), ("y", -14)], "shin.L": [("x", 40)], "thigh.R": [("x", -8), ("y", 12)],
             "shin.R": [("x", 22)], "foot": [("x", 30)]},
    # --- Elaine (shots 1-3) -----------------------------------------------------------------------
    # on both knees at the walkway's edge, bent right over it, both arms reaching down to him
    "kneel_reach": {"_shift": (0, 0.04, -0.23), "thigh": [("x", -8)], "shin": [("x", 96)], "foot": [("x", -40)],
                    "spine": [("x", 38)], "chest": [("x", 30)], "neck": [("x", -22)], "head": [("x", -40)],
                    "upper_arm": [("z", -70), ("y", 50)], "forearm": [("x", -16)], "fingers": [("y", 10)]},
    # ...further over, the right arm out after him
    "kneel_lunge": {"_base": "kneel_reach", "spine": [("x", 46)], "chest": [("x", 36), ("z", 8)], "head": [("x", -30), ("z", -8)],
                    "upper_arm.R": [("z", 80), ("y", -20)], "forearm.R": [("x", -4)]},
    # at the railing, leaning on it to look down where he went (hands on the rail: reach targets)
    "rail_lean": {"spine": [("x", 20)], "chest": [("x", 14)], "neck": [("x", 10)], "head": [("x", 16)],
                  "upper_arm": [("y", 40), ("z", -40)], "forearm": [("x", -30)], "fingers": [("y", 30)]},
    # folded over the railing at the hips, head hanging down past it to look where he went (the
    # hands on the rail beside her: reach targets)
    "rail_fold": {"spine": [("x", 56)], "chest": [("x", 44)], "neck": [("x", 18)], "head": [("x", 10)],
                  "upper_arm": [("y", 40), ("z", -40)], "forearm": [("x", -30)], "fingers": [("y", 30)]},
    # the fire comes up at her: head snaps up and away, the right forearm up over her face
    "flinch": {"spine": [("x", 30), ("z", -10)], "chest": [("x", 18), ("z", -10)], "neck": [("x", -10), ("z", -14)],
               "head": [("x", -16), ("z", -24)], "upper_arm.R": [("y", -10), ("z", 70)], "forearm.R": [("y", 100), ("z", 30)],
               "hand.R": [("y", -10)], "upper_arm.L": [("y", 40), ("z", -40)], "forearm.L": [("x", -30)], "fingers": [("y", 20)]}
,
    # --- shot 3: the blast ---------------------------------------------------------------------
    # thrown down on the catwalk, sitting, propped back on both hands, legs out
    "sit_prop": {"_shift": (0, 0.06, -0.33), "thigh": [("x", -84)], "shin.L": [("x", 18)], "shin.R": [("x", 34)],
                 "foot": [("x", -20)], "spine": [("x", -14)], "chest": [("x", -6)], "neck": [("x", 6)], "head": [("x", 8)],
                 "upper_arm": [("y", 60), ("x", 34)], "forearm": [("x", -6)], "hand": [("x", -50)], "fingers": [("y", -20)]},
    # up on both knees, upright, arms half up in front of her
    "kneel_up": {"_shift": (0, 0.04, -0.23), "thigh": [("x", -6)], "shin": [("x", 96)], "foot": [("x", -40)],
                 "spine": [("x", 6)], "upper_arm": [("y", 54), ("z", -40)], "forearm": [("x", -60)], "fingers": [("y", 20)]},
    # ...and cowering: hunched, forearms up over her face
    "cower": {"_base": "kneel_up", "spine": [("x", 26)], "chest": [("x", 18)], "neck": [("x", 14)], "head": [("x", 16)],
              "upper_arm": [("y", 56), ("z", -30)], "forearm": [("x", -110)], "fingers": [("y", 20)]},
    # ...turning round to glare at whoever is hiding behind her (twisted to her right)
    "glare": {"_base": "kneel_up", "spine": [("x", -4), ("z", -26)], "chest": [("x", -4), ("z", -26)], "neck": [("z", -20)],
              "head": [("z", -36), ("x", -8), ("y", -6)],
              "upper_arm": [("y", 48), ("x", 14)], "forearm": [("y", 62), ("z", -58)], "fingers": [("y", 30)]},
    # George running in bent double, arms out in front (legs keyed by the cut, left and right)
    "scurry_a": {"_shift": (0, -0.02, -0.07), "spine": [("x", 30)], "chest": [("x", 14)], "neck": [("x", -20)], "head": [("x", -20)],
                 "upper_arm": [("y", 50), ("z", -50)], "forearm": [("x", -40)], "fingers": [("y", -10)],
                 "thigh.L": [("x", -60)], "shin.L": [("x", 70)], "thigh.R": [("x", 20)], "shin.R": [("x", 50)], "foot.R": [("x", 20)]},
    "scurry_b": {"_shift": (0, -0.02, -0.07), "spine": [("x", 30)], "chest": [("x", 14)], "neck": [("x", -20)], "head": [("x", -20)],
                 "upper_arm": [("y", 50), ("z", -50)], "forearm": [("x", -40)], "fingers": [("y", -10)],
                 "thigh.R": [("x", -60)], "shin.R": [("x", 70)], "thigh.L": [("x", 20)], "shin.L": [("x", 50)], "foot.L": [("x", 20)]},
    # crouched low behind her, ducking his head (hands on her shoulders: reach targets)
    "hide": {"_shift": (0, 0.02, -0.3), "thigh": [("x", -100)], "shin": [("x", 130)], "foot": [("x", -30)],
             "spine": [("x", 24)], "chest": [("x", 16)], "neck": [("x", 10)], "head": [("x", 8)], "shoulder": [("y", -12)],
             "upper_arm": [("y", 50), ("z", -60)], "forearm": [("x", -50)], "fingers": [("y", 20)]},
    # ...peeking over her shoulder at the fire
    "peek": {"_base": "hide", "_shift": (0, 0.02, -0.22), "spine": [("x", 12), ("y", -14)], "chest": [("y", -10)], "neck": [("x", -10)],
             "head": [("x", -14), ("z", -16)]},
    # his back to the fire, hunched right over her, arms round her
    "huddle": {"_shift": (0, 0.0, -0.26), "thigh": [("x", -96)], "shin": [("x", 124)], "foot": [("x", -28)],
               "spine": [("x", 40)], "chest": [("x", 30)], "neck": [("x", 16)], "head": [("x", 20)],
               "upper_arm": [("y", 30), ("z", -70)], "forearm": [("x", -20), ("y", -60)], "fingers": [("y", 30)]},
    # --- shots 4-6: falling, and it has all gone (ONTRAIN's air poses) ------------------------------
    "flail_a": {"spine": [("x", -6)], "chest": [("x", -6), ("z", 12), ("y", 10)], "head": [("x", -16)],
                "thigh.L": [("x", -72), ("y", -24)], "shin.L": [("x", 92)], "thigh.R": [("x", 36), ("y", 16)], "shin.R": [("x", 30)],
                "upper_arm.L": [("y", -40), ("x", 46)], "forearm.L": [("x", -24)],
                "upper_arm.R": [("y", -80), ("x", -10)], "forearm.R": [("y", 16)], "fingers": [("y", -12)]},
    "flail_b": {"spine": [("x", -6)], "chest": [("x", -6), ("z", -12), ("y", -10)], "head": [("x", -16)],
                "thigh.R": [("x", -72), ("y", 24)], "shin.R": [("x", 92)], "thigh.L": [("x", 36), ("y", -16)], "shin.L": [("x", 30)],
                "upper_arm.R": [("y", 40), ("x", 46)], "forearm.R": [("x", -24)],
                "upper_arm.L": [("y", 80), ("x", -10)], "forearm.L": [("y", -16)], "fingers": [("y", -12)]},
    # spread out like a skydiver, arms and legs wide
    "spread": {"upper_arm": [("y", -10), ("x", 20)], "forearm": [("y", -20)], "fingers": [("y", -20)],
               "thigh": [("y", -20), ("x", 10)], "shin": [("x", 30)], "head": [("x", -20)]},
    # what can you do: elbows in, forearms out and up, palms open, shoulders up (ONTRAIN's)
    "shrug": {"shoulder": [("y", -12)], "upper_arm": [("y", 58), ("x", -8)], "forearm": [("y", -84)], "hand": [("y", -20)],
              "fingers": [("y", -14)], "head": [("y", 10), ("x", 4)], "thigh": [("x", -10)], "shin": [("x", 14)]},
}
