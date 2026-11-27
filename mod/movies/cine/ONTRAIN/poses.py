"""Poses for ONTRAIN's Jerry (tools/cine/stage.py; the base poses are gang.POSES): turns in
degrees about the character's own axes, parents first. For a limb that hangs down ("x", -20)
swings it forward; ("y", -70) on an upper arm lifts it overhead from the T-pose, ("z", -80)
brings it round to the front. A family name (upper_arm) is mirrored for the right side; a side
named by itself is not: on upper_arm.R it is ("y", 70) that lifts and ("z", 80) that brings
it forward. `_shift` moves the hips, in fractions of the height."""
from gang import POSES as GANG

# a squat with the feet flat under the hips: the thigh forward by a, the shin back by b
# (it hangs a - b from the thigh), the foot turned level again
def squat(a, b, drop):
    return {"_shift": (0, 0, -drop), "thigh": [("x", -a)], "shin": [("x", b)], "foot": [("x", a - b)]}

POSES = {
    **GANG,
    # --- the ledge (seen from below and in front: what reads is what goes sideways) ---------------
    # he has looked over the edge: body back, one arm high and the other low, like a man on a wire
    "teeter": {"spine": [("x", -10)], "chest": [("x", -10), ("y", 14)], "neck": [("x", 10)], "head": [("x", 16)],
               "upper_arm.L": [("y", 34)], "upper_arm.R": [("y", 52)], "forearm": [("y", -8)],
               "fingers": [("y", -16)], "thigh.L": [("y", -8)], "thigh.R": [("y", 8)]},
    # ...and the other way
    "teeter_b": {"spine": [("x", -6)], "chest": [("x", -8), ("y", -14)], "neck": [("x", 10)], "head": [("x", 14)],
                 "upper_arm.L": [("y", -52)], "upper_arm.R": [("y", -34)], "forearm": [("y", -8)],
                 "fingers": [("y", -16)], "thigh.L": [("y", -8)], "thigh.R": [("y", 8)]},
    # what can you do: elbows in, forearms out and up, palms open, shoulders up, head on one side
    "shrug": {"shoulder": [("y", -12)], "upper_arm": [("y", 58), ("x", -8)], "forearm": [("y", -84)], "hand": [("y", -20)],
              "fingers": [("y", -14)], "head": [("y", 10), ("x", 4)]},
    # into the pool: the left arm straight up, feet together (the right hand pinches his nose: a reach target)
    "pool": {"chest": [("x", -4)], "head": [("x", -4)], "upper_arm.L": [("y", -82)], "forearm.L": [("y", -4)],
             "upper_arm.R": [("y", 50), ("x", -30)], "forearm.R": [("x", -80)], "fingers": [("y", 30)]},
    # in the air, and it has all gone: the left knee up and out, the right leg back, the left arm down behind him, the right one over the top...
    "air_a": {"spine": [("x", -6)], "chest": [("x", -6), ("z", 12), ("y", 10)], "head": [("x", 6)],
              "thigh.L": [("x", -72), ("y", -24)], "shin.L": [("x", 92)], "thigh.R": [("x", 36), ("y", 16)], "shin.R": [("x", 30)],
              "upper_arm.L": [("y", 58), ("x", 46)], "forearm.L": [("x", -24)],
              "upper_arm.R": [("y", 80), ("x", -10)], "forearm.R": [("y", 16)], "fingers": [("y", -12)]},
    # ...and the other way round
    "air_b": {"spine": [("x", -6)], "chest": [("x", -6), ("z", -12), ("y", -10)], "head": [("x", 6)],
              "thigh.R": [("x", -72), ("y", 24)], "shin.R": [("x", 92)], "thigh.L": [("x", 36), ("y", -16)], "shin.L": [("x", 30)],
              "upper_arm.R": [("y", -58), ("x", 46)], "forearm.R": [("x", -24)],
              "upper_arm.L": [("y", -80), ("x", -10)], "forearm.L": [("y", -16)], "fingers": [("y", -12)]},
    # --- the car's roof ------------------------------------------------------------------------
    # down on both feet: knees deep, elbows bent & asymmetric for natural balance (not a stiff T-pose)
    "land": {**squat(62, 102, 0.16), "spine": [("x", 22)], "chest": [("x", 14), ("z", -4)], "neck": [("x", -12)],
             "head": [("x", -14), ("z", 4)], "shoulder": [("y", -8)],
             "upper_arm.L": [("y", 18), ("x", -18)], "forearm.L": [("x", -34), ("y", -18)],
             "upper_arm.R": [("y", -24), ("x", -10)], "forearm.R": [("x", -28), ("y", 16)], "fingers": [("y", -14)]},
    # tipping forward: left arm wheeling high, right arm counter-balancing low, bent elbows
    "tip_fwd": {**squat(36, 54, 0.06), "spine": [("x", 26), ("z", 6)], "chest": [("x", 18), ("y", 15), ("z", 6)],
                "neck": [("x", -14)], "head": [("x", -12), ("y", -6)],
                "upper_arm.L": [("y", -32), ("z", -18)], "forearm.L": [("x", -32), ("y", -14)],
                "upper_arm.R": [("y", -48), ("z", 18)], "forearm.R": [("x", -26)], "fingers": [("y", -14)]},
    # tipping back: arms counter-wheel, hips drive forward, knees springy
    "tip_back": {**squat(22, 46, 0.035), "spine": [("x", -15), ("z", -6)], "chest": [("x", -13), ("y", -15)],
                 "neck": [("x", 10)], "head": [("x", 12), ("y", 6)],
                 "upper_arm.L": [("y", 42), ("z", -34)], "forearm.L": [("x", -36)],
                 "upper_arm.R": [("y", 46), ("z", 30)], "forearm.R": [("x", -28)], "fingers": [("y", -14)]},
    # and he has it: upright, knees relaxed, arms settling naturally (not rigid T-pose)
    "steady": {**squat(12, 18, 0.01), "spine": [("x", 2)], "chest": [("x", -4), ("y", 3)], "head": [("x", -4), ("z", 5)],
               "upper_arm.L": [("y", 60), ("x", -6)], "forearm.L": [("x", -26), ("y", 8)],
               "upper_arm.R": [("y", -64), ("x", 4)], "forearm.R": [("x", -20), ("y", -8)], "fingers": [("y", 14)]},
    # --- close on the roof ------------------------------------------------------------------------
    # on one knee, chest out, chin up (the hands are on his lapels: reach targets)
    "proud": {"_base": "knee", "spine": [("x", -4)], "chest": [("x", -6)], "neck": [("x", -4)], "head": [("x", -10), ("z", 14)],
              "fingers": [("y", 40)]},
    # he has seen the tunnel beam: head snaps left toward the girder, eyes wide, arms jolting off lapels
    "seen": {"_base": "knee", "spine": [("x", -8)], "chest": [("x", -8), ("z", -8)], "neck": [("x", -6), ("z", -14)],
             "head": [("x", -4), ("z", -34)], "shoulder": [("y", -10)],
             "upper_arm.L": [("y", 42), ("x", -16)], "forearm.L": [("x", -64)],
             "upper_arm.R": [("y", -42), ("x", -16)], "forearm.R": [("x", -64)], "fingers": [("y", -12)]},
    # f65: last-split-second flinch — sees the yellow beam inches away, shoulders tense, arms jolting out
    "flinch": {"_base": "knee", "_shift": (0, 0.0, -0.02), "spine": [("x", -2)], "chest": [("x", 0), ("z", -6)],
               "neck": [("x", -2), ("z", -12)], "head": [("x", 2), ("z", -22)], "shoulder": [("y", -14)],
               "upper_arm.L": [("y", 38), ("x", -26)], "forearm.L": [("x", -52)],
               "upper_arm.R": [("y", -38), ("x", -26)], "forearm.R": [("x", -52)], "fingers": [("y", -16)]},
    # f66: THE BONK — upright at contact! Forehead pressed FLUSH into the steel beam, both arms flying out in shock!
    "bonk": {"_base": "knee", "_shift": (0, 0.01, -0.04), "spine": [("x", -4)], "chest": [("x", -6)],
             "neck": [("x", -10)], "head": [("x", -20), ("z", -14)], "shoulder": [("y", -18)],
             "upper_arm.L": [("y", 28), ("x", -14), ("z", 12)], "forearm.L": [("x", -28)],
             "upper_arm.R": [("y", -28), ("x", -14), ("z", -12)], "forearm.R": [("x", -28)], "fingers": [("y", -20)]},
    # f67+: clotheslined backwards off the beam: arms flung wide, legs whipping off the roof
    "flung": {"_shift": (0, 0, -0.18), "spine": [("x", -16)], "chest": [("x", -18)], "neck": [("x", -12)], "head": [("x", -22)],
              "upper_arm": [("y", -18), ("z", -26)], "forearm": [("y", -28)], "fingers": [("y", -18)],
              "thigh.L": [("x", -72)], "shin.L": [("x", 44)], "thigh.R": [("x", -54)], "shin.R": [("x", 60)]},
    # flat on his back, feet in the air, arms out on the roof
    "feet_up": {"spine": [("x", 2)], "neck": [("x", 4)], "head": [("x", 4)], "upper_arm": [("y", 10), ("z", 12)], "forearm": [("y", 8)],
                "thigh.L": [("x", -88)], "shin.L": [("x", 18)], "thigh.R": [("x", -72)], "shin.R": [("x", 34)], "foot": [("x", -10)]},
    # sitting up on the roof, legs out in front, hunched (the body is pitched back 24 degrees: the thighs lie flat)
    "sit": {"spine": [("x", 12)], "chest": [("x", 12)], "neck": [("x", 6)], "head": [("x", 8)],
            "thigh.L": [("x", -62), ("y", -8)], "thigh.R": [("x", -58), ("y", 10)], "shin.L": [("x", 14)], "shin.R": [("x", 4)],
            "foot": [("x", -20)], "upper_arm": [("y", 60)], "fingers": [("y", 16)]},
}
