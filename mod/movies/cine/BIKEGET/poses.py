"""Poses for BIKEGET (tools/cine/stage.py; the base poses are gang.POSES). A family name is
mirrored for the right side; a side named by itself is not (on upper_arm.R the y and z turns are
the other way round: ("y", -76) hangs it, as ("y", 76) hangs the left)."""
from gang import POSES as GANG


def _run(lead, lean=14, knee=1.0, arm=1.0):
    """A sprint's contact: the `lead` leg reaching out in front, the other driving back with its
    heel up, the opposite arm forward, forearms bent, the body leaning into it."""
    tr = "R" if lead == "L" else "L"
    s = 1.0 if lead == "L" else -1.0          # +1: the left leg leads, the right arm swings forward
    return {"_shift": (0, -0.02, -0.03), "spine": [("x", lean), ("z", 6 * s)], "chest": [("x", 4), ("z", 6 * s)],
            "neck": [("x", -lean * 0.6)], "head": [("x", -lean * 0.4), ("z", -8 * s)],
            f"thigh.{lead}": [("x", -52 * knee)], f"shin.{lead}": [("x", 28 * knee)], f"foot.{lead}": [("x", -6)],
            f"thigh.{tr}": [("x", 26 * knee)], f"shin.{tr}": [("x", 78 * knee)], f"foot.{tr}": [("x", 30)],
            # the arm on the lead leg's side swings back, the other forward
            f"upper_arm.{lead}": [("y", 72 * (1 if lead == "L" else -1)), ("x", 38 * arm)],
            f"upper_arm.{tr}": [("y", 72 * (1 if tr == "L" else -1)), ("x", -46 * arm)],
            f"forearm.{lead}": [("x", -70)], f"forearm.{tr}": [("x", -96)],
            "fingers": [("y", 60)]}


def _float(lead, lean=14, knee=1.0, arm=1.0):
    """Between footfalls: both feet off the ground, the `lead` knee high coming through."""
    tr = "R" if lead == "L" else "L"
    return {"_shift": (0, -0.02, 0.02), "spine": [("x", lean)], "chest": [("x", 4)], "neck": [("x", -lean * 0.6)],
            "head": [("x", -lean * 0.4)],
            f"thigh.{lead}": [("x", -66 * knee)], f"shin.{lead}": [("x", 86 * knee)], f"foot.{lead}": [("x", 10)],
            f"thigh.{tr}": [("x", 14 * knee)], f"shin.{tr}": [("x", 40 * knee)], f"foot.{tr}": [("x", 26)],
            "upper_arm.L": [("y", 74), ("x", 0)], "upper_arm.R": [("y", -74), ("x", 0)], "forearm": [("x", -84)],
            "fingers": [("y", 60)]}


def _walk(lead, swing=1.0):
    """A walk's contact: the `lead` heel out in front, the other leg behind on its toes, the
    opposite arm forward."""
    tr = "R" if lead == "L" else "L"
    return {"_shift": (0, 0, -0.015), "spine": [("x", 3)], "chest": [("z", (5 if lead == "L" else -5) * swing)],
            f"thigh.{lead}": [("x", -26)], f"shin.{lead}": [("x", 6)], f"foot.{lead}": [("x", -10)],
            f"thigh.{tr}": [("x", 16)], f"shin.{tr}": [("x", 18)], f"foot.{tr}": [("x", 18)],
            f"upper_arm.{lead}": [("y", 76 * (1 if lead == "L" else -1)), ("x", 22 * swing)],
            f"upper_arm.{tr}": [("y", 76 * (1 if tr == "L" else -1)), ("x", -24 * swing)],
            "forearm": [("x", -16)], "fingers": [("y", 20)]}


def _pass(lead):
    """A walk's passing: the `lead` leg carrying, the other swinging through bent."""
    tr = "R" if lead == "L" else "L"
    return {"_shift": (0, 0, 0.005), "spine": [("x", 3)],
            f"thigh.{lead}": [("x", 0)], f"shin.{lead}": [("x", 2)], f"thigh.{tr}": [("x", -10)], f"shin.{tr}": [("x", 36)],
            f"foot.{tr}": [("x", 14)], "upper_arm": [("y", 76), ("x", 0)], "forearm": [("x", -16)], "fingers": [("y", 20)]}


POSES = {
    **GANG,
    # Elaine's stride: a walk with some swing in it, four keys a cycle
    "stride_l": _walk("L", 1.3), "stride_fl": _pass("L"), "stride_r": _walk("R", 1.3), "stride_fr": _pass("R"),
    # climbing up into the cab or over the bed's side: one knee high, hands up on the frame
    "climb": {"_shift": (0, 0.02, -0.04), "spine": [("x", 26)], "chest": [("x", 6)], "neck": [("x", -16)],
              "thigh.L": [("x", -78)], "shin.L": [("x", 84)], "thigh.R": [("x", 8)], "shin.R": [("x", 20)],
              "upper_arm": [("y", 10), ("x", -40)], "forearm": [("x", -40)], "fingers": [("y", 40)]},
    # sitting (in the cab), hands up on a wheel or the dash
    "sit": {"_shift": (0, 0.04, -0.27), "thigh": [("x", -84)], "shin": [("x", 80)], "spine": [("x", 4)],
            "upper_arm": [("y", 50), ("x", -40)], "forearm": [("x", -50)], "fingers": [("y", 40)]},
    # standing in the bed of a moving truck, knees bent, one hand on the cab roof, braced
    "ride": {"_shift": (0, 0, -0.06), "thigh": [("x", -20), ("y", -10)], "shin": [("x", 34)], "foot": [("x", -12)],
             "spine": [("x", 10)], "upper_arm": [("y", 78), ("x", -24)], "forearm": [("x", -44)], "fingers": [("y", 50)]},
    # Jerry astride the bike: seat under his hips, knees out round the tank, feet back on the pegs,
    # leaning into the bars with his elbows bent (hands on the grips by reach where a shot shows them)
    "bike": {"_shift": (0, 0.06, -0.33), "thigh": [("x", -72), ("y", -14)], "shin": [("x", 92)], "foot": [("x", 20)],
             "spine": [("x", 22)], "chest": [("x", 8)], "neck": [("x", -16)], "head": [("x", -12)],
             "upper_arm": [("y", 44), ("z", -62), ("x", -6)], "forearm": [("x", -34), ("y", 10)], "fingers": [("y", 55)]},
    # a sprint, four keys a cycle: contact on the left, float, contact on the right, float
    "run_l": _run("L"), "run_fl": _float("R"), "run_r": _run("R"), "run_fr": _float("L"),
    # Susan in her long skirt: shorter, quicker steps, elbows in
    "trot_l": _run("L", lean=8, knee=0.6, arm=0.6), "trot_fl": _float("R", lean=8, knee=0.55, arm=0.6),
    "trot_r": _run("R", lean=8, knee=0.6, arm=0.6), "trot_fr": _float("L", lean=8, knee=0.55, arm=0.6),
    # George puffing: hunched, short strides, his left hand pressed to a stitch in his side
    "puff_l": {**_run("L", lean=24, knee=0.55, arm=0.5), "upper_arm.L": [("y", 58), ("x", 10), ("z", -20)],
               "forearm.L": [("y", 70), ("z", -40)], "hand.L": [("x", 20)], "neck": [("x", -18)], "head": [("x", -8)]},
    "puff_fl": {**_float("R", lean=24, knee=0.5, arm=0.5), "upper_arm.L": [("y", 58), ("x", 10), ("z", -20)],
                "forearm.L": [("y", 70), ("z", -40)], "hand.L": [("x", 20)], "neck": [("x", -18)], "head": [("x", -8)]},
    "puff_r": {**_run("R", lean=24, knee=0.55, arm=0.5), "upper_arm.L": [("y", 58), ("x", 10), ("z", -20)],
               "forearm.L": [("y", 70), ("z", -40)], "hand.L": [("x", 20)], "neck": [("x", -18)], "head": [("x", -8)]},
    "puff_fr": {**_float("L", lean=24, knee=0.5, arm=0.5), "upper_arm.L": [("y", 58), ("x", 10), ("z", -20)],
                "forearm.L": [("y", 70), ("z", -40)], "hand.L": [("x", 20)], "neck": [("x", -18)], "head": [("x", -8)]},
}
