"""Poses for C_SCENE3 (Newman as in C_SCENE2; Jerry's are gang.POSES) (tools/cine/stage.py; the base poses are gang.POSES): turns in
degrees about the character's own axes, parents first. A family name (upper_arm) is mirrored for
the right side."""
from gang import POSES as GANG

POSES = {
    **GANG,
    # asleep upright in the crystal: arms hanging a little out from his sides, hands open, legs
    # straight and slack, head a little bowed
    "float": {"upper_arm": [("y", 66), ("x", 4)], "forearm": [("x", -8), ("y", -6)], "fingers": [("y", 16)],
              "thigh.L": [("y", -3)], "thigh.R": [("y", 3)], "neck": [("x", 4)], "head": [("x", 8)]},
}
