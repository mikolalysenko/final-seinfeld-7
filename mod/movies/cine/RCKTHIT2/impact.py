"""Moving matte for the ring of fire, booster lights and the native impact."""
import numpy as np

# Projected width of the parcel, cancellation centre, rotation about the
# vertical. At impact the stamp passes directly behind the rocket's nose.
MARKS = [
    (240, 149, 143, -56, -32), (258, 174, 143, -47, -29),
    (276, 203, 146, -34, -26), (294, 236, 148, -18, -23),
    (312, 271, 150, -4, -20), (330, 307, 153, 12, -17),
    (348, 346, 156, 28, -14), (366, 382, 159, 42, -11),
    (383, 414, 161, 58, -8),
]


def placement(f):
    rows = np.asarray(MARKS)
    return [np.interp(f, rows[:, 0], column) for column in rows.T[1:]]
