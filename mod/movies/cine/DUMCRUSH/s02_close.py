"""Elaine looks for an escape while Jerry lolls in the wheelchair."""

CUT = {'shot': 2, 'frames': [150, 179], 'note': 'Elaine looks for an escape while Jerry remains blank in the rocking chair', 'plate': {'fn':'ravine:clinic'}, 'samples': 48, 'bloom': 0.08}


def build(c):
    import escape
    _, _, elaine = escape.close(c)
    # Read the danger, then turn: interpolate the head and neck together rather
    # than changing their direction on a single frame.
    for f in range(150, 180):
        t = min(1.0, max(0.0, (f - 160) / 12))
        u = t * t * (3 - 2 * t)
        elaine.pose(f, "brace", _shift=(0,-.03,0), spine=[("x",-3)], chest=[("x",-4)], head=[("x", -10), ("z", 28 - 46 * u)],
                    neck=[("x", -6), ("z", 16 - 28 * u)])
