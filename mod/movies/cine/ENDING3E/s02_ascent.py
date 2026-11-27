"""Five hundred years later: ascent."""

CUT = {'shot': 2, 'frames': [359, 632], 'samples': 32, 'plate': {'fn': 'sandstone:canyon', 'over': 'picture:bars'}}

def build(c):
    import ascent
    ascent.build(c)
