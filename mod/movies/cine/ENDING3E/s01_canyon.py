"""Five hundred years later: canyon."""

CUT = {'shot': 1, 'frames': [161, 358], 'samples': 32, 'plate': {'fn': 'sandstone:canyon', 'over': 'picture:bars'}}

def build(c):
    import canyon
    canyon.build(c)
