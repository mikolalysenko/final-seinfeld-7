"""Five hundred years later: _clifftop."""

CUT = {'shot': 3, 'frames': [633, 799], 'samples': 32, 'plate': {'fn': 'sandstone:canyon', 'over': 'picture:bars'}}

def build(c):
    import clifftop
    clifftop.build(c)
