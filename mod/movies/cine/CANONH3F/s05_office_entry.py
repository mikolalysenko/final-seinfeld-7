"""Cover the original office frame misclassified at the end of the impact cut."""

CUT = {'shot': 5, 'frames': [135, 135], 'samples': 48, 'plate': {'fn':'window_view:blast','over':'window_view:desk'}, 'bloom': 0.38}

def build(c):
    import office
    office.build(c,6)
