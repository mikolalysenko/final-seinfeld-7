"""The fire obscures the banner, then reveals it for the return to gameplay."""
import sign

CUT = {
    'shot': 2, 'frames': [7, 51],
    'note': 'Vandelay banner stays fixed beneath the fire and flash',
    'plate': {'fn': 'sign:plate'}, 'samples': 1,
}


def build(c):
    sign.build(c)
