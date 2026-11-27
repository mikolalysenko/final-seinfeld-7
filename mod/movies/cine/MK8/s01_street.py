"""The same Vandelay banner before the blast as in the live street field."""
import sign

CUT = {
    'shot': 1, 'frames': [0, 6],
    'note': 'Vandelay banner remains fixed on the street wall at movie entry',
    'plate': {'fn': 'sign:plate'}, 'samples': 1,
}


def build(c):
    sign.build(c)
