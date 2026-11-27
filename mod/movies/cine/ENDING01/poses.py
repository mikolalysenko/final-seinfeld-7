"""The final fall and the quiet confrontation; the canonical cast rigs."""
from gang import POSES as GANG

POSES = {
    **GANG,
    'adrift': {'spine': [('x', -4)], 'chest': [('x', -4)], 'head': [('x', 7)],
               'upper_arm': [('y', 40), ('x', 15)], 'forearm': [('x', -18)],
               'fingers': [('y', 15)], 'thigh.L': [('x', -14)], 'shin.L': [('x', 23)],
               'thigh.R': [('x', 9)], 'shin.R': [('x', 12)]},
    'steady': {'spine': [('x', -2)], 'chest': [('x', -2)], 'head': [('x', -2)],
               'upper_arm': [('y', 67), ('x', 8)], 'forearm': [('x', -12)],
               'fingers': [('y', 18)], 'thigh.L': [('x', -4)], 'shin.L': [('x', 8)],
               'thigh.R': [('x', 3)], 'shin.R': [('x', 6)]},
}
