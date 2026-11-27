"""Shot 5 (f139-144): the rest of shot 4's staging (common.lens_scene): Jerry's jacket and legs
go past the lens, and he is gone.

The same shaft remains visible through the close pass."""
from common import lens_scene

CUT = {
    "shot": 5, "frames": [139, 144],
    "note": "Jerry's jacket and legs go past the lens",
    "plate": {"fn": "backs:lens"},
}


def build(c):
    lens_scene(c)
