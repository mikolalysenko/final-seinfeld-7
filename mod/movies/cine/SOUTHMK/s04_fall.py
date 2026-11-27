"""Shot 4 (f120-138): Jerry comes down between the girders face-down at the camera, which looks
straight up; arms and legs going, the stand on his back, he grows and his mouth opens as he gets
close, until his face fills the picture (common.lens_scene, shared with shot 5).

The fixed view up the original shaft follows Jerry through the opening."""
from common import lens_scene

CUT = {
    "shot": 4, "frames": [120, 138],
    "note": "Jerry falls face-down at the camera between the girders, mouth opening, until his face fills the picture",
    "plate": {"fn": "backs:lens"},
}


def build(c):
    lens_scene(c)
