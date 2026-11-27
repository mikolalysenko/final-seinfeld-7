"""The enamel slogan bolted above No. 1's illuminated reactor marking."""

CUT = {
    "shot": 1,
    "frames": [52, 134],
    "samples": 1,
    "plate": {"fn": "placard:picture"},
}


def build(c):
    c.camera.key(c.first, pos=(0, -3, 0), target=(0, 0, 0), zoom=300)
