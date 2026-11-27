"""Shot 3's first frame (f37): FF7 cuts away from the shoulder at f38, not where the extraction's
shot list puts the cut, so the flash of shot 2 (s02_flash) runs one frame on."""

import s02_flash

CUT = {
    "shot": 3,
    "frames": [37, 37],
    "note": "the shoulder's last frame",
    "plate": {"fn": "stone:flash"},
}


def build(c):
    s02_flash.build(c)  # the same staging
