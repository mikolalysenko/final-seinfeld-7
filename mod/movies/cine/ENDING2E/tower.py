"""The Vandelay mark tracked to the face of the original enamel tower sign."""

from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def enamel():
    from PIL import Image

    source = (
        Path(__file__).resolve().parents[3] / "graphics/source/vandelay/master-mark.png"
    )
    with Image.open(source) as logo:
        logo = logo.crop(logo.getbbox()).resize((82, 80), Image.Resampling.LANCZOS)
        panel = Image.new("RGBA", (100, 100), (129, 92, 74, 255))
        panel.alpha_composite(logo, (9, 10))
        return np.array(panel.convert("RGB"), dtype=np.float32)


def lettering(f, ff7, cut):
    import cv2

    frame = ff7(f).astype(np.float32)
    t = (f - 4111) / 9
    # Inside edge of the surviving metal surround in the three plate views.
    marks = np.array(
        [
            [(112, 110), (136, 112), (135, 135), (111, 132)],
            [(112, 109), (136, 111), (135, 134), (111, 132)],
            [(112, 111), (136, 112), (135, 136), (111, 134)],
        ],
        np.float32,
    )
    quad = np.array(
        [np.interp(t, [0, 4 / 9, 1], v) for v in marks.reshape(3, 8).T], np.float32
    ).reshape(4, 2)
    matrix = cv2.getPerspectiveTransform(
        np.array([(0, 0), (99, 0), (99, 99), (0, 99)], np.float32), quad
    )
    sign = cv2.warpPerspective(enamel(), matrix, (320, 224), flags=cv2.INTER_AREA)
    alpha = cv2.warpPerspective(np.ones((100, 100), np.float32), matrix, (320, 224))
    surrounding = frame[106:140, 105:110].mean(axis=(0, 1))
    sign = sign * np.array([0.59, 0.47, 0.43]) + surrounding * 0.42
    # Smoke and reflected flashes light both the surrounding metal and the new enamel.
    fine = frame - cv2.GaussianBlur(frame, (0, 0), 2.7)
    sign += np.clip(fine, -9, 14) * 0.47
    return np.clip(frame + (sign - frame) * alpha[:, :, None], 0, 255)


def build(c):
    c.camera.key(c.first, pos=(0, -3, 0), target=(0, 0, 0), zoom=300)
