"""Reproject the wall plate through the eight moving frames, then hold on the drum."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

# Upper left, upper right, lower right, lower left in the 320x224 film.
# Tracked against the tank ribs and the green panel, independently of the gate.
CORNERS = [
    [(157.7, -22.0), (261.4, -25.6), (263.0, 14.2), (153.8, 16.8)],
    [(153.3, -5.1), (255.5, -7.1), (256.9, 31.8), (149.2, 32.9)],
    [(149.5, 9.3), (250.4, 8.7), (251.7, 47.0), (145.2, 46.6)],
    [(146.3, 21.2), (246.1, 21.9), (247.3, 59.7), (141.7, 58.1)],
    [(143.7, 30.5), (242.7, 32.1), (243.8, 69.6), (138.9, 67.0)],
    [(141.7, 37.3), (240.2, 39.7), (241.2, 76.9), (136.8, 73.5)],
    [(140.5, 41.6), (238.6, 44.4), (239.6, 81.4), (135.5, 77.6)],
    [(140.0, 43.0), (238.0, 46.0), (239.0, 83.0), (135.0, 79.0)],
]


@lru_cache(maxsize=8)
def plate(index):
    import cv2

    with Image.open(Path(__file__).with_name("enamel.png")) as art:
        texture = np.asarray(art.convert("RGB").resize((218, 80), Image.Resampling.LANCZOS))
    source = np.float32([(0, 0), (217, 0), (217, 79), (0, 79)])
    target = np.float32(CORNERS[index]) * 2
    matrix = cv2.getPerspectiveTransform(source, target)
    color = cv2.warpPerspective(texture, matrix, (640, 448), borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpPerspective(np.ones((80, 218), np.float32), matrix, (640, 448))
    # Sample the enamel and its edge together so no dark fringe appears on the letters.
    face = cv2.resize(color * mask[:, :, None], (320, 224), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(mask, (320, 224), interpolation=cv2.INTER_AREA)
    shadow = cv2.warpAffine(alpha, np.float32([[1, 0, 1], [0, 1, 1.5]]), (320, 224))
    return face, alpha[:, :, None], shadow[:, :, None]


def picture(f, ff7, cut):
    source = ff7(f).astype(np.float32)
    face, alpha, shadow = plate(min(f - 52, len(CORNERS) - 1))
    # The standoffs cast a short shadow on the shell. The reactor's green
    # uplight keeps the cream lettering in the same light as the old marking.
    return np.clip(source * (1 - 0.43 * shadow) * (1 - alpha) + face * [0.82, 0.93, 0.88], 0, 255)
