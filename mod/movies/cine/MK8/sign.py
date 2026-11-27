"""Keep the field's Vandelay banner through the street explosion.

The field decal is at canvas (203,59); the fixed 320x224 movie viewport
starts at (32,8). All 52 frames share this camera. Let the original flash,
smoke and fire obscure the sign. Nothing is erased
from the surrounding explosion and no character image is introduced.
"""
from pathlib import Path

import numpy as np

DECAL = Path(__file__).resolve().parents[3] / 'backgrounds/MD8_1/vandelay.png'
_cache = {}


def decal():
    from PIL import Image
    if 'decal' not in _cache:
        _cache['decal'] = np.asarray(Image.open(DECAL).convert('RGBA'), dtype=np.float32)
    return _cache['decal']


def plate(f, ff7, cut):
    frame = ff7(f).astype(np.float32)
    reference = ff7(0).astype(np.float32)
    logo = decal()
    h, w = logo.shape[:2]
    x, y = 171, 51
    original = reference[51:51+h, 171:171+w]
    current = frame[y:y+h, x:x+w]
    # Invert an additive fire/flash blend. A saturated foreground pixel fully
    # hides the banner; unlit pixels keep exactly the field decal's color.
    transmission = np.clip((255-current) / np.maximum(255-original, 1), 0, 1).min(axis=2, keepdims=True)
    alpha = logo[..., 3:4] / 255
    frame[y:y+h, x:x+w] = np.clip(current + (logo[..., :3]-original)*transmission*alpha, 0, 255)
    return frame


def build(c):
    # Register the exact field asset in the cut's dependency record.
    DECAL.read_bytes()
    c.camera.key(c.first, pos=(0, -5, 1), target=(0, 0, 1), zoom=300)
