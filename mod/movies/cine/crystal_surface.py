"""Reconstruct the inner mineral from unobstructed areas of the original crystal."""

import cv2
import numpy as np


def interior(frame, donor, region, motion, zoom=1.0):
    """A moving face of the same crystal behind the sleeper and his hair."""
    yy, xx = np.indices(region.shape, dtype=np.float32)
    # Reflections repeat across facet boundaries. Turn the source strip as
    # well as scaling it so a crack does not repeat along a straight scanline.
    mx = (xx * 0.53 + yy * 0.25) / zoom + motion
    my = (yy * 0.87 - xx * 0.19) / zoom + motion * 0.35
    rock = cv2.remap(donor, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    light = np.clip(0.78 + (1 - xx / 320) * 0.28 - yy / 224 * 0.12, 0, 1.2)
    rock = rock * light[..., None]
    mask = cv2.GaussianBlur(region.astype(np.float32), (0, 0), 1.5)[..., None]
    return np.clip(frame * (1 - mask) + rock * mask, 0, 255)


def facet(frame, x_at_top, x_at_bottom, strength):
    """The broad front face catches light above the cast inside the mineral."""
    yy, xx = np.indices(frame.shape[:2], dtype=np.float32)
    edge = x_at_top + (x_at_bottom - x_at_top) * yy / 224
    distance = xx - edge
    weight = np.clip(1 - distance / 68, 0, 1) * np.clip(distance + 1, 0, 1)
    overlay = np.zeros((*xx.shape, 4), np.float32)
    overlay[..., :3] = [93, 175, 182]
    overlay[..., 3] = weight * strength
    return overlay
