"""Project the cancellation mark onto the original seal and its rolling highlights."""
import math

import numpy as np


def picture(f, ff7, cut):
    import cv2
    # During the dissolve the outgoing Susan comes from the lower Cine layer.
    # Start its incoming layer with the first clean close-up of the orb:
    # blending original frames here would put Aerith's hair over Susan's.
    g = max(f, 683) if f < 761 else f
    frame = ff7(g).copy()
    if f >= 852:
        return frame
    r, green, b = frame.transpose(2, 0, 1)
    mask = (green-r > 22) & (b-r > 9) & (green > 98) & (green >= b-4)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return frame
    x, y, width, height, area = max(stats[1:], key=lambda row: row[4])
    if area < 80 or min(width, height) < .65*max(width, height):
        return frame
    # A cancellation ring and three short waves follow the rotating glass.
    # The mark narrows, disappears around the limb, and returns on the rebound.
    phase = (g-687)*.058
    face = math.cos(phase)
    if face <= .15:
        return frame
    yy, xx = np.mgrid[:224, :320]
    nx = (xx - (x+width*.5))/(width*.5)
    ny = (yy - (y+height*.5))/(height*.5)
    nz = np.sqrt(np.maximum(0, 1-nx*nx-ny*ny))
    u = nx*face - nz*math.sin(phase)
    v = ny + .18
    radius = np.hypot(u, v)
    ring = np.exp(-((radius-.29)/.026)**2)
    waves = np.zeros_like(ring)
    for offset in (-.115, 0, .115):
        waves = np.maximum(waves, np.exp(-((v-offset-.027*np.sin(u*16))/.021)**2))
    waves *= np.clip((.44-np.abs(u-.32))*20, 0, 1)
    ink = np.maximum(ring, waves) * (nz > .05) * face * min(1, width/38)
    return frame * (1-ink[:,:,None]*np.array([.16, .23, .21]))


def camera(c, first):
    # These four inserts have no live actors. The actual moving camera,
    # glass reflections and water are already in the photographed plate.
    c.camera.key(first, pos=(0,-3,1), target=(0,0,1), zoom=300)
