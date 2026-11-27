"""Continue the reactor gallery, bent top rail and broken deck behind the sheltering pair."""
from functools import lru_cache

import cv2
import numpy as np


def mask(points, blur=1.0):
    a = np.zeros((224, 320), np.float32)
    cv2.fillPoly(a, [np.rint(points).astype(np.int32)], 1)
    return cv2.GaussianBlur(a, (0, 0), blur)[..., None] if blur else a[..., None]


def sample(pic, u, v):
    return cv2.remap(pic, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT_101)


def over(background, foreground, alpha):
    return background + (foreground - background) * alpha


@lru_cache(maxsize=1)
def gallery(ff7):
    y, x = np.indices((224, 320), dtype=np.float32)
    early, wide, end = (ff7(f) for f in (65, 84, 119))
    # The entering arm covers the left end in the first view. The huddle
    # uncovers the wall, the near upright and the full rail behind this spot.
    wall = over(early, wide, mask([(0,83),(56,83),(58,114),(0,114)]))
    wall = over(wall, end, mask([(0,110),(59,110),(56,147),(0,168)]))
    rails = np.zeros_like(wall)
    alpha = np.zeros_like(x)[..., None]
    def lay(pic, a):
        nonlocal rails, alpha
        rails = over(rails, pic, a)
        alpha = np.maximum(a, alpha)
    # For the hidden uprights and lower tube, repeat the metal section from
    # the visible near bay. Its highlight and the shadow on the underside
    # stay in their original picture rows.
    for at in (20, 84, 150):
        u = x - at + 20
        center = at - (y-120)*.112
        a = np.clip(3.4 - abs(x-center), 0, 1) * np.clip(y-117,0,1) * np.clip(194-y,0,1)
        lay(sample(end, u, np.clip(y,119,173)), a[...,None])
    u = 32 + np.abs((x-26)%62-31)
    lay(sample(wall,u,y), mask([(0,145),(204,145),(205,151),(0,153)],.5))
    # Both views expose the curved termination. It is open beneath the bend.
    lay(wall, mask([(0,113),(155,113),(171,110),(184,103),(190,96),(196,97),
                    (198,103),(193,111),(184,117),(169,123),(0,124)],.45))
    # The broken right edge and black underside are clear late. The left half
    # carries the chipped metal texture and the strip along the deck lip.
    deck = sample(early, 42+np.abs((x+12)%147-73.5), np.clip(y,194,223))
    deck = over(deck, end, np.clip((x-195)/29,0,1)[...,None])
    deck_mask = mask([(0,193),(106,193),(168,192),(204,191),(220,193),
                      (221,199),(255,204),(252,224),(0,224)],.5)
    return wall, rails, alpha, deck, deck_mask


def blast(f, ff7, cut):
    fr = ff7(f)
    wall, rails, rail_alpha, deck, deck_alpha = gallery(ff7)
    y,x = np.indices(fr.shape[:2], dtype=np.float32)
    # Bring the moving fire back from the unobstructed area above the pipe.
    # Between the uprights the left wall gives way to the open, burning bay.
    fire = sample(fr, 204 + x*.32, np.clip(30 + (y-90)*.52, 18, 105))
    far_wall = sample(wall, np.clip(x*.74,0,63), np.clip(49+(y-86)*.62,45,111))
    opening = np.clip((x-50)/118 + (y-114)/150,0,1)[...,None]
    under = over(far_wall,fire,opening)
    back = over(wall,under,np.clip((y-110)/16,0,1)[...,None])
    # The developing fire bleaches the right side of the cylinder and the
    # gallery. Sample its colour above the actors and change its reach in
    # step with the original flare; source costume pixels cannot tint it.
    phase = np.interp(f,[65,75,82,91,103,119], [0,.09,.36,.62,.78,1])
    edge = 211 - 49*phase - .24*(y-92)
    factor = np.clip((x-edge+32)/66,0,1)
    factor = factor*factor*(3-2*factor)
    back = over(back,fire,factor[...,None])
    back = over(back,rails,rail_alpha)
    back = over(back,deck,deck_alpha)
    # The upper steel and stamped cylinder are clear before the runner
    # enters. The live fire sweeps the right-hand side again as he crouches.
    edge = np.interp(f,[65,70,74,78,84,90,96,106,119],[62,102,176,226,233,237,225,232,229])
    moving = mask([(-5,-5),(edge-31,-5),(edge-7,45),(edge+6,108),
                   (edge+8,181),(edge-6,195),(-5,200)],6.)
    lying = mask([(-3,185),(53,146),(84,133),(96,144),(125,156),(144,144),
                  (142,118),(176,120),(216,128),(312,145),(324,166),
                  (324,231),(179,231),(172,198),(112,197),(96,190),
                  (43,196),(23,209),(-3,211)],1.1)
    # Her body crosses the intervening beam during the native turn.
    lying = np.maximum(lying, mask([(136,115),(185,117),(299,143),(325,161),(325,227),
                                     (170,227),(165,185),(133,167)],3.))
    lying *= np.clip((93-f)/3,0,1)
    return over(fr,back,np.maximum(moving,lying))
