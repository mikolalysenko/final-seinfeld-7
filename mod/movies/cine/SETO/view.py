"""The original canyon and moon behind the statue during the camera orbit."""

from functools import lru_cache

import cv2
import numpy as np
from gang import at_keys

# Left and right limits of the statue including the arrow fletching, and
# the top of the supporting rock at its left, middle and right toes.
LEDGE = [
    (0,(160,277,105,103,106)), (6,(135,249,108,105,106)),
    (12,(101,218,113,110,114)), (18,(85,195,125,119,125)),
    (24,(108,201,141,136,141)), (30,(118,192,154,150,154)),
    (36,(124,196,168,163,166)), (48,(116,208,169,164,170)),
    (60,(111,218,169,165,173)), (70,(111,218,169,165,173)),
]
MOON = [(0,(49.5,28.4,30.2)),(6,(51.1,40.8,30.4)),(12,(56.6,54.2,30.4)),
        (18,(70.2,69,31)),(24,(100,82.8,33.4)),(30,(132.2,92.4,34.1)),
        (36,(143.8,101.5,36.3)),(42,(143.7,101.7,38.1)),(48,(143.5,101.5,39.9)),
        (54,(143.9,102.2,41.3)),(60,(143.8,101.2,42.2)),(70,(143.7,100.8,42.2))]


@lru_cache(maxsize=1)
def prepare_granite(ff7):
    from fs7 import config
    from PIL import Image

    target = config.WORK / "movies/SETO/cine/ledge-rock.png"
    raw = ff7(0)[127:216, 199:315].astype(np.float32)
    # Mirror the boundaries before wrapping the same ledge material around
    # the carved body. The source rock is below the old statue.
    tile = np.concatenate((raw, raw[:, ::-1]), axis=1)
    tile = np.concatenate((tile, tile[::-1]), axis=0)
    luma = tile @ np.array([.30,.59,.11],np.float32)
    color = np.clip(luma[...,None]*1.35 + tile*.30 + [4,4,5],0,255)
    target.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(color.astype(np.uint8)).save(target)


def wide(f, ff7, cut):
    # Stop the source before its own dissolve. Cine dissolves the two new
    # statue views and their backgrounds together.
    f = 0 if cut.first >= 100 else min(70, f)
    prepare_granite(ff7)
    original = ff7(f)
    y, x = np.indices(original.shape[:2], dtype=np.float32)
    left, right, yl, ym, yr = at_keys(LEDGE, f, smooth=False)
    ridge = np.interp(x.ravel(), [left, (left+right)/2, right], [yl,ym,yr]).reshape(x.shape)
    area = np.minimum.reduce([x-left, right-x, ridge-y])
    cover = np.clip(area + 1, 0, 1)[..., None]

    cx, cy, radius = at_keys(MOON, f, smooth=False)
    # f12 shows the entire moon and its halo against free sky. Displace
    # the sky separately outside the halo to avoid sampling the old guardian.
    mx = (x-cx)*(30.4/radius) + 56.6
    my = (y-cy)*(30.4/radius) + 54.2
    halo = np.clip((radius*1.68-np.hypot(x-cx,y-cy))/12,0,1)[...,None]
    donor = ff7(12)
    moon = cv2.remap(donor, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    sky = cv2.remap(ff7(0)[:58,93:257], (x-cx)*.81, (y-cy)*.62+27,
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    field = sky*(1-halo)+moon*halo
    r,g,b = original.astype(np.float32).transpose(2,0,1)
    # Purple around arrows and between legs already belongs to the sky.
    # Only cover the stone and arrow silhouette and its antialiased rim.
    shape = ((r+6 > b*.80) & (g+6 > b*.58)).astype(np.uint8)
    near = cv2.dilate(shape,np.ones((5,5),np.uint8))
    edge = cv2.GaussianBlur(near.astype(np.float32),(0,0),1.15)
    cover *= edge[...,None]
    return np.clip(original*(1-cover)+field*cover,0,255)


def close(f, ff7, cut):
    # Only the left quarter of the close-up is open night sky. The thin
    # silhouette at the bottom is the supporting shelf, visible at the cut.
    prepare_granite(ff7)
    frame = ff7(96)
    y, x = np.indices(frame.shape[:2], dtype=np.float32)
    sky = cv2.remap(frame[:203,:64],x*.67,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    edge = np.interp(x.ravel(),[0,60,81,111,128,138,165,216,319],
                     [229,229,224,218,219,214,220,215,214]).reshape(x.shape)
    keep = np.clip(y-edge,0,1)[...,None]
    return sky*(1-keep)+frame*keep
