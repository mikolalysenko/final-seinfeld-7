"""Native bridge scenery and the green motes crossing Susan's face."""

import cv2
import numpy as np


def portrait(f, ff7, cut):
    frame = ff7(f)
    y, x = np.indices(frame.shape[:2], dtype=np.float32)
    shot = cut.shot
    # Mark the original figures in display pixels. Keep the open ceiling,
    # windows and pewter rails around the face that is replacing them.
    if shot == 92:
        shape = x > 67 - np.maximum(0, y - 65) * 0.22
        sample = frame[16:166, 0:56]
    elif shot == 93:
        shape = (x > 25) | (y > 115)
        sample = ff7(7706)[21:99, 229:313]
    elif shot == 94:
        shape = abs(x - 155) < 62 + np.maximum(0, y - 38) * 1.13
        sample = frame[16:126, 245:318]
    elif shot == 95:
        shape = abs(x - 141) < 90 + np.maximum(0, y - 84) * 1.12
        sample = frame[16:150, 259:319]
    elif shot == 97:
        shape = (x > 54) & (x < 245 + (y - 90) * 0.19)
        sample = frame[16:164, 251:320]
    else:
        shape = ((x > 54 - (y - 45) * 0.14) & (x < 239 + np.maximum(0, y - 95))) | (
            (y > 127) & (x > 103)
        )
        sample = frame[16:107, 266:319]
    reflected = cv2.remap(
        sample,
        x * 0.74 + y * 0.20,
        y * 0.80 - x * 0.10,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    # Continue the out-of-focus bridge behind the actors. Keep its low
    # frequencies and add only the native fine grain from the empty railing.
    # This avoids repeating identifiable fittings across the erased area.
    work = cv2.resize(frame[16:168], (80, 38), interpolation=cv2.INTER_AREA).astype(
        np.uint8
    )
    hole = cv2.resize(
        shape[16:168].astype(np.uint8), (80, 38), interpolation=cv2.INTER_AREA
    )
    if hole.all():
        low = np.broadcast_to(np.median(sample.reshape(-1, 3), axis=0), (152, 320, 3))
    else:
        repaired = cv2.inpaint(work, hole, 4, cv2.INPAINT_TELEA)
        low = cv2.resize(repaired, (320, 152), interpolation=cv2.INTER_CUBIC)
    fine = reflected - cv2.GaussianBlur(reflected, (0, 0), 3.2)
    reflected[16:168] = low + np.clip(fine[16:168], -8, 8)
    matte = cv2.GaussianBlur(shape.astype(np.float32), (0, 0), 2.4)[..., None]
    return np.clip(frame * (1 - matte) + reflected * matte, 0, 255)


def motes(frame, f):
    image = frame.astype(np.float32)
    r, g, b = image.transpose(2, 0, 1)
    # Small, luminous drifting points have a bright core. The underlying
    # unlit face has broad green shading and must disappear during the fade.
    high = g - cv2.GaussianBlur(g, (0, 0), 5)
    seed = ((g > 83) & (g > r * 1.18) & (g > b * 1.16) & (high > 26)).astype(np.uint8)
    seed[:16] = 0
    seed[168:] = 0
    count, labels, boxes, centres = cv2.connectedComponentsWithStats(seed)
    out = np.zeros((224, 320, 4), np.float32)
    for label in range(1, count):
        x, y, w, h, area = boxes[label]
        if (
            max(w, h) > 17
            or max(w, h) > 1.65 * min(w, h)
            or area < 2
            or area < 0.48 * w * h
        ):
            continue
        cx, cy = centres[label]
        radius = max(1.0, (area / np.pi) ** 0.5)
        outer = round(2.4 * radius + 1)
        left, right = max(0, int(cx) - outer), min(320, int(cx) + outer + 1)
        top, bottom = max(16, int(cy) - outer), min(168, int(cy) + outer + 1)
        yy, xx = np.mgrid[top:bottom, left:right]
        glow = np.exp(-1.35 * ((xx - cx) ** 2 + (yy - cy) ** 2) / radius**2)
        core = frame[y : y + h, x : x + w][labels[y : y + h, x : x + w] == label].max(
            axis=0
        )
        # Only the measured particle position, radius and peak colour travel
        # in front of Susan. Never carry a patch of the original face with it.
        patch = out[top:bottom, left:right]
        use = glow > patch[..., 3]
        patch[use, :3] = core
        patch[use, 3] = glow[use]
    out[168:, :, 3] = 1
    return out
