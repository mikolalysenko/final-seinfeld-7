"""The original canyon behind the running family, reconstructed from nearby exposures."""

from functools import lru_cache

import cv2
import numpy as np


def limbs(image, f):
    r, g, b = image.astype("float32").transpose(2, 0, 1)
    red = (r > 1.47 * g + 4) & (r > 1.35 * b + 3) & (r - g > 17)
    red[:16] = False
    red[168:] = False
    if f > 733:
        y, x = np.mgrid[:224, :320]
        # Once the camera looks over the cliff, the family occupies only its
        # lower edge. Keep the little flock flying across the actual city.
        red &= (x > 54) & (x < 190) & (y > max(108, min(146, 112 + f - 733)))
    seed = cv2.morphologyEx(
        red.astype("uint8"),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5)),
    )
    outline = np.zeros_like(seed)
    for edge in cv2.findContours(seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(edge)
        if w * h < (2 if f < 230 else 17):
            continue
        shape = np.zeros_like(seed)
        cv2.drawContours(shape, [cv2.convexHull(edge)], -1, 255, -1)
        # Include dark feet, the shadow directly under them and the luminous
        # tip of the tail. The dust farther down the path belongs to the plate.
        size = max(2, min(12, round(h * 0.12)))
        shape = cv2.dilate(
            shape,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * size + 1, 2 * size + 1)),
        )
        # The tail flame has a near-white centre, a peach rim and a broad
        # halo. Grow from the coloured animal into these adjacent highlights.
        near = cv2.dilate(shape, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
        hot = (
            (r > 152) & (g > 94) & (r > b * 1.15) & (r > g * 1.06) & (near != 0)
        ).astype("uint8")
        hot = (
            cv2.dilate(hot, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            * 255
        )
        outline |= shape | hot
    if 633 <= f <= 640:
        # The two cubs pass immediately across the lens. Dark ears and pale
        # mane tips extend well outside the rust-coloured silhouettes.
        if f < 639:
            outline[16:168] = 255
        else:
            outline[20:168, :198] = 255
    if 633 <= f <= 723:
        # The flame crosses open sky above the adult even after the red tail
        # touches the picture edge and loses its connection to the tip.
        yellow = (r > 180) & (g > 115) & (r > b * 1.22) & (g > b * 1.12)
        outline |= cv2.dilate(yellow.astype("uint8"), np.ones((13, 13), "uint8")) * 255
    outline[:16] = 0
    outline[168:] = 0
    return outline


@lru_cache(maxsize=112)
def source(ff7, f):
    a = ff7(f).astype("uint8")
    return a, cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), limbs(a, f)


def projected(a, b, pa, mb):
    """Find the motion of fixed stones around the moving animals."""
    pts, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pa, None, winSize=(21, 21), maxLevel=3)
    if pts is None:
        return None
    rev, back, _ = cv2.calcOpticalFlowPyrLK(
        b, a, pts, None, winSize=(21, 21), maxLevel=3
    )
    q = pts[:, 0]
    valid = (
        (ok.ravel() != 0)
        & (back.ravel() != 0)
        & (np.linalg.norm(rev - pa, axis=2).ravel() < 1.5)
    )
    xy = np.rint(q).astype(int)
    valid &= (xy[:, 0] >= 0) & (xy[:, 0] < 320) & (xy[:, 1] >= 17) & (xy[:, 1] < 167)
    valid &= mb[np.clip(xy[:, 1], 0, 223), np.clip(xy[:, 0], 0, 319)] == 0
    p, q = pa[valid, 0], q[valid]
    if len(p) < 7:
        return None
    warp, inliers = cv2.estimateAffine2D(
        p, q, method=cv2.RANSAC, ransacReprojThreshold=2.6
    )
    if warp is None or inliers.sum() < 8 or not 0.45 < np.linalg.det(warp[:, :2]) < 2.1:
        return None
    yy, xx = np.mgrid[:224, :320].astype("float32")
    mx, my = (xx * row[0] + yy * row[1] + row[2] for row in warp.astype("float32"))
    # Use local support on the sides of the hole to accommodate parallax.
    delta = q - (p @ warp[:, :2].T + warp[:, 2])
    control = np.zeros((28, 40, 3), "float32")
    for (x, y), (dx, dy) in zip(p, delta):
        if max(abs(dx), abs(dy)) < 7:
            control[min(27, int(y / 8)), min(39, int(x / 8))] += (dx, dy, 1)
    control = cv2.GaussianBlur(control, (0, 0), 2.7)
    local = cv2.resize(
        control[:, :, :2] / np.maximum(control[:, :, 2:], 0.035), (320, 224)
    )
    return mx + local[:, :, 0], my + local[:, :, 1]


def canyon(f, ff7, cut):
    a, gray, mask = source(ff7, f)
    if not mask.any():
        return a
    available = np.full_like(mask, 255)
    available[:17] = 0
    available[167:] = 0
    points = cv2.goodFeaturesToTrack(gray, 230, 0.012, 4, mask=available & ~mask)
    # Build the low-frequency fill from unobstructed pixels on the same
    # scanline. This preserves the change from sky to sandstone across the
    # horizon and avoids dragging a dark mane or a bright tail through a hole.
    body = a[16:168].astype("float32")
    m = mask[16:168] != 0
    rows = np.arange(320)
    low = cv2.GaussianBlur(body, (0, 0), 3)
    for y in range(len(m)):
        valid = np.flatnonzero(~m[y])
        if len(valid) > 4:
            for k in range(3):
                low[y, :, k] = np.interp(rows, valid, low[y, valid, k])
        elif y > 0:
            low[y] = low[y - 1]
    yy, xx = np.mgrid[:152, :320].astype("float32")
    earth = ff7(260)[42:135, 0:52]
    tex = cv2.remap(
        earth,
        xx + f * 0.85,
        yy + f * 0.39,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    grain = tex - cv2.GaussianBlur(tex, (0, 0), 3.5)
    if f >= 633:
        blue = np.clip((low[..., 2] - low[..., 0] + 3) / 18, 0, 1)
        grain *= 1 - blue[..., None]
    clean = a.copy()
    clean[16:168] = np.where(m[..., None], np.clip(low + grain * 0.88, 0, 255), body)
    start, end = (0, 358) if f < 359 else (359, 632) if f < 633 else (633, 977)
    if points is not None and len(points) >= 8:
        colors = np.zeros_like(a, "float32")
        weights = np.zeros(mask.shape, "float32")
        border = cv2.dilate(mask, np.ones((17, 17), "uint8")) - mask
        for delta in (4, -4, 9, -9, 17, -17, 30, -30):
            other = f + delta
            if not start <= other <= end:
                continue
            donor, g, mate = source(ff7, other)
            maps = projected(gray, g, points, mate)
            if maps is None:
                continue
            mx, my = maps
            safe = (
                cv2.remap(
                    mate,
                    mx,
                    my,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=255,
                )
                == 0
            )
            safe &= (my >= 17) & (my <= 166)
            moved = cv2.remap(donor, mx, my, cv2.INTER_LINEAR).astype("float32")
            ring = safe & (border != 0)
            if ring.sum() < 30:
                continue
            difference = np.abs(moved - a).mean(axis=2)
            error = np.percentile(difference[ring], 65)
            if error > 15:
                continue
            # Feather every donor separately so uncovered boundaries never
            # acquire the hard triangular outlines of a warped source image.
            weight = np.minimum(
                cv2.distanceTransform(safe.astype("uint8"), cv2.DIST_L2, 3) / 8, 1
            )
            weight *= np.exp(-error / 8)
            weights += weight
            colors += moved * weight[..., None]
        coverage = np.minimum(weights, 0.98) * (mask != 0)
        clean = np.clip(
            clean * (1 - coverage[..., None])
            + colors / np.maximum(weights[..., None], 1e-5) * coverage[..., None],
            0,
            255,
        ).astype("uint8")
    if 633 <= f <= 723:
        from gang import at_keys

        # The summit rim is below the same cloud bank on either side of the
        # family. Rebuild both planes separately where the old cast hid them.
        yy, xx = np.mgrid[:224, :320].astype("float32")
        horizon = at_keys(
            [
                (633, 113),
                (650, 112),
                (687, 113),
                (700, 120),
                (709, 132),
                (717, 146),
                (723, 152),
            ],
            f,
            smooth=False,
        )
        rim = horizon + 0.027 * (xx - 150) + 1.7 * np.sin(xx * 0.024)
        sky = ff7(732)[16:85]
        sy = (yy - 16) * 0.53 + (f - 685) * 0.022
        sky = cv2.remap(
            sky,
            xx + (f - 685) * 0.12,
            sy,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        # A clear patch of the same sunlit rim, including its pebble grain.
        chip = ff7(698)[145:167, 291:320].astype(np.float32)
        grain = chip - cv2.GaussianBlur(chip, (0, 0), 2.1)
        noise = cv2.remap(
            grain,
            xx * 0.83 + yy * 0.26 + (f - 652) * 0.27,
            yy * 0.91 - xx * 0.20,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        # A broad sunlit plane across the ledge. Use the two exposed edges
        # for its illumination, smoothing out the shadows of the old family.
        level = np.median(chip.reshape(-1, 3), axis=0)
        light = 1.04 - 0.10 * (xx / 320) - 0.06 * np.maximum(0, yy - rim) / 52
        floor = np.clip(level * light[..., None] + np.clip(noise, -14, 14), 0, 255)
        # The distant green hills rise into the gap under the cloud bank
        # during the pullback. Their original horizon is visible at the sides.
        if f >= 697:
            # Align the open hillside from the next view by its crest at both
            # edges of the shot. Preserve the contours of the distant hills.
            view = ff7(728)

            def crests(img):
                heights = []
                for strip in (img[:, :22], img[:, -22:]):
                    line = np.median(strip, axis=1)
                    green = (line[:, 1] > line[:, 0] + 3) & (
                        line[:, 1] > line[:, 2] - 9
                    )
                    valid = np.flatnonzero(
                        green
                        & (np.arange(len(line)) > 90)
                        & (np.arange(len(line)) < 165)
                    )
                    heights.append(int(valid[0]) if len(valid) else 163)
                return heights

            offset = np.subtract(crests(view), crests(ff7(f)))
            mapped_y = yy + offset[0] * (1 - xx / 319) + offset[1] * xx / 319
            hills = cv2.remap(
                view,
                xx,
                mapped_y.astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            reach = np.clip((hills[..., 1] - hills[..., 0]) / 12, 0, 1)
            reach *= np.clip((hills[..., 1] - hills[..., 2] + 20) / 35, 0, 1)
            reach *= np.clip((yy - 94) / 12, 0, 1)
            sky = sky * (1 - reach[..., None]) + hills * reach[..., None]
        ground = np.clip(yy - rim + 0.6, 0, 1)[..., None]
        surface = sky * (1 - ground) + floor * ground
        # Feather into open native terrain and clouds instead of copying the
        # previous animal's shadow or interpolating sky down over the ledge.
        w = (
            cv2.GaussianBlur(
                cv2.dilate(mask, np.ones((9, 9), "uint8")), (0, 0), 3
            ).astype("float32")
            / 255
        )
        weight = at_keys([(633, 1), (710, 1), (723, 0)], f, smooth=False) * w[..., None]
        clean = np.clip(clean * (1 - weight) + surface * weight, 0, 255).astype("uint8")
    clean[:16] = clean[16]
    clean[168:] = 0
    return clean
