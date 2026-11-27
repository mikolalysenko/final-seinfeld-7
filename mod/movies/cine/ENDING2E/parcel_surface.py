"""Paper, wrapping tape and twine projected onto the original moving meteor body.

The analytic surface is sampled in object space. The original shot supplies
its illumination, foreground city, impact light, debris and Lifestream.
"""

from functools import lru_cache
import numpy as np

# (frame, disc centre x/y, horizontal/vertical radii, roll, longitude).
# Display coordinates include the sixteen-line upper pad on the working canvas.
MARKS = {
    40: [
        (3798, 95, -29, 99, 107, -4, -12),
        (3813, 96, -26, 98, 102, -4, -11),
        (3900, 95, -28, 98, 103, -4, -9),
    ],
    41: [(3901, 142, -114, 192, 212, -8, 14), (3975, 142, -115, 192, 213, -8, 17)],
    62: [(4589, 155, -121, 218, 218, 1, 16), (4604, 155, -118, 220, 221, 1, 18)],
    64: [
        (4668, 89, 101, 75, 72, -3, -19),
        (4675, 85, 98, 52, 53, -3, -19),
        (4686, 80, 93, 28, 24, -3, -19),
        (4697, 73, 90, 9, 8, -3, -19),
        (4712, 277, 136, 6, 5, -3, -19),
        (4787, 261, 136, 7, 6, -3, -19),
    ],
    65: [
        (4788, 244, -38, 170, 185, 31, -16),
        (4811, 217, -28, 172, 178, 29, -13),
        (4842, 189, -11, 161, 172, 26, -9),
        (4863, 165, 5, 145, 168, 24, -6),
    ],
    73: [
        (5573, 204, -28, 116, 135, 0, -19),
        (5590, 200, -28, 115, 137, 0, -18),
        (5620, 194, -27, 110, 137, 0, -15),
        (5642, 186, -26, 106, 139, 0, -12),
    ],
    75: [
        (5713, 250, 75, 71, 91, 13, -16),
        (5739, 229, 78, 53, 59, 11, -11),
        (5770, 207, 82, 42, 49, 9, -8),
        (5804, 185, 85, 32, 39, 7, -6),
    ],
    91: [
        (7291, -120, 144, 189, 235, 24, -18),
        (7311, -82, 155, 186, 218, 23, -16),
        (7335, -8, 144, 181, 196, 22, -12),
        (7360, 43, 133, 153, 161, 21, -9),
        (7399, 92, 111, 100, 119, 20, -6),
        (7445, 119, 100, 65, 87, 18, -2),
        (7500, 144, 86, 37, 55, 16, 3),
        (7590, 155, 79, 22, 30, 14, 8),
        (7670, 165, 74, 9, 14, 12, 11),
    ],
    98: [(7716, 141, 70, 79, 87, 17, 4), (7743, 140, 70, 79, 87, 17, 6)],
}


@lru_cache(maxsize=1)
def wrapping():
    from PIL import Image, ImageDraw

    height, width = 512, 1024
    rng = np.random.default_rng(47)
    y, x = np.indices((height, width), dtype=np.float32)
    grain = rng.normal(0, 3.1, (height, width))
    fold = 6 * np.sin(x * 0.024 + y * 0.008) + 3 * np.sin(x * 0.081 - y * 0.012)
    paper = np.clip(
        np.array([160, 103, 55]) + (grain + fold)[:, :, None], 0, 255
    ).astype("uint8")
    im = Image.fromarray(paper)
    d = ImageDraw.Draw(im)
    # One overlap in the brown paper, sealed with a narrow strip of clear tape.
    d.rectangle((0, 306, 1024, 324), fill=(171, 125, 75))
    d.line((0, 307, 1024, 307), fill=(102, 63, 37), width=2)
    d.polygon(
        [(502, 177), (701, 184), (694, 279), (495, 271)],
        fill=(220, 197, 147),
        outline=(98, 70, 48),
        width=2,
    )
    d.text((517, 189), "RETURN TO SENDER", font_size=17, fill=(89, 35, 25))
    d.text((520, 215), "J. SEINFELD", font_size=21, fill=(54, 42, 35))
    d.text((518, 248), "VANDELAY  /  MIDGAR", font_size=12, fill=(58, 45, 36))
    d.ellipse((652, 230, 690, 266), outline=(131, 49, 29), width=3)
    for step in range(3):
        d.line((644, 242 + step * 5, 699, 243 + step * 5), fill=(131, 49, 29), width=1)
    return np.array(im, dtype=np.float32)


def warp_marks(f, shot):
    key = 41 if 41 <= shot <= 47 else shot
    rows = np.array(MARKS[key])
    return [np.interp(f, rows[:, 0], a) for a in rows.T[1:]]


def shade(f, source, shot):
    import cv2

    native = source.astype(np.float32)
    r, g, b = native.transpose(2, 0, 1)
    y, x = np.indices(r.shape, dtype=np.float32)
    cx, cy, rx, ry, roll, longitude = warp_marks(f, shot)
    # For an unobstructed core in the night sky, use the actual red silhouette
    # to refine its projected centre. The analytical bounds constrain debris
    # and keep red highlights on the ship outside the fit.
    if shot in (64, 73, 75) and ry >= 7:
        red = (
            (r > g * 1.27 + 12)
            & (r > b * 1.24 + 9)
            & (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 3.0)
        ).astype("uint8")
        red[:16] = 0
        red[168:] = 0
        contours, _ = cv2.findContours(
            cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if contours:
            contour = max(contours, key=cv2.contourArea)
            xx, yy, ww, hh = cv2.boundingRect(contour)
            if ww > 0.65 * rx and hh > 0.3 * ry:
                cx = 0.20 * cx + 0.80 * (xx + (ww - 1) / 2)
                rx = 0.22 * rx + 0.78 * (ww / 2)
                if yy > 17:
                    cy = 0.2 * cy + 0.8 * (yy + (hh - 1) / 2)
                    ry = 0.25 * ry + 0.75 * (hh / 2)
                else:
                    cy = yy + hh - ry
    dx = (x - cx) / rx
    dy = (cy - y) / ry
    q = dx * dx + dy * dy
    z = np.sqrt(np.maximum(0, 1 - q))
    a = np.radians(roll)
    u = dx * np.cos(a) - dy * np.sin(a)
    v = dx * np.sin(a) + dy * np.cos(a)
    lat = np.arcsin(np.clip(v, -1, 1))
    lon = np.arctan2(u, z) + np.radians(longitude)
    uu = np.mod(0.5 + lon / (2 * np.pi), 1) * 1024
    vv = (0.5 - lat / np.pi) * 511
    paper = cv2.remap(
        wrapping(),
        uu.astype(np.float32),
        vv.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )
    # Crossed strands cast a narrow shadow before their raised centre picks
    # up the planet light. Their twist and frequency stay fixed on the parcel.
    crossing = np.minimum(
        abs(np.sin(lon - 0.32)) * np.maximum(0.25, np.cos(lat)), abs(np.sin(lat + 0.15))
    )
    rope = np.clip((0.032 - crossing) / 0.014, 0, 1)
    ridge = np.clip(1 - crossing / 0.027, 0, 1)
    fibre = 9 * np.cos(150 * lon + 128 * lat)
    rope_rgb = np.array([154, 117, 71]) + (ridge * 42 + fibre)[:, :, None]
    paper = paper * (1 - rope[:, :, None]) + rope_rgb * rope[:, :, None]
    seam = np.minimum(abs(np.sin(lon + 1.29)), abs(np.sin(lat - 0.72)))
    paper *= 1 - 0.18 * np.exp(-seam * 65)[:, :, None]
    light = (
        0.17
        + 0.36 * z
        + 0.28 * np.maximum(0, -0.57 * dx + 0.66 * dy + 0.31 * z)
        + 0.38 * np.clip(r / 150, 0, 1)
    )
    cooked = paper * light[:, :, None] * np.array([1.10, 0.76, 0.59])
    # Keep the cracks emissive. The narrow hot edge and all original white or
    # green light float above the paper, including foreground vortex strands.
    ember = np.clip((r - 91) / 120, 0, 1)
    cooked += ember[:, :, None] * np.array([66, 17, 4])
    warm_red = (r > g * 0.99) & (r > b * 1.06)
    a = np.clip((1 - q) * 13, 0, 1)
    if shot in (64, 65, 73, 75, 91, 98):
        a *= np.clip((r - np.maximum(g, b) * 0.98 + 6) / 26, 0, 1)
        if shot in (91, 98):
            a *= np.clip((r - 15) / 46, 0, 1)
    if shot == 40:
        a *= (
            np.clip((183 - x) / 9, 0, 1)
            * np.clip((87 - y) / 6, 0, 1)
            * np.clip((f - 3798) / 13, 0, 1)
        )
    if shot == 62:
        a *= np.clip((4603 - f) / 5, 0, 1)
    if shot == 64 and 4696 <= f <= 4714:
        a *= np.clip(abs(f - 4705) / 8, 0, 1)
    if shot == 75:
        a *= np.clip((5803 - f) / 21, 0, 1)
    if shot == 91:
        a *= np.clip((f - 7291) / 8, 0, 1)
    # The wide shots preserve the hot twisters and the towers that interrupt
    # the rim. The close views preserve the energy that flares in front of it.
    high = np.clip((np.maximum(g, b) - 80) / 100, 0, 1)
    white = np.clip((np.minimum.reduce((r, g, b)) - 75) / 110, 0, 1)
    a *= 1 - np.maximum(high * 0.91, white)
    a *= (
        np.where(warm_red, 1, 0.25)
        if shot in (40, 41, 42, 43, 44, 45, 46, 47, 62)
        else 1
    )
    if shot == 91:
        a *= np.clip(1 - ((r - g < 19) & (g > 100)) * 0.98, 0, 1)
    a[:16] = 0
    a[168:] = 0
    return np.clip(native + (cooked - native) * a[:, :, None] * 0.91, 0, 255)


def picture(f, ff7, cut):
    return shade(f, ff7(f), cut.shot)


def dissolve(f, ff7, cut):
    t = np.clip((f - 7733) / 11, 0, 1)
    # The last union of the two lights fades to Susan. Reuse the unobscured
    # painted parcel here so the original face never appears behind hers.
    out = shade(min(f, 7732), ff7(min(f, 7732)), 98) * (1 - t)
    return out


def build(c):
    c.camera.key(c.first, pos=(0, -3, 0), target=(0, 0, 0), zoom=300)
