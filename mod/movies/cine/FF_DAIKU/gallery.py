"""Highwind gallery. All marks refer to the original 320 by 224 picture."""

from gang import at_keys

# Each row follows the feet, from the port end of the visible gallery to the
# cabin wall. The second point also fixes the slope of the brass handrails.
# Last two values are the height of the rail and the tallest old figure.
MARKS = [
    (928, (149, 110, 159, 127, 3, 7)),
    (934, (145, 114, 157, 129, 5, 12)),
    (938, (140, 119, 159, 134, 6, 14)),
    (942, (126, 127, 176, 150, 8, 20)),
    (946, (118, 134, 189, 156, 9, 23)),
    (948, (114, 137, 194, 153, 10, 24)),
    (950, (113, 140, 198, 150, 10, 25)),
    (952, (113, 137, 198, 143, 10, 23)),
    (954, (113, 133, 197, 136, 11, 19)),
    (956, (113, 128, 195, 129, 10, 16)),
    (958, (115, 123, 193, 122, 9, 12)),
    (960, (118, 118, 190, 117, 8, 8)),
    (962, (122, 115, 187, 114, 7, 5)),
    (964, (127, 111, 182, 111, 6, 2)),
]


def geometry(f):
    return at_keys(MARKS, f, smooth=False)


def background(f, ff7, cut):
    import cv2
    import numpy as np

    a = ff7(f)
    x0, y0, x1, y1, rail_height, height = geometry(f)
    y, x = np.mgrid[:224, :320].astype('float32')
    slope = (y1 - y0) / (x1 - x0)
    floor = y0 + slope * (x - x0)
    for fraction, half_width, relative_height in [
        (0, .135, 1), (.30, .065, .66), (.56, .132, .74), (1, .07, .87)
    ]:
        center = x0 + fraction * (x1 - x0)
        half = max(2, half_width * (x1 - x0))
        left, right = center - half - 2, center + half + 2
        def edge(col):
            return cv2.remap(a, np.full_like(x, col), y + slope * (col - x),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        t = np.clip((x-left)/(right-left), 0, 1)[..., None]
        fill = edge(left) * (1-t) + edge(right) * t
        mask = (np.clip(half+1-abs(x-center), 0, 1)
                * np.clip(y - (floor-height*relative_height-1), 0, 1)
                * np.clip(floor+1-y, 0, 1))[..., None]
        a = a*(1-mask) + fill*mask
    return a


def rail(frame, f):
    import numpy as np

    x0, y0, x1, y1, rail_height, _ = geometry(f)
    y, x = np.mgrid[:224, :320]
    floor = y0 + (y1-y0) / (x1-x0) * (x-x0)
    # Original riveted hull and lip, plus the thin near rail above it.
    return np.maximum(np.clip(y-floor+.65, 0, 1),
                      np.clip(1.45-abs(y-floor+rail_height), 0, 1))


def pass_camera(c):
    import math
    from departure import cast
    from gang import frame_point

    cast(c)
    c.plate(c.first, 1)
    c.ambient(.25, (.53, .66, .9))
    c.sun(52, 48, 1.25, (.62, .78, 1))
    c.sun(-110, 24, .8, (1, .83, .65))
    # Position and aspect of the gallery determine apparent size and angle.
    # The near hull progressively hides the legs and then the entire group.
    for f in range(c.first, c.last + 1):
        x0, y0, x1, y1, _, _ = geometry(f)
        az = at_keys([(928,78), (938,70), (942,52), (946,34),
                      (950,15), (954,0), (958,-15), (964,-40)], f, smooth=False)
        el = at_keys([(928,38), (938,32), (942,28), (946,20),
                      (950,15), (954,2), (958,-11), (964,-28)], f, smooth=False)
        scale = (x1-x0) / (5.2 * math.cos(math.radians(az)))
        hidden = at_keys([(928,0),(950,0),(954,2),(958,8),(964,25)], f, smooth=False)
        frame_point(c, f, (0, 0, 0), az, el, 300/scale,
                    ((x0+x1)/2, (y0+y1)/2+hidden), ease="linear")
    c.exposure(c.first, .56)
