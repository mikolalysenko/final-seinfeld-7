"""Continue exposed strata through the old silhouettes and restore the foreground ledge."""

import cv2
import numpy as np


def poly(points):
    mask = np.zeros((224, 320), np.uint8)
    cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 255)
    return mask


def tween(rows, f):
    rows = np.asarray(rows, float)
    return [np.interp(f, rows[:, 0], c) for c in rows.T[1:]]


def rim(shot, f):
    if shot == 22:
        return [
            (0, 96),
            (53, 103),
            (109, 113),
            (158, 110),
            (194, 97),
            (254, 88),
            (278, 61),
            (319, 58),
        ]
    if shot == 24:
        dy = tween([(1715, -12), (1732, 3), (1749, 11)], f)[0]
        return [
            (0, 51 + dy),
            (60, 47 + dy),
            (94, 51 + dy),
            (124, 71 + dy),
            (163, 71 + dy),
            (189, 85 + dy),
            (223, 82 + dy),
            (249, 86 + dy),
            (319, 92 + dy),
        ]
    if shot == 26:
        dy = tween([(1855, 0), (1877, 8), (1894, 17)], f)[0]
        return [
            (0, 129 + dy),
            (75, 123 + dy),
            (135, 123 + dy),
            (185, 127 + dy),
            (242, 132 + dy),
            (292, 131 + dy),
            (319, 145 + dy),
        ]
    return [(0, 102), (39, 121), (68, 145), (82, 168), (319, 169)]


def shelfmask(shot, f):
    return poly([*rim(shot, f), (319, 224), (0, 224)])


def silhouettes(shot, f):
    if shot == 22:
        return np.maximum.reduce(
            [
                poly([(49, 52), (87, 50), (118, 68), (132, 105), (99, 123), (63, 123)]),
                poly(
                    [
                        (130, 14),
                        (194, 14),
                        (210, 41),
                        (221, 82),
                        (253, 84),
                        (255, 112),
                        (211, 126),
                        (174, 146),
                        (138, 151),
                        (131, 139),
                        (151, 115),
                        (139, 109),
                    ]
                ),
            ]
        )
    if shot == 24:
        shift = tween([(1715, -12), (1749, 8)], f)[0]
        return poly(
            [
                (68, 9),
                (160, 9),
                (165, 27),
                (204, 57 + shift),
                (211, 88 + shift),
                (174, 90 + shift),
                (143, 72 + shift),
                (108, 71 + shift),
                (98, 50 + shift),
                (64, 53 + shift),
            ]
        )
    if shot == 25:
        j, e = tween([(1750, 76, 208), (1802, 87, 211), (1854, 107, 283)], f)
        return np.maximum(
            poly(
                [
                    (j - 75, 12),
                    (j + 46, 12),
                    (j + 49, 59),
                    (j + 113, 61),
                    (j + 125, 121),
                    (j + 77, 169),
                    (j - 49, 169),
                    (j - 31, 88),
                ]
            ),
            poly(
                [
                    (e - 47, 9),
                    (e + 40, 9),
                    (e + 57, 67),
                    (e + 115, 139),
                    (319, 168),
                    (e - 31, 168),
                    (e - 19, 110),
                    (e - 39, 90),
                ]
            ),
        )
    if shot == 26:
        y = tween([(1855, 40), (1894, 14)], f)[0]
        return poly(
            [
                (0, y + 28),
                (37, y + 22),
                (53, y - 5),
                (81, y - 8),
                (87, y + 18),
                (105, y + 21),
                (127, y - 13),
                (176, y - 13),
                (171, y + 32),
                (196, y + 28),
                (211, y + 42),
                (245, y + 37),
                (273, 111),
                (301, 128),
                (319, 145),
                (319, 170),
                (0, 170),
            ]
        )
    if shot in (27, 32):
        return poly(
            [
                (38, 12),
                (84, 12),
                (105, 58),
                (134, 40),
                (157, 25),
                (154, 12),
                (302, 12),
                (285, 44),
                (319, 60),
                (319, 169),
                (51, 169),
                (61, 91),
            ]
        )
    if shot == 28:
        return np.maximum(
            poly(
                [
                    (0, 43),
                    (38, 35),
                    (60, 50),
                    (71, 77),
                    (99, 68),
                    (137, 23),
                    (190, 28),
                    (214, 80),
                    (242, 125),
                    (240, 169),
                    (0, 169),
                ]
            ),
            poly([(253, 94), (303, 87), (309, 124), (251, 127)]),
        )
    if shot == 29:
        return poly(
            [
                (34, 12),
                (173, 12),
                (182, 58),
                (215, 47),
                (221, 12),
                (319, 12),
                (319, 169),
                (0, 169),
                (0, 140),
                (46, 121),
            ]
        )
    if shot == 30:
        return poly(
            [
                (4, 169),
                (4, 134),
                (30, 119),
                (32, 64),
                (62, 20),
                (72, 13),
                (281, 13),
                (305, 56),
                (306, 133),
                (319, 153),
                (319, 169),
            ]
        )
    return poly(
        [
            (39, 169),
            (45, 105),
            (88, 78),
            (110, 63),
            (104, 36),
            (114, 12),
            (197, 12),
            (206, 74),
            (244, 92),
            (256, 169),
        ]
    )


def rock(f, ff7, cut):
    shot = cut.shot
    frame = ff7(f)
    mask = silhouettes(shot, f)
    r, g, b = frame.transpose(2, 0, 1)
    yy, xx = np.indices(mask.shape)
    if shot in (22, 24, 25, 27, 32):
        hair = (r > 104) & (g > 0.49 * r) & (b < 0.62 * g) & (r > 1.26 * g)
        mask[hair & (yy < 104)] = 255
    if shot == 30:
        mask[(r > g * 1.30 + 6) & (r > b * 1.15) & (yy < 169)] = 255
    if shot in (22, 24, 26, 28):
        lip = shelfmask(shot, f)
        if shot not in (22, 24):
            mask[lip > 0] = 0
    donor = ff7(1749)[91:161, 6:118].astype(np.float32)
    yy, xx = np.indices(mask.shape, dtype=np.float32)
    grain = cv2.remap(
        donor,
        xx * 0.83 + yy * 0.2,
        yy * 0.72 - xx * 0.11,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    grain -= cv2.GaussianBlur(grain, (0, 0), 3.6)
    small = cv2.resize(frame[16:168], (80, 38), interpolation=cv2.INTER_AREA).astype(
        np.uint8
    )
    holes = cv2.resize(mask[16:168], (80, 38), interpolation=cv2.INTER_AREA)
    coarse = cv2.resize(
        cv2.inpaint(small, (holes > 0).astype(np.uint8), 4, cv2.INPAINT_TELEA),
        (320, 152),
        interpolation=cv2.INTER_CUBIC,
    ).astype(np.float32)
    # Actor-filled close-ups leave too few samples on their own frame. Shade
    # the repair with the empty cliff face from beside the original party.
    if shot in (25, 27, 29, 30, 31, 32):
        ref = ff7(1749)[23:138, 245:318].astype(np.float32)
        valley = cv2.resize(ref, (320, 152), interpolation=cv2.INTER_LINEAR)
        coarse = coarse * 0.53 + valley * 0.47
    coarse += np.clip(grain[16:168], -12, 12) * 0.72
    if shot == 22:
        front = shelfmask(shot, f)[16:168] > 0
        stone = ff7(f)[127:168, 0:68]
        rock = cv2.remap(
            stone,
            xx * 0.67 + yy * 0.2,
            yy * 0.60,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        coarse[front] = rock[16:168][front]
    a = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 1.9)[16:168, :, None]
    out = frame.copy()
    out[16:168] = np.clip(frame[16:168] * (1 - a) + coarse * a, 0, 255)
    return out


def foreground(frame, f):
    shot = 22 if f < 1595 else 24 if f < 1750 else 26 if f < 1895 else 28
    out = np.zeros((224, 320, 4), np.float32)
    line = shelfmask(shot, f)
    # The hands lie on top of the rim and the figures climbing onto it cross
    # its back edge. Composite only uninterrupted rock in these two inserts.
    out[:, :, :3] = frame
    if shot in (22, 24):
        # Restore the lip even where the old glove or knee lay across it.
        mask = silhouettes(shot, f) > 0
        yy, xx = np.indices(line.shape, dtype=np.float32)
        sample = frame[126:167, 3:61]
        relief = cv2.remap(
            sample,
            xx * 0.68 + yy * 0.18,
            yy * 0.71,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        out[mask, :3] = relief[mask]
    if shot == 22:
        # The new palms extend onto the front surface at these three marks.
        for px, py in [(85, 115), (151, 134), (238, 95)]:
            cv2.ellipse(line, (px, py), (20, 11), 0, 0, 360, 0, -1)
    out[:, :, 3] = cv2.GaussianBlur(line.astype(np.float32) / 255, (0, 0), 0.5)
    out[168:, :, :3] = 0
    out[168:, :, 3] = 1
    return out
