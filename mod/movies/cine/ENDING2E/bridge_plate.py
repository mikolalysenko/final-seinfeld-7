"""Restore the cabin around its moving cast and pass its steel fittings in front."""

import cv2
import numpy as np
from company_plate import poly, tween


def ellipse(x, y, w, h, angle=0):
    mask = np.zeros((224, 320), np.uint8)
    cv2.ellipse(
        mask,
        (round(x), round(y)),
        (round(w), round(h)),
        angle,
        0,
        360,
        255,
        -1,
        cv2.LINE_AA,
    )
    return mask


def figures(f, shot):
    if shot == 33:
        x, y, z = tween(
            [(2375, 89, 115, 259), (2385, 75, 120, 274), (2404, 88, 110, 278)], f
        )
        return np.maximum.reduce(
            [
                ellipse(x, y, 24, 23),
                poly([(x - 34, y + 12), (x + 31, y + 8), (x + 69, 168), (x - 52, 168)]),
                ellipse(z, 145 - (f - 2375) * 0.68, 42, 37),
                poly(
                    [
                        (z - 65, 164),
                        (z - 35, 134),
                        (z + 37, 122),
                        (319, 126),
                        (319, 168),
                    ]
                ),
            ]
        )
    if shot == 37:
        if f < 3020:
            return np.maximum.reduce(
                [
                    poly([(0, 16), (68, 16), (72, 49), (47, 64), (0, 73)]),
                    poly(
                        [
                            (50, 168),
                            (59, 113),
                            (84, 71),
                            (103, 54),
                            (99, 16),
                            (209, 16),
                            (224, 46),
                            (208, 74),
                            (233, 63),
                            (269, 80),
                            (319, 62),
                            (319, 134),
                            (268, 141),
                            (228, 168),
                        ]
                    ),
                    poly(
                        [
                            (154, 16),
                            (315, 16),
                            (319, 75),
                            (275, 118),
                            (199, 115),
                            (125, 151),
                            (94, 167),
                            (67, 167),
                        ]
                    ),
                ]
            )
        if f < 3065:
            x, y, w = tween(
                [
                    (3020, 119, 122, 133),
                    (3025, 208, 65, 91),
                    (3029, 196, 68, 65),
                    (3045, 127, 60, 58),
                    (3064, 105, 56, 52),
                ],
                f,
            )
            return np.maximum.reduce(
                [
                    ellipse(x, y, w, w * 1.04),
                    poly(
                        [
                            (0, 16),
                            (319, 16),
                            (319, 35),
                            (x + 71, y - 1),
                            (x + 41, y + 27),
                            (x - 30, y + 32),
                            (x - 90, y + 13),
                            (0, 145),
                        ]
                    ),
                    ellipse(29, 91, 32, 32),
                ]
            )
        if f < 3110:
            wrist_x, wrist_y = tween(
                [
                    (3065, 172, 156),
                    (3072, 179, 124),
                    (3077, 183, 109),
                    (3085, 173, 112),
                    (3109, 180, 111),
                ],
                f,
            )
            return np.maximum.reduce(
                [
                    poly(
                        [
                            (wrist_x - 15, wrist_y - 10),
                            (wrist_x + 13, wrist_y - 12),
                            (wrist_x + 22, 151),
                            (wrist_x + 51, 168),
                            (wrist_x - 31, 168),
                        ]
                    ),
                    ellipse(23, 202 - (min(31, f - 3065) * 1.16), 50, 45, -16),
                ]
            )
        return np.maximum.reduce(
            [
                poly(
                    [
                        (13, 168),
                        (19, 114),
                        (35, 83),
                        (51, 63),
                        (94, 43),
                        (121, 16),
                        (319, 16),
                        (319, 72),
                        (250, 93),
                        (243, 123),
                        (201, 141),
                        (115, 132),
                        (66, 168),
                    ]
                ),
                ellipse(167 + (min(7, f - 3110) * 3.4), 58, 56, 62),
            ]
        )
    if shot == 69:
        x, j, g = tween(
            [(5110, 94, 176, 353), (5136, 65, 151, 287), (5162, 19, 117, 230)], f
        )
        return np.maximum.reduce(
            [
                ellipse(x, 143, 59, 111),
                poly(
                    [
                        (j - 36, 63),
                        (j - 45, 42),
                        (j - 27, 49),
                        (j - 36, 36),
                        (j - 16, 51),
                        (j + 27, 45),
                        (j + 45, 83),
                        (j + 28, 106),
                        (j + 86, 132),
                        (j + 86, 168),
                        (j - 44, 168),
                    ]
                ),
                poly(
                    [
                        (g - 59, 168),
                        (g - 58, 91),
                        (g - 49, 54),
                        (g - 54, 16),
                        (319, 16),
                        (319, 168),
                    ]
                ),
            ]
        )
    if shot == 70:
        x = tween([(5163, 124), (5230, 133), (5297, 194)], f)[0]
        return np.maximum(
            ellipse(x, 82, 67, 81),
            poly(
                [
                    (23, 168),
                    (52, 110),
                    (x - 49, 89),
                    (x + 50, 76),
                    (236, 59),
                    (254, 38),
                    (284, 27),
                    (277, 75),
                    (319, 82),
                    (319, 168),
                ]
            ),
        )
    if shot == 71:
        return np.maximum(
            ellipse(159, 70, 61, 74),
            poly(
                [
                    (34, 168),
                    (72, 122),
                    (99, 127),
                    (111, 107),
                    (107, 77),
                    (132, 93),
                    (163, 85),
                    (202, 85),
                    (238, 93),
                    (221, 116),
                    (259, 123),
                    (301, 168),
                ]
            ),
        )
    if shot == 72:
        return np.maximum(
            ellipse(133, 93, 99, 111),
            poly([(227, 16), (319, 16), (318, 168), (224, 168), (247, 100)]),
        )
    if shot == 74:
        return poly(
            [
                (22, 16),
                (319, 16),
                (319, 168),
                (112, 168),
                (108, 145),
                (77, 165),
                (38, 168),
                (28, 134),
                (55, 84),
            ]
        )
    if shot == 76:
        dx = tween([(5805, 0), (5849, -41)], f)[0]
        return np.maximum.reduce(
            [
                poly(
                    [
                        (59 + dx, 168),
                        (66 + dx, 72),
                        (90 + dx, 49),
                        (86 + dx, 29),
                        (103 + dx, 16),
                        (174 + dx, 16),
                        (198 + dx, 48),
                        (191 + dx, 91),
                        (228 + dx, 140),
                        (238 + dx, 161),
                        (215 + dx, 168),
                    ]
                ),
                poly(
                    [
                        (211, 123),
                        (229, 85),
                        (243, 69),
                        (248, 27),
                        (260, 16),
                        (285, 23),
                        (295, 79),
                        (319, 99),
                        (319, 124),
                    ]
                ),
            ]
        )
    if shot == 77:
        x = tween([(5850, 53), (5872, 54), (5894, 111)], f)[0]
        return np.maximum.reduce(
            [
                poly(
                    [
                        (x - 30, 16),
                        (x + 29, 16),
                        (x + 46, 71),
                        (x + 52, 168),
                        (x - 34, 168),
                        (x - 28, 82),
                        (x - 51, 87),
                        (x - 58, 65),
                    ]
                ),
                poly(
                    [
                        (91, 168),
                        (113, 108),
                        (130, 87),
                        (149, 76),
                        (136, 45),
                        (155, 51),
                        (166, 23),
                        (173, 48),
                        (183, 16),
                        (195, 33),
                        (211, 29),
                        (211, 72),
                        (197, 91),
                        (209, 112),
                        (248, 141),
                        (247, 168),
                    ]
                ),
                poly([(242, 168), (253, 133), (278, 111), (319, 97), (319, 168)]),
            ]
        )
    if shot == 78:
        return poly(
            [
                (33, 168),
                (37, 98),
                (66, 16),
                (240, 16),
                (256, 81),
                (236, 134),
                (208, 168),
            ]
        )
    if shot == 82:
        progress = (f - 6320) / 79
        return np.maximum.reduce(
            [
                ellipse(x, y + progress * 21, wr, hr)
                for x, y, wr, hr in [
                    (84, 143, 19, 57),
                    (130, 134, 24, 58),
                    (211, 133, 35, 58),
                ]
            ]
        )
    return poly(
        [
            (46, 16),
            (226, 16),
            (246, 53),
            (228, 57),
            (220, 83),
            (214, 119),
            (257, 137),
            (319, 157),
            (319, 168),
            (63, 168),
            (73, 135),
            (59, 143),
            (74, 97),
            (41, 113),
            (74, 65),
            (50, 66),
            (73, 39),
        ]
    )


def chrome(frame, f):
    y, x = np.indices((224, 320), dtype=np.float32)
    r, g, b = frame.astype(np.float32).transpose(2, 0, 1)
    if 3065 <= f < 3110:
        cx, cy = tween(
            [
                (3065, 178, 117),
                (3075, 183, 114),
                (3084, 170, 112),
                (3095, 176, 113),
                (3109, 179, 114),
            ],
            f,
        )
        # The bar crosses the scene in both directions. Keep the lit steel
        # end fittings and crossbar; the original brown glove is outside it.
        band = (abs(y - (cy - (x - cx) * 0.071)) < 5) & (abs(x - cx) < 50)
    elif 3020 <= f < 3065:
        # Native grab iron on the right and the throttle entering closer to camera.
        left = tween([(3020, 222), (3029, 244), (3046, 175), (3064, 145)], f)[0]
        band = ((x > left) & (y < 125)) | ((f > 3045) & (y > 147 - (x - 90) * 0.39))
    elif 3110 <= f <= 3124:
        shift = tween([(3110, 0), (3116, -40), (3124, -54)], f)[0]
        band = abs(y - (190 - (x - shift) * 0.45)) < 16
    else:
        return np.zeros_like(y)
    steel = np.clip((np.minimum.reduce([r, g, b]) - 49) / 34, 0, 1) * np.clip(
        1 - (np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b]) - 13) / 47,
        0,
        1,
    )
    if 3065 <= f < 3110:
        # The knuckles cover the middle of the crossbar. Its two ends and the
        # sliver below the hooked fingers remain visible.
        band = band & ((abs(x - cx) > 13) | (y > cy + 2.5))
    return band * steel


def fill(frame, mask):
    small = cv2.resize(frame[16:168], (106, 51), interpolation=cv2.INTER_AREA).astype(
        np.uint8
    )
    holes = cv2.resize(mask[16:168], (106, 51), interpolation=cv2.INTER_AREA) > 6
    colour = cv2.inpaint(small, holes.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return cv2.resize(colour, (320, 152), interpolation=cv2.INTER_CUBIC).astype(
        np.float32
    )


def cabin(f, ff7, cut):
    shot = cut.shot
    frame = ff7(f).astype(np.float32)
    mask = figures(f, shot)
    r, g, b = frame.transpose(2, 0, 1)
    yy, xx = np.indices(mask.shape, dtype=np.float32)
    if shot in (37, 69, 77, 82, 83):
        mask[
            (r > 104) & (r > 1.26 * g) & (g > 0.53 * r) & (b < g * 0.54) & (yy < 114)
        ] = 255
    if shot in (72, 74):
        # The source animal's tail and mane move beyond its torso.
        mask[(r > g * 1.28 + 8) & (r > b * 1.22) & (yy < 168)] = 255
    from cabin_wall import repair

    mask, donor_plate = repair(f, ff7, shot, frame, mask)
    restored = (
        fill(frame, mask)
        if donor_plate is None
        else donor_plate[16:168].astype(np.float32)
    )
    if shot == 33:
        grain = ff7(2404)[28:89, 151:216]
    else:
        grain = ff7(3050)[121:157, 104:177]
    donor = cv2.remap(
        grain,
        xx * 0.86 - yy * 0.21,
        yy * 0.72 + xx * 0.10,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    if donor_plate is None:
        restored += (
            np.clip((donor - cv2.GaussianBlur(donor, (0, 0), 2.8))[16:168], -12, 12)
            * 0.62
        )
    if shot == 37:
        # Continue the native diagonal steel decking underneath the fallen crew.
        # The panel insert instead keeps its blinking face, hardware and stripes.
        clean = ff7(3043)[119:167, 85:235]
        floor = cv2.remap(
            clean,
            xx * 0.84 + yy * 0.15,
            yy * 0.88,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        weight = np.clip((yy[16:168] - 35) / 99, 0, 1)[:, :, None] * 0.82
        if 3065 <= f < 3110:
            weight *= np.clip((yy[16:168] - 109) / 37, 0, 1)[:, :, None]
        restored = restored * (1 - weight) + floor[16:168] * weight
    if shot == 82:
        # The original port and moving green currents surround all three small
        # figures. Reflect the clear side of the same pane behind their heads.
        mirror = cv2.remap(
            frame,
            (304 - xx + 0.095 * (yy - 115)).astype(np.float32),
            yy,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        clear = (
            cv2.remap(
                mask,
                (304 - xx + 0.095 * (yy - 115)).astype(np.float32),
                yy,
                cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            == 0
        )
        weight = (clear * (yy < 137))[16:168, :, None] * 0.72
        restored = restored * (1 - weight) + mirror[16:168] * weight
    if 3065 <= f < 3110:
        # Original panel stays intact above the crossbar.
        mask[16:96, 70:292] = 0
        hair = (xx < 113) & (yy > 114) & (r > 76) & (g > r * 0.74) & (b < 0.81 * g)
        mask[hair] = 255
        # Reconstruct the deck beyond the former hair from the adjoining floor,
        # including anti-aliased yellow pixels around the dark outline.
        hair = cv2.dilate(hair.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        mask[hair] = 255
        restored[hair[16:168]] = floor[16:168][hair[16:168]]
    a = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 1.65)[16:168, :, None]
    out = frame.copy()
    out[16:168] = np.clip(frame[16:168] * (1 - a) + restored * a, 0, 255)
    return out


def fittings(frame, f):
    out = np.zeros((224, 320, 4), np.float32)
    out[:, :, :3] = frame
    out[:, :, 3] = chrome(frame, f)
    if 5805 <= f <= 5849:
        # The blue sloping console is in front of Frank's reaching arm.
        dx = tween([(5805, 0), (5828, -14), (5849, -32)], f)[0]
        p = poly([(232 + dx, 168), (256 + dx, 104), (308 + dx, 101), (290 + dx, 167)])
        out[:, :, 3] = cv2.GaussianBlur(p.astype(np.float32) / 255, (0, 0), 0.7)
    out[168:, :, :3] = 0
    out[168:, :, 3] = 1
    return out
