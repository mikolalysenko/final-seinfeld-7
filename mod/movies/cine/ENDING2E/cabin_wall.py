"""Reconstruct obscured bridge panels from the original wheelhouse's own metal and glass."""

import cv2
import numpy as np
from company_plate import poly, tween


def sample(image, x, y):
    return cv2.remap(
        image,
        x.astype(np.float32),
        y.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def along_rows(frame, left, right):
    """Continue the colour of the two clear edges through the defocused cabin."""
    a = np.median(frame[:, left[0] : left[1]], axis=1)[:, None, :]
    b = np.median(frame[:, right[0] : right[1]], axis=1)[:, None, :]
    t = np.linspace(0, 1, 320)[None, :, None]
    return cv2.GaussianBlur((a + (b - a) * t).astype(np.float32), (0, 0), 2.8)


def repair(f, ff7, shot, frame, mask):
    y, x = np.indices(mask.shape, dtype=np.float32)
    if shot == 69:
        j, g = tween([(5110, 179, 326), (5136, 152, 283), (5162, 117, 220)], f)
        # Include the underside of Cloud's shoulder and Barret's near elbow.
        mask = np.maximum(
            mask,
            poly(
                [
                    (j - 43, 48),
                    (j + 32, 40),
                    (j + 53, 77),
                    (j + 92, 92),
                    (j + 92, 168),
                    (j - 49, 168),
                ]
            ),
        )
        mask = np.maximum(
            mask,
            poly(
                [
                    (g - 56, 168),
                    (g - 69, 146),
                    (g - 62, 115),
                    (g - 59, 65),
                    (g - 50, 33),
                    (g - 41, 16),
                    (319, 16),
                    (319, 168),
                ]
            ),
        )
        # Direct continuation of the same curved central window, from the
        # opposite unobstructed pane. Preserve the actual bright overhead rim.
        empty = ff7(6320)
        donor = sample(empty, 220 + 0.25 * x - 0.18 * y, 22 + 0.71 * y)
        donor = donor * np.array([0.56, 0.45, 0.46]) + np.array([10, 4, 3])
        usable = (y < 49 - 0.06 * x) & (x > j + 38) & (x < g - 53)
        mask[usable] = 0
    elif shot == 70:
        mask = np.maximum(
            mask,
            poly(
                [
                    (0, 69),
                    (33, 62),
                    (65, 82),
                    (85, 59),
                    (110, 17),
                    (228, 17),
                    (235, 81),
                    (265, 88),
                    (281, 123),
                    (300, 168),
                    (0, 168),
                ]
            ),
        )
        donor = along_rows(ff7(5170), (2, 20), (294, 316))
        donor[90:] = sample(
            ff7(5297)[17:72, 265:318], (x * 0.31 + y * 0.09), (y * 0.27 - x * 0.04)
        )[90:]
        donor = cv2.GaussianBlur(donor, (0, 0), 3.0)
    elif shot == 71:
        mask = np.maximum(
            mask,
            poly(
                [
                    (22, 168),
                    (43, 130),
                    (70, 115),
                    (89, 103),
                    (98, 76),
                    (111, 71),
                    (104, 19),
                    (194, 15),
                    (204, 73),
                    (240, 77),
                    (245, 111),
                    (268, 112),
                    (296, 145),
                    (307, 168),
                ]
            ),
        )
        # The camera pans over the mount. Its wings project out on both
        # sides of the saddle, well below the cat's moving hands.
        wing = tween([(5298, 68, 301), (5365, 42, 294), (5432, 14, 285)], f)
        left, right = wing
        mask = np.maximum(mask, poly([(left - 5, 168), (left, 122),
                                      (left + 28, 95), (left + 54, 87),
                                      (right - 71, 89), (right - 49, 74),
                                      (right - 25, 99), (right + 4, 130),
                                      (right + 11, 168)]))
        mask = np.maximum(mask, poly([(82, 65), (117, 54), (166, 67),
                                      (197, 69), (206, 46), (239, 54),
                                      (244, 98), (208, 114), (80, 105)]))
        # Upper glass and its diagonal bronze mullion continue behind the
        # speaker; restore the lower rail from its visible left end.
        donor = sample(
            ff7(5428)[17:117, 292:319], (x * 0.15 + y * 0.035), (y * 0.69 + x * 0.05)
        )
        rail = sample(ff7(5325)[98:150, 0:25], x * 0.23, y - 106 + x * 0.08)
        t = np.clip((y - 113 - 0.04 * x) / 17, 0, 1)[:, :, None]
        donor = donor * (1 - t) + rail * t
    elif shot in (72, 74):
        if shot == 72:
            mask = np.maximum(
                mask,
                poly(
                    [
                        (21, 16),
                        (206, 16),
                        (216, 48),
                        (215, 168),
                        (22, 168),
                        (32, 126),
                        (21, 86),
                    ]
                ),
            )
            mask = np.maximum(
                mask, poly([(227, 16), (319, 16), (319, 168), (224, 168), (239, 103)])
            )
            # The console's pale green spill is visible just left of the
            # rooster, below a dark metal panel. Use that same unobstructed rim.
            pane = ff7(5433)[16:159, 2:26]
            donor = sample(pane, x * 0.09, y - 16)
            donor = cv2.GaussianBlur(donor, (0, 0), 2.5)
            lamp = ff7(5805)[112:154, 61:81]
            wash = sample(lamp, x * 0.21, (y - 112) * 0.37)
            t = np.clip((y - 116 - x * 0.13) / 30, 0, 1)[:, :, None] * 0.43
            donor = donor * (1 - t) + wash * t
        else:
            mask = np.maximum(
                mask,
                poly(
                    [
                        (43, 16),
                        (319, 16),
                        (319, 168),
                        (92, 168),
                        (37, 159),
                        (34, 123),
                        (52, 87),
                        (31, 75),
                    ]
                ),
            )
            # Extend the native diagonal rail from its clear leftmost segment.
            # Keeping its slope avoids mirroring the floor into diamond shapes.
            edge = ff7(5643)[16:168, 1:26]
            donor = sample(edge, x * 0.12, y - 16 - 0.33 * x)
            upper = ff7(5895)[18:138, 264:317]
            steel = sample(upper, x * 0.51, (y + x * 0.10) * 0.53) * 0.74
            above = np.clip((74 + 0.33 * x - y) / 20, 0, 1)[:, :, None]
            donor = donor * (1 - above) + steel * above
    elif shot == 76:
        dx = tween([(5805, 0), (5849, -34)], f)[0]
        mask = np.maximum(
            mask,
            poly(
                [
                    (40 + dx, 168),
                    (65 + dx, 88),
                    (76 + dx, 49),
                    (82 + dx, 20),
                    (170 + dx, 16),
                    (196 + dx, 32),
                    (211 + dx, 76),
                    (228 + dx, 122),
                    (247 + dx, 168),
                ]
            ),
        )
        mask = np.maximum(
            mask,
            poly(
                [
                    (205 + dx, 168),
                    (205 + dx, 103),
                    (229 + dx, 76),
                    (247 + dx, 72),
                    (253 + dx, 23),
                    (269 + dx, 16),
                    (296 + dx, 16),
                    (291 + dx, 48),
                    (319, 85),
                    (319, 150),
                    (287, 168),
                ]
            ),
        )
        # The two rear crew marks move in the opposite direction from the
        # foreground monitor. Preserve its independent slide across the frame.
        head, saddle = tween([(5805, 161, 269), (5828, 164, 282), (5849, 172, 296)], f)
        mask = np.maximum(mask, poly([(head - 41, 16), (head + 20, 16),
                                      (head + 33, 65), (head + 33, 153),
                                      (head - 48, 157)]))
        mask = np.maximum(mask, poly([(saddle - 36, 16), (saddle + 24, 16),
                                      (319, 68), (319, 168), (saddle - 91, 168),
                                      (saddle - 102, 91), (saddle - 33, 57)]))
        # Use the dark instrument housing beneath the porthole. The screen
        # surfaces and brass strip get their light and pixels from this shot.
        donor = (
            sample(ff7(6400)[17:117, 253:318], x * 0.23, (y * 0.58 + x * 0.04)) * 0.67
        )
        panel = ff7(5805)[111:159, 65:81]
        lit = sample(panel, (x - dx - 65) * 0.61, (y - 111) * 0.86)
        screen = (
            poly(
                [(53 + dx, 110), (163 + dx, 106), (168 + dx, 166), (51 + dx, 166)]
            ).astype(np.float32)
            / 255
        )
        donor = donor * (1 - screen[:, :, None]) + lit * screen[:, :, None]
        # The near blue monitor, including its frame, remains on the plate.
        front = poly(
            [(242 + dx, 168), (258 + dx, 105), (317 + dx, 95), (292 + dx, 168)]
        )
        mask[front != 0] = 0
    elif shot == 77:
        e = tween([(5850, 54), (5872, 58), (5894, 100)], f)[0]
        mask = np.maximum(
            mask, poly([(0, 16), (e + 39, 16), (e + 56, 91), (e + 54, 168), (0, 168)])
        )
        mask = np.maximum(
            mask,
            poly(
                [
                    (86, 168),
                    (118, 85),
                    (136, 75),
                    (128, 42),
                    (155, 49),
                    (169, 17),
                    (179, 31),
                    (189, 16),
                    (207, 36),
                    (231, 39),
                    (217, 71),
                    (235, 93),
                    (218, 108),
                    (251, 131),
                    (273, 132),
                    (290, 106),
                    (319, 106),
                    (319, 168),
                ]
            ),
        )
        # Another portion of the same steel-framed port. Its lower brass rail
        # enters behind Elaine, passes Jerry and emerges at the right edge.
        pane = ff7(5850)[16:105, 218:317]
        donor = sample(pane, 27 + (x - 94) * 0.68, (y - 15) * 0.86)
        rail = ff7(5850)[101:122, 246:311]
        line = 116 + 0.105 * x
        railpart = sample(rail, x * 0.69, (y - line) * 0.77 + 10)
        t = np.clip((8 - abs(y - line)) / 4, 0, 1)[:, :, None]
        donor = donor * (1 - t) + railpart * t
    elif shot == 83:
        mask = np.maximum(
            mask,
            poly(
                [
                    (32, 16),
                    (235, 16),
                    (249, 59),
                    (231, 88),
                    (222, 122),
                    (282, 140),
                    (319, 145),
                    (319, 168),
                    (42, 168),
                    (56, 139),
                    (38, 148),
                    (50, 112),
                    (35, 120),
                    (53, 79),
                    (28, 83),
                    (50, 53),
                    (31, 60),
                ]
            ),
        )
        donor = along_rows(frame, (2, 26), (283, 313))
        grain = sample(frame[16:131, 256:316], x * 0.34, y * 0.79)
        donor += np.clip(grain - cv2.GaussianBlur(grain, (0, 0), 5), -6, 6)
    else:
        return mask, None
    return mask, donor
