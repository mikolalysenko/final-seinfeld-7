"""Assemble the presentation contact sheet (and keep the first title design).

The menu portraits come from ``prepare_portraits.py`` and the credited cast
photos in ``photos/``; this script deliberately does not overwrite them. Run
from any directory:

    python -I mod/graphics/source/draw_presentation.py            # contact sheet
    python -I mod/graphics/source/draw_presentation.py --title    # also the old drawn title

Rebuilds the contact sheet from the existing portrait masters. The title now
comes from ``make_title.py`` (the picked concept CA-04-title-r01-03, T122), so
``title()`` here, the first drawn design, is only written with ``--title``.
Only Pillow and NumPy (already project dependencies) are required.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "source"
MENU = ROOT / "menu"
SS = 3
W = 384


def rgb(hex_colour: str) -> tuple[int, int, int]:
    h = hex_colour.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def shade(colour, amount: float):
    if isinstance(colour, str):
        colour = rgb(colour)
    return tuple(max(0, min(255, round(c * amount))) for c in colour[:3])


def mix(a, b, t: float):
    if isinstance(a, str):
        a = rgb(a)
    if isinstance(b, str):
        b = rgb(b)
    return tuple(round(x * (1 - t) + y * t) for x, y in zip(a[:3], b[:3]))


class Art:
    def __init__(self, top: str, bottom: str, accent: str):
        self.im = Image.new("RGB", (W * SS, W * SS), top)
        a = np.array(self.im).astype(np.float32)
        yy, xx = np.mgrid[0:W * SS, 0:W * SS]
        t = (0.7 * xx + yy) / (1.7 * W * SS)
        a[:] = np.array(rgb(top)) * (1 - t[..., None]) + np.array(rgb(bottom)) * t[..., None]
        # Broad studio-light pools, like the pre-rendered FF7 portraits.
        glow = np.exp(-(((xx - 80 * SS) / (190 * SS)) ** 2 + ((yy - 60 * SS) / (170 * SS)) ** 2))
        a += glow[..., None] * 17
        self.im = Image.fromarray(np.uint8(np.clip(a, 0, 255)))
        self.d = ImageDraw.Draw(self.im)
        self.accent = rgb(accent)

    def p(self, points):
        return [(round(x * SS), round(y * SS)) for x, y in points]

    def poly(self, points, fill, outline=None, width=1):
        self.d.polygon(self.p(points), fill=fill)
        if outline:
            self.d.line(self.p(points + [points[0]]), fill=outline, width=width * SS, joint="curve")

    def ellipse(self, box, fill, outline=None, width=1):
        b = tuple(round(v * SS) for v in box)
        self.d.ellipse(b, fill=fill, outline=outline, width=width * SS if outline else 1)

    def rect(self, box, fill, outline=None, width=1, radius=0):
        b = tuple(round(v * SS) for v in box)
        if radius:
            self.d.rounded_rectangle(b, radius=radius * SS, fill=fill, outline=outline,
                                     width=width * SS if outline else 1)
        else:
            self.d.rectangle(b, fill=fill, outline=outline, width=width * SS if outline else 1)

    def line(self, points, fill, width=1):
        self.d.line(self.p(points), fill=fill, width=max(1, width * SS), joint="curve")

    def curve(self, points, fill, width=1, steps=32):
        # Catmull-Rom spline through all supplied points.
        pts = [points[0], *points, points[-1]]
        out = []
        for i in range(1, len(pts) - 2):
            p0, p1, p2, p3 = pts[i - 1:i + 3]
            for j in range(steps):
                t = j / steps
                out.append(tuple(0.5 * ((2 * p1[k]) + (-p0[k] + p2[k]) * t +
                                        (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t * t +
                                        (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t ** 3)
                                 for k in (0, 1)))
        out.append(points[-1])
        self.line(out, fill, width)

    def backdrop(self):
        self.poly([(0, 278), (384, 196), (384, 250), (0, 334)], mix(self.accent, "#ffffff", .72))
        self.poly([(0, 303), (384, 220), (384, 231), (0, 315)], mix(self.accent, "#ffffff", .42))
        self.ellipse((278, 27, 362, 111), mix(self.accent, "#ffffff", .78))
        self.ellipse((291, 40, 349, 98), mix(self.accent, "#ffffff", .88))

    def finish(self) -> Image.Image:
        self.im = self.im.resize((W, W), Image.Resampling.LANCZOS)
        a = np.asarray(self.im).astype(np.int16)
        rng = np.random.default_rng(7)
        noise = rng.choice([-2, -1, 0, 0, 0, 1, 2], (W, W, 1))
        a = np.clip(a + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(a)


SKIN = "#d9a17d"
INK = "#3b2928"


def clothing(a: Art, colour: str, shirt="#e6ded2", collar="v", pattern=None):
    # Shoulders, neck and cast shadow beneath the jaw.
    a.poly([(28, 384), (39, 329), (92, 295), (144, 285), (240, 285), (302, 304),
            (354, 337), (374, 384)], shade(colour, .62), shade(colour, .42), 2)
    a.poly([(42, 384), (52, 337), (119, 302), (155, 297), (231, 298), (293, 314),
            (338, 345), (350, 384)], colour)
    a.poly([(42, 384), (52, 337), (93, 316), (116, 384)], shade(colour, .77))
    a.poly([(293, 314), (338, 345), (350, 384), (304, 384)], shade(colour, .72))
    a.poly([(153, 254), (235, 254), (238, 312), (194, 342), (148, 310)], shade(SKIN, .77), INK, 1)
    a.poly([(158, 265), (225, 268), (224, 305), (192, 326), (157, 304)], SKIN)
    a.poly([(158, 282), (224, 278), (223, 299), (190, 316), (157, 300)], shade(SKIN, .88))
    if collar == "v":
        a.poly([(145, 296), (191, 332), (159, 384), (111, 318)], shade(colour, 1.09), shade(colour, .62), 1)
        a.poly([(239, 297), (191, 332), (222, 384), (278, 318)], shade(colour, .92), shade(colour, .58), 1)
        a.poly([(171, 326), (191, 340), (211, 325), (214, 384), (170, 384)], shirt)
    elif collar == "open":
        a.poly([(146, 294), (188, 328), (154, 352), (126, 309)], shirt, shade(shirt, .7), 1)
        a.poly([(237, 294), (193, 328), (226, 352), (258, 310)], shade(shirt, .92), shade(shirt, .7), 1)
        a.poly([(185, 330), (198, 330), (207, 384), (178, 384)], shade(SKIN, .94))
    else:
        a.poly([(147, 296), (192, 326), (238, 296), (244, 384), (143, 384)], shirt)
    if pattern == "plaid":
        for x in (72, 112, 270, 310):
            a.line([(x, 329), (x + 10, 384)], "#755747", 4)
            a.line([(x + 8, 329), (x + 18, 384)], "#d5b17d", 2)
        for y in (346, 374):
            a.line([(49, y), (135, y + 3)], "#795c50", 3)
            a.line([(256, y), (342, y - 2)], "#795c50", 3)
    elif pattern == "vintage":
        for x, y, c in [(76, 347, "#e1b94d"), (113, 323, "#b94f3c"), (289, 348, "#e1b94d"),
                        (323, 372, "#b94f3c"), (82, 387, "#b94f3c"), (259, 382, "#d8c77b")]:
            a.poly([(x, y - 14), (x + 9, y), (x, y + 14), (x - 9, y)], c)
            a.ellipse((x - 3, y - 3, x + 3, y + 3), shade(colour, .55))


def ears(a: Art, skin, left=105, right=278, top=157, bottom=222):
    a.ellipse((left - 22, top, left + 17, bottom), shade(skin, .83), INK, 2)
    a.ellipse((right - 12, top + 3, right + 24, bottom - 2), shade(skin, .88), INK, 2)
    a.curve([(left - 11, top + 15), (left - 2, top + 8), (left + 3, bottom - 14)], shade(skin, .65), 3)
    a.curve([(right + 10, top + 17), (right + 1, top + 12), (right - 2, bottom - 15)], shade(skin, .69), 3)


def face(a: Art, skin=SKIN, shape="oval", jaw=271):
    if shape == "long":
        pts = [(120, 87), (155, 58), (222, 57), (264, 85), (275, 149), (264, 226),
               (239, jaw + 12), (193, jaw + 26), (148, jaw + 8), (119, 231), (105, 154)]
    elif shape == "round":
        pts = [(117, 91), (153, 65), (229, 66), (268, 96), (287, 159), (279, 226),
               (249, jaw + 8), (194, jaw + 22), (137, jaw + 5), (102, 224), (94, 155)]
    elif shape == "square":
        pts = [(118, 84), (157, 58), (230, 61), (269, 92), (278, 159), (269, 237),
               (238, jaw + 15), (158, jaw + 15), (119, 232), (105, 158)]
    else:
        pts = [(120, 85), (155, 59), (224, 60), (263, 88), (274, 153), (259, 226),
               (230, jaw + 12), (190, jaw + 24), (151, jaw + 7), (119, 224), (105, 151)]
    a.poly(pts, shade(skin, .63), INK, 2)
    # Right-side shadow and central light establish the upper-left studio light.
    inner = [(x - 4 if x > 195 else x + 4, y + 2) for x, y in pts]
    a.poly(inner, skin)
    a.poly([(230, 72), (260, 94), (268, 156), (253, 222), (225, jaw + 4),
            (211, jaw + 10), (229, 240), (240, 177), (231, 120)], shade(skin, .84))
    a.poly([(135, 102), (158, 79), (189, 73), (168, 117), (153, 185), (158, 225),
            (137, 212), (120, 161)], mix(skin, "#ffe4bf", .26))
    a.ellipse((137, 188, 180, 221), mix(skin, "#d88272", .18))
    a.ellipse((218, 186, 251, 215), mix(skin, "#c66c63", .17))


def eyes(a: Art, skin=SKIN, mood="smirk", wide=False, y=166):
    for cx, cy, flip in ((151, y, 1), (229, y - 2, -1)):
        rw, rh = (29, 18) if wide else (31, 13)
        a.ellipse((cx - rw // 2, cy - rh // 2, cx + rw // 2, cy + rh // 2), "#f3e8d7", shade(skin, .48), 1)
        iris = "#4c3829"
        a.ellipse((cx - 5 + flip * 2, cy - 6, cx + 6 + flip * 2, cy + 6), iris)
        a.ellipse((cx - 2 + flip * 2, cy - 3, cx + 3 + flip * 2, cy + 3), "#191b20")
        a.ellipse((cx - 2 + flip * 2, cy - 4, cx + 1 + flip * 2, cy - 1), "#fff7e6")
        if mood == "angry":
            a.line([(cx - 16, cy - 11 + flip * 3), (cx + 16, cy - 15 - flip * 3)], "#4b332d", 5)
        elif mood == "worried":
            a.curve([(cx - 16, cy - 13 - flip * 3), (cx, cy - 20), (cx + 16, cy - 12 + flip * 3)], "#51372e", 4)
        elif mood == "smirk" and flip == 1:
            a.curve([(cx - 17, cy - 12), (cx, cy - 22), (cx + 17, cy - 15)], "#443029", 4)
        else:
            a.curve([(cx - 16, cy - 13), (cx, cy - 17), (cx + 16, cy - 12)], "#49322c", 4)
        a.line([(cx - 13, cy + 10), (cx + 10, cy + 11)], mix(skin, "#9d6254", .42), 1)


def nose(a: Art, skin=SKIN, long=False, broad=False):
    y2 = 222 if long else 211
    half = 18 if broad else 13
    a.poly([(188, 162), (181, 195), (177, y2), (191, y2 + 8), (204, y2 + 2),
            (196, y2 - 3), (195, 173)], shade(skin, .79))
    a.curve([(187, 165), (183, 193), (183, y2 - 1), (191, y2 + 2)], mix(skin, "#ffe2bd", .35), 3)
    a.curve([(176, y2 + 4), (184, y2 + 10), (191, y2 + 7), (199, y2 + 10), (207, y2 + 3)], shade(skin, .55), 2)
    a.ellipse((191 - half, y2 - 1, 191 + half, y2 + 12), mix(skin, "#c77d67", .22))
    a.curve([(183, y2 + 7), (190, y2 + 9), (196, y2 + 7)], shade(skin, .52), 2)


def mouth(a: Art, skin=SKIN, kind="smirk", y=244):
    if kind == "grin":
        a.poly([(150, y - 6), (174, y - 12), (206, y - 11), (233, y - 5),
                (216, y + 20), (190, y + 27), (166, y + 17)], "#64352f", shade(skin, .46), 2)
        a.poly([(157, y - 5), (179, y - 8), (207, y - 7), (226, y - 4),
                (211, y + 5), (179, y + 6)], "#fff1db")
        a.poly([(174, y + 19), (194, y + 13), (213, y + 15), (203, y + 21), (189, y + 23)], "#c67d74")
        a.curve([(153, y + 15), (146, y + 20), (143, y + 26)], shade(skin, .63), 2)
    elif kind == "shout":
        a.ellipse((157, y - 12, 226, y + 39), "#592d2b", shade(skin, .44), 2)
        a.poly([(163, y - 7), (185, y - 12), (211, y - 9), (221, y - 4), (213, y + 3), (170, y + 3)], "#fff0db")
        a.ellipse((174, y + 16, 211, y + 32), "#bd6d67")
        a.line([(153, y - 15), (145, y - 24)], shade(skin, .55), 2)
        a.line([(229, y - 12), (237, y - 21)], shade(skin, .55), 2)
    elif kind == "worried":
        a.curve([(159, y + 11), (179, y - 2), (203, y), (224, y + 9)], "#754238", 4)
        a.curve([(166, y + 16), (190, y + 22), (215, y + 15)], shade(skin, .72), 2)
    else:
        a.curve([(158, y), (180, y + 5), (204, y + 2), (224, y - 7)], "#7d453c", 3)
        a.curve([(173, y + 11), (192, y + 14), (209, y + 8)], mix(skin, "#ffe0bd", .28), 2)
        a.line([(225, y - 10), (231, y - 14)], shade(skin, .55), 2)


def glasses(a: Art, wire=False, y=165):
    frame = "#766557" if wire else "#332c2b"
    width = 2 if wire else 4
    for box in ((127, y - 14, 177, y + 16), (205, y - 15, 254, y + 15)):
        a.rect(box, None, frame, width, radius=10 if wire else 6)
        a.line([(box[0] + 5, box[1] + 4), (box[0] + 16, box[1] + 1)], "#f6ead5", 2)
    a.curve([(177, y - 3), (190, y - 8), (205, y - 4)], frame, width)
    a.line([(127, y - 5), (107, y - 11)], frame, width)
    a.line([(254, y - 5), (274, y - 12)], frame, width)


def jerry(flashback=False):
    a = Art("#d8e1df", "#a8bcc2", "#4d7180")
    a.backdrop()
    clothing(a, "#57757c" if flashback else "#394b59", "#e8c9bd" if flashback else "#e6e0cf", "open")
    ears(a, "#d8a17e", 108, 276)
    face(a, "#d8a17e", "long", 268)
    # Swept, neat dark hair; the flashback gets a more extravagant 1980s crest.
    hair = "#292729"
    top = 24 if flashback else 39
    a.poly([(105, 146), (102, 91), (117, 58), (145, 38), (171, top), (207, top + 7),
            (245, 49), (270, 83), (276, 142), (260, 121), (252, 88), (227, 75),
            (202, 80), (172, 70), (143, 87), (126, 122), (120, 157)], hair, "#1d2025", 2)
    a.poly([(124, 77), (158, 45), (190, top + 7), (219, 48), (202, 58), (166, 57), (141, 83)], "#454044")
    a.curve([(136, 69), (169, 42), (205, 47), (233, 64)], "#5b5050", 3)
    a.curve([(153, 77), (184, 59), (220, 68)], "#151a20", 5)
    eyes(a, "#d8a17e", "smirk", y=165)
    nose(a, "#d8a17e", long=True)
    mouth(a, "#d8a17e", "grin" if flashback else "smirk", y=243)
    if not flashback:
        a.curve([(219, 215), (230, 228), (230, 238)], shade("#d8a17e", .65), 1)
    return a.finish()


def george():
    skin = "#d59a78"
    a = Art("#e3d7c2", "#c2af98", "#997144")
    a.backdrop()
    clothing(a, "#8d7b5d", "#5d7783", "v")
    ears(a, skin, 98, 286, 158, 222)
    face(a, skin, "round", 264)
    # Bald dome and two insecure little side wings.
    a.poly([(102, 155), (96, 111), (108, 78), (132, 59), (151, 54), (137, 73), (120, 102), (119, 153)], "#514139")
    a.poly([(265, 151), (270, 105), (259, 80), (244, 66), (232, 59), (249, 88), (253, 122)], "#514139")
    a.curve([(119, 98), (137, 71), (161, 62)], "#756052", 3)
    a.curve([(251, 94), (240, 74), (226, 66)], "#756052", 3)
    eyes(a, skin, "worried", y=166)
    glasses(a, wire=True, y=166)
    nose(a, skin, broad=True)
    mouth(a, skin, "shout", y=240)
    a.curve([(141, 274), (184, 288), (237, 272)], shade(skin, .67), 2)
    return a.finish()


def elaine():
    skin = "#d6a080"
    a = Art("#e5d5d9", "#c5aebc", "#9b5876")
    a.backdrop()
    # The hair silhouette comes first: it is the character at thumbnail size.
    a.ellipse((57, 20, 319, 291), "#33292b", "#241f24", 3)
    for box in [(51, 73, 120, 180), (64, 29, 143, 115), (109, 5, 198, 82),
                (189, 7, 279, 89), (254, 49, 329, 154), (269, 128, 327, 237),
                (46, 146, 117, 253)]:
        a.ellipse(box, "#382b2d")
    clothing(a, "#60455f", "#d4a59a", "v")
    a.line([(103, 324), (85, 383)], "#b98591", 5)
    ears(a, skin, 111, 270, 161, 217)
    face(a, skin, "oval", 265)
    # Curl masses frame, rather than hide, the eyes and smile.
    a.poly([(106, 155), (112, 89), (145, 55), (182, 43), (230, 52), (263, 85),
            (273, 142), (253, 118), (239, 88), (212, 76), (188, 90), (164, 72),
            (136, 93), (127, 134), (126, 176)], "#30272a")
    for pts in [[(111, 119), (91, 158), (111, 198), (98, 236)],
                [(263, 102), (287, 146), (267, 183), (286, 221)],
                [(137, 62), (161, 43), (194, 51)], [(218, 54), (249, 68), (259, 96)]]:
        a.curve(pts, "#5b4040", 7)
        a.curve([(x - 2, y - 2) for x, y in pts], "#806055", 2)
    eyes(a, skin, "smirk", y=165)
    nose(a, skin)
    mouth(a, skin, "grin", y=239)
    a.ellipse((101, 204, 113, 224), None, "#d5ae52", 3)
    return a.finish()


def susan():
    skin = "#e0b397"
    a = Art("#e4ded2", "#c5c2b4", "#9c8b69")
    a.backdrop()
    clothing(a, "#596675", "#e8dfca", "open")
    ears(a, skin, 111, 271, 161, 215)
    face(a, skin, "oval", 267)
    a.poly([(105, 193), (100, 112), (112, 69), (145, 39), (187, 30), (234, 41),
            (267, 72), (282, 121), (279, 228), (256, 274), (244, 221), (257, 159),
            (247, 105), (227, 81), (194, 72), (164, 78), (135, 104), (127, 161),
            (137, 225), (129, 267), (108, 234)], "#75604f", "#4f443d", 2)
    a.poly([(120, 96), (151, 53), (190, 43), (227, 54), (197, 58), (164, 73), (141, 105)], "#a18a6c")
    a.curve([(149, 67), (177, 48), (211, 51), (238, 73)], "#c0a782", 4)
    a.poly([(248, 117), (266, 156), (253, 227), (240, 254), (247, 184)], "#554a42")
    eyes(a, skin, "soft", y=165)
    nose(a, skin)
    mouth(a, skin, "smirk", y=243)
    a.ellipse((187, 348, 197, 358), "#d0ae59")
    a.curve([(164, 324), (191, 349), (218, 324)], "#c9a75a", 2)
    return a.finish()


def kramer():
    skin = "#d4a07c"
    a = Art("#d9dfcc", "#b3c0a7", "#5e8464")
    a.backdrop()
    clothing(a, "#46746b", "#d0b37a", "v", "vintage")
    ears(a, skin, 108, 275, 161, 221)
    face(a, skin, "long", 267)
    # Upright, architectural shock of hair.
    a.poly([(108, 151), (104, 89), (117, 65), (112, 38), (135, 43), (137, 14),
            (158, 28), (174, 1), (189, 26), (211, 5), (218, 33), (248, 20),
            (245, 50), (269, 48), (259, 77), (276, 100), (274, 151), (256, 111),
            (246, 83), (218, 71), (179, 72), (145, 80), (125, 110), (121, 158)], "#40342e", "#282426", 2)
    a.poly([(129, 61), (146, 31), (154, 57), (176, 20), (183, 54), (209, 25),
            (212, 58), (240, 40), (232, 69), (197, 61), (158, 68)], "#665045")
    a.curve([(141, 69), (168, 51), (197, 59), (225, 53)], "#8a6a52", 3)
    eyes(a, skin, "wide", wide=True, y=164)
    nose(a, skin, long=True)
    mouth(a, skin, "grin", y=243)
    return a.finish()


def peterman():
    skin = "#cf9b77"
    a = Art("#e3ddca", "#beb8a1", "#948356")
    a.backdrop()
    clothing(a, "#9a8961", "#d9caa6", "open")
    a.poly([(131, 311), (157, 295), (191, 328), (232, 296), (254, 315), (216, 350), (169, 350)], "#7c493b")
    ears(a, skin, 109, 275, 158, 220)
    face(a, skin, "square", 266)
    a.poly([(108, 145), (107, 93), (121, 62), (148, 40), (185, 31), (227, 36),
            (259, 57), (275, 91), (274, 144), (257, 111), (252, 82), (224, 67),
            (196, 68), (165, 77), (134, 100), (123, 145)], "#d6d1bf", "#69665e", 2)
    a.poly([(121, 77), (153, 47), (193, 38), (234, 49), (207, 49), (175, 57), (146, 79)], "#f1ead7")
    for pts in [[(139, 65), (172, 42), (207, 45)], [(161, 72), (192, 55), (229, 60)],
                [(229, 48), (253, 69), (260, 95)]]:
        a.curve(pts, "#aaa795", 3)
    eyes(a, skin, "smirk", y=165)
    nose(a, skin, long=True)
    mouth(a, skin, "smirk", y=244)
    a.curve([(151, 222), (162, 228), (175, 229)], shade(skin, .7), 1)
    return a.finish()


def uncle_leo():
    skin = "#d0a080"
    a = Art("#c8c3bd", "#858b94", "#6c4b52")
    a.backdrop()
    clothing(a, "#493a46", "#312f3b", "v")
    ears(a, skin, 101, 282, 159, 221)
    face(a, skin, "round", 264)
    a.poly([(103, 149), (99, 107), (111, 77), (132, 59), (150, 58), (130, 83), (120, 116), (119, 155)], "#b2aca0", "#625e59", 1)
    a.poly([(264, 151), (273, 111), (260, 78), (241, 61), (230, 60), (248, 87), (253, 122)], "#aaa69c", "#625e59", 1)
    a.curve([(111, 96), (125, 72), (142, 65)], "#ded5c2", 3)
    # Heavy, delighted eyebrows remain visible above the frames.
    a.curve([(130, 139), (148, 128), (171, 137)], "#62534a", 6)
    a.curve([(207, 136), (229, 126), (250, 137)], "#62534a", 6)
    eyes(a, skin, "wide", wide=True, y=166)
    glasses(a, wire=False, y=166)
    nose(a, skin, broad=True)
    mouth(a, skin, "grin", y=240)
    a.curve([(136, 271), (184, 283), (237, 270)], shade(skin, .66), 2)
    return a.finish()


def frank():
    skin = "#d89578"
    a = Art("#dfd8ca", "#bab3a8", "#97684f")
    a.backdrop()
    clothing(a, "#b69b77", "#ded1b5", "v", "plaid")
    ears(a, skin, 99, 284, 157, 223)
    face(a, skin, "square", 263)
    a.poly([(103, 148), (101, 106), (113, 79), (134, 61), (153, 57), (132, 83), (120, 117), (119, 151)], "#9a968c")
    a.poly([(264, 151), (272, 107), (259, 77), (239, 61), (226, 60), (247, 89), (253, 122)], "#96938b")
    a.curve([(114, 91), (128, 72), (143, 66)], "#d0c8b7", 3)
    eyes(a, skin, "angry", y=166)
    glasses(a, wire=True, y=166)
    nose(a, skin, broad=True)
    mouth(a, skin, "shout", y=238)
    a.line([(135, 216), (127, 230)], shade(skin, .58), 2)
    a.line([(246, 214), (255, 228)], shade(skin, .58), 2)
    return a.finish()


def newman():
    skin = "#d5a080"
    a = Art("#ccd5dc", "#909eae", "#405e7c")
    a.backdrop()
    clothing(a, "#405f7d", "#5c7d97", "open")
    # Postal shirt seams and a tiny, wordless envelope badge.
    a.line([(83, 339), (92, 384)], "#7893a5", 3)
    a.line([(301, 333), (291, 384)], "#2d485f", 3)
    a.rect((273, 347, 307, 365), "#d7d8cb", "#273e52", 1)
    a.poly([(274, 348), (290, 358), (306, 348)], "#d7d8cb", "#66777d", 1)
    ears(a, skin, 96, 287, 160, 224)
    face(a, skin, "round", 265)
    # Curls at the temples below a tilted postal cap.
    for box in ((97, 91, 135, 158), (248, 88, 286, 158), (112, 65, 147, 111), (237, 62, 271, 112)):
        a.ellipse(box, "#3d3432")
    a.poly([(105, 100), (116, 52), (157, 30), (220, 28), (265, 49), (280, 83),
            (257, 96), (196, 80), (139, 91)], "#314b66", "#203345", 2)
    a.poly([(112, 91), (156, 77), (209, 75), (270, 88), (280, 99), (221, 96),
            (165, 94), (119, 108)], "#233b52", "#1c2d3c", 2)
    a.poly([(141, 50), (176, 37), (221, 39), (248, 52), (209, 47), (169, 52)], "#57728a")
    a.ellipse((184, 42, 208, 61), "#c8c6ae", "#203345", 1)
    eyes(a, skin, "smirk", y=166)
    glasses(a, wire=False, y=166)
    nose(a, skin, broad=True)
    mouth(a, skin, "smirk", y=244)
    a.curve([(143, 276), (189, 287), (240, 273)], shade(skin, .67), 2)
    return a.finish()


def lil_jerry():
    a = Art("#d9dfd4", "#a9b8ad", "#8a5a35")
    a.backdrop()
    # Dark tail and hackle silhouette.
    a.poly([(47, 384), (62, 296), (108, 255), (130, 204), (252, 186), (323, 258),
            (353, 384)], "#5c3528", "#392c29", 2)
    a.poly([(71, 384), (93, 298), (137, 254), (165, 226), (259, 219), (312, 287),
            (330, 384)], "#bd642f")
    for pts, col in [([(82, 375), (121, 287), (151, 254), (139, 332)], "#e39a43"),
                     ([(127, 384), (164, 260), (189, 235), (185, 348)], "#f0b64f"),
                     ([(190, 384), (210, 247), (237, 232), (251, 348)], "#d98534"),
                     ([(249, 384), (264, 268), (290, 286), (312, 374)], "#8f412b")]:
        a.poly(pts, col, shade(col, .65), 1)
    # White ear patch and neck.
    a.poly([(120, 224), (134, 130), (176, 92), (239, 98), (278, 143), (276, 214),
            (241, 255), (183, 269), (143, 252)], "#e6d4aa", "#4b332a", 2)
    a.poly([(124, 209), (145, 142), (177, 119), (171, 180), (184, 245), (148, 246)], "#f1e3bf")
    a.poly([(229, 108), (267, 137), (278, 185), (259, 223), (240, 195), (246, 151)], "#b99a73")
    # Comb: three proud, unmistakable lobes.
    a.poly([(139, 128), (124, 95), (133, 65), (151, 72), (154, 34), (174, 19),
            (190, 51), (207, 22), (227, 35), (226, 72), (251, 65), (263, 87),
            (247, 118), (217, 103), (178, 108)], "#b33b31", "#682c29", 2)
    a.poly([(145, 82), (158, 61), (169, 37), (177, 68), (190, 81), (207, 47),
            (215, 77), (236, 83), (222, 94), (178, 92)], "#df6250")
    # Beak, wattle and fierce eye.
    a.poly([(243, 157), (329, 177), (270, 202), (238, 190)], "#d99a36", "#65452d", 2)
    a.poly([(257, 174), (316, 179), (269, 185)], "#f3c55c")
    a.line([(269, 188), (310, 181)], "#6e482c", 2)
    a.poly([(225, 191), (248, 200), (243, 244), (222, 265), (207, 235), (213, 207)], "#ae3c32", "#652d29", 2)
    a.ellipse((158, 125, 222, 182), "#d2b27c", "#5a3b2d", 2)
    a.ellipse((174, 132, 215, 172), "#f0dcac")
    a.ellipse((187, 134, 211, 165), "#a82f27")
    a.ellipse((194, 138, 208, 160), "#181d1d")
    a.ellipse((197, 138, 202, 144), "#fff4d5")
    a.poly([(159, 131), (184, 115), (222, 124), (215, 137), (184, 130), (167, 143)], "#7d392b")
    a.ellipse((134, 183, 165, 215), "#ede0bd", "#ae9570", 1)
    return a.finish()


PORTRAITS = {
    "CLOUD": jerry,
    "PCLOUD": lambda: jerry(True),
    "BARRE": george,
    "TIFA": elaine,
    "EARITH": susan,
    "RED": lil_jerry,
    "YUFI": kramer,
    "KETC": peterman,
    "BINS": uncle_leo,
    "CIDO": frank,
    "PCEFI": newman,
}


def font(path: str, size: int, index: int = 0):
    return ImageFont.truetype(str(Path(path)), size=size, index=index)


def fitted_text(text: str, font_path: str, size: int, width: int, *, index=0,
                fill="#222222", stroke=0, stroke_fill="#222222") -> Image.Image:
    f = font(font_path, size, index)
    box = f.getbbox(text, stroke_width=stroke)
    layer = Image.new("RGBA", (box[2] - box[0] + 20, box[3] - box[1] + 20))
    d = ImageDraw.Draw(layer)
    d.text((10 - box[0], 10 - box[1]), text, font=f, fill=fill,
           stroke_width=stroke, stroke_fill=stroke_fill)
    layer = layer.crop(layer.getbbox())
    return layer.resize((width, round(layer.height * width / layer.width)), Image.Resampling.LANCZOS)


def title() -> Image.Image:
    # Draw at 4x the requested master, then reduce to a 1280x896 master.
    S = 4
    im = Image.new("RGBA", (320 * S * 4, 224 * S * 4), "white")
    d = ImageDraw.Draw(im)

    def pts(values):
        return [(round(x * S * 4), round(y * S * 4)) for x, y in values]

    # The FF7 meteor becomes an airborne marble rye, with a deli-paper swoosh.
    d.polygon(pts([(40, 142), (91, 123), (168, 92), (247, 51), (281, 22),
                   (255, 58), (197, 99), (115, 137)]), fill="#e8c65b")
    d.polygon(pts([(57, 145), (123, 119), (197, 78), (264, 33), (226, 75),
                   (159, 119), (94, 145)]), fill="#c54b36")
    d.polygon(pts([(83, 143), (150, 111), (211, 72), (252, 47), (219, 82),
                   (157, 125), (111, 145)]), fill="#f1df9c")
    # A few speed lines keep the emblem graphic rather than realistic.
    for line, colour, width in [([(177, 65), (246, 24), (274, 16)], "#9e3430", 2),
                                ([(188, 80), (256, 42), (284, 35)], "#e0a839", 2),
                                ([(120, 120), (183, 86), (218, 63)], "#fff5cf", 3)]:
        d.line(pts(line), fill=colour, width=width * S * 4, joint="curve")

    # Loaf drawn on its own transparent tile and tilted into the swoosh.
    loaf = Image.new("RGBA", (280 * S, 220 * S))
    ld = ImageDraw.Draw(loaf)
    ld.ellipse((12 * S, 36 * S, 261 * S, 192 * S), fill="#633c29", outline="#392b27", width=3 * S)
    ld.ellipse((23 * S, 40 * S, 247 * S, 178 * S), fill="#b97942")
    ld.ellipse((36 * S, 48 * S, 225 * S, 168 * S), fill="#ead7a3", outline="#8b5736", width=3 * S)
    # Marble swirls: alternating baked dough ribbons, deliberately bold at 320px.
    for off, colour, width in [(0, "#6e4431", 14), (18, "#a26640", 9), (37, "#704332", 10)]:
        ld.arc((52 * S + off * S, 61 * S, 205 * S, 154 * S), 165, 510, fill=colour, width=width * S)
    ld.arc((73 * S, 75 * S, 180 * S, 144 * S), 160, 500, fill="#f4e6bb", width=9 * S)
    ld.arc((94 * S, 87 * S, 162 * S, 135 * S), 150, 490, fill="#805039", width=8 * S)
    ld.ellipse((119 * S, 102 * S, 138 * S, 119 * S), fill="#f1dfad")
    # Scored crust highlights.
    for x, y in [(60, 51), (103, 39), (149, 38), (191, 48)]:
        ld.arc(((x - 15) * S, (y - 9) * S, (x + 17) * S, (y + 20) * S), 195, 320,
               fill="#edc17b", width=4 * S)
    loaf = loaf.rotate(-24, resample=Image.Resampling.BICUBIC, expand=True)
    loaf.thumbnail((105 * S * 4, 86 * S * 4), Image.Resampling.LANCZOS)
    im.alpha_composite(loaf, (round(47 * S * 4), round(58 * S * 4)))

    brush = "/System/Library/Fonts/Supplemental/Brush Script.ttf"
    serif = "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf"
    japanese = "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"
    if not Path(brush).exists():
        brush = "/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf"
    if not Path(serif).exists():
        serif = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
    if not Path(japanese).exists():
        japanese = serif

    # Restrained FF serif caps frame the very un-FF sitcom script.
    final = fitted_text("F I N A L", serif, 30 * S * 4, 80 * S * 4,
                        fill="#26343c", stroke=S, stroke_fill="#f8f5e9")
    im.alpha_composite(final, (43 * S * 4, 42 * S * 4))
    seven = fitted_text("VII", serif, 45 * S * 4, 43 * S * 4,
                        fill="#26343c", stroke=S, stroke_fill="#f8f5e9")
    im.alpha_composite(seven, (263 * S * 4, 103 * S * 4))
    word = fitted_text("Seinfeld", brush, 91 * S * 4, 224 * S * 4,
                       fill="#b72e35", stroke=2 * S, stroke_fill="#fbf7e9")
    # A dark lower-right keyline gives the red script the printed-title weight.
    shadow = Image.new("RGBA", word.size)
    shadow.putalpha(word.getchannel("A"))
    sd = ImageDraw.Draw(shadow)
    sd.bitmap((0, 0), word.getchannel("A"), fill="#4c3030")
    im.alpha_composite(shadow, (37 * S * 4 + 2 * S * 4, 57 * S * 4 + 2 * S * 4))
    im.alpha_composite(word, (37 * S * 4, 57 * S * 4))
    d = ImageDraw.Draw(im)
    d.line(pts([(45, 146), (284, 146)]), fill="#26343c", width=S * 3)
    jp = fitted_text("ファイナル・サインフェルド VII", japanese, 10 * S * 4, 116 * S * 4,
                     fill="#3b4142")
    im.alpha_composite(jp, (163 * S * 4, 151 * S * 4))
    return im.resize((1280, 896), Image.Resampling.LANCZOS).convert("RGB")


def contact_sheet(images: dict[str, Image.Image]) -> Image.Image:
    sheet = Image.new("RGB", (4 * 210, 3 * 228), "#242a30")
    d = ImageDraw.Draw(sheet)
    f = ImageFont.load_default(size=15)
    for i, (slot, master) in enumerate(images.items()):
        x, y = (i % 4) * 210 + 9, (i // 4) * 228 + 8
        sheet.paste(master.resize((192, 192), Image.Resampling.LANCZOS), (x, y))
        d.text((x + 96, y + 204), slot, font=f, fill="#f2eee2", anchor="mm")
    return sheet


def main(with_title: bool = False):
    MASTER.mkdir(parents=True, exist_ok=True)
    images = {}
    for slot in PORTRAITS:
        images[slot] = Image.open(MASTER / f"{slot}.png").convert("RGB")
    if with_title:
        logo = title()
        logo.save(MASTER / "title.png")
        logo.resize((320, 224), Image.Resampling.LANCZOS).save(ROOT / "title.png", optimize=True)
    contact_sheet(images).save(MASTER / "contact-sheet.png")
    print(f"{'Title and c' if with_title else 'C'}ontact sheet written to {ROOT}; portraits left unchanged")


if __name__ == "__main__":
    import sys
    main("--title" in sys.argv[1:])
