"""Author the native Super Nova meshes and TIM artwork. Run with uv run python from the checkout."""

import itertools
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from fs7 import config
from fs7.battlemodel import Mesh, Poly

ROOT = config.MOD / "graphics"
FONTS = Path("/System/Library/Fonts/Supplemental")
PAPER = "#fff1bd"
NAVY = "#132741"
INK = "#291c28"
RED = "#d74636"


class Prop:
    """Textured triangles drawn with the source object's texture page and CLUT."""

    def __init__(self, page, clut):
        self.mesh = Mesh([], [], (page, 0, 0, 0))
        self.clut = clut

    def quad(self, points, uv):
        ids = []
        for pt in points:
            if pt not in self.mesh.vertices:
                self.mesh.vertices.append(pt)
            ids.append(self.mesh.vertices.index(pt))
        for corners in ((0, 1, 2), (0, 2, 3), (2, 1, 0), (3, 2, 0)):
            verts = tuple(ids[k] for k in corners)
            self.mesh.polys.append(
                Poly("tt", verts, uv=tuple(uv[k] for k in corners), clut=self.clut, extra=8 * verts[-1])
            )

    def cuboid(self, rx, ry, front, back, bottom_uv=125):
        verts = [(x * rx, y * ry, z) for z in (front, back) for y in (-1, 1) for x in (-1, 1)]
        uv = [(2, 2), (125, 2), (125, bottom_uv), (2, bottom_uv)]
        for corners in ((0, 1, 3, 2), (5, 4, 6, 7), (4, 5, 1, 0), (2, 3, 7, 6), (4, 0, 2, 6), (1, 5, 7, 3)):
            self.quad([verts[k] for k in corners], uv)

    def save(self, name):
        (ROOT / "supernova" / name).write_bytes(self.mesh.encode())


def models():
    p = Prop(186, 0x3FF0)
    p.cuboid(234, 185, -100, 430)
    folds = [(40, 430), (-140, 650), (125, 890), (-115, 1130), (110, 1380), (-105, 1610), (95, 1850)]
    for (y, z), (yy, zz) in itertools.pairwise(folds):
        p.quad(
            [(-116, y, z), (116, y, z), (116, yy, zz), (-116, yy, zz)],
            [(2, 130), (125, 130), (125, 252), (2, 252)],
        )
    p.save("parcel.mesh")
    for prefix, clut in [("", 0x3F70), ("final-", 0x3FF0)]:
        p = Prop(172, clut)
        p.cuboid(146, 93, -6, 6, bottom_uv=89)
        p.save(prefix + "letter.mesh")

        # Bank the strip around each fold so its red face catches the camera as the debris spins.
        p = Prop(172, clut)
        folds = [
            ((-240, -50, 0), (-233, -10, 12)),
            ((-151, 24, 16), (-148, 72, 34)),
            ((-60, 18, 79), (-57, 39, 123)),
            ((17, -69, 45), (27, -32, 73)),
            ((121, 1, -48), (126, 51, -34)),
            ((229, -38, -25), (238, -12, 11)),
        ]
        for (a, b), (c, d) in itertools.pairwise(folds):
            p.quad([a, c, d, b], [(2, 93), (125, 93), (125, 125), (2, 125)])
        p.save(prefix + "red-tape.mesh")


def font(size, narrow=False):
    name = "DIN Condensed Bold.ttf" if narrow else "Arial Bold.ttf"
    return ImageFont.truetype(str(FONTS / name) if (FONTS / name).exists() else "DejaVuSans-Bold.ttf", size)


def label(d, x, y, value, size, color=PAPER, narrow=False):
    d.text((x, y), value, font=font(size, narrow), fill=color, anchor="mm")


def put(file, target, img):
    size = tuple(map(int, target.split("-")[2].split("x")))
    bpp = int(target.split("-")[3].removesuffix("bpp"))
    img = img.resize(size, Image.Resampling.LANCZOS)
    # Reserve index zero for the GPU's transparent background, including in antialiased edges.
    alpha = img.getchannel("A").point(lambda n: 255 if n >= 128 else 0)
    colors = img.convert("RGB").quantize(colors=(1 << bpp) - 1)
    indexed = colors.point([min(i + 1, 255) for i in range(256)])
    indexed.putpalette(([0, 0, 0] + colors.getpalette())[:768])
    indexed.paste(0, (0, 0, *size), alpha.point(lambda n: 255 - n))
    indexed.info["transparency"] = 0
    path = ROOT / "tim" / "SNOVA" / f"SNOVA{file}.LZS" / (target + ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    indexed.save(path)


def newark_route():
    im = Image.new("RGBA", (256, 252))
    d = ImageDraw.Draw(im)
    blue, ice, amber = "#243d5b", "#9ddce5", "#ffb34a"
    d.rounded_rectangle((6, 5, 249, 246), radius=14, outline=ice, width=3)
    d.rounded_rectangle((11, 10, 244, 241), radius=11, outline=blue, width=2)
    label(d, 128, 23, "PARCEL ROUTING   /   NJ", 17, ice, True)
    label(d, 128, 53, "NEWARK", 45, PAPER)
    d.line((19, 76, 237, 76), fill=ice, width=2)
    # An eastbound routing loop from Penn Station, down to the airport and back.
    for x in range(35, 230, 22):
        d.line((x, 84, x - 14, 202), fill=blue, width=1)
    for y in range(94, 200, 17):
        d.line((23, y, 229, y + 7), fill=blue, width=1)
    d.line([(230, 83), (212, 99), (220, 122), (235, 143), (231, 178)], fill=ice, width=4)
    route = [(43, 103), (84, 103), (113, 133), (173, 133), (173, 147),
             (130, 185), (55, 185), (31, 160), (31, 115), (43, 103)]
    d.line(route, fill=amber, width=5)
    for triangle in [[(87, 100), (101, 120), (80, 110)], [(135, 172), (128, 188), (147, 181)],
                     [(22, 151), (31, 136), (40, 151)]]:
        d.polygon(triangle, fill=amber)
    for x, y, text, pos in [(43, 103, "PENN STN", (85, 89)), (173, 133, "IRONBOUND", (164, 115)),
                             (55, 185, "EWR AIR MAIL", (124, 200))]:
        d.ellipse((x-6, y-6, x+6, y+6), fill=NAVY, outline=PAPER, width=3)
        label(d, *pos, text, 21, PAPER, True)
    d.rectangle((15, 216, 240, 239), fill=blue)
    label(d, 128, 227, "RETURN VIA NEWARK", 22, PAPER, True)
    return im


def postal_code():
    # FF7 reveals strips of this atlas individually. The middle column of
    # equations, the ellipse to its left and the lower strips have separate UVs.
    im = Image.new("RGBA", (256, 248))
    d = ImageDraw.Draw(im)

    def strip(box, text, color=PAPER):
        # Each sprite samples a different width and height, even in the same column.
        x, y, width, height = box
        face = font(26, True)
        bounds = face.getbbox(text)
        ink = Image.new("RGBA", (bounds[2] - bounds[0], bounds[3] - bounds[1]))
        ImageDraw.Draw(ink).text((-bounds[0], -bounds[1]), text, font=face, fill=color)
        ink.thumbnail((width, height), Image.Resampling.LANCZOS)
        im.alpha_composite(ink, (x, y))

    strip((2, 3, 162, 10), "§ 1   NEWARK PARCEL CODE")
    strip((2, 16, 142, 10), "TAX SHALL ATTACH")
    strip((35, 28, 204, 10), "UPON LICKING THE STAMP.")
    strip((30, 43, 160, 10), "REMIT BY MAIL.")
    strip((130, 72, 121, 16), "STAMP     1¢")
    strip((130, 97, 54, 16), "STAMP TAX 1¢")
    strip((130, 122, 73, 18), "TAX STAMP  1¢")
    strip((129, 169, 36, 15), "3¢ DUE", "#ffc375")

    d.ellipse((9, 76, 108, 175), outline="#84d4e4", width=3)
    d.ellipse((14, 81, 103, 170), outline="#84d4e4", width=1)
    label(d, 59, 105, "NEWARK", 22, PAPER, True)
    d.rectangle((3, 117, 119, 140), fill=NAVY, outline="#84d4e4", width=2)
    label(d, 61, 129, "RETURNED", 20, PAPER, True)
    label(d, 59, 154, "07102", 18, PAPER, True)

    strip((3, 193, 222, 10), "RETURN POSTAGE")
    strip((3, 208, 120, 14), "PAYABLE BY SENDER.")
    strip((2, 229, 194, 15), "SENDER: NEWARK, N.J.")
    return im


def parcel_wrap():
    im = Image.new("RGBA", (128, 256), "#d89955")
    d = ImageDraw.Draw(im)
    d.rectangle((0, 26, 127, 41), fill="#ffe0a5")
    d.rectangle((18, 0, 31, 127), fill="#ffdfa3")
    d.line((0, 34, 127, 34), fill="#b28661", width=2)
    d.line((25, 0, 25, 128), fill="#b28661", width=2)
    d.rectangle((43, 51, 121, 110), fill=PAPER, outline=INK, width=2)
    label(d, 82, 68, "AIR MAIL", 24, NAVY, True)
    for i in range(51, 113, 4):
        d.line((i, 85, i, 102), fill=INK, width=1 + i % 3)
    d.rectangle((0, 128, 127, 255), fill=PAPER)
    label(d, 63, 151, "RECEIPT", 27, NAVY, True)
    for i, w in enumerate((86, 72, 100, 50)):
        d.rectangle((13, 170 + 8 * i, 13 + w, 172 + 8 * i), fill=NAVY)
    label(d, 63, 226, "DUE  1¢", 28, RED, True)
    return im


def paperwork():
    # The envelope fills the top of the page. The tape samples a separate strip below it.
    im = Image.new("RGBA", (128, 128), PAPER)
    d = ImageDraw.Draw(im)
    d.rectangle((1, 1, 126, 89), outline=NAVY, width=3)
    for x in range(4, 118, 18):
        d.line((x, 7, x + 9, 7), fill=RED, width=5)
        d.line((x, 84, x + 9, 84), fill=NAVY, width=5)
    d.line([(5, 14), (65, 60), (122, 14)], fill="#80644d", width=3)
    d.rectangle((91, 12, 118, 39), fill=RED)
    label(d, 105, 26, "1", 22, PAPER, True)
    d.rectangle((0, 92, 127, 127), fill="#cb142b")
    d.line((0, 96, 127, 96), fill="#ff8b78", width=3)
    d.line((0, 123, 127, 123), fill="#790d28", width=4)
    label(d, 63, 110, "REGISTERED", 18, PAPER, True)
    return im


if __name__ == "__main__":
    models()
    put(0, "decoded-000310-256x252-4bpp", newark_route())
    put(0, "decoded-017f70-256x248-4bpp", postal_code())
    put(1, "decoded-00002c-128x256-8bpp", parcel_wrap())
    sheet = paperwork()
    put(5, "decoded-00000c-128x128-8bpp", sheet)
    # This later debris page is larger. The GPU still addresses the same 128-pixel UVs.
    final = Image.new("RGBA", (256, 252))
    for x in (0, 128):
        for y in (0, 128):
            final.paste(sheet, (x, y))
    put(13, "decoded-000008-256x252-8bpp", final)
