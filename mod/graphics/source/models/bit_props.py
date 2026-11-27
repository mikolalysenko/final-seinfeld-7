"""Build the native green magic props from scratch: uv run python mod/graphics/source/models/bit_props.py."""

import math

from PIL import Image, ImageDraw

from fs7 import config
from fs7.battlemodel import Mesh, Poly
from cameo_kit import Soup, tube
from snap_kit import mesh_json

PROPS = config.MOD / "graphics" / "bits"
PATCHES = config.MOD / "graphics" / "patches"


def soda():
    # A tapered paper cup, a tight white snap-on lid and a striped bent straw.
    red, cream, teal = (214, 46, 51), (247, 241, 211), (27, 148, 145)
    parts = []
    for y0, y1, r0, r1, color in [
        (176, 108, 76, 86, red),
        (108, 69, 86, 92, cream),
        (69, -90, 92, 124, red),
        (-90, -105, 130, 130, cream),
        (-105, -123, 130, 109, cream),
    ]:
        parts.append(tube([(0, y0, 0), (0, y1, 0)], [r0, r1], color, sides=9))
    for a, b, color in [
        ((0, -124, 0), (0, -158, 0), teal),
        ((0, -158, 0), (0, -178, 0), cream),
        ((0, -178, 0), (48, -219, 0), teal),
    ]:
        parts.append(tube([a, b], [12, 12], color, sides=5))
    return Soup.join(parts)


def golf_ball():
    # Ten panels around the equator, with a continuous UV seam on the dimpled cover.
    mesh = Mesh([], [], (44, 0, 0, 0))
    n, bands, radius = 10, 5, 1010

    def corner(i, j):
        lat, lon = math.pi * j / bands, math.tau * i / n
        xyz = tuple(
            round(radius * f)
            for f in (
                math.sin(lat) * math.cos(lon),
                -math.cos(lat),
                math.sin(lat) * math.sin(lon),
            )
        )
        if xyz not in mesh.vertices:
            mesh.vertices.append(xyz)
        return mesh.vertices.index(xyz), (round(63 * i / n), round(63 * j / bands))

    for j in range(bands):
        for i in range(n):
            a, b, c, d = (
                corner(i, j),
                corner(i + 1, j),
                corner(i + 1, j + 1),
                corner(i, j + 1),
            )
            for tri in ((a, b, d), (b, c, d)):
                ids, uv = zip(*tri)
                if len(set(ids)) == 3:
                    mesh.polys.append(
                        Poly("tt", tuple(ids), uv=tuple(uv), clut=0x7808, extra=128)
                    )
    return mesh


def ball_cover():
    # Use cool shadowed dimples and dark ink under the orange impact glow.
    img = Image.new("P", (64, 64))
    for y in range(64):
        lat = math.pi * y / 63
        for x in range(64):
            lon = math.tau * x / 63
            light = 0.62 * math.sin(lat) * math.cos(lon - 0.7) + 0.64 * math.cos(lat)
            shade = round(5.8 - 3.4 * light)
            # Small depressed circles with a shadow on the near lip and a glint on the far lip.
            dx = (x + 2 * ((y // 7) % 2)) % 6 - 2.5
            dy = y % 7 - 3
            if dx * dx + dy * dy <= 4:
                shade += 6 if dy < 0 else -1
            img.putpixel((x, y), max(1, min(12, shade)))
    d = ImageDraw.Draw(img)
    for x in (3, 24, 45):
        d.line(
            [(x, 26), (x + 8, 26), (x + 5, 31), (x + 8, 33), (x + 7, 36), (x, 36)],
            fill=14,
            width=3,
        )
    palette = [
        (0, 0, 0),
        (255, 255, 251),
        (249, 250, 246),
        (237, 242, 243),
        (223, 232, 236),
        (206, 219, 227),
        (186, 202, 210),
        (160, 180, 191),
        (137, 160, 177),
        (110, 136, 157),
        (92, 115, 134),
        (78, 102, 119),
        (60, 82, 103),
        (45, 67, 82),
        (131, 31, 35),
        (19, 37, 51),
    ]
    img.putpalette([v for color in palette for v in color])
    img.save(PATCHES / "golf-dimples.png")


if __name__ == "__main__":
    (PROPS / "soda.mesh").write_bytes(bytes.fromhex(mesh_json(soda())["hex"]))
    (PROPS / "golf-ball.mesh").write_bytes(golf_ball().encode())
    ball_cover()
