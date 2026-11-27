"""FFVII's native opening presentation, with a Final Seinfeld title and cast.

Original developer lettering is read from the player's disc, tightly packed
with the added credits, and animated by the unmodified native interpreter.
No original game textures are distributed with the mod.
"""

from pathlib import Path
import hashlib
import struct

import numpy as np
from PIL import Image

from . import lzss
from .tim import Tim

SIZES = [(148, 256), (160, 256), (180, 256), (168, 256), (168, 230), (164, 256), (156, 230), (160, 242)]
PUBLISHER_SIZE = (232, 44)
PUBLISHER_UV = (12, 196)
LINE = 18
WIDTH = 144
# Original role/name sprite groups, including the groups spanning TIM 6/7.
DEVELOPERS = [[[(p, j), (p, j + 1)] for j in range(0, 8, 2)] for p in range(4)] + [
    [[(4, 0), (4, 1)], [(4, 2), (4, 3)], [(4, 4), (4, 5), (4, 6), (4, 7)]],
    [[(5, j), (5, j + 1)] for j in range(0, 8, 2)],
    [[(6, 0), (6, 1)], [(6, 2), (6, 3)], [(6, 4), (6, 5)], [(6, 6), (7, 0), (7, 1)]],
    [[(7, 2), (7, 3), (7, 4)], [(7, 5), (7, 6), (7, 7)]],
]
ENTRIES = []
for _page, _dev in enumerate(DEVELOPERS):
    ENTRIES.extend(("original", group) for group in _dev)
    ENTRIES.extend(("cast", [2 * _page + j]) for j in range(2))
ENTRIES.extend(("cast", [i]) for i in range(16, 19))


def credit_layout():
    """Pack whole role/name blocks into the eight existing VRAM allocations."""
    heights = [LINE * (len(refs) if kind == "original" else 2) for kind, refs in ENTRIES]
    used = [0] * 8
    groups = [0] * 8
    result = [None] * len(ENTRIES)
    for entry in sorted(range(len(ENTRIES)), key=lambda i: -heights[i]):
        h = heights[entry]
        choices = [
            p for p, (_, cap) in enumerate(SIZES) if used[p] + h <= cap and groups[p] < (7 if p == 6 else 8)
        ]
        if not choices:
            raise ValueError("opening credits exceed original VRAM/table capacity")
        p = min(choices, key=lambda p: SIZES[p][1] - used[p] - h)
        result[entry] = (p, groups[p], used[p], h)
        groups[p] += 1
        used[p] += h
    return result


def sections(data: bytes) -> tuple[int, ...]:
    if len(data) < 92 or struct.unpack_from("<I", data)[0] != 92:
        raise ValueError("OPENING.BIN: expected the USA 23-section archive")
    offsets = struct.unpack_from("<23I", data)
    if any(a >= b or a % 4 for a, b in zip(offsets, (*offsets[1:], len(data)))):
        raise ValueError("OPENING.BIN: invalid section offsets")
    return (*offsets, len(data))


def sprite_table(groups: list[list[tuple]]) -> bytes:
    n = len(groups)
    start = 4 + n * 12
    payload, offsets = bytearray(), []
    for group in groups:
        offsets.append(start + len(payload))
        payload += struct.pack("<I", len(group))
        for sprite in group:
            payload += struct.pack("<4B4H", *sprite)
    return (
        struct.pack("<HH", n, n)
        + struct.pack(f"<{n}I", *offsets)
        + b"".join(struct.pack("<4H", 0x800, i, 0, 0) for i in range(n))
        + payload
    )


def presenter(path: Path) -> bytes:
    """STARTUP/SCEAP.LZS is a headerless 640x480 little-endian BGR555 framebuffer inside LZSS."""
    with Image.open(path) as card:
        if card.size != (640, 480):
            raise ValueError("startup presenter needs a 640x480 card")
        rgb = np.asarray(card.convert("RGB"), dtype=np.uint16) >> 3
    words = rgb[:, :, 0] | (rgb[:, :, 1] << 5) | (rgb[:, :, 2] << 10)
    return lzss.compress(words.astype("<u2").tobytes())


def patch(data: bytes, folder: Path) -> bytes:
    background = Image.open(folder / "credits-background.png").convert("RGB")
    title = Image.open(folder / "title-card.png").convert("RGB")
    publisher = Image.open(folder / "publisher.png").convert("RGBA")
    if background.size != (320, 240) or title.size != (320, 240) or publisher.size != PUBLISHER_SIZE:
        raise ValueError("opening art needs a 320x240 title card and 232x44 publisher")
    cast = Image.open(folder / "cast-credits.png").convert("RGBA")
    if cast.size != (WIDTH, 19 * 2 * LINE):
        raise ValueError("opening cast needs nineteen two-line credits")
    offsets = sections(data)
    # The marker occupies unused sprite-table padding, never executable data.
    stamp = (
        b"FS36"
        + hashlib.sha256(b"".join(im.tobytes() for im in (background, title, publisher, cast))).digest()
    )
    if data[-36:-32] == b"FS36":
        if data[-36:] == stamp:
            return data
        raise ValueError("OPENING.BIN: rebuild changed art from an original disc")
    tims = [Tim.parse(lzss.decompress(data[offsets[i] : offsets[i + 1]])) for i in range(8)]
    originals = [t.to_image().convert("RGBA") for t in tims]
    atlases = [Image.new("RGBA", size) for size in SIZES]
    tables = [[] for _ in range(8)]
    for (kind, refs), (p, group, y, h) in zip(ENTRIES, credit_layout()):
        block = Image.new("RGBA", (WIDTH, h))
        if kind == "original":
            for row, (page, g) in enumerate(refs):
                table = data[offsets[8 + page] : offsets[9 + page]]
                off = struct.unpack_from("<I", table, 4 + g * 4)[0] + 4
                _, _, u, v, w, th, _, _ = struct.unpack_from("<4B4H", table, off)
                line = originals[page].crop((u, v, u + w, v + th))
                box = line.getbbox()
                if box:
                    line = line.crop(box)
                    scale = min((LINE - 1) / line.height, WIDTH / line.width)
                    line = line.resize(
                        (max(1, round(line.width * scale)), max(1, round(line.height * scale))),
                        Image.Resampling.LANCZOS,
                    )
                    block.alpha_composite(line, (0, row * LINE))
        else:
            start = refs[0] * LINE * 2
            block = cast.crop((0, start, WIDTH, start + h))
        atlases[p].alpha_composite(block, (0, y))
        native = data[offsets[8 + p] : offsets[9 + p]]
        first = struct.unpack_from("<I", native, 4)[0]
        page, clut = struct.unpack_from("<HH", native, first + 12)
        while len(tables[p]) <= group:
            tables[p].append(None)
        tables[p][group] = [(0, 0, 0, y, WIDTH, h, page, clut)]
    out = bytearray(data)
    for i in (*range(8), 17, 21):
        a, b = offsets[i : i + 2]
        tim = Tim.parse(lzss.decompress(data[a:b]))
        if i < 8:
            image = atlases[i]
        elif i == 17:
            # Keep Square's actual smoky backdrop and palette. The generated
            # edit contributes only the changed word; no original art is shipped.
            image = tim.to_image()
            box = (170, 105, 250, 133)
            word = background.crop(box).quantize(palette=image, dither=Image.Dither.FLOYDSTEINBERG)
            image.paste(word, box[:2])
        else:
            image = Image.new("RGBA", (256, 240), "black")
            image.paste(title.resize((256, 192), Image.Resampling.LANCZOS), (0, 0))
            # The console reads RGB indices. Flatten antialiased ink before
            # quantization or every low-alpha white edge becomes fully lit.
            image.alpha_composite(publisher, PUBLISHER_UV)
        if i < 8:
            # Native credits are grayscale over transparent black. Bake partial
            # alpha into intensity before indexing, avoiding invisible RGB noise.
            image = Image.alpha_composite(Image.new("RGBA", image.size, "black"), image).convert("L")
            image = image.point(lambda v: min(255, round(v / 85) * 85))
            indexed = image.quantize(colors=4)
            indexed.info["transparency"] = bytes(0 if v == 0 else 255 for v in indexed.getpalette()[::3])
        elif i == 17:
            indexed = image
        else:
            # Both the outlined title and the larger publisher share 19,088 compressed bytes.
            indexed = image.convert("RGB").quantize(colors=56, method=Image.Quantize.MEDIANCUT)
        raw = bytearray(tim.import_image(indexed))
        for o in range(tim.clut_off, tim.clut_off + 2 * tim.clut_w, 2):
            colour = struct.unpack_from("<H", raw, o)[0]
            if colour:
                # Native A001/C001 objects add/subtract these STP texels. Without
                # STP a faded credit becomes opaque black instead of disappearing.
                struct.pack_into("<H", raw, o, colour | 0x8000)
        packed = lzss.compress(bytes(raw))
        if len(packed) > b - a:
            raise ValueError(f"opening section {i}: {len(packed)} bytes exceeds {b-a}; simplify art")
        out[a:b] = packed.ljust(b - a, b"\0")
    for p, groups in enumerate(tables):
        a, b = offsets[8 + p : 10 + p]
        table = sprite_table(groups)
        if len(table) > b - a:
            raise ValueError("opening credit table exceeds its original allocation")
        out[a:b] = table.ljust(b - a, b"\0")
    a, b = offsets[22:24]
    table = sprite_table([[(0, 0, *PUBLISHER_UV, *PUBLISHER_SIZE, 0x98, 0x7F00)], [(0, 0, 0, 0, 256, 192, 0x98, 0x7F00)]])
    out[a:b] = table.ljust(b - a - 36, b"\0") + stamp
    return bytes(out)


def patch_script(data: bytes) -> bytes:
    """Native moving white/shadow credits, fades, original startup and Prelude."""
    start, end = 0x3934, 0x5048
    original = data[start:end]
    words = []

    def emit(*args):
        words.extend(x & 0xFFFF for x in args)

    def show(obj, table, group, x, y, flags=0xA001, colour=128):
        emit(21, obj, flags, table, group, x, y, 0, colour, colour, colour)

    def fade(obj, value):
        emit(15, obj, 32, value)

    for p in (*range(8), 17, 18):
        emit(5, p)
    loop = len(words)
    show(29, 19, 0, 0, 0, colour=0)
    show(30, 20, 0, 255, 0, colour=0)
    fade(29, 128)
    fade(30, 128)
    emit(10, 30)
    for i, (p, group, _, _) in enumerate(credit_layout()):
        obj = (i % 2) * 2
        x, y = ((160, 16), (16, 160), (16, 16), (160, 160))[i % 4]
        # Native 2/4-pixel steps, with a two-second arrival for whole blocks.
        dx, dy = ((120, 0), (0, 120), (-120, 0), (0, -120))[i % 4]
        show(obj, 8 + p, group, x + dx, y + dy)
        show(obj + 1, 8 + p, group, x - 2 * dx + 1, y - 2 * dy + 1, flags=0xC001, colour=64)
        emit(23, obj, x, y, 0, 0x2000, 23, obj + 1, x + 1, y + 1, 0, 0x4000)
        if i:
            emit(10, 40)
            fade(2 - obj, 0)
            fade(3 - obj, 0)
            emit(10, 80)
        else:
            emit(10, 120)
    fade(obj, 0)
    fade(obj + 1, 0)
    emit(10, 40)
    for obj in range(4):
        emit(22, obj)
    fade(29, 0)
    fade(30, 0)
    emit(10, 32)
    show(0, 22, 1, 32, 24, colour=0)
    fade(0, 128)
    emit(10, 300)
    fade(0, 0)
    emit(10, 32, 22, 0)
    emit(14, len(words) - loop)
    intro = bytearray(original[:108])
    # SHOW object 0 from table 22, group 0. Center its new rectangle on the
    # 320x240 screen; keep the original fade, hold and Prelude cues.
    struct.pack_into("<2H", intro, 28 * 2, (320 - PUBLISHER_SIZE[0]) // 2, (240 - PUBLISHER_SIZE[1]) // 2)
    script = intro + struct.pack(f"<{len(words)}H", *words)
    if len(script) > end - start:
        raise ValueError("opening credits script exceeds its original slot")
    padded = script + original[len(script) :]
    if (
        original != padded
        and hashlib.sha256(original).hexdigest()
        != "9c8b788ed2067ca113b708416e47930ec5a4b34782234e0c6463bc290ecc09ae"
    ):
        raise ValueError("ENDING.X: opening script is not the expected USA script")
    return data[:start] + padded + data[end:]
