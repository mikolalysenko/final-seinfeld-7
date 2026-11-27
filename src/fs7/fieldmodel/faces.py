"""mod/models/field/faces/: the eyes and mouths the field engine draws (T217).

A field model's eyes and mouth are not in its mesh. The model carries `eye`
and `mouth` polygons, and the engine textures them each frame from
FIELD/FIELD.TDB: 32x32 images, 4 bits per pixel, one 16-colour palette per
face id (colour 0 is see-through, so the skin under the polygon shows). Faces
0-9 (the party and Sephiroth's unused bank) have 8 images each, which the
engine picks by state through two tables in FIELD.BIN:

    eye    0 open   1 closed   2 closed, smiling   3 wide   4 half closed
    mouth  5 closed 6 open     (7 is blank)

and it blinks them. Later faces have 2 images (eye, mouth) and never blink.

A face sheet replaces all of a face's images and its palette, where a glTF's
own `eye`/`mouth` texture can only repaint image 0 and 5 in FF7's colours:

    mod/models/field/faces/faces.toml

        [jerry]
        face = 0                 # FIELD.TDB face id (`fs7 model ls CLOUD`)
        sheet = "jerry.png"      # frames side by side: 256x32 (faces 0-9) or 64x32
        mouth = true             # show the closed mouth all the time

At most 15 colours plus see-through (alpha under 128); more are reduced.
Draw the sheet as it should look: the build stores its colours at 75%
(`LIGHT`), because the engine lights face polygons like the rest of the model
and a texel comes out brighter than stored (FF7 keeps its own eye whites at
184, 176, 144; a sheet stored as drawn turns brown mouths red in the game).

`mouth = true`: FF7 shows no mouth until a script opens it (mouth state 0 is a
blank image in FIELD.BIN's table), so its field models have no lips at rest.
The build points state 0 of that face at its closed mouth, one byte in the
field module, and a model with a `mouth` polygon then always has one.

A face id is not a model: every model with that id shows the sheet (the
party member's costume and flashback models, and `cast.OTHER_FACE_USERS`).
"""

from __future__ import annotations

import struct
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..disc import FIELD_MODULE
from ..tim import from_rgba
from .scene import NO_FACE, TDB_SIZE, Tdb

TDB = "FIELD/FIELD.TDB"
CONFIG = "faces.toml"
FRAMES = ("open", "closed", "smile", "wide", "half", "mouth", "mouth-open", "blank")   # faces 0-9
SHORT = ("open", "mouth")                                                                # later faces
EYE_FRAMES = 5
BLINKING = 10                     # faces below this have 8 images
MOUTH_TABLE = 0x3FD94             # in the decoded field module: 3 bytes per face (rest, closed, open)
BLANK = 0x7E                      # the image number both tables use for "nothing"
COLOURS = 15
LIGHT = 0.75                      # stored colour / drawn colour (the engine's lighting brightens face texels)


def folder(mod: Path) -> Path:
    return mod / "models" / "field" / "faces"


@dataclass(frozen=True)
class Face:
    name: str
    face: int
    sheet: Path
    mouth: bool = False

    @property
    def frames(self) -> int:
        return len(FRAMES) if self.face < BLINKING else len(SHORT)

    @property
    def first(self) -> int:
        """The face's first image in FIELD.TDB."""
        return self.face * 8 if self.face < BLINKING else 80 + (self.face - BLINKING) * 2

    @property
    def closed_mouth(self) -> int:
        return self.first + (5 if self.face < BLINKING else 1)

    def image(self) -> Image.Image:
        img = Image.open(self.sheet).convert("RGBA")
        want = (self.frames * TDB_SIZE, TDB_SIZE)
        if img.size != want:
            raise ValueError(f"{self.sheet.name}: {img.size[0]}x{img.size[1]}, face {self.face} needs "
                             f"{want[0]}x{want[1]} ({self.frames} frames of {TDB_SIZE}x{TDB_SIZE})")
        return img


def load(mod: Path) -> tuple[list[Face], list[str]]:
    """The face sheets of `mod` and what is wrong with them."""
    root = folder(mod)
    cfg = root / CONFIG
    if not cfg.exists():
        return [], []
    faces: list[Face] = []
    problems: list[str] = []
    where = f"mod/models/field/faces/{CONFIG}"
    try:
        doc = tomllib.loads(cfg.read_text())
    except tomllib.TOMLDecodeError as e:
        return [], [f"{where}: {e}"]
    seen: dict[int, str] = {}
    for name, spec in doc.items():
        face = spec.get("face") if isinstance(spec, dict) else None
        if type(face) is not int or not 0 <= face < NO_FACE:
            problems.append(f"{where}: [{name}] face must be a FIELD.TDB face id, 0 to {NO_FACE - 1}")
            continue
        if face in seen:
            problems.append(f"{where}: [{name}] and [{seen[face]}] are both face {face}; keep one")
            continue
        seen[face] = name
        extra = sorted(set(spec) - {"face", "sheet", "mouth"})
        if extra:
            problems.append(f"{where}: [{name}] unknown key {', '.join(extra)}")
        f = Face(name, face, root / str(spec.get("sheet", f"{name}.png")), bool(spec.get("mouth", False)))
        if not f.sheet.exists():
            problems.append(f"{where}: [{name}] sheet {f.sheet.name} is not in mod/models/field/faces")
            continue
        try:
            reduce(f.image())
        except ValueError as e:
            problems.append(f"mod/models/field/faces/{e}")
            continue
        faces.append(f)
    return faces, problems


def reduce(img: Image.Image) -> tuple[list[int], np.ndarray]:
    """A sheet as a 16-colour PS1 palette (entry 0 see-through) and palette numbers per pixel."""
    a = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    clear = a[..., 3] < 128
    rgb = a[..., :3] >> 3
    keys = (rgb[..., 0].astype(np.int32) | rgb[..., 1].astype(np.int32) << 5 | rgb[..., 2].astype(np.int32) << 10)
    used = np.unique(keys[~clear])
    if len(used) > COLOURS:
        # too many colours: PIL's median cut on the opaque pixels only
        flat = Image.fromarray(a[..., :3][~clear].reshape(1, -1, 3), "RGB")
        q = flat.quantize(COLOURS, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        pal = np.asarray(q.getpalette()[:COLOURS * 3], dtype=np.int32).reshape(-1, 3)
        idx = np.zeros(a.shape[:2], dtype=np.int32)
        idx[~clear] = np.asarray(q, dtype=np.int32).reshape(-1) + 1
    else:
        pal = np.array([[(k & 31) << 3 | (k & 31) >> 2, (k >> 5 & 31) << 3 | (k >> 5 & 31) >> 2,
                         (k >> 10 & 31) << 3 | (k >> 10 & 31) >> 2] for k in used], dtype=np.int32).reshape(-1, 3)
        idx = np.zeros(a.shape[:2], dtype=np.int32)
        idx[~clear] = np.searchsorted(used, keys[~clear]) + 1
    words = [0] + [from_rgba(int(r), int(g), int(b)) for r, g, b in pal]
    return words + [0] * (16 - len(words)), idx


def stored(word: int) -> int:
    """A sheet colour as FIELD.TDB keeps it: darker by LIGHT (see-through stays see-through)."""
    if word == 0:
        return 0
    r, g, b = (int(round((word >> s & 31) * LIGHT)) for s in (0, 5, 10))
    return (r | g << 5 | b << 10) or 0x8000


def write(raw: bytes, faces: list[Face]) -> bytes:
    """FIELD.TDB (decompressed) with the sheets' images and palettes."""
    out = bytearray(raw)
    tdb = Tdb(bytes(raw))
    _, n_images, n_palettes, io, po = tdb.header
    for f in faces:
        pal = tdb.palette_for(f.face)
        if f.first + f.frames > n_images or pal != f.face or pal >= n_palettes:
            raise ValueError(f"face {f.face} ({f.name}) has no images or palette of its own in FIELD.TDB")
        words, idx = reduce(f.image())
        words = [stored(w) for w in words]
        struct.pack_into("<16H", out, po + 32 * pal, *words)
        for k in range(f.frames):
            px = idx[:, k * TDB_SIZE:(k + 1) * TDB_SIZE].reshape(-1)
            out[io + 512 * (f.first + k):io + 512 * (f.first + k + 1)] = bytes(
                int(px[i]) | int(px[i + 1]) << 4 for i in range(0, TDB_SIZE * TDB_SIZE, 2))
    return bytes(out)


def mouth_patches(module: bytes, faces: list[Face]) -> list[tuple[int, bytes, str]]:
    """(offset, bytes, note) for the field module: the rest state of each `mouth = true`
    face shows its closed mouth. Refuses a module whose table is not FF7's."""
    out = []
    for f in faces:
        if not f.mouth:
            continue
        at = MOUTH_TABLE + 3 * f.face
        row = bytes(module[at:at + 3])
        if row[1] != f.closed_mouth or row[0] not in (BLANK, f.closed_mouth):
            raise ValueError(f"FIELD.BIN mouth table, face {f.face}: {row.hex(' ')} at 0x{at:x}, expected "
                             f"{BLANK:02x} {f.closed_mouth:02x} ..: not the disc this offset was read from")
        out.append((at, bytes([f.closed_mouth]), "field mouths at rest"))
    return out


def apply(disc, mod: Path, files: dict[str, bytes] | None = None, log=print) -> list[Face]:
    """The sheets into `files` (FIELD.TDB, decompressed: the model import's copy if it
    made one, else the disc's) and the mouth table into the disc's field module."""
    from .. import lzss
    faces, problems = load(mod)
    if problems:
        raise ValueError("; ".join(problems))
    if not faces:
        return []
    files = files if files is not None else {}
    raw = files.get(TDB) or lzss.decompress(disc.read(TDB))
    files[TDB] = write(raw, faces)
    for at, data, note in mouth_patches(bytes(disc.field_module()), faces):
        disc.patch_module(FIELD_MODULE, at, data, note)
    shown = ", ".join(f"{f.name} (face {f.face}{', mouth' if f.mouth else ''})" for f in faces)
    log(f"faces: {len(faces)} sheet(s) into FIELD.TDB: {shown}")
    return faces


def validate(mod: Path, disc=None) -> list[str]:
    faces, problems = load(mod)
    if problems or not faces or disc is None:
        return problems
    from .. import lzss
    try:
        write(lzss.decompress(disc.read(TDB)), faces)
        mouth_patches(bytes(disc.field_module()), faces)
    except ValueError as e:
        problems.append(f"mod/models/field/faces: {e}")
    return problems


def preview(faces: list[Face], scale: int = 4) -> Image.Image:
    """The sheets as the game will show them (after colour reduction), on a skin tone."""
    from ..tim import to_rgba
    rows = []
    for f in faces:
        words, idx = reduce(f.image())
        pal = np.array([to_rgba(w) for w in words], dtype=np.uint8)
        rgba = pal[idx]
        row = Image.new("RGBA", (rgba.shape[1], TDB_SIZE), (226, 176, 140, 255))
        row.alpha_composite(Image.fromarray(rgba, "RGBA"))
        rows.append(row.resize((row.width * scale, row.height * scale), Image.NEAREST))
    if not rows:
        return Image.new("RGBA", (TDB_SIZE, TDB_SIZE))
    out = Image.new("RGBA", (max(r.width for r in rows), sum(r.height + 2 for r in rows)), (30, 30, 40, 255))
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height + 2
    return out
