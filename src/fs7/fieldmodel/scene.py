"""What one exported model is made of: bones, parts and animations (from the
BCX for party members, plus the map's extra animations), its face textures
from FIELD.TDB and its VRAM textures from the BSX.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .. import lzss
from ..tim import to_rgba
from .psx import KINDS, PARTY_FILES, Animation, Model, ModelFile

NORMALS = 240          # entries in the field engine's normal table
TDB_SIZE = 32          # FIELD.TDB images are 32x32, 4bpp, one 16-colour palette per face
NO_FACE = 0x21         # face ids from here on have no TDB textures


def normal_table(field_bin: bytes) -> np.ndarray:
    """The field engine's 240 unit normals (s16 x, y, z, 0 at 4096 = 1) from
    the decompressed FIELD/FIELD.BIN (0x3F520 on disc 1). The fourth byte of
    every polygon corner colour indexes it; the stored direction is the
    outward normal in the bone's frame."""
    b = field_bin
    n = (len(b) // 8) * 8
    a = np.frombuffer(b[:n], dtype="<i2").reshape(-1, 4)
    length = np.sqrt((a[:, :3].astype(np.float64) ** 2).sum(1))
    ok = (np.abs(length - 4096) < 82) & (a[:, 3] == 0)
    run = 0
    for i, v in enumerate(ok):
        run = run + 1 if v else 0
        if run == NORMALS and (i + 1 >= len(ok) or not ok[i + 1]):
            t = a[i - NORMALS + 1:i + 1, :3].astype(np.float64)
            return t / np.linalg.norm(t, axis=1)[:, None]
    raise ValueError("normal table not found in FIELD.BIN")


@dataclass
class Tdb:
    """FIELD/FIELD.TDB: eye and mouth images for the field models' faces."""
    raw: bytes

    @classmethod
    def from_file(cls, blob: bytes) -> "Tdb":
        return cls(lzss.decompress(blob))

    @property
    def header(self) -> tuple[int, int, int, int, int]:
        return struct.unpack_from("<IHHII", self.raw, 0)   # size, images, palettes, image offset, palette offset

    def images_for(self, face: int) -> tuple[int, int] | None:
        """(eye image, mouth image) for a face id: faces 0-9 have 8 images each
        (eye, 2 closing, 2 opening, mouth closed, mouth open, blank), later
        faces 2 (eye, mouth)."""
        if face >= NO_FACE:
            return None
        if face <= 9:
            return face * 8, face * 8 + 5
        return 80 + (face - 10) * 2, 80 + (face - 10) * 2 + 1

    def palette_for(self, face: int) -> int:
        return min(face, self.header[2] - 1)

    def image(self, index: int, palette: int) -> Image.Image:
        _, _, _, io, po = self.header
        pal = [to_rgba(struct.unpack_from("<H", self.raw, po + 32 * palette + 2 * k)[0]) for k in range(16)]
        px = []
        for byte in self.raw[io + 512 * index:io + 512 * (index + 1)]:
            px += (pal[byte & 15], pal[byte >> 4])
        img = Image.new("RGBA", (TDB_SIZE, TDB_SIZE))
        img.putdata(px)
        return img


def flag_fields(flag: int) -> dict:
    """A part's texture setting: type (0 eye, 1 mouth: FIELD.TDB; 2: the BSX's
    VRAM uploads), bpp (0 = 4, 1 = 8), texture page and CLUT positions in VRAM."""
    return {"type": flag & 0x3F, "bpp": 8 if (flag >> 6) & 3 else 4,
            "page": (((flag >> 8) & 0xF) * 64, ((flag >> 12) & 1) * 256),
            "clut": (((flag >> 16) & 0x3F) * 16, (flag >> 22) & 0x1FF)}


FACE_FLAG = 0x78141C00


def is_face_flag(flag: int) -> bool:
    """FIELD.TDB page/palette binding, not merely a type-0/1 packet.

    BLACKBGB's motorcycle head has type 0 but samples a different VRAM atlas.
    The packet type controls actor offsets; it does not choose the image page.
    """
    return flag in (FACE_FLAG, FACE_FLAG | 1)


@dataclass
class TexMap:
    """How one texture setting maps to an image: texcoord (u, v) -> pixel
    (u - ox, v - oy) of `image` (w x h); `wrap` for the 32-px TDB slots."""
    name: str
    image: Image.Image | None
    ox: int = 0
    oy: int = 0
    wrap: int = 0        # 32 for TDB eyes/mouths: u, v are taken modulo 32
    rect: tuple[int, int, int, int] | None = None   # VRAM upload (x, y, w, h) the image came from

    def to_uv(self, u: int, v: int) -> tuple[float, float]:
        if self.image is None:
            return 0.0, 0.0
        w, h = self.image.size
        if self.wrap:
            u, v = u % self.wrap, v % self.wrap
        return (u - self.ox) / w, (v - self.oy) / h


class Vram:
    """The BSX's VRAM uploads, to cut textures out of."""

    def __init__(self, textures):
        self.mem = np.zeros((512, 1024), dtype=np.uint16)
        self.rects = []
        for t in textures:
            data = np.frombuffer(t.data, dtype="<u2").reshape(t.h, t.w)
            self.mem[t.y:t.y + t.h, t.x:t.x + t.w] = data
            self.rects.append((t.x, t.y, t.w, t.h))

    def texmap(self, flag: int, texcoords: list[tuple[int, int]]) -> TexMap:
        f = flag_fields(flag)
        px, py = f["page"]
        per = 4 if f["bpp"] == 4 else 2            # pixels per 16-bit VRAM word
        name = f"vram {px},{py} clut {f['clut'][0]},{f['clut'][1]} {f['bpp']}bpp"
        if not texcoords:
            return TexMap(name, None)
        u0 = min(u for u, _ in texcoords)
        v0 = min(v for _, v in texcoords)
        rect = None
        for x, y, w, h in self.rects:
            if h > 1 and x <= px + u0 // per < x + w and y <= py + v0 < y + h:
                rect = (x, y, w, h)
                break
        if rect is None:
            return TexMap(name, None)
        x, y, w, h = rect
        cx, cy = f["clut"]
        words = self.mem[y:y + h, x:x + w]
        if per == 4:
            idx = np.stack([(words >> s) & 0xF for s in (0, 4, 8, 12)], axis=-1).reshape(h, w * 4)
            ncol = 16
        else:
            idx = np.stack([words & 0xFF, words >> 8], axis=-1).reshape(h, w * 2)
            ncol = 256
        clut = [int(c) for c in self.mem[cy, cx:cx + ncol]]
        pal = np.array([to_rgba(c) for c in clut] + [(0, 0, 0, 0)] * (256 - len(clut)), dtype=np.uint8)
        img = Image.fromarray(pal[idx.astype(np.intp)], "RGBA")
        return TexMap(name, img, (x - px) * per, y - py, 0, rect)


@dataclass
class View:
    """One model as the exporter sees it."""
    name: str                       # CLOUD, MD1STIN-03
    source: str                     # FIELD/CLOUD.BCX, FIELD/MD1STIN.BSX
    index: int                      # model index in the BSX (0 for a BCX)
    file: ModelFile                 # the file the bones and parts live in
    model: Model                    # ... and the model in it
    animations: list[Animation]
    anim_names: list[str]
    face: int | None
    texmaps: dict[int, TexMap] = field(default_factory=dict)   # flag -> texture
    character: int = 0
    map_light: dict | None = None   # the BSX instance supplies light for party BCX geometry

    @property
    def bones(self):
        return self.model.bones

    def parts(self):
        """(part index, Part, Mesh) for every part."""
        for i, p in enumerate(self.model.parts):
            yield i, p, self.file.meshes[p.mesh]

    def rest_pose(self):
        """The pose glTF's joints and inverse bind matrices use: frame 0 of the
        first animation (the standing pose for people)."""
        return self.animations[0].pose(0) if self.animations else [((0, 0, 0), (0, 0, 0))] * len(self.bones)


class Library:
    """Field model files read from a disc (base or built)."""

    def __init__(self, disc, overrides: dict[str, bytes] | None = None):
        self.disc = disc
        self.overrides = overrides or {}     # FIELD/X -> decompressed bytes to use instead of the disc's
        self._cache: dict[str, object] = {}

    def _get(self, key, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def model_file(self, name: str) -> ModelFile:
        path = name if "/" in name else f"FIELD/{name}"
        if path in self.overrides:
            return self._get(path, lambda: ModelFile.parse(self.overrides[path]))
        return self._get(path, lambda: ModelFile.from_file(self.disc.read(path)))

    @property
    def tdb(self) -> Tdb:
        if "FIELD/FIELD.TDB" in self.overrides:
            return self._get("tdb", lambda: Tdb(self.overrides["FIELD/FIELD.TDB"]))
        return self._get("tdb", lambda: Tdb.from_file(self.disc.read("FIELD/FIELD.TDB")))

    @property
    def normals(self) -> np.ndarray:
        return self._get("normals", lambda: normal_table(bytes(self.disc.field_module())))

    def face_texmap(self, face: int, flag: int) -> TexMap:
        kind = flag & 0x3F
        name = ("eye", "mouth")[kind]
        pair = self.tdb.images_for(face)
        if pair is None:
            return TexMap(name, None)
        image = self.tdb.image(pair[kind], self.tdb.palette_for(face))
        return TexMap(name, image, wrap=TDB_SIZE)

    def face_texmaps(self, view: View) -> None:
        if view.face is None:
            return
        for _, _, mesh in view.parts():
            for flag in mesh.flags:
                if is_face_flag(flag) and flag not in view.texmaps:
                    view.texmaps[flag] = self.face_texmap(view.face, flag)

    def party(self, name: str) -> View:
        """A BCX on its own: CLOUD, TIFA, … (face textures of the usual face id)."""
        name = name.upper()
        character = {v: k for k, v in PARTY_FILES.items()}[name]
        mf = self.model_file(f"{name}.BCX")
        m = mf.models[0]
        anims = [mf.animations[a] for a in m.animations]
        v = View(name, f"FIELD/{name}.BCX", 0, mf, m, anims, [f"{name.lower()}-{i}" for i in range(len(anims))],
                 character - 1, character=character)
        self.face_texmaps(v)
        return v

    def map_views(self, field: str) -> list[View]:
        """Every model of FIELD/<field>.BSX; party members get their BCX's
        bones, parts and animations followed by the map's own."""
        field = field.upper()
        mf = self.model_file(f"{field}.BSX")
        vram = Vram(mf.textures)
        out = []
        for i, m in enumerate(mf.models):
            own = [mf.animations[a] for a in m.animations]
            names = [f"{field.lower()}-{i:02d}-{k}" for k in range(len(own))]
            if m.character in PARTY_FILES:
                base = self.model_file(f"{PARTY_FILES[m.character]}.BCX")
                bm = base.models[0]
                base_anims = [base.animations[a] for a in bm.animations]
                names = [f"{PARTY_FILES[m.character].lower()}-{k}" for k in range(len(base_anims))] + \
                    [f"{field.lower()}-{i:02d}-{k + len(base_anims)}" for k in range(len(own))]
                v = View(f"{field}-{i:02d}", f"FIELD/{field}.BSX", i, base, bm, base_anims + own, names,
                         m.face, character=m.character, map_light=m.light)
            else:
                v = View(f"{field}-{i:02d}", f"FIELD/{field}.BSX", i, mf, m, own, names, m.face,
                         character=m.character)
            self.face_texmaps(v)
            for _, _, mesh in v.parts():
                for flag in mesh.flags:
                    if not is_face_flag(flag) and flag not in v.texmaps:
                        uses = [mesh.texcoords[t] for p in mesh.polys if KINDS[p.kind].textured
                                and mesh.flags[p.control & 0xF] == flag for t in p.uv]
                        v.texmaps[flag] = vram.texmap(flag, uses)
            out.append(v)
        return out


def field_module(disc) -> bytes:
    return bytes(disc.field_module()) if hasattr(disc, "field_module") else \
        zlib.decompressobj(31).decompress(disc.read("FIELD/FIELD.BIN")[8:])
