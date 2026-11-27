"""Summons ("Cameos" in the mod): the data map and mod/summons/*.toml.

docs/SUMMONS.md has the verified details. In short:

* Summon n (0-15, Choco/Mog ... Knights of the Round) is KERNEL attack
  56 + n (section 1, 28-byte records, see attack.py) and materia 0x4A + n.
  Choco/Mog's Fat-Chocobo is attack 96, Odin's Gunge Lance attack 97.
* The record's effect id (+0x0D) picks what plays. BATTLE.X (gzip after an
  8-byte header) maps summon effect ids 0-17 to MAGIC/ file numbers (u16
  table at decoded offset 0x4F6D8), which index the (LBA, allocated bytes)
  table of all 318 MAGIC/ files at 0x4EBB8. Giving a Cameo another summon's
  effect id makes it play that summon's whole effect.
* The first file is an overlay loaded at 0x801B0000: 16 function pointers,
  code, an effect texture sheet, effect data, and the creature as a battle
  model container (battlemodel.py) at a fixed address the code points at.
  Companion .LZS files (more textures, the KOTR knights) are loaded by the
  overlay into its texture buffer once the sheet is in VRAM.
* Some effect colours are constants in the overlay's data, read live while
  the effect plays: KOTR's backdrops are KNIGHT1.LZS's grey sheet tinted by
  the modulation RGB of eight 52-byte records in KNIGHTS.BIN (KOTR_BACKDROPS).

mod/summons/<cameo>.toml (every table optional):

    summon = "kujata"              # FF7 name, Cameo name, or 0-15

    [stats]                        # its attack record: attack.FIELDS names, plus `hits`
    mp = 99
    power = 120
    elements = ["fire", "ice", "bolt"]
    hits = 3                       # additional_effect 0 (repeat), additional_modifier 3

    [alternate]                    # same fields: Fat-Chocobo (Choco/Mog), Gunge Lance (Odin)

    [effect]
    play = "shiva"                 # play another summon's effect (name or effect id 0-17)

    [[effect.colours]]             # a colour constant in the summon's effect overlay (T146)
    at = 0x801ECFE0                # its RAM address (the overlay loads at 0x801B0000)
    tint = "#3a6a2a"               # this hue at FF7's brightness there (or a list: their mean)
    # rgb = "#2a4a20"              # or exactly this colour
    # was = "#004080"              # FF7's colour there; needed where EFFECT_COLOURS has none

    [model]
    hide = true                    # drop the creature's geometry; the effects still play
    gltf = "sacamano/KUJATA.gltf"  # or replace it (export with `fs7 summons export`)

    [textures]                     # TIMs in MAGIC/, by their unpacked name (docs/TEXTURES.md)
    transparent = ["KUJATA1.LZS/decoded-01002c-128x128-4bpp.png"]

    [textures.replace]             # PNG paths are relative to mod/summons/
    "KUJATA.BIN/0089e0-1024x256-4bpp-pal3.png" = "sacamano/sparks.png"

    [[textures.recolour]]          # re-tint a TIM's palette rows along a ramp (texels unchanged)
    tim = "IFLEET.BIN/003cf0-1024x256-4bpp-pal0.png"   # any of its unpacked names
    rows = [0, 1]                  # palette rows (leave out: all)
    ramp = ["#000000", "#c05010", "#fff0c0"]   # dark -> bright; luminance picks the point
    mix = 1.0                      # 0 = FF7's colours, 1 = the ramp's

    [[textures.paste]]             # an indexed PNG's indices over a rectangle of a paletted TIM (T250)
    tim = "KNIGHT1.LZS/decoded-000000-1024x254-4bpp.png"
    at = [256, 0]                  # the rectangle's top left, in texels
    image = "reality-tour/tunnel-wall.png"

    [[effect.backdrops]]           # Knights of the Round: a backdrop record's motion (T250)
    record = 0                     # 0-7 (KOTR_BACKDROPS)
    turn = [0, 0, 0]               # the tube's orientation (4096 = a full turn)
    spin = [0, 0, 0]               # added to it every tick
    scale = [2048, 2048, 2048]
    scroll = 60                    # how fast its tile runs along it
    tile = 0                       # which tile of the sheet it draws (0: x 256, 1: x 384)
    # fade = [84, 32, 27]          # in, hold, out (ticks)
"""

from __future__ import annotations

import re
import struct
import tomllib
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from . import attack, lzss, textures
from .tim import Tim

ATTACK_BASE = 56              # KERNEL section 1 record of summon 0
MATERIA_BASE = 0x4A           # materia id of summon 0
KERNEL_ATTACKS = 1
FAT_CHOCOBO, GUNGE_LANCE = 96, 97
OVERLAY = 0x801B0000          # where the main file of every summon effect is loaded
OVERLAY_MAX = 0x50000         # the biggest overlay, VAHAMUT0.BIN, ends at 0x801FD800
BATTLE_X = "BATTLE/BATTLE.X"
MAGIC_TABLE = 0x4EBB8         # BATTLE.X (decoded): 318 x (u32 LBA, u32 sectors * 2048), every MAGIC/ file
MAGIC_FILES = 318
EFFECT_TABLE = 0x4F6D8        # BATTLE.X (decoded): u16 MAGIC/ file number per summon effect id 0-17
EFFECTS = 18


@dataclass(frozen=True)
class Summon:
    index: int
    key: str                      # file-name friendly FF7 name
    ff7: str
    cameo: str                    # docs/GAME_DESIGN.md 7.1; the in-game names are KERNEL text
    effects: tuple[int, ...]      # effect ids it plays: its own, plus Fat-Chocobo / Gunge Lance
    alternate: int | None = None  # second attack record

    @property
    def attack(self) -> int:
        return ATTACK_BASE + self.index

    @property
    def materia(self) -> int:
        return MATERIA_BASE + self.index

    @property
    def files(self) -> list[str]:
        return [f for e in self.effects for f in EFFECT_FILES[e]]


SUMMONS = [
    Summon(0, "choco-mog", "Choco/Mog", "Rusty", (0, 16), FAT_CHOCOBO),
    Summon(1, "shiva", "Shiva", "Face Painter", (1,)),
    Summon(2, "ifrit", "Ifrit", "Soup Nazi", (2,)),
    Summon(3, "ramuh", "Ramuh", "The Wiz", (3,)),
    Summon(4, "titan", "Titan", "Frank", (4,)),
    Summon(5, "odin", "Odin", "Bookman", (5, 17), GUNGE_LANCE),
    Summon(6, "leviathan", "Leviathan", "The Whale", (6,)),
    Summon(7, "bahamut", "Bahamut", "Estelle", (7,)),
    Summon(8, "kujata", "Kujata", "Sacamano", (8,)),
    Summon(9, "alexander", "Alexander", "Mr. Stein", (9,)),
    Summon(10, "phoenix", "Phoenix", "Junior Mint", (10,)),
    Summon(11, "neo-bahamut", "Neo Bahamut", "Neo Estelle", (11,)),
    Summon(12, "hades", "Hades", "Merv Griffin", (12,)),
    Summon(13, "typhon", "Typhon", "Bad Lighting", (13,)),
    Summon(14, "bahamut-zero", "Bahamut ZERO", "Estelle ZERO", (14,)),
    Summon(15, "knights", "Knights of the Round", "Reality Tour", (15,)),
]

# The MAGIC/ files of each summon effect id, overlay first. The overlay is
# what BATTLE.X's effect table names; the companions are what it loads
# (seen decompressed in RAM during the cast, docs/SUMMONS.md).
EFFECT_FILES: dict[int, tuple[str, ...]] = {
    0: ("CHOCO0.BIN",), 1: ("SIVA.BIN",), 2: ("IFLEET.BIN",), 3: ("LAMU.BIN",), 4: ("TITAN.BIN",),
    5: ("ODIN2.BIN",), 6: ("RIVA.BIN",), 7: ("VAHAMUT.BIN", "VAHAMUT1.LZS"),
    8: ("KUJATA.BIN", "KUJATA1.LZS"), 9: ("ALEX.BIN", "ALEX1.LZS"), 10: ("PHOENIX.BIN",),
    11: ("VAHAMUT2.BIN", "VAHA2_1.LZS", "VAHA2_2.LZS"), 12: ("HADES.BIN",), 13: ("TUPON.BIN", "TUPON1.LZS"),
    14: ("VAHAMUT0.BIN",) + tuple(f"VAHA0_{i}.LZS" for i in range(1, 6)),
    15: ("KNIGHTS.BIN",) + tuple(f"KNIGHT{i}.LZS" for i in range(1, 16)),
    16: ("DEBUCHO.BIN",), 17: ("ODIN1.BIN", "ODIN1.LZS"),
}
EFFECT_NAMES = {s.index: s.ff7 for s in SUMMONS} | {16: "Fat-Chocobo", 17: "Gunge Lance"}

# Creature models. In an overlay (.BIN, raw bytes): a battle-model container
# at a fixed offset. In KNIGHT2-14.LZS (decoded): a container of word
# offsets [skeleton, animation], one knight each.
MODEL_AT = {
    "CHOCO0.BIN": 0x2267C, "DEBUCHO.BIN": 0xAC54, "SIVA.BIN": 0x29E98, "IFLEET.BIN": 0x2D188,
    "LAMU.BIN": 0x26B50, "TITAN.BIN": 0x10EC8, "ODIN2.BIN": 0x2CCD0, "ODIN1.BIN": 0x2D640,
    "RIVA.BIN": 0x2D26C, "VAHAMUT.BIN": 0x2B958, "KUJATA.BIN": 0x2DD1C, "ALEX.BIN": 0x2ED44,
    "PHOENIX.BIN": 0x2A084, "VAHAMUT2.BIN": 0x28EAC, "HADES.BIN": 0x2DE34, "TUPON.BIN": 0x290DC,
    "VAHAMUT0.BIN": 0x2823C,
} | {f"KNIGHT{i}.LZS": 0 for i in range(2, 15)}

# Colour constants decoded in an effect's overlay, by effect id: RAM address -> (FF7's RGB,
# what it colours). `[[effect.colours]]` may patch these by address alone; any other
# address needs `was` (FF7's colour there) as a check (docs/SUMMONS.md, T146).
#
# Knights of the Round: the backdrops behind the strikes are KNIGHT1.LZS's grey sheet drawn
# as semi-transparent quads tinted by the modulation colour of one of eight 52-byte records
# (KOTR_BACKDROPS). The sequencer starts records 0+1, 2+3, 4, 5 and 7 one after another, each
# a "segment" that fades in, holds and fades out over several strikes; record 6 is never
# started. The strikes they cover were measured in game (docs/SUMMONS.md).
KOTR_BACKDROPS = 0x801ECF10           # 8 records of KOTR_BACKDROP bytes (KNIGHTS.BIN 0x3CF10)
KOTR_BACKDROP = 52
# KNIGHTS.BIN's two pairs of native screen fade calls (ordinary strikes and finale).
# Each signature includes the delay-slot argument so only the supported disc is edited.
KOTR_SCREEN_FADES = {
    0x6288: (0x0C03544E, 0x34040001), 0x62A0: (0x0C035475, 0x34040007),
    0xAA78: (0x0C03544E, 0x34040004), 0xA9F4: (0x0C035475, 0x34040005),
}
EFFECT_COLOURS: dict[int, dict[int, tuple[tuple[int, int, int], str]]] = {
    15: {
        0x801ECF10: ((128, 64, 64), "backdrop A, dim layer: stop 1 (stop 2 as it fades)"),
        0x801ECF44: ((255, 0, 0), "backdrop A, red layer: stop 1 (stop 2 as it fades)"),
        0x801ECF78: ((0, 0, 255), "backdrop B, blue layer: stop 2 fading in, stop 3, stop 4 fading out"),
        0x801ECFAC: ((128, 0, 128), "backdrop B, violet layer: stop 2 fading in, stop 3, stop 4 fading out"),
        0x801ECFE0: ((0, 64, 128), "backdrop C, blue rays: stop 4 fading in, stop 5, stop 6 fading out"),
        0x801ED014: ((0, 128, 0), "backdrop D, green rays: stop 7, stop 8 fading out"),
        0x801ED048: ((240, 240, 0), "unused backdrop record (never started)"),
        0x801ED07C: ((240, 128, 0), "backdrop E, orange rays: stop 8 fading in, stops 9 and 10, stop 11 fading out"),
    },
}


@dataclass(frozen=True)
class Backdrop:
    """One of KNIGHTS.BIN's backdrop records. Times are effect ticks, 15 a second (every 4th
    vsync): black -> rgb over fade_in, rgb for hold, rgb -> black over fade_out, then it ends."""
    at: int                                  # RAM address
    rgb: tuple[int, int, int]                # +0x00 modulation colour (128 = the texel as is)
    turn: tuple[int, int, int]               # +0x04 s16 x3 orientation (4096 = a full turn)
    spin: tuple[int, int, int]               # +0x0C s16 x3 added to `turn` every tick
    scale: tuple[int, int, int]              # +0x14 s32 x3 (4096 = 1)
    fade_in: int                             # +0x24
    hold: int                                # +0x26
    fade_out: int                            # +0x28
    wave: tuple[int, int, int, int, int]     # +0x2A s16 x5: the sheet's animation, 0x801BAF80(tick * [0] + [4], [1], [2], [3])

    @property
    def ticks(self) -> int:
        return self.fade_in + self.hold + self.fade_out


def kotr_backdrops(blob: bytes) -> list[Backdrop]:
    """KNIGHTS.BIN's eight backdrop records (`blob`: the raw overlay)."""
    out = []
    for i in range(8):
        at = KOTR_BACKDROPS + KOTR_BACKDROP * i
        o = at - OVERLAY
        v = struct.unpack_from("<3B x 3h 2x 3h 2x 3i 4x 3h 5h", blob, o)
        out.append(Backdrop(at, v[0:3], v[3:6], v[6:9], v[9:12], v[12], v[13], v[14], v[15:20]))
    return out


def find(name) -> Summon:
    """A summon by FF7 name, key, Cameo name or index (case and punctuation ignored)."""
    if isinstance(name, int) and not isinstance(name, bool):
        if 0 <= name < len(SUMMONS):
            return SUMMONS[name]
        raise KeyError(f"no summon {name} (0-{len(SUMMONS) - 1})")
    want = _norm(str(name))
    for s in SUMMONS:
        if want in (_norm(s.key), _norm(s.ff7), _norm(s.cameo), str(s.index)):
            return s
    raise KeyError(f"no summon {name!r} (known: {', '.join(s.key for s in SUMMONS)})")


def effect_id(name) -> int:
    if isinstance(name, int) and not isinstance(name, bool):
        if 0 <= name < EFFECTS:
            return name
        raise KeyError(f"no summon effect {name} (0-{EFFECTS - 1})")
    want = _norm(str(name))
    for i, n in EFFECT_NAMES.items():
        if want == _norm(n):
            return i
    return find(name).index


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


# -- the tables in BATTLE.X ------------------------------------------------------

def battle_x(disc) -> bytes:
    raw = disc.read(BATTLE_X)
    return zlib.decompressobj(31).decompress(raw[8:])


def magic_files(disc, decoded: bytes | None = None) -> list[str]:
    """MAGIC/ file number -> path, from BATTLE.X's (LBA, size) table."""
    decoded = decoded or battle_x(disc)
    by_lba = {e.lba: e.path for e in disc.iso.entries() if e.path.startswith("MAGIC/")}
    out = []
    for i in range(MAGIC_FILES):
        lba, _ = struct.unpack_from("<II", decoded, MAGIC_TABLE + 8 * i)
        out.append(by_lba.get(lba, f"?LBA {lba}"))
    return out


def effect_table(disc) -> list[str]:
    """Summon effect id -> the MAGIC/ file BATTLE.X loads for it."""
    decoded = battle_x(disc)
    files = magic_files(disc, decoded)
    return [files[n] for n in struct.unpack_from(f"<{EFFECTS}H", decoded, EFFECT_TABLE)]


# -- creature models ---------------------------------------------------------------

def _tim_size(b: bytes, o: int) -> int:
    """Byte length of the TIM at o, also for palette-only TIMs (0x0 image)."""
    flags = struct.unpack_from("<I", b, o + 4)[0]
    n = 8
    if flags & 8:
        n += struct.unpack_from("<I", b, o + n)[0]
    return n + struct.unpack_from("<I", b, o + n)[0]


@dataclass
class ModelSlot:
    file: str            # MAGIC/ file name
    part: str            # "" (raw overlay) or "decoded" (LZS)
    offset: int
    end: int             # end of the container's last section

    @property
    def knight(self) -> bool:
        return self.file.startswith("KNIGHT")


def model_slot(file: str, blob: bytes) -> ModelSlot:
    o = MODEL_AT[file]
    if file.startswith("KNIGHT"):
        return ModelSlot(file, "decoded", o, len(blob))
    n = struct.unpack_from("<I", blob, o)[0]
    offs = struct.unpack_from(f"<{n}I", blob, o + 4)
    if offs[0] != 4 + 4 * n:
        raise ValueError(f"{file}: no model container at {o:#x}")
    return ModelSlot(file, "", o, o + offs[-1] + _tim_size(blob, o + offs[-1]))


def load_model(slot: ModelSlot, blob: bytes):
    from .battlemodel import BattleModel, Skeleton, _kind
    name = slot.file.split(".")[0]
    if not slot.knight:
        return BattleModel.parse(blob[slot.offset:slot.end], name)
    n = struct.unpack_from("<I", blob, 0)[0]
    offs = [4 * w for w in struct.unpack_from(f"<{n}I", blob, 4)]
    skel, anim = blob[offs[0]:offs[1]], blob[offs[1]:]
    sections = [skel, b"\0" * 4, anim]          # as a battle model: skeleton, (no settings), animation
    # the knight's u16 frame count is stale in 12 of 13 files; the game plays the clip to the end of
    # its bit stream (KNIGHTS.BIN 0x801B5B24 holds the last pose once BATTLE.X's decoder returns 0)
    return BattleModel(name, sections, Skeleton.parse(skel), [_kind(s, i) for i, s in enumerate(sections)],
                       stream_frames=True)


def encode_model(slot: ModelSlot, blob: bytes, model) -> bytes:
    """`blob` with the model written back. An overlay's container must fit
    where it is (code points at it and at the data after it)."""
    if slot.knight:
        skel = model.skeleton.encode()
        skel += b"\0" * (-len(skel) % 4)
        head = struct.pack("<3I", 2, 3, (12 + len(skel)) // 4)
        return head + skel + model.sections[2]
    raw = model.encode()
    room = slot.end - slot.offset
    if len(raw) > room:
        raise ValueError(f"{slot.file}: the new model is {len(raw)} bytes, its slot holds {room} "
                         f"({len(raw) - room} over); use fewer vertices or polygons")
    out = bytearray(blob)
    out[slot.offset:slot.end] = raw + b"\0" * (room - len(raw))
    return bytes(out)


def hide_model(slot: ModelSlot, blob: bytes) -> bytes:
    """Every bone of the creature becomes a joint without geometry (mesh
    offset 0, as Square marks them): nothing is drawn, nothing moves."""
    out = bytearray(blob)
    if slot.knight:
        sk = 4 * struct.unpack_from("<I", blob, 4)[0]
    else:
        sk = slot.offset + struct.unpack_from("<I", blob, slot.offset + 4)[0]
    for i in range(struct.unpack_from("<I", blob, sk)[0] + 1):
        struct.pack_into("<I", out, sk + 4 + 8 * i + 4, 0)
    return bytes(out)


# -- container layout (for `fs7 summons info` and the docs) ---------------------

def layout(file: str, blob: bytes) -> list[tuple[int, int, str]]:
    """(start, end, what) spans of a summon file (raw .BIN or decoded .LZS)."""
    from .tim import scan
    out = []
    tims = scan(blob)
    if file.endswith(".BIN"):
        ptrs = struct.unpack_from("<16I", blob, 0)
        limit = tims[0][0] if tims else len(blob)     # code ends at the first TIM (all but KNIGHTS.BIN)
        code_end = max(i + 8 for i in range(0x40, limit - 3, 4) if struct.unpack_from("<I", blob, i)[0] == 0x03E00008)
        out.append((0, 0x40, f"16 entry points ({min(p for p in ptrs if p >> 16 == 0x801B):#x}..)"))
        out.append((0x40, code_end, "code"))
    elif struct.unpack_from("<I", blob, 0)[0] < 16 and struct.unpack_from("<I", blob, 4)[0] < 16:
        n = struct.unpack_from("<I", blob, 0)[0]
        out.append((0, 4 + 4 * n, f"{n} section offsets (in words)"))
    for o, t in tims:
        out.append((o, o + len(t.blob), f"TIM {t.width}x{t.height} {t.bpp}bpp, {max(1, t.clut_h)} palette(s)"))
    if file in MODEL_AT:
        slot = model_slot(file, blob)
        m = load_model(slot, blob)
        polys = sum(len(b.mesh.polys) for b in m.skeleton.bones if b.mesh)
        out = [x for x in out if not slot.offset <= x[0] < slot.end]
        kinds = "skeleton, animation" if slot.knight else ", ".join(m.kinds)
        out.append((slot.offset, slot.end, f"creature: {len(m.skeleton.bones) - 1} bones, {polys} polygons "
                    f"(battle model: {kinds})"))
    out.sort()
    gaps, pos = [], 0
    for s, e, _ in out:
        if s > pos:
            gaps.append((pos, s, "effect data (meshes, camera paths, tables)"))
        pos = max(pos, e)
    if pos < len(blob):
        gaps.append((pos, len(blob), "data"))
    return sorted(out + gaps)


# -- mod/summons/*.toml ---------------------------------------------------------------

STAT_TABLES = ("stats", "alternate")
TOP_KEYS = {"summon", "stats", "alternate", "effect", "model", "textures"}


@dataclass
class Patch:
    path: Path
    summon: Summon
    stats: dict = field(default_factory=dict)
    alternate: dict = field(default_factory=dict)
    play: int | None = None
    hide: bool = False
    gltf: dict[str, Path] = field(default_factory=dict)            # model file -> glTF
    replace: list[textures.Replacement] = field(default_factory=list)
    transparent: list[tuple[str, str, int]] = field(default_factory=list)   # (path, part, offset)
    recolour: list["Recolour"] = field(default_factory=list)
    colours: list["EffectColour"] = field(default_factory=list)
    paste: list["Paste"] = field(default_factory=list)
    backdrops: dict[int, dict[str, tuple[int, ...]]] = field(default_factory=dict)   # record -> BACKDROP_FIELDS values
    rock_mesh: Path | None = None
    rock_count: int = 10
    rock_interval: int = 1
    screen_flash: bool = True
    low_shot: bool = False
    final_shot: bool = False

    def records(self) -> dict[int, dict]:
        out = {}
        if self.stats:
            out[self.summon.attack] = self.stats
        if self.alternate:
            out[self.summon.alternate] = self.alternate
        return out


@dataclass
class Recolour:
    """[[textures.recolour]]: a TIM's palette rows re-tinted along a colour ramp. Only CLUT
    entries change (the texels, the transparent 0x0000 entries and every STP bit stay), so
    the effect keeps its shapes, timing and blending and no FF7 texture goes into mod/."""
    path: str                       # MAGIC/<file>
    part: str
    offset: int
    rows: list[int] | None          # None = every palette row
    ramp: list[tuple[int, int, int]]   # dark -> bright, 8-bit RGB
    mix: float = 1.0                # 0 = FF7's colours, 1 = the ramp's
    name: str = ""
    opaque: bool = False            # clear the STP bits: an additive effect draws these texels solid
    cut: float = 0.0                # entries dimmer than this share of the brightest are not drawn
    colours: list[tuple[int, int, int]] | None = None   # entries 1, 2, ... exactly these colours (no ramp)


@dataclass
class Paste:
    """[[textures.paste]]: an indexed PNG's palette indices written over a rectangle of a
    paletted TIM's texels (`at`: the rectangle's top left, in texels). The TIM's palettes
    stay FF7's, so the art is drawn in the indices the effect already tints; the rest of the
    sheet stays too, and the PNG in mod/ is the mod's own drawing, not a copy of the sheet."""
    path: str                       # MAGIC/<file>
    part: str
    offset: int
    at: tuple[int, int]
    png: Path
    name: str = ""


# [[effect.backdrops]] (Knights of the Round): what a backdrop record's entry may set, as
# (offset in the record, struct format). A layer is a tube with one 128-texel tile of the
# sheet wrapped round it. `scroll` is the first of the record's five sheet-animation words:
# how fast the tile runs along the tube (0: it stands still). `tile` is the fourth: which
# tile (0: the one at x 256, 1: at x 384; FF7 has 2 on record 0, not looked at). Both were
# found by changing them and recording the cast (T250, docs/SUMMONS.md); the other three
# words are not decoded and are left alone.
BACKDROP_FIELDS = {"turn": (0x04, "<3h"), "spin": (0x0C, "<3h"), "scale": (0x14, "<3i"), "fade": (0x24, "<3h"),
                   "scroll": (0x2A, "<h"), "tile": (0x30, "<h")}


@dataclass
class EffectColour:
    """[[effect.colours]]: a colour constant (3 bytes, R G B) in the summon's effect overlay,
    by RAM address. `tint` keeps FF7's brightness there; `rgb` is used as given."""
    at: int
    rgb: tuple[int, int, int] | None = None
    tint: list[tuple[int, int, int]] | None = None
    was: tuple[int, int, int] | None = None   # FF7's colour there (from EFFECT_COLOURS or the toml)

    def value(self) -> tuple[int, int, int]:
        """The colour to write (for a tint, at the brightness of `was`)."""
        return self.rgb if self.rgb is not None else tint_like(self.was, self.tint)


_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
_LUMA = (0.2126, 0.7152, 0.0722)          # relative luminance of linear R, G, B


def _rgb(c: str) -> tuple[int, int, int]:
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def tint_like(ff7: tuple[int, int, int], tints: list[tuple[int, int, int]]) -> tuple[int, int, int]:
    """The hue and saturation of `tints` (their mean in linear light) at the brightness of FF7's
    colour `ff7`: the same relative luminance (gamma 2.2). A modulation colour scales the
    texels it draws, so the backdrop keeps FF7's brightness for every texel. A channel that
    would pass 255 is clipped and the colour lifted toward white until the luminance is met."""
    def lin(c):
        return (c / 255) ** 2.2

    def lum(c):
        return sum(w * x for w, x in zip(_LUMA, c))
    target = lum([lin(c) for c in ff7])
    if target <= 0:
        return (0, 0, 0)
    mean = [sum(lin(t[k]) for t in tints) / len(tints) for k in range(3)]
    if lum(mean) <= 0:
        mean = [1.0, 1.0, 1.0]                       # a black tint: FF7's brightness in grey
    c = [min(1.0, x * target / lum(mean)) for x in mean]
    if lum(c) < target:
        k = (target - lum(c)) / (1 - lum(c))
        c = [x + k * (1 - x) for x in c]
    return tuple(round(255 * min(1.0, x) ** (1 / 2.2)) for x in c)


def ramp_at(ramp: list[tuple[int, int, int]], t: float) -> tuple[float, float, float]:
    t = min(1.0, max(0.0, t)) * (len(ramp) - 1)
    i = min(int(t), len(ramp) - 2)
    f = t - i
    a, b = ramp[i], ramp[i + 1]
    return tuple(a[k] + (b[k] - a[k]) * f for k in range(3))


def recolour(blob: bytearray, offset: int, rows: list[int] | None, ramp: list[tuple[int, int, int]],
             mix: float = 1.0, opaque: bool = False, cut: float = 0.0,
             colours: list[tuple[int, int, int]] | None = None) -> int:
    """Re-tint the TIM at `offset`: each palette entry's luminance, relative to the brightest
    entry of the rows being changed, picks a colour on `ramp`. Returns the entries changed.
    `opaque` clears every entry's STP bit: a semi-transparent (additive) effect then draws those
    texels solid, so a dark colour shows (black ink) instead of adding nothing; `cut` makes every
    entry dimmer than that share of the brightest 0x0000, which is never drawn (the glow around a
    stroke that would otherwise draw as a dark box once opaque). `colours` instead sets entries 1, 2, ...
    of each row to exactly these colours (entry 0 stays transparent): a sheet repainted with a pasted
    drawing in several hues (cereal) rather than one ramp."""
    tim = Tim.parse(bytes(blob), offset)
    if tim.clut_off is None:
        raise ValueError(f"TIM at {offset:#x}: {tim.bpp}bpp has no palette to recolour")
    rows = list(range(tim.clut_h)) if rows is None else rows
    base = offset + tim.clut_off
    entries = []
    for row in rows:
        for i in range(tim.clut_w):
            o = base + 2 * (row * tim.clut_w + i)
            w = blob[o] | blob[o + 1] << 8
            if w & 0x7FFF:
                entries.append((o, w))
    if not entries:
        return 0

    def lum(w):
        return 0.299 * (w & 31) + 0.587 * (w >> 5 & 31) + 0.114 * (w >> 10 & 31)
    top = max(lum(w) for _, w in entries) or 1.0
    if colours:
        rows_ = list(range(tim.clut_h)) if rows is None else rows
        for row in rows_:
            for i, (r, g, b) in enumerate(colours[:tim.clut_w - 1], 1):
                o = base + 2 * (row * tim.clut_w + i)
                new = (r >> 3) | (g >> 3) << 5 | (b >> 3) << 10 or 1 << 10
                new |= 0 if opaque else 0x8000
                blob[o:o + 2] = new.to_bytes(2, "little")
        return len(rows_) * min(len(colours), tim.clut_w - 1)
    for o, w in entries:
        if lum(w) / top < cut:
            blob[o:o + 2] = b"\0\0"
            continue
        r, g, b = ramp_at(ramp, lum(w) / top)
        old = ((w & 31) << 3, (w >> 5 & 31) << 3, (w >> 10 & 31) << 3)
        r, g, b = (int(round(old[k] + ((r, g, b)[k] - old[k]) * mix)) >> 3 for k in range(3))
        new = r | g << 5 | b << 10
        if not new:
            new = 1 << 10                   # never turn a drawn colour into 0x0000 (transparent)
        new |= 0 if opaque else w & 0x8000
        blob[o:o + 2] = new.to_bytes(2, "little")
    return len(entries)


def record_fields(fields: dict) -> dict[str, int]:
    """[stats] -> {attack.FIELDS name: value}: masks from name lists, `hits`
    as the repeat effect."""
    out = {}
    for k, v in fields.items():
        if k == "hits":
            out["additional_effect"] = 0
            out["additional_modifier"] = v
        else:
            out[k] = attack.value_of(k, v)
    return out


def _tim_ref(name: str, where: str, problems: list[str]) -> tuple[str, re.Match] | None:
    file, _, png = name.partition("/")
    m = textures.NAME.match(png)
    if not file or not m or "/" in png:
        problems.append(f"{where}: {name!r} must be <MAGIC file>/<unpacked PNG name>, "
                        f"e.g. KUJATA.BIN/0089e0-1024x256-4bpp-pal0.png")
        return None
    return f"MAGIC/{file.upper()}", m


def _colours(entries, s: Summon, where: str, problems: list[str]) -> list[EffectColour]:
    known = EFFECT_COLOURS.get(s.index, {})
    out, seen = [], set()
    if not isinstance(entries, list):
        problems.append(f"{where}: colours = [{{at = 0x801..., tint = \"#rrggbb\"}}, ...] (a list of tables)")
        return out
    for k, e in enumerate(entries, 1):
        w = f"{where} {k}"
        if not isinstance(e, dict):
            problems.append(f"{w}: must be a table (at, rgb or tint, was)")
            continue
        for key in set(e) - {"at", "rgb", "tint", "was"}:
            problems.append(f"{w}: unknown key {key!r} (at, rgb, tint, was)")
        at = e.get("at")
        if not isinstance(at, int) or isinstance(at, bool) or not OVERLAY <= at < OVERLAY + OVERLAY_MAX - 3:
            problems.append(f"{w}: at = {at!r} must be a RAM address in the effect overlay "
                            f"({OVERLAY:#x}-{OVERLAY + OVERLAY_MAX:#x}), e.g. 0x801ECFE0")
            continue
        if at in seen:
            problems.append(f"{w}: {at:#x} is listed twice")
            continue
        seen.add(at)
        if ("rgb" in e) == ("tint" in e):
            problems.append(f"{w}: give rgb = \"#rrggbb\" (exactly) or tint = \"#rrggbb\" (at FF7's brightness)")
            continue
        tint = e.get("tint")
        tints = [tint] if isinstance(tint, str) else tint
        bad = [x for x in ("rgb", "was") if x in e and not (isinstance(e[x], str) and _HEX.match(e[x]))]
        if tint is not None and not (isinstance(tints, list) and tints and
                                     all(isinstance(c, str) and _HEX.match(c) for c in tints)):
            bad.append("tint")
        if bad:
            problems.append(f"{w}: {', '.join(bad)} must be \"#rrggbb\" (tint: or a list of them)")
            continue
        was = _rgb(e["was"]) if "was" in e else known.get(at, (None,))[0]
        if was is None:
            problems.append(f"{w}: {at:#x} is not a decoded colour of {s.ff7}'s effect "
                            f"({', '.join(f'{a:#x}' for a in known) or 'none yet'}); "
                            f"add was = \"#rrggbb\", FF7's colour there, to patch it anyway")
            continue
        if at in known and known[at][0] != was:
            problems.append(f"{w}: FF7's colour at {at:#x} is #{bytes(known[at][0]).hex()}, not {e['was']}")
            continue
        out.append(EffectColour(at, _rgb(e["rgb"]) if "rgb" in e else None,
                                [_rgb(c) for c in tints] if tint is not None else None, was))
    return out


def _backdrops(entries, s: Summon, where: str, problems: list[str]) -> dict[int, dict[str, tuple[int, ...]]]:
    out: dict[int, dict[str, tuple[int, ...]]] = {}
    if not entries:
        return out
    if s.index != 15:
        problems.append(f"{where}: only Knights of the Round has backdrop records")
        return out
    if not isinstance(entries, list):
        problems.append(f"{where}: a list of tables (record, {', '.join(BACKDROP_FIELDS)})")
        return out
    for k, e in enumerate(entries, 1):
        w = f"{where} {k}"
        if not isinstance(e, dict):
            problems.append(f"{w}: must be a table (record, {', '.join(BACKDROP_FIELDS)})")
            continue
        rec = e.get("record")
        if not isinstance(rec, int) or isinstance(rec, bool) or not 0 <= rec < 8:
            problems.append(f"{w}: record = {rec!r} must be 0-7")
            continue
        if rec in out:
            problems.append(f"{w}: record {rec} is listed twice")
            continue
        fields, ok = {}, True
        for key, v in e.items():
            if key == "record":
                continue
            if key not in BACKDROP_FIELDS:
                problems.append(f"{w}: unknown key {key!r} (record, {', '.join(BACKDROP_FIELDS)})")
                ok = False
                continue
            fmt = BACKDROP_FIELDS[key][1]
            n = int(fmt[1]) if fmt[1].isdigit() else 1
            vals = v if isinstance(v, list) else [v]
            lo, hi = (-2 ** 31, 2 ** 31 - 1) if fmt.endswith("i") else (-32768, 32767)
            if len(vals) != n or not all(isinstance(x, int) and not isinstance(x, bool) and lo <= x <= hi for x in vals):
                problems.append(f"{w}: {key} must be {'an integer' if n == 1 else f'{n} integers'} ({lo} to {hi})")
                ok = False
                continue
            if key == "fade" and min(vals) < 0:
                problems.append(f"{w}: fade = [in, hold, out] in ticks, none negative")
                ok = False
                continue
            fields[key] = tuple(vals)
        if ok and fields:
            out[rec] = fields
    return out


@dataclass
class TextureEdits:
    """A [textures] table's edits of TIMs in MAGIC/ files (summons and, since T315, Snap!s)."""
    replace: list[textures.Replacement] = field(default_factory=list)
    transparent: list[tuple[str, str, int]] = field(default_factory=list)   # (path, part, offset)
    recolour: list["Recolour"] = field(default_factory=list)
    paste: list["Paste"] = field(default_factory=list)


def texture_edits(tex: dict, folder: Path, where: str, problems: list[str]) -> TextureEdits:
    """Read a [textures] table (replace, transparent, recolour, paste; PNG paths relative to `folder`)."""
    edits = TextureEdits()
    where_dir = f"mod/{folder.name}"
    for k in set(tex) - {"replace", "transparent", "recolour", "paste"}:
        problems.append(f"{where} [textures]: unknown key {k!r} (replace, transparent, recolour, paste)")
    for k, ps in enumerate(tex.get("paste", []), 1):
        w = f"{where} [[textures.paste]] {k}"
        if not isinstance(ps, dict):
            problems.append(f"{w}: must be a table (tim, at, image)")
            continue
        for key in set(ps) - {"tim", "at", "image"}:
            problems.append(f"{w}: unknown key {key!r} (tim, at, image)")
        ref = _tim_ref(str(ps.get("tim", "")), w, problems)
        if ref is None:
            continue
        target, m = ref
        at = ps.get("at", [0, 0])
        if not (isinstance(at, list) and len(at) == 2 and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0
                                                             for v in at)):
            problems.append(f"{w}: at = [x, y] (texels from the TIM's top left)")
            continue
        png = folder / str(ps.get("image", ""))
        if not png.is_file():
            problems.append(f"{w}: no file {ps.get('image')!r} in {where_dir}/")
            continue
        edits.paste.append(Paste(target, m.group("part") or "", int(m.group("off"), 16), (at[0], at[1]), png,
                                 str(ps["tim"])))
    for k, rc in enumerate(tex.get("recolour", []), 1):
        w = f"{where} [[textures.recolour]] {k}"
        if not isinstance(rc, dict):
            problems.append(f"{w}: must be a table")
            continue
        for key in set(rc) - {"tim", "rows", "ramp", "mix", "opaque", "cut", "colours"}:
            problems.append(f"{w}: unknown key {key!r} (tim, rows, ramp, mix, opaque, cut, colours)")
        ref = _tim_ref(str(rc.get("tim", "")), w, problems)
        if ref is None:
            continue
        target, m = ref
        rows = rc.get("rows")
        if rows is not None and not (isinstance(rows, list) and all(isinstance(r, int) and r >= 0 for r in rows)):
            problems.append(f"{w}: rows = [0, 1, ...] (palette rows; leave out for all)")
            continue
        cols = rc.get("colours")
        if cols is not None and not (isinstance(cols, list) and cols and all(isinstance(c, str) and _HEX.match(c)
                                                                            for c in cols)):
            problems.append(f"{w}: colours = [\"#rrggbb\", ...] (palette entries 1, 2, ...)")
            continue
        ramp = rc.get("ramp", ["#000000", "#ffffff"] if cols else [])
        if not (isinstance(ramp, list) and len(ramp) >= 2 and all(isinstance(c, str) and _HEX.match(c)
                                                                 for c in ramp)):
            problems.append(f"{w}: ramp = [\"#rrggbb\", ...] (two or more colours, dark to bright)")
            continue
        mix = rc.get("mix", 1.0)
        if not isinstance(mix, (int, float)) or isinstance(mix, bool) or not 0 <= mix <= 1:
            problems.append(f"{w}: mix must be 0-1")
            continue
        edits.recolour.append(Recolour(target, m.group("part") or "", int(m.group("off"), 16), rows,
                                       [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in ramp],
                                       float(mix), str(rc["tim"]), bool(rc.get("opaque", False)),
                                       float(rc.get("cut", 0.0)),
                                       [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in cols] if cols else None))
    for name, rel in dict(tex.get("replace", {})).items():
        ref = _tim_ref(name, f"{where} [textures.replace]", problems)
        if ref is None:
            continue
        target, m = ref
        png = folder / rel
        if not png.exists():
            problems.append(f"{where} [textures.replace]: no file {rel} in {where_dir}/")
            continue
        edits.replace.append(textures.Replacement(png, target, m.group("part") or "", int(m.group("off"), 16),
                                                  int(m.group("w")), int(m.group("h")), int(m.group("bpp")),
                                                  int(m.group("pal") or 0)))
    for name in list(tex.get("transparent", [])):
        ref = _tim_ref(name, f"{where} [textures.transparent]", problems)
        if ref is not None:
            target, m = ref
            edits.transparent.append((target, m.group("part") or "", int(m.group("off"), 16)))
    return edits


def load(mod: Path) -> tuple[list[Patch], list[str]]:
    folder = mod / "summons"
    patches, problems = [], []
    if not folder.exists():
        return patches, problems
    seen: dict[int, Path] = {}
    for path in sorted(folder.glob("*.toml")):
        if path.name.startswith("."):          # macOS's ._ companions on a network share are not ours
            continue
        where = f"summons/{path.name}"
        try:
            data = tomllib.loads(path.read_text())
        except tomllib.TOMLDecodeError as e:
            problems.append(f"{where}: {e}")
            continue
        unknown = set(data) - TOP_KEYS
        if unknown:
            problems.append(f"{where}: unknown keys {sorted(unknown)} (use {', '.join(sorted(TOP_KEYS))})")
        try:
            s = find(data.get("summon", path.stem))
        except KeyError as e:
            problems.append(f"{where}: {e.args[0]}" + ("" if "summon" in data else " (set summon = ...)"))
            continue
        if s.index in seen:
            problems.append(f"{where}: {s.ff7} is also patched by {seen[s.index].name}")
            continue
        seen[s.index] = path
        p = Patch(path, s)
        for table in STAT_TABLES:
            fields = dict(data.get(table, {}))
            if not fields:
                continue
            if table == "alternate" and s.alternate is None:
                problems.append(f"{where}: [alternate] is only for Choco/Mog (Fat-Chocobo) and Odin (Gunge Lance)")
                continue
            w = f"{where} [{table}]"
            if "hits" in fields:
                h = fields["hits"]
                if not isinstance(h, int) or isinstance(h, bool) or not 1 <= h <= 255:
                    problems.append(f"{w}: hits = {h!r} must be 1-255")
                    continue
                if {"additional_effect", "additional_modifier"} & set(fields):
                    problems.append(f"{w}: hits sets additional_effect/additional_modifier; use one or the other")
                    continue
            if "effect" in fields:
                problems.append(f"{w}: set the effect with [effect] play = ... (another summon's name or 0-17)")
                continue
            rest = {k: v for k, v in fields.items() if k != "hits"}
            bad = attack.problems(w, rest)
            if bad:
                problems += bad
                continue
            setattr(p, table, record_fields(fields))
        eff = data.get("effect", {})
        for k in set(eff) - {"play", "colours", "backdrops", "screen_flash", "rock_mesh", "rock_count", "rock_interval", "low_shot", "final_shot"}:
            problems.append(f"{where} [effect]: unknown key {k!r} (play, colours, backdrops, screen_flash, rock_mesh, rock_count, rock_interval, low_shot, final_shot)")
        if "play" in eff:
            try:
                p.play = effect_id(eff["play"])
            except KeyError as e:
                problems.append(f"{where} [effect]: {e.args[0]}")
        if "rock_mesh" in eff:
            rel = eff["rock_mesh"]
            mesh = folder / rel if isinstance(rel, str) else None
            if s.key != "knights" or not mesh or not mesh.resolve().is_relative_to(folder.resolve()) or not mesh.is_file():
                problems.append(f"{where} [effect]: rock_mesh requires knights and a mesh file in mod/summons/")
            else:
                p.rock_mesh = mesh
        if "rock_count" in eff:
            count = eff["rock_count"]
            if p.rock_mesh is None or not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 10:
                problems.append(f"{where} [effect]: rock_count requires rock_mesh and a count from 1 to 10")
            else:
                p.rock_count = count
        if "rock_interval" in eff:
            interval = eff["rock_interval"]
            if p.rock_mesh is None or not isinstance(interval, int) or isinstance(interval, bool) or interval not in (1, 2, 4, 8):
                problems.append(f"{where} [effect]: rock_interval requires rock_mesh and 1, 2, 4 or 8 ticks")
            else:
                p.rock_interval = interval
        for flag in ("low_shot", "final_shot"):
            if flag in eff:
                if s.key != "knights" or not isinstance(eff[flag], bool):
                    problems.append(f"{where} [effect]: {flag} requires knights and a boolean")
                else:
                    setattr(p, flag, eff[flag])
        if "screen_flash" in eff:
            if s.key != "knights" or not isinstance(eff["screen_flash"], bool):
                problems.append(f"{where} [effect]: screen_flash requires knights and a boolean")
            else:
                p.screen_flash = eff["screen_flash"]
        p.colours = _colours(eff.get("colours", []), s, f"{where} [[effect.colours]]", problems)
        p.backdrops = _backdrops(eff.get("backdrops", []), s, f"{where} [[effect.backdrops]]", problems)
        model = data.get("model", {})
        for k in set(model) - {"hide", "gltf"}:
            problems.append(f"{where} [model]: unknown key {k!r} (hide, gltf)")
        if not isinstance(model.get("hide", False), bool):
            problems.append(f"{where} [model]: hide must be true or false")
        p.hide = model.get("hide") is True
        gl = model.get("gltf")
        if gl is not None:
            files = [f for f in s.files if f in MODEL_AT]
            gl = {files[0]: gl} if isinstance(gl, str) else dict(gl)
            for file, rel in gl.items():
                if file.upper() not in files:
                    problems.append(f"{where} [model.gltf]: {file} holds no {s.ff7} model ({', '.join(files)})")
                elif not (folder / rel).exists():
                    problems.append(f"{where} [model]: no file {rel} in mod/summons/")
                else:
                    p.gltf[file.upper()] = folder / rel
            if p.hide and p.gltf:
                problems.append(f"{where} [model]: hide and gltf both set; pick one")
        tex = texture_edits(data.get("textures", {}), folder, where, problems)
        p.replace, p.transparent, p.recolour, p.paste = tex.replace, tex.transparent, tex.recolour, tex.paste
        patches.append(p)
    return patches, problems


def validate(mod: Path, disc=None) -> list[str]:
    """Everything `load` checks, plus (with the base disc) that each TIM
    exists with that size, PNG sizes, glTF imports that fit, and no clash
    with mod/battle [spell.N] or mod/graphics/tim."""
    patches, problems = load(mod)
    from . import combat
    try:
        spells = combat.load_overrides(mod)["spell"]
    except (ValueError, tomllib.TOMLDecodeError):
        spells = {}
    tim_reps, _ = textures.find(mod)
    graphics = {(r.path, r.part, r.offset) for r in tim_reps}
    for p in patches:
        where = f"summons/{p.path.name}"
        for idx, fields in p.records().items():
            clash = set(fields) & set(spells.get(idx, {}))
            if clash:
                problems.append(f"{where}: attack {idx} {sorted(clash)} also set by mod/battle [spell.{idx}]")
        targets = [(r.path, r.part, r.offset) for r in p.replace] + p.transparent + \
            [(r.path, r.part, r.offset) for r in p.recolour]
        pasted = [(r.path, r.part, r.offset) for r in p.paste]
        for t in set(pasted) & set(targets[:len(p.replace) + len(p.transparent)]):
            problems.append(f"{where}: {t[0]} TIM at {t[2]:#x} is pasted onto and also replaced or made transparent")
        for r in p.paste:
            from PIL import Image
            if Image.open(r.png).mode != "P":
                problems.append(f"{where}: {r.png.name} must be an indexed (palette) PNG: its indices are the texels")
        for t in targets + pasted:
            if t in graphics:
                problems.append(f"{where}: {t[0]} TIM at {t[2]:#x} is also replaced in mod/graphics/tim")
        if len(set(targets)) != len(targets):
            problems.append(f"{where}: a TIM is listed twice in [textures]")
        for r in p.replace:
            from PIL import Image
            size = Image.open(r.png).size
            if size != (r.width, r.height):
                problems.append(f"{where}: {r.png.name} is {size[0]}x{size[1]}, the TIM is {r.width}x{r.height}")
        if disc is None:
            continue
        for path, part, off in targets:
            try:
                tim = Tim.parse(bytes(textures.Container(path, disc.read(path)).part(part)), off)
            except (KeyError, ValueError) as e:
                problems.append(f"{where}: no TIM at {path} {part or 'raw'} {off:#x} ({e})")
                continue
            r = next((x for x in p.replace if (x.path, x.part, x.offset) == (path, part, off)), None)
            if r is not None and (tim.width, tim.height, tim.bpp) != (r.width, r.height, r.bpp):
                problems.append(f"{where}: {path} has a {tim.width}x{tim.height} {tim.bpp}bpp TIM at {off:#x}")
            rc = next((x for x in p.recolour if (x.path, x.part, x.offset) == (path, part, off)), None)
            if rc is not None:
                if tim.clut_off is None:
                    problems.append(f"{where}: {rc.name}: a {tim.bpp}bpp TIM has no palette to recolour")
                elif rc.rows and max(rc.rows) >= tim.clut_h:
                    problems.append(f"{where}: {rc.name}: rows go to {max(rc.rows)}, the TIM has {tim.clut_h}")
        for r in p.paste:
            try:
                blob = bytearray(textures.Container(r.path, disc.read(r.path)).part(r.part))
                paste(blob, r)
            except (KeyError, ValueError) as e:
                problems.append(f"{where} [[textures.paste]]: {e}")
        if p.rock_mesh:
            try:
                replace_knights_rocks(bytearray(disc.read("MAGIC/KNIGHTS.BIN")), p.rock_mesh, p.rock_count, p.rock_interval)
            except ValueError as e:
                problems.append(f"{where} [effect]: {e}")
        if p.low_shot:
            try:
                low_shot_sound(bytearray(disc.read("MAGIC/KNIGHTS.BIN")))
            except ValueError as e:
                problems.append(f"{where} [effect]: {e}")
        if p.final_shot:
            try:
                finale_sound(bytearray(disc.read("MAGIC/KNIGHTS.BIN")))
                finale_damage(disc, verify=True)
            except ValueError as e:
                problems.append(f"{where} [effect]: {e}")
        if not p.screen_flash:
            try:
                check_knights_screen_fades(disc.read("MAGIC/KNIGHTS.BIN"))
            except ValueError as e:
                problems.append(f"{where} [effect]: {e}")
        if p.backdrops:
            blob = disc.read("MAGIC/KNIGHTS.BIN")
            if KOTR_BACKDROPS - OVERLAY + 8 * KOTR_BACKDROP > len(blob):
                problems.append(f"{where} [[effect.backdrops]]: KNIGHTS.BIN is too short to hold the records")
        if p.colours:
            file = EFFECT_FILES[p.summon.index][0]
            blob = disc.read(f"MAGIC/{file}")
            for c in p.colours:
                o = c.at - OVERLAY
                if o + 3 > len(blob):
                    problems.append(f"{where} [[effect.colours]]: {c.at:#x} is past the end of {file} "
                                    f"({OVERLAY:#x}-{OVERLAY + len(blob):#x})")
                elif tuple(blob[o:o + 3]) != c.was:
                    problems.append(f"{where} [[effect.colours]]: {file} holds #{blob[o:o + 3].hex()} at "
                                    f"{c.at:#x}, not FF7's #{bytes(c.was).hex()}: wrong address?")
        for file, gltf in p.gltf.items():
            try:
                blob = bytes(textures.Container(f"MAGIC/{file}", disc.read(f"MAGIC/{file}"))
                             .part("decoded" if file.endswith(".LZS") else ""))
                slot = model_slot(file, blob)
                from .battlemodel import import_gltf
                new, _ = import_gltf(load_model(slot, blob), gltf)
                encode_model(slot, blob, new)
            except (KeyError, ValueError) as e:
                problems.append(f"{where} [model]: {file}: {e}")
    return problems


# -- building -------------------------------------------------------------------------

def apply_records(table: bytes, patches: list[Patch]) -> bytes:
    """KERNEL section 1 with every [stats]/[alternate]/[effect] applied."""
    out = bytearray(table)
    for p in patches:
        recs = p.records()
        if p.play is not None:
            recs.setdefault(p.summon.attack, {})
            recs[p.summon.attack] = recs[p.summon.attack] | {"effect": p.play}
        for idx, fields in recs.items():
            rec = out[attack.RECORD * idx:attack.RECORD * (idx + 1)]
            for k, v in fields.items():
                attack.put(rec, k, v)
            out[attack.RECORD * idx:attack.RECORD * (idx + 1)] = rec
    return bytes(out)


def transparent(blob: bytearray, offset: int) -> None:
    """Every texel of the TIM at offset becomes colour 0x0000, which the PS1
    never draws: all CLUT entries for 4/8bpp, all pixels for 16bpp."""
    tim = Tim.parse(bytes(blob), offset)
    if tim.clut_off is not None:
        o = offset + tim.clut_off
        blob[o:o + 2 * tim.clut_w * tim.clut_h] = bytes(2 * tim.clut_w * tim.clut_h)
    elif tim.bpp == 16:
        o = offset + tim.img_off
        blob[o:o + 2 * tim.width * tim.height] = bytes(2 * tim.width * tim.height)
    else:
        raise ValueError(f"TIM at {offset:#x}: {tim.bpp}bpp without a palette can't be made transparent")


def file_edits(patches: list[Patch]) -> dict[str, list[tuple[str, object]]]:
    """MAGIC/ path -> [(kind, arg)] for the textures and models to change."""
    edits: dict[str, list] = {}
    for p in patches:
        files = [f for f in p.summon.files if f in MODEL_AT]
        if p.hide:
            for f in files:
                edits.setdefault(f"MAGIC/{f}", []).append(("hide", None))
        for f, gltf in p.gltf.items():
            edits.setdefault(f"MAGIC/{f}", []).append(("gltf", gltf))
        for r in p.replace:
            edits.setdefault(r.path, []).append(("png", r))
        for path, part, off in p.transparent:
            edits.setdefault(path, []).append(("transparent", (part, off)))
        for rc in p.recolour:
            edits.setdefault(rc.path, []).append(("recolour", rc))
        for ps in p.paste:
            edits.setdefault(ps.path, []).append(("paste", ps))
        if p.colours:
            edits.setdefault(f"MAGIC/{EFFECT_FILES[p.summon.index][0]}", []).append(("colours", p.colours))
        if p.rock_mesh:
            edits.setdefault("MAGIC/KNIGHTS.BIN", []).append(("rock_mesh", (p.rock_mesh, p.rock_count, p.rock_interval)))
        if p.low_shot:
            edits.setdefault("MAGIC/KNIGHTS.BIN", []).append(("low_shot", None))
        if p.final_shot:
            edits.setdefault("MAGIC/KNIGHTS.BIN", []).append(("final_shot", None))
        if not p.screen_flash:
            edits.setdefault("MAGIC/KNIGHTS.BIN", []).append(("skip_screen_fades", None))
        if p.backdrops:
            edits.setdefault(f"MAGIC/{EFFECT_FILES[p.summon.index][0]}", []).append(("backdrops", p.backdrops))
    return edits


def paste(blob: bytearray, r: Paste) -> None:
    """Write the indexed PNG's palette indices over the TIM's texels from `r.at` (4 or 8 bits a texel)."""
    import numpy as np
    from PIL import Image
    tim = Tim.parse(bytes(blob), r.offset)
    if tim.bpp not in (4, 8):
        raise ValueError(f"{r.name}: a {tim.bpp}bpp TIM has no palette indices to paste")
    art = Image.open(r.png)
    if art.mode != "P":
        raise ValueError(f"{r.png.name}: must be an indexed (palette) PNG")
    x0, y0 = r.at
    if x0 + art.width > tim.width or y0 + art.height > tim.height:
        raise ValueError(f"{r.png.name}: {art.width}x{art.height} at {x0},{y0} runs off the {tim.width}x{tim.height} TIM")
    px = np.asarray(art, np.uint8)
    if int(px.max()) >= 1 << tim.bpp:
        raise ValueError(f"{r.png.name}: index {int(px.max())} in a {tim.bpp}bpp TIM (0-{(1 << tim.bpp) - 1})")
    o = r.offset + tim.img_off
    if tim.bpp == 8:
        for y in range(art.height):
            a = o + (y0 + y) * tim.width + x0
            blob[a:a + art.width] = px[y].tobytes()
        return
    stride = tim.width // 2
    rows = np.frombuffer(bytes(blob[o:o + stride * tim.height]), np.uint8).reshape(tim.height, stride)
    texels = np.empty((tim.height, tim.width), np.uint8)
    texels[:, 0::2], texels[:, 1::2] = rows & 15, rows >> 4          # the low nibble is the left texel
    texels[y0:y0 + art.height, x0:x0 + art.width] = px
    blob[o:o + stride * tim.height] = (texels[:, 0::2] | (texels[:, 1::2] << 4)).tobytes()


def replace_knights_rocks(blob: bytearray, source: Path, count: int, interval: int = 1) -> None:
    """Install a mesh for the ninth knight and schedule the requested projectile count."""
    from .battlemodel import Mesh
    start, end = 0x1B4C0, 0x1BB24
    spawn = 0x96C8  # slti v0,v0,10 in the particle emitter
    if zlib.crc32(blob[start:end]) != 0x82fc3c8b or blob[spawn:spawn + 4] != bytes.fromhex("0a004228"):
        raise ValueError("unrecognized KNIGHTS.BIN rock mesh or emitter")
    data = source.read_bytes()
    if not 20 <= len(data) <= end - start:
        raise ValueError(f"{source.name} does not fit the Knights rock mesh slot")
    mesh, used = Mesh.parse(data, 0)
    if used != len(data) or not mesh.polys or any(max(p.v) >= len(mesh.vertices) for p in mesh.polys):
        raise ValueError(f"{source.name} has an invalid rock mesh")
    if interval != 1:
        # Gate allocations on the low bits of the emitter's tick counter. Keep the
        # original count increment, RNG and projectile flight code on each emitted tick.
        gate = 0x944C
        original = struct.pack("<4I", 0x34110100, 0x12200097, 0, 0x3C131062)
        if blob[gate:gate + 16] != original:
            raise ValueError("unrecognized KNIGHTS.BIN debris timing")
        struct.pack_into("<4I", blob, gate,
                         0x96910002,                # lhu s1,2(s4)   (tick)
                         0x3C131062,                # lui s3,0x1062  (existing RNG helper constant)
                         0x32310000 | (interval - 1),  # andi s1,s1,mask
                         0x16200095)                # bnez s1,0x96b0 (advance tick)
    blob[start:end] = data.ljust(end - start, b"\0")
    blob[spawn] = 1 + (count - 1) * interval


# The finale's audio task counts 15 ticks per second from the giant's entrance.
# The first voice uses the shot from MTCRL_3's cliff flashback. Clear the two
# accompanying voices so the stock sword chord doesn't ring under the shot.
KOTR_SHOT = {0xE674: (0x34040005, 0x3404006E), 0xE678: (0x340502CF, 0x34050112),
             0xE67C: (0x340602D0, 0x34060000), 0xE688: (0x340702D1, 0x34070000)}


# Stop four schedules its two voices in the same overlay audio task as the finale.
KOTR_LOW_SHOT = {0xDE50: (0x34040023, 0x34040037), 0xDE54: (0x340502BA, 0x34050112),
                 0xDE58: (0x340602BB, 0x34060000)}


def _knights_sound(blob, words, stop):
    for off, (old, new) in words.items():
        if struct.unpack_from("<I", blob, off)[0] not in (old, new):
            raise ValueError(f"unrecognized KNIGHTS.BIN {stop} sound at {off:#x}")
    for off, (_, word) in words.items():
        struct.pack_into("<I", blob, off, word)


def low_shot_sound(blob):
    _knights_sound(blob, KOTR_LOW_SHOT, "fourth stop")


def finale_sound(blob):
    _knights_sound(blob, KOTR_SHOT, "finale")


def finale_damage(disc, *, verify=False):
    """Boost only the final HP result, before FF7 clamps, applies and displays it."""
    from . import battlecode as bc
    # Free gap between Double Dip's tint (ends at 0x800D2288) and its input hook.
    at = 0x800D2290
    site = 0x800AC04C
    code = bc.assemble([
        ("nop",),                                        # load delay for flags in the jump slot
        ("andi", "t0", "v0", 5),                          # healing or MP
        ("bne", "t0", "zero", "done"), ("lw", "t0", (0x28, "a0")),
        ("ori", "t1", "zero", 3),                         # resolved command = Summon
        ("bne", "t0", "t1", "done"), ("lw", "t0", (0x2c, "a0")),
        ("ori", "t1", "zero", 71),                        # Reality Tour's attack record
        ("bne", "t0", "t1", "done"), ("lw", "t0", (0xfc, "a0")),
        ("ori", "t1", "zero", 13),
        ("bne", "t0", "t1", "done"), ("lw", "t0", (0xb0, "a0")),
        ("ori", "t1", "zero", 1),                         # final pass over the target mask
        ("bne", "t0", "t1", "done"), ("lw", "t0", (0x214, "a0")),
        ("nop",), ("blez", "t0", "done"), ("nop",),       # preserve misses and immunity
        ("sw", "v1", (0x214, "a0")),                      # the battle's actual HP cap
        "done", ("j", site + 8), ("nop",)
    ], at)
    edits = [(bc.DEBUG_STUB, bytes(8), bc.assemble([("jr", "ra"), ("nop",)], bc.DEBUG_STUB)),
             (at, bytes(len(code)), code),
             (site, bytes.fromhex("000000002002828c"),
              bc.assemble([("j", at), ("lw", "v0", (0x220, "a0"))], site))]
    module = disc.module(BATTLE_X)
    for addr, old, new in edits:
        offset = addr - bc.BASE
        if bytes(module[offset:offset + len(old)]) not in (old, new):
            raise ValueError(f"unrecognized BATTLE.X finale hook at {addr:#x}")
    if not verify:
        for addr, _, new in edits:
            disc.patch_module(BATTLE_X, addr - bc.BASE, new, "Reality Tour final shot")


def check_knights_screen_fades(blob: bytes | bytearray) -> None:
    for off, signature in KOTR_SCREEN_FADES.items():
        if blob[off:off + 8] != struct.pack("<II", *signature):
            raise ValueError(f"KNIGHTS.BIN has an unrecognized screen fade at {off:#x}")


def apply_backdrops(blob: bytearray, backdrops: dict[int, dict[str, tuple[int, ...]]]) -> None:
    """Write each [[effect.backdrops]] entry's fields into its record of KNIGHTS.BIN."""
    for rec, fields in backdrops.items():
        o = KOTR_BACKDROPS - OVERLAY + KOTR_BACKDROP * rec
        for key, vals in fields.items():
            off, fmt = BACKDROP_FIELDS[key]
            struct.pack_into(fmt, blob, o + off, *vals)


def apply_colours(blob: bytearray, colours: list[EffectColour]) -> None:
    """Write each [[effect.colours]] entry's R G B over FF7's at its address (the 4th byte,
    padding, stays). The overlay keeps its size and every other byte."""
    for c in colours:
        o = c.at - OVERLAY
        if tuple(blob[o:o + 3]) != c.was:
            raise ValueError(f"effect colour at {c.at:#x}: the file holds #{bytes(blob[o:o + 3]).hex()}, "
                             f"not FF7's #{bytes(c.was).hex()}")
        blob[o:o + 3] = bytes(c.value())


def edit_file(path: str, data: bytes, ops: list[tuple[str, object]], log=print) -> tuple[bytes, list[str]]:
    """One MAGIC/ file (`data`, as it is on the disc) with a summon's edits (`file_edits`)
    applied; returns the packed file and what was done. The build applies it to FF7's
    bytes; so does `fs7 summons record` (fs7.cameos), whatever the build it patches holds."""
    from .battlemodel import import_gltf
    c = textures.Container(path, data)
    file = path.split("/", 1)[1]
    what = []
    for kind, arg in ops:
        if kind == "png":
            textures.apply(c, arg)
            what.append("texture")
        elif kind == "transparent":
            part, off = arg
            transparent(c.part(part), off)
            what.append("transparent texture")
        elif kind == "recolour":
            recolour(c.part(arg.part), arg.offset, arg.rows, arg.ramp, arg.mix, arg.opaque, arg.cut, arg.colours)
            what.append("recoloured texture")
        elif kind == "paste":
            paste(c.part(arg.part), arg)
            what.append("pasted texture")
        elif kind == "colours":
            apply_colours(c.part(""), arg)
            what.append(f"{len(arg)} effect colours")
        elif kind == "rock_mesh":
            replace_knights_rocks(c.part(""), *arg)
            what.append("replaced rock debris")
        elif kind == "low_shot":
            low_shot_sound(c.part(""))
            what.append("RoboCop gunshot")
        elif kind == "final_shot":
            finale_sound(c.part(""))
            what.append("final gunshot")
        elif kind == "skip_screen_fades":
            blob = c.part("")
            check_knights_screen_fades(blob)
            for off in KOTR_SCREEN_FADES:
                struct.pack_into("<I", blob, off, 0)
            what.append("disabled screen fades")
        elif kind == "backdrops":
            apply_backdrops(c.part(""), arg)
            what.append(f"{len(arg)} backdrop records")
        else:
            part = "decoded" if file.endswith(".LZS") else ""
            blob = bytes(c.part(part))
            slot = model_slot(file, blob)
            if kind == "hide":
                blob = hide_model(slot, blob)
                what.append("creature hidden")
            else:
                model, rep = import_gltf(load_model(slot, blob), arg)
                for w in rep.warnings:
                    log(f"warning: {file}: {w}")
                blob = encode_model(slot, blob, model)
                what.append("creature model")
            c.part(part)[:] = blob
    return c.pack(), list(dict.fromkeys(what))


def build(disc, kernel, mod: Path, log=print) -> list[str]:
    """Apply mod/summons to `kernel` (attack records) and the MAGIC/ files on
    `disc`. Returns notes for the build log."""
    patches, problems = load(mod)
    if problems:
        raise ValueError("mod/summons: " + "; ".join(problems))
    if not patches:
        return []
    if any(p.final_shot for p in patches):
        finale_damage(disc)
    notes = []
    table = kernel.sections[KERNEL_ATTACKS].raw
    new = apply_records(table, patches)
    if new != table:
        kernel.replace(KERNEL_ATTACKS, new)
        notes.append(f"{sum(1 for p in patches if p.records() or p.play is not None)} summon records")
    for path, ops in sorted(file_edits(patches).items()):
        data = disc.read(path)
        packed, what = edit_file(path, data, ops, log)
        if packed != data:
            disc.replace(path, packed, "summon: " + ", ".join(what))
    return notes


# -- checking in game (`fs7 summons cast`) ----------------------------------------
# Headless: give Cloud the summon's materia through the savemap, start the
# Guard Scorpion fight with the field engine's battle request, open Cameo,
# move to the summon's row and cast (docs/SUMMONS.md "Checking in game").

BATTLE = 324                    # scene 81 x 4: the Guard Scorpion, Cloud alone
ENEMY_HP = 0x800F5D04           # u16, the Guard Scorpion's HP in battle 324 (800 at the start)
MATERIA_SLOT = 0x44             # character record: weapon materia slot 1 (u32: id, 24-bit AP)
THUMB = (160, 120)


def probes(disc, files: list[str]) -> dict[str, list[tuple[int, bytes]]]:
    """64-byte samples of each file as it sits in RAM: an overlay's code (its
    texture sheet is overwritten once in VRAM), a companion's decoded bytes."""
    out = {}
    for f in files:
        data = disc.read(f"MAGIC/{f}")
        blob = lzss.decompress(data) if f.endswith(".LZS") else data
        spots = (0x40, 0x400, 0x800, 0xC00) if f.endswith(".BIN") else range(0x40, len(blob) - 64, max(64, len(blob) // 6))
        out[f] = [(o, blob[o:o + 64]) for o in spots if len(set(blob[o:o + 64])) > 8][:6]
    return out


def begin_cast(m, s: Summon, at_menu=None, battle: int = BATTLE) -> int:
    """From an idle field (fs7.emu.boot.Machine `m`): give Cloud the materia
    and 999 HP/MP, start `battle` (324: the Guard Scorpion), open Cameo, pick
    the summon's row and confirm on all enemies. Returns the Guard Scorpion's
    HP before the cast (meaningful in battle 324 only; fs7.cameos.enemy_hp
    reads any formation); `at_menu()` runs with the summon's row highlighted."""
    from .emu import ram as R
    rec = R.CHAR_RECORDS          # Cloud
    m.poke(rec + MATERIA_SLOT, struct.pack("<I", s.materia))
    for off in (0x2C, 0x30, 0x32, 0x38, 0x3A):    # HP, MP, base MP, max HP, max MP
        m.poke(rec + off, struct.pack("<H", 999))
    m.poke(R.REQUEST_ARG, struct.pack("<H", battle))
    m.poke(R.REQUEST, b"\x02")
    m.run(1200)                                    # battle up, Cloud's command menu open
    hp0 = m.u16(ENEMY_HP)
    for b in ["down", "down", "circle"] + ["down"] * s.index:   # Attack, Magic, Cameo; then its row
        m.run(6, b)
        m.run(20)
    if at_menu is not None:
        at_menu()
    m.run(6, "circle")
    m.run(30)
    m.run(6, "circle")                             # all enemies: confirm
    return hp0


def patch_creature(img: Path, file: str, gltf: Path) -> dict:
    """Import `gltf` as the creature of MAGIC/<file> on the disc image `img` (in
    place, as the build does: same slot, the file moved if it grows)."""
    from .battlemodel import import_gltf
    from .disc import Disc
    d = Disc.open(img, writable=True)
    try:
        path = f"MAGIC/{file}"
        data = d.read(path)
        c = textures.Container(path, data)
        part = "decoded" if file.endswith(".LZS") else ""
        blob = bytes(c.part(part))
        slot = model_slot(file, blob)
        model, rep = import_gltf(load_model(slot, blob), gltf)
        c.part(part)[:] = encode_model(slot, blob, model)
        packed = c.pack()
        if packed != data:
            d.replace(path, packed, "summon try: creature model")
        d.finish()
        return {"changed": rep.changed, "textures": rep.textures, "warnings": rep.warnings,
                "room": slot.end - slot.offset, "bytes": len(model.encode())}
    finally:
        d.close()


def cast(m, field_state: bytes, s: Summon, outdir: Path, frames: int, every: int,
         keep: list[int], look: dict[str, list[tuple[int, bytes]]] | None) -> dict:
    """Cast `s` from a field state (fs7.emu.boot.Machine `m`); returns the
    Guard Scorpion's HP before and after and, with `look`, when and where
    each file of the summon showed up in RAM."""
    from PIL import Image

    m.load_state(field_state)
    hp0 = begin_cast(m, s, lambda: m.shot(outdir / f"{s.key}-menu.png"))
    thumbs, found = [], {}
    for t in range(0, frames, 30):
        m.run(30)
        if t % every == 0:
            thumbs.append(Image.fromarray(m.frame).resize(THUMB))
        if t + 30 in keep:
            m.shot(outdir / f"{s.key}-{t + 30:05d}.png")
        if look:
            ram = m.ram().tobytes()
            for f, ps in look.items():
                hits = [(o, ram.find(p)) for o, p in ps if p in ram]
                if f not in found and ps and len(hits) >= max(1, 2 * len(ps) // 3):
                    o, at = hits[0]
                    found[f] = {"frame": t + 30, "loaded_at": hex(0x80000000 + at - o),
                                "samples": f"{len(hits)}/{len(ps)}"}
    cols = 8
    sheet = Image.new("RGB", (THUMB[0] * cols, THUMB[1] * ((len(thumbs) + cols - 1) // cols)))
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i % cols) * THUMB[0], (i // cols) * THUMB[1]))
    sheet.save(outdir / f"{s.key}-sheet.png")
    out = {"summon": s.ff7, "cameo": s.cameo, "enemy_hp_before": hp0, "enemy_hp_after": m.u16(ENEMY_HP)}
    if look is not None:
        out["files_in_ram"] = found
    return out


def cast_all(image: Path, chosen: list[Summon], outdir: Path, frames: int = 3600, every: int = 120,
             keep: list[int] = (), files: bool = False, log=print) -> dict:
    import json

    from . import config
    from .emu.boot import Machine
    outdir.mkdir(parents=True, exist_ok=True)
    disc = None
    if files:
        from .disc import Disc
        disc = Disc.open(config.base_bin(1))
    report = {}
    try:
        with Machine(image) as m:
            m.new_game()
            m.wait_field(116, 15000)
            m.run(60)
            state = m.save_state()
            for s in chosen:
                look = probes(disc, s.files) if disc else None
                report[s.key] = cast(m, state, s, outdir, frames, every, list(keep), look)
                log(json.dumps({s.key: report[s.key]}))
    finally:
        if disc is not None:
            disc.close()
    (outdir / "report.json").write_text(json.dumps(report, indent=1))
    return report


# -- command line (`fs7 summons`) ---------------------------------------------------

def colours_toml(s: Summon, blob: bytes) -> list[str]:
    """`fs7 summons info`: the summon's decoded effect colours as [[effect.colours]] tables."""
    known = EFFECT_COLOURS.get(s.index, {})
    if not known:
        return []
    timing = {b.at: f"; ticks (15/s) in {b.fade_in}, hold {b.hold}, out {b.fade_out}"
              for b in kotr_backdrops(blob)} if s.index == 15 else {}
    out = ["\n# its decoded colour constants (docs/SUMMONS.md): rgb = exact, tint = at FF7's brightness"]
    for at, (rgb, what) in known.items():
        out.append(f"[[effect.colours]]   # FF7 #{blob[at - OVERLAY:at - OVERLAY + 3].hex()}: {what}{timing.get(at, '')}")
        out.append(f'at = {at:#X}\ntint = "#{bytes(rgb).hex()}"'.replace("0X", "0x"))
    return out


def _record(kernel, idx: int) -> dict[str, int]:
    raw = kernel.sections[KERNEL_ATTACKS].raw
    return attack.decode(raw[attack.RECORD * idx:attack.RECORD * (idx + 1)])


def stats_toml(rec: dict[str, int]) -> list[str]:
    lines = []
    for k, v in rec.items():
        if k in attack.MASKS and k != "target":
            names = attack.mask_names(k, v)
            lines.append(f"{k} = {names!r}".replace("'", '"') + f"   # {v:#x}")
        else:
            lines.append(f"{k} = {v}")
    return lines


def _open(disc_no: int):
    import sys

    from . import config
    from .disc import Disc
    path = config.base_bin(disc_no)
    if not config.readable(path):
        sys.exit(f"fs7 summons: base disc {disc_no} not readable (make discs, or the NAS is not responding)")
    return Disc.open(path)


def _magic(disc, file: str) -> bytes:
    data = disc.read(f"MAGIC/{file}")
    return lzss.decompress(data) if file.endswith(".LZS") else data


def mod_creature(s: Summon, file: str | None = None) -> tuple[str, Path] | None:
    """(creature file, glTF) that mod/summons/ gives summon `s`, if any."""
    from . import config
    patches, _ = load(config.MOD)
    for p in patches:
        if p.summon.key == s.key:
            for f, g in sorted(p.gltf.items()):
                if file is None or f.split(".")[0] == file.upper().split(".")[0]:
                    return f, g
    return None


def try_(args) -> None:
    """`fs7 summons try NAME [--gltf F]`: the creature in game, next to the unpatched build (T088)."""
    import sys

    from .preview.ingame import SUMMON_FRAMES, try_summon
    if len(args.names) != 1:
        sys.exit("fs7 summons try: name one summon (choco-mog, Rusty, 0)")
    try:
        s = find(int(args.names[0]) if args.names[0].isdigit() else args.names[0])
        gltf, file = (Path(args.gltf) if args.gltf else None), args.file
        if gltf is None:
            hit = mod_creature(s, file)
            if hit is None:
                print(f"no --gltf and mod/summons gives {s.ff7} no creature: casting it as it is in the build")
            else:
                file, gltf = hit
        rep = try_summon(s.key, gltf, file, args.image, Path(args.out) if args.out else None, not args.no_compare,
                         args.frames or SUMMON_FRAMES)
    except (KeyError, ValueError, FileNotFoundError) as e:
        sys.exit(f"fs7 summons try: {e.args[0] if isinstance(e, KeyError) else e}")
    hp = rep["enemy_hp"]
    print(f"{rep['cameo']} ({rep['summon']}), {rep['file']}: {rep['frames']} frames captured; "
          + (f"{rep['frames_that_differ']} differ from the unpatched run" if rep["frames_that_differ"] is not None
             else "no comparison run") + f"; Guard Scorpion HP {hp['mod'][0]} -> {hp['mod'][1]}")
    if rep.get("warning"):
        print(f"WARNING: {rep['warning']}")
    print("  " + ", ".join(f"{k} {v}s" for k, v in rep["timings"].items()))
    print(f"  {rep['folder']}/sheet.png, try.mp4" + (", compare.mp4" if rep["frames_that_differ"] is not None else ""))


def cli(args) -> None:
    import sys

    from . import config
    from .kernel import Kernel
    if args.action == "cast":
        if not args.image:
            sys.exit("fs7 summons cast: --image out/<branch>/final-seinfeld-7-disc1.cue")
        try:
            chosen = [find(int(x) if x.isdigit() else x) for x in args.names] or SUMMONS
        except KeyError as e:
            sys.exit(f"fs7 summons: {e.args[0]}")
        from .tasks import channel
        out = Path(args.out) if args.out else config.OUT / channel() / "shots" / "summons"
        cast_all(Path(args.image), chosen, out, args.frames or 3600, args.every,
                 [int(x) for x in args.keep.split(",") if x], args.files)
        print(f"shots and report.json in {out}")
        return
    if args.action == "try":
        try_(args)
        return
    if args.action == "record":
        from .cameos import cli as record_cli
        record_cli(args)
        return
    disc = _open(args.disc)
    try:
        kernel = Kernel(disc.read("INIT/KERNEL.BIN"))
        if args.action == "list":
            table = effect_table(disc)
            for s in SUMMONS:
                r = _record(kernel, s.attack)
                elements = ",".join(attack.mask_names("elements", r["elements"])) or "-"
                print(f"{s.index:2} {s.ff7:20} {s.cameo:13} attack {s.attack:3} materia {s.materia:#04x} "
                      f"MP {r['mp']:3} power {r['power']:3} {elements:15} effect {r['effect']:2} "
                      f"{table[s.index]} + {len(s.files) - 1} more")
            return
        if not args.names:
            sys.exit("fs7 summons: name a summon (FF7 name, Cameo or 0-15; `fs7 summons list`)")
        for name in args.names:
            s = find(int(name) if name.isdigit() else name)
            if args.action == "info":
                print(f"# {s.ff7} = {s.cameo}: attack {s.attack}, materia {s.materia:#04x}, "
                      f"effect ids {', '.join(map(str, s.effects))}")
                rec = _record(kernel, s.attack)
                print(f'summon = "{s.key}"\n\n[effect]\nplay = "{EFFECT_NAMES.get(rec["effect"], rec["effect"])}"'
                      f'   # effect id {rec["effect"]}\n\n[stats]')
                print("\n".join(stats_toml({k: v for k, v in rec.items() if k != "effect"})))
                if s.alternate is not None:
                    print("\n[alternate]   # attack", s.alternate)
                    print("\n".join(stats_toml(_record(kernel, s.alternate))))
                for f in s.files:
                    blob = _magic(disc, f)
                    print(f"\n# MAGIC/{f}{' (decoded)' if f.endswith('.LZS') else ''}: {len(blob)} bytes")
                    for a, b, what in layout(f, blob):
                        print(f"#   {a:#07x}-{b:#07x}  {what}")
                    if f == EFFECT_FILES[s.index][0]:
                        print("\n".join(colours_toml(s, blob)))
            elif args.action == "export":
                from .battlemodel import export
                out = Path(args.out) if args.out else config.WORK / "extract" / "summons" / s.key
                for f in s.files:
                    if f in MODEL_AT:
                        blob = _magic(disc, f)
                        print(export(load_model(model_slot(f, blob), blob), out / f.split(".")[0], weapon=None))
    except (KeyError, ValueError) as e:
        sys.exit(f"fs7 summons: {e.args[0] if isinstance(e, KeyError) else e}")
    finally:
        disc.close()
