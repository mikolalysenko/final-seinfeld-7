"""Open a disc image and replace files, relocating them when they outgrow
their slot.

FF7 finds files through its own (LBA, size) tables, not the ISO directory:

* plain tables in the boot executable and INIT/YAMADA.BIN
* the field file table inside FIELD/FIELD.BIN (gzip), 3 records per map,
  and its table of the party models (FIELD/*.BCX) and FIELD.TDB
* the battle file table inside BATTLE/BATTLE.X (gzip): stages, battle models
  and MAGIC/ effects as (LBA, size rounded up to whole sectors)
* the menu table in the boot executable: the MENU/*.MNU overlays and the
  MENU/*.TIM portraits, also as (LBA, size rounded up to whole sectors) (T014)

Fixed-size data inside those two gzip modules (menu labels, say) is
patched in their decoded copy with `Disc.patch_module`, so it shares the
table write-back below instead of re-gzipping the module a second time.

`Disc.replace` keeps a file where it is when it fits (zero padded to its
old size, so tables stay valid), grows it into its last sector's slack when
the tables can be updated, and otherwise moves it to free sectors and
rewrites every table record plus the ISO directory. Call `finish()` before
closing: it re-gzips FIELD.BIN and BATTLE.X when their tables or patched data
changed, which may relocate them through the executable's and YAMADA.BIN's
tables, then moves the postgap past any file that went beyond it.

Moved files go to the same sectors on every disc (T147). FF7 keeps the booted
disc's executable and YAMADA.BIN, file tables included, in RAM across a disc
change, so a file the three discs share must sit at the same sector with the
same size on each. Every disc allocates from MOVED_LBA up: disc 1's
MOVIE/NULL1MIN.DAT (a one-minute, all-zero pad that nothing references) and
past it; discs 2 and 3 end before MOVED_LBA (their own pads start at 308424
and 277346), so they grow to reach it. The discs of one build share a
`Layout`: a file one disc placed goes to the same place, zero padded to the
same size, on the next. `misplaced()` checks the built discs against each
other.

A file nothing points to (no table record found) cannot move, because the game
would never find it; such files must still fit.

Moving costs load time: the moved area is ~190,000-255,000 sectors past the
field files, a ~0.6 s seek each way. Files read alone near a free gap FF7
left go there first (`ZONES`, T488): FIELD.BIN and battle files between MENU/
and FIELD/. Files the game reads back to back
(`TOGETHER`: the party models and FIELD.TDB, read on every map load) therefore
move as one group in `finish()` (T185, docs/FORMATS.md "Map loads and seeks").
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

from .cdrom import (
    FORM1_DATA,
    SUBMODE_DATA,
    SUBMODE_EOF,
    SUBMODE_EOR,
    RawImage,
    make_empty,
    make_form1,
)
from .iso9660 import Entry, Iso

SPARE_FILE = "MOVIE/NULL1MIN.DAT"
POSTGAP = 150
MOVED_LBA = 314707            # where moved files start on every disc: disc 1's SPARE_FILE, the first sector
                              # past every file on all three discs (T147; tests/test_disc.py checks it)
EXE_TABLE = 0x394FC           # the executable's file table: 16 x (LBA, size), resident from boot
EXE_RECORDS = 16
MENU_TABLE = 0x39768          # the executable's menu table (RAM 0x80048F68): 31 x (LBA, whole sectors in bytes)
MENU_RECORDS = 31             # for MENU/*.MNU and MENU/*.TIM, some files twice or three times (T014)
FIELD_MODULE = "FIELD/FIELD.BIN"
FIELD_TABLE = 239032          # offset of the field file table inside FIELD.BIN's gzip data
FIELD_TABLE_END = 264008
PARTY_TABLE = 0x3F08C         # (LBA, size) of the 9 party BCX files and FIELD.TDB, same on all discs
PARTY_FILES = ("CLOUD.BCX", "EARITH.BCX", "BALLET.BCX", "TIFA.BCX", "RED.BCX", "CID.BCX", "YUFI.BCX",
               "KETCY.BCX", "VINCENT.BCX", "FIELD.TDB")
# Files the game reads back to back, which must stay near each other: a map load reads each party
# member's BCX on the map, then FIELD.TDB (after the map's MIM, DAT and BSX). FF7 keeps the ten in one
# run; with one of them moved to the end of the disc, every map load seeks there and back (~0.6 s
# each way in PCSX ReARMed; T185 measured +52 frames a map). So when one must move, all of them do.
TOGETHER = (tuple(f"FIELD/{f}" for f in PARTY_FILES),)
BATTLE_MODULE = "BATTLE/BATTLE.X"
BATTLE_DIRS = ("ENEMY", "STAGE", "MAGIC/", "SNOVA/")   # files the battle module loads by its own table
HIGHWAY_MODULE = "MINI/HIGHWAY.BIN"
HIGHWAY_ASSETS = ("MINI/H_TEX.BIN", "MINI/H_KAWAI.BIN", "MINI/H_XBIN.BIN")
HIGHWAY_TABLE = 0x14238
GZIP_MODULES = (BATTLE_MODULE, FIELD_MODULE, HIGHWAY_MODULE)            # 8-byte header, then one gzip member
# Free sectors near the files they are read with, used before the end of the disc (T488). Between MENU/ (ends
# 54,221) and FIELD/'s directory extent (54,900) FF7 leaves 679 zero sectors on all three discs, at the same LBAs
# (tests/test_disc_layout.py checks they are zero and outside every file and directory). A file read alone from
# a field or a battle seeks there instead of ~190,000-285,000 sectors to the end of the disc and back (~0.5 s each
# way in PCSX ReARMed's sled-seek model, more on a real drive): FIELD.BIN, re-read on every return to the field,
# keeps the first 69 sectors to itself (its own slot starts at 55,000); battle files (an ENEMY6 party model, a
# MAGIC/ effect) and menu overlays take the rest. (path prefixes, first LBA, end); first fit in order.
ZONES = ((("FIELD/FIELD.BIN",), 54221, 54290),
         (("ENEMY", "STAGE", "MAGIC/", "BATTLE/", "MENU/"), 54290, 54900))
# Room beside the field files (T488): `Disc.make_room_near_field` moves the shared files at the head of MOVIE/,
# which FF7 finds through tables in files (DSCHANGE.X's disc-change screens, ENDING.X's credits and opening,
# MINT/MOVIE_ID.BIN's in-memory sequences and the four Gold Saucer ropeway movies), to the end of the disc.
# Then the moved field files (the party models with FIELD.TDB first, then maps' BSX/DAT/MIM) sit within a
# short seek of the party models' own place instead of ~190,000 sectors away, so a map load seeks as FF7's
# does. Disc 3 keeps SNOVA/ at 127,101-127,671 and MOVIE/OVER.LZS stays at 128,000 (no table found for it).
NEAR_FIELD_MOVES = ("MOVIE/DISK1.LZS", "MOVIE/DISK2.LZS", "MOVIE/DISK3.LZS", "MOVIE/CHANGE0.LZS",
                    "MOVIE/CHANGE1.LZS", "MOVIE/CHANGE2.LZS", "MOVIE/CHANGE3.LZS", "MOVIE/CHANGE4.LZS",
                    "MOVIE/CHANGE5.LZS", "MOVIE/CHANGE6.LZS", "MOVIE/CHANGE7.LZS", "MOVIE/CHANGE8.LZS",
                    "MOVIE/STAFF.BIN", "MOVIE/STAFF2.BIN", "MOVIE/OPENING.BIN", "MOVIE/FSHIP2.BIN",
                    "MOVIE/FSHIP2N.BIN", "MOVIE/D_ROPEGO.MOV", "MOVIE/D_ROPEIN.MOV", "MOVIE/U_ROPEIN.MOV",
                    "MOVIE/U_ROPEGO.MOV")
FILE_TABLES = ("FIELD/DSCHANGE.X", "FIELD/ENDING.X")         # plain (LBA, size) records, 8-byte aligned
MOVIE_ID = "MINT/MOVIE_ID.BIN"                              # 20-byte records, the LBA first (per disc)
# Its last 1,024 sectors take the battle files the zone beside MENU/ has no room for (T492: a Snap! effect, read
# when cast): ~105,000 sectors from the battle files instead of ~290,000 to the end of the disc.
NEAR_ZONES = (((*(f"FIELD/{f}" for f in PARTY_FILES),), 126964, 127100),
              (("FIELD/",), 127672, 128000),
              (("FIELD/",), 128129, 135640),
              (ZONES[1][0], 135640, 136664))
# Battle and sound files that must move are placed at `finish()`, once, with their final content, battle files in
# read-priority order (T492). The build writes some of them more than once (a battle model, then its Snap! clips:
# RED13.LZS grew 58,984 -> 62,425 bytes; SOUND/INSTR.ALL got the Seinfeld samples, then the Snap! comedy cues),
# and placing each write as it came left the first slot wasted (29 sectors of the zone, 244 at the end of the
# disc). Bump order then decides who gets the 610 sectors beside MENU/ before the rest go to the end of the
# disc, so the files read with the most battles go first (`read_priority`). Until then `Disc.read` returns the
# pending content. FIELD/ files are not deferred: `finish()` moves the TOGETHER group by what already moved.
DEFERRED = (*ZONES[1][0], "SOUND/")
READ_BY_EVERY_BATTLE = ("BATTLE/", "STAGE1/CAMDAT", "ENEMY6/SEFFECT.LZS")    # path prefixes (T482)
# The boot's files, back to back near the start of the disc (T526). After the BIOS and SCUS, FF7's boot reads
# MINT/ and STARTUP/ (DISKINFO.CNF, MOVIE_ID.BIN, FIELD/ENDING.X at 126,889, SCEAP.LZS; the logo), then INIT/
# WINDOW.BIN (615), KERNEL.BIN (622), SOUND/INSTR.ALL (219), EFFECT.ALL (455), INSTR.DAT (480), ENDING.X again
# and MOVIE/OPENING.BIN (129,179) for the title. The mod grows KERNEL.BIN (11 -> 13 sectors) and INSTR.ALL
# (236 -> 245), so both went to the end of the disc, and make_room_near_field moves OPENING.BIN there: power-on
# -> title was 120 frames over FF7's (T497). SOUND/INSTR2.ALL and INSTR2.DAT (484-611, exe-table records 3 and
# 4; nothing seen loading them, T137) move to the end instead, and `finish()` writes BOOT_FILES from BOOT_ZONE's
# start in that order, each with its final content, up to INIT/'s directory at 613; OPENING.BIN goes to the
# first of BOOT_NEAR's zones with room after the files the build placed there (beside ENDING.X: a short seek,
# as on FF7's disc). ENDING.X stays put: the boot reads it first among MINT/ and STARTUP/. The sizes are the
# build's (Layout) and OPENING.BIN's slot is remembered (Layout.boot), so the LBAs match on all three discs.
BOOT_ZONE = (219, 613)
BOOT_OUT = ("SOUND/INSTR2.ALL", "SOUND/INSTR2.DAT")
BOOT_FILES = ("INIT/KERNEL.BIN", "SOUND/INSTR.ALL", "SOUND/EFFECT.ALL", "SOUND/INSTR.DAT")
BOOT_ZONE_FILES = ("SOUND/INSTR.ALL", "SOUND/EFFECT.ALL", "SOUND/INSTR.DAT", *BOOT_OUT)   # FF7's, in the zone
BOOT_MOVIE = "MOVIE/OPENING.BIN"
BOOT_NEAR = (NEAR_ZONES[0], NEAR_ZONES[2])      # after the party models (133 sectors from ENDING.X), else after
                                                # the moved maps (< 7,200 sectors: no sled seek)


def read_priority(path: str) -> int:
    """Which moved battle files get the zone beside MENU/ first (lower first; docs/FORMATS.md "Battle loads and
    seeks"): 0 what every battle reads (BATTLE.X, SCENE.BIN's block, the CAMDATs, SEFFECT); 1 a party member's
    battle model (every battle with them in the party); 2 the other stage and enemy files (battles on that stage
    or with that enemy); 3 MAGIC/ effects and a party member's limit forms (read when cast, mid-battle; the
    drive is idle then, so a long seek shows as a pause rather than a longer load); 4 the rest (menu overlays)."""
    from .battleanims import PARTY_SETUP
    name = path.rsplit("/", 1)[-1].removesuffix(".LZS")
    if path.startswith(READ_BY_EVERY_BATTLE):
        return 0
    if path.startswith("ENEMY6/") and name in PARTY_SETUP:
        return 1
    if path.startswith(("STAGE", "ENEMY")) and not path.startswith("ENEMY6/"):
        return 2
    if path.startswith(("MAGIC/", "SNOVA/", "ENEMY6/")):
        return 3
    return 4


def _in_menu_table(offset: int) -> bool:
    return MENU_TABLE <= offset < MENU_TABLE + 8 * MENU_RECORDS


class DoesNotFit(ValueError):
    pass


class DiscsDisagree(ValueError):
    """The built discs place a file they share differently (T147)."""


@dataclass
class Change:
    path: str
    old_size: int
    new_size: int
    note: str = ""
    moved_to: int | None = None     # new LBA when the file was relocated

    @property
    def headroom(self) -> int:
        return self.old_size - self.new_size


@dataclass
class Ref:
    kind: str            # "plain" (exe / YAMADA), "menu" (exe menu table), "field", "battle" or "highway"
    table: str | None
    offset: int


@dataclass
class Layout:
    """Where moved files go, shared by the discs of one build (T147).

    `slots`: where a file went and the size its table records give, so the
    next disc puts it there too (zero padded to that size). `sizes`: sizes an
    earlier pass found on some disc (`fs7.build.build_all`): every disc grows
    the file to at least that, so all of them place it alike."""
    start: int = MOVED_LBA
    sizes: dict[str, int] = field(default_factory=dict)
    slots: dict[str, tuple[int, int]] = field(default_factory=dict)
    next: int = 0
    zones: tuple = ZONES
    zone_next: dict[int, int] = field(default_factory=dict)
    boot: dict[str, tuple[int, int]] = field(default_factory=dict)   # _pack_boot's slots: BOOT_OUT, BOOT_MOVIE (T526)

    def allocate(self, sectors: int, floor: int = 0, path: str = "", zone_floors: dict | None = None) -> int:
        """Sectors for `path`: in the first zone of `zones` its prefix matches with room (bump allocation from
        the zone's start, past `zone_floors[i]`), else from `start` up (past `floor`)."""
        for i, (prefixes, lo, hi) in enumerate(self.zones):
            if path.startswith(prefixes):
                lba = max(self.zone_next.get(i, lo), (zone_floors or {}).get(i, lo))
                if lba + sectors <= hi:
                    self.zone_next[i] = lba + sectors
                    return lba
        lba = max(self.next, self.start, floor)
        self.next = lba + sectors
        return lba

    def relocated(self, lba: int) -> bool:
        """`lba` is where moved files go (a zone or the end), not a place FF7 put a file."""
        return lba >= self.start or any(lo <= lba < hi for _, lo, hi in self.zones)


@dataclass
class Disc:
    image: RawImage
    iso: Iso
    changes: list[Change] = field(default_factory=list)
    layout: Layout = field(default_factory=Layout)
    _module: bytearray | None = None      # decompressed FIELD.BIN once read (module())
    _module_dirty: bool = False
    _battle: bytearray | None = None      # decompressed BATTLE.X once read (module())
    _battle_dirty: bool = False
    _highway: bytearray | None = None
    _highway_dirty: bool = False
    module_notes: dict[str, list[str]] = field(default_factory=dict)   # what patch_module changed, per module
    together: tuple[tuple[str, ...], ...] = TOGETHER                     # groups that move as one (finish())
    _pending: dict[str, tuple[bytes, list[str]]] = field(default_factory=dict)   # DEFERRED moves (finish())

    @classmethod
    def open(cls, path, writable: bool = False, layout: Layout | None = None) -> Disc:
        image = RawImage(path, writable=writable)
        try:
            iso = Iso(image)
        except BaseException:
            image.close()
            raise
        return cls(image, iso, layout=layout or Layout())

    def close(self) -> None:
        if self._pending:                  # finish() places them (and re-gzips the battle table that finds them)
            import warnings
            warnings.warn(f"{self.image.path}: closed without finish(); not written: {', '.join(self._pending)}")
        self.image.close()

    def read(self, path: str) -> bytes:
        """`path`'s content as written so far (a move still to place at finish() included)."""
        if path in self._pending:
            return self._pending[path][0]
        return self.iso.read(self.iso.find(path))

    def entry(self, path: str) -> Entry:
        return self.iso.find(path)

    # -- references ---------------------------------------------------------
    def table_refs(self, e: Entry) -> list[tuple[str, int]]:
        """(file, offset) of every (lba, size) record for `e` in the plain
        file tables we know about: the boot executable and INIT/YAMADA.BIN."""
        refs = []
        needle = e.lba.to_bytes(4, "little") + e.size.to_bytes(4, "little")
        tables = [x.path for x in self.iso.root.children if x.path.startswith(("SCUS_", "SLUS_"))]
        tables.append("INIT/YAMADA.BIN")
        for path in tables:
            blob = self.iso.read(self.iso.find(path))
            o = blob.find(needle)
            while o >= 0:
                if o % 4 == 0 and not (path != "INIT/YAMADA.BIN" and _in_menu_table(o)):
                    refs.append((path, o))
                o = blob.find(needle, o + 1)
        return refs

    def menu_refs(self, e: Entry) -> list[tuple[str, int]]:
        """(exe, offset) of every record for `e` in the executable's menu
        table (MENU_TABLE), which stores the size rounded up to whole sectors."""
        if not e.path.startswith("MENU/"):
            return []
        needle = e.lba.to_bytes(4, "little") + (e.sectors * FORM1_DATA).to_bytes(4, "little")
        refs = []
        for x in self.iso.root.children:
            if x.path.startswith(("SCUS_", "SLUS_")):
                table = self.iso.read(x)[MENU_TABLE:MENU_TABLE + 8 * MENU_RECORDS]
                refs += [(x.path, MENU_TABLE + o) for o in range(0, len(table) - 7, 8) if table[o:o + 8] == needle]
        return refs

    def field_module(self) -> bytearray:
        if self._module is None:
            blob = self.read(FIELD_MODULE)
            self._module = bytearray(zlib.decompressobj(31).decompress(blob[8:]))
        return self._module

    def battle_module(self) -> bytearray:
        if self._battle is None:
            blob = self.read(BATTLE_MODULE)
            self._battle = bytearray(zlib.decompressobj(31).decompress(blob[8:]))
        return self._battle

    def module(self, path: str) -> bytearray:
        """The decoded data of a gzip module (BATTLE.X or FIELD.BIN), shared
        with the file-table code."""
        if path == BATTLE_MODULE:
            return self.battle_module()
        if path == FIELD_MODULE:
            return self.field_module()
        if path == HIGHWAY_MODULE:
            if self._highway is None:
                self._highway = bytearray(zlib.decompressobj(31).decompress(self.read(path)[8:]))
            return self._highway
        raise ValueError(f"{path} is not a gzip module ({', '.join(GZIP_MODULES)})")

    def patch_module(self, path: str, offset: int, data: bytes, note: str = "") -> None:
        """Overwrite bytes in a gzip module's decoded data; `finish()` re-gzips it
        (relocating it if the new gzip outgrows its slot)."""
        module = self.module(path)
        if offset < 0 or offset + len(data) > len(module):
            raise DoesNotFit(f"{path}: patch at {offset}+{len(data)} past decoded end {len(module)}")
        if module[offset:offset + len(data)] == data:
            return
        module[offset:offset + len(data)] = data
        if path == HIGHWAY_MODULE:
            self._highway_dirty = True
        elif path == BATTLE_MODULE:
            self._battle_dirty = True
        else:
            self._module_dirty = True
        if note and note not in self.module_notes.setdefault(path, []):
            self.module_notes[path].append(note)

    def refs(self, e: Entry) -> list[Ref]:
        out = [Ref("plain", t, o) for t, o in self.table_refs(e)]
        out += [Ref("menu", t, o) for t, o in self.menu_refs(e)]
        if e.path in HIGHWAY_ASSETS:
            offset = HIGHWAY_TABLE + 8*HIGHWAY_ASSETS.index(e.path)
            needle = e.lba.to_bytes(4, "little") + e.size.to_bytes(4, "little")
            if self.module(HIGHWAY_MODULE)[offset:offset+8] == needle:
                out.append(Ref("highway", None, offset))
        if e.path.startswith(BATTLE_DIRS):
            module = self.battle_module()
            needle = e.lba.to_bytes(4, "little") + (e.sectors * FORM1_DATA).to_bytes(4, "little")
            o = module.find(needle)
            while o >= 0:
                if o % 4 == 0:
                    out.append(Ref("battle", None, o))
                o = module.find(needle, o + 1)
        if e.path.startswith("FIELD/") and e.path[6:] in PARTY_FILES:
            o = PARTY_TABLE + 8 * PARTY_FILES.index(e.path[6:])
            needle = e.lba.to_bytes(4, "little") + e.size.to_bytes(4, "little")
            if self.field_module()[o:o + 8] == needle:
                out.append(Ref("field", None, o))
        elif e.path.startswith("FIELD/") and e.path != FIELD_MODULE:
            module = self.field_module()
            needle = e.lba.to_bytes(4, "little") + e.size.to_bytes(4, "little")
            o = module.find(needle, FIELD_TABLE)
            while 0 <= o < FIELD_TABLE_END:
                if (o - FIELD_TABLE) % 8 == 0:
                    out.append(Ref("field", None, o))
                o = module.find(needle, o + 1)
        return out

    def _set_refs(self, path: str, refs: list[Ref], lba: int, size: int) -> None:
        record = lba.to_bytes(4, "little") + size.to_bytes(4, "little")
        for r in refs:
            if r.kind == "plain":
                self.patch(r.table, r.offset, record, f"table entry for {path}")
            elif r.kind == "menu":       # the menu table stores whole sectors too
                sectors = (size + FORM1_DATA - 1) // FORM1_DATA
                self.patch(r.table, r.offset, record[:4] + (sectors * FORM1_DATA).to_bytes(4, "little"),
                           f"menu table entry for {path}")
            elif r.kind == "highway":
                self.patch_module(HIGHWAY_MODULE, r.offset, record, "highway asset table")
            elif r.kind == "battle":     # the battle table stores whole sectors
                sectors = (size + FORM1_DATA - 1) // FORM1_DATA
                new = record[:4] + (sectors * FORM1_DATA).to_bytes(4, "little")
                self.patch_module(BATTLE_MODULE, r.offset, new, "battle file table")
            else:
                self.patch_module(FIELD_MODULE, r.offset, record, "field file table")

    # -- free space -----------------------------------------------------------
    def _allocate(self, sectors: int, path: str = "") -> int:
        """`sectors` free sectors for `path`: in its zone (ZONES) when there is room, else from the layout's
        area (MOVED_LBA up), past any file already there: a built image opened again keeps the files an
        earlier build moved (T070). Bump allocation only, with no going back into the pad, so every disc of a
        build hands out the same sectors."""
        start = self.layout.start
        entries = list(self.iso.entries())
        floor = max([e.lba + e.sectors for e in entries if e.path != SPARE_FILE and e.lba >= start], default=start)
        zone_floors = {i: max([e.lba + e.sectors for e in entries if lo <= e.lba < hi and e.path not in self._pending],
                              default=lo)
                       for i, (_, lo, hi) in enumerate(self.layout.zones)}
        return self.layout.allocate(sectors, floor, path, zone_floors)

    def _write_new(self, lba: int, data: bytes) -> int:
        self._fill_to(lba)
        sectors = max(1, (len(data) + FORM1_DATA - 1) // FORM1_DATA)
        raw = bytearray()
        for i in range(sectors):
            chunk = data[i * FORM1_DATA:(i + 1) * FORM1_DATA]
            last = i == sectors - 1
            raw += make_form1(lba + i, chunk, SUBMODE_DATA | (SUBMODE_EOF | SUBMODE_EOR if last else 0))
        self.image.write_sectors(lba, bytes(raw))
        return sectors

    def _fill_to(self, lba: int) -> None:
        """Empty sectors (like the postgap's) from the image's end up to `lba`:
        discs 2 and 3 end before MOVED_LBA."""
        chunk = 4096
        for at in range(self.image.sector_count, lba, chunk):
            self.image.write_sectors(at, b"".join(make_empty(i) for i in range(at, min(at + chunk, lba))))

    # -- writing --------------------------------------------------------------
    def replace(self, path: str, data: bytes, note: str = "", move: bool = False) -> Change:
        """Write `path`; `move` takes it out of its place even when it fits."""
        e = self.iso.find(path)
        if e.is_form2:
            raise ValueError(f"{path}: XA/Form 2 streams are not replaceable yet")
        old_size = e.size
        lba, size = self._place(e, len(data), move)
        pending = self._pending.pop(path, None)
        if pending and path in (*BOOT_FILES, BOOT_MOVIE) and self._boot_packs():   # waits for _pack_boot whatever its size: OPENING.BIN's
            self._pending[path] = (data, pending[1] + [note])   # old sectors already hold moved maps (T526)
            return Change(path, old_size, len(data), note + " (to move at finish)")
        if lba is None and (path.startswith(DEFERRED) or path in BOOT_FILES and self._boot_packs()):
            # to move: placed once, at finish() (_place_pending; the boot's files by _pack_boot)
            if not self.refs(e):
                raise DoesNotFit(f"{path}: new data is {len(data)} bytes, slot is {e.size} "
                                 f"({len(data) - e.size} over) and nothing in FF7's tables points "
                                 f"to it, so it cannot move")
            self._pending[path] = (data, (pending[1] if pending else []) + [note])
            return Change(path, old_size, len(data), note + " (to move at finish)")
        if (lba, size) == (e.lba, e.size):
            self._write_in_place(e, data, e.size)
            change = Change(path, old_size, len(data), note)
        else:
            refs = self.refs(e)
            if not refs:
                raise DoesNotFit(f"{path}: new data is {len(data)} bytes, slot is {e.size} "
                                 f"({len(data) - e.size} over) and nothing in FF7's tables points "
                                 f"to it, so it cannot move")
            if lba is None:
                lba = self._allocate((size + FORM1_DATA - 1) // FORM1_DATA, path)
            self.layout.slots[path] = (lba, size)
            if lba == e.lba:               # grow into the last sector's slack
                self._set_refs(path, refs, e.lba, size)
                self.iso.set_size(e, size)
                self._write_in_place(e, data, size)
                change = Change(path, old_size, len(data), note)
            else:                          # move to free sectors
                self._write_new(lba, data.ljust(size, b"\x00"))
                self._set_refs(path, refs, lba, size)
                self.iso.set_extent(e, lba, size)
                change = Change(path, old_size, len(data), note + f" (moved to LBA {lba})", lba)
        self.changes.append(change)
        return change

    def _place_pending(self) -> None:
        """Place the DEFERRED moves, each once with its final content, the files read with the most battles first
        (`read_priority`, then FF7's order), so they get the zone beside MENU/ before the rarely read ones."""
        pending, self._pending = self._pending, {}
        if self._boot_packs():           # _pack_boot places them, after the rest
            self._pending = {p: pending.pop(p) for p in (*BOOT_FILES, BOOT_MOVIE) if p in pending}
        for path in sorted(pending, key=lambda p: (read_priority(p), self.entry(p).lba)):
            data, notes = pending[path]
            e = self.entry(path)
            lba, size = self._place(e, len(data), move=True)
            if lba is None:
                lba = self._allocate((size + FORM1_DATA - 1) // FORM1_DATA, path)
            self.layout.slots[path] = (lba, size)
            old_size = e.size
            self._write_new(lba, data.ljust(size, b"\x00"))
            self._set_refs(path, self.refs(e), lba, size)
            self.iso.set_extent(e, lba, size)
            note = "; ".join(n for n in dict.fromkeys(notes) if n)
            self.changes.append(Change(path, old_size, len(data), note + f" (moved to LBA {lba})", lba))

    def _place(self, e: Entry, n: int, move: bool = False) -> tuple[int | None, int]:
        """(LBA, size) for `n` bytes of `e`: where an earlier disc of the build
        put it when that fits, else in place, in its last sector's slack, or
        (None: to allocate) in free sectors (always, with `move`). The size is
        what the tables will record; data shorter than it is zero padded."""
        want = max(n, self.layout.sizes.get(e.path, 0))
        slot = self.layout.slots.get(e.path)
        if move and slot and not self.layout.relocated(slot[0]):
            slot = None                    # grown in its own slack on a disc before: still to move
        if slot and want <= slot[1]:
            return slot
        if move and not self.layout.relocated(e.lba):
            return None, want
        if want <= e.size:
            return e.lba, e.size
        if want <= e.sectors * FORM1_DATA:
            return e.lba, want
        return None, want

    def _follow_layout(self, which) -> None:
        """Move each file `which(path)` selects to where the layout says (its
        slot, or at least its size from an earlier pass) if it isn't there:
        an earlier disc of the build changed it and this one didn't."""
        for path in sorted(p for p in set(self.layout.slots) | set(self.layout.sizes) if which(p)):
            try:
                e = self.iso.find(path)
            except KeyError:
                continue           # not on this disc
            if (e.lba, e.size) != self.layout.slots.get(path, (e.lba, e.size)) or \
                    e.size < self.layout.sizes.get(path, 0):
                self.replace(path, self.read(path), "placed as on the build's other discs")

    def moved(self, path: str) -> bool:
        """`path` sits where moved files go (a zone or MOVED_LBA up), not where FF7 put it."""
        return self.layout.relocated(self.iso.find(path).lba)

    def make_room_near_field(self) -> list[Change]:
        """Move NEAR_FIELD_MOVES to the end of the disc (raw sectors, headers re-addressed: Mode 2's EDC and ECC
        do not cover the address) and point their tables there, then let the layout use NEAR_ZONES. Same
        sectors on every disc of a build (the layout's slots). Idempotent on an image that already did it."""
        out = []
        if self.entry(NEAR_FIELD_MOVES[-1]).lba >= self.layout.start:   # (not moved(): its old place is a zone)
            self._near_zones()
            return out
        movie_id = self.read(MOVIE_ID) if self._has(MOVIE_ID) else b""
        boot = self._boot_packs()
        for path in sorted(NEAR_FIELD_MOVES, key=lambda p: self.entry(p).lba):
            e = self.entry(path)
            refs = self._file_table_refs(e, movie_id)
            if not refs:
                raise DoesNotFit(f"{path}: no table points to it, cannot move it to make room near FIELD/")
            if boot and path == BOOT_MOVIE:  # placed once, beside ENDING.X, by _pack_boot (T526)
                self._pending[path] = (self.read(path), [])
                self.image.write_sectors(e.lba, b"".join(make_empty(e.lba + i) for i in range(e.sectors)))
                continue
            slot = self.layout.slots.get(path)
            lba = slot[0] if slot and slot[1] == e.size else self._allocate(e.sectors, path)
            self.layout.slots[path] = (lba, e.size)
            self._fill_to(lba)
            for i in range(e.sectors):
                raw = bytearray(self.image.raw(e.lba + i))
                raw[12:15] = make_empty(lba + i)[12:15]                  # the header's BCD address
                self.image.write_sectors(lba + i, bytes(raw))
            for file, off, kind in refs:
                record = lba.to_bytes(4, "little") + (e.size.to_bytes(4, "little") if kind == "lbasize" else b"")
                self.patch(file, off, record, f"table entry for {path} (room near FIELD/)")
            old = e.lba
            self.iso.set_extent(e, lba, e.size)
            self.image.write_sectors(old, b"".join(make_empty(old + i) for i in range(e.sectors)))
            change = Change(path, e.size, e.size, f"moved to LBA {lba} to make room near FIELD/", lba)
            self.changes.append(change)
            out.append(change)
        self._near_zones()
        return out

    def _boot_packs(self) -> bool:
        """FF7's layout of the boot's files, so `_pack_boot` can pack them (not on test images)."""
        lo, hi = BOOT_ZONE
        return all(self._has(p) for p in (*BOOT_FILES, *BOOT_OUT, BOOT_MOVIE)) and not any(
            lo <= e.lba < hi and e.path not in (*BOOT_ZONE_FILES, *BOOT_FILES) for e in self.iso.entries())

    def _pack_boot(self) -> None:
        """Move BOOT_OUT to the end of the disc, write BOOT_FILES back to back from BOOT_ZONE's start in the boot's
        read order, then BOOT_MOVIE beside ENDING.X (BOOT_ZONE's comment), with their tables and directory
        records. Runs last in `finish()`, once every file has its final content and size: the ones that grew
        wait in `_pending` until here, so each is written once. An image opened again packs the same way."""
        if not self._boot_packs():
            self._place_pending()        # (nothing waited for it then)
            return
        lo, hi = BOOT_ZONE
        for path in BOOT_OUT:
            e = self.entry(path)
            if lo <= e.lba < hi:
                slot = self.layout.boot.get(path)
                lba = slot[0] if slot and slot[1] == e.size else self._allocate(e.sectors, path)
                self.layout.boot[path] = (lba, e.size)       # the same sectors on the build's other discs
                self._move(path, lba, "to make room for the boot")
        files = [(p, self.read(p), self._boot_size(p)) for p in BOOT_FILES]   # every byte read before any is written
        at, plan = lo, []
        for path, data, size in files:
            n = (size + FORM1_DATA - 1) // FORM1_DATA
            if at + n <= hi:
                plan.append((path, data, size, at))
                at += n
            elif path in self._pending or lo <= self.entry(path).lba < hi:     # must move, and not in here
                plan.append((path, data, size, self._allocate(n, path)))
        used = {s for _, _, size, lba in plan for s in range(lba, lba + (size + FORM1_DATA - 1) // FORM1_DATA)}
        for path, data, size, lba in plan:
            if path in self._pending or (lba, size) != (self.entry(path).lba, self.entry(path).size):
                self._move(path, lba, "with the boot's files", data, size, keep=used)
        for s in range(at, hi):
            self.image.write_sectors(s, make_empty(s))
        e = self.entry(BOOT_MOVIE)
        if BOOT_MOVIE in self._pending or e.lba >= self.layout.start:      # beside ENDING.X if a zone has room
            size = self._boot_size(BOOT_MOVIE)
            n = (size + FORM1_DATA - 1) // FORM1_DATA
            slot = self.layout.boot.get(BOOT_MOVIE)
            lba = slot[0] if slot and slot[1] == size else next(
                (z for z in (self._zone_room(zone, n) for zone in BOOT_NEAR) if z is not None), None)
            if lba is None and BOOT_MOVIE in self._pending:
                lba = self._allocate(n, BOOT_MOVIE)
            if lba is not None:
                self.layout.boot[BOOT_MOVIE] = (lba, size)
                self._move(BOOT_MOVIE, lba, "beside FIELD/ENDING.X for the boot", size=size)

    def _boot_size(self, path: str) -> int:
        """The size `path` gets: its own, or for one that waits in `_pending`, its new data's, at least the
        build's largest (Layout.sizes), so all three discs pack alike."""
        if path in self._pending:
            return max(len(self._pending[path][0]), self.layout.sizes.get(path, 0))
        return self.entry(path).size

    def _zone_room(self, zone: tuple, sectors: int) -> int | None:
        """`sectors` free sectors in `zone` (one of NEAR_ZONES) after everything placed there, or None."""
        _, lo, hi = zone
        i = self.layout.zones.index(zone) if zone in self.layout.zones else None
        floor = max([e.lba + e.sectors for e in self.iso.entries() if lo <= e.lba < hi and e.path not in self._pending],
                    default=lo)
        lba = max(floor, self.layout.zone_next.get(i, lo))
        if lba + sectors > hi:
            return None
        if i is not None:
            self.layout.zone_next[i] = lba + sectors
        return lba

    def _move(self, path: str, lba: int, why: str, data: bytes | None = None, size: int | None = None,
              keep: set = frozenset()) -> None:
        """Write `path` (its content, or `data`; zero padded to `size`) at `lba` as fresh Form 1 sectors, point
        every table record (exe, YAMADA, DSCHANGE.X/ENDING.X, MOVIE_ID.BIN) and its directory record there, and
        blank its old sectors (except those in `keep`; not for a file waiting in `_pending`, whose old place
        may already hold others)."""
        e = self.entry(path)
        pending = self._pending.pop(path, None)
        data = (pending[0] if pending else self.read(path)) if data is None else data
        size = e.size if size is None else size
        refs = self.refs(e)
        movie_id = self.read(MOVIE_ID) if self._has(MOVIE_ID) else b""
        table = self._file_table_refs(e, movie_id) if path.startswith("MOVIE/") else []
        if not refs and not table:
            raise DoesNotFit(f"{path}: no table points to it, cannot move it")
        old, n, old_size = e.lba, e.sectors, e.size
        self._write_new(lba, data.ljust(size, b"\x00"))
        if refs:
            self._set_refs(path, refs, lba, size)
        for file, off, kind in table:
            record = lba.to_bytes(4, "little") + (size.to_bytes(4, "little") if kind == "lbasize" else b"")
            self.patch(file, off, record, f"table entry for {path}")
        self.iso.set_extent(e, lba, size)
        if not pending:
            for s in range(old, old + n):
                if s not in keep and not lba <= s < lba + e.sectors:
                    self.image.write_sectors(s, make_empty(s))
        notes = "; ".join(x for x in dict.fromkeys(pending[1] if pending else []) if x)
        self.changes.append(Change(path, old_size, len(data), (notes + " " if notes else "") + f"(moved to LBA {lba} {why})", lba))

    def _near_zones(self) -> None:
        if NEAR_ZONES[0] not in self.layout.zones:
            self.layout.zones = tuple(self.layout.zones) + NEAR_ZONES

    def _file_table_refs(self, e: Entry, movie_id: bytes) -> list[tuple[str, int, str]]:
        """(file, offset, kind) of the records for `e` in FILE_TABLES ((LBA, size)) and MOVIE_ID (LBA)."""
        refs = []
        needle = e.lba.to_bytes(4, "little") + e.size.to_bytes(4, "little")
        for f in FILE_TABLES:
            if not self._has(f):
                continue
            blob = self.read(f)
            o = blob.find(needle)
            while o >= 0:
                if o % 8 == 0:
                    refs.append((f, o, "lbasize"))
                o = blob.find(needle, o + 1)
        for o in range(0, len(movie_id) - 19, 20):
            if movie_id[o:o + 4] == e.lba.to_bytes(4, "little"):
                refs.append((MOVIE_ID, o, "lba"))
        return refs

    def _keep_together(self) -> None:
        """When a file of a `together` group had to move, move the rest of the
        group after it, unchanged, so the game's back-to-back reads stay
        short seeks (T185: FIELD.TDB left behind cost a map load 30 frames)."""
        for group in self.together:
            present = [p for p in group if self._has(p)]
            moved = [p for p in present if self.moved(p)]
            if not moved:
                continue
            for p in present:
                if not self.moved(p):
                    self.replace(p, self.read(p), f"kept with {', '.join(q.split('/')[-1] for q in moved)}",
                                 move=True)

    def _has(self, path: str) -> bool:
        try:
            self.iso.find(path)
            return True
        except KeyError:
            return False

    def _write_in_place(self, e: Entry, data: bytes, size: int) -> None:
        capacity = e.sectors * FORM1_DATA
        buf = bytearray(self.image.read_form1(e.lba, capacity))
        buf[:size] = data.ljust(size, b"\x00")
        self.image.write_form1(e.lba, bytes(buf), e.sectors)

    def patch(self, path: str, offset: int, data: bytes, note: str = "") -> Change:
        """Overwrite bytes inside an uncompressed file."""
        blob = bytearray(self.read(path))
        if offset + len(data) > len(blob):
            raise DoesNotFit(f"{path}: patch at {offset}+{len(data)} past end {len(blob)}")
        blob[offset:offset + len(data)] = data
        return self.replace(path, bytes(blob), note)

    def finish(self) -> None:
        """Put files where an earlier disc of the build put them (when this
        disc did not already), write back the field and battle tables, then
        fix the postgap and volume size."""
        self._keep_together()                                  # may change the modules' tables
        self._follow_layout(lambda p: p not in GZIP_MODULES)   # may change the modules' tables
        self._place_pending()                                  # changes the battle module's table
        if self._highway_dirty:
            from .kernel import gzip_like
            original = self.read(HIGHWAY_MODULE)
            body = gzip_like(bytes(self._highway), original[8:])
            self._highway_dirty = False
            self.replace(HIGHWAY_MODULE, original[:8] + body, "; ".join(self.module_notes.get(HIGHWAY_MODULE, [])))
        if self._battle_dirty:
            from .kernel import gzip_like
            original = self.read(BATTLE_MODULE)
            body = gzip_like(bytes(self._battle), original[8:])
            self._battle_dirty = False
            self.replace(BATTLE_MODULE, original[:8] + body, "; ".join(self.module_notes.get(BATTLE_MODULE, [])))
        if self._module_dirty:
            from .kernel import gzip_like
            original = self.read(FIELD_MODULE)
            body = gzip_like(bytes(self._module), original[8:])
            self._module_dirty = False
            self.replace(FIELD_MODULE, original[:8] + body, "; ".join(self.module_notes.get(FIELD_MODULE, [])))
        self._follow_layout(lambda p: p in GZIP_MODULES)       # the ones this disc did not rewrite
        self._place_pending()                                  # BATTLE.X itself, if it had to move (it does not
                                                               # today: placed last, it would get what is left)
        self._pack_boot()
        end = max(e.lba + e.sectors for e in self.iso.entries())
        if end + POSTGAP > self.image.sector_count:     # a file went past the postgap: it follows them
            self._fill_to(end)
            self.image.write_sectors(end, b"".join(make_empty(end + i) for i in range(POSTGAP)))
            self.iso.set_volume_size(self.image.sector_count)


# -- the discs of a build against each other (T147) ---------------------------------
@dataclass
class Misplaced:
    """A file the built discs disagree on: `now` and `base` are disc -> (LBA,
    size) on the built and on FF7's discs (None: not on that built disc)."""
    path: str
    now: dict[int, tuple[int, int] | None]
    base: dict[int, tuple[int, int]]
    shared: bool               # FF7 has it at one place on every disc

    def __str__(self) -> str:
        def at(n):
            v = self.now[n]
            return f"disc {n}: missing" if v is None else f"disc {n}: LBA {v[0]} ({v[1]} bytes)"
        where = ", ".join(at(n) for n in sorted(self.now))
        if self.shared:
            return (f"{self.path} is not at the same place on every disc ({where}); FF7 keeps the booted "
                    f"disc's file tables in RAM across a disc change, so a file the discs share must sit at "
                    f"the same sector, with the same size, on each")
        was = ", ".join(f"disc {n}: LBA {v[0]}" for n, v in sorted(self.base.items()))
        return (f"{self.path} moved ({where}; FF7 has {was}): FF7 places it per disc, so it must stay "
                f"where FF7 put it")


def misplaced(built: dict[int, Iso], base: dict[int, Iso]) -> list[Misplaced]:
    """Files the built discs must agree on and don't. A file every one of
    FF7's discs holds at one place (LBA and size) must still be at one place,
    with one size, on every built disc; a file FF7 places per disc (movies,
    MINT/, the pad) must stay at that disc's LBA. Files on some discs only are
    free (their tables are the disc's own: SNOVA/ is in BATTLE.X)."""
    discs = sorted(built)
    was = {n: {e.path: (e.lba, e.size) for e in base[n].entries()} for n in discs}
    now = {n: {e.path: (e.lba, e.size) for e in built[n].entries()} for n in discs}
    out = []
    for path in sorted(set.intersection(*(set(was[n]) for n in discs))):
        b = {n: was[n][path] for n in discs}
        o = {n: now[n].get(path) for n in discs}
        if len(set(b.values())) == 1:
            if len(set(o.values())) != 1:
                out.append(Misplaced(path, o, b, True))
        elif any(o[n] is None or o[n][0] != b[n][0] for n in discs):
            out.append(Misplaced(path, o, b, False))
    return out


def resident_tables(d: Disc) -> bytes:
    """What FF7 keeps in RAM from the booted disc to find files: the
    executable's tables (EXE_TABLE, MENU_TABLE) and INIT/YAMADA.BIN."""
    exe = next(e for e in d.iso.root.children if e.path.startswith(("SCUS_", "SLUS_")))
    blob = d.iso.read(exe)
    return (blob[EXE_TABLE:EXE_TABLE + 8 * EXE_RECORDS] + blob[MENU_TABLE:MENU_TABLE + 8 * MENU_RECORDS]
            + d.read("INIT/YAMADA.BIN"))


def check_discs(built: dict[int, Disc], base: dict[int, Disc]) -> list[str]:
    """`misplaced` as messages, plus whether the resident tables match."""
    problems = [str(m) for m in misplaced({n: d.iso for n, d in built.items()},
                                          {n: d.iso for n, d in base.items()})]
    tables = {n: resident_tables(d) for n, d in built.items()}
    if len(set(tables.values())) > 1:
        first = min(tables)
        differ = [n for n in sorted(tables) if tables[n] != tables[first]]
        problems.append(f"the executable's file tables (0x{EXE_TABLE:X}, menus 0x{MENU_TABLE:X}) and INIT/YAMADA.BIN "
                        f"of disc {', '.join(map(str, differ))} differ from disc {first}'s; FF7 keeps the booted "
                        f"disc's copies across a disc change")
    return problems
