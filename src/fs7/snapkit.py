"""The attacker's animation inside a limit effect file (T315; docs/LIMITS.md "Snaps: custom animation").

Every party member's limit effect file (`MAGIC/*.BIN`, BATTLE.X's limit effect table) carries the
attacker's own body and weapon clips for that limit, in a small container of the battle-model kind:

    u32 N (16, or 17 in MRAIN and GARYU), N x u32 offset from the container's start (the first is 4 + 4N),
    then the sections back to back: entries 0-7 are body clips, 8-15 the weapon clips that go with
    them (a body clip i moves the weapon by clip 8 + i), entry 16 (when there) one more empty entry.
    An empty entry is a 4-byte section (FF7 leaves `30 1A 00 00` in them).

The battle plays them as the party model's body slots 44-51 (docs/FORMATS.md "Battle animation roles":
slots 42-51 of every party file are empty; Braver plays CLOUD's 44-47). Which of them play, in which
order and with what moves between, is the party model's own animation script for that limit (section 1
of `ENEMY6/<model>.LZS`, scripts 60-69; `scripts`). So a limit's choreography has two halves the mod
can rewrite: the clips here (any pose, any root path) and the script in the party member's model.

`Pack` reads and rewrites the container in place: the container may not grow (the data after it, the
effect's texture sheet, is addressed by the overlay's code), so new clips must fit the bytes FF7's
clips took together; `fit` drops rotation precision (key 0 -> 2 -> 4, 1/4096 -> 16/4096 of a turn) until
they do.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from . import battlemodel as bm

BODY_SLOTS = 8                 # entries 0-7 body, 8-15 weapon
FIRST_SLOT = 44                # entry i plays as the party model's body slot 44 + i
EMPTY = b"\0\0\0\0"
COUNTS = (16, 17)

# Where each party member's limit effect files hold their container (base disc 1, USA; found by
# `find`, checked by `Pack.parse`): file -> (offset, owner's battle model). Cloud's seven are the ones
# T315 maps; the others are found on demand.
KNOWN = {
    "BLAVER": 0x7A0, "KYOGIRI": 0x714, "HAKOU": 0x4EC0, "CLIMB": 0x4DFC,
    "MRAIN": 0x24384, "GARYU": 0x248D8, "BUSHIN2": 0x28A00,
}

# FF7 party key -> battle model whose skeleton the clips are for, and their limit effect files
OWNER_MODEL = {"cloud": "CLOUD", "barret": "BARRETT", "tifa": "TIFA", "aeris": "EARITH", "red_xiii": "RED13",
               "yuffie": "YUFI", "cait_sith": "KETCY", "vincent": "VINSENT", "cid": "CID"}


class PackError(ValueError):
    pass


@dataclass
class Pack:
    """The container at `at` in an effect file: its sections and the bytes it may use (`span`)."""
    at: int
    sections: list[bytes]
    span: int
    tracks: int = 0                      # the body clips' track count (bones + 1)
    body: dict[int, bm.Animation] = field(default_factory=dict)      # entry -> clip
    weapon: dict[int, bm.Animation] = field(default_factory=dict)    # body entry it goes with -> clip

    @classmethod
    def parse(cls, blob: bytes, at: int, tracks: int) -> "Pack":
        n = struct.unpack_from("<I", blob, at)[0]
        if n not in COUNTS:
            raise PackError(f"{at:#x}: {n} entries is not a limit animation container")
        offs = list(struct.unpack_from(f"<{n}I", blob, at + 4))
        if offs[0] != 4 + 4 * n or offs != sorted(offs):
            raise PackError(f"{at:#x}: the offsets do not start at {4 + 4 * n:#x} or are out of order")
        span = offs[-1] + 4                  # the last entry is always an empty one
        ends = offs[1:] + [span]
        secs = [bytes(blob[at + a:at + b]) for a, b in zip(offs, ends)]
        p = cls(at, secs, span, tracks)
        for i, s in enumerate(secs[:2 * BODY_SLOTS]):
            if len(s) <= 4:
                continue
            body = i < BODY_SLOTS
            try:
                a = bm.Animation.parse(s[:5 + struct.unpack_from("<H", s, 2)[0]], tracks if body else 1)
            except (bm.ModelError, struct.error) as e:
                raise PackError(f"{at:#x} entry {i}: not a {'body' if body else 'weapon'} clip ({e})") from None
            (p.body if body else p.weapon)[i if body else i - BODY_SLOTS] = a
        return p

    def encode(self) -> bytes:
        """The container with its sections (each padded to 4 bytes), exactly `span` bytes."""
        n = len(self.sections)
        head, body, at = [], b"", 4 + 4 * n
        for s in self.sections:
            s = s + b"\0" * (-len(s) % 4)
            head.append(at + len(body))
            body += s
        raw = struct.pack(f"<I{n}I", n, *head) + body
        if len(raw) > self.span:
            raise PackError(f"the clips need {len(raw)} bytes; the container holds {self.span}")
        return raw + b"\0" * (self.span - len(raw))

    def used(self) -> int:
        return 4 + 4 * len(self.sections) + sum(len(s) + (-len(s) % 4) for s in self.sections)

    def put(self, body: dict[int, bm.Animation], weapon: dict[int, bm.Animation]) -> None:
        """Replace clips by entry (0-7; a weapon clip by its body clip's entry); entries not named keep FF7's."""
        for i, a in body.items():
            if not 0 <= i < BODY_SLOTS:
                raise PackError(f"body entry {i} is not 0-{BODY_SLOTS - 1}")
            self.body[i] = a
            self.sections[i] = a.encode()
        for i, a in weapon.items():
            if not 0 <= i < BODY_SLOTS:
                raise PackError(f"weapon entry {i} is not 0-{BODY_SLOTS - 1}")
            self.weapon[i] = a
            self.sections[BODY_SLOTS + i] = a.encode()


def requantise(a: bm.Animation, key: int) -> bm.Animation:
    """`a` with its rotations rounded to steps of 1 << key (4096 a turn), the first frame wrapped to the
    half-turn range the 12 - key bits hold, the later frames moved with it, and every step between frames kept
    inside what 12 - key bits hold (at key 4 a half turn in one frame does not fit: it is taken a step short)."""
    if key == a.key:
        return a
    step = 1 << key
    most = ((1 << (11 - key)) - 1) * step               # the largest step the delta code holds
    wrap = [tuple((int(round(v / step)) * step + 2048) % 4096 - 2048 - v for v in r) for r in a.frames[0][1]]
    out, prev = [], None
    for pos, rots in a.frames:
        row = []
        for i, (r, w) in enumerate(zip(rots, wrap)):
            vals = []
            for k, (v, wv) in enumerate(zip(r, w)):
                q = int(round((v + wv) / step)) * step      # where it should be, at the new precision
                if prev is not None:
                    pv = prev[i][k]
                    q = pv + max(-most, min(most, q - pv))
                vals.append(q)
            row.append(tuple(vals))
        out.append((pos, row))
        prev = row
    return bm.Animation(key, out, len(out))


def fit(pack: Pack, body: dict[int, bm.Animation], weapon: dict[int, bm.Animation]) -> dict:
    """Put new clips in `pack` (FF7's stay in the entries not named) at the finest precision whose bytes fit its
    span: every clip at its own key, then the body clips at key 2, then the weapon clips too, then the body
    clips at key 4 (1/4096 -> 16/4096 of a turn). Returns what was chosen."""
    allb = {**pack.body, **body}
    allw = {**pack.weapon, **weapon}
    last = None
    for bk, wk in ((None, None), (2, None), (2, 2), (4, 2), (4, 4)):
        trial = Pack(pack.at, list(pack.sections), pack.span, pack.tracks, dict(pack.body), dict(pack.weapon))
        trial.put({i: a if bk is None or a.key >= bk else requantise(a, bk) for i, a in allb.items()},
                  {i: a if wk is None or a.key >= wk else requantise(a, wk) for i, a in allw.items()})
        if trial.used() <= pack.span:
            pack.sections, pack.body, pack.weapon = trial.sections, trial.body, trial.weapon
            return {"body_key": bk or 0, "weapon_key": wk or 0, "bytes": trial.used(), "span": pack.span}
        last = trial.used()
    raise PackError(f"the clips need {last} bytes at the coarsest precision (key 4); the container holds "
                    f"{pack.span}: shorten them or drop entries")


def find(blob: bytes, tracks: int) -> list[int]:
    """Offsets of every limit animation container in an effect file whose body clips have `tracks` tracks."""
    out = []
    for at in range(0, len(blob) - 0x48, 4):
        n = struct.unpack_from("<I", blob, at)[0]
        if n in COUNTS and struct.unpack_from("<I", blob, at + 4)[0] == 4 + 4 * n:
            try:
                p = Pack.parse(blob, at, tracks)
            except (PackError, struct.error):
                continue
            if p.body:
                out.append(at)
    return out


def pack_of(name: str, blob: bytes, tracks: int) -> Pack:
    """The container of effect file `name` (MAGIC/<name>.BIN): the known offset, else found."""
    stem = name.upper().removeprefix("MAGIC/").removesuffix(".BIN")
    if stem in KNOWN:
        return Pack.parse(blob, KNOWN[stem], tracks)
    hits = find(blob, tracks)
    if len(hits) != 1:
        raise PackError(f"MAGIC/{stem}.BIN: {len(hits)} animation containers for {tracks}-track clips")
    return Pack.parse(blob, hits[0], tracks)


# -- the party model's limit scripts (section 1) ------------------------------------------------------

LIMIT_SCRIPTS = range(60, 70)    # script 60 + n plays the party member's limit in slot n of the level (T100: 1-1 = 60)

SCRIPT_TABLE = 0x68              # section 1: a 0x68-byte header, then u32 offsets of the scripts (into the section)
PARTY_SCRIPTS = 74
END_POINTERS = range(0x24, 0x44, 4)   # eight header words that hold the section's length in every party file


def script_bytes(section1: bytes) -> list[bytes]:
    """Each script's byte code, up to and including its end byte (0xEE)."""
    from .battleanims import scripts
    return scripts(section1)


def with_scripts(section1: bytes, new: dict[int, bytes]) -> bytes:
    """Section 1 with scripts `new` {index: byte code ending in 0xEE} appended after the old ones and the
    table pointed at them; the old bytes stay where they are (other scripts may share or run into them).
    The header words that held the section's length are moved to the new length."""
    if not new:
        return bytes(section1)
    old = len(section1)
    out = bytearray(section1)
    for i, code in sorted(new.items()):
        if not 0 <= i < PARTY_SCRIPTS:
            raise ValueError(f"script {i} is not 0-{PARTY_SCRIPTS - 1}")
        if not code or code[-1] != 0xEE:
            raise ValueError(f"script {i} must end in 0xEE")
        struct.pack_into("<I", out, SCRIPT_TABLE + 4 * i, len(out))
        out += code
    out += b"\0" * (-len(out) % 4)
    for o in END_POINTERS:
        if struct.unpack_from("<I", section1, o)[0] == old:
            struct.pack_into("<I", out, o, len(out))
    return bytes(out)


# -- the effect's own meshes (T322) --------------------------------------------------------------------------

def meshes(blob: bytes) -> list[tuple[int, int, bm.Mesh]]:
    """Every battle-format mesh in an effect file (docs/FORMATS.md "Battle models": a vertex pool, then four
    polygon groups): (offset, its bytes, the mesh). Effects draw their rings, domes, rocks, pillars and streaks
    from these (Meteorain's rock is MRAIN 0x23C84, Omnislash's pillar BUSHIN2 0x262C8); a mesh found here can be
    replaced by any other that is no longer (`put_mesh`)."""
    out = []
    o = 0
    while o < len(blob) - 24:
        size = struct.unpack_from("<I", blob, o)[0]
        if 24 <= size <= 8 * 2000 and size % 8 == 0 and o + 4 + size < len(blob):
            try:
                m, end = bm.Mesh.parse(blob, o)
            except (bm.ModelError, struct.error, IndexError):
                m = None
            if (m is not None and len(m.polys) >= 4 and all(max(p.v) < len(m.vertices) for p in m.polys)
                    and all(struct.unpack_from("<h", blob, o + 10 + 8 * i)[0] == 0 for i in range(len(m.vertices)))):
                out.append((o, end - o, m))
                o = end
                continue
        o += 4
    return out


def put_mesh(blob: bytes, at: int, mesh: bm.Mesh) -> bytes:
    """`blob` with the mesh at `at` replaced by `mesh`, in place: the effect's code holds the old mesh's address
    and reads it by its counts, so the new one must take no more bytes; the rest of the old span is zeroed."""
    old, end = bm.Mesh.parse(blob, at)
    raw = mesh.encode()
    if len(raw) > end - at:
        raise PackError(f"the mesh at {at:#x} takes {end - at} bytes; the new one needs {len(raw)} "
                        f"({len(mesh.vertices)} vertices, {len(mesh.polys)} polygons): use fewer")
    out = bytearray(blob)
    out[at:end] = raw + bytes(end - at - len(raw))
    return bytes(out)
