"""Lil Jerry's Snap! props (T391): real things drawn in the effects that have no mesh for them.

SLDFANG.BIN (Sled Fang, 1-1, and Blood Fang, 2-1, share it) has no meshes at all, so the door of Fly the Coop and
the plate of Hot Wings are drawn by a small callback (`keyframed_prop`) on the effect's watchdog job (offset 0x0,
registered by the init at 0x3040, alive for the whole effect): it calls the job, then draws one of a few meshes at
a pose read from a per-frame table (`Track`) that Python writes, so the prop's whole performance (where, which
mesh, which way it is turned) is authored here, not in MIPS. Each entry stub (0x54: Sled Fang, 0x7C: Blood Fang)
calls the init through a shim that chooses the limit's table and restarts the frame counter. Everything lives in
the rebuilt clip container's tail (snaps `scratch`) and every patched instruction is checked against FF7's bytes
(fs7.snapcode `code`; docs/LIMITS.md "Solid props and attachment callbacks", "Lil Jerry's new set").

The drawing is elaine_props.draw_callback's: RotMatrix, the camera matrix 0x800FA63C, the render block at
0x1F800000 (flags 0x20: opaque, both faces, no depth-cue whitening) and the effect mesh drawer 0x800D29D4 into the
effect's own primitive buffer (its cursor at 0x801D4DC4, which the watchdog job resets every frame).
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

BASE = 0x801B0000

# SLDFANG.BIN (base disc), read in the disassembly
SLD_WATCHDOG = 0x0           # job: resets the primitive cursor each frame; retires when it is the last job
SLD_WATCHDOG_REG = 0x3040    # init: lui a0, 0x801b; addiu a0, a0, 0  (its registration)
SLD_INIT = 0x3028            # init(a0 targets, a1 caster, a2 0 = Sled Fang / 1 = Blood Fang)
SLD_STUB_SLED = 0x5C         # jal 0x801b3028 (delay slot: move a2, zero)
SLD_STUB_BLOOD = 0x84        # jal 0x801b3028 (delay slot: ori a2, zero, 1)
SLD_CASTER = 0x801D4DD4      # init's a1: the caster's actor index
SLD_PRIM = 0x801D4DC4        # the effect's primitive cursor

ACTOR_POS = 0x80151A4C       # actor position table (x, y, z halfwords), 0xB9C bytes an actor
BONE_POS = 0x800D3994        # (actor, bone, out s16[3]): a bone's world position
CAMERA = 0x800FA63C
ROT_MATRIX, COMP_MATRIX, SET_ROT, SET_TRANS = 0x8003BF8C, 0x8003A63C, 0x8003B48C, 0x8003B51C
OT = 0x801517C0
DRAW_MESH = 0x800D29D4
ACTORS, A_MAX_HP = 0x800F83E0, 0x30   # the battle's actor records (0x68 each): u32 status at +0, max HP at +0x30

# per-frame flags in a Track
CAPTURE = 1                  # take the anchor (floor under the caster's root bone) this frame
LIVE = 2                     # this frame: at the caster's bone (flags >> 8) instead of the anchor
ACTOR = 4                    # with CAPTURE: the anchor is actor (flags >> 8)'s root bone (x, y, z), not the caster's floor


@dataclass
class Track:
    """A prop's performance as steps: each holds for `frames` effect frames (the watchdog's count from the init):
    which mesh (an index into the prop's mesh list, -1 none), its rotation (x, y, z in 1/4096 turns, world axes),
    its offset (world units, y down) from the anchor, and `flags` (CAPTURE; LIVE | bone << 8). Past the last step,
    nothing is drawn."""
    steps: list[tuple[int, ...]] = field(default_factory=list)
    end: int = 0

    def add(self, frames: int, mesh: int, rot=(0, 0, 0), off=(0, 0, 0), flags: int = 0, spin: int = 0) -> "Track":
        self.end += int(frames)
        self.steps.append((self.end, mesh, *(int(round(v)) for v in rot), *(int(round(v)) for v in off), flags, spin))
        return self

    def encode(self) -> bytes:
        out = struct.pack("<HH", len(self.steps), 0)
        for e in self.steps:
            out += struct.pack("<10h", *e)
        return out


STEP = 20                    # bytes a Track step: until, mesh, rx, ry, rz, dx, dy, dz, flags, spin


class Asm:
    """Just enough MIPS I to write a callback, with explicit delay slots."""

    def __init__(self):
        self.w: list[int] = []
        self.labels: dict[str, int] = {}
        self.fix: list[tuple[int, str]] = []

    def emit(self, x: int) -> None:
        self.w.append(x & 0xFFFFFFFF)

    def i(self, op, rs, rt, imm):
        self.emit((op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF))

    def r(self, fn, rs=0, rt=0, rd=0, sh=0):
        self.emit((rs << 21) | (rt << 16) | (rd << 11) | (sh << 6) | fn)

    def nop(self):
        self.emit(0)

    def addiu(self, rt, rs, n):
        self.i(9, rs, rt, n)

    def ori(self, rt, rs, n):
        self.i(13, rs, rt, n)

    def lui(self, rt, n):
        self.i(15, 0, rt, n)

    def lw(self, rt, n, rs):
        self.i(35, rs, rt, n)

    def lh(self, rt, n, rs):
        self.i(33, rs, rt, n)

    def sw(self, rt, n, rs):
        self.i(43, rs, rt, n)

    def sh(self, rt, n, rs):
        self.i(41, rs, rt, n)

    def addu(self, rd, rs, rt):
        self.r(33, rs, rt, rd)

    def sll(self, rd, rt, n):
        self.r(0, 0, rt, rd, n)

    def slt(self, rd, rs, rt):
        self.r(42, rs, rt, rd)

    def mult(self, rs, rt):
        self.r(24, rs, rt)

    def mflo(self, rd):
        self.r(18, rd=rd)

    def andi(self, rt, rs, n):
        self.i(12, rs, rt, n)

    def la(self, rt, n):
        self.lui(rt, n >> 16)
        self.ori(rt, rt, n & 0xFFFF)

    def jal(self, n):
        self.emit((3 << 26) | ((n >> 2) & 0x3FFFFFF))
        self.nop()

    def j(self, n):
        self.emit((2 << 26) | ((n >> 2) & 0x3FFFFFF))
        self.nop()

    def jr(self, rs):
        self.r(8, rs)
        self.nop()

    def label(self, name):
        self.labels[name] = len(self.w)

    def _br(self, op, rs, rt, name):
        self.fix.append((len(self.w), name))
        self.i(op, rs, rt, 0)
        self.nop()

    def beq(self, rs, rt, name):
        self._br(4, rs, rt, name)

    def bne(self, rs, rt, name):
        self._br(5, rs, rt, name)

    def bltz(self, rs, name):
        self.fix.append((len(self.w), name))
        self.i(1, rs, 0, 0)
        self.nop()

    def code(self) -> bytes:
        for at, name in self.fix:
            off = self.labels[name] - at - 1
            self.w[at] = (self.w[at] & 0xFFFF0000) | (off & 0xFFFF)
        return struct.pack(f"<{len(self.w)}I", *self.w)


ZERO, AT, V0, V1, A0, A1, A2, A3 = 0, 1, 2, 3, 4, 5, 6, 7
T0, T1, T2, T3, T4, T5, T6, T7 = 8, 9, 10, 11, 12, 13, 14, 15
SP, RA = 29, 31


def keyframed_prop(original: int, state: int, meshes: int, caster_ptr: int, primitive_ptr: int,
                   flags: int | tuple[int, ...] = 0x20, slots: tuple[int, ...] = (4, 8)) -> bytes:
    """The job wrapper: run FF7's job `original` (file offset), then draw the current step of each of the two
    Tracks the state points at. `state` (file offset, 20 bytes): +0 the frame count, +4 / +8 the Tracks' addresses
    (0: none), +0xC / +0x10 / +0x14 the anchor's x / z / y (0, the floor, for the caster), set by a CAPTURE step. `meshes`: file offset
    of the mesh address list. `slots=(4,)`: one Track only (T408: half the code); `flags` may give each Track its own
    render flags (T408: 0x28 draws semi-transparent)."""
    a = Asm()
    st = BASE + state
    a.addiu(SP, SP, -0x70)
    a.sw(RA, 0x68, SP)
    a.jal(BASE + original)
    a.la(T0, st)
    a.lw(T1, 0, T0)                    # the frame
    a.nop()
    a.addiu(T2, T1, 1)
    a.sw(T2, 0, T0)
    a.sw(T1, 0x5C, SP)
    for k, slot in enumerate(slots):
        L = lambda name: f"{name}{k}"                     # noqa: E731
        a.la(T0, st)
        a.lw(T4, slot, T0)             # the track
        a.lw(T1, 0x5C, SP)
        a.beq(T4, ZERO, L("next"))
        a.lh(T3, 0, T4)                # its steps: the first that lasts past this frame
        a.addiu(T4, T4, 4)
        a.label(L("scan"))
        a.beq(T3, ZERO, L("next"))
        a.lh(T2, 0, T4)
        a.nop()
        a.slt(T2, T1, T2)
        a.bne(T2, ZERO, L("found"))
        a.addiu(T4, T4, STEP)
        a.addiu(T3, T3, -1)
        a.beq(ZERO, ZERO, L("scan"))
        a.label(L("found"))
        a.sw(T4, 0x60, SP)
        a.lh(T5, 16, T4)               # flags
        a.nop()
        a.andi(T6, T5, CAPTURE)
        a.beq(T6, ZERO, L("nocapture"))
        a.la(T2, caster_ptr)           # the anchor: the floor under the caster's root bone, now ...
        a.lw(A0, 0, T2)
        a.andi(T6, T5, ACTOR)
        a.beq(T6, ZERO, L("caster"))
        a.r(3, 0, T5, A0, 8)           # ... or actor (flags >> 8)'s root bone itself (sra a0, t5, 8)
        a.label(L("caster"))
        a.ori(A1, ZERO, 0)
        a.addiu(A2, SP, 0x48)
        a.jal(BONE_POS)
        a.la(T0, st)
        a.lh(T2, 0x48, SP)
        a.lh(T3, 0x4C, SP)
        a.sw(T2, 0xC, T0)
        a.sw(T3, 0x10, T0)
        a.lw(T4, 0x60, SP)
        a.lh(T2, 0x4A, SP)
        a.lh(T5, 16, T4)
        a.sw(T2, 0x14, T0)             # the root bone's height ...
        a.andi(T6, T5, ACTOR)
        a.bne(T6, ZERO, L("keepy"))
        a.sw(ZERO, 0x14, T0)           # ... but the caster's anchor is on the floor
        a.label(L("keepy"))
        a.nop()
        a.lh(T5, 16, T4)
        a.label(L("nocapture"))
        a.lh(T6, 2, T4)                # the mesh; none: done
        a.nop()
        a.bltz(T6, L("next"))
        a.sll(T6, T6, 2)
        a.la(T7, BASE + meshes)
        a.addu(T7, T7, T6)
        a.lw(T7, 0, T7)
        a.nop()
        a.sw(T7, 0x64, SP)
        a.la(T0, st)                   # the base point: the anchor (floor), or the live bone
        a.lw(T2, 0xC, T0)
        a.lw(T3, 0x10, T0)
        a.lw(T6, 0x14, T0)
        a.sw(T2, 0x48, SP)
        a.sw(T6, 0x4C, SP)
        a.sw(T3, 0x50, SP)
        a.andi(T6, T5, LIVE)
        a.beq(T6, ZERO, L("anchored"))
        a.la(T2, caster_ptr)
        a.lw(A0, 0, T2)
        a.r(3, 0, T5, A1, 8)           # sra a1, t5, 8: the bone
        a.addiu(A2, SP, 0x40)
        a.jal(BONE_POS)
        a.lh(T2, 0x40, SP)
        a.lh(T3, 0x42, SP)
        a.lh(T6, 0x44, SP)
        a.sw(T2, 0x48, SP)
        a.sw(T3, 0x4C, SP)
        a.sw(T6, 0x50, SP)
        a.lw(T4, 0x60, SP)
        a.label(L("anchored"))
        a.nop()
        a.lh(T2, 4, T4)                # the rotation, x turning by `spin` a frame (x the frame count)
        a.lh(T7, 18, T4)
        a.lw(T1, 0x5C, SP)
        a.mult(T7, T1)
        a.mflo(T7)
        a.addu(T2, T2, T7)
        a.lh(T3, 6, T4)
        a.lh(T6, 8, T4)
        a.sh(T2, 0x10, SP)
        a.sh(T3, 0x12, SP)
        a.sh(T6, 0x14, SP)
        a.addiu(A0, SP, 0x10)
        a.addiu(A1, SP, 0x20)
        a.jal(ROT_MATRIX)
        a.lw(T4, 0x60, SP)
        a.nop()
        for j, (src, dst) in enumerate(((10, 0x34), (12, 0x38), (14, 0x3C))):
            a.lh(T2, src, T4)
            a.lw(T3, 0x48 + 4 * j, SP)
            a.nop()
            a.addu(T2, T2, T3)
            a.sw(T2, dst, SP)
        a.la(A0, CAMERA)
        a.addiu(A1, SP, 0x20)
        a.addiu(A2, SP, 0x20)
        a.jal(COMP_MATRIX)
        a.addiu(A0, SP, 0x20)
        a.jal(SET_ROT)
        a.addiu(A0, SP, 0x20)
        a.jal(SET_TRANS)
        a.la(A0, 0x1F800000)
        a.lw(T7, 0x64, SP)
        a.nop()
        a.sw(T7, 0, A0)
        a.ori(T2, ZERO, flags[k] if isinstance(flags, tuple) else flags)
        a.sw(T2, 4, A0)
        a.sh(ZERO, 8, A0)
        a.sh(ZERO, 10, A0)
        a.ori(T2, ZERO, 32)
        a.sh(T2, 12, A0)
        a.sh(ZERO, 14, A0)
        a.la(T2, OT)
        a.lw(A1, 0, T2)
        a.ori(A2, ZERO, 12)
        a.addiu(A1, A1, 0x70)
        a.la(T2, primitive_ptr)
        a.lw(A3, 0, T2)
        a.jal(DRAW_MESH)
        a.la(T3, primitive_ptr)
        a.sw(V0, 0, T3)
        a.label(L("next"))
    a.lw(RA, 0x68, SP)
    a.addiu(SP, SP, 0x70)
    a.jr(RA)
    return a.code()


def init_shim(state: int, tracks: tuple[int, int], init: int, caster: int | None = None) -> bytes:
    """Before FF7's init (a0-a2 untouched): the state's frame count to 0 and its two tracks to `tracks` (file
    offsets; 0 = none), the init's a1 (the caster) to `caster` (a file offset) if given, then jump to the init
    with the stub's return address."""
    a = Asm()
    if caster is not None:
        a.la(T0, BASE + caster)
        a.sw(A1, 0, T0)
    a.la(T0, BASE + state)
    for slot, track in zip((4, 8), tracks):
        if track:
            a.la(T1, BASE + track)
            a.sw(T1, slot, T0)
        else:
            a.sw(ZERO, slot, T0)
    a.sw(ZERO, 0, T0)
    a.j(BASE + init)
    return a.code()


def jal_bytes(target_offset: int) -> bytes:
    return struct.pack("<I", 0x0C000000 | (((BASE + target_offset) >> 2) & 0x3FFFFFF))


def lui_addiu_a0(blob: bytes, at: int, target_offset: int) -> bytes:
    old = struct.unpack_from("<II", blob, at)
    assert old[0] >> 16 == 0x3C04 and old[1] >> 16 == 0x2484, f"{at:#x}: not lui/addiu a0"
    addr = BASE + target_offset
    hi, lo = addr >> 16, addr & 0xFFFF
    if lo >= 0x8000:
        hi += 1
    return struct.pack("<II", 0x3C040000 | hi, 0x24840000 | lo)


# -- the props ------------------------------------------------------------------------------------------------------

DOOR_W, DOOR_H, DOOR_T = 460, 920, 36
WOOD, WOOD_DARK, WOOD_EDGE = (150, 96, 52), (104, 64, 34), (84, 52, 28)
BRASS, PEEP = (232, 196, 80), (30, 26, 24)


def door_soup():
    """An apartment door standing on the floor (FF7 units, y down, the bottom edge on the hinge line y = 0, its faces
    at z = +-DOOR_T/2): stained wood, four sunk panels on both faces (laid as cells of the face, never over it: the
    PS1 sorts each polygon by its own middle), a brass knob and a peephole proud of both faces."""
    import cameo_kit as C
    xs = [-DOOR_W / 2, -DOOR_W / 2 + 55, -28, 28, DOOR_W / 2 - 55, DOOR_W / 2]
    ys = [0, -60, -380, -440, -DOOR_H + 60, -DOOR_H]
    panel = lambda i, j: i in (1, 3) and j in (1, 3)          # noqa: E731
    parts = []
    for z, sign in ((DOOR_T / 2, 1), (-DOOR_T / 2, -1)):
        tris, cols = [], []
        # rails and stiles merged into big rectangles, panels as their own cells
        rects = [(xs[0], ys[1], xs[1], ys[4], WOOD), (xs[4], ys[1], xs[5], ys[4], WOOD),      # the stiles
                 (xs[2], ys[1], xs[3], ys[4], WOOD),                                         # the middle stile
                 (xs[0], ys[0], xs[5], ys[1], WOOD), (xs[1], ys[2], xs[4], ys[3], WOOD),      # bottom, middle rails
                 (xs[0], ys[4], xs[5], ys[5], WOOD)]                                         # the top rail
        rects += [(xs[i], ys[j], xs[i + 1], ys[j + 1], WOOD_DARK) for i in range(5) for j in range(5) if panel(i, j)]
        if sign < 0:                                      # the back (his side): plain, one slab (the room is needed)
            rects = [(xs[0], ys[0], xs[5], ys[5], WOOD)]
        for x0, y0, x1, y1, c in rects:
            q = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
            tris += C.quad(*q)
            cols += [c, c]
        parts.append(C.facets(tris, cols, centre=(0, -DOOR_H / 2, -sign * 1000), lit=(0, 0)))
        parts.append(C.box((150, -470, z), (200, -420, z + sign * 50), BRASS, lit=(.4, .4)))   # the knob
        parts.append(C.box((-18, -740, z), (18, -704, z + sign * 14), PEEP, lit=(0, 0)))       # the peephole
    for x0, x1 in ((xs[0], xs[0]), (xs[5], xs[5])):                                           # the edges
        q = [(x0, 0, -DOOR_T / 2), (x0, 0, DOOR_T / 2), (x0, -DOOR_H, DOOR_T / 2), (x0, -DOOR_H, -DOOR_T / 2)]
        parts.append(C.facets(C.quad(*q), WOOD_EDGE, centre=(0, -DOOR_H / 2, 0), lit=(0, 0)))
    q = [(xs[0], -DOOR_H, -DOOR_T / 2), (xs[5], -DOOR_H, -DOOR_T / 2), (xs[5], -DOOR_H, DOOR_T / 2), (xs[0], -DOOR_H, DOOR_T / 2)]
    parts.append(C.facets(C.quad(*q), WOOD_EDGE, centre=(0, 0, 0), lit=(0, 0)))
    return C.Soup.join(parts)


def mesh_bytes(soup) -> bytes:
    import snap_kit as K
    return bytes.fromhex(K.mesh_json(soup)["hex"])


class Layout:
    """Scratch allocations in a rebuilt clip container's tail, from `start` up to `end` (file offsets)."""

    def __init__(self, start: int, end: int):
        self.at, self.end, self.parts = start, end, []

    def put(self, raw: bytes, about: str) -> int:
        at = self.at
        self.parts.append((at, raw, about))
        self.at = (at + len(raw) + 15) & ~15
        assert self.end is None or self.at <= self.end, f"scratch {self.at:#x} > {self.end:#x}"
        return at

    def reserve(self, n: int, about: str) -> int:
        return self.put(bytes(n), about)

    def set(self, at: int, raw: bytes) -> None:
        for k, (a, old, about) in enumerate(self.parts):
            if a == at:
                assert len(raw) == len(old), (hex(at), len(raw), len(old))
                self.parts[k] = (a, raw, about)
                return
        raise KeyError(hex(at))

    def scratch(self) -> list[dict]:
        return [{"at": hex(a), "hex": raw.hex(), "about": about} for a, raw, about in self.parts]


SLD_CONTAINER, SLD_SPAN = 0x94D4, 14184     # 0x94D4..0xCC3C


def sldfang_props(blob: bytes, sled: list[Track], blood: list[Track], meshes: list[bytes], start: int | None = None):
    """The scratch and code patches that draw `meshes` along the Sled Fang tracks and the Blood Fang tracks (up to
    two each) on SLDFANG's watchdog job, packed at the end of the clip container (or from `start`). Returns
    (scratch, code)."""
    end = SLD_CONTAINER + SLD_SPAN
    if start is None:                                     # a dry run for the size, then flush with the end
        dry = sldfang_props(blob, sled, blood, meshes, start=-1)[0]
        start = (end - (int(dry[-1]["at"], 16) + len(dry[-1]["hex"]) // 2) - 15) & ~15
    lay = Layout(max(start, 0), end if start >= 0 else None)
    state = lay.reserve(24, "the props' state: frame, two tracks, anchor x, z, y")
    table = lay.reserve(4 * len(meshes), "the prop meshes' addresses")
    tracks = {}
    for name, trs in (("sled", sled), ("blood", blood)):
        got = [lay.put(tr.encode(), f"{name} prop track {k}") for k, tr in enumerate(trs)]
        tracks[name] = tuple(got + [0] * (2 - len(got)))
    at_mesh = [lay.put(m, f"prop mesh {k}") for k, m in enumerate(meshes)]
    lay.set(table, struct.pack(f"<{len(meshes)}I", *(BASE + a for a in at_mesh)))
    wrap = lay.put(keyframed_prop(SLD_WATCHDOG, state, table, SLD_CASTER, SLD_PRIM), "the watchdog job, then the props")
    shim_s = lay.put(init_shim(state, tracks["sled"], SLD_INIT), "Sled Fang's init: its tracks")
    shim_b = lay.put(init_shim(state, tracks["blood"], SLD_INIT), "Blood Fang's init: its tracks")
    code = [(SLD_WATCHDOG_REG, lui_addiu_a0(blob, SLD_WATCHDOG_REG, wrap), "the watchdog job through the prop wrapper"),
            (SLD_STUB_SLED, jal_bytes(shim_s), "Sled Fang's init through its prop shim"),
            (SLD_STUB_BLOOD, jal_bytes(shim_b), "Blood Fang's init through its prop shim")]
    for at, raw, _ in code:
        if at in (SLD_STUB_SLED, SLD_STUB_BLOOD):
            assert blob[at:at + 4] == jal_bytes(SLD_INIT), hex(at)
    return lay.scratch(), [{"at": hex(at), "old": blob[at:at + len(raw)].hex(), "new": raw.hex(), "about": about}
                           for at, raw, about in code]


# Blood Fang's master (0x29F8): at step 12 and 21 it starts the red trails round him, at 27 the hit (0x21B8, the
# drain) and retires. Hot Wings eats first: these move all three later by the length of his meal.
BLOOD_STEPS = ((0x2A44, 0x0C), (0x2A4C, 0x15), (0x2B54, 0x15), (0x2C54, 0x1B))   # ori v0, zero, step


def blood_later(blob: bytes, frames: int) -> list[dict]:
    out = []
    for at, step in BLOOD_STEPS:
        old = struct.pack("<I", 0x34020000 | step)
        assert blob[at:at + 4] == old, hex(at)
        out.append({"at": hex(at), "old": old.hex(), "new": struct.pack("<I", 0x34020000 | (step + frames)).hex(),
                    "about": f"Blood Fang's master step {step} -> {step + frames}: after Hot Wings' meal"})
    return out


TABLE_H, TABLE, TABLE_LEG = 300, (92, 60, 40), (60, 60, 64)
PLATE, PLATE_RIM, WING_SAUCE, WING_DARK, CELERY, CHEESE = (240, 240, 232), (196, 200, 210), (214, 84, 24), \
    (150, 46, 14), (120, 196, 70), (236, 232, 206)


def wing_soup(at=(0.0, 0.0, 0.0), turn: float = 0.0, scale: float = 1.0):
    """A buffalo wing (a drumette): a fat sauced end tapering to the bone, along x, centred on `at`."""
    import cameo_kit as C
    c, s_ = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    def P(x, y, z=0.0):
        return (at[0] + scale * (c * x - s_ * z), at[1] + scale * y, at[2] + scale * (s_ * x + c * z))
    return C.tube([P(-60, 0), P(60, 0)], [36 * scale, 14 * scale], [WING_SAUCE, WING_DARK], sides=4, caps=False,
                  lit=(.5, .3))


BONE, SAUCE_RED = (236, 226, 196), (196, 52, 18)


def drumette_soup(scale: float = 1.0):
    """The wing in his beak, a drumette along x: a fat, round, sauced red-orange end (darker where the sauce pools)
    tapering to a pale bone with a knob at the end, as a buffalo wing is held."""
    import cameo_kit as C
    xs = [-84, -40, 20, 50, 86]
    rs = [10, 46, 34, 11, 20]
    cs = [SAUCE_RED, WING_SAUCE, SAUCE_RED, BONE, BONE]
    return C.tube([(scale * x, 0, 0) for x in xs], [scale * r for r in rs], cs, sides=4, caps=False, lit=(.6, .3))


def plate_soup():
    """A plate of buffalo wings on a little round side table (y down, the floor at 0): a white plate with a grey
    rim, three sauced wings. (On the floor it was under the front camera's frame.)"""
    import cameo_kit as C
    parts = [C.tube([(0, 0, 0), (0, -14, 0)], [220, 240], [PLATE_RIM, PLATE], sides=8, caps=False, lit=(.4, .2))]
    top = [(0.0, -14.0, 0.0)] + [(240 * math.cos(2 * math.pi * k / 8), -14.0, 240 * math.sin(2 * math.pi * k / 8))
                                 for k in range(9)]
    parts.append(C.facets([[top[0], top[k], top[k + 1]] for k in range(1, 9)], PLATE, centre=(0, 100, 0), lit=(0, 0)))
    for k, (x, z, t) in enumerate(((-70, -40, 20), (60, -50, -30), (0, 50, 100))):
        parts.append(wing_soup((x, -50, z), t))
    parts.append(C.box((120, -44, -150), (156, -16, 30), CELERY, lit=(.4, .2)))
    plate = C.Soup.join(parts).moved((0, -TABLE_H, 0))
    table = [C.tube([(0, -TABLE_H + 2, 0), (0, -TABLE_H + 30, 0)], [280, 270], TABLE, sides=8, caps=True, lit=(.4, .3)),
             C.tube([(0, -TABLE_H + 30, 0), (0, -20, 0)], [34, 34], TABLE_LEG, sides=4, caps=False, lit=(.5, .3)),
             C.tube([(0, -20, 0), (0, 0, 0)], [150, 150], TABLE_LEG, sides=6, caps=False, lit=(.5, .3))]
    return C.Soup.join([plate] + table)


# COSMO.BIN (Cosmo Memory): the entry (0x0) calls the init 0x1B54 (a1: the caster; it keeps it only in its master
# job), which registers the watchdog job 0x28 (it points the effect's primitive cursor 0x801F4A44 at this frame's
# buffer and retires when it is the last job). The props live in the zeroed tail of a sphere mesh (0x23440, 4,260
# bytes, emptied): recoloured it showed nowhere in the Snap!, and the effect does not write there (the callback runs
# from it to the end of the effect, no hang in battles 300 and 324).
COSMO_STUB, COSMO_INIT, COSMO_WATCHDOG, COSMO_WATCHDOG_REG = 0x8, 0x1B54, 0x28, 0x1B68
COSMO_PRIM = 0x801F4A44
COSMO_HOLE = 0x23440


def pose_cue(inner: int, state: int, mode: int, start: int) -> bytes:
    """T414: a wrapper on the props' watchdog callback (file offset `inner`): after it, from the watchdog frame
    `start` on, leave `mode` and the frame (the one the callback just drew) as the cue for the battle's foe-pose
    engine (fs7.battlecode POSE_CUE / POSE_PHASE: SPIN turns every foe on the spit, phase-locked to it). The cue is
    renewed every watchdog frame; when the effect retires it lapses and the foes finish their turn upright."""
    from fs7 import battlecode as B
    a = Asm()
    st = BASE + state
    a.addiu(SP, SP, -24)
    a.sw(RA, 16, SP)
    a.jal(BASE + inner)
    a.la(T0, st)
    a.lw(T1, 0, T0)                    # the count, already one on
    a.nop()
    a.addiu(T1, T1, -1)
    a.i(0x0A, T1, T2, start)           # slti t2, t1, start
    a.bne(T2, ZERO, "out")
    a.lui(T0, B.POSE_CUE >> 16)
    a.sh(T1, B.POSE_PHASE & 0xFFFF, T0)
    a.ori(T2, ZERO, mode)
    a.i(0x28, T0, T2, B.POSE_CUE & 0xFFFF)   # sb t2, POSE_CUE
    a.label("out")
    a.lw(RA, 16, SP)
    a.addiu(SP, SP, 24)
    a.jr(RA)
    return a.code()


def foe_spits(inner: int, state: int, mesh: int, start: int, length: int, spin: int, primitive_ptr: int,
              flags: int = 0x20) -> bytes:
    """T421: a wrapper on the props' watchdog callback (file offset `inner`): after it, from the watchdog frame
    `start` for `length` frames, draw the mesh at file offset `mesh` (a spit) through every foe that is there and
    alive (battle actors 4-9: max HP not 0, no Death; a foe alone gets it 7/4 as long), at its root bone (now: the foe-pose engine turns a foe about
    that bone, so it stays put), turned about world x by `spin` x the frame, as the foes turn (BC.SPIN_STEP). With
    one foe it is T391's spit; with five, five foes each on a spit of its own."""
    a = Asm()
    S0 = 16
    st = BASE + state
    a.addiu(SP, SP, -0x78)
    a.sw(RA, 0x68, SP)
    a.sw(S0, 0x6C, SP)
    a.jal(BASE + inner)
    a.la(T0, st)
    a.lw(T1, 0, T0)                    # the count, already one on
    a.nop()
    a.addiu(T1, T1, -1)
    a.sw(T1, 0x5C, SP)
    a.i(0x0A, T1, T2, start)           # slti t2, t1, start
    a.bne(T2, ZERO, "out")
    a.i(0x0A, T1, T2, start + length)  # slti t2, t1, start + length
    a.beq(T2, ZERO, "out")
    # how many foes are left: one alone gets T391's long spit (7/4 as long: the Guard Scorpion hid the short one)
    a.ori(S0, ZERO, 4)
    a.sw(ZERO, 0x58, SP)
    a.label("count")
    a.ori(T3, ZERO, 0x68)
    a.mult(S0, T3)
    a.mflo(T3)
    a.la(T4, ACTORS)
    a.addu(T4, T4, T3)
    a.lw(T5, A_MAX_HP, T4)
    a.lw(T6, 0, T4)
    a.nop()
    a.beq(T5, ZERO, "uncounted")
    a.andi(T6, T6, 1)
    a.bne(T6, ZERO, "uncounted")
    a.lw(T5, 0x58, SP)
    a.nop()
    a.addiu(T5, T5, 1)
    a.sw(T5, 0x58, SP)
    a.label("uncounted")
    a.addiu(S0, S0, 1)
    a.i(0x0A, S0, T2, 10)
    a.bne(T2, ZERO, "count")
    a.ori(S0, ZERO, 4)
    a.label("foe")
    a.ori(T3, ZERO, 0x68)
    a.mult(S0, T3)
    a.mflo(T3)
    a.la(T4, ACTORS)
    a.addu(T4, T4, T3)
    a.lw(T5, A_MAX_HP, T4)
    a.lw(T6, 0, T4)
    a.nop()
    a.beq(T5, ZERO, "next")            # no foe there
    a.andi(T6, T6, 1)
    a.bne(T6, ZERO, "next")            # dead (it fades out on its own)
    a.addu(A0, S0, ZERO)
    a.ori(A1, ZERO, 0)
    a.addiu(A2, SP, 0x48)
    a.jal(BONE_POS)
    a.lw(T1, 0x5C, SP)
    a.ori(T2, ZERO, spin)
    a.mult(T1, T2)
    a.mflo(T2)
    a.sh(ZERO, 0x12, SP)
    a.sh(ZERO, 0x14, SP)
    a.sh(T2, 0x10, SP)
    a.addiu(A0, SP, 0x10)
    a.addiu(A1, SP, 0x20)
    a.jal(ROT_MATRIX)
    a.lw(T5, 0x58, SP)
    a.ori(T6, ZERO, 1)
    a.bne(T5, T6, "short")
    for o in (0x20, 0x26, 0x2C):                 # the matrix's x column (the spit's length) x 7/4
        a.lh(T2, o, SP)
        a.nop()
        a.r(3, 0, T2, T3, 1)                     # sra t3, t2, 1
        a.r(3, 0, T2, T4, 2)                     # sra t4, t2, 2
        a.addu(T2, T2, T3)
        a.addu(T2, T2, T4)
        a.sh(T2, o, SP)
    a.label("short")
    a.lh(T2, 0x48, SP)
    a.lh(T3, 0x4A, SP)
    a.lh(T4, 0x4C, SP)
    a.sw(T2, 0x34, SP)
    a.sw(T3, 0x38, SP)
    a.sw(T4, 0x3C, SP)
    a.la(A0, CAMERA)
    a.addiu(A1, SP, 0x20)
    a.addiu(A2, SP, 0x20)
    a.jal(COMP_MATRIX)
    a.addiu(A0, SP, 0x20)
    a.jal(SET_ROT)
    a.addiu(A0, SP, 0x20)
    a.jal(SET_TRANS)
    a.la(A0, 0x1F800000)
    a.la(T7, BASE + mesh)
    a.sw(T7, 0, A0)
    a.ori(T2, ZERO, flags)
    a.sw(T2, 4, A0)
    a.sh(ZERO, 8, A0)
    a.sh(ZERO, 10, A0)
    a.ori(T2, ZERO, 32)
    a.sh(T2, 12, A0)
    a.sh(ZERO, 14, A0)
    a.la(T2, OT)
    a.lw(A1, 0, T2)
    a.ori(A2, ZERO, 12)
    a.addiu(A1, A1, 0x70)
    a.la(T2, primitive_ptr)
    a.lw(A3, 0, T2)
    a.jal(DRAW_MESH)
    a.la(T3, primitive_ptr)
    a.sw(V0, 0, T3)
    a.label("next")
    a.addiu(S0, S0, 1)
    a.i(0x0A, S0, T2, 10)              # slti t2, s0, 10
    a.bne(T2, ZERO, "foe")
    a.label("out")
    a.lw(S0, 0x6C, SP)
    a.lw(RA, 0x68, SP)
    a.addiu(SP, SP, 0x78)
    a.jr(RA)
    return a.code()


def cosmo_props(blob: bytes, tracks: list[Track], meshes: list[bytes],
                cue: tuple[int, int] | None = None, spits: tuple[int, int, int, int] | None = None,
                slots: tuple[int, ...] = (4, 8)) -> tuple[dict, list[dict]]:
    """The emptied sphere (a `meshes` entry) and the code patches that put the props' callback, state, tracks and
    meshes in its zeroed tail, the watchdog through the callback and the entry through a shim that keeps the
    caster. `cue` (mode, from frame): the watchdog also cues the foe poses (`pose_cue`, T414). `spits` (mesh index,
    from frame, frames, spin): a spit through every foe (`foe_spits`, T421). `slots=(4,)`: one Track. Returns
    ({offset: mesh json}, code)."""
    from fs7 import battlemodel as bm
    old, end = bm.Mesh.parse(blob, COSMO_HOLE)
    empty = bm.Mesh([], [], old.pages).encode()
    lay = Layout((COSMO_HOLE + len(empty) + 15) & ~15, end)
    state = lay.reserve(24, "the props' state: frame, two tracks, anchor x, z, y")
    caster = lay.reserve(4, "the caster (the init's a1)")
    table = lay.reserve(4 * len(meshes), "the prop meshes' addresses")
    got = [lay.put(tr.encode(), f"prop track {k}") for k, tr in enumerate(tracks)]
    at_mesh = [lay.put(m, f"prop mesh {k}") for k, m in enumerate(meshes)]
    lay.set(table, struct.pack(f"<{len(meshes)}I", *(BASE + a for a in at_mesh)))
    wrap = lay.put(keyframed_prop(COSMO_WATCHDOG, state, table, BASE + caster, COSMO_PRIM, slots=slots),
                   "the watchdog job, then the props")
    shim = lay.put(init_shim(state, tuple(got + [0] * (2 - len(got))), COSMO_INIT, caster=caster),
                   "the init through the shim: the caster, the tracks")
    if cue:
        wrap = lay.put(pose_cue(wrap, state, *cue), "the watchdog's props, then the foe-pose cue (T414)")
    if spits:
        mesh, start, length, spin = spits
        wrap = lay.put(foe_spits(wrap, state, at_mesh[mesh], start, length, spin, COSMO_PRIM),
                       "then a spit through every foe (T421)")
    assert blob[COSMO_STUB:COSMO_STUB + 4] == jal_bytes(COSMO_INIT)
    code = [{"at": hex(a), "old": bytes(len(raw)).hex(), "new": raw.hex(), "about": about} for a, raw, about in lay.parts
            if any(raw)]
    for at, raw, about in ((COSMO_WATCHDOG_REG, lui_addiu_a0(blob, COSMO_WATCHDOG_REG, wrap), "the watchdog through the props"),
                           (COSMO_STUB, jal_bytes(shim), "the init through the props' shim")):
        code.append({"at": hex(at), "old": blob[at:at + len(raw)].hex(), "new": raw.hex(), "about": about})
    return {COSMO_HOLE: {"hex": empty.hex(), "bytes": len(empty), "about": "emptied: its tail holds the props"}}, code
