"""Battle-code hooks in BATTLE.X: George's "Do the Opposite" state (T386; docs/LIMITS.md "Do the Opposite").

Mikola, 2026-11-17: "for george make his ultimate limit 'do the opposite'. this flips player commands but makes
him stupidly over powered".

The state is FF7's unused condition bit 19 ("Dual": no FF7 code reads or sets it; docs/FORMATS.md), set on George
by his 4-1 limit record like any condition (with Haste and Barrier). It lives in the battle actor record's status
word (0x800F83E0 + 0x68 k), so the battle's own rules end it: the battle's actors are built from the savemap at
the next battle start, and the savemap keeps no conditions but Fury and Sadness. Three hooks key off the bit:

* **input** (0x800D90B0, the battle frame's call of SCUS `system_menu_update_buttons` 0x8001CB48): after the
  pad is read, while a battle menu is open (0x800F3896 != 0xFFFF) for a party member (0x800F38A0) with the bit,
  Up and Down swap and Left and Right swap in the held, pressed and repeated masks (0x80062D78/7C/7E) every
  battle menu reads. The previous-frame mask (0x80062D7A) stays raw, so presses and key repeat still work.
  Circle, Cross, Triangle, L1/R1 (escape) and Start are untouched: nothing can trap the player.
* **damage** (0x800AC068, in the damage routine 0x800ABB0C just before FF7's 9999 / 999 clamp): when the
  attacker (scratch +0x00) is a party member with the bit, the target (+0x208) is someone else and the result
  is not a heal (+0x220 bit 0), the
  damage (+0x214) is multiplied by MULTIPLIER, so the clamp still caps it.
* **tint** (0x800C170C, the condition-tint routine 0x800C169C): the bit picks colour-table entry 2, FF7's
  unused pink, before every other condition: George glows pink for as long as he is Opposite.

The routines live in the zero tail of the party-frog container (BATTLE.X 0x4A50C-0x4EA48, docs/FORMATS.md),
which only the mod's smaller frog leaves free: the build runs this after `party_frog` and refuses when those
bytes are neither zero nor these routines. Every hook checks FF7's bytes first (as `snapcode` does).
"""

from __future__ import annotations

MODULE = "BATTLE/BATTLE.X"
BASE = 0x800A0000                  # BATTLE.X's load address: decoded offset = RAM - BASE

OPPOSITE = 1 << 19                 # condition bit 19, FF7's unused "Dual" (`attack.STATUSES` "dual")
MULTIPLIER_SHIFT = 3               # x8, then FF7's clamp (9999 HP / 999 MP)
TINT = 2                           # colour-table entry (spraytan.FF7: 01 FF 70 AD, pink; unused by FF7)

CAVE = 0x800EE840                  # the routines: the last bytes of the party-frog container
CAVE_END = 0x800EEA48              # the container's end (partyfrog.END)

# FF7 addresses the routines use
UPDATE_BUTTONS = 0x8001CB48        # SCUS: reads the pad into the masks below
MENU_OPEN = 0x800F3896             # u16, 0xFFFF = no battle menu
MENU_ACTOR = 0x800F38A0            # u8, party slot whose menu is open
ACTORS = 0x800F83E0                # 0x68 per actor, u32 status at +0
BUTTONS = (0x80062D78, 0x80062D7C, 0x80062D7E)   # held, pressed, repeated
SCRATCH = 0x80063014               # pointer to the damage routine's scratch (attacker +0, damage +0x214)
TINT_DONE = 0x800C1798             # the tint routine's return (v0 = entry)
TINT_NEXT = 0x800C1718             # its Petrify test, after Slow-numb

# (RAM address, FF7's bytes) of each hook; the new bytes are made by `hooks()`
INPUT_HOOK = (0x800D90B0, bytes.fromhex("d272000c"))                      # jal 0x8001CB48
DAMAGE_HOOK = (0x800AC068, bytes.fromhex("1402828c" "00000000"))          # lw v0, 0x214(a0); nop
TINT_HOOK = (0x800C170C, bytes.fromhex("00206230" "21004014"))            # andi v0, v1, 0x2000; bnez v0, ...

R = {"zero": 0, "at": 1, "v0": 2, "v1": 3, "a0": 4, "a1": 5, "a2": 6, "a3": 7, "t0": 8, "t1": 9, "t2": 10,
     "t3": 11, "t4": 12, "t5": 13, "t6": 14, "t7": 15, "s0": 16, "s1": 17, "s2": 18, "s3": 19, "s4": 20, "s5": 21,
     "s6": 22, "s7": 23, "t8": 24, "t9": 25, "sp": 29, "fp": 30, "ra": 31}
_I = {"addiu": 9, "slti": 0xA, "sltiu": 0xB, "andi": 0xC, "ori": 0xD, "lui": 0xF, "lb": 0x20, "lh": 0x21,
      "lw": 0x23, "lbu": 0x24, "lhu": 0x25, "sb": 0x28, "sh": 0x29, "sw": 0x2B, "beq": 4, "bne": 5}
_R = {"sll": 0, "srl": 2, "sra": 3, "jr": 8, "addu": 0x21, "subu": 0x23, "and": 0x24, "or": 0x25, "xor": 0x26,
      "slt": 0x2A, "sltu": 0x2B}
_MEM = ("lb", "lh", "lw", "lbu", "lhu", "sb", "sh", "sw")
_Z = {"blez": (6, 0), "bgtz": (7, 0), "bltz": (1, 0), "bgez": (1, 1)}   # one-register branches: (op, rt)


class CodeError(ValueError):
    pass


def assemble(lines: list[tuple], at: int) -> bytes:
    """A tiny R3000 assembler for the routines below: (op, args...) tuples, a str alone is a label; branch
    targets are labels, j/jal targets addresses or labels, memory operands (offset, base)."""
    labels, pc = {}, at
    for ln in lines:
        if isinstance(ln, str):
            labels[ln] = pc
        else:
            pc += 4
    out, pc = bytearray(), at
    for ln in lines:
        if isinstance(ln, str):
            continue
        op, *a = ln
        if op == "nop":
            w = 0
        elif op in ("j", "jal"):
            t = labels.get(a[0], a[0])
            if (t ^ pc) & 0xF0000000:
                raise CodeError(f"{op} {t:#x} from {pc:#x}: another 256 MB region")
            w = (2 if op == "j" else 3) << 26 | (t >> 2) & 0x3FFFFFF
        elif op == "jr":
            w = R[a[0]] << 21 | 8
        elif op in ("sll", "srl", "sra"):
            w = R[a[1]] << 16 | R[a[0]] << 11 | (a[2] & 31) << 6 | _R[op]
        elif op in _R:
            w = R[a[1]] << 21 | R[a[2]] << 16 | R[a[0]] << 11 | _R[op]
        elif op in ("mult", "multu"):
            w = R[a[0]] << 21 | R[a[1]] << 16 | (0x18 if op == "mult" else 0x19)
        elif op in ("mflo", "mfhi"):
            w = R[a[0]] << 11 | (0x12 if op == "mflo" else 0x10)
        elif op == "jalr":
            w = R[a[0]] << 21 | 31 << 11 | 9
        elif op in _Z:
            d = (labels[a[1]] - pc - 4) >> 2
            if not -0x8000 <= d < 0x8000:
                raise CodeError(f"branch to {a[1]} out of range")
            w = _Z[op][0] << 26 | R[a[0]] << 21 | _Z[op][1] << 16 | d & 0xFFFF
        elif op in ("beq", "bne"):
            d = (labels[a[2]] - pc - 4) >> 2
            if not -0x8000 <= d < 0x8000:
                raise CodeError(f"branch to {a[2]} out of range")
            w = _I[op] << 26 | R[a[0]] << 21 | R[a[1]] << 16 | d & 0xFFFF
        elif op == "lui":
            w = _I[op] << 26 | R[a[0]] << 16 | a[1] & 0xFFFF
        elif op in _MEM:
            off, base = a[1]
            w = _I[op] << 26 | R[base] << 21 | R[a[0]] << 16 | off & 0xFFFF
        else:
            w = _I[op] << 26 | R[a[1]] << 21 | R[a[0]] << 16 | a[2] & 0xFFFF
        out += w.to_bytes(4, "little")
        pc += 4
    return bytes(out)


def hi_lo(addr: int) -> tuple[int, int]:
    """lui/offset pair for a signed 16-bit offset."""
    lo = addr & 0xFFFF
    lo = lo - 0x10000 if lo & 0x8000 else lo
    return ((addr - lo) >> 16) & 0xFFFF, lo


def _opposite(slot: str, dst: str, tmp: str) -> list[tuple]:
    """dst = status of party actor `slot` & OPPOSITE (slot already checked < 3)."""
    hi, lo = hi_lo(ACTORS)
    return [("sll", dst, slot, 6), ("sll", tmp, slot, 5), ("addu", dst, dst, tmp), ("sll", tmp, slot, 3),
            ("addu", dst, dst, tmp),                                  # slot * 0x68
            ("lui", tmp, hi), ("addu", tmp, tmp, dst), ("lw", dst, (lo, tmp)), ("lui", tmp, OPPOSITE >> 16),
            ("and", dst, dst, tmp)]


def _swap(off: int) -> list[tuple]:
    """The halfword at 0x80060000 + off (base t0): Up 0x1000 <-> Down 0x4000, Right 0x2000 <-> Left 0x8000."""
    return [("lhu", "t1", (off, "t0")), ("nop",), ("andi", "t2", "t1", 0x3000), ("sll", "t2", "t2", 2),
            ("andi", "t3", "t1", 0xC000), ("srl", "t3", "t3", 2), ("andi", "t1", "t1", 0x0FFF),
            ("or", "t1", "t1", "t2"), ("or", "t1", "t1", "t3"), ("sh", "t1", (off, "t0"))]


def routines() -> tuple[bytes, dict[str, int]]:
    """The three routines, assembled at CAVE, and where each starts."""
    hi_m, lo_m = hi_lo(MENU_OPEN)
    _, lo_a = hi_lo(MENU_ACTOR)
    bhi = BUTTONS[0] >> 16
    src = [
        "input",
        ("addiu", "sp", "sp", -24), ("sw", "ra", (16, "sp")),
        ("jal", UPDATE_BUTTONS), ("nop",),
        ("lui", "t0", hi_m), ("lhu", "t1", (lo_m, "t0")), ("ori", "t2", "zero", 0xFFFF),
        ("beq", "t1", "t2", "input_out"), ("nop",),
        ("lbu", "t1", (lo_a, "t0")), ("nop",),
        ("sltiu", "t2", "t1", 3), ("beq", "t2", "zero", "input_out"), ("nop",),
        *_opposite("t1", "t3", "t4"),
        ("beq", "t3", "zero", "input_out"), ("nop",),
        ("lui", "t0", bhi), *[x for b in BUTTONS for x in _swap(b & 0xFFFF)],
        "input_out",
        ("lw", "ra", (16, "sp")), ("addiu", "sp", "sp", 24), ("jr", "ra"), ("nop",),

        "damage",                    # a0 = scratch, v1 = the clamp: keep both; return v0 = the damage
        ("lw", "v0", (0x214, "a0")), ("lw", "t0", (0, "a0")), ("nop",),
        ("sltiu", "t1", "t0", 3), ("beq", "t1", "zero", "damage_out"), ("nop",),
        ("lw", "t1", (0x208, "a0")), ("nop",),
        ("beq", "t0", "t1", "damage_out"), ("nop",),      # not on himself (a poison tick, say)
        *_opposite("t0", "t2", "t3"),
        ("beq", "t2", "zero", "damage_out"), ("nop",),
        ("lw", "t3", (0x220, "a0")), ("nop",), ("andi", "t3", "t3", 1),
        ("bne", "t3", "zero", "damage_out"), ("lui", "t3", 0x0010),
        ("sltu", "t3", "v0", "t3"), ("bne", "t3", "zero", "damage_mul"), ("nop",),
        ("lui", "v0", 0x0010),        # no overflow: anything this big is clamped anyway
        "damage_mul",
        ("sll", "v0", "v0", MULTIPLIER_SHIFT), ("sw", "v0", (0x214, "a0")),
        "damage_out",
        ("jr", "ra"), ("nop",),

        "tint",                      # v1 = the fighter's conditions; leaf: no ra
        ("lui", "v0", OPPOSITE >> 16), ("and", "v0", "v1", "v0"), ("beq", "v0", "zero", "tint_slow"), ("nop",),
        ("j", TINT_DONE), ("ori", "v0", "zero", TINT),
        "tint_slow",                 # FF7's first test, which the hook replaced: Slow-numb -> 10
        ("andi", "v0", "v1", 0x2000), ("beq", "v0", "zero", "tint_next"), ("nop",),
        ("j", TINT_DONE), ("ori", "v0", "zero", 10),
        "tint_next",
        ("j", TINT_NEXT), ("nop",),
    ]
    code = assemble(src, CAVE)
    labels, pc = {}, CAVE
    for ln in src:
        if isinstance(ln, str):
            labels[ln] = pc
        else:
            pc += 4
    if CAVE + len(code) > CAVE_END:
        raise CodeError(f"routines are {len(code)} bytes, the cave {CAVE_END - CAVE}")
    return code, {k: labels[k] for k in ("input", "damage", "tint")}


def hooks() -> list[tuple[int, bytes, bytes]]:
    """(RAM address, FF7's bytes, new bytes) for every hook, the routines included (old = zeros)."""
    code, at = routines()
    return [
        (INPUT_HOOK[0], INPUT_HOOK[1], assemble([("jal", at["input"])], INPUT_HOOK[0])),
        (DAMAGE_HOOK[0], DAMAGE_HOOK[1], assemble([("jal", at["damage"]), ("nop",)], DAMAGE_HOOK[0])),
        (TINT_HOOK[0], TINT_HOOK[1], assemble([("j", at["tint"]), ("nop",)], TINT_HOOK[0])),
        (CAVE, bytes(CAVE_END - CAVE), code + bytes(CAVE_END - CAVE - len(code))),
    ]


def _into_cave(code: bytes) -> bool:
    w = int.from_bytes(code[:4], "little")
    return w >> 26 in (2, 3) and CAVE <= (0x80000000 | (w & 0x3FFFFFF) << 2) < CAVE_END


def installed(module: bytes) -> bool:
    """Every hook site jumps into the cave: some version of these hooks is in `module`."""
    return all(_into_cave(bytes(module[a - BASE:a - BASE + 4])) for a, _o, _n in hooks()[:3])


def problems(module: bytes) -> list[str]:
    """What stops the hooks going into `module` (decoded BATTLE.X): bytes that are neither FF7's (or zero, for the
    routines' room) nor the hooks'."""
    out = []
    earlier = installed(module)
    for addr, old, new in hooks():
        have = bytes(module[addr - BASE:addr - BASE + len(old)])
        if earlier and (addr == CAVE or _into_cave(have)):
            continue                 # an earlier version of these hooks (a build made before a change here)
        if have not in (old, new):
            what = "the party frog's container tail (a frog model too big?)" if addr == CAVE else "FF7's code"
            out.append(f"{MODULE} {addr:#x}: expected {what}, found other bytes")
    return out


def apply(disc, log=print, dry_run: bool = False) -> list[str]:
    """The build step (after party_frog and the Snap!s' looks): the Opposite hooks and the foe-pose engine (T414)
    into BATTLE.X. Returns problems (nothing patched)."""
    module = disc.module(MODULE)
    bad = problems(module) + pose_problems(module)
    if bad or dry_run:
        return bad
    for addr, _old, new in hooks():
        disc.patch_module(MODULE, addr - BASE, new, "Do the Opposite (George 4-1: flipped menu input, x8 damage)")
    for addr, _old, new in pose_hooks():
        disc.patch_module(MODULE, addr - BASE, new, "foe poses (The Entrance's flat foes, Rotisserie's spit)")
    for addr, _old, new in rider_hooks():
        disc.patch_module(MODULE, addr - BASE, new, "Big Cat: Peterman's Transform draws the tiger without him")
    log(f"{MODULE}: Do the Opposite hooks (input {INPUT_HOOK[0]:#x}, damage {DAMAGE_HOOK[0]:#x}, "
        f"tint {TINT_HOOK[0]:#x}; routines at {CAVE:#x}); foe poses (tick {TICK_HOOK[0]:#x}, draw "
        f"{DRAW_HOOK[0]:#x}; {POSE_CUE:#x}-{POSE_END:#x})")
    return []



# -- Foe poses (T414): The Entrance flattens the foes, Rotisserie turns them on the spit ---------------------------
#
# docs/LIMITS.md "Foe poses". A fighter's model is drawn by 0x800BA5B4 (s7 = the actor): RotMatrix from the draw
# record's rotation (+0x164), then the camera and the position (0x800BAF34), then `jal 0x800BAFF8` at 0x800BA76C scales
# the root matrix by the vector at 0x1F800000 (the record's +0xA scale, or FF7's per-axis scales) and loads it into the
# GTE; every bone is composed from that matrix afterwards. The draw hook goes through that call: for a posed foe it
# scales the vector (FLAT) or turns the root matrix about the foe's middle (SPIN), then runs FF7's routine. Nothing the
# battle keeps is written (the record's rotation, position and scales, FF7's per-axis scale flag), so a pose cannot
# stick: the foe is drawn as FF7 has it the frame its pose ends, dead or alive. The clock is the battle frame's call of
# the main update (0x800D9118, `jal 0x800E0E34`; skipped while the game is paused, once a frame at 60 a second, during
# effects too): after the update it reads the cue an effect left (POSE_CUE, the mode; POSE_PHASE, the effect's frame),
# starts or renews the pose of every foe present (max HP not 0) and steps them. The state is in BATTLE.X's own zero
# bytes, so every battle starts with none.

POSE_CUE = 0x800D1600              # u8: the mode an effect asks for this frame (the tick clears it)
POSE_PHASE = 0x800D1602            # u16: the effect's frame with it (SPIN: the watchdog count that turns the spit)
POSE_STATE = 0x800D1610            # 16 bytes per actor (0-9): +0 mode, +1 lease, +2 frames, +4 angle, +6 pivot height,
                                   # +8 turn sign, +0xA frames since the last cue (to 4), +0xC angle at the start
POSE_TABLES = 0x800D1700           # FLAT's squash tables, then the routines
POSE_END = 0x800D1D00              # 0x800D1D00-0x800D21FF stay free (docs/LIMITS.md "Double Dip": the stub's map)
DEBUG_STUB = 0x800D1530            # FF7's empty 4 KB function: `jr ra` first frees the rest (as Double Dip, T388)

FLAT, SPIN = 1, 2                  # the modes
FLAT_TICKS = 132                   # frames (60 a second) a foe stays flat, the pop back up included: 2.2 s (T421: 4 s
                                   # left them lying in the battle camera for 2 s more after the effect's camera had gone,
                                   # the battle running on; now they pop up just after the battle camera is back)
SPIN_LEASE = 12                    # frames a SPIN cue lasts (the watchdog cues every 4th frame: 15 a second)
SPIN_STEP = 160                    # 1/4096 turns per watchdog frame: the spit's (lil_jerry_snaps.SPIT_SPIN)
SPIN_TICK = SPIN_STEP // 4         # ... per battle frame
SPIN_FINISH = 3 * SPIN_TICK        # ... once the effect is over: the rest of the turn in at most 0.6 s

MAIN_UPDATE = 0x800E0E34
SCALE_LOAD = 0x800BAFF8            # (matrix, scale vector): ScaleMatrix, then into the GTE
ROT_MATRIX = 0x8003BF8C            # SCUS RotMatrix(SVECTOR *, MATRIX *) (lil_jerry_props)
BONE_POS = 0x800D3994              # (actor, bone, s16 out[3]): a bone's world position
MODEL_POS = 0x80151A4C             # draw record +0x16C: s16 x, y, z (y up is negative); its rotation is +0x164
TICK_HOOK = (0x800D9118, bytes.fromhex("8d83030c"))       # jal 0x800E0E34
DRAW_HOOK = (0x800BA76C, bytes.fromhex("feeb020c"))       # jal 0x800BAFF8 (delay slot: lui a1, 0x1F80)

# FLAT's squash, (y scale, x and z scale) in 1/4096: the first frames after the cue (the last entry is held), then the
# pop back up, indexed by the lease left (entry 0: the last frame)
FLAT_IN = [(2600, 4700), (1300, 5300), (700, 5800), (480, 6000), (420, 6100), (450, 6000)]
FLAT_OUT = [(4096, 4096), (4100, 4096), (4110, 4090), (4100, 4080), (4050, 4100), (3950, 4150), (3850, 4250),
            (3800, 4300), (3900, 4200), (4200, 4000), (4600, 3800), (5000, 3600), (5300, 3400), (5400, 3300),
            (5000, 3400), (4200, 3600), (3200, 4000), (2200, 4600), (1300, 5200), (700, 5700)]


def _mul(d: str, a: str, b: str, shift: bool = True) -> list[tuple]:
    """d = a * b (>> 12): two instructions after mflo before any other mult (the R3000's HI/LO hazard)."""
    return [("mult", a, b), ("mflo", d), ("nop",), ("nop",)] + ([("sra", d, d, 12)] if shift else [])


def _times(d: str, s: str, n: int) -> list[tuple]:
    """d = s * n for the constants used here, by shifts (n = 0x68 or 0xB9C)."""
    if n == 0x68:
        return [("sll", d, s, 6), ("sll", "at", s, 5), ("addu", d, d, "at"), ("sll", "at", s, 3), ("addu", d, d, "at")]
    if n == 0xB9C:                 # ((s * 3 * 31) * 8 - s) * 4
        return [("sll", "at", s, 1), ("addu", "at", "at", s), ("sll", d, "at", 5), ("subu", d, d, "at"),
                ("sll", d, d, 3), ("subu", d, d, s), ("sll", d, d, 2)]
    raise ValueError(n)


def pose_tables() -> bytes:
    import struct
    return b"".join(struct.pack("<hh", *e) for e in FLAT_IN + FLAT_OUT)


def pose_routines() -> tuple[bytes, dict[str, int]]:
    """The tables, the tick and draw routines, assembled at POSE_TABLES; returns the bytes and where each starts."""
    tables = pose_tables()
    at_in, at_out = POSE_TABLES, POSE_TABLES + 4 * len(FLAT_IN)
    code_at = POSE_TABLES + ((len(tables) + 15) & ~15)
    hi, _ = hi_lo(POSE_CUE)
    lo_cue, lo_phase, lo_state = (a - (hi << 16) for a in (POSE_CUE, POSE_PHASE, POSE_STATE))
    hp_hi, hp_lo = hi_lo(ACTORS + 0x30)
    mp_hi, mp_lo = hi_lo(MODEL_POS)
    in_hi, in_lo = hi_lo(at_in)
    out_hi, out_lo = hi_lo(at_out)
    rows = [                       # each row of the root matrix: t += M (0, dy, dz); then M = M x R_x(angle)
        ("addu", "v0", "a0", "zero"), ("addiu", "v1", "a0", 0x14), ("ori", "a2", "zero", 3),
        "row",
        ("lh", "t4", (2, "v0")), ("lh", "t5", (4, "v0")), ("lw", "t6", (0, "v1")),
        *_mul("t7", "t4", "t2", False), *_mul("t0", "t5", "t3", False),
        ("addu", "t7", "t7", "t0"), ("sra", "t7", "t7", 12), ("addu", "t6", "t6", "t7"), ("sw", "t6", (0, "v1")),
        *_mul("t7", "t4", "t8", False), *_mul("t0", "t5", "t9", False),
        ("addu", "t7", "t7", "t0"), ("sra", "t7", "t7", 12),
        *_mul("t0", "t5", "t8", False), *_mul("t6", "t4", "t9", False),
        ("subu", "t0", "t0", "t6"), ("sra", "t0", "t0", 12),
        ("sh", "t7", (2, "v0")), ("sh", "t0", (4, "v0")),
        ("addiu", "a2", "a2", -1), ("addiu", "v0", "v0", 6), ("bgtz", "a2", "row"), ("addiu", "v1", "v1", 4),
    ]
    src: list = [
        "tick",
        ("addiu", "sp", "sp", -48), ("sw", "ra", (40, "sp")), ("sw", "s0", (36, "sp")), ("sw", "s1", (32, "sp")),
        ("sw", "s2", (28, "sp")),
        ("jal", MAIN_UPDATE), ("nop",),
        ("lui", "s2", hi),
        ("lbu", "t0", (lo_cue, "s2")), ("lhu", "t1", (lo_phase, "s2")),
        ("beq", "t0", "zero", "step0"), ("sb", "t0", (16, "sp")),
        ("sh", "t1", (18, "sp")), ("sb", "zero", (lo_cue, "s2")),
        ("ori", "s0", "zero", 4),
        "cue",                                         # s0 = actor 4..9, s1 = its state
        ("sll", "s1", "s0", 4), ("addu", "s1", "s1", "s2"), ("addiu", "s1", "s1", lo_state),
        *_times("t1", "s0", 0x68), ("lui", "t2", hp_hi), ("addu", "t2", "t2", "t1"), ("lw", "t2", (hp_lo, "t2")),
        ("lbu", "t3", (0, "s1")), ("lbu", "t0", (16, "sp")),
        ("beq", "t2", "zero", "cue_next"), ("nop",),   # no foe there (max HP 0)
        ("bne", "t3", "zero", "cue_renew"), ("nop",),
        ("sb", "t0", (0, "s1")), ("sh", "zero", (2, "s1")), ("sh", "zero", (4, "s1")), ("sh", "zero", (0xA, "s1")),
        ("ori", "t1", "zero", FLAT), ("bne", "t0", "t1", "cue_spin"), ("ori", "t1", "zero", FLAT_TICKS),
        ("beq", "zero", "zero", "cue_next"), ("sb", "t1", (1, "s1")),
        "cue_spin",                                    # SPIN: the lease, the angle's start, the pivot and the sign
        ("ori", "t1", "zero", SPIN_LEASE), ("sb", "t1", (1, "s1")),
        ("lhu", "t1", (18, "sp")), ("ori", "t2", "zero", SPIN_STEP), *_mul("t1", "t1", "t2", False),
        ("sh", "t1", (0xC, "s1")),
        ("addu", "a0", "s0", "zero"), ("ori", "a1", "zero", 0), ("jal", BONE_POS), ("addiu", "a2", "sp", 20),
        *_times("t2", "s0", 0xB9C), ("lui", "t1", mp_hi), ("addu", "t1", "t1", "t2"),
        ("lh", "t3", (mp_lo + 2, "t1")), ("lh", "t4", (22, "sp")),          # its floor y, its root bone's y
        ("lh", "t5", (mp_lo - 6, "t1")),                                    # its facing (rotation y, record +0x166)
        ("subu", "t4", "t4", "t3"), ("sh", "t4", (6, "s1")),                # the pivot's height (negative: up)
        ("addiu", "t5", "t5", 1024), ("andi", "t5", "t5", 0xFFF), ("sltiu", "t5", "t5", 2048),
        ("bne", "t5", "zero", "cue_sign"), ("ori", "t4", "zero", 1),
        ("addiu", "t4", "zero", -1),                   # facing the party: its x is the world's -x
        "cue_sign",
        ("beq", "zero", "zero", "cue_next"), ("sh", "t4", (8, "s1")),
        "cue_renew",                                   # already posed: only SPIN renews (its lease, its phase)
        ("bne", "t3", "t0", "cue_next"), ("ori", "t1", "zero", SPIN),
        ("bne", "t0", "t1", "cue_next"), ("ori", "t1", "zero", SPIN_LEASE),
        ("sb", "t1", (1, "s1")), ("sh", "zero", (0xA, "s1")),
        "cue_next",
        ("addiu", "s0", "s0", 1), ("slti", "t1", "s0", 10),
        ("bne", "t1", "zero", "cue"), ("nop",),
        "step0",
        ("ori", "s0", "zero", 4),
        "step",                                        # every posed foe, a frame on
        ("sll", "s1", "s0", 4), ("addu", "s1", "s1", "s2"), ("addiu", "s1", "s1", lo_state),
        ("lbu", "t0", (0, "s1")), ("lbu", "t3", (1, "s1")),
        ("beq", "t0", "zero", "step_next"), ("lhu", "t2", (2, "s1")),
        ("nop",), ("addiu", "t2", "t2", 1), ("sh", "t2", (2, "s1")),
        ("ori", "t1", "zero", FLAT), ("bne", "t0", "t1", "step_spin"), ("nop",),
        ("addiu", "t3", "t3", -1), ("sb", "t3", (1, "s1")),
        ("bgtz", "t3", "step_next"), ("nop",),
        ("beq", "zero", "zero", "step_next"), ("sb", "zero", (0, "s1")),            # FLAT is over
        "step_spin",
        ("lhu", "t4", (4, "s1")),
        ("blez", "t3", "step_finish"), ("nop",),
        ("addiu", "t3", "t3", -1), ("sb", "t3", (1, "s1")),
        # the angle: the effect's frame x SPIN_STEP, less its start, plus SPIN_TICK a frame since the cue
        ("lhu", "t1", (lo_phase, "s2")), ("ori", "t2", "zero", SPIN_STEP), *_mul("t1", "t1", "t2", False),
        ("lhu", "t2", (0xC, "s1")), ("lhu", "t5", (0xA, "s1")), ("ori", "t6", "zero", SPIN_TICK),
        ("subu", "t1", "t1", "t2"), *_mul("t6", "t5", "t6", False),
        ("addu", "t1", "t1", "t6"), ("sh", "t1", (4, "s1")),
        ("sltiu", "t6", "t5", 4), ("beq", "t6", "zero", "step_next"), ("addiu", "t5", "t5", 1),
        ("beq", "zero", "zero", "step_next"), ("sh", "t5", (0xA, "s1")),
        "step_finish",                                 # no more cues: finish the turn quickly, then upright
        ("addiu", "t5", "t4", SPIN_FINISH), ("sh", "t5", (4, "s1")),
        ("xor", "t6", "t4", "t5"), ("srl", "t6", "t6", 12), ("andi", "t6", "t6", 0xF),
        ("beq", "t6", "zero", "step_next"), ("nop",),
        ("sb", "zero", (0, "s1")),
        "step_next",
        ("addiu", "s0", "s0", 1), ("slti", "t1", "s0", 10),
        ("bne", "t1", "zero", "step"), ("nop",),
        ("lw", "ra", (40, "sp")), ("lw", "s0", (36, "sp")), ("lw", "s1", (32, "sp")), ("lw", "s2", (28, "sp")),
        ("jr", "ra"), ("addiu", "sp", "sp", 48),

        "draw",                                        # a0 = the root matrix, a1 = 0x1F800000 (the scale), s7 = actor
        ("andi", "t0", "s7", 0xFF), ("sltiu", "t1", "t0", 10),
        ("beq", "t1", "zero", "draw_go"), ("sll", "t1", "t0", 4),
        ("lui", "t2", hi), ("addu", "t2", "t2", "t1"), ("addiu", "t2", "t2", lo_state),
        ("lbu", "t3", (0, "t2")), ("ori", "t1", "zero", FLAT),
        ("beq", "t3", "zero", "draw_go"), ("nop",),
        ("bne", "t3", "t1", "draw_spin"), ("nop",),
        ("lhu", "t4", (2, "t2")), ("lbu", "t5", (1, "t2")),
        ("nop",), ("sltiu", "t6", "t5", len(FLAT_OUT) + 1),
        ("beq", "t6", "zero", "flat_in"), ("sll", "t6", "t5", 2),
        ("lui", "t7", out_hi), ("addu", "t7", "t7", "t6"),
        ("lh", "t8", (out_lo - 4, "t7")), ("lh", "t9", (out_lo - 2, "t7")),
        ("beq", "zero", "zero", "flat_apply"), ("nop",),
        "flat_in",
        ("addiu", "t4", "t4", -1), ("sltiu", "t6", "t4", len(FLAT_IN)),
        ("bne", "t6", "zero", "flat_row"), ("nop",),
        ("ori", "t4", "zero", len(FLAT_IN) - 1),
        "flat_row",
        ("sll", "t6", "t4", 2), ("lui", "t7", in_hi), ("addu", "t7", "t7", "t6"),
        ("lh", "t8", (in_lo, "t7")), ("lh", "t9", (in_lo + 2, "t7")),
        "flat_apply",                                  # t8: the y scale, t9: x and z
        ("lw", "t1", (0, "a1")), ("lw", "t3", (4, "a1")), ("lw", "t4", (8, "a1")),
        *_mul("t1", "t1", "t9"), *_mul("t3", "t3", "t8"), *_mul("t4", "t4", "t9"),
        ("sw", "t1", (0, "a1")), ("sw", "t3", (4, "a1")), ("sw", "t4", (8, "a1")),
        "draw_go",
        ("j", SCALE_LOAD), ("nop",),
        "draw_spin",                                   # turn the root about the pivot: angle x the foe's sign
        ("addiu", "sp", "sp", -64), ("sw", "ra", (56, "sp")), ("sw", "a0", (52, "sp")), ("sw", "a1", (48, "sp")),
        ("sw", "s0", (44, "sp")), ("addu", "s0", "t2", "zero"),
        ("lh", "t1", (4, "s0")), ("lh", "t3", (8, "s0")), ("nop",),
        *_mul("t1", "t1", "t3", False),
        ("sh", "t1", (16, "sp")), ("sh", "zero", (18, "sp")), ("sh", "zero", (20, "sp")), ("sh", "zero", (22, "sp")),
        ("addiu", "a0", "sp", 16), ("jal", ROT_MATRIX), ("addiu", "a1", "sp", 24),
        ("lh", "t8", (24 + 8, "sp")), ("lh", "t9", (24 + 14, "sp")),        # cos, sin
        ("lh", "t1", (6, "s0")), ("lw", "a0", (52, "sp")),                   # the pivot's height, the matrix
        *_mul("t2", "t8", "t1"), ("subu", "t2", "t1", "t2"),                # dy = h - h cos
        *_mul("t3", "t9", "t1"), ("subu", "t3", "zero", "t3"),              # dz = -h sin
        *rows,
        ("lw", "ra", (56, "sp")), ("lw", "a1", (48, "sp")), ("lw", "s0", (44, "sp")),
        ("j", SCALE_LOAD), ("addiu", "sp", "sp", 64),
    ]
    code = assemble(src, code_at)
    labels, pc = {}, code_at
    for ln in src:
        if isinstance(ln, str):
            labels[ln] = pc
        else:
            pc += 4
    blob = tables.ljust(code_at - POSE_TABLES, b"\0") + code
    if POSE_TABLES + len(blob) > POSE_END:
        raise CodeError(f"the pose routines end at {POSE_TABLES + len(blob):#x}, past {POSE_END:#x}")
    return blob, {k: labels[k] for k in ("tick", "draw")}


def pose_hooks() -> list[tuple[int, bytes, bytes]]:
    """(RAM address, FF7's bytes, new bytes) for the foe-pose engine: the stub's `jr ra`, the state and routines
    (FF7's zeros), the two call sites."""
    import struct
    blob, at = pose_routines()
    return [
        (DEBUG_STUB, bytes(8), struct.pack("<II", 0x03E00008, 0)),
        (POSE_CUE, bytes(POSE_END - POSE_CUE), bytes(POSE_TABLES - POSE_CUE) + blob.ljust(POSE_END - POSE_TABLES, b"\0")),
        (TICK_HOOK[0], TICK_HOOK[1], assemble([("jal", at["tick"])], TICK_HOOK[0])),
        (DRAW_HOOK[0], DRAW_HOOK[1], assemble([("jal", at["draw"])], DRAW_HOOK[0])),
    ]


def _into(code: bytes, lo: int, hi: int) -> bool:
    w = int.from_bytes(code[:4], "little")
    return w >> 26 in (2, 3) and lo <= (0x80000000 | (w & 0x3FFFFFF) << 2) < hi


def pose_problems(module: bytes) -> list[str]:
    """What stops the pose engine going into `module`: bytes that are neither FF7's nor the engine's (an earlier
    version of the engine, its call sites jumping into its room, is replaced)."""
    out = []
    hooks = pose_hooks() + rider_hooks()
    earlier = all(_into(bytes(module[a - BASE:a - BASE + 4]), POSE_TABLES, POSE_END) for a, _o, _n in hooks[2:4])
    rider = _into(bytes(module[RIDER_HOOK[0] - BASE:RIDER_HOOK[0] - BASE + 4]), RIDER_CODE, RIDER_END)
    for addr, old, new in hooks:
        have = bytes(module[addr - BASE:addr - BASE + len(old)])
        if earlier and addr != DEBUG_STUB and addr not in (RIDER_CODE, RIDER_HOOK[0], WEAPON_HOOK[0]):
            continue
        if rider and addr in (RIDER_CODE, RIDER_HOOK[0], WEAPON_HOOK[0]):
            continue
        if have not in (old, new):
            out.append(f"{MODULE} {addr:#x}: expected FF7's bytes for the foe poses, found other bytes")
    return out


# -- Big Cat (T414): Peterman's Transform shows the tiger alone -----------------------------------------------------
#
# docs/LIMITS.md "Big Cat". Cait Sith's Transform (GATTAI) hides the other two members and grows his battle model to
# twice its size (draw record +0xA, 0x1000 -> 0x2000 by the job at 0x800C55B8). The model draw (0x800BA5B4) walks the
# bones (s2) of actor s4 (record offset s0) and draws each bone's part unless its pointer (record +0x7C + 4 x bone, read
# at 0x800BA874) is 0. That load goes through RIDER: for party member s4 whose character is Cait Sith (savemap party
# byte 6) while his scale is over 0x1000, the rider's bones (KETCY 12-39: Cait Sith's, on the moogle's back; the
# stuffed tiger is 0-11 and 40-46) read as no part, so only the tiger is drawn. Nothing is written: back at his own
# size (the battle's end, a KO) he is drawn whole. His weapon (the megaphone in the rider's hand, drawn by 0x800BB030
# from the weapon's own part table, read at 0x800BB18C) goes the same way.

RIDER_HOOK = (0x800BA874, bytes.fromhex("0000428c"))      # lw v0, 0(v0): bone s2's part
WEAPON_HOOK = (0x800BB18C, bytes.fromhex("0000638c"))     # lw v1, 0(v1): the weapon's part (0x800BB030; actor s1)
RIDER_CODE = POSE_END              # 0x800D1D00
RIDER_END = 0x800D1E00
RIDER_BONES = (12, 40)             # KETCY's rider: bones 12-39 (peterman_ff7: the rider on Cait Sith's bones)
CAIT_SITH = 6
PARTY = 0x8009CBDC                 # savemap +0x4F8: the party's character ids
MODEL_SCALE = 0x801518EA           # draw record +0xA


def _cat(actor: str, then: list) -> list:
    """Branch to "out" unless party member `actor` is Cait Sith at more than his own size (t7-t9 used); `then`
    follows in the fall-through."""
    ph, pl = hi_lo(PARTY)
    sh, sl = hi_lo(MODEL_SCALE)
    return [("sltiu", "t7", actor, 3), ("beq", "t7", "zero", "out"), ("nop",),
            *_times("t8", actor, 0xB9C), ("lui", "at", sh), ("addu", "t8", "t8", "at"), ("lh", "t8", (sl, "t8")),
            ("lui", "t9", ph), ("slti", "t8", "t8", 0x1001), ("bne", "t8", "zero", "out"), ("addu", "t9", "t9", actor),
            ("lbu", "t9", (pl, "t9")), ("nop",), ("addiu", "t9", "t9", -CAIT_SITH),
            ("bne", "t9", "zero", "out"), ("nop",), *then]


def rider_routine() -> tuple[bytes, int]:
    """`body` (the bones' part load: v0, actor s4, bone s2) and `weapon` (the weapon's part load in 0x800BB030:
    v1, actor s1). Returns the code and where `weapon` starts."""
    lo, hi = RIDER_BONES
    body = [("lw", "v0", (0, "v0")), ("addiu", "t7", "s2", -lo), ("sltiu", "t7", "t7", hi - lo),
            ("beq", "t7", "zero", "out"), ("nop",), *_cat("s4", [("addu", "v0", "zero", "zero")]),
            "out", ("jr", "ra"), ("nop",)]
    weapon = [("lw", "v1", (0, "v1")), *_cat("s1", [("addu", "v1", "zero", "zero")]), "out", ("jr", "ra"), ("nop",)]
    a = assemble(body, RIDER_CODE)
    b = assemble(weapon, RIDER_CODE + len(a))
    if RIDER_CODE + len(a) + len(b) > RIDER_END:
        raise CodeError(f"the rider routines are {len(a) + len(b)} bytes")
    return a + b, RIDER_CODE + len(a)


def rider_hooks() -> list[tuple[int, bytes, bytes]]:
    code, weapon = rider_routine()
    return [(RIDER_CODE, bytes(RIDER_END - RIDER_CODE), code.ljust(RIDER_END - RIDER_CODE, b"\0")),
            (RIDER_HOOK[0], RIDER_HOOK[1], assemble([("jal", RIDER_CODE)], RIDER_HOOK[0])),
            (WEAPON_HOOK[0], WEAPON_HOOK[1], assemble([("jal", weapon)], WEAPON_HOOK[0]))]
