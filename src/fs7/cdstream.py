"""Streamed CD reads for FF7's LZSS files: an exe patch to the boot executable's CD driver (T488).

**What FF7 does.** Every LZSS file the field and battle modules load (maps' MIM/DAT/BSX, party models, stages,
enemies, FIELD.TDB, ...) goes through one path of the executable's CD state machine (RAM 0x80071A60, one state step
per frame from `0x80034B44`): state 11 Setlocs, 12 waits for it, 13 `CdRead`s **9 sectors** into an 18 KB bounce
buffer (0x800698F0), 14 waits for libcd to finish (it pauses the drive), then a coroutine decoder (0x80034D5C)
decodes those 9 sectors straight into the destination and the next chunk starts over at state 11. Each chunk costs
~12-13 frames for ~4 frames of data: the drive pauses and restarts (seek, rotational latency) every 18 KB, and the
state machine spends a frame per step. A 160-sector map MIM took 215 frames; streamed it takes ~70.

**What this does.** States 11/12 keep FF7's Setloc/sync/retry/timeout logic (compacted); when the Setloc completes
the driver issues ONE `CdRead` for the rest of the file into the bounce buffer used as an 8-sector ring (16 KB). A
wrapper around libcd's ready callback (0x800418D8) wraps libcd's write pointer at the ring's end and refuses
sectors once the ring is full (flow control: it then re-Setlocs at the first sector not yet taken, so nothing
depends on the drive's or the emulator's speed; Turbo CD exercises it on every file). Each step a ring-aware
decoder consumes whatever has arrived; it is FF7's algorithm byte for byte (4 KB window addressed in the output,
zeros before the destination's start, FF7's zero-fill quirk), checked against `fs7.lzss` on every file of dozens
of map and battle loads, normal speed and Turbo (`DEBUG` build: the game parks at each file's end for the check).

**Real hardware (R3000A).** The code is static in the boot executable (no code written at run time, so no I-cache
flush); `check_hazards` rejects a load whose register the next instruction reads (load delay slot) and a branch in
another's delay slot; every word access is aligned (the ring starts word aligned, the file header is its first
word); the ready-callback wrapper runs in libcd's interrupt context and only uses caller-saved registers and 24
bytes of stack; libcd's CdRead installs the wrapper for every read (it handles data-ready events in state 14
and bounds late payloads during Setloc and sync), so no sector can arrive between ReadN and the wrapper. libcd's own timeout retry (in CdReadSync) restarts the read from its start: the wrapper refuses sectors
already decoded (and the decoder waits whenever its input limit is not past what it consumed), then the driver
re-Setlocs at the first sector not decoded. A read error (libcd's sector position check) does the same. Both
are exercised headless by poking libcd's state mid-file (remaining = -1; last-sector time = 0), every file
checked against fs7.lzss, on PCSX ReARMed and Beetle PSX.

Space: states 11-14 (0x800347B4-0x80034A58), the old chunk decoder (0x80034D2C-0x80034F3C), and the dispatcher
(compacted, with the new decoder init) - all FF7 code this replaces; variables in FF7's decoder variables
(0x80034CF0-0x80034D18). The three discs' executables are identical and get identical patches (T147: the booted
disc's executable stays in RAM across a disc change).
"""
from .battlecode import assemble, hi_lo

BUF, RING = 0x800698F0, 0x4000
MASK = RING - 1
BUF_END = BUF + RING
VHI = 0x8003                              # decoder vars at 0x80034CF0.. (FF7's own, zero in the exe; lui 0x8003)
IN, OUT, FLG, DST0, LEFT, BASE, MASKV, DBG = (0x4CF0 + 4 * i for i in range(8))
IRQ_TICK, IRQ_COUNT = 0x4D10, 0x4D14       # the last two words of FF7's unused decoder state
VBLANK = 0x1568                           # libetc's VSync(-1) reads this word at 0x8003CF20 (lui 0x8005)
WBASE, REQ, STALL = 0x1A70, 0x1A74, 0x1A78                 # stream vars beside FF7's CD record (lui 0x8007;
                                                            # nothing reads or writes 0x80071A70-7F)
SAVED_COUNT = 0x1A20                      # length libcd restores when it retries the last CdRead
REMAIN, BUFPTR = 0x1A34, 0x1A28                             # libcd CdRead vars (lui 0x8005)
ORIG_CB, CDREAD, CDREADSYNC, INTTOPOS, READBREAK = 0x800418D8, 0x80041D28, 0x80041E30, 0x8003E2D0, 0x80041CD4
CDCONTROLF, CDSYNC, VSYNC = 0x8003DFD4, 0x8003DE2C, 0x8003CEDC
STATE, POSREC, TOTAL, START, RETRY, VLAST, VCNT = 0x1A60, 0x1A68, 0x1A6C, -0x6718, -0x6714, -0x1F10, -0x1F0C  # lui 0x8007
ERRF, DRVRESET, DRVINIT = 0x80034CAC, 0x80034104, 0x80034150
DEBUG = False                            # oracle build: park at each file's end until the host checked it
FINISH_DEBUG = [("lui", "t0", VHI), ("sw", "s1", (DBG, "t0")),
                "spin", ("lw", "v0", (DBG, "t0")), ("nop",), ("bne", "v0", "zero", "spin"), ("nop",)]
TABLE = 0x8004A634                       # state handler table (exe data)
INIT_CALL = 0x80033EB8                   # jal 0x80034D2C (decoder init) in the LZS request
CDREAD_CB = 0x80041C54                   # CdRead's "lui a0, 0x8004; addiu a0, a0, 0x18D8": its sector callback
ENDING = "FIELD/ENDING.X"                # the one module that calls FF7's coroutine decoder itself (RAM to RAM)
ENDING_CALLS = (0x80034D2C, 0x80034D5C)  # its init(src, dest) and decode() calls
BATTLE = "BATTLE/BATTLE.X"               # battle TIM uploads (0x800D2980) queue LoadImage pointers into 0x801B0000
BATTLE_BASE = 0x800A0000
BATTLE_DEBUG_STUB = 0x800D1530           # FF7's 4 KB nop stub; `jr ra; nop` frees 0x800D1538-0x800D252F
BATTLE_TIM_FLUSH = 0x800D2508            # 10 words (0x800D2508-0x800D252F), after Double Dip's flags at 0x800D2500
BATTLE_TIM_FLUSH_END = 0x800D2530        # stub's own `jr ra; nop` sits at 0x800D2530
BATTLE_TIM_HOOK = 0x800D29BC             # epilogue of 0x800D2980: lw ra, 0x18(sp); lw s1, 0x14(sp)
BATTLE_TIM_HOOK_FF7 = bytes.fromhex("1800bf8f" "1400b18f")
BATTLE_VRAM_DRAIN = 0x800D25E8           # drains battle's deferred VRAM queue (0x800F4BAC .. *0x800F01DC)
BATTLE_DRAWSYNC = 0x80043DD8             # SCUS DrawSync(0): waits for queued GPU DMAs to finish
REGION_A = (0x800347B4, 0x80034A58)      # old states 11-14
REGION_B = (0x80034D2C, 0x80034F3C)      # old init + chunk decoder
REGION_D = (0x80034B44, 0x80034BB0)      # old dispatcher: compacted + the stream init
LOADS = ("lb", "lh", "lw", "lbu", "lhu")


def la(reg, addr):
    hi, lo = hi_lo(addr)
    return [("lui", reg, hi), ("addiu", reg, reg, lo)]


def mv(d, s):
    return ("addu", d, s, "zero")


def labels_of(lines, at):
    out, pc = {}, at
    for ln in lines:
        if isinstance(ln, str):
            out[ln] = pc
        else:
            pc += 4
    return out


def reads(ins):
    """Registers an instruction reads (for the load-delay check)."""
    op, *a = ins
    if op in ("nop", "j", "jal", "lui"):
        return set()
    if op in ("jr", "jalr"):
        return {a[0]}
    if op in ("sll", "srl", "sra"):
        return {a[1]}
    if op in LOADS:
        return {a[1][1]}
    if op in ("sb", "sh", "sw"):
        return {a[0], a[1][1]}
    if op in ("beq", "bne"):
        return {a[0], a[1]}
    if op in ("blez", "bgtz", "bltz", "bgez"):
        return {a[0]}
    if op in ("addu", "subu", "and", "or", "xor", "slt", "sltu"):
        return {a[1], a[2]}
    return {a[1]}                         # addiu, ori, andi, slti, sltiu


def check_hazards(lines):
    """R3000A: the instruction after a load must not read the loaded register (load delay slot), in either
    order of the code or when the load sits in a branch's delay slot and the target's first instruction reads
    it; a branch or jump must not sit in another's delay slot."""
    ins = [ln for ln in lines if not isinstance(ln, str)]
    labels = labels_of(lines, 0)
    br = ("beq", "bne", "blez", "bgtz", "bltz", "bgez", "j", "jal", "jr", "jalr")
    for i in range(len(ins) - 1):
        op = ins[i][0]
        if op in LOADS and ins[i][1] != "zero" and ins[i][1] in reads(ins[i + 1]):
            raise ValueError(f"load-delay hazard at #{i}: {ins[i]} then {ins[i + 1]}")
        if op in br and ins[i + 1][0] in br:
            raise ValueError(f"branch in a delay slot at #{i}: {ins[i]} {ins[i + 1]}")
        if op in br and ins[i + 1][0] in LOADS and isinstance(ins[i][-1], str):
            target = ins[labels[ins[i][-1]] // 4]
            if ins[i + 1][1] in reads(target):
                raise ValueError(f"load-delay hazard at the target of #{i}: {ins[i + 1]} then {target}")


def region_d(body):
    disp = [
        ("lui", "v0", 0x8007), ("lw", "v0", (STATE, "v0")), ("addiu", "sp", "sp", -0x18), ("sw", "ra", (0x10, "sp")),
        ("sll", "v0", "v0", 2), ("lui", "at", 0x8005), ("addu", "at", "at", "v0"), ("lw", "v0", (-0x59CC, "at")),
        ("nop",), ("jalr", "v0"), ("nop",),
        ("lw", "ra", (0x10, "sp")), ("lui", "v0", 0x8007), ("lw", "v0", (STATE, "v0")),
        ("jr", "ra"), ("addiu", "sp", "sp", 0x18),
    ]
    init = [
        "sinit",                          # the LZS request's init(ring, dest): stream vars, then the ring mask
        ("lui", "t8", 0x8007), ("sw", "zero", (WBASE, "t8")), ("sw", "zero", (REQ, "t8")),
        ("sw", "zero", (STALL, "t8")), ("j", "body"), ("addiu", "v1", "zero", MASK),
    ]
    # ENDING.X uses a linear source. Both init entries share the remaining decoder setup.
    return disp + init + [
        "cinit", ("addiu", "v1", "zero", -1),
        "body", ("lui", "t9", VHI), ("sw", "a0", (BASE, "t9")),
        ("j", body), ("sw", "v1", (MASKV, "t9")),
    ]


def region_a_compat():
    return [
        "body_init", ("sw", "zero", (IRQ_COUNT, "t9")),
        ("addiu", "v0", "zero", -1), ("sw", "v0", (LEFT, "t9")),
        ("sw", "zero", (IN, "t9")), ("sw", "a1", (OUT, "t9")), ("sw", "zero", (FLG, "t9")),
        ("jr", "ra"), ("sw", "a1", (DST0, "t9")),
    ]


def region_b(count_irq):
    def rd(dst):                         # dst = source byte at IN; IN++ (dst not read by the next instruction)
        return [("and", "v1", "t1", "t8"), ("addu", "v1", "v1", "t6"), ("lbu", dst, (0, "v1")), ("addiu", "t1", "t1", 1)]
    dec = [
        "cdec",                           # ENDING.X's decode(): all of it, in one call (returns 0: done)
        ("lui", "a0", 0x7FFF),
        "dec",                            # dec(limit): v0 = 0 when the file is decoded, 1 when it needs more input
        ("lui", "t9", VHI),
        ("lw", "t1", (IN, "t9")), ("lw", "t2", (OUT, "t9")), ("lw", "t3", (FLG, "t9")),
        ("lw", "t4", (DST0, "t9")), ("lw", "t5", (LEFT, "t9")), ("lw", "t6", (BASE, "t9")), ("lw", "t8", (MASKV, "t9")),
        ("bgez", "t5", "tok"), ("subu", "v0", "a0", "t1"),
        ("slti", "v1", "v0", 4), ("bne", "v1", "zero", "yield"), ("nop",),
        ("lw", "t5", (0, "t6")), ("addiu", "t1", "t1", 4),               # the header (u32 compressed length)
        "tok",
        ("blez", "t5", "done"), ("andi", "v1", "t3", 0x100),
        ("bne", "v1", "zero", "flag"), ("nop",),
        ("slt", "v1", "t1", "a0"), ("beq", "v1", "zero", "yield"), ("nop",),   # IN >= limit: wait (libcd's
        *rd("t3"),                                                                # retry can move it back)
        ("addiu", "t5", "t5", -1),
        ("ori", "t3", "t3", 0xFF00),
        ("blez", "t5", "done"),
        "flag",
        ("andi", "v0", "t3", 1),                                           # (also blez's delay slot: harmless)
        ("beq", "v0", "zero", "ref"), ("nop",),
        ("slt", "v1", "t1", "a0"), ("beq", "v1", "zero", "yield"), ("nop",),
        *rd("v0"),
        ("addiu", "t5", "t5", -1),
        ("sb", "v0", (0, "t2")), ("addiu", "t2", "t2", 1),
        ("beq", "zero", "zero", "tok"), ("srl", "t3", "t3", 1),
        "ref",
        ("subu", "v0", "a0", "t1"), ("slti", "v1", "v0", 2), ("bne", "v1", "zero", "yield"), ("nop",),
        *rd("a1"), *rd("a2"),
        ("addiu", "t5", "t5", -2),
        ("andi", "v0", "a2", 0xF0), ("sll", "v0", "v0", 4), ("or", "a1", "a1", "v0"),
        ("andi", "v0", "a2", 0xF), ("addu", "t7", "t2", "v0"), ("addiu", "t7", "t7", 3),
        ("addiu", "v0", "a1", -0xFEE), ("subu", "v1", "t2", "t4"), ("subu", "v0", "v1", "v0"),
        ("andi", "v0", "v0", 0xFFF), ("subu", "a3", "t2", "v0"),
        "zf",                                                              # FF7: zeros while the source is before dest
        ("sltu", "v0", "a3", "t4"), ("beq", "v0", "zero", "cp1"), ("sltu", "v0", "t2", "t7"),
        ("sb", "zero", (0, "t2")), ("addiu", "t2", "t2", 1), ("beq", "zero", "zero", "zf"), ("addiu", "a3", "a3", 1),
        "cp",
        ("sltu", "v0", "t2", "t7"),
        "cp1",
        ("beq", "v0", "zero", "nx"), ("nop",),
        ("lbu", "v0", (0, "a3")), ("addiu", "a3", "a3", 1), ("sb", "v0", (0, "t2")),
        ("beq", "zero", "zero", "cp"), ("addiu", "t2", "t2", 1),
        "nx",
        ("beq", "zero", "zero", "tok"), ("srl", "t3", "t3", 1),
        "done",
        ("beq", "zero", "zero", "save"), ("addiu", "v1", "zero", 0),
        "yield",
        ("addiu", "v1", "zero", 1),
        "save",
        ("sw", "t1", (IN, "t9")), ("sw", "t2", (OUT, "t9")),
        ("sw", "t3", (FLG, "t9")), ("sw", "t5", (LEFT, "t9")),
        "ret",                             # the interrupt wrapper can also return here; its result is unused
        ("jr", "ra"), mv("v0", "v1"),
    ]
    wrap = [
        "wrap",                           # every CdRead's interrupt; libcd handles non-data events, including errors
        ("lui", "t8", 0x8007), ("andi", "v0", "a0", 0xFF), ("addiu", "v1", "zero", 1),
        ("bne", "v0", "v1", "orig"), ("lui", "t7", 0x8005),
        ("j", count_irq), ("lui", "t9", VHI),
        "route",                          # count_irq loads STATE in its return jump's delay slot
        ("lw", "v1", (STALL, "t8")), ("addiu", "t0", "zero", 0xE),
        ("bne", "v0", "t0", "other"), ("lw", "v0", (WBASE, "t8")),
        ("bne", "v1", "zero", "ret"), ("lw", "v1", (REMAIN, "t7")),
        ("lw", "t0", (REQ, "t8")), ("lw", "t1", (IN, "t9")),
        ("addu", "v0", "v0", "t0"), ("subu", "v0", "v0", "v1"),   # sectors written
        ("sll", "t3", "v0", 11), ("subu", "t2", "t3", "t1"), ("addiu", "t2", "t2", 2047),
        ("sltiu", "t2", "t2", RING),       # its last byte is in [IN, IN + RING)
        ("bne", "t2", "zero", "ptr"), ("addiu", "t2", "zero", 1),
        ("sw", "t2", (STALL, "t8")), ("sw", "v0", (WBASE, "t8")),
        ("jr", "ra"), ("sw", "v1", (REQ, "t8")),
        "other",
        ("beq", "v1", "zero", "orig"), ("sltiu", "t4", "t1", 4),
        ("beq", "t4", "zero", "ret"), ("sll", "t3", "v0", 11),
        # During Setloc/sync the old CdRead can still deliver sectors. Let libcd drain each into
        # the same slot: WBASE is where the new read starts. The decoder cannot read that slot
        # again until the replacement supplies it. This keeps libcd's sector and pause timing.
        "ptr",
        ("addiu", "v1", "t8", BUF - 0x80070000),
        ("andi", "v0", "t3", MASK), ("addu", "v0", "v0", "v1"),
        ("sw", "v0", (BUFPTR, "t7")),
        "orig",
        ("j", ORIG_CB), ("nop",),
    ]
    return dec + wrap


def region_a(DEC, ROUTE):
    s11 = [
        "s11",
        ("addiu", "sp", "sp", -0x18), ("sw", "ra", (0x10, "sp")),
        ("addiu", "a0", "zero", 2), ("lui", "a1", 0x8007), ("jal", CDCONTROLF), ("addiu", "a1", "a1", POSREC),
        ("lui", "t0", 0x8007), ("addiu", "v0", "zero", 0xC), ("sw", "v0", (STATE, "t0")),
        ("sw", "zero", (VCNT, "t0")), ("beq", "zero", "zero", "out12"), ("sw", "zero", (RETRY, "t0")),
    ]
    s12 = [
        "s12",                            # Setloc sync: done -> CdRead the rest of the file; error -> retry; timeout
        ("addiu", "sp", "sp", -0x18), ("sw", "ra", (0x10, "sp")),
        ("addiu", "a0", "zero", 1), ("jal", CDSYNC), mv("a1", "zero"),
        ("addiu", "v1", "zero", 2), ("bne", "v0", "v1", "n2"), ("addiu", "v1", "zero", 5),
        # Setloc complete: state 14 first (the sector callback streams only then), then
        # CdRead(TOTAL - WBASE, BUF + (WBASE * 2048 & MASK), 0x80)
        ("lui", "t1", 0x8007), ("lw", "t0", (WBASE, "t1")), ("addiu", "v0", "zero", 0xE),
        ("lw", "a0", (TOTAL, "t1")), ("sw", "v0", (STATE, "t1")),
        ("sll", "t3", "t0", 11), ("andi", "t3", "t3", MASK),
        ("addiu", "a1", "t1", BUF - 0x80070000), ("addu", "a1", "a1", "t3"),
        ("subu", "a0", "a0", "t0"), ("sw", "a0", (REQ, "t1")),
        ("jal", CDREAD), ("addiu", "a2", "zero", 0x80),
        ("beq", "v0", "zero", "rdfail"), ("lui", "t0", 0x8007),
        ("beq", "zero", "zero", "out12"), ("sw", "zero", (STALL, "t0")),   # the new read owns the ring now
        "n2",
        ("bne", "v0", "v1", "busy"), ("lui", "t0", 0x8007),
        ("lw", "v0", (RETRY, "t0")), ("nop",), ("addiu", "v0", "v0", 1), ("sw", "v0", (RETRY, "t0")),
        ("slti", "v0", "v0", 0x10), ("bne", "v0", "zero", "to11"), ("nop",),
        ("jal", DRVRESET), ("sw", "zero", (RETRY, "t0")),
        "lp",
        ("jal", ERRF), ("addiu", "a0", "zero", 3),
        ("jal", DRVINIT), ("nop",),
        ("bne", "v0", "zero", "lp"), ("lui", "t0", 0x8007),
        "to11",
        ("addiu", "v0", "zero", 0xB),
        ("beq", "zero", "zero", "out12"), ("sw", "v0", (STATE, "t0")),
        "busy",
        ("jal", VSYNC), ("addiu", "a0", "zero", -1),
        ("lui", "t0", 0x8007), ("lw", "v1", (VLAST, "t0")), ("lw", "t1", (VCNT, "t0")),
        ("beq", "v1", "v0", "out12"), ("sw", "v0", (VLAST, "t0")),    # (equal: stores the same value)
        ("addiu", "t1", "t1", 1), ("sw", "t1", (VCNT, "t0")), ("addiu", "v1", "zero", 0xE10),
        ("bne", "t1", "v1", "out12"), ("nop",),
        "rdfail",                         # (t0 = 0x80070000) state 11 again, FF7's error pause
        ("addiu", "v0", "zero", 0xB), ("sw", "v0", (STATE, "t0")),
        ("jal", ERRF), ("addiu", "a0", "zero", 3),
        "out12",
        ("lw", "ra", (0x10, "sp")), ("nop",), ("jr", "ra"), ("addiu", "sp", "sp", 0x18),
    ]
    s14 = [
        "s14",                            # stream: decode what has arrived; restart after a stall; errors
        ("addiu", "sp", "sp", -0x20), ("sw", "ra", (0x18, "sp")), ("sw", "s0", (0x14, "sp")), ("sw", "s1", (0x10, "sp")),
        ("lui", "s0", 0x8007), ("lui", "t8", 0x8005),
        ("lw", "v1", (REMAIN, "t8")), ("lw", "t0", (WBASE, "s0")), ("lw", "t1", (REQ, "s0")),
        ("bltz", "v1", "err"), ("addu", "s1", "t0", "t1"),
        ("subu", "s1", "s1", "v1"),                                        # s1 = sectors written
        ("jal", DEC), ("sll", "a0", "s1", 11),
        ("beq", "v0", "zero", "finished"), ("lw", "v0", (STALL, "s0")),
        ("lui", "t0", VHI), ("beq", "v0", "zero", "sync"), ("lw", "t0", (IN, "t0")),
        ("addiu", "t1", "s1", 1), ("sll", "t1", "t1", 11), ("subu", "t1", "t1", "t0"),
        ("slti", "t1", "t1", RING + 1), ("beq", "t1", "zero", "out14"), ("nop",),
        "restart",                        # Setloc START + max(s1, first sector not decoded), then states 11/12
        ("lui", "t0", VHI), ("lw", "t0", (IN, "t0")), ("lui", "a1", 0x8007),
        ("srl", "t0", "t0", 11), ("slt", "t1", "s1", "t0"),
        ("beq", "t1", "zero", "r2"), ("addiu", "t1", "zero", 1), mv("s1", "t0"),
        "r2",
        ("sw", "t1", (STALL, "s0")),
        ("lw", "a0", (START, "s0")), ("sw", "s1", (WBASE, "s0")),
        ("addu", "a0", "a0", "s1"), ("jal", INTTOPOS), ("addiu", "a1", "a1", POSREC),
        ("addiu", "v0", "zero", 0xB),
        ("beq", "zero", "zero", "out14"), ("sw", "v0", (STATE, "s0")),
        "sync",                           # errors and libcd's own timeout retry (which keeps our callback)
        ("addiu", "a0", "zero", 1), ("jal", CDREADSYNC), mv("a1", "zero"),
        ("bgez", "v0", "out14"), ("nop",),
        "err",                            # read error: re-read from the first sector not yet decoded
        ("jal", ERRF), ("addiu", "a0", "zero", 3),
        ("beq", "zero", "zero", "restart"), mv("s1", "zero"),
        "finished",
        # libcd can replay its saved request after a lid change. The stream is
        # complete, so any replay only needs a single sector at its saved ring
        # slot. The next CdRead supplies its own length and destination.
        ("lui", "t8", 0x8005), ("lw", "v1", (REMAIN, "t8")), ("addiu", "s1", "zero", 1),
        ("blez", "v1", "fin2"), ("sw", "s1", (SAVED_COUNT, "t8")),
        ("jal", READBREAK), ("nop",),
        "fin2",
        *(FINISH_DEBUG if DEBUG else []),  # park only after libcd has released the buffer
        ("addiu", "s1", "zero", 0x11), ("sw", "s1", (STATE, "s0")),
        ("sw", "zero", (STALL, "s0")),    # subsequent ordinary reads may use libcd directly
        "out14",
        ("lw", "ra", (0x18, "sp")), ("lw", "s0", (0x14, "sp")), ("lw", "s1", (0x10, "sp")),
        ("jr", "ra"), ("addiu", "sp", "sp", 0x20),
    ]
    # A native double-speed drive delivers at most three sectors per NTSC VBlank.
    # Once four sectors arrive in one tick, discard further stalled IRQs until the next file.
    # At ordinary pace libcd can finish its old read into the replacement read's first slot.
    count = [
        "count_irq",
        ("lw", "t1", (IRQ_COUNT, "t9")), ("lw", "t2", (VBLANK, "t7")), ("lw", "t3", (IRQ_TICK, "t9")),
        ("sltiu", "t4", "t1", 4), ("beq", "t4", "zero", "counted"), ("sw", "t2", (IRQ_TICK, "t9")),
        ("beq", "t3", "t2", "keep_count"), ("addiu", "t1", "t1", 1), ("addiu", "t1", "zero", 1),
        "keep_count", ("sw", "t1", (IRQ_COUNT, "t9")),
        "counted", ("j", ROUTE), ("lw", "v0", (STATE, "t8")),
    ]
    return s11 + s12 + s14 + region_a_compat() + count


def build():
    lb = labels_of(region_b(0), REGION_B[0])
    a = region_a(lb["dec"], lb["route"])
    lab = labels_of(a, REGION_A[0])
    b = region_b(lab["count_irq"])
    d = region_d(lab["body_init"])
    ld = labels_of(d, REGION_D[0])
    out, info = [], {}
    for name, lines, (lo, hi) in (("A", a, REGION_A), ("B", b, REGION_B), ("D", d, REGION_D)):
        check_hazards(lines)
        code = assemble(lines, lo)
        info[name] = (len(code) // 4, (hi - lo) // 4)
        if lo + len(code) > hi:
            raise ValueError(f"region {name}: {len(code)//4} words, room {(hi-lo)//4}")
        out.append((lo, code))
    table = b"".join(x.to_bytes(4, "little") for x in (lab["s11"], lab["s12"], lab["s12"], lab["s14"]))
    out.append((TABLE + 11 * 4, table))
    out.append((INIT_CALL, assemble([("jal", ld["sinit"])], INIT_CALL)))
    out.append((CDREAD_CB, assemble(la("a0", lb["wrap"]), CDREAD_CB)))
    info.update({k: hex(v) for k, v in {**lab, **lb, **ld}.items()})
    info["ending"] = {ENDING_CALLS[0]: ld["cinit"], ENDING_CALLS[1]: lb["cdec"]}
    return out, info


EXE_BASE = 0x80010000 - 0x800            # file offset = RAM address - EXE_BASE (PS-X EXE header 0x800)


def pieces() -> list[tuple[int, bytes]]:
    return build()[0]


def original(exe: bytes) -> bool:
    """FF7's bytes everywhere this patch writes (any region)."""
    return all(exe[a - EXE_BASE:a - EXE_BASE + len(b)] == FF7[a][:len(b)] for a, b in pieces())


def _jal(target: int) -> bytes:
    return (3 << 26 | (target >> 2) & 0x3FFFFFF).to_bytes(4, "little")


def battle_tim_flush() -> list[tuple[int, bytes, bytes]]:
    """Flush BATTLE.X's deferred VRAM queue and wait for DrawSync(0) before 0x800D2980 returns (T643).

    BATTLE.X loads stages, enemies, SEFFECT.LZS and party models sequentially into the same 0x801B0000
    buffer. Its TIM uploader (0x800D2980) only queues raw RAM pointers onto 0x800F4BAC (drained once per
    battle frame at 0x800B81B8), and SEFFECT's callback (0x800B3CD0) starts loading the first party model
    into 0x801B0000 immediately. Because cdstream decodes as soon as the first sector arrives (instead of
    waiting for a 9-sector chunk), the next file overwrote SEFFECT's CLUT and top texture rows at 0x801B0000
    during battle's frame-pacing CD spin loop (0x800B7F6C) before 0x800D25E8 ran, corrupting Snap! auras,
    spells, and hit sparks. Draining 0x800D25E8 + DrawSync(0) inside 0x800D2980 eliminates the race at every
    drive speed.
    """
    stub_ret = assemble([("jr", "ra"), ("nop",)], BATTLE_DEBUG_STUB)
    code_lines = [
        ("jal", BATTLE_VRAM_DRAIN), ("nop",),
        ("jal", BATTLE_DRAWSYNC), ("addu", "a0", "zero", "zero"),
        ("lw", "ra", (0x18, "sp")), ("lw", "s1", (0x14, "sp")), ("lw", "s0", (0x10, "sp")),
        ("addiu", "sp", "sp", 0x20),
        ("jr", "ra"), ("nop",),
    ]
    check_hazards(code_lines)
    code = assemble(code_lines, BATTLE_TIM_FLUSH)
    if BATTLE_TIM_FLUSH + len(code) > BATTLE_TIM_FLUSH_END:
        raise ValueError(f"battle TIM flush is {len(code)} bytes, room {BATTLE_TIM_FLUSH_END - BATTLE_TIM_FLUSH}")
    hook_lines = [("j", BATTLE_TIM_FLUSH), ("nop",)]
    check_hazards(hook_lines)
    hook = assemble(hook_lines, BATTLE_TIM_HOOK)
    return [
        (BATTLE_DEBUG_STUB, bytes(8), stub_ret),
        (BATTLE_TIM_FLUSH, bytes(len(code)), code),
        (BATTLE_TIM_HOOK, BATTLE_TIM_HOOK_FF7, hook),
    ]


def install_battle(disc, log=print) -> str:
    """Patch BATTLE/BATTLE.X so TIM uploads flush VRAM before the shared 0x801B0000 buffer is reused."""
    mod = disc.module(BATTLE)
    sites = battle_tim_flush()
    if all(bytes(mod[a - BATTLE_BASE:a - BATTLE_BASE + len(new)]) == new for a, _old, new in sites):
        return "already patched"
    for addr, old, new in sites:
        off = addr - BATTLE_BASE
        have = bytes(mod[off:off + len(old)])
        if have not in (old, new):
            raise ValueError(f"{BATTLE} 0x{addr:08X}: unexpected bytes ({have[:8].hex()}); "
                             "cannot install battle TIM VRAM flush")
    for addr, _old, new in sites:
        off = addr - BATTLE_BASE
        if bytes(mod[off:off + len(new)]) != new:
            disc.patch_module(BATTLE, off, new, "flush deferred TIM LoadImage queue before buffer reuse (T643)")
    log(f"cdstream: {BATTLE}: 0x{BATTLE_TIM_HOOK:08X} flushes VRAM queue + DrawSync(0) via 0x{BATTLE_TIM_FLUSH:08X}")
    return "patched"


def install(disc, log=print) -> str:
    """Patch the boot executable, ENDING.X's two direct decoder calls, and BATTLE.X's TIM VRAM flush. Returns what it
    did; raises if the bytes are neither FF7's nor this patch's (someone else patched the driver)."""
    from .menus import resolve
    path = resolve(disc, "SCUS")
    exe = disc.read(path)
    ending = disc.read(ENDING)
    calls = build()[1]["ending"]
    exe_done = all(exe[a - EXE_BASE:a - EXE_BASE + len(b)] == b for a, b in pieces())
    if not exe_done:
        for a, b in pieces():
            o = a - EXE_BASE
            if exe[o:o + len(b)] != FF7[a][:len(b)]:
                raise ValueError(f"{path} 0x{a:08X}: not FF7's bytes ({exe[o:o + 8].hex()}...); the CD driver was "
                                 f"patched by something else")
        offsets = {}
        for old, new in calls.items():
            found = [o for o in range(0, len(ending) - 3, 4) if ending[o:o + 4] == _jal(old)]
            if len(found) != 1:
                raise ValueError(f"{ENDING}: expected one jal 0x{old:08X}, found {len(found)}")
            offsets[found[0]] = _jal(new)
        for a, b in pieces():
            disc.patch(path, a - EXE_BASE, b, "streamed CD reads (cdstream, T488)")
        for o, b in offsets.items():
            disc.patch(ENDING, o, b, "decoder calls follow the streamed CD reads (cdstream, T488)")
        words = sum(len(b) for _, b in pieces()) // 4
        log(f"cdstream: {path}: LZS reads stream through a 16 KB ring ({words} words of the CD driver replaced)")
    battle_status = install_battle(disc, log)
    if exe_done and battle_status == "already patched":
        return "already streamed"
    return "patched"


# FF7's bytes at each patched address (SCUS_941.63/.64/.65 are identical): install() checks them first.
FF7 = {
    0x800347B4: bytes.fromhex(
        "e8ffbd270780053c681aa5241000bfaff5f7000c020004340c0002340780013c601a22ac0780013cf4e020ac0780013c"
        "ec9820ac1000bf8f1800bd270800e00300000000e8ffbd271000bfaf010004348bf7000c212800002118400002000234"
        "0500621005000234080062100000000025d20008000000000d0002340780013c601a22ac39d20008000000000780033c"
        "ec9863240000628c0000000001004224000062ac10004228090040140b00023441d0000c000060ac2bd3000c03000434"
        "54d0000c00000000fbff40140b0002340780013c601a22ac39d2000800000000b7f3000cffff04240780053cf0e0a524"
        "0000a38c212040000d006410100e03340780023cf4e0428c0000a4ac010042240780013cf4e022ac050043140b000234"
        "0780013c601a22ac2bd3000c030004341000bf8f1800bd270800e003000000000780023c6c1a428ce8ffbd271000bfaf"
        "0780013cf8e022ac0900422c03004014090002340780013cf8e022ac0780043cf8e0848c0780053cf098a5244a07010c"
        "80000634080040140e0002340b0002340780013c601a22ac2bd3000c0300043459d20008000000000780013c601a22ac"
        "1000bf8f1800bd270800e00300000000e0ffbd2701000434212800001800bfaf1400b1af8c07010c1000b0af21184000"
        "ffff02241e0062100000000027006014000000000780023cf09842240780113ce89831260780103c601a10260380013c"
        "f04c22ac0780023c6c1a428c0000238ef7ff4224090063240780013c6c1a22ac57d3000c000023ae0300401411000234"
        "90d20008000002ae0000248eb4f8000c080005260b00023490d20008000002ae0780043ce898848c0780053c681aa524"
        "b4f8000c000000000b0002340780013c601a22ac2bd3000c"
        "030004341800bf8f1400b18f1000b08f2000bd270800e00300000000"
    ),
    0x80034D2C: bytes.fromhex(
        "0380023c004e42240380013cf04c24ac0380013cf44c25ac0380013cfc4c25ac0380013c144d22ac0800e00300000000"
        "0380023c144d428c0380083cf04c088d0380093cf44c298d03800a3cf84c4a8d03800c3cfc4c8c8d03800d3c004dad8d"
        "03800e3c044dce8d00480f340380043c084d848c0380013c104d3fac08004000000000000380013c144d3fac03801f3c"
        "104dff8f0380013cf04c28ac0380013cf44c29ac0380013cf84c2aac0380013cfc4c2cac0380013c004d2dac0380013c"
        "044d2eac0380013c084d24ac0800e0030100023400000a8d04000825fcffef25217000000b00c0150000000008000e34"
        "00000d9101000825ffff4a2542004011ffffef250300e015000000006cd3000c000000000100a2310d00401000000000"
        "0000029101000825000022a101002925ffff4a2534004011ffffef252e00e015000000006cd3000c00000000c9d30008"
        "0000049101000825ffffef250300e015000000006cd3000c000000000000059101000825f000a2300011020025208200"
        "0f00a2302158220103006b2512f0822423182c0123106200ff0f4230233822012b10ec000500401000000000000020a1"
        "01002925b3d300080100e7242b102b0106004010000000000000e2900100e724000022a1bad3000801002925feff4a25"
        "09004011ffffef250300e01d000000006cd3000c0000000043680d00ffffce2584d30008000000000800e00321100000"
    ),
    0x80034B44: bytes.fromhex(
        "0780023c601a428ce8ffbd271400bfaf1500422c030040141000b0afd8d20008000000000780103c601a10260000028e"
        "00000000801002000580013c34a62124210822000000228c0000000009f84000000000000000028e"
        "1400bf8f1000b08f1800bd270800e00300000000"
    ),
    0x8004A660: bytes.fromhex(
        "b4470380f8470380f448038074490380"
    ),
    0x80033EB8: bytes.fromhex(
        "4bd3000c"
    ),
    0x80041C54: bytes.fromhex(
        "0480043cd8188424"
    ),
}
