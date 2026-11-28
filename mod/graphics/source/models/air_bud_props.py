"""Air Bud's Snap! props (T563, upgraded T580): real sculpted 3D props drawn in effects that lack them.

Reuses the core Track/Asm/Layout machinery (`snap_props`, T391/T414/T421) and adds a compact
looped two-track watchdog wrapper (`keyframed_prop_loop`, ~700 bytes vs 1,324 unrolled), a bounded
watchdog-hold guard so SLDFANG's hoop finishes its full dunk bounce, and effect hooks for ERAVE and
LUNATIC:

* COSMO (Air Buddies 4-1): five sculpted golden-retriever puppies (tapered golden bodies, rounded heads,
  protruding snouts with black noses, separate drooping floppy ears, wagging tails, front paws, and
  rounded sports balls) filling COSMO_HOLE2 (0x2239C, <= 4,240 B), plus a real slatted wooden team bench
  with backrest and four dark-iron legs in COSMO_HOLE's spare tail alongside the wrappers (`cosmo_props`).
* ERAVE (Grand Slam 3-2): a wooden Louisville-style baseball bat held in Air Bud's mouth (`LIVE | HEAD`),
  swung dynamically through all five hits (`erave_props`), in ERAVE's clip container tail.
* SLDFANG (Fast Break 1-1, Fetch 2-1): a bigger, rounder, high-contrast basketball (`BALL_R = 108`), a
  double-sided framed hoop with crimson shooter's square on both faces, and a bounded watchdog hold guard
  so the hoop and bouncing ball draw through the full dunk and roll (`sldfang_props`).
* LUNATIC (Two-Minute Drill 1-2): Coach Air Bud's green X's-and-O's football playbook chalkboard on a
  wooden easel with a pigskin football, plus a three-dog golden-retriever huddle squad in red, blue, and
  gold collars that huddles around him and breaks forward into hurry-up offense (`lunatic_props`).

Frames: FF7 units, y down, the floor at y = 0; a prop faces -z (the way the party faces the foes in battle).
Render flags 0x20 are opaque and two-sided, so thin parts (ears, tails, easel, chalk) use sleek single-ply
quads for crisp silhouettes at half the byte cost.
"""
from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cameo_kit as C  # noqa: E402
import snap_props as P  # noqa: E402  (core Track, Asm, Layout, pose_cue, foe_spits)

Track, CAPTURE, LIVE, ACTOR, mesh_bytes = P.Track, P.CAPTURE, P.LIVE, P.ACTOR, P.mesh_bytes

# Effect addresses verified from the base-disc disassembly
SLD_JOB_PTR = 0x801D4DC8      # SLDFANG watchdog's own job slot pointer (0x0040: lw v1, 0x4dc8(v1))

ERAVE_WATCHDOG = 0x0
ERAVE_WATCHDOG_REG = 0x227C   # init 0x226c: lui a0, 0x801b; addiu a0, a0, 0
ERAVE_INIT = 0x226C
ERAVE_STUB = 0x5C             # jal 0x801b226c
ERAVE_CASTER = 0x801E9424     # init saves a1 (s1) at 0x801f0000 - 0x6bdc
ERAVE_PRIM = 0x801E9418       # watchdog stores active primitive cursor at 0x801f0000 - 0x6be8
ERAVE_CONTAINER, ERAVE_SPAN = 0x1BD74, 21964

LUNATIC_WATCHDOG = 0x0
LUNATIC_WATCHDOG_REG = 0x0D54  # init 0x0d44: lui a0, 0x801b; addiu a0, a0, 0
LUNATIC_INIT = 0x0D44
LUNATIC_STUB = 0x5C            # jal 0x801b0d44
LUNATIC_CASTER = 0x801E23E8    # init saves a1 (s1) at 0x801e23e8
LUNATIC_PRIM = 0x801E23D8      # watchdog stores active primitive cursor at 0x801e23d8
LUNATIC_MESH0 = 0x18FF8        # 884-byte inner light pillar mesh (emptied for tracks + playbook)
LUNATIC_COLUMN = 0x1936C       # 884-byte whiteout light column mesh (emptied for wrapper + state)
LUNATIC_CONTAINER, LUNATIC_SPAN = 0x196E0, 3296

COSMO_HOLE2 = 0x2239C          # COSMO's twin sphere (4,260 bytes, dedicated to the sculpted pups)


# -- compact MIPS helpers ---------------------------------------------------------------------------------------------

def keyframed_prop_loop(original: int, state: int, meshes: int, caster_ptr: int, primitive_ptr: int,
                        flags: int = 0x20, n_slots: int = 2,
                        hold_until: int = 0, job_ptr: int = 0) -> bytes:
    """Compact looped version of `snap_props.keyframed_prop` (~712 bytes for 2 tracks vs 1,324 unrolled).
    Draws `n_slots` keyframed Tracks at `state + 4`, `state + 8`, ...
    If `hold_until > 0` and `job_ptr != 0`: keeps the watchdog job alive while Track 0 is set and
    `frame < hold_until` (saving/restoring `*(*(job_ptr))` across `original`), so SLDFANG's hoop and
    bouncing ball finish their full path without ever hanging."""
    a = P.Asm()
    S0, S1 = 16, 17
    ZERO, V0, A0, A1, A2, A3 = P.ZERO, P.V0, P.A0, P.A1, P.A2, P.A3
    T0, T1, T2, T3, T4, T5, T6, T7 = P.T0, P.T1, P.T2, P.T3, P.T4, P.T5, P.T6, P.T7
    SP, RA = P.SP, P.RA
    st = P.BASE + state

    a.addiu(SP, SP, -0x80)
    a.sw(RA, 0x78, SP)
    a.sw(S0, 0x74, SP)
    a.sw(S1, 0x70, SP)

    if hold_until and job_ptr:
        a.la(T0, job_ptr)
        a.lw(T0, 0, T0)
        a.nop()
        a.lw(S1, 0, T0)                # save job entry word before original may write -1
        a.nop()

    a.jal(P.BASE + original)
    a.la(T0, st)
    a.lw(T1, 0, T0)                    # frame
    a.nop()

    if hold_until and job_ptr:
        a.lw(T2, 4, T0)                # track 0 pointer: only hold when Sled Fang's track is active
        a.nop()
        a.beq(T2, ZERO, "nohold")
        a.i(0x0A, T1, T2, hold_until)  # slti t2, t1, hold_until
        a.beq(T2, ZERO, "nohold")
        a.la(T3, job_ptr)
        a.lw(T3, 0, T3)
        a.nop()
        a.sw(S1, 0, T3)                # keep watchdog alive through hold_until - 1
        a.label("nohold")

    a.addiu(T2, T1, 1)
    a.sw(T2, 0, T0)
    a.sw(T1, 0x5C, SP)

    a.ori(S0, ZERO, 4)                 # slot offset in state: 4, 8, ...
    a.label("slotloop")
    a.la(T0, st)
    a.addu(T0, T0, S0)
    a.lw(T4, 0, T0)                    # track pointer
    a.lw(T1, 0x5C, SP)
    a.beq(T4, ZERO, "next")
    a.lh(T3, 0, T4)                    # number of steps
    a.addiu(T4, T4, 4)
    a.label("scan")
    a.beq(T3, ZERO, "next")
    a.lh(T2, 0, T4)
    a.nop()
    a.slt(T2, T1, T2)
    a.bne(T2, ZERO, "found")
    a.addiu(T4, T4, P.STEP)
    a.addiu(T3, T3, -1)
    a.beq(ZERO, ZERO, "scan")
    a.label("found")
    a.sw(T4, 0x60, SP)
    a.lh(T5, 16, T4)                   # flags
    a.nop()
    a.andi(T6, T5, CAPTURE)
    a.beq(T6, ZERO, "nocapture")
    a.la(T2, caster_ptr)
    a.lw(A0, 0, T2)
    a.andi(T6, T5, ACTOR)
    a.beq(T6, ZERO, "caster")
    a.r(3, 0, T5, A0, 8)
    a.label("caster")
    a.ori(A1, ZERO, 0)
    a.addiu(A2, SP, 0x48)
    a.jal(P.BONE_POS)
    a.la(T0, st)
    a.lh(T2, 0x48, SP)
    a.lh(T3, 0x4C, SP)
    a.sw(T2, 0xC, T0)
    a.sw(T3, 0x10, T0)
    a.lw(T4, 0x60, SP)
    a.lh(T2, 0x4A, SP)
    a.lh(T5, 16, T4)
    a.sw(T2, 0x14, T0)
    a.andi(T6, T5, ACTOR)
    a.bne(T6, ZERO, "keepy")
    a.sw(ZERO, 0x14, T0)
    a.label("keepy")
    a.nop()
    a.lh(T5, 16, T4)
    a.label("nocapture")
    a.lh(T6, 2, T4)                    # mesh index (< 0: none)
    a.nop()
    a.bltz(T6, "next")
    a.sll(T6, T6, 2)
    a.la(T7, P.BASE + meshes)
    a.addu(T7, T7, T6)
    a.lw(T7, 0, T7)
    a.nop()
    a.sw(T7, 0x64, SP)
    a.la(T0, st)
    a.lw(T2, 0xC, T0)
    a.lw(T3, 0x10, T0)
    a.lw(T6, 0x14, T0)
    a.sw(T2, 0x48, SP)
    a.sw(T6, 0x4C, SP)
    a.sw(T3, 0x50, SP)
    a.andi(T6, T5, LIVE)
    a.beq(T6, ZERO, "anchored")
    a.la(T2, caster_ptr)
    a.lw(A0, 0, T2)
    a.r(3, 0, T5, A1, 8)               # bone = flags >> 8
    a.addiu(A2, SP, 0x40)
    a.jal(P.BONE_POS)
    a.lh(T2, 0x40, SP)
    a.lh(T3, 0x42, SP)
    a.lh(T6, 0x44, SP)
    a.sw(T2, 0x48, SP)
    a.sw(T3, 0x4C, SP)
    a.sw(T6, 0x50, SP)
    a.lw(T4, 0x60, SP)
    a.label("anchored")
    a.nop()
    a.lw(T1, 0x5C, SP)                 # frame count loaded first (R3000A load delay before mult; T658)
    a.lh(T7, 18, T4)                   # spin per frame
    a.lh(T2, 4, T4)                    # base rx (also fills T7's load delay slot before mult)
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
    a.jal(P.ROT_MATRIX)
    a.lw(T4, 0x60, SP)
    a.nop()
    for j, (src, dst) in enumerate(((10, 0x34), (12, 0x38), (14, 0x3C))):
        a.lh(T2, src, T4)
        a.lw(T3, 0x48 + 4 * j, SP)
        a.nop()
        a.addu(T2, T2, T3)
        a.sw(T2, dst, SP)
    a.la(A0, P.CAMERA)
    a.addiu(A1, SP, 0x20)
    a.addiu(A2, SP, 0x20)
    a.jal(P.COMP_MATRIX)
    a.addiu(A0, SP, 0x20)
    a.jal(P.SET_ROT)
    a.addiu(A0, SP, 0x20)
    a.jal(P.SET_TRANS)
    a.la(A0, 0x1F800000)
    a.lw(T7, 0x64, SP)
    a.nop()
    a.sw(T7, 0, A0)
    a.ori(T2, ZERO, flags)
    a.sw(T2, 4, A0)
    a.sh(ZERO, 8, A0)
    a.sh(ZERO, 10, A0)
    a.ori(T2, ZERO, 32)
    a.sh(T2, 12, A0)
    a.sh(ZERO, 14, A0)
    a.la(T2, P.OT)
    a.lw(A1, 0, T2)
    a.ori(A2, ZERO, 12)
    a.addiu(A1, A1, 0x70)
    a.la(T2, primitive_ptr)
    a.lw(A3, 0, T2)
    a.jal(P.DRAW_MESH)
    a.la(T3, primitive_ptr)
    a.sw(V0, 0, T3)
    a.label("next")
    a.addiu(S0, S0, 4)
    a.i(0x0A, S0, T2, 4 + 4 * n_slots)
    a.bne(T2, ZERO, "slotloop")

    a.lw(S1, 0x70, SP)
    a.lw(S0, 0x74, SP)
    a.lw(RA, 0x78, SP)
    a.addiu(SP, SP, 0x80)
    a.jr(RA)
    return a.code()


# -- geometry helpers -------------------------------------------------------------------------------------------------

def _faces(lo, hi, colours, lit=(.42, .24)) -> "C.Soup":
    """Axis-aligned box with per-face RGB (`front`=-z, `back`=+z, `left`=-x, `right`=+x, `top`=-y, `bottom`=+y).
    Set a face to None to omit unseen faces and save mesh bytes."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    c = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = {"front": (0, 1, 2, 3), "back": (5, 4, 7, 6), "left": (4, 0, 3, 7), "right": (1, 5, 6, 2),
             "bottom": (3, 2, 6, 7), "top": (4, 5, 1, 0)}
    tris, cols = [], []
    for name, f in faces.items():
        col = colours.get(name, colours["rest"])
        if col is None:
            continue
        tris += C.quad(*(c[i] for i in f))
        cols += [col, col]
    return C.facets(tris, cols, centre=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), lit=lit)


def _frustum(bot_lo, bot_hi, top_lo, top_hi, y_bot, y_top, colours, lit=(.40, .22)) -> "C.Soup":
    """A tapered 4-sided frustum (bottom rectangle at y_bot, top rectangle at y_top; y down so y_top < y_bot)."""
    bx0, bz0 = bot_lo
    bx1, bz1 = bot_hi
    tx0, tz0 = top_lo
    tx1, tz1 = top_hi
    c = [(tx0, y_top, tz0), (tx1, y_top, tz0), (bx1, y_bot, bz0), (bx0, y_bot, bz0),
         (tx0, y_top, tz1), (tx1, y_top, tz1), (bx1, y_bot, bz1), (bx0, y_bot, bz1)]
    faces = {"front": (0, 1, 2, 3), "back": (5, 4, 7, 6), "left": (4, 0, 3, 7), "right": (1, 5, 6, 2),
             "bottom": (3, 2, 6, 7), "top": (4, 5, 1, 0)}
    tris, cols = [], []
    for name, f in faces.items():
        col = colours.get(name, colours["rest"])
        if col is None:
            continue
        tris += C.quad(*(c[i] for i in f))
        cols += [col, col]
    cx = (bx0 + bx1 + tx0 + tx1) / 4
    cz = (bz0 + bz1 + tz0 + tz1) / 4
    return C.facets(tris, cols, centre=(cx, (y_bot + y_top) / 2, cz), lit=lit)


def _quad_soup(pts, col, lit=(0, 0), centre=None) -> "C.Soup":
    """Single two-sided quad (4 verts, 1 cq = 56 bytes! Ideal for floppy ears, tails, easel, chalk)."""
    c = centre if centre is not None else tuple(sum(p[k] for p in pts) / 4 for k in range(3))
    return C.facets(C.quad(*pts), [col, col], centre=c, lit=lit)


def _rot_y(soup: "C.Soup", deg: float) -> "C.Soup":
    """Rotate a Soup about world Y (horizontal turn in FF7's frame)."""
    if not deg:
        return soup
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)
    pos = soup.pos.copy()
    x, z = pos[..., 0].copy(), pos[..., 2].copy()
    pos[..., 0] = x * ca + z * sa
    pos[..., 2] = -x * sa + z * ca
    return C.Soup(pos, soup.col.copy())


# -- sculpted golden-retriever puppies & team bench (COSMO: Air Buddies) ----------------------------------------------

GOLD = (224, 158, 66)
GOLD_LIGHT = (244, 198, 114)
GOLD_CREAM = (248, 224, 168)
GOLD_DARK = (176, 112, 38)
EAR = (128, 68, 22)
EAR_SHADE = (96, 48, 14)
NOSE = (24, 18, 16)
COLLAR = (206, 42, 36)
BALLS = [
    (234, 94, 20),     # basketball
    (198, 228, 48),    # tennis ball
    (246, 244, 236),   # baseball
    (142, 74, 34),     # football
    (52, 134, 232),    # blue rubber ball
]

PUP_SCALE = 1.48              # big, unmistakable sculpted puppies on both the bench and foes' heads


def _small_ball(cx: float, cy: float, cz: float, r: float, col) -> "C.Soup":
    """Compact forward-pointed diamond sports ball (5 verts, 4 tris + back cap = 132 B; symmetric up/down
    profile from both side and front views, fits all 5 sculpted pups cleanly inside COSMO_HOLE2)."""
    front = (cx, cy, cz - r * 1.15)
    ring = [(cx - r, cy, cz + r * .25), (cx, cy - r, cz + r * .25),
            (cx + r, cy, cz + r * .25), (cx, cy + r, cz + r * .25)]
    tris, cols = [], []
    for k in range(4):
        a, b = ring[k], ring[(k + 1) % 4]
        tris.append((front, a, b))
        cols.append(col)
    tris += C.quad(ring[0], ring[3], ring[2], ring[1])
    cols += [col, col]
    return C.facets(tris, cols, centre=(cx, cy, cz), lit=(.46, .24))


def pup(x: float = 0.0, y: float = 0.0, z: float = 0.0, ball=BALLS[0],
        scale: float = PUP_SCALE, yaw: float = 0.0, jersey=None) -> "C.Soup":
    """A sculpted golden-retriever puppy sitting up, facing -z (~810 B with ball, ~475 B for huddle squad):
    tapered golden torso (or colored team jersey for huddle teammates), rounded golden head, protruding
    muzzle with crisp black button nose visible above the mouth ball, TWO separate angled floppy retriever
    ears, upright wagging feathery tail, and optional rounded sports ball."""
    body_cols = ({"rest": jersey, "front": jersey, "back": jersey, "top": None, "bottom": None}
                 if jersey is not None else
                 {"rest": GOLD, "front": GOLD_CREAM, "back": GOLD_DARK, "top": None, "bottom": None})
    if jersey is None:
        parts = [
            # Tapered sitting body (wider cozy haunches at floor, proud cream chest in front)
            _frustum((-44, -28), (44, 56), (-32, -36), (32, 24), 0, -138, body_cols),
            # Rounded puppy head (tapered crown, golden light face)
            _frustum((-36, -54), (36, 18), (-29, -46), (29, 14), -138, -224,
                     {"rest": GOLD_LIGHT, "front": GOLD_LIGHT, "top": GOLD, "back": GOLD, "bottom": None}),
            # Full 4-face protruding golden snout with crisp black button nose on front face
            _frustum((-20, -90), (20, -52), (-15, -84), (15, -50), -148, -186,
                     {"rest": GOLD_CREAM, "front": NOSE, "top": GOLD_LIGHT, "back": None, "bottom": None}),
        ]
    else:
        # Ultra-sleek huddle teammate (~520 B each so 3 teammates + 34f clip fit LUNATIC_CONTAINER!):
        # 3-sided tapered jersey torso, 3-sided golden head, protruding muzzle + black nose
        b_tri = [(-44, 0, -24), (44, 0, -24), (0, 0, 56)]
        t_tri = [(-32, -138, -32), (32, -138, -32), (0, -138, 28)]
        hb_tri = [(-36, -138, -50), (36, -138, -50), (0, -138, 22)]
        ht_tri = [(-28, -222, -42), (28, -222, -42), (0, -222, 16)]
        b_tris, b_cols, h_tris, h_cols = [], [], [], []
        for k in range(3):
            j = (k + 1) % 3
            b_tris += C.quad(t_tri[k], t_tri[j], b_tri[j], b_tri[k])
            b_cols += [jersey, jersey]
            h_tris += C.quad(ht_tri[k], ht_tri[j], hb_tri[j], hb_tri[k])
            h_cols += [GOLD_LIGHT if k == 0 else GOLD, GOLD_LIGHT if k == 0 else GOLD]
        h_tris.append(tuple(ht_tri))
        h_cols.append(GOLD)
        parts = [
            C.facets(b_tris, b_cols, centre=(0, -69, 4), lit=(.38, .20)),
            C.facets(h_tris, h_cols, centre=(0, -180, -20), lit=(.35, .18)),
            # Sleek 2-quad tapered golden muzzle + bold black nose front
            _quad_soup([(-18, -180, -50), (18, -180, -50), (14, -152, -88), (-14, -152, -88)], GOLD_CREAM),
            _quad_soup([(-14, -182, -88), (14, -182, -88), (14, -152, -88), (-14, -152, -88)], NOSE),
        ]
    # TWO separate drooping floppy retriever ears (angled two-sided quads -> 56 B each)
    for side in (-1, 1):
        parts.append(_quad_soup([
            (side * 34, -214, -32), (side * 34, -214, 14),
            (side * 60, -142, 18), (side * 56, -142, -24),
        ], EAR))
    # Upright wagging feathery puppy tail behind the rump (two-sided quad -> 56 B)
    parts.append(_quad_soup([
        (-10, -40, 52), (10, -40, 52),
        (7, -124, 96), (-7, -124, 96),
    ], GOLD_CREAM))
    if ball is not None:
        # Rounded sports ball tucked below the black nose so the cute black nose stays visible above it!
        parts.append(_small_ball(0, -132, -112, 29, ball))
    s = C.Soup.join(parts)
    if yaw:
        s = _rot_y(s, yaw)
    return s.scaled(scale).moved((x, y, z))


PUP_GAP = 175                 # wider spacing for the bigger sculpted puppies
PILE_UP = 415                 # seats the pyramid squarely on top of an MP's head


def pup_row() -> "C.Soup":
    """Air Bud's five sculpted golden-retriever puppies, each with its own sports ball, stacked in a pyramid:
    three sitting across the front row, two perched cheerfully on their shoulders (~4,000 B <= 4,240)."""
    low = [pup((k - 1) * PUP_GAP, -PILE_UP, 0, BALLS[k], yaw=(k - 1) * -6) for k in range(3)]
    high = [pup((k - .5) * PUP_GAP, -PILE_UP - 210, 26, BALLS[3 + k], yaw=(k - .5) * -10) for k in range(2)]
    return C.Soup.join(low + high)


BENCH_W, BENCH_H, BENCH_D = 760, 126, 170
WOOD = (158, 104, 56)
WOOD_TOP = (206, 148, 86)
WOOD_SHADE = (96, 60, 30)
IRON = (58, 62, 72)


def bench() -> "C.Soup":
    """A real wooden sideline team bench: warm oak plank seat, slatted wooden backrest on dark-iron posts,
    and four sturdy legs (~740 bytes, fits in COSMO_HOLE's spare tail with >1,000 B to spare)."""
    hw, hd = BENCH_W / 2, BENCH_D / 2
    parts = [
        # Seat plank (top at -BENCH_H, 28 thick)
        _faces((-hw, -BENCH_H, -hd), (hw, -BENCH_H + 28, hd),
               {"rest": WOOD, "top": WOOD_TOP, "front": WOOD_SHADE, "bottom": None}),
        # Two-sided wooden backrest slat behind the pups (+z)
        _quad_soup([(-hw + 12, -BENCH_H - 135, hd - 10), (hw - 12, -BENCH_H - 135, hd - 10),
                    (hw - 12, -BENCH_H - 58, hd - 10), (-hw + 12, -BENCH_H - 58, hd - 10)],
                   WOOD_TOP),
    ]
    for sx in (-1, 1):
        lx = sx * (hw - 68)
        # Side leg frame (two-sided iron A-frame: front leg, back leg + backrest upright!)
        parts.append(_quad_soup([(lx, -BENCH_H + 26, -hd + 18), (lx, -BENCH_H + 26, -hd + 54),
                                 (lx, 0, -hd + 54), (lx, 0, -hd + 18)], IRON))
        parts.append(_quad_soup([(lx, -BENCH_H - 125, hd - 38), (lx, -BENCH_H - 125, hd - 4),
                                 (lx, 0, hd - 4), (lx, 0, hd - 38)], IRON))
        # Front-facing leg strips so legs read thick from dead-front too!
        parts.append(_quad_soup([(lx - 18, -BENCH_H + 26, -hd + 36), (lx + 18, -BENCH_H + 26, -hd + 36),
                                 (lx + 18, 0, -hd + 36), (lx - 18, 0, -hd + 36)], IRON))
        parts.append(_quad_soup([(lx - 16, -BENCH_H - 125, hd - 20), (lx + 16, -BENCH_H - 125, hd - 20),
                                 (lx + 16, 0, hd - 20), (lx - 16, 0, hd - 20)], IRON))
    return C.Soup.join(parts)


# -- wooden baseball bat (ERAVE: Grand Slam) --------------------------------------------------------------------------

BAT_BARREL = (238, 194, 124)
BAT_WOOD = (212, 162, 92)
BAT_STRIPE = (196, 42, 34)
BAT_GRIP = (34, 34, 42)
BAT_KNOB = (182, 134, 72)


def baseball_bat(length: float = 920.0) -> "C.Soup":
    """A big Louisville-style wooden baseball bat along +x (clamped in Air Bud's jaws near x = 0 so the taped
    handle & knob extend to -x and the fat maple barrel swings wide out to +x, ~1,108 bytes): bold and
    unmistakable even in Earth Rave's wide arena shots."""
    pts = [(-0.30 * length, 0.0, 0.0),
           (-0.25 * length, 0.0, 0.0),
           (-0.02 * length, 0.0, 0.0),
           (0.28 * length, 0.0, 0.0),
           (0.45 * length, 0.0, 0.0),
           (0.66 * length, 0.0, 0.0),
           (0.70 * length, 0.0, 0.0)]
    rads = [34, 20, 24, 42, 54, 56, 26]
    cols = [BAT_KNOB, BAT_GRIP, BAT_GRIP, BAT_WOOD, BAT_STRIPE, BAT_BARREL, BAT_WOOD]
    return C.tube(pts, rads, cols, sides=5, caps=True, lit=(.55, .28))


# -- bigger basketball & double-sided framed hoop (SLDFANG: Fast Break) -----------------------------------------------

ORANGE = (234, 88, 18)
ORANGE_HI = (246, 118, 36)
SEAM = (30, 20, 16)
BALL_R = 108                  # 1.54x bigger than T563's 70 so the dunk ball pops in every wide shot!


def basketball(r: float = BALL_R) -> "C.Soup":
    """A bigger, rounder, high-contrast basketball (6-sided multi-ring polyhedron with bold black equatorial
    and vertical seam stripes so it pops cleanly against bright white sand and dark arenas alike, ~900 bytes)."""
    top, bot = (0.0, -r, 0.0), (0.0, r, 0.0)
    n = 6

    def ring(y, w):
        return [(w * math.cos(2 * math.pi * k / n), y, w * math.sin(2 * math.pi * k / n)) for k in range(n)]

    u = ring(-r * .62, r * .78)
    a = ring(-r * .14, r * .99)
    b = ring(r * .14, r * .99)
    v = ring(r * .62, r * .78)
    tris, cols = [], []
    for k in range(n):
        j = (k + 1) % n
        panel = SEAM if k in (0, 3) else ORANGE_HI
        panel_lo = SEAM if k in (0, 3) else ORANGE
        tris += [(top, u[k], u[j]), (bot, v[j], v[k])]
        cols += [ORANGE_HI, ORANGE]
        tris += C.quad(u[k], a[k], a[j], u[j])
        cols += [panel, panel]
        tris += C.quad(a[k], b[k], b[j], a[j])
        cols += [SEAM, SEAM]
        tris += C.quad(b[k], v[k], v[j], b[j])
        cols += [panel_lo, panel_lo]
    return C.facets(tris, cols, centre=(0, 0, 0), lit=(.52, .28))


BOARD = (244, 244, 248)
BOARD_FRAME = (38, 44, 62)    # crisp dark navy-steel outer frame so the backboard pops against white sand!
BOARD_RED = (212, 36, 32)
RIM = (238, 86, 20)
POLE = (54, 58, 70)
NET_WHITE = (242, 242, 246)
NET_SHADOW = (144, 152, 168)
RIM_UP = 840                  # proud dunk height over the foe's head


def _mosaic(rects, z: float) -> "C.Soup":
    """Non-overlapping coplanar 2-sided quads at plane z (PS1 painter's-sort proof: zero Z-fighting ever!)."""
    tris, cols = [], []
    for x0, y0, x1, y1, col in rects:
        q = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
        tris += C.quad(*q)
        cols += [col, col]
    return C.facets(tris, cols, centre=(0, 0, z), lit=(0, 0))


def hoop() -> "C.Soup":
    """A high-contrast basketball hoop built as non-overlapping coplanar backboard cells (zero Z-fighting
    from front OR back!): dark steel outer frame, crisp white backboard, crimson shooter's square with white
    center, thick orange rim, alternating white/slate net panels, and sturdy stanchion pole + base (~1,340 B)."""
    # Non-overlapping cell grid for the backboard at z = -195 (reads identically sharp from BOTH sides!)
    # Outer frame: x in [-290, 290], y in [-RIM_UP-365, -RIM_UP+40]
    # White board: x in [-256, 256], y in [-RIM_UP-332, -RIM_UP+8]
    # Red target:  x in [-92,  92],  y in [-RIM_UP-160, -RIM_UP-20]
    # White core:  x in [-64,  64],  y in [-RIM_UP-134, -RIM_UP-44]
    y0, y1 = -RIM_UP - 365, -RIM_UP + 40
    iy0, iy1 = -RIM_UP - 332, -RIM_UP + 8
    sy0, sy1 = -RIM_UP - 160, -RIM_UP - 20
    cy0, cy1 = -RIM_UP - 134, -RIM_UP - 44
    board_cells = [
        # Outer dark-steel frame (4 border strips)
        (-290, y0, 290, iy0, BOARD_FRAME), (-290, iy1, 290, y1, BOARD_FRAME),
        (-290, iy0, -256, iy1, BOARD_FRAME), (256, iy0, 290, iy1, BOARD_FRAME),
        # White backboard surrounding the red shooter's square (4 strips)
        (-256, iy0, 256, sy0, BOARD), (-256, sy1, 256, iy1, BOARD),
        (-256, sy0, -92, sy1, BOARD), (92, sy0, 256, sy1, BOARD),
        # Crimson shooter's square ring (4 strips) + white inner target box
        (-92, sy0, 92, cy0, BOARD_RED), (-92, cy1, 92, sy1, BOARD_RED),
        (-92, cy0, -64, cy1, BOARD_RED), (64, cy0, 92, cy1, BOARD_RED),
        (-64, cy0, 64, cy1, BOARD),
    ]
    parts = [
        _mosaic(board_cells, -195.0),
        # Sturdy dark-steel stanchion pole + weighted floor base pad
        C.tube([(0, -RIM_UP + 30, -205), (0, -RIM_UP + 140, -310), (0, 0, -330)], [24, 28, 30],
               POLE, sides=4, caps=False, lit=(.5, .3)),
        _faces((-120, -40, -430), (120, 0, -230), {"rest": BOARD_FRAME, "bottom": None}),
    ]
    # Thick orange rim (r = 160) + crisp alternating white/slate net panels (155 tall)
    rim = [(160 * math.cos(2 * math.pi * k / 6), -RIM_UP, 160 * math.sin(2 * math.pi * k / 6) - 20) for k in range(6)]
    tris, cols = [], []
    for k in range(6):
        a, b = rim[k], rim[(k + 1) % 6]
        ia = (a[0] * .76, a[1], (a[2] + 20) * .76 - 20)
        ib = (b[0] * .76, b[1], (b[2] + 20) * .76 - 20)
        da = (a[0], a[1] + 24, a[2])
        db = (b[0], b[1] + 24, b[2])
        tris += C.quad(a, b, ib, ia) + C.quad(a, b, db, da)
        cols += [RIM, RIM, RIM, RIM]
        na = (a[0] * .56, a[1] + 155, (a[2] + 20) * .56 - 20)
        nb = (b[0] * .56, b[1] + 155, (b[2] + 20) * .56 - 20)
        nc = NET_WHITE if k % 2 == 0 else NET_SHADOW
        tris += C.quad(ia, ib, nb, na)
        cols += [nc, nc]
    parts.append(C.facets(tris, cols, centre=(0, -RIM_UP + 300, -20)))
    return C.Soup.join(parts)


# -- football playbook chalkboard & huddle squad (LUNATIC: Two-Minute Drill) ------------------------------------------

CHALK_BOARD = (22, 76, 42)
CHALK_WHITE = (246, 246, 238)
CHALK_YELLOW = (248, 224, 86)
FOOTBALL = (138, 68, 30)
LACES = (246, 246, 238)
JERSEY_RED = (204, 42, 38)
JERSEY_BLUE = (42, 92, 198)
JERSEY_GOLD = (232, 180, 32)


def playbook() -> "C.Soup":
    """Coach Air Bud's football playbook chalkboard built as a sleek 9-cell non-overlapping mosaic
    (zero Z-fighting from EVERY angle!) with wooden frame, green slate, bold yellow L-route play arrow,
    white player marker, easel legs, and a brown pigskin football beside it (~560 B so BOTH tracks fit
    cleanly inside LUNATIC_MESH0's 852 B tail!)."""
    cells = [
        # Wood frame (4 border strips)
        (-180, -355, 180, -333, WOOD), (-180, -125, 180, -103, WOOD),
        (-180, -333, -158, -125, WOOD), (158, -333, 180, -125, WOOD),
        # Left green panel + bold white chalk X/O marker at bottom-left
        (-158, -333, -20, -185, CHALK_BOARD),
        (-158, -185, -70, -125, CHALK_WHITE),
        (-70, -185, -20, -125, CHALK_BOARD),
        # Center-right bold yellow L-route play arrow + green slate
        (-20, -333, 158, -296, CHALK_BOARD),
        (-20, -296, 158, -264, CHALK_YELLOW),          # bold yellow horizontal route arrow!
        (-20, -264, 18, -125, CHALK_YELLOW),           # bold yellow vertical stem!
        (18, -264, 158, -125, CHALK_BOARD),
    ]
    parts = [
        _mosaic(cells, 0.0),
        # Two wooden easel legs + compact pigskin football beside the easel
        _quad_soup([(-132, -104, 0), (-102, -104, 0), (-118, 0, 12), (-148, 0, 12)], WOOD_SHADE),
        _quad_soup([(102, -104, 0), (132, -104, 0), (148, 0, 12), (118, 0, 12)], WOOD_SHADE),
        _quad_soup([(162, -38, 36), (226, -74, 36), (290, -38, 36), (226, -2, 36)], FOOTBALL),
    ]
    return C.Soup.join(parts)


def huddle_squad() -> "C.Soup":
    """Three sculpted golden-retriever teammates in a crisp football huddle semicircle facing INWARD toward
    Air Bud at (0, 0, 0), wearing red, blue, and gold team jerseys (~1,640 bytes, fits inside LUNATIC's clip
    container tail alongside the Two-Minute Drill clip!)."""
    teammates = [
        (-420, 0, -210, 122, JERSEY_RED),
        (0, 0, -460, 180, JERSEY_BLUE),
        (420, 0, -210, -122, JERSEY_GOLD),
    ]
    return C.Soup.join([
        pup(x, y, z, ball=None, scale=1.45, yaw=yaw, jersey=col)
        for x, y, z, yaw, col in teammates
    ])


# -- effect builders --------------------------------------------------------------------------------------------------

def sldfang_props(blob: bytes, sled: list[Track], blood: list[Track], meshes: list[bytes],
                  hold_until: int = 54, start: int | None = None):
    """SLDFANG prop wrapper with compact 2-track loop and bounded watchdog hold (`hold_until = 54`) so Fast
    Break's hoop and bouncing ball draw through the full dunk and roll without retiring early."""
    end = P.SLD_CONTAINER + P.SLD_SPAN
    if start is None:
        dry = sldfang_props(blob, sled, blood, meshes, hold_until=hold_until, start=-1)[0]
        start = (end - (int(dry[-1]["at"], 16) + len(dry[-1]["hex"]) // 2) - 15) & ~15
    lay = P.Layout(max(start, 0), end if start >= 0 else None)
    state = lay.reserve(24, "the props' state: frame, two tracks, anchor x, z, y")
    table = lay.reserve(4 * len(meshes), "the prop meshes' addresses")
    tracks = {}
    for name, trs in (("sled", sled), ("blood", blood)):
        got = [lay.put(tr.encode(), f"{name} prop track {k}") for k, tr in enumerate(trs)]
        tracks[name] = tuple(got + [0] * (2 - len(got)))
    at_mesh = [lay.put(m, f"prop mesh {k}") for k, m in enumerate(meshes)]
    lay.set(table, struct.pack(f"<{len(meshes)}I", *(P.BASE + a for a in at_mesh)))
    wrap = lay.put(
        keyframed_prop_loop(P.SLD_WATCHDOG, state, table, P.SLD_CASTER, P.SLD_PRIM,
                            n_slots=2, hold_until=hold_until, job_ptr=SLD_JOB_PTR),
        "the watchdog job, then the props (held through dunk roll)",
    )
    shim_s = lay.put(P.init_shim(state, tracks["sled"], P.SLD_INIT), "Sled Fang's init: its tracks")
    shim_b = lay.put(P.init_shim(state, tracks["blood"], P.SLD_INIT), "Blood Fang's init: its tracks")
    code = [
        (P.SLD_WATCHDOG_REG, P.lui_addiu_a0(blob, P.SLD_WATCHDOG_REG, wrap),
         "the watchdog job through the prop wrapper"),
        (P.SLD_STUB_SLED, P.jal_bytes(shim_s), "Sled Fang's init through its prop shim"),
        (P.SLD_STUB_BLOOD, P.jal_bytes(shim_b), "Blood Fang's init through its prop shim"),
    ]
    for at, _, _ in code:
        if at in (P.SLD_STUB_SLED, P.SLD_STUB_BLOOD):
            assert blob[at:at + 4] == P.jal_bytes(P.SLD_INIT), hex(at)
    return lay.scratch(), [{"at": hex(at), "old": blob[at:at + len(raw)].hex(), "new": raw.hex(), "about": about}
                           for at, raw, about in code]


def erave_props(blob: bytes, track: Track, bat_mesh: bytes, start: int | None = None):
    """Grand Slam's wooden baseball bat drawn on ERAVE's watchdog job (`LIVE | HEAD`), packed into the tail
    of ERAVE's clip container (0x1BD74..0x21340). Returns (scratch, code)."""
    end = ERAVE_CONTAINER + ERAVE_SPAN
    if start is None:
        dry = erave_props(blob, track, bat_mesh, start=-1)[0]
        start = (end - (int(dry[-1]["at"], 16) + len(dry[-1]["hex"]) // 2) - 15) & ~15
    lay = P.Layout(max(start, 0), end if start >= 0 else None)
    state = lay.reserve(24, "the bat's state: frame, track, anchor")
    table = lay.reserve(4, "the bat mesh address")
    tr_at = lay.put(track.encode(), "Grand Slam bat track")
    mesh_at = lay.put(bat_mesh, "wooden baseball bat mesh")
    lay.set(table, struct.pack("<I", P.BASE + mesh_at))
    wrap = lay.put(
        keyframed_prop_loop(ERAVE_WATCHDOG, state, table, ERAVE_CASTER, ERAVE_PRIM, n_slots=1),
        "ERAVE watchdog, then baseball bat in Air Bud's mouth",
    )
    shim = lay.put(P.init_shim(state, (tr_at, 0), ERAVE_INIT), "ERAVE init through bat prop shim")
    assert blob[ERAVE_STUB:ERAVE_STUB + 4] == P.jal_bytes(ERAVE_INIT), hex(ERAVE_STUB)
    code = [
        (ERAVE_WATCHDOG_REG, P.lui_addiu_a0(blob, ERAVE_WATCHDOG_REG, wrap),
         "ERAVE watchdog through bat prop wrapper"),
        (ERAVE_STUB, P.jal_bytes(shim), "ERAVE init through bat prop shim"),
    ]
    return lay.scratch(), [{"at": hex(at), "old": blob[at:at + len(raw)].hex(), "new": raw.hex(), "about": about}
                           for at, raw, about in code]


def lunatic_props(blob: bytes, tracks: list[Track], playbook_mesh: bytes, squad_mesh: bytes):
    """Two-Minute Drill's football playbook chalkboard and 3-dog huddle squad on LUNATIC's watchdog job.
    Empties the two blinding light-column meshes (0x18FF8, 0x1936C):
    - 0x1936C tail (852 B): compact 2-track wrapper + init shim + state + mesh table
    - 0x18FF8 tail (852 B): playbook chalkboard + football mesh (and tracks if they fit, else scratch)
    - LUNATIC_CONTAINER tail (scratch): the 3-dog huddle squad mesh (+ tracks if needed)
    Returns (empties, scratch, code, room)."""
    from fs7 import battlemodel as bm
    empties = {}
    lays = {}
    for hole in (LUNATIC_MESH0, LUNATIC_COLUMN):
        old, end = bm.Mesh.parse(blob, hole)
        empty = bm.Mesh([], [], old.pages).encode()
        empties[hole] = {"hex": empty.hex(), "bytes": len(empty), "about": "emptied: light column out, tail holds huddle"}
        lays[hole] = P.Layout((hole + len(empty) + 15) & ~15, end)
    clay = lays[LUNATIC_COLUMN]
    mlay = lays[LUNATIC_MESH0]

    # Put playbook in 0x18FF8; put tracks in 0x18FF8 if they fit, otherwise alongside squad in container scratch
    at_board = mlay.put(playbook_mesh, "football playbook chalkboard + football mesh")
    tr_bytes = [tr.encode() for tr in tracks]
    tracks_in_mesh0 = sum((len(b) + 15) & ~15 for b in tr_bytes) <= (mlay.end - mlay.at)

    cont_end = LUNATIC_CONTAINER + LUNATIC_SPAN
    scratch_need = ((len(squad_mesh) + 15) & ~15) + (0 if tracks_in_mesh0 else sum((len(b) + 15) & ~15 for b in tr_bytes))
    scratch_start = (cont_end - scratch_need) & ~15
    slay = P.Layout(scratch_start, cont_end)
    at_squad = slay.put(squad_mesh, "3-dog golden-retriever huddle squad mesh")
    if tracks_in_mesh0:
        got = [mlay.put(b, f"huddle track {k}") for k, b in enumerate(tr_bytes)]
    else:
        got = [slay.put(b, f"huddle track {k}") for k, b in enumerate(tr_bytes)]

    state = clay.reserve(24, "huddle props state: frame, two tracks, anchor")
    table = clay.reserve(8, "huddle prop mesh addresses")
    clay.set(table, struct.pack("<2I", P.BASE + at_board, P.BASE + at_squad))
    wrap = clay.put(
        keyframed_prop_loop(LUNATIC_WATCHDOG, state, table, LUNATIC_CASTER, LUNATIC_PRIM, n_slots=2),
        "LUNATIC watchdog, then playbook + huddle squad",
    )
    shim = clay.put(P.init_shim(state, tuple(got + [0] * (2 - len(got))), LUNATIC_INIT),
                    "LUNATIC init through huddle prop shim")
    assert blob[LUNATIC_STUB:LUNATIC_STUB + 4] == P.jal_bytes(LUNATIC_INIT), hex(LUNATIC_STUB)
    code = [{"at": hex(a), "old": bytes(len(raw)).hex(), "new": raw.hex(), "about": about}
            for a, raw, about in clay.parts + mlay.parts if any(raw)]
    for at, raw, about in (
        (LUNATIC_WATCHDOG_REG, P.lui_addiu_a0(blob, LUNATIC_WATCHDOG_REG, wrap),
         "LUNATIC watchdog through huddle prop wrapper"),
        (LUNATIC_STUB, P.jal_bytes(shim), "LUNATIC init through huddle prop shim"),
    ):
        code.append({"at": hex(at), "old": blob[at:at + len(raw)].hex(), "new": raw.hex(), "about": about})
    room = {
        hex(LUNATIC_COLUMN): clay.end - clay.at,
        hex(LUNATIC_MESH0): mlay.end - mlay.at,
        "container_for_clip": scratch_start - LUNATIC_CONTAINER,
    }
    return empties, slay.scratch(), code, room


def cosmo_props(blob: bytes, tracks: list[Track], bench_mesh: bytes, pups_mesh: bytes,
                cue: tuple[int, int] | None = None, spits: tuple[int, int, int, int] | None = None):
    """Air Buddies props across COSMO's two emptied spheres:
    - COSMO_HOLE (0x23440, 4,260 B): compact 2-track wrapper, pose_cue, foe_spits, tracks, AND team bench!
    - COSMO_HOLE2 (0x2239C, 4,260 B): dedicated entirely to the 5 sculpted golden-retriever puppies!"""
    from fs7 import battlemodel as bm
    empties = {}
    lays = {}
    for hole in (P.COSMO_HOLE, COSMO_HOLE2):
        old, end = bm.Mesh.parse(blob, hole)
        empty = bm.Mesh([], [], old.pages).encode()
        empties[hole] = {"hex": empty.hex(), "bytes": len(empty), "about": "emptied: its tail holds the props"}
        lays[hole] = P.Layout((hole + len(empty) + 15) & ~15, end)
    lay, mlay = lays[P.COSMO_HOLE], lays[COSMO_HOLE2]
    state = lay.reserve(24, "the props' state: frame, two tracks, anchor x, z, y")
    caster = lay.reserve(4, "the caster (the init's a1)")
    table = lay.reserve(8, "the prop meshes' addresses")
    got = [lay.put(tr.encode(), f"prop track {k}") for k, tr in enumerate(tracks)]
    at_bench = lay.put(bench_mesh, "slatted wooden team bench mesh")
    at_pups = mlay.put(pups_mesh, "five sculpted golden-retriever puppies mesh")
    lay.set(table, struct.pack("<2I", P.BASE + at_bench, P.BASE + at_pups))
    wrap = lay.put(
        keyframed_prop_loop(P.COSMO_WATCHDOG, state, table, P.BASE + caster, P.COSMO_PRIM, n_slots=2),
        "the watchdog job, then the props",
    )
    shim = lay.put(P.init_shim(state, tuple(got + [0] * (2 - len(got))), P.COSMO_INIT, caster=caster),
                   "the init through the shim: the caster, the tracks")
    if cue:
        wrap = lay.put(P.pose_cue(wrap, state, *cue), "the watchdog's props, then the foe-pose cue (T414)")
    if spits:
        mesh_idx, start, length, spin = spits
        spit_addr = at_pups if mesh_idx == 1 else at_bench
        wrap = lay.put(P.foe_spits(wrap, state, spit_addr, start, length, spin, P.COSMO_PRIM),
                       "then a mesh through every foe (T421's spits)")
    assert blob[P.COSMO_STUB:P.COSMO_STUB + 4] == P.jal_bytes(P.COSMO_INIT)
    code = [{"at": hex(a), "old": bytes(len(raw)).hex(), "new": raw.hex(), "about": about}
            for a, raw, about in lay.parts + mlay.parts if any(raw)]
    for at, raw, about in (
        (P.COSMO_WATCHDOG_REG, P.lui_addiu_a0(blob, P.COSMO_WATCHDOG_REG, wrap), "the watchdog through the props"),
        (P.COSMO_STUB, P.jal_bytes(shim), "the init through the props' shim"),
    ):
        code.append({"at": hex(at), "old": blob[at:at + len(raw)].hex(), "new": raw.hex(), "about": about})
    room = {hex(h): l.end - l.at for h, l in lays.items()}
    return empties, code, room
