"""Headliner: Jerry's 4-1 Snap! (Omnislash, BUSHIN2), his stand-up set (T407; docs/LIMITS.md "Headliner").

A brick wall drops in behind him, the mic stand drops in front of him and a spotlight clicks on; then every one of
Omnislash's fifteen hits is a punchline landing on a foe: the foe's damage number, its flinch, a comic burst on it
and a thump. The last joke is the closer: the laugh track and one blast on every foe at once; he takes a bow.

What T355's Master of My Domain got wrong (seen in T407's diagnosis): it blanked BUSHIN2 0x2a18, the
`jal 0x800D4FA8` with event 0xA that queues each hit's hurt event, so the damage was taken but no number, no flinch,
nothing showed on any foe, and the held camera left the foes at or past the edge of the frame.

Mechanics stay FF7's: the battle picks each hit's target among the living foes when the action starts and applies
all fifteen results' damage then (`0x801517F0` + hit: the target; `0x800F99EC` + 12 x hit: the result). The effect
only decides when each result is *shown*. The hit wrapper here shows them in order, except that each foe's last
result is held back for the closer, where they are all queued together: every number shown is damage FF7 dealt,
and the closer hits every foe that was in the set.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np

import cameo_kit as C
import snap_kit as K
from cameo_kit import ease
from fs7 import battlecode as B

BASE = 0x801B0000

# -- the clock (effect steps, 15 a second; Jerry's clip frames are the same) ------------------------------------
# hits 1-14: the punchlines land, every 6 steps in two runs of seven with a beat on Jerry between (T415: the camera
# is on the foes for every one; 6 steps is the spacing proven in the engine)
JOKES = (26, 32, 38, 44, 50, 56, 62, 80, 86, 92, 98, 104, 110, 116)
CLOSER = 132                     # hit 15: the laugh track and the blast on every foe
END = 168                        # the effect ends (FF7: 280); Jerry's clip is as long
WALL_DOWN = 10                   # the wall lands
STAND_DOWN = 14                  # the stand lands
SPOT_ON = 17                     # the spotlight clicks on

# -- BUSHIN2's layout (file offsets; RAM 0x801B0000 + offset) -------------------------------------------------
CODE = 0x23880                   # in the first floor disc's allocation (0x2386C + its empty header) .. 0x24580
CODE_END = 0x24580
WALL = 0x24594                   # second floor disc's allocation .. 0x25294
WALL_END = 0x25294
SPOT = 0x252A8                   # third disc's .. 0x25BA8
SPOT_END = 0x25BA8
STAR = 0x262DC                   # the finale pillar's .. 0x26ADC
STAR_END = 0x26ADC
DATA = 0x273C0                   # a ring's: the wrapper's and the renderer's state (zero in the file, every cast)
DATA_END = 0x27BC0
D_FRAME, D_READY, D_JOKES, D_TOTAL, D_ORDER, D_TIMER, D_BIG, D_DUMMY, D_POS = 0, 2, 4, 6, 8, 0x18, 0x24, 0x30, 0x50
T1, T2 = 0x2B1F4, 0x2B214        # the hits' step tables (s16 x 16): hit k starts at T1[k] + 42, shows at T2[k] + 42

# -- FF7's routines and RAM ------------------------------------------------------------------------------------
QUEUE = 0x800D4FA8               # queue a battle event (a0 = 0xA: a hit's hurt event; +0 target, +0x10 result)
BONE = 0x800D3994                # (actor, bone, short[3] out): a bone's world position
ROT, COMP, SETROT, SETTRANS = 0x8003BF8C, 0x8003A63C, 0x8003B48C, 0x8003B51C
CAMERA = 0x800FA63C              # the battle camera's matrix
DRAW = 0x800D29D4                # draw a battle-format mesh (parameters at 0x1F800000)
SOUND = 0x800D55F4               # (0x20, 0x40, sound id): a sound effect now
PRIM = 0x801F338C                # the effect's primitive pointer (0x801B0030 swaps it every frame)
OT = 0x801517C0
CASTER = 0x801F3394              # s16: the caster's actor index
TARGETS = 0x801517F0             # u8 per hit: its target actor (0xFF none)
RESULTS = 0x800F99EC             # 12 bytes per hit: u16 damage, u16 flags (bit 1: the white critical flash)
HIT = 0x801DB34E                 # s16: BUSHIN2's hit counter (0-14)
ACTOR_POS = 0x80151A4C           # + 0xB9C x actor: s16 x, y, z
HIT_BONE = 0x8015190F            # + 0xB9C x actor: u8 the bone hits aim at
LAUGH, CLICK, DOINK, BLOW = 732, 734, 733, 0x1B
WALL_BACK = 700                  # the wall stands this far behind him (away from the camera: it faces the camera)
STAR_LIFT = -230                 # and this much higher (world y up): over the MP's head, clear of the battle menu
STAR_NEAR = -700                 # a burst is drawn this much nearer the camera than the bone, over the foe


def la(reg, addr):
    hi, lo = B.hi_lo(addr)
    return [("lui", reg, hi), ("addiu", reg, reg, lo)]


def call(addr):
    return [("jal", addr), ("nop",)]


def _code() -> tuple[bytes, int, int]:
    """The wrapper (at CODE) and the per-frame renderer; returns the code and both entry addresses."""
    at = BASE + CODE
    d = BASE + DATA
    a = []
    # ---- the hit wrapper: replaces `jal QUEUE` at 0x2a18 (its delay slot sets a0 = 0xA, unused here) ------------
    a += ["wrap", ("addiu", "sp", "sp", -0x30), ("sw", "ra", (0x28, "sp")), ("sw", "s0", (0x10, "sp")),
          ("sw", "s1", (0x14, "sp")), ("sw", "s2", (0x18, "sp")), ("sw", "s3", (0x1C, "sp")), ("sw", "s4", (0x20, "sp"))]
    a += la("s3", d)
    a += [("lh", "t0", (D_READY, "s3")), ("nop",), ("bne", "t0", "zero", "ready"), ("nop",)]
    # first hit: the show order. Pass 1: results whose foe is hit again later (in order); pass 2: each foe's last.
    a += la("s0", TARGETS)
    a += [("addiu", "s1", "zero", 0),                       # write position
          ("addiu", "t9", "zero", 0)]                       # pass (0, 1)
    a += ["pass", ("addiu", "t1", "zero", 0)]               # k
    a += ["each", ("addu", "t2", "s0", "t1"), ("lbu", "t3", (0, "t2")), ("addiu", "t4", "zero", 0xFF),
          ("beq", "t3", "t4", "next"), ("addiu", "t5", "t1", 1)]       # no target: never shown
    a += ["later", ("slti", "t6", "t5", 15), ("beq", "t6", "zero", "last"), ("addu", "t7", "s0", "t5"),
          ("lbu", "t7", (0, "t7")), ("nop",), ("beq", "t7", "t3", "again"), ("nop",),
          ("beq", "zero", "zero", "later"), ("addiu", "t5", "t5", 1)]
    a += ["again", ("bne", "t9", "zero", "next"), ("nop",), ("beq", "zero", "zero", "keep"), ("nop",)]
    a += ["last", ("beq", "t9", "zero", "next"), ("nop",)]
    a += ["keep", ("addu", "t7", "s3", "s1"), ("sb", "t1", (D_ORDER, "t7")), ("addiu", "s1", "s1", 1)]
    # the white critical flash off on every result (Pez's fix: the flag's bit 1)
    a += [("sll", "t7", "t1", 2), ("sll", "t8", "t1", 3), ("addu", "t7", "t7", "t8")]   # 12 k
    a += la("t8", RESULTS + 2)
    a += [("addu", "t7", "t7", "t8"), ("lhu", "t8", (0, "t7")), ("nop",), ("andi", "t8", "t8", 0xFFFD),
          ("sh", "t8", (0, "t7"))]
    a += ["next", ("addiu", "t1", "t1", 1), ("slti", "t6", "t1", 15), ("bne", "t6", "zero", "each"), ("nop",),
          ("bne", "t9", "zero", "ordered"), ("nop",),
          ("sh", "s1", (D_JOKES, "s3")), ("beq", "zero", "zero", "pass"), ("addiu", "t9", "zero", 1)]
    a += ["ordered", ("sh", "s1", (D_TOTAL, "s3")), ("addiu", "t0", "zero", 1), ("sh", "t0", (D_READY, "s3"))]
    # every hit: a joke shows the next held-over result; the closer shows all the held-back ones together
    a += ["ready"]
    a += la("t0", HIT)
    a += [("lh", "s0", (0, "t0")), ("lh", "s1", (D_JOKES, "s3")), ("lh", "s2", (D_TOTAL, "s3")),
          ("slti", "t1", "s0", 14), ("beq", "t1", "zero", "closer"), ("addiu", "s4", "zero", 0)]
    a += [("slt", "t1", "s0", "s1"), ("beq", "t1", "zero", "done"), ("nop",),
          ("addu", "t2", "s3", "s0"), ("lbu", "a0", (D_ORDER, "t2")), ("jal", "show"), ("addiu", "a1", "zero", 10)]
    a += [("addiu", "a0", "zero", 0x20), ("addiu", "a1", "zero", 0x40)] + [("jal", SOUND), ("addiu", "a2", "zero", CLICK)]
    a += [("beq", "zero", "zero", "done"), ("nop",)]
    a += ["closer", ("slt", "t1", "s1", "s2"), ("beq", "t1", "zero", "laugh"), ("addu", "t2", "s3", "s1"),
          ("lbu", "a0", (D_ORDER, "t2")), ("jal", "show"), ("addiu", "a1", "zero", 30),
          ("beq", "zero", "zero", "closer"), ("addiu", "s1", "s1", 1)]
    a += ["laugh", ("addiu", "a0", "zero", 0x20), ("addiu", "a1", "zero", 0x40), ("jal", SOUND),
          ("addiu", "a2", "zero", LAUGH)]
    a += ["done"] + la("v0", d + D_DUMMY)                   # BUSHIN2 writes its own target/hit into a dummy event
    a += [("lw", "ra", (0x28, "sp")), ("lw", "s0", (0x10, "sp")), ("lw", "s1", (0x14, "sp")),
          ("lw", "s2", (0x18, "sp")), ("lw", "s3", (0x1C, "sp")), ("lw", "s4", (0x20, "sp")),
          ("jr", "ra"), ("addiu", "sp", "sp", 0x30)]
    # show(a0 = result index, a1 = burst frames): queue its hurt event on its own target, start the burst
    a += ["show", ("addiu", "sp", "sp", -0x20), ("sw", "ra", (0x18, "sp")), ("sw", "a0", (0x10, "sp")),
          ("sw", "a1", (0x14, "sp"))]
    a += call(QUEUE)[:1] + [("addiu", "a0", "zero", 0xA)]
    a += [("lw", "t0", (0x10, "sp"))] + la("t1", TARGETS)
    a += [("addu", "t1", "t1", "t0"), ("lbu", "t1", (0, "t1")), ("lw", "t2", (0x14, "sp")),
          ("sh", "t1", (0, "v0")), ("sh", "t0", (0x10, "v0"))]
    a += la("t3", d)
    a += [("addu", "t3", "t3", "t1"), ("sb", "t2", (D_TIMER, "t3")), ("sb", "t2", (D_BIG, "t3")),
          ("lw", "ra", (0x18, "sp")), ("nop",), ("jr", "ra"), ("addiu", "sp", "sp", 0x20)]

    # ---- the per-frame renderer: FF7's buffer swap (0x801B0030), then the wall, the spotlight, the bursts ----------
    a += ["frame", ("addiu", "sp", "sp", -0x30), ("sw", "ra", (0x28, "sp")), ("sw", "s0", (0x10, "sp")),
          ("sw", "s1", (0x14, "sp")), ("sw", "s2", (0x18, "sp")), ("sw", "s3", (0x1C, "sp"))]
    a += call(BASE + 0x30)
    a += la("s3", d)
    a += [("lh", "s0", (D_FRAME, "s3")), ("nop",), ("addiu", "t0", "s0", 1), ("sh", "t0", (D_FRAME, "s3"))]
    a += _foe_camera()
    # the caster's floor position
    a += la("t0", CASTER) + [("lh", "t1", (0, "t0")), ("addiu", "t2", "zero", 0xB9C), ("mult", "t1", "t2"),
                             ("mflo", "t1")] + la("t2", ACTOR_POS)
    a += [("addu", "s1", "t1", "t2"),
          ("lh", "t3", (0, "s1")), ("lh", "t4", (4, "s1")), ("sh", "t3", (D_POS, "s3")),
          ("sh", "t4", (D_POS + 4, "s3"))]
    # the wall drops in: y = -(WALL_DOWN - frame) * 300 until it lands, with a thump as it does
    a += [("slti", "t5", "s0", WALL_DOWN), ("beq", "t5", "zero", "landed"), ("addiu", "t6", "zero", 0),
          ("addiu", "t6", "s0", -WALL_DOWN), ("sll", "t7", "t6", 8), ("sll", "t8", "t6", 5),
          ("addu", "t6", "t7", "t8"), ("sll", "t8", "t6", 0)]   # (frame - WALL_DOWN) x 288 (negative: up)
    a += ["landed", ("sh", "t6", (D_POS + 2, "s3"))]
    a += [("addiu", "t5", "zero", WALL_DOWN), ("bne", "s0", "t5", "no_thump"), ("nop",),
          ("addiu", "a0", "zero", 0x20), ("addiu", "a1", "zero", 0x40), ("jal", SOUND), ("addiu", "a2", "zero", BLOW)]
    a += ["no_thump"]
    # no wall in the foe shots: the camera looks past him at the foes, and the wall would stand in between; no
    # spotlight either (T421: its cone stood in the middle of 317's foe shot)
    for k, (start, end) in enumerate(_foe_shots(CAM_DELAY)):
        a += [("slti", "t5", "s0", start), ("bne", "t5", "zero", f"shot{k}"), ("slti", "t5", "s0", end),
              ("bne", "t5", "zero", "bursts"), ("nop",), f"shot{k}"]
    a += la("a0", BASE + WALL) + [("addiu", "a1", "zero", 0x20), ("addiu", "a3", "zero", WALL_BACK),
                                  ("jal", "mesh"), ("addiu", "a2", "zero", 4096)]
    a += ["no_wall"]
    # the spotlight: on (with a click) from SPOT_ON
    a += [("slti", "t5", "s0", SPOT_ON), ("bne", "t5", "zero", "bursts"), ("addiu", "t5", "zero", SPOT_ON),
          ("bne", "s0", "t5", "spot"), ("nop",),
          ("addiu", "a0", "zero", 0x20), ("addiu", "a1", "zero", 0x40), ("jal", SOUND), ("addiu", "a2", "zero", CLICK)]
    a += ["spot", ("lh", "t3", (0, "s1")), ("lh", "t4", (4, "s1")), ("sh", "t3", (D_POS, "s3")),
          ("sh", "zero", (D_POS + 2, "s3")), ("sh", "t4", (D_POS + 4, "s3"))]
    a += la("a0", BASE + SPOT) + [("addiu", "a1", "zero", 0x28), ("jal", "mesh"), ("addiu", "a2", "zero", 0)]
    # the bursts: each foe whose punchline just landed (timer > 0), at the bone hits aim at, facing the camera
    a += ["bursts", ("addiu", "s2", "zero", 4)]
    a += ["foe", ("addu", "t0", "s3", "s2"), ("lbu", "t1", (D_TIMER, "t0")), ("nop",),
          ("beq", "t1", "zero", "next_foe"), ("addiu", "t1", "t1", -1), ("sb", "t1", (D_TIMER, "t0")),
          ("lbu", "t2", (D_BIG, "t0")), ("sw", "t1", (0x20, "sp")), ("nop",), ("sw", "t2", (0x24, "sp")),
          ("addiu", "t3", "zero", 0xB9C), ("mult", "s2", "t3"), ("mflo", "t3")] + la("t4", HIT_BONE)
    a += [("addu", "t4", "t4", "t3"), ("lbu", "a1", (0, "t4")), ("addu", "a0", "s2", "zero")]
    a += la("a2", d + D_POS) + call(BONE)
    a += [("lh", "t0", (D_POS + 2, "s3")), ("lh", "t1", (D_TALL, "s3")), ("nop",), ("beq", "t1", "zero", "lifted"),
          ("addiu", "t0", "t0", STAR_LIFT), ("addiu", "t0", "t0", TALL_LIFT - STAR_LIFT),
          "lifted", ("sh", "t0", (D_POS + 2, "s3"))]
    # the pop: it lands big and settles (a joke: 0.99 to 0.63 of the mesh; the closer's blast: 1.32 to 0.88)
    a += [("lw", "t1", (0x20, "sp")), ("lw", "t2", (0x24, "sp")), ("addiu", "t5", "zero", 30),
          ("beq", "t2", "t5", "big"), ("nop",),
          ("addiu", "t3", "zero", 160), ("mult", "t1", "t3"), ("mflo", "t4"),
          ("beq", "zero", "zero", "star"), ("addiu", "a2", "t4", 2600)]
    a += ["big", ("addiu", "t3", "zero", 60), ("mult", "t1", "t3"), ("mflo", "t4"), ("addiu", "a2", "t4", 3600)]
    a += ["star", ("addiu", "a3", "zero", STAR_NEAR)] + la("a0", BASE + STAR) + [("jal", "mesh"), ("addiu", "a1", "zero", 0x20)]
    a += ["next_foe", ("addiu", "s2", "s2", 1), ("slti", "t0", "s2", 10), ("bne", "t0", "zero", "foe"), ("nop",)]
    a += [("lw", "ra", (0x28, "sp")), ("lw", "s0", (0x10, "sp")), ("lw", "s1", (0x14, "sp")),
          ("lw", "s2", (0x18, "sp")), ("lw", "s3", (0x1C, "sp")), ("jr", "ra"), ("addiu", "sp", "sp", 0x30)]

    # ---- mesh(a0 = mesh, a1 = flags, a2 = 0: in the world | s: facing the camera at s/4096, a3 further from it) ------
    # at DATA + D_POS (s16 x, y, z). The same calls TIFA's props make (elaine_props.draw_callback).
    a += ["mesh", ("addiu", "sp", "sp", -0x70), ("sw", "ra", (0x68, "sp")), ("sw", "a0", (0x60, "sp")),
          ("sw", "a1", (0x5C, "sp")), ("sw", "a2", (0x58, "sp")), ("sw", "a3", (0x54, "sp")),
          ("sh", "zero", (0x10, "sp")), ("sh", "zero", (0x12, "sp")), ("sh", "zero", (0x14, "sp")),
          ("addiu", "a0", "sp", 0x10)] + [("jal", ROT), ("addiu", "a1", "sp", 0x20)]
    a += la("t0", d + D_POS) + [("lh", "t1", (0, "t0")), ("lh", "t2", (2, "t0")), ("lh", "t3", (4, "t0")),
                                ("sw", "t1", (0x34, "sp")), ("sw", "t2", (0x38, "sp")), ("sw", "t3", (0x3C, "sp"))]
    a += la("a0", CAMERA) + [("addiu", "a1", "sp", 0x20), ("jal", COMP), ("addiu", "a2", "sp", 0x20)]
    a += [("lw", "t0", (0x58, "sp")), ("nop",), ("beq", "t0", "zero", "world"), ("nop",)]
    # the wall (pushed away from the camera) only when he is in front of the camera: in the foe shots he is behind
    # it, and the wall would stand between the camera and the foes
    a += [("lw", "t2", (0x54, "sp")), ("lw", "t1", (0x3C, "sp")), ("blez", "t2", "facing"), ("slti", "t3", "t1", 1200),
          ("bne", "t3", "zero", "skip"), ("nop",)]
    a += ["facing"]
    a += [("sh", "t0", (0x20, "sp")), ("sh", "zero", (0x22, "sp")), ("sh", "zero", (0x24, "sp")),
          ("sh", "zero", (0x26, "sp")), ("sh", "t0", (0x28, "sp")), ("sh", "zero", (0x2A, "sp")),
          ("sh", "zero", (0x2C, "sp")), ("sh", "zero", (0x2E, "sp")), ("sh", "t0", (0x30, "sp")),
          ("lw", "t1", (0x3C, "sp")), ("lw", "t2", (0x54, "sp")), ("nop",), ("addu", "t1", "t1", "t2"),
          ("sw", "t1", (0x3C, "sp"))]
    a += ["world", ("addiu", "a0", "sp", 0x20)] + call(SETROT) + [("addiu", "a0", "sp", 0x20)] + call(SETTRANS)
    a += la("t0", 0x1F800000) + [("lw", "t1", (0x60, "sp")), ("lw", "t2", (0x5C, "sp")), ("sw", "t1", (0, "t0")),
                                 ("sw", "t2", (4, "t0")), ("sh", "zero", (8, "t0")), ("sh", "zero", (10, "t0")),
                                 ("addiu", "t1", "zero", 32), ("sh", "t1", (12, "t0")), ("sh", "zero", (14, "t0"))]
    a += la("a0", 0x1F800000)                                # the parameter block
    a += la("t0", OT) + [("lw", "a1", (0, "t0")), ("addiu", "a2", "zero", 12)] + la("t0", PRIM)
    a += [("lw", "a3", (0, "t0")), ("nop",), ("jal", DRAW), ("addiu", "a1", "a1", 0x70)]
    a += la("t0", PRIM) + [("sw", "v0", (0, "t0")), "skip", ("lw", "ra", (0x68, "sp")), ("nop",), ("jr", "ra"),
                           ("addiu", "sp", "sp", 0x70)]
    code = B.assemble(a, at)
    labels, pc = {}, at
    for ln in a:
        if isinstance(ln, str):
            labels[ln] = pc
        else:
            pc += 4
    return code, labels["wrap"], labels["frame"]


# The foe shots (T415). Camera 59's scripts only hold the shots on Jerry; the renderer places the camera for the foe
# shots itself, each frame of them, from where the targets actually stand (one script cannot frame both battle 300's
# small MPs and battle 324's Guard Scorpion: fitted to the Scorpion the MPs stay small, fitted to the MPs it clips).
# At the effect's first frame it takes the box round every hit's target (ACTOR_POS) and checks each one's hit bone
# (BONE): a tall foe (its hit bone higher than TALL_Y) gets the WIDE framing, a wide spread SPREAD, else TIGHT; all are
# offsets from the box's centre (battle units, y down: (eye x, y, z), (focus x, y, z)). The eye and the focus are
# written to the battle camera's current position in RAM (found by a RAM search during a foe shot: three 14-byte
# copies at 0x80151844 / 0x801518A4, and the camera interpreter's three 0x50-byte slots at 0x800F7F06 / 0x800F7EDE).
# The script waits while they are written (it writes only on a move), and its next move is the cut back to Jerry, so
# neither cut shows a frame of the other framing.
CAM_EYE = ((0x80151844, 0xE), (0x800F7F06, 0x50))
CAM_FOCUS = ((0x801518A4, 0xE), (0x800F7EDE, 0x50))
TIGHT = ((1500, -1150, 4300), (0, -350, -200))
WIDE = ((0, -1750, 6750), (0, -900, 0))
TALL_Y = -1300                   # a hit bone higher than this (world y up is negative): a tall foe (the Scorpion's ~1,750)
SPAN_X, SPAN_Z = 1800, 1400      # targets spread wider than this: the spread framing (the wide one if a foe is tall)
# T420: small foes spread wide and deep (battle 317: two Grunts in front, three Mono Drives 1,700 behind) got WIDE,
# which is aimed 900 up for the Scorpion: the front row stood under the battle menu, heads at the frame's edge. SPREAD
# is farther back with the focus low (offline projection, H 512: the front row's feet ~90 px above the menu, the back
# row whole); battles 300 (TIGHT) and 324 (WIDE, tall) are unchanged.
SPREAD = ((0, -2070, 6800), (0, -300, 250))
# T421: that eye stood behind the party line (z 6,050 in 317, the party at 1,700) and only 1,800 up: a party member's
# head and the spotlight cone showed at the bottom of every foe shot. Now higher and nearer, looking down on the box
# (the shot Da Vinci's Sleep uses for the same formation, kramer_sleep.SPREAD_EYE at its s): offline projection, H 512,
# battle 317: the five foes and their bursts between x 18 and 302, feet above the menu (y 157 of 165), the party's
# heads at y 230 (under the menu); and the spotlight is not drawn in the foe shots (as the wall).
TALL_LIFT = 250                  # on a tall foe the burst sits this much below the hit bone (STAR_LIFT would clip it)
D_MINX, D_MAXX, D_MINZ, D_MAXZ, D_TALL, D_CAMOK, D_CAM, D_JCAM = 0x60, 0x62, 0x64, 0x66, 0x68, 0x6A, 0x6C, 0x78
# The shots on Jerry, in the world from his floor position: T407's script shots (SHOTS) as the engine placed them
# (read back from the camera matrix in battle 300: the eye lands at 1.5 x the script's x and z)
JERRY_CAM = {"close": ((2552, -1298, -216), (0, -750, 0)), "medium": ((4080, -1555, -749), (0, -680, 0))}


def _foe_camera() -> list:
    """The renderer's camera block (s0: its frame count, s3: DATA): the framing at frame 0, then the foe shots."""
    d = BASE + DATA
    a = [("bne", "s0", "zero", "cam_ready"), ("nop",),
         ("addiu", "t0", "zero", 0x7FFF), ("sh", "t0", (D_MINX, "s3")), ("sh", "t0", (D_MINZ, "s3")),
         ("addiu", "t0", "zero", -0x8000), ("sh", "t0", (D_MAXX, "s3")), ("sh", "t0", (D_MAXZ, "s3")),
         ("sh", "zero", (D_TALL, "s3")), ("sh", "zero", (D_CAMOK, "s3")), ("addiu", "s1", "zero", 0)]
    a += ["ctgt"] + la("t0", TARGETS) + [("addu", "t0", "t0", "s1"), ("lbu", "s2", (0, "t0")),
                                         ("addiu", "t1", "zero", 0xFF), ("beq", "s2", "t1", "cnext"), ("nop",)]
    a += [("addiu", "t3", "zero", 0xB9C), ("mult", "s2", "t3"), ("mflo", "t3")] + la("t4", ACTOR_POS)
    a += [("addu", "t4", "t4", "t3"), ("lh", "t5", (0, "t4")), ("lh", "t6", (4, "t4"))]
    for lo, hi, r, k in ((D_MINX, D_MAXX, "t5", "x"), (D_MINZ, D_MAXZ, "t6", "z")):
        a += [("lh", "t7", (lo, "s3")), ("nop",), ("slt", "t8", r, "t7"), ("beq", "t8", "zero", f"cmin{k}"), ("nop",),
              ("sh", r, (lo, "s3")), f"cmin{k}",
              ("lh", "t7", (hi, "s3")), ("nop",), ("slt", "t8", "t7", r), ("beq", "t8", "zero", f"cmax{k}"), ("nop",),
              ("sh", r, (hi, "s3")), f"cmax{k}"]
    a += [("addiu", "t3", "zero", 0xB9C), ("mult", "s2", "t3"), ("mflo", "t3")] + la("t4", HIT_BONE)
    a += [("addu", "t4", "t4", "t3"), ("lbu", "a1", (0, "t4")), ("addu", "a0", "s2", "zero")]
    a += la("a2", d + D_POS) + call(BONE)
    a += [("lh", "t0", (D_POS + 2, "s3")), ("nop",), ("slti", "t1", "t0", TALL_Y), ("beq", "t1", "zero", "cnext"),
          ("addiu", "t1", "zero", 1), ("sh", "t1", (D_TALL, "s3"))]
    a += ["cnext", ("addiu", "s1", "s1", 1), ("slti", "t0", "s1", 15), ("bne", "t0", "zero", "ctgt"), ("nop",)]
    a += [("lh", "t0", (D_MINX, "s3")), ("lh", "t1", (D_MAXX, "s3")), ("addiu", "t9", "zero", 0x7FFF),
          ("beq", "t0", "t9", "cam_ready"), ("addu", "t2", "t0", "t1"), ("sra", "t2", "t2", 1), ("subu", "t3", "t1", "t0"),
          ("lh", "t0", (D_MINZ, "s3")), ("lh", "t1", (D_MAXZ, "s3")), ("nop",),
          ("addu", "t4", "t0", "t1"), ("sra", "t4", "t4", 1), ("subu", "t5", "t1", "t0"),
          # T433: t8 = 1 when the targets stand on the far side of the caster from FF7's normal layout (+z: a pincer's
          # back row, a back attack's foes): every framing is then turned half round the box (x and z negated), so
          # the camera looks at them from the party's side, as in a normal battle, not at their backs
          ("lh", "t6", (D_TALL, "s3"))] + la("t8", CASTER) + [("lh", "t8", (0, "t8")), ("addiu", "t7", "zero", 0xB9C),
          ("mult", "t8", "t7"), ("mflo", "t8")] + la("t7", ACTOR_POS + 4) + [("addu", "t8", "t8", "t7"),
          ("lh", "t8", (0, "t8")), ("nop",), ("slt", "t8", "t8", "t4"),
          ("bne", "t6", "zero", "cwide"), ("slti", "t7", "t3", SPAN_X),
          ("beq", "t7", "zero", "cspread"), ("slti", "t7", "t5", SPAN_Z), ("beq", "t7", "zero", "cspread"), ("nop",)]
    framings = [(lb, f) for lb, f in (("ctight", TIGHT), ("cwide", WIDE), ("cspread", SPREAD))]
    framings += [(lb + "_r", ((-ex, ey, -ez), (-fx, fy, -fz))) for lb, ((ex, ey, ez), (fx, fy, fz)) in framings]
    for label, ((ex, ey, ez), (fx, fy, fz)) in framings:
        if not label.endswith("_r"):
            a += [label, ("bne", "t8", "zero", label + "_r"), ("nop",)]
            label = label + "_n"
        a += [label, ("addiu", "t0", "t2", ex), ("sh", "t0", (D_CAM, "s3")), ("addiu", "t0", "zero", ey),
              ("sh", "t0", (D_CAM + 2, "s3")), ("addiu", "t0", "t4", ez), ("sh", "t0", (D_CAM + 4, "s3")),
              ("addiu", "t0", "t2", fx), ("sh", "t0", (D_CAM + 6, "s3")), ("addiu", "t0", "zero", fy),
              ("sh", "t0", (D_CAM + 8, "s3")), ("addiu", "t0", "t4", fz), ("sh", "t0", (D_CAM + 10, "s3")),
              ("addiu", "t0", "zero", 1), ("beq", "zero", "zero", "cam_ready"), ("sh", "t0", (D_CAMOK, "s3"))]
    # every frame: which shot (CUTS, in the renderer's frames), then that shot's eye and focus
    kinds = {"close": 0, "medium": 1, "foes": 2}
    cuts = [(step - WALL_LAG, kinds[shot]) for step, shot in CUTS]
    a += ["cam_ready", ("addiu", "t9", "zero", cuts[0][1])]
    for start, kind in cuts[1:]:
        a += [("slti", "t5", "s0", start), ("bne", "t5", "zero", "kind_done"), ("nop",), ("addiu", "t9", "zero", kind)]
    a += ["kind_done", ("addiu", "t5", "zero", 2), ("bne", "t9", "t5", "jerry_cam"), ("nop",),
          ("lh", "t0", (D_CAMOK, "s3")), ("nop",), ("beq", "t0", "zero", "no_cam"), ("nop",),
          ("beq", "zero", "zero", "write_cam"), ("addiu", "t8", "s3", D_CAM)]
    # the shots on Jerry: the caster's floor position plus the shot's offsets
    a += ["jerry_cam"] + la("t0", CASTER) + [("lh", "t1", (0, "t0")), ("addiu", "t2", "zero", 0xB9C), ("mult", "t1", "t2"),
                                             ("mflo", "t1")] + la("t2", ACTOR_POS)
    a += [("addu", "t1", "t1", "t2"), ("lh", "t2", (0, "t1")), ("lh", "t4", (4, "t1")), ("addiu", "t8", "s3", D_JCAM)]
    for name, kind in (("close", 0), ("medium", 1)):
        (ex, ey, ez), (fx, fy, fz) = JERRY_CAM[name]
        a += [("addiu", "t5", "zero", kind), ("bne", "t9", "t5", f"not_{name}"), ("nop",),
              ("addiu", "t0", "t2", ex), ("sh", "t0", (0, "t8")), ("addiu", "t0", "zero", ey), ("sh", "t0", (2, "t8")),
              ("addiu", "t0", "t4", ez), ("sh", "t0", (4, "t8")), ("addiu", "t0", "t2", fx), ("sh", "t0", (6, "t8")),
              ("addiu", "t0", "zero", fy), ("sh", "t0", (8, "t8")), ("addiu", "t0", "t4", fz), ("sh", "t0", (10, "t8")),
              f"not_{name}"]
    a += ["write_cam"]
    for places, at in ((CAM_EYE, 0), (CAM_FOCUS, 6)):
        for base, stride in places:
            a += la("t0", base)
            for c in range(3):
                a += [("lh", "t1", (at + 2 * c, "t8")), ("nop",)] + [("sh", "t1", (k * stride + 2 * c, "t0"))
                                                                     for k in range(3)]
    return a + ["no_cam"]


# -- the props --------------------------------------------------------------------------------------------------

def wall_mesh() -> dict:
    """The comedy club's brick wall: big bricks in running bond on dark mortar, floor to above his head (y down,
    the floor at 0; the wall's face at z = 0 faces the foes, -z)."""
    w, top, bh, gap = 800, -1650, 165, 22
    # the mortar behind, cut into pieces so each sorts just behind the bricks in front of it (one big polygon is
    # sorted by its middle and drew over the bricks at the bottom)
    parts = [C.facets(C.quad((x0, y0, 60), (x1, y0, 60), (x1, y1, 60), (x0, y1, 60)), (52, 30, 26))
             for x0, x1 in ((-w, -w / 3), (-w / 3, w / 3), (w / 3, w))
             for y0, y1 in ((0, top / 3), (top / 3, 2 * top / 3), (2 * top / 3, top))]
    reds = [(150, 58, 40), (128, 46, 34), (166, 72, 48), (140, 64, 44)]
    row = 0
    y = 0
    while y > top + 1:
        y0, y1 = y - gap / 2, max(top, y - bh + gap / 2)
        half = 250 if row % 2 else 0
        x = -w - half
        n = 0
        while x < w:
            x0, x1 = max(-w, x + gap / 2), min(w, x + 500 - gap / 2)
            if x1 - x0 > 60:
                parts.append(C.facets(C.quad((x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)),
                                      reds[(row * 3 + n) % len(reds)]))
            x += 500
            n += 1
        y -= bh
        row += 1
    return K.mesh_json(C.Soup.join(parts), note="Headliner: the club's brick wall behind him")


def spot_mesh() -> dict:
    """The spotlight: a pool of light on the floor round his feet and the far half of a soft cone down onto him
    (drawn semi-transparent)."""
    n, r, rim = 14, 430, 520
    ang = [2 * math.pi * k / n for k in range(n)]
    pool = [((0, -4, 0), (r * math.cos(a), -4, r * math.sin(a)), (r * math.cos(b), -4, r * math.sin(b)))
            for a, b in zip(ang, ang[1:] + ang[:1])]
    halo = [t for a, b in zip(ang, ang[1:] + ang[:1])
            for t in C.quad((r * math.cos(a), -3, r * math.sin(a)), (rim * math.cos(a), -3, rim * math.sin(a)),
                            (rim * math.cos(b), -3, rim * math.sin(b)), (r * math.cos(b), -3, r * math.sin(b)))]
    top, tr = -2300, 70
    back = [k * math.pi / 7 for k in range(8)]          # only the cone's far half (+z, behind him): a front half
    cone = [t for a, b in zip(back, back[1:])            # drawn over him greyed him out
            for t in C.quad((tr * math.cos(a), top, tr * math.sin(a)), (tr * math.cos(b), top, tr * math.sin(b)),
                            (r * math.cos(b), -6, r * math.sin(b)), (r * math.cos(a), -6, r * math.sin(a)))]
    parts = [C.facets(pool, (150, 140, 96)), C.facets(halo, (60, 56, 38)), C.facets(cone, (46, 44, 32))]
    return K.mesh_json(C.Soup.join(parts), note="Headliner: the spotlight's pool and cone")


def star_mesh() -> dict:
    """The punchline's burst: a fat yellow ten-point star on a red one (faces the camera: drawn in its frame)."""
    def star(ro, ri, z, col):
        pts = [((ro if k % 2 == 0 else ri) * math.sin(math.pi * k / 10),
                -(ro if k % 2 == 0 else ri) * math.cos(math.pi * k / 10), z) for k in range(20)]
        return C.facets([((0, 0, z), pts[k], pts[(k + 1) % 20]) for k in range(20)], col)
    return K.mesh_json(C.Soup.join([star(400, 210, 30, (210, 30, 24)), star(320, 165, 0, (255, 222, 40)),
                                    star(120, 80, -20, (255, 252, 220))]),
                       note="Headliner: a punchline's burst on the foe")


# -- Jerry's set (clip entry 0, END frames) ---------------------------------------------------------------------

def clip(rig: K.Rig) -> K.Clip:
    """The stand drops in front of him, he takes two crisp grounded steps up to it, and delivers the set:
    every punchline lands with anticipation -> curved arc gesture -> hip bounce & torso follow-through (points,
    shrugs, chops, mic lean-in, knee slap), a cocky medium-shot riff between runs, a huge crouch -> V-arms
    closer, a genuine deep FORWARD theatrical gentleman's bow, and two grounded steps back to battle stance."""
    import jerry_snaps as J
    import snap_disney as D
    from snap_kit import CHEST, ENEMY, L_ARM, L_HAND, R_ARM, R_HAND, UP

    idle = rig.pose()
    grip = rig.grip()
    base = J.stance_pose(idle, [0.0, -490.0, 0.0], face=ENEMY)
    rot0 = base.world()[0][0]
    fwd_stage = base.axis(CHEST)
    mic = J.lean_stand(base, tilt=12.0, ahead=525.0, side=-55.0)
    sky = mic.copy()
    sky[1, 3] -= 2600
    mic_pt = rot0.T @ (J.stand_point(mic, 560) - base.root)

    # Idle & stage world ankle+toe targets (ZERO foot skate & constant L_FOOT/R_FOOT locals -> huge byte savings!)
    idle_L_d, idle_R_d = J.idle_foot_dirs(idle)
    idle_L_ft = (idle.tip(K.L_SHIN).copy(), idle_L_d)
    idle_R_ft = (idle.tip(K.R_SHIN).copy(), idle_R_d)
    st_L_ft, st_R_ft = J.stance_feet((0.0, 0.0, 0.0), fwd_stage, spread=96.0, stagger_l=18.0, stagger_r=-12.0)
    bow_R_ft = (st_R_ft[0] - fwd_stage * 115.0, st_R_ft[1])

    def v(x, y, z):
        return np.array([x, y, z], float)

    # Each gesture: (r_hand, l_hand, pitch_fwd, yaw_left, roll_right, nod_down, hip_drop, shrug)
    # Keep hip_drop crisp & clean on dramatic physical beats (wall-thump, shrugs, chops, knee slap, closer, bow)
    # while holding steady on quick point/mic beats so BUSHIN2 packs comfortably inside its 9,812-byte budget!
    r_rest, l_rest = v(85, -45, -140), v(85, -45, 140)
    at_mic = (mic_pt, v(135, -75, 145), 10.0, 0.0, 0.0, 4.0, 0.0, 0.0)
    G = {
        "point_r": (v(265, -180, -125), l_rest, 12.0, -20.0, -6.0, 6.0, 0.0, 0.0),
        "point_l": (r_rest, v(265, -180, 125), 12.0, 20.0, 6.0, 6.0, 0.0, 0.0),
        "shrug":   (v(172, -132, -205), v(172, -132, 205), -10.0, 4.0, 9.0, -10.0, 38.0, 0.0),
        "chop":    (v(240, -35, -65), v(115, -55, 152), 22.0, -14.0, -7.0, 10.0, 48.0, 0.0),
        "mic":     (mic_pt, v(182, -92, 142), 18.0, 6.0, -4.0, 8.0, 0.0, 0.0),
        "knee":    (v(192, 72, -108), v(138, -50, 162), 34.0, -10.0, 6.0, 14.0, 68.0, 0.0),
    }
    ANTIC = {
        "point_r": (v(115, -190, -135), l_rest, -6.0, 14.0, 6.0, -6.0, 0.0, 0.0),
        "point_l": (r_rest, v(115, -190, 135), -6.0, -14.0, -6.0, -6.0, 0.0, 0.0),
        "shrug":   (v(110, -40, -130), v(110, -40, 130), 10.0, -4.0, -5.0, 6.0, 38.0, 0.0),
        "chop":    (v(125, -240, -110), v(115, -55, 148), -10.0, 16.0, 7.0, -8.0, 0.0, 0.0),
        "mic":     (mic_pt, v(115, -45, 152), -4.0, -6.0, 4.0, -4.0, 0.0, 0.0),
        "knee":    (v(130, -205, -132), v(130, -68, 158), -8.0, 10.0, -4.0, -6.0, 0.0, 0.0),
    }
    order = ["point_r", "shrug", "chop", "point_l", "mic", "point_r", "knee",
             "shrug", "chop", "point_l", "mic", "point_r", "shrug", "chop"]

    keys = [
        (0,  (r_rest, l_rest, 0.0, 0.0, 0.0, -6.0, 0.0, 0.0)),
        (5,  (r_rest, l_rest, -6.0, 6.0, 0.0, -18.0, 0.0, 0.0)),
        (10, (v(110, -70, -162), v(110, -70, 162), 14.0, 0.0, 4.0, 6.0, 56.0, 0.0)),
        (14, (v(120, -65, -152), v(120, -65, 152), 6.0, -4.0, -3.0, -10.0, 26.0, 0.0)),
        (17, (v(148, -108, -172), v(148, -108, 172), -10.0, 0.0, 0.0, -10.0, -14.0, 0.0)),
        (21, at_mic),
    ]
    for idx, (h, g) in enumerate(zip(JOKES, order)):
        r, l, pitch, yaw, roll, nod, hd, shr = G[g]
        keys += [
            (h - 3, ANTIC[g]),
            (h,     G[g]),
            (h + 2, (r, l, pitch * 0.78, yaw * 0.9, roll * 0.85, nod * 0.65, hd, 0.0)),
        ]
        if idx == 6:
            keys += [
                (66, at_mic),
                (70, (v(158, -132, -192), v(158, -132, 192), -8.0, -12.0, 8.0, -8.0, 32.0, 0.0)),
                (73, (v(258, -162, -110), v(148, -88, 162), 10.0, 14.0, -6.0, 4.0, 0.0, 0.0)),
                (76, at_mic),
            ]

    coil_close = (v(142, -35, -118), v(142, -35, 118), 22.0, 0.0, 0.0, 10.0, 60.0, 0.0)
    v_arms_hi  = (v(132, -268, -190), v(132, -268, 190), -14.0, 0.0, 0.0, -16.0, -20.0, 0.0)
    v_arms_bnc = (v(142, -240, -205), v(142, -240, 205), -8.0, 6.0, 5.0, -12.0, 18.0, 0.0)
    bow_flour  = (v(162, -122, -210), v(152, -102, 172), -12.0, -8.0, -4.0, -10.0, 0.0, 0.0)
    bow_deep   = (v(152, -20, -192), v(148, -10, -25), 54.0, 6.0, 4.0, 16.0, 62.0, 0.0)
    bow_hold   = (v(156, -15, -188), v(146, -15, -20), 50.0, 2.0, -2.0, 14.0, 62.0, 0.0)
    take_mic   = (mic_pt, l_rest, 12.0, 0.0, 0.0, 4.0, 0.0, 0.0)

    keys += [
        (JOKES[-1] + 4, at_mic),
        (CLOSER - 9,    (mic_pt, v(162, -88, 162), 14.0, -8.0, 0.0, 6.0, 0.0, 0.0)),
        (CLOSER - 5,    coil_close),
        (CLOSER - 1,    v_arms_hi),
        (CLOSER + 3,    v_arms_bnc),
        (CLOSER + 7,    v_arms_hi),
        (CLOSER + 10,   bow_flour),
        (CLOSER + 14,   bow_deep),
        (CLOSER + 20,   bow_hold),
        (CLOSER + 25,   take_mic),
        (END - 12,      take_mic),
        (END - 1,       (r_rest, l_rest, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
    ]

    # T635 Shock-Comedy Stand-Up: manic rapid-fire whip-snaps on every punchline + violent mic-whip closer + recoil stagger!
    def sample_key(f: int):
        if f <= keys[0][0]:
            return keys[0][1]
        for (f0, a), (f1, b) in zip(keys, keys[1:]):
            if f <= f1:
                u = (f - f0) / max(1e-9, f1 - f0)
                # Abrupt Tex-Avery whip-snaps on punchline & closer deliveries!
                t = D.ease_out(u, 3.0) if (21 <= f0 <= CLOSER + 14 and f1 - f0 <= 5) else D.smoothstep(u)
                r_p = D.arc_lerp(a[0], b[0], t, v(40.0, -24.0, -38.0))
                l_p = D.arc_lerp(a[1], b[1], t, v(40.0, -24.0, 38.0))
                scalars = tuple(x * (1.0 - t) + y * t for x, y in zip(a[2:], b[2:]))
                return (r_p, l_p, *scalars)
        return keys[-1][1]

    # Comfortable 5-frame grounded steps (never hit limb velocity guard -> ZERO skate & ZERO pop!)
    wp_L = [(-1, -1, idle_L_ft), (0.0, 5.0, st_L_ft), (END - 6.0, END - 1.0, idle_L_ft)]
    wp_R = [(-1, -1, idle_R_ft), (5.0, 10.0, st_R_ft),
            (CLOSER + 9.0, CLOSER + 14.0, bow_R_ft), (CLOSER + 20.0, CLOSER + 25.0, st_R_ft),
            (END - 11.0, END - 6.0, idle_R_ft)]

    poses: list[K.Pose] = []
    for f in range(END):
        if f == 0 or f == END - 1:
            poses.append(idle.copy())
            continue
        r_p, l_p, pitch, yaw, roll, nod, hip_drop, shr = sample_key(f)

        in_w = D.smoothstep(min(1.0, f / 10.0))
        out_w = D.smoothstep(max(0.0, (f - (END - 11.0)) / 10.0))
        stage_w = in_w * (1.0 - out_w)

        hip_y = -466.0 * (1.0 - stage_w) + (-490.0 + hip_drop) * stage_w
        root_xyz = np.array([0.0, hip_y, 0.0])

        q = J.stance_pose(idle, root_xyz, face=CHEST, turn=90.0 * stage_w)
        J.torso_pose(q, pitch=pitch * stage_w, yaw=yaw * stage_w, roll=roll * stage_w, compact=True)
        J.head_pose(q, nod=nod * stage_w, yaw=0.35 * yaw * stage_w, tilt=0.55 * roll * stage_w)

        J.anchor_jerry_legs(q, {
            "L": J.step_oriented(wp_L, f, lift=135.0 if f <= 5 else 108.0),
            "R": J.step_oriented(wp_R, f, lift=108.0),
        })

        r_world = base.root + rot0 @ r_p + np.array([0.0, hip_drop * 0.35, 0.0])
        l_world = base.root + rot0 @ l_p + np.array([0.0, hip_drop * 0.35, 0.0])
        r_idle_w = idle.tip(K.R_FORE)
        l_idle_w = idle.tip(K.L_FORE)
        r_tgt = r_idle_w * (1.0 - stage_w) + r_world * stage_w
        l_tgt = l_idle_w * (1.0 - stage_w) + l_world * stage_w
        J.arm_reach(q, R_ARM, r_tgt, q.axis([-0.25, 0.65, -1.0]), max_frac=0.85)
        J.arm_reach(q, L_ARM, l_tgt, q.axis([-0.25, 0.65, 1.0]), max_frac=0.85)

        # Manic punchline shocks, seismic closer tremor (CLOSER-1..CLOSER+8), & violent recoil stagger (CLOSER+7..14)!
        if CLOSER - 1 <= f <= CLOSER + 8:
            J.apply_chaos(q, D.rage_tremor, f, q.axis(CHEST), q.axis(J.LEFT_SIDE),
                          compact=True, amp=0.95 * D.window(f, CLOSER - 1.5, CLOSER + 8.5, 1.0, 2.0),
                          torso_deg=10.0, arm_deg=12.0, head_deg=2.2)
        elif CLOSER + 7 < f <= CLOSER + 14:
            J.apply_chaos(q, D.recoil_knockback, f, float(CLOSER + 7.0), 7.5, q.axis(CHEST), q.axis(J.LEFT_SIDE),
                          compact=True, back_deg=30.0, twist_deg=20.0, arm_flail=24.0)
        elif 70 <= f <= 75 or any(h <= f <= h + 1 for h in JOKES[1::2]):
            J.apply_chaos(q, D.rage_tremor, f, q.axis(CHEST), q.axis(J.LEFT_SIDE),
                          compact=True, amp=0.65, torso_deg=7.5, arm_deg=9.0, head_deg=1.8)
        poses.append(q)

    take, home = END - 15, END - 1
    idle_wpn = idle.hand() @ grip
    d_mic = -mic[:3, 2]
    d_idle = -idle_wpn[:3, 2]

    def weapon(p, f):
        if f < 4:
            return sky
        if f < take:
            if CLOSER - 2 <= f <= CLOSER + 10:
                # Violent mic-whip tilt forward-and-back around its floor base (stays 100% clear of Jerry!)
                whip = D.punch_impact_pulse(f, float(CLOSER), antic_frames=2.0, snap_frames=2.0,
                                            settle_frames=9.0, antic=-0.4, over=1.3)
                return J.lean_stand(base, tilt=12.0 - 14.0 * whip, ahead=525.0, side=-55.0)
            return K.drop(sky, mic, STAND_DOWN - 4)(p, f - 4)
        if f >= home:
            return idle_wpn
        t = ease((f - take) / (home - take))
        # Sweep pole OUTWARD in +x_world (away from Jerry's head & legs!) while transitioning to idle grip!
        bell = math.sin(math.pi * t)
        d = K.unit(d_mic * (1.0 - t) + d_idle * t + np.array([0.55 * bell, -0.25 * bell, 0.0]))
        pos = D.arc_lerp(mic[:3, 3], idle_wpn[:3, 3], t, np.array([250.0, -90.0, 90.0]))
        return K.pointing(-d, pos)

    return J.jerry_clip(poses, weapon=weapon, overlap=0.20, spring=0.03, alive=0.25,
                        limb_speed=27.0, root_speed=26.5, compact=True,
                        about="Headliner: grounded walk-up, wall-thump squash, punchline arcs, V-arms closer, forward bow")


# -- the effect's byte patches ------------------------------------------------------------------------------------

def changes(blob: bytes) -> tuple[dict, list]:
    from fs7 import battlemodel as bm
    meshes = {at: {"hex": bm.Mesh([], [], m.pages).encode().hex(), "about": "Headliner: FF7's discs and rays off"}
              for at, n, m in K.effect_meshes("BUSHIN2")}
    code, wrap, frame = _code()
    assert CODE + len(code) <= CODE_END, hex(CODE + len(code))
    props = {WALL: (wall_mesh(), WALL_END), SPOT: (spot_mesh(), SPOT_END), STAR: (star_mesh(), STAR_END)}
    patches = []

    def patch(at, new, about, old=None):
        patches.append({"at": hex(at), "old": (blob[at:at + len(new)] if old is None else old).hex(),
                        "new": new.hex(), "about": about})

    patch(CODE, code, "Headliner: the hit wrapper (show order, closer) and the renderer (wall, spotlight, bursts)",
          bytes(len(code)))
    for at, (m, end) in props.items():
        raw = bytes.fromhex(m["hex"])
        assert at + len(raw) <= end, (hex(at), len(raw))
        patch(at, raw, m.get("about", "Headliner prop"), bytes(len(raw)))
    word = lambda w: struct.pack("<I", w)                                          # noqa: E731
    hi, lo = B.hi_lo(frame)
    patch(0x353C, struct.pack("<II", 0x3C040000 | hi, 0x24840000 | (lo & 0xFFFF)),
          "The per-frame thread: FF7's buffer swap, then the wall, the spotlight and the bursts")
    # THE fix (T407): 0x2a18 is `jal 0x800D4FA8` (event 0xA: the hit's hurt event), not a flash request. Domain
    # blanked it and nothing showed. It now goes through the wrapper, which queues the hurt events itself.
    patch(0x2A18, word(0x0C000000 | ((wrap >> 2) & 0x3FFFFFF)),
          "Each hit's hurt event through the Headliner wrapper (jokes in order, every foe's last at the closer)")
    # the clock: the punchlines from step 26, the closer at 132, the end at 168 (FF7: hits 74-162, 244; end 280)
    shows = list(JOKES) + [CLOSER]
    t2 = [s - 42 for s in shows]
    t1 = [s - 2 for s in t2]
    patch(T1, struct.pack("<15h", *t1), "Hits start (step - 42): the set's punchlines")
    patch(T2, struct.pack("<15h", *t2), "Hits show (step - 42): two steps after they start")
    patch(0x32FC, word(0x34020000 | (END - 5)), "FF7's clean-up step (265) before the new end")
    patch(0x3328, word(0x34030000 | END), "The effect ends at step 168 (FF7: 280): no dead air after the bow")
    # FF7's flash, sword light and sword sounds stay off (T355), keeping every callback's clock and pointer
    patch(0x1FF8, struct.pack("<II", 0x3C028016, 0x8C423C74), "No fullscreen white-outs (FF7's flash callback)")
    renders = {(3 << 26) | ((a >> 2) & 0x3FFFFFF) for a in (0x800D29D4, 0x800D4D90)}
    sound_call = (3 << 26) | ((0x8002DA7C >> 2) & 0x3FFFFFF)
    for at in range(0x94, 0x378C, 4):
        w = struct.unpack_from("<I", blob, at)[0]
        if w in renders:
            patch(at, blob[at + 4:at + 8] + word((7 << 21) | (2 << 11) | 33),
                  "No sword glow or sparks; the draw pointer and the delay slot kept")
        elif w == sound_call:
            patch(at, bytes(4), "No sword sounds: the set has its own (thump, click, laugh)")
    for at in (0x2264, 0x22CC):
        patch(at, bytes(4), "No animation freeze during FF7's two sword charges")
    for at in (0x215C, 0x2188, 0x290C, 0x291C, 0x292C, 0x2944, 0x2948, 0x2950):
        patch(at, bytes(4), "Jerry stays at the mic: no teleports between the foes")
    for at in (0x2E68, 0x2E98, 0x2EB4, 0x2ED0, 0x3744, 0x374C, 0x3754):
        patch(at, bytes(4), "The arena keeps its light: no colour cycling")
    patch(0x3758, bytes(4), "No stage fade to black")
    return meshes, patches


def _e4(x, y, z, t):
    """Camera opcode E4 00 (x, y, z, frames) as hex."""
    return "e400" + struct.pack("<hhh", x, y, z).hex() + "%02x" % t


# Camera 59 (this Snap!'s alone; jerry.toml points both of 0x86's cameras at it). Script 0 places the eye, script 1
# the point it looks at, both held by the waits for the whole set.
# The eye is in battle coordinates (the party at z = +1700, the foes at -1500 to -2000); script 1's F9 aims at the
# caster plus (y, z). From high behind the foes, over their heads: the foes in the lower half (their bursts and
# numbers), Jerry at the wall above them; battle 324's Guard Scorpion stays below his feet (tried in the engine:
# lower or nearer eyes put the Scorpion over him or the MPs under the battle menu). FOCUS (script 1's E4) only
# comes after its first wait, held past the end.
EYE = _e4(-600, -6400, -7000, 0x19)
FOCUS = _e4(0, -300, -3200, 1)
AIM = (0, -2400)                 # FF7: (-300, 0), on the caster


# The cut list (T407 follow-up, the coordinator: "cut between shots ... close on Jerry for the drop, a medium shot of
# Jerry delivering a joke with a cut to the foes as the burst lands, close on Jerry again for the closer and bow").
# Shots: the eye and the focus at the caster plus (x, y, z) (E4 after FF7's DC DF / DF: relative; for the eye +x is
# in front of him, seen in the engine; 1 frame: a cut). F9 would pan the focus across the floor instead of cutting.
SHOTS = {
    "close": ((1700, -650, -150), (0, -520, 0)),      # Jerry from the front, chest up, the wall behind him
    "medium": ((2700, -850, -500), (0, -450, 0)),     # Jerry delivering, full figure
    "foes": ((-2000, -2400, 500), (0, -560, -3600)),  # over his shoulder, high: the Scorpion fits, MPs read      # from the stage over the foes: their bursts and numbers
}
CUTS = [(0, "close"), (24, "foes"), (70, "medium"), (78, "foes"), (124, "close"), (CLOSER - 1, "foes"),
        (CLOSER + 11, "close")]   # (effect step, shot). T415: every punchline (JOKES) and the closer on a foe shot
FOE_LEAD, FOE_LINGER = 2, 8      # a foe shot starts this many steps before its first hit and holds this long after its last
CAM_LEAD = 45                    # camera frames (15 a second) from the camera script's start (the confirm) to step 0
WALL_LAG = 2                     # the renderer's frame count runs two steps behind the camera's cuts (seen frame by frame)
CAM_RATE = 1                     # camera frames per effect step


CAM_DELAY = 2                    # T415: a camera position the renderer writes shows two frames later; what it draws, at once


def _foe_shots(delay: int = 0) -> list[tuple[int, int]]:
    """The renderer frames the camera is on the foes (from CUTS); `delay` CAM_DELAY for what the renderer draws
    (the wall), so it follows the camera it writes."""
    ends = [step for step, _ in CUTS[1:]] + [END + 60]
    return [(step - WALL_LAG + delay, end - WALL_LAG + delay) for (step, shot), end in zip(CUTS, ends) if shot == "foes"]


def _scripts(zsign: int = 1) -> tuple[bytes, bytes]:
    """Camera 59's two scripts: the eye (script 0) and the focus (script 1), cut by cut. `zsign` -1 for the CAMDAT
    files whose camera scripts FF7 mirrors in z (CAMDAT1: every z of Omnislash's camera negated)."""
    w = lambda n: bytes([0xF5, n, 0xF4])                                            # noqa: E731
    # T415: the renderer places the camera for every shot after step 0 (_foe_camera: CUTS); a move from the script
    # would land after its write in the same frame and show one frame of another shot. The script only opens on the
    # close shot (the confirm until the effect starts) and holds it.
    (ex, ey, ez), (fx, fy, fz) = SHOTS["close"]
    eye = b"\xdc\xdf\xe4\x00" + struct.pack("<hhhB", ex, ey, ez * zsign, 1) + w(255) + w(255) + b"\xff"
    focus = b"\xdf\xe4\x00" + struct.pack("<hhhB", fx, fy, fz * zsign, 1) + w(255) + w(255) + b"\xff"
    return bytes(eye), bytes(focus)


def camera(disc=None) -> list[dict]:
    """Whole-script rewrites of camera 59 in each CAMDAT file (fixed length: the file's own bytes, padded with FF
    after the end); variants 1 and 2 point at variant 0's scripts."""
    from fs7 import config, lzss, snapcode
    from fs7.disc import Disc
    d = disc or Disc.open(config.base_bin(1))
    out = []
    names = snapcode.camera_files(d)
    first = lzss.decompress(d.read(names[0]))
    probe = bytes.fromhex("d80e00a00f54f2a00f")             # FF7's eye 4000 behind the target in z (CAMDAT0)
    for name in names:
        data = lzss.decompress(d.read(name))
        at0 = snapcode.script_at(data, 0, 59, 0)
        zsign = 1 if data.find(probe, at0, at0 + 128) >= 0 else -1
        eye, focus = _scripts(zsign)
        for script, new in ((0, eye), (1, focus)):
            at = snapcode.script_at(data, script, 59, 0)
            n = (snapcode.script_at(data, 1, 59, 0) - at) if script == 0 else \
                data.find(b"\x0a\xf5\x0a\xf4\xff", at) + 5 - at
            assert len(new) <= n, (name, script, len(new), n)
            out.append({"id": 59, "script": script, "variant": 0, "offset": 0, "file": name,
                        "old": data[at:at + n].hex(), "new": (new + b"\xff" * (n - len(new))).hex(),
                        "about": "Headliner: close on Jerry, medium per joke, cuts to the foes as the bursts land"})
            # FF7's variants 1 and 2 have their own, shorter scripts (the focus: 72 bytes): variant 0's for all
            out += [{"id": 59, "script": script, "variant": v, "alias": 0, "file": name} for v in (1, 2)]
    del first
    return out


def apply(path: Path) -> None:
    from fs7 import config
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    blob = d.read("MAGIC/BUSHIN2.BIN")
    data = json.loads(Path(path).read_text())
    meshes, data["code"] = changes(blob)
    data["meshes"] = {hex(k): v for k, v in meshes.items()}
    data["camera"] = camera(d)
    d.close()
    data["about"] = ("Headliner (T407): the wall, the stand and the spotlight drop in; every Omnislash hit a punchline "
                     "on its foe; the closer hits every foe with the laugh track; the bow")
    Path(path).write_text(json.dumps(data, separators=(",", ":")) + "\n")
