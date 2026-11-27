"""Comic sound cues and exaggerated animations for early green magic (T597).

Jerry opens the Reactor bombing mission with Cold 1 (MAGIC/BRIZAD.BIN, spell 30)
and Zap 1 (MAGIC/THUNDER.BIN, spell 33); Stink 1 (MAGIC/BIO.BIN, spell 39) joins
shortly after. Native BGM and native spell SFX stay intact:

* **Fart instrument (INSTR.DAT slot 126)**: a deterministic 544-byte (34-block,
  loop block 6) two-mass fleshy-valve PS-ADPCM sample at 7.2 kHz appended to
  SOUND/INSTR.ALL within `soundtrack.BANK_LIMIT` (0x7B7C0), below
  `snapsound.LAUGH_SLOT` (127).
* **Direct AKAO SFX overlay voice pair (0x36)**: the overlay stubs trigger
  SCUS `0x8002A510` / `0x8002A094` on voice pair 0x36 (SPU voices 22-23), so
  comedy cues play at full doubled volume simultaneously with FF7's native spell
  sounds on 0x30/0x32 and consume zero bytes of SOUND/EFFECT.ALL.
* **Cold 1 (`MAGIC/BRIZAD.BIN`)**: 2x oversized jagged glacier spike erupts from
  the floor, popping the target high into the air on a cartoon slide-whistle +
  doink arc once the camera arrives, slamming down with camera shake
  (`0x800FA666`), then freezing them Popsicle-blue through a rapid
  teeth-chattering shiver and frozen wet toot before dispatching the hit.
* **Zap 1 (`MAGIC/THUNDER.BIN`)**: violent camera shake, neon-yellow / charred-black
  cartoon X-ray electrocution strobe (`blend = 0x0F00`), violent convulsion and
  tritone joy-buzzer, then a dead-silent smoked-charcoal beat followed by a
  cartoon hop and involuntary two-stage wet shock-fart (`preee-PFFFRRRRRT... pip!`)
  right as the damage numbers pop.
* **Stink 1 (`MAGIC/BIO.BIN`)**: layers a reverberating wet cavern ripper over
  FF7's poison-bubble eruption.
"""

from __future__ import annotations

from functools import cache
import math
from pathlib import Path

import numpy as np

from . import battlecode as bc, config, soundtrack as st, spu
from .disc import Disc

OVERLAY = 0x801B0000
SHAKE = 0x800FA666
POSE_PHASE = 0x800D1602
POSE_STATE = 0x800D1610
POSE_FLAT, POSE_SPIN = 1, 2
ACTOR_DRAW = 0x801518F0
ACTOR_BLEND = 0x801518F8
ACTOR_FLAG = 0x80151909
ACTOR_POS = 0x80151A4C
ACTOR_STRIDE = 0xB9C

SFX_PREPARE = 0x8002A510
SFX_START = 0x8002A094
HIT_DISPATCH = 0x800D5774
BATTLE_SFX = 0x800D55F4

FART_SLOT = 126
FART_RATE = 2850.0
FART_BLOCKS = 34
# Match LAUGH_SLOT's one-shot SPU format (loop = start + 16, flags 0..0, 1).
FART_ADSR = bytes([0, 15, 15, 127, 16, 1, 3, 3])
FART_PITCH = [round(4096 * (FART_RATE / spu.SPU_RATE) * 2 ** (n / 12)) for n in range(12)]

TROMBONE = 33
TIMPANI = 45
FLUTE = 46
GLOCK = 50
REED = 86


def _one_pole_lp(x: np.ndarray, fc: float, fs: float) -> np.ndarray:
    a = math.exp(-2.0 * math.pi * fc / fs)
    y = np.zeros_like(x)
    prev = 0.0
    for i, v in enumerate(x):
        prev = (1.0 - a) * v + a * prev
        y[i] = prev
    return y


@cache
def fart_adpcm() -> bytes:
    """560-byte (35 PS-ADPCM blocks, one-shot) two-mass fleshy-valve fart with built-in pitch sag."""
    n_target = FART_BLOCKS * spu.PER_BLOCK
    oversamp = 15
    fs = FART_RATE * oversamp
    n_sim = n_target * oversamp
    dt = 1.0 / fs
    rng = np.random.default_rng(2026)

    slow = np.interp(np.linspace(0, 32, n_sim), np.arange(33), rng.uniform(-1.0, 1.0, 33))
    raw_drop = rng.standard_normal(n_sim)
    wet_noise = _one_pole_lp(raw_drop, 1250.0, fs) - _one_pole_lp(raw_drop, 260.0, fs)

    y1 = y2 = v1 = v2 = u_prev = lp1 = lp2 = 0.0
    rad = np.zeros(n_sim, dtype=np.float64)
    alpha = math.exp(-2.0 * math.pi * 1350.0 / fs)

    for i in range(n_sim):
        t = i / n_sim
        if t < 0.20:
            pitch_env = 1.55 - 1.5 * t
            p_sub = 1.15 * min(1.0, t / 0.03)
        elif t < 0.84:
            u_t = (t - 0.20) / 0.64
            pitch_env = 1.15 - 0.48 * u_t
            p_sub = 1.42 * (1.0 - 0.18 * u_t)
        else:
            u_t = (t - 0.84) / 0.16
            pitch_env = 0.67 - 0.15 * u_t
            p_sub = 1.15 * (1.0 - u_t) ** 1.4

        p_sub *= 1.0 + 0.18 * slow[i]
        f1 = 88.0 * pitch_env * (1.0 + 0.22 * slow[i])
        f2 = 128.0 * pitch_env * (1.0 - 0.19 * slow[i])
        w1 = 2.0 * math.pi * f1
        w2 = 2.0 * math.pi * f2

        area = max(0.0, 0.56 * y1 + 0.44 * y2 + 0.04)
        bernoulli = 1.90 * p_sub / (1.0 + 18.0 * area * area) if area > 0.0 else 0.0
        drive = p_sub - bernoulli

        v1 += (drive * w1 * w1 - 2.0 * 0.24 * w1 * v1 - w1 * w1 * y1) * dt
        v2 += (drive * w2 * w2 - 2.0 * 0.29 * w2 * v2 - w2 * w2 * y2) * dt
        y1 += v1 * dt
        y2 += v2 * dt
        if y1 < -0.18:
            y1, v1 = -0.18, -0.25 * v1
        if y2 < -0.18:
            y2, v2 = -0.18, -0.23 * v2

        wet_bubble = 0.55 * wet_noise[i] * math.exp(-12.0 * area) if area > 0.0 else 0.0
        u = (area ** 1.30) * p_sub * (1.0 + 0.10 * wet_noise[i] + wet_bubble)
        du = (u - u_prev) * fs * 0.0024 + 0.35 * u
        u_prev = u
        lp1 = (1.0 - alpha) * du + alpha * lp1
        lp2 = (1.0 - alpha) * lp1 + alpha * lp2
        rad[i] = lp2

    sig = rad.reshape(n_target, oversamp).mean(axis=1)
    sig -= np.mean(sig)
    sig = np.tanh(sig / (np.percentile(np.abs(sig), 96.0) + 1e-9) * 1.85)
    sig[-20:] *= np.linspace(1.0, 0.0, 20)
    sig /= np.max(np.abs(sig)) + 1e-9

    pcm16 = np.clip(sig * 32500, -32768, 32767).astype(np.int16)
    return spu.encode(pcm16, loop=None)


def install_bank(all_file: bytes, dat_file: bytes) -> tuple[bytes, bytes]:
    """Append `fart_adpcm()` into SOUND/INSTR.ALL and slot 126 of SOUND/INSTR.DAT (idempotent)."""
    sample = fart_adpcm()
    addr, raw = spu.bank(all_file)
    ins = spu.instruments(dat_file)
    existing = ins[FART_SLOT]
    data = bytearray(raw)
    dat = bytearray(dat_file)
    if existing is not None:
        off = existing.addr - addr
        if 0 <= off and existing.addr + len(sample) <= st.BANK_LIMIT and off <= len(raw):
            data = data[:off] + sample
            dat[FART_SLOT * 64 : (FART_SLOT + 1) * 64] = spu.Instrument(
                existing.addr, existing.addr + spu.BLOCK, FART_ADSR, FART_PITCH
            ).pack()
            return spu.pack_bank(addr, bytes(data)), bytes(dat)
        raise ValueError(f"INSTR.DAT slot {FART_SLOT} is already occupied")

    if addr + len(data) < st.BANK_AT:
        data += bytes(st.BANK_AT - (addr + len(data)))
    start = addr + len(data)
    data += sample
    if addr + len(data) > st.BANK_LIMIT:
        raise ValueError(
            f"spell gag sample exceeds SPU budget by {addr + len(data) - st.BANK_LIMIT} bytes"
        )
    dat[FART_SLOT * 64 : (FART_SLOT + 1) * 64] = spu.Instrument(
        start, start + spu.BLOCK, FART_ADSR, FART_PITCH
    ).pack()
    return spu.pack_bank(addr, bytes(data)), bytes(dat)


# -- AKAO SFX sequences (played on voice pair 0x36 via SCUS 0x8002A094) ------


def zap_buzz_ch0() -> bytes:
    """Harsh high-voltage joy-buzzer on FF7's buzzy reed (slot 86, octave +2 in voices.toml)."""
    return bytes([
        0xC3, 0xA1, REED, 0xA5, 5, 0xA3, 0x7F, 0xA8, 0x7F, 0xAD, 0x2A, 0xB2, 0x12,
        0xB4, 0x01, 0x02, 0x7F, 0xB8, 0x01, 0x02, 0x78,
        6 * 11 + 1,                    # F#3 buzz, 96 ticks
        0xA4, 0x18, 0x05, 6 * 11 + 3,  # jolt +5 semitones, 24 ticks
        0xA0,
    ])


def zap_buzz_ch1() -> bytes:
    """Tritone electric buzz counterpoint on trombone (slot 33, octave +1 in voices.toml)."""
    return bytes([
        0xC3, 0xA1, TROMBONE, 0xA5, 4, 0xA3, 0x7F, 0xA8, 0x7C, 0xAD, 0x28, 0xB2, 0x12,
        0xB4, 0x01, 0x02, 0x7F, 0xB8, 0x01, 0x02, 0x74,
        0 * 11 + 1,                    # C4 tritone against F#3, 96 ticks
        0xA4, 0x18, 0xFB, 0 * 11 + 3,  # sag -5 semitones, 24 ticks
        0xA0,
    ])


def zap_fart_akao() -> bytes:
    """Involuntary post-shock fart: full one-shot wet rip + awkward pause + high 'pip!'."""
    return bytes([
        0xC3, 0xA1, FART_SLOT, 0xA5, 6, 0xA8, 0x7F,
        0 * 11 + 1,                                     # full 0.34s one-shot wet rip (96 ticks)
        13 * 11 + 4,                                    # 12-tick awkward silence
        0xA8, 0x74, 9 * 11 + 8,                         # retriggered high squeaky 'pip!' (16 ticks)
        0xA0,
    ])


def cold_launch_ch0() -> bytes:
    """Cartoon upward slide-whistle + drop timed to the foe's airborne arc."""
    return bytes([
        0xC2, 0xA1, FLUTE, 0xA3, 0x7F, 0xA8, 0x7F, 0xAD, 0x28, 0xB2, 0x12,
        13 * 11 + 3,                                    # 24-tick lead-in while camera pans to foe
        0xCC, 0xA5, 5, 0xA4, 0x30, 0x0C, 7 * 11 + 2,    # G5 -> G6 upward 'WHOOOOP!' (48 ticks)
        0xCD, 0xA5, 6, 0xA4, 0x20, 0xF2, 7 * 11 + 7,    # G6 dropping -14 semitones (32 ticks)
        0xA0,
    ])


def cold_launch_ch1(doink_slot: int) -> bytes:
    """Comic Seinfeld doink on launch + timpani thud on slam."""
    return bytes([
        0xC3, 0xA3, 0x7F, 0xA8, 0x7F,
        13 * 11 + 3,                                    # 24-tick lead-in
        0xA1, doink_slot, 0xA5, 6, 0 * 11 + 3,          # launch doink (24 ticks)
        13 * 11 + 2,                                    # airborne (48 ticks)
        0xA1, TIMPANI, 0xA5, 5, 0 * 11 + 3,             # landing slam (24 ticks)
        0xA0,
    ])


def cold_chatter_akao() -> bytes:
    """Rapid teeth-chattering icicle rattle ending in an involuntary frozen wet toot."""
    return bytes([
        0xC3, 0xA1, GLOCK, 0xA5, 5, 0xA8, 0x7F, 0xAD, 0x28, 0xB2, 0x12,
        0 * 11 + 5, 6 * 11 + 5, 0 * 11 + 5, 6 * 11 + 5,
        0xA1, FART_SLOT, 0xB3, 0xA5, 6, 0xA8, 0x7F,
        4 * 11 + 1,                                     # tight frozen one-shot toot at E6 (96 ticks)
        0xA0,
    ])


def stink_fart_akao() -> bytes:
    """Shameless echoing wet cavern ripper for Stink 1 (Bio), with SPU reverb on."""
    return bytes([
        0xC2, 0xA1, FART_SLOT, 0xA5, 6, 0xA8, 0x7F,
        0 * 11 + 1,                                     # full wet rip at C6 (96 ticks)
        0xA5, 5, 9 * 11 + 1,                            # lower wet after-rip at A5 (96 ticks)
        0xA0,
    ])


# -- MIPS assembly helpers ---------------------------------------------------


def _la(reg: str, addr: int) -> list[tuple]:
    hi, lo = bc.hi_lo(addr)
    return [("lui", reg, hi), ("addiu", reg, reg, lo)]


def _play_once(flag_addr: int, ch0_addr: int, ch1_addr: int, skip: str) -> list[tuple]:
    return [
        *_la("t0", flag_addr),
        ("lw", "t1", (0, "t0")), ("nop",),
        ("bne", "t1", "zero", skip), ("ori", "t1", "zero", 1),
        ("sw", "t1", (0, "t0")),
        ("ori", "a0", "zero", 6), ("jal", SFX_PREPARE), ("ori", "a1", "zero", 1),
        ("ori", "a0", "zero", 0x40),
        *_la("a2", ch0_addr),
        *_la("a3", ch1_addr),
        ("jal", SFX_START), ("ori", "a1", "zero", 0x36),
        skip,
    ]


def _set_tint(off_reg: str, r: int, g: int, b: int, blend: int) -> list[tuple]:
    ins: list[tuple] = [
        *_la("t6", ACTOR_FLAG),
        ("addu", "t6", "t6", off_reg),
        ("lbu", "t7", (0, "t6")), ("nop",),
        ("ori", "t7", "t7", 8), ("sb", "t7", (0, "t6")),
    ]
    for i, c in enumerate((r, g, b)):
        if c == 0:
            ins.append(("sb", "zero", (3 + i, "t6")))
        else:
            ins += [("addiu", "t7", "zero", c), ("sb", "t7", (3 + i, "t6"))]
    ins += [
        *_la("t6", ACTOR_BLEND),
        ("addu", "t6", "t6", off_reg),
        ("addiu", "t7", "zero", blend),
        ("sh", "t7", (0, "t6")),
    ]
    return ins


def _clear_tint(off_reg: str) -> list[tuple]:
    return [
        *_la("t6", ACTOR_FLAG),
        ("addu", "t6", "t6", off_reg),
        ("lbu", "t7", (0, "t6")), ("nop",),
        ("andi", "t7", "t7", 0xF7), ("sb", "t7", (0, "t6")),
        *_la("t6", ACTOR_BLEND),
        ("addu", "t6", "t6", off_reg),
        ("sh", "zero", (0, "t6")),
    ]


def _pad4(b: bytes) -> bytes:
    return b + bytes((-len(b)) % 4)


def _check_site(blob: bytearray, at: int, old: bytes, new: bytes, what: str) -> None:
    have = bytes(blob[at : at + len(old)])
    if have not in (old, new):
        raise ValueError(f"{what} at {at:#x}: expected {old.hex()}, found {have.hex()}")
    blob[at : at + len(new)] = new


# -- MAGIC/BRIZAD.BIN (Cold 1, spell 30) -------------------------------------

BRIZAD_ORIG_LEN = 0x1014
BRIZAD_ALLOC = 0x1800


def patch_brizad(raw: bytes, doink_slot: int = TIMPANI) -> bytes:
    """Oversized glacier spike, high upward launch on camera, slam shake, and Popsicle-blue shiver."""
    if len(raw) < BRIZAD_ORIG_LEN:
        raise ValueError(f"MAGIC/BRIZAD.BIN truncated ({len(raw)} bytes)")
    blob = bytearray(raw[:BRIZAD_ORIG_LEN])

    ch0 = _pad4(cold_launch_ch0())
    ch1 = _pad4(cold_launch_ch1(doink_slot))
    chatter = _pad4(cold_chatter_akao())
    flags_off = BRIZAD_ORIG_LEN
    ch0_off = flags_off + 8
    ch1_off = ch0_off + len(ch0)
    chat_off = ch1_off + len(ch1)
    stub_off = chat_off + len(chatter)

    flag0 = OVERLAY + flags_off
    flag1 = OVERLAY + flags_off + 4
    stub_addr = OVERLAY + stub_off

    # cold_tick(a0 = thread s1):
    #   t=0..3: camera pans to foe while giant glacier spike begins erupting
    #   t=4..13: foe pops -400 units high into the air in full close-up (`u = t - 4`, `dy = -16*u*(10-u)`)
    #   t=14: slams back to floor with 380 camera shake + teeth-chattering & frozen wet fart!
    #   t=14..25: Popsicle-blue tint + violent +-110 horizontal shiver; t=22 dispatches damage so
    #             30-HP Reactor guards finish the whole gag before dissolving!
    src: list = [
        ("addiu", "sp", "sp", -32),
        ("sw", "ra", (24, "sp")), ("sw", "s0", (20, "sp")),
        ("sw", "s1", (16, "sp")), ("sw", "s2", (12, "sp")),
        ("addu", "s0", "a0", "zero"),
        ("lhu", "s1", (2, "s0")), ("lh", "a0", (4, "s0")), ("nop",),
        ("addiu", "t0", "zero", ACTOR_STRIDE),
        ("mult", "a0", "t0"), ("mflo", "s2"), ("nop",),
        *_la("t8", ACTOR_POS), ("addu", "t8", "t8", "s2"),

        ("bne", "s1", "zero", "after_t0"), ("nop",),
        ("lh", "t0", (0, "t8")), ("lh", "t1", (2, "t8")), ("nop",),
        ("sh", "t0", (8, "s0")), ("sh", "t1", (10, "s0")),
        *_play_once(flag0, OVERLAY + ch0_off, OVERLAY + ch1_off, "after_t0"),

        ("sltiu", "t0", "s1", 2),
        ("bne", "t0", "zero", "step_out"), ("nop",),

        ("sltiu", "t0", "s1", 14),
        ("beq", "t0", "zero", "check_slam"), ("addiu", "t4", "s1", -2),
        # Spin foe head-over-heels (POSE_SPIN = 2) as the 2x glacier spike erupts underneath!
        ("lh", "t0", (4, "s0")), ("nop",),
        ("sltiu", "t1", "t0", 10), ("beq", "t1", "zero", "spin_shake"), ("sll", "t0", "t0", 4),
        *_la("t1", POSE_STATE), ("addu", "t1", "t1", "t0"),
        ("ori", "t2", "zero", POSE_SPIN), ("sb", "t2", (0, "t1")),
        ("ori", "t2", "zero", 8), ("sb", "t2", (1, "t1")),
        ("sh", "zero", (0xA, "t1")), ("sh", "zero", (0xC, "t1")),
        ("addiu", "t2", "zero", -220), ("sh", "t2", (6, "t1")),
        ("addiu", "t2", "zero", -1), ("sh", "t2", (8, "t1")),
        ("sll", "t2", "t4", 1), *_la("t3", POSE_PHASE), ("sh", "t2", (0, "t3")),
        "spin_shake",
        ("andi", "t0", "s1", 1), ("beq", "t0", "zero", "shake_zero_up"), ("nop",),
        *_la("t2", SHAKE), ("addiu", "t3", "zero", 240), ("sh", "t3", (0, "t2")),
        ("beq", "zero", "zero", "step_out"), ("nop",),
        "shake_zero_up",
        *_la("t2", SHAKE), ("sh", "zero", (0, "t2")),
        ("beq", "zero", "zero", "step_out"), ("nop",),

        "check_slam",
        ("addiu", "t0", "zero", 14),
        ("bne", "s1", "t0", "check_hit"), ("nop",),
        # Pancake-squash flat on landing (POSE_FLAT = 1, 44 frames -> squash + rubber bounce-up)!
        ("lh", "t0", (4, "s0")), ("nop",),
        ("sltiu", "t1", "t0", 10), ("beq", "t1", "zero", "slam_sfx"), ("sll", "t0", "t0", 4),
        *_la("t1", POSE_STATE), ("addu", "t1", "t1", "t0"),
        ("ori", "t2", "zero", POSE_FLAT), ("sb", "t2", (0, "t1")),
        ("ori", "t2", "zero", 44), ("sb", "t2", (1, "t1")), ("sh", "zero", (2, "t1")),
        "slam_sfx",
        *_la("t2", SHAKE), ("addiu", "t3", "zero", 380), ("sh", "t3", (0, "t2")),
        *_play_once(flag1, OVERLAY + chat_off, OVERLAY + chat_off, "shiver_body"),
        ("beq", "zero", "zero", "shiver_body"), ("nop",),

        "check_hit",
        ("addiu", "t0", "zero", 22),
        ("bne", "s1", "t0", "check_shiver"), ("nop",),
        ("lh", "a0", (4, "s0")), ("nop",),
        ("jal", HIT_DISPATCH), ("nop",),

        "check_shiver",
        ("sltiu", "t0", "s1", 26),
        ("beq", "t0", "zero", "finish"), ("nop",),
        "shiver_body",
        *_la("t8", ACTOR_POS), ("addu", "t8", "t8", "s2"),
        ("lh", "t0", (8, "s0")), ("lh", "t1", (10, "s0")), ("nop",),
        ("sh", "t1", (2, "t8")),
        ("andi", "t1", "s1", 1),
        ("beq", "t1", "zero", "shiver_left"), ("addiu", "t2", "zero", 110),
        ("beq", "zero", "zero", "shiver_store"), ("addu", "t0", "t0", "t2"),
        "shiver_left",
        ("subu", "t0", "t0", "t2"),
        "shiver_store",
        ("sh", "t0", (0, "t8")),
        *_set_tint("s2", 30, 190, 255, 0xD00),
        ("sltiu", "t0", "s1", 19),
        ("beq", "t0", "zero", "shake_off_mid"), ("andi", "t1", "s1", 1),
        ("beq", "t1", "zero", "shake_off_mid"), ("nop",),
        *_la("t2", SHAKE), ("addiu", "t3", "zero", -260), ("sh", "t3", (0, "t2")),
        ("beq", "zero", "zero", "step_out"), ("nop",),
        "shake_off_mid",
        *_la("t2", SHAKE), ("sh", "zero", (0, "t2")),
        ("beq", "zero", "zero", "step_out"), ("nop",),

        "finish",
        ("lh", "t0", (8, "s0")), ("lh", "t1", (10, "s0")), ("nop",),
        ("sh", "t0", (0, "t8")), ("sh", "t1", (2, "t8")),
        *_clear_tint("s2"),
        *_la("t2", SHAKE), ("sh", "zero", (0, "t2")),
        *_la("t0", flag0), ("sw", "zero", (0, "t0")), ("sw", "zero", (4, "t0")),
        ("addiu", "t0", "zero", -1), ("sh", "t0", (0, "s0")),

        "step_out",
        ("addiu", "v0", "s1", 1), ("sh", "v0", (2, "s0")),
        ("lw", "ra", (24, "sp")), ("lw", "s0", (20, "sp")),
        ("lw", "s1", (16, "sp")), ("lw", "s2", (12, "sp")),
        ("jr", "ra"), ("addiu", "sp", "sp", 32),
    ]
    code = bc.assemble(src, stub_addr)
    payload = bytes(8) + ch0 + ch1 + chatter + code
    buf_off = (BRIZAD_ORIG_LEN + len(payload) + 15) & ~15
    if buf_off > BRIZAD_ALLOC:
        raise ValueError(f"BRIZAD gag exceeds 3-sector allocation ({buf_off:#x} > {BRIZAD_ALLOC:#x})")

    _check_site(blob, 0x0058, bytes.fromhex("031b0200"), bc.assemble([("sra", "v1", "v0", 11)], OVERLAY + 0x0058), "BRIZAD scale")
    _check_site(blob, 0x0164, bytes.fromhex("0f004228"), bc.assemble([("slti", "v0", "v0", 25)], OVERLAY + 0x0164), "BRIZAD life")
    _check_site(blob, 0x0244, bytes.fromhex("dd55030c"), bytes(4), "BRIZAD hit")
    _check_site(blob, 0x025C, bytes.fromhex("000022a6"), bytes(4), "BRIZAD end")
    hook = bc.assemble([("addu", "a0", "s1", "zero"), ("jal", stub_addr), ("nop",), ("nop",)], OVERLAY + 0x0260)
    _check_site(blob, 0x0260, bytes.fromhex("020022960000000001004224020022a6"), hook, "BRIZAD hook")
    if len(raw) == BRIZAD_ORIG_LEN:
        _check_site(blob, 0x033C, bytes.fromhex("14106324"), bc.assemble([("addiu", "v1", "v1", buf_off)], OVERLAY + 0x033C), "BRIZAD prim")
    else:
        blob[0x033C : 0x0340] = bc.assemble([("addiu", "v1", "v1", buf_off)], OVERLAY + 0x033C)

    return bytes(blob) + payload + bytes(buf_off - BRIZAD_ORIG_LEN - len(payload))


# -- MAGIC/THUNDER.BIN (Zap 1, spell 33) -------------------------------------

THUNDER_ORIG_LEN = 0x10E74
THUNDER_ALLOC = 0x11800


def patch_thunder(raw: bytes) -> bytes:
    """Violent X-ray yellow/black strobe + joy-buzzer, silent smoked beat, then fart-hop + damage."""
    if len(raw) < THUNDER_ORIG_LEN:
        raise ValueError(f"MAGIC/THUNDER.BIN truncated ({len(raw)} bytes)")
    blob = bytearray(raw[:THUNDER_ORIG_LEN])

    buzz0 = _pad4(zap_buzz_ch0())
    buzz1 = _pad4(zap_buzz_ch1())
    fart = _pad4(zap_fart_akao())
    flags_off = THUNDER_ORIG_LEN
    b0_off = flags_off + 4
    b1_off = b0_off + len(buzz0)
    fart_off = b1_off + len(buzz1)
    gate_off = fart_off + len(fart)
    gate_addr = OVERLAY + gate_off

    gate_src: list = [
        ("lhu", "v0", (2, "s2")), ("nop",),
        ("sltiu", "v0", "v0", 16),
        ("beq", "v0", "zero", "skip_sparks"), ("lui", "a0", 0x801B),
        ("j", OVERLAY + 0x0470), ("addiu", "a0", "a0", 0x023C),
        "skip_sparks",
        ("j", OVERLAY + 0x0564), ("nop",),
    ]
    gate_code = bc.assemble(gate_src, gate_addr)
    stub_off = gate_off + len(gate_code)
    stub_addr = OVERLAY + stub_off

    # zap_tick(a0 = thread s2):
    #   t=0..15: 2-tick neon-yellow (255,255,60) / charred-black (8,8,18) strobe at GTE-valid blend 0x0F00,
    #            violent +-150 x convulsion, -110 y jolt, +-380 camera shake, and loud tritone joy-buzzer!
    #   t=16..17: dead-silent smoked-charcoal pause on the floor
    #   t=18: loud doubled wet shock-fart + -140 upward fart-hop + HIT_DISPATCH (damage pops on the fart!)
    #   t=19..27: landing + embarrassed +-30 shudder; t=28: clean restore & retire
    src: list = [
        ("addiu", "sp", "sp", -32),
        ("sw", "ra", (24, "sp")), ("sw", "s0", (20, "sp")),
        ("sw", "s1", (16, "sp")), ("sw", "s2", (12, "sp")), ("sw", "s3", (8, "sp")),
        ("addu", "s0", "a0", "zero"),
        ("lhu", "s1", (2, "s0")), ("lh", "a0", (0x14, "s0")),
        ("addiu", "t0", "zero", ACTOR_STRIDE),
        ("mult", "a0", "t0"), ("lui", "s2", 0x8015),
        ("mflo", "t0"), *_la("s3", OVERLAY + flags_off),
        ("addu", "s2", "s2", "t0"),

        ("bne", "s1", "zero", "after_t0"), ("nop",),
        ("lh", "t0", (0x1A4C, "s2")), ("lh", "t1", (0x1A4E, "s2")), ("nop",),
        ("sh", "t0", (0x16, "s0")), ("sh", "t1", (0x18, "s0")),
        ("lhu", "t2", (0, "s3")), *_la("a2", OVERLAY + b0_off),
        ("bne", "t2", "zero", "after_t0"), ("ori", "t2", "zero", 1),
        ("sh", "t2", (0, "s3")), ("jal", "play_pair"), ("addiu", "a3", "a2", len(buzz0)),

        "after_t0",
        ("sltiu", "t0", "s1", 16),
        ("beq", "t0", "zero", "post_shock"), ("srl", "t1", "s1", 1),
        ("lh", "t0", (0x16, "s0")), ("lh", "t2", (0x18, "s0")), ("addiu", "a3", "zero", 0x0F00),
        ("addiu", "t2", "t2", -110), ("sh", "t2", (0x1A4E, "s2")),
        ("andi", "t3", "s1", 1),
        ("beq", "t3", "zero", "jolt_left"), ("addiu", "t5", "zero", 380),
        ("beq", "zero", "zero", "pick_xray"), ("addiu", "t0", "t0", 150),
        "jolt_left",
        ("addiu", "t0", "t0", -150), ("addiu", "t5", "zero", -340),
        "pick_xray",
        ("sh", "t0", (0x1A4C, "s2")),
        ("andi", "t1", "t1", 1),
        ("beq", "t1", "zero", "zap_yellow"), ("addiu", "a0", "zero", 8),
        ("addiu", "a1", "zero", 8), ("addiu", "a2", "zero", 18),
        ("beq", "zero", "zero", "apply_fx"), ("nop",),

        "zap_yellow",
        ("addiu", "a0", "zero", 255), ("addiu", "a1", "zero", 255),
        ("addiu", "a2", "zero", 60),
        ("beq", "zero", "zero", "apply_fx"), ("nop",),

        "post_shock",
        ("sltiu", "t0", "s1", 28),
        ("beq", "t0", "zero", "finish"), ("addu", "t5", "zero", "zero"),
        ("lh", "t0", (0x16, "s0")), ("lh", "t1", (0x18, "s0")), ("addiu", "t2", "zero", 18),
        ("bne", "s1", "t2", "check_hop"), ("nop",),
        ("lh", "a0", (0x14, "s0")), ("nop",),
        # Deflate/pancake-squash like a popped whoopee cushion (POSE_FLAT = 1, 42 frames) right on the fart!
        ("sltiu", "t3", "a0", 10), ("beq", "t3", "zero", "zap_hit"), ("sll", "t3", "a0", 4),
        *_la("t4", POSE_STATE), ("addu", "t4", "t4", "t3"),
        ("ori", "t6", "zero", POSE_FLAT), ("sb", "t6", (0, "t4")),
        ("ori", "t6", "zero", 42), ("sb", "t6", (1, "t4")), ("sh", "zero", (2, "t4")),
        "zap_hit",
        ("jal", HIT_DISPATCH), ("nop",),
        ("lhu", "t2", (2, "s3")), *_la("a2", OVERLAY + fart_off),
        ("bne", "t2", "zero", "fart_shake"), ("ori", "t2", "zero", 1),
        ("sh", "t2", (2, "s3")), ("jal", "play_pair"), ("addu", "a3", "a2", "zero"),
        "fart_shake",
        ("addiu", "t5", "zero", 240),
        ("beq", "zero", "zero", "smoke_fx"), ("nop",),

        "check_hop",
        ("addiu", "t2", "zero", 19),
        ("bne", "s1", "t2", "check_hop2"), ("nop",),
        ("addiu", "t1", "t1", -95), ("beq", "zero", "zero", "store_xy"), ("nop",),
        "check_hop2",
        ("addiu", "t2", "zero", 20),
        ("bne", "s1", "t2", "check_shudder"), ("nop",),
        ("addiu", "t1", "t1", -40), ("beq", "zero", "zero", "store_xy"), ("nop",),

        "check_shudder",
        ("sltiu", "t2", "s1", 21), ("bne", "t2", "zero", "store_xy"), ("nop",),
        ("sltiu", "t2", "s1", 26), ("beq", "t2", "zero", "store_xy"), ("andi", "t3", "s1", 1),
        ("beq", "t3", "zero", "shud_l"), ("addiu", "t4", "zero", 32),
        ("beq", "zero", "zero", "store_xy"), ("addu", "t0", "t0", "t4"),
        "shud_l",
        ("subu", "t0", "t0", "t4"),
        "store_xy",
        ("sh", "t0", (0x1A4C, "s2")), ("sh", "t1", (0x1A4E, "s2")),
        "smoke_fx",
        ("addiu", "a0", "zero", 28), ("addiu", "a1", "zero", 26),
        ("addiu", "a2", "zero", 26), ("addiu", "a3", "zero", 0x980),

        "apply_fx",
        ("lbu", "t7", (0x1909, "s2")), ("sh", "a3", (0x18F8, "s2")),
        ("ori", "t7", "t7", 8), ("sb", "t7", (0x1909, "s2")),
        ("sb", "a0", (0x190C, "s2")), ("sb", "a1", (0x190D, "s2")), ("sb", "a2", (0x190E, "s2")),
        ("lui", "t2", 0x8010), ("beq", "zero", "zero", "step_out"), ("sh", "t5", (-0x599A, "t2")),

        "finish",
        ("lh", "t0", (0x16, "s0")), ("lh", "t1", (0x18, "s0")), ("lbu", "t7", (0x1909, "s2")),
        ("sh", "t0", (0x1A4C, "s2")), ("sh", "t1", (0x1A4E, "s2")),
        ("andi", "t7", "t7", 0xF7), ("sb", "t7", (0x1909, "s2")), ("sh", "zero", (0x18F8, "s2")),
        ("lui", "t2", 0x8010), ("sh", "zero", (-0x599A, "t2")), ("sw", "zero", (0, "s3")),
        ("addiu", "t0", "zero", -1), ("sh", "t0", (0, "s0")),

        "step_out",
        ("addiu", "v0", "s1", 1), ("sh", "v0", (2, "s0")),
        ("lw", "ra", (24, "sp")), ("lw", "s0", (20, "sp")),
        ("lw", "s1", (16, "sp")), ("lw", "s2", (12, "sp")), ("lw", "s3", (8, "sp")),
        ("jr", "ra"), ("addiu", "sp", "sp", 32),

        "play_pair",
        ("addiu", "sp", "sp", -16), ("sw", "ra", (0, "sp")),
        ("sw", "a2", (4, "sp")), ("sw", "a3", (8, "sp")),
        ("ori", "a0", "zero", 6), ("jal", SFX_PREPARE), ("ori", "a1", "zero", 1),
        ("lw", "a2", (4, "sp")), ("lw", "a3", (8, "sp")), ("ori", "a0", "zero", 0x40),
        ("jal", SFX_START), ("ori", "a1", "zero", 0x36),
        ("lw", "ra", (0, "sp")), ("addiu", "sp", "sp", 16), ("jr", "ra"), ("nop",),
    ]
    code = bc.assemble(src, stub_addr)
    payload = bytes(4) + buzz0 + buzz1 + fart + gate_code + code
    end_off = THUNDER_ORIG_LEN + len(payload)
    if end_off > THUNDER_ALLOC:
        raise ValueError(
            f"THUNDER gag exceeds 35-sector allocation ({end_off:#x} > {THUNDER_ALLOC:#x})"
        )

    # Defer native tick-0 hit dispatch to tick 18 (the fart-hop!), gate sparks at tick 16, and hook 0x0564
    _check_site(blob, 0x03E4, bytes.fromhex("dd55030c"), bytes(4), "THUNDER hit")
    gate_jump = bc.assemble([("j", gate_addr), ("nop",)], OVERLAY + 0x0468)
    _check_site(blob, 0x0468, bytes.fromhex("1b80043c3c028424"), gate_jump, "THUNDER spark gate")
    hook = bc.assemble(
        [
            ("addu", "a0", "s2", "zero"),
            ("jal", stub_addr), ("nop",),
            ("j", OVERLAY + 0x0588), ("nop",),
            ("nop",), ("nop",), ("nop",), ("nop",),
        ],
        OVERLAY + 0x0564,
    )
    _check_site(
        blob,
        0x0564,
        bytes.fromhex("020042961000033401004224020042a6001402000314020002004314ffff0224000042a6"),
        hook,
        "THUNDER hook",
    )
    if len(raw) == THUNDER_ORIG_LEN:
        _check_site(blob, 0x068C, bytes.fromhex("780e6324"), bc.assemble([("addiu", "v1", "v1", 0x1300)], OVERLAY + 0x068C), "THUNDER prim")
    else:
        blob[0x068C : 0x0690] = bc.assemble([("addiu", "v1", "v1", 0x1300)], OVERLAY + 0x068C)

    return bytes(blob) + payload


# -- MAGIC/BIO.BIN (Stink 1, spell 39) ---------------------------------------

BIO_ORIG_LEN = 0x7888
BIO_ALLOC = 0x8000


def patch_bio(raw: bytes) -> bytes:
    """Layer a reverberating wet cavern ripper onto Stink 1's poison bubbles."""
    if len(raw) < BIO_ORIG_LEN:
        raise ValueError(f"MAGIC/BIO.BIN truncated ({len(raw)} bytes)")
    blob = bytearray(raw[:BIO_ORIG_LEN])

    fart = _pad4(stink_fart_akao())
    fart_off = BIO_ORIG_LEN
    stub_off = fart_off + len(fart)
    stub_addr = OVERLAY + stub_off

    src: list = [
        ("addiu", "sp", "sp", -24), ("sw", "ra", (16, "sp")),
        ("jal", BATTLE_SFX), ("nop",),
        ("ori", "a0", "zero", 6), ("jal", SFX_PREPARE), ("ori", "a1", "zero", 1),
        ("ori", "a0", "zero", 0x40),
        *_la("a2", OVERLAY + fart_off),
        *_la("a3", OVERLAY + fart_off),
        ("jal", SFX_START), ("ori", "a1", "zero", 0x36),
        ("lw", "ra", (16, "sp")), ("addiu", "sp", "sp", 24), ("jr", "ra"), ("nop",),
    ]
    code = bc.assemble(src, stub_addr)
    payload = fart + code
    buf_off = (BIO_ORIG_LEN + len(payload) + 15) & ~15
    if buf_off > BIO_ALLOC or buf_off >= 0x8000:
        raise ValueError(f"BIO gag exceeds 16-sector allocation ({buf_off:#x})")

    _check_site(blob, 0x06A8, bytes.fromhex("7d55030c"), bc.assemble([("jal", stub_addr)], OVERLAY + 0x06A8), "BIO sfx")
    if len(raw) == BIO_ORIG_LEN:
        _check_site(blob, 0x0600, bytes.fromhex("88786324"), bc.assemble([("addiu", "v1", "v1", buf_off)], OVERLAY + 0x0600), "BIO prim")
    else:
        blob[0x0600 : 0x0604] = bc.assemble([("addiu", "v1", "v1", buf_off)], OVERLAY + 0x0600)

    return bytes(blob) + payload + bytes(buf_off - BIO_ORIG_LEN - len(payload))


def apply(disc, mod: Path, log=print, base: Disc | None = None) -> list[str]:
    """Install the spell-gag sample in SOUND/INSTR.* and patch Cold 1, Zap 1, and Stink 1."""
    own = base is None and config.base_bin(1).exists()
    src_disc = Disc.open(config.base_bin(1)) if own else (base or disc)
    try:
        all_old = disc.read("SOUND/INSTR.ALL")
        dat_old = disc.read("SOUND/INSTR.DAT")
        all_new, dat_new = install_bank(all_old, dat_old)
        if all_new != all_old:
            disc.replace("SOUND/INSTR.ALL", all_new, "spell gag sample")
        if dat_new != dat_old:
            disc.replace("SOUND/INSTR.DAT", dat_new, f"spell gag instrument {FART_SLOT}")

        doink_slot = TIMPANI
        if (mod / "music").exists():
            slots = st.default_slots()
            doink_slot = slots.get("doink", TIMPANI)

        edits = (
            ("MAGIC/BRIZAD.BIN", patch_brizad(src_disc.read("MAGIC/BRIZAD.BIN"), doink_slot), "Cold 1 gag"),
            ("MAGIC/THUNDER.BIN", patch_thunder(src_disc.read("MAGIC/THUNDER.BIN")), "Zap 1 gag"),
            ("MAGIC/BIO.BIN", patch_bio(src_disc.read("MAGIC/BIO.BIN")), "Stink 1 gag"),
        )
        for path, new, note in edits:
            if disc.read(path) != new:
                disc.replace(path, new, note)
    finally:
        if own:
            src_disc.close()
    msg = f"spell gags: Cold 1, Zap 1, Stink 1; fart instrument {FART_SLOT} ({len(fart_adpcm())} B)"
    log(msg)
    return [msg]
