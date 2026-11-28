"""The Seinfeld soundtrack in the game (T028; docs/MUSIC.md "In-game import").

Three pieces, all built from the player's own disc at build time:

* **Samples.** The slap bass (thumb, pop, dead note), the kit (snap, mouth
  pops, lip kick, tongue click), the mouth voice and four small synth
  waveforms are rendered with `music.py`'s synth, encoded as PS-ADPCM and
  appended to SOUND/INSTR.ALL at SPU 0x77100, in RAM nothing else uses
  (the reverb work area starts at 0x7B7C0 for every song). INSTR.DAT slots
  93 and up describe them.
* **Cues.** `compile()` turns a `mod/music/*.score` into an AKAO sequence:
  one channel per voice (chords and overlapping kit hits get extra
  channels), lengths in FF7's 48 ticks per quarter, per-note dynamics as
  expression changes, the score's loop bar as a jump target.
* **Placement.** `apply()` swaps FF7's own songs for the cues wherever they
  are stored (REPLACES) and re-voices the tracks in `mod/music/revoice.toml`
  in place (instrument swaps only, so every copy keeps its size).
"""

from __future__ import annotations

import itertools
import math
import struct
import tomllib
from dataclasses import dataclass, replace as copy_op
from functools import cache
from pathlib import Path

import numpy as np

from . import akao, music, showaudio, spu
from .akao import Block, Op, Song

BANK_AT = 0x77100               # first new sample (SPU address)
BANK_LIMIT = 0x7B7C0            # STUDIO_B (mode 3) reverb work area: never touch (T658 clamps modes 4..8 -> 3)
INSTR_END = 0x76FA0             # end of FF7's own samples
FIRST_SLOT = 93                 # INSTR.DAT slots 0-92 are FF7's

# SPU reverb work-area clamp in SCUS_941.63/.64/.65 (T658):
# AKAO_set_reverb (0x80029AF0, sole caller 0x8002DBE8) passes AKAO header +8 directly to
# SpuSetReverbModeParam (0x80037E1C) with SPU_REV_MODE_CLEAR_WA (0x100). FF7's 11 reverb=4 songs
# (Anxious Heart in Sector 7 Slums, Aerith's Theme, World Map Main Theme, Cosmo Canyon, etc.) select
# SPU_REV_MODE_STUDIO_C (mBASE = 0x79020), which zeroes and writes reverb PCM across 0x79020..0x7FFFF,
# permanently overwriting 10 KB of custom Seinfeld samples, laugh track, and spell SFX (0x77100..0x7B7AF).
# Rewriting 0x80029B18..0x80029B60 (18 words in place, exact size, zero cave) clamps modes 4..8
# (all Sony modes with mBASE < 0x7B7C0) to mode 3 (STUDIO_B, mBASE = 0x7B7C0) while keeping modes 0..3 and 9.
REVERB_CLAMP_ADDR = 0x80029B18
REVERB_CLAMP_FF7 = bytes.fromhex(
    "0a80023c" "68c5428c" "00000000" "0e005010" "00000000" "0a80013c"
    "40a130ac" "10df000c" "21200000" "21202002" "00010236" "0a80013c"
    "68c522ac" "01000234" "87df000c" "000082ac" "10df000c" "01000434"
)
_SPU_SET_REVERB = 0x80037C40
_SPU_SET_REVERB_PARAM = 0x80037E1C
C6 = 1046.502
PPQN = akao.PPQN
STAMP = bytes.fromhex("261106120000")   # "BCD date" of our sequences

# Cues that replace FF7 songs (song id kept), and new ones (fresh ids) for the
# field-script hooks (fs7.fieldmusic). Song 96 (the Prelude, over the opening credits and the
# logo) stays FF7's since T317: the show's theme is a rare treat (the opening movie, plus the few
# callbacks in mod/music/theme_uses.toml), and the title screen and the NEW GAME menu are FF7's
# again (tests/test_theme_uses.py).
REPLACES = {"fanfare": 47, "nap": 58, "game-over": 59, "end-credits": 99}
NEW_IDS = {"answering-machine": 100, "sting-big": 101, "sting-deflate": 102, "sting-kramer": 103,
           "sting-newman": 104, "sting-scene": 105, "sting-sneaky": 106, "sting-walkdown": 107,
           # Parts of the opening field's song 2; the IDs also let the studio audition them.
           "opening-theme": 108, "opening-train": 110,
           # the ending's callback (mod/movies/ENDING2E.toml, T353)
           "ending-theme": 111, "reactor-blast": 112,
           "susan": 113,  # the altar movie cue, also available in the studio riff tester
           # T596's mashups (FF7's tunes on the show's band, the show's riffs on FF7's band): candidates,
           # not placed yet; the IDs let the studio and `fs7 music ingame` audition them
           "mash-prelude": 114, "mash-battle": 115, "mash-angel": 116, "mash-fanfare": 117,
           "mash-orchestra": 118, "mash-walkdown": 119}
# Where a replaced song lives outside the field maps; None = the whole file.
# The staff roll is song 99. Song 97, stored next to it, is ENDING2E's own score
# (the ending starts it at the movie's frame ~617 and it runs to the movie's end):
# it stays FF7's (T137).
FILES = {47: [("ENEMY6/FAN2.SND", None)],
         59: [("ENEMY6/OVER2.SND", None), ("MOVIE/OVER2.SND", None)],
         99: [("MOVIE/STAFF.BIN", 0x65B98), ("MOVIE/STAFF2.BIN", 0x42748)]}
FIELD_SONGS = {47, 58, 59}      # also replaced in every field map that carries them


class ImportError_(ValueError):
    pass


# -- samples ------------------------------------------------------------------
@dataclass
class Sample:
    name: str
    pcm: np.ndarray             # float, peak 1.0, at `rate`
    rate: float
    base: float                 # Hz of the fundamental at `rate` (C6 for unpitched: key 72 plays it as recorded)
    loop: int | None            # sample index the loop starts at (multiple of 28), None = one-shot
    adsr: bytes                 # FF7 order: attack, decay, sustain level, sustain rate, release, modes
    gain: float = 1.0
    group: str = ""             # slap tracks pick a sample per note within a group
    lowest: int | None = None   # lowest MIDI note this sample plays in its group
    pitched: bool = True


@cache
def samples() -> tuple[Sample, ...]:
    """The instruments cut from the show's recordings (fs7.showaudio, mod/music/samples.toml)."""
    from . import config
    return tuple(Sample(r.name, r.pcm, r.rate, r.base, r.loop, bytes(r.cut.adsr), r.cut.gain, r.cut.group,
                        showaudio.midi(r.cut.lowest) if r.cut.lowest else None, r.cut.note is not None)
                 for r in showaudio.recorded(config.MOD, config.WORK))


def encoded(s: Sample) -> bytes:
    pcm = np.clip(s.pcm * 0.9 * s.gain * 32767, -32768, 32767).astype(np.int16)
    return spu.encode(pcm, None if s.loop is None else s.loop // spu.PER_BLOCK)


def pitch_table(s: Sample, transpose: float = 0) -> list[int]:
    """SPU pitch for C..B of AKAO octave 6 (= MIDI 84-95, so AKAO octave = MIDI // 12 - 1),
    `transpose` semitones up."""
    return [round(4096 * (s.rate / spu.SPU_RATE) * C6 * 2 ** ((n + transpose) / 12) / s.base) for n in range(12)]


def pick(group: str, pitch: int) -> str:
    """The sample of `group` for a MIDI note: the highest `lowest` at or under it."""
    cands = sorted((s.lowest or 0, s.name) for s in samples() if s.group == group)
    if not cands:
        raise ImportError_(f"no samples in group {group!r} (mod/music/samples.toml)")
    best = cands[0][1]
    for low, name in cands:
        if pitch >= low:
            best = name
    return best


def alias_name(sample: str, transpose: int) -> str:
    return sample if not transpose else f"{sample}{transpose:+d}"


# Extra INSTR.DAT entries that reuse a sample, transposed: (sample, semitones).
# The re-voicing adds its own (fs7.soundtrack.revoice_aliases).
ALIASES: list[tuple[str, int]] = []


@dataclass
class Bank:
    all_file: bytes
    dat_file: bytes
    slots: dict[str, int]       # instrument name -> INSTR.DAT index
    used: int                   # bytes of new samples


def build_bank(instr_all: bytes, instr_dat: bytes, tail: bytes | None = None,
               aliases: list[tuple[str, int]] | None = None) -> Bank:
    """INSTR.ALL/.DAT with the Seinfeld samples appended. `tail` = what SPU RAM holds
    between FF7's samples and BANK_AT at runtime (the driver's silent block); kept as is."""
    addr, data = spu.bank(instr_all)
    if addr + len(data) != INSTR_END:
        raise ImportError_(f"INSTR.ALL ends at {addr + len(data):#x}, expected {INSTR_END:#x}")
    gap = bytearray(BANK_AT - INSTR_END)
    if tail is not None:
        gap[:len(tail)] = tail[:len(gap)]
    new = bytearray()
    dat = bytearray(instr_dat)
    slots = {}
    entries = []
    for s in samples():
        blob = encoded(s)
        start = BANK_AT + len(new)
        loop = start + (s.loop // spu.PER_BLOCK) * spu.BLOCK if s.loop is not None else start + spu.BLOCK
        entries.append((s.name, spu.Instrument(start, loop, s.adsr, pitch_table(s))))
        new += blob
    by_name = dict(entries)
    sample_of = {s.name: s for s in samples()}
    for src, t in dict.fromkeys(list(ALIASES) + list(aliases or [])):
        if src not in by_name:
            raise ImportError_(f"alias of unknown sample {src!r}")
        base = by_name[src]
        entries.append((alias_name(src, t), spu.Instrument(base.addr, base.loop, base.adsr,
                                                           pitch_table(sample_of[src], t))))
    if BANK_AT + len(new) > BANK_LIMIT:
        raise ImportError_(f"samples need {len(new)} bytes, only {BANK_LIMIT - BANK_AT} free in SPU RAM")
    if FIRST_SLOT + len(entries) > 128:
        raise ImportError_(f"{len(entries)} instruments, only {128 - FIRST_SLOT} free INSTR.DAT slots")
    for i, (name, ins) in enumerate(entries):
        slot = FIRST_SLOT + i
        if dat[64 * slot:64 * slot + 8] != bytes(8):
            raise ImportError_(f"INSTR.DAT slot {slot} is not free")
        dat[64 * slot:64 * slot + 64] = ins.pack()
        slots[name] = slot
    return Bank(spu.pack_bank(addr, data + bytes(gap) + bytes(new)), bytes(dat), slots, len(new))


# -- compiling scores ----------------------------------------------------------
KIT_KEYS = {"S": 0, "s": 1, "P": 2, "p": 3, "K": 4, "T": 5,
            "B": 6, "N": 7, "H": 8, "h": 9, "C": 10, "R": 11}       # drum-mode note -> kit entry
FF7_DRUMS = {"B", "N", "H", "h", "C", "R"}
# kit entry: (sample name or FF7 INSTR.DAT slot, key it is played at, volume 0..1).
# Keys are AKAO keys (octave * 12 + note = MIDI - 12): 72 plays an unpitched sample as recorded,
# 70 plays the ~950 Hz lip pop at its own pitch, 57 the ~430 Hz one. Entries 6..11 use FF7's
# ear-verified PS1 studio drums from INSTR.ALL (kick 64, cracking snare 41, silky closed hat 37,
# shimmering crash 26@60, crisp hand clap 16@60). During the ending (song_id in ENDS), INSTR2.ALL
# overwrites slots 53-91, so ENDING_KIT swaps kick 64 for ending-safe deep kick 29@46 (<= 52).
KIT = {"S": ("dead", 72, 1.0), "s": ("dead", 72, 0.54), "P": ("mouth", 70, 1.0), "p": ("mouthlo", 57, 1.0),
       "K": ("dead", 60, 1.0), "T": ("doink", 72, 1.0),
       "B": (64, 72, 1.0), "N": (41, 60, 0.90), "H": (37, 71, 0.58), "h": (37, 71, 0.30),
       "C": (26, 60, 0.68), "R": (16, 60, 0.78)}
ENDING_KIT = {"B": (29, 46, 0.95)}
DRY = {"slap", "kit", "mouth"}      # the show's instruments play dry; FF7's own voices get the SPU reverb


# Reference octave of each FF7 instrument's pitch table (the octave of the C that
# AKAO octave 6 note C plays; measured in T083's survey of INSTR.ALL). An FF7
# note's MIDI pitch is key + 12 * (R - 5), with key = AKAO octave * 12 + note.
FF7_REF = {0: 6, 1: 6, 2: 6, 3: 5, 8: 7, 11: 6, 12: 6, 13: 7, 14: 6, 15: 6, 18: 6, 19: 7, 20: 7, 21: 7, 22: 7,
           23: 7, 24: 6, 25: 6, 27: 5, 28: 3, 31: 5, 32: 6, 33: 5, 34: 5, 35: 6, 40: 6, 42: 5, 43: 4, 44: 5,
           45: 7, 46: 6, 47: 5, 48: 5, 49: 4, 50: 7, 51: 6, 52: 6, 55: 5, 56: 6, 57: 4, 58: 6, 59: 5, 60: 6,
           61: 6, 62: 6, 63: 6, 67: 5, 68: 5, 73: 4, 74: 5, 76: 4, 78: 5, 83: 6, 84: 6, 86: 4, 87: 6, 91: 5}


def imported(score: music.Score, songs: dict[int, Song]) -> music.Score:
    """Fill a score's `import` tracks with the notes of FF7's own channels (from the
    player's disc: nothing of FF7's music is stored in mod/). Each note keeps the
    instrument FF7 plays it on unless the track says `as=`; drum-mode notes are skipped."""
    for tr in score.tracks:
        if tr.source is None or tr.notes:
            continue
        sid, channels = tr.source
        if sid not in songs:
            raise ImportError_(f"{score.name} [{tr.name}]: FF7 song {sid} is not on this disc")
        song = songs[sid]
        ops, owner = _owners(song)
        for ch in channels:
            if ch >= len(song.channels):
                raise ImportError_(f"{score.name} [{tr.name}]: song {sid} has no channel {ch}")
            # the channel's own level: FF7 sets it with A8 near the start; our compile plays a
            # velocity v at expression 110 * v / 127, so carry it over as that velocity
            a8 = next((o.args[0] for j, o in enumerate(ops) if owner.get(j) == ch and o.code == 0xA8), 110)
            vel = 100 if tr.play_as else max(1, min(127, round(a8 * 127 / 110)))   # our instrument: our level
            last = raw = None
            for e in song.timeline(ch).events:
                if e.kind == "tie" and last is not None:        # a tie lengthens the note
                    if tr.beats is None:                        # as it always has (the approved cues' bytes)
                        last.length += e.length / PPQN * tr.scale
                    else:                                       # re-placed as a whole: cap, swing, cue's end
                        raw[1] += e.length / PPQN
                        last.length = music.arrange(tr, raw[0], raw[1], raw[2], score)[1]
                    continue
                last = None
                if e.kind != "note" or e.drum or e.key is None or e.instrument is None:
                    continue
                r = FF7_REF.get(e.instrument)
                if r is None and tr.play_as:            # moving a part needs its real octave
                    raise ImportError_(f"{score.name} [{tr.name}]: no reference octave for FF7 instrument {e.instrument}")
                r = r or 6                               # on its own instrument the octave round-trips exactly
                placed = music.arrange(tr, e.tick / PPQN, e.length / PPQN, e.key + 12 * (r - 5), score)
                if placed is None:
                    continue
                start, length, pitch, art = placed
                n = music.Note(start, length, pitch, vel, art=art if tr.play_as == "slap" else "",
                               slot=None if tr.play_as else e.instrument)
                tr.notes.append(n)
                last, raw = n, [e.tick / PPQN, e.length / PPQN, e.key + 12 * (r - 5)]
    return score


@dataclass(frozen=True)
class Voice:
    """One of FF7's own instruments (INSTR.DAT 0-92), as a score instrument."""
    name: str
    slot: int
    octave: int = 0             # AKAO octave = MIDI // 12 - 1 + octave (its table's reference octave)
    what: str = ""
    attack: int | None = None   # envelope rates set after the instrument change (None = INSTR.DAT's)
    sustain: int | None = None
    release: int | None = None

    def envelope(self) -> list[Op]:
        return [Op(code, bytes([v])) for code, v in ((0xAD, self.attack), (0xB1, self.sustain), (0xB2, self.release))
                if v is not None]


def load_voices(mod: Path) -> dict[str, Voice]:
    path = mod / "music" / "voices.toml"
    if not path.exists():
        return {}
    return {k: Voice(k, int(v["slot"]), int(v.get("octave", 0)), v.get("what", ""),
                     v.get("attack"), v.get("sustain"), v.get("release"))
            for k, v in tomllib.loads(path.read_text()).items()}


def _voice(instrument: str, note: music.Note, slots: dict[str, int], voices: dict[str, Voice]) -> tuple[int, int, int]:
    """(INSTR.DAT slot, key 0-11, AKAO octave) for one note of a non-kit track."""
    if note.slot is not None:                           # an imported FF7 note, on FF7's own instrument
        return note.slot, note.pitch % 12, note.pitch // 12 - 1 + 6 - FF7_REF.get(note.slot, 6)
    if instrument == "slap":
        if note.art == "dead":
            return slots["dead"], 0, 6                  # the dead-slap click, as recorded
        name = pick("pop" if note.art == "pop" else "slap", note.pitch)
        return slots[name], note.pitch % 12, note.pitch // 12 - 1
    if instrument == "mouth":
        return slots["mouth"], note.pitch % 12, note.pitch // 12 - 1
    v = voices.get(instrument)
    if v is None:
        raise ImportError_(f"instrument {instrument!r} is neither a sample nor in mod/music/voices.toml")
    return v.slot, note.pitch % 12, note.pitch // 12 - 1 + v.octave


def bpm_to_tempo(bpm: float) -> int:
    return max(1, min(0xFFFF, round(bpm / akao.bpm(1))))


def _kit_table(slots: dict[str, int], used: set[str] | None = None, ending_safe: bool = False) -> bytes:
    table = bytearray(akao.DRUM_KIT)
    for sym, idx in KIT_KEYS.items():
        if idx >= 6 and used is not None and sym not in used:
            continue
        name, key, vol = ENDING_KIT[sym] if (ending_safe and sym in ENDING_KIT) else KIT[sym]
        slot = name if isinstance(name, int) else slots[name]
        table[5 * idx:5 * idx + 5] = bytes([slot, key]) + struct.pack("<H", round(vol * 127 * 128)) + b"\x40"
    return bytes(table)


@dataclass
class _Ev:
    start: int
    end: int
    note: music.Note


def _lanes(track: music.Track) -> list[list[_Ev]]:
    """Split a track's notes into monophonic lanes (one AKAO channel each)."""
    evs = []
    for n in sorted(track.notes, key=lambda n: (n.start, n.pitch)):
        s, e = round(n.start * PPQN), round((n.start + n.length) * PPQN)
        evs.append(_Ev(s, max(e, s + 1), n))
    lanes: list[list[_Ev]] = []
    for ev in evs:
        for lane in lanes:
            if lane[-1].end <= ev.start:
                lane.append(ev)
                break
        else:
            lanes.append([ev])
    return lanes


def _note_ops(key: int, ticks: int, tie: bool = False) -> list[Op]:
    """One note (or tie/rest when key is None) lasting `ticks`, using A2 for odd lengths."""
    ops = []
    while ticks > 0:
        step = min(ticks, 255)
        n = (akao.TIE if tie else akao.REST) if key is None or tie else key % 12
        if step in akao.DURATIONS:
            ops.append(Op(n * 11 + akao.DURATIONS.index(step)))
        else:
            ops.append(Op(0xA2, bytes([step])))
            ops.append(Op(n * 11))
        ticks -= step
        if key is not None:
            tie = True              # the rest of a long note is tied on
    return ops


# Songs that must end by themselves: (seconds the cue falls silent at, seconds of fade-out
# before that). The ending starts the staff roll's song 99 and neither waits for it nor
# stops it: FF7's runs 409 s and ENDING3E, with its own sound, follows ~416 s after it
# started (headless, T137). A looping cue there plays its loop up to that point, fading out
# over its last passage, and ends.
ENDS = {99: (409.0, 20.0)}
SILENT = 0.02                   # a fading note quieter than this is left out


def _finite(score: music.Score, end_at: float, fade: float) -> tuple[int, int, object]:
    """For a looping score that must end at `end_at` s: (passes of the loop section to
    repeat, ticks of the tail after them, gain(tail tick) -> 0..1). The tail replays the
    loop section from its start (more than once if the fade is longer than the loop)
    and the fade-out starts in its first pass."""
    if score.loop is None:
        raise ImportError_(f"{score.name}: only a looping cue can be played out to a fixed length")
    loop_beat = score.bar_beat(score.loop)
    intro = score.seconds(loop_beat)
    period = score.duration - intro
    length = round((score.beats - loop_beat) * PPQN)
    passes = math.floor((end_at - fade - intro) / period)
    if not 1 <= passes <= 255 or fade <= 0:
        raise ImportError_(f"{score.name}: can't end at {end_at} s with a {fade} s fade "
                           f"(intro {intro:.1f} s, loop {period:.1f} s)")
    start = intro + passes * period                    # where the tail begins

    def at(t: int) -> float:                           # seconds of tail tick t
        k, r = divmod(t, length)
        return start + k * period + score.seconds(loop_beat + r / PPQN) - intro

    ticks = next(t for t in range(0, length * (math.ceil(fade / period) + 2)) if at(t) >= end_at)

    def gain(t: int) -> float:
        x = (at(t) - (end_at - fade)) / fade
        return 1.0 if x <= 0 else max(0.0, 1.0 - x) ** 2
    return passes, ticks, gain


def compile(score: music.Score, song_id: int, slots: dict[str, int],
            voices: dict[str, Voice] | None = None) -> bytes:
    """AKAO sequence for a score. Raises ImportError_ if it needs more than 16 channels.
    A song in ENDS plays its loop section a fixed number of times (C8 ... C9 n), then
    once more up to the end point, fading out, and ends (A0)."""
    if voices is None:
        from . import config
        voices = load_voices(config.MOD)
    end = round(score.beats * PPQN)
    loop_tick = round(score.bar_beat(score.loop) * PPQN) if score.loop is not None else None
    tempo_ticks = [(round(score.bar_beat(bar) * PPQN), bpm) for bar, bpm in score.tempo]
    finite = _finite(score, *ENDS[song_id]) if song_id in ENDS else None
    # Voice order matters in the field: FF7 puts sound effects on the voices just
    # above the map's music, so a cue's top voices can get cut into. Lead lines
    # first, extra chord notes next, the kit last.
    # vol above 1 doubles the part onto a second channel (+6 dB: one SPU voice tops out at
    # full volume, and a solo slap bass is far quieter than FF7's full arrangements)
    lanes = [(tr, [ln for ln in _lanes(tr) for _ in range(2 if tr.vol > 1.4 else 1)]) for tr in score.tracks]
    channels: list[tuple[music.Track, list[_Ev]]] = (
        [(tr, ls[0]) for tr, ls in lanes if tr.instrument != "kit" and ls]
        + [(tr, lane) for tr, ls in lanes if tr.instrument != "kit" for lane in ls[1:]]
        + [(tr, lane) for tr, ls in lanes if tr.instrument == "kit" for lane in ls])
    if not channels:
        raise ImportError_(f"{score.name}: no notes")
    if len(channels) > 16:
        raise ImportError_(f"{score.name}: {len(channels)} channels (max 16)")

    blocks: list[Block] = []
    kit_used = any(tr.instrument == "kit" for tr, _ in channels)
    labels = []
    for ci, (tr, lane) in enumerate(channels):
        label = f"ch{ci}"
        labels.append(label)
        ops: list[Op] = []
        if ci == 0:
            ops.append(Op(0xE8, struct.pack("<H", bpm_to_tempo(tempo_ticks[0][1]))))
        ops += [Op(0xA3, b"\x7f"), Op(0xAA, bytes([max(0, min(127, round(64 + 63 * tr.pan)))]))]
        if ci == 0:
            ops.append(Op(0xEA, b"\x00\x18"))                # reverb depth (song-wide)
        if tr.instrument == "kit":
            ops.append(Op(0xC2 if any(ev.note.kit in FF7_DRUMS for ev in lane) else 0xC3))
            ops.append(Op(0xEC, b"\0\0", target="kit"))
        else:
            ops.append(Op(0xC3 if (tr.play_as or tr.instrument) in DRY else 0xC2))
        level = tr.vol / 2 if tr.vol > 1.4 else tr.vol
        state: dict[str, int | None] = {"octave": None, "instrument": None, "expr": None}

        def emit(evs: list[_Ev], hi: int, tempos: dict[int, float], mark: tuple[int, Op] | None = None,
                 gain=None, tr=tr, ops=ops, level=level, state=state) -> None:
            """Ops for the events in ticks 0..hi: notes, ties across cuts, rests; `mark` puts an op
            at a tick (the loop point), `tempos` tempo changes there (channel 0)."""
            # boundaries where this channel must start a new op: events, the mark, tempo changes
            cuts = {0, hi} | ({mark[0]} if mark else set()) | set(tempos)
            for ev in evs:
                cuts |= {ev.start, min(ev.end, hi)}
            cuts = sorted(c for c in cuts if 0 <= c <= hi)
            by_start = {ev.start: ev for ev in evs}
            current = None
            for a, b in itertools.pairwise(cuts):
                if mark and a == mark[0]:
                    ops.append(mark[1])
                if a in tempos:
                    ops.append(Op(0xE8, struct.pack("<H", bpm_to_tempo(tempos[a]))))
                ev = by_start.get(a)
                g = gain(a) if gain is not None else 1.0
                if ev is not None and g > SILENT:
                    current = ev
                    n = ev.note
                    if tr.instrument == "kit":
                        key = KIT_KEYS[n.kit]
                        o = 4
                    else:
                        inst = tr.play_as or tr.instrument
                        slot, key, o = _voice(inst, n, slots, voices)
                        if slot != state["instrument"]:
                            ops.append(Op(0xA1, bytes([slot])))
                            if inst in voices and inst not in DRY:
                                ops += voices[inst].envelope()
                            state["instrument"] = slot
                    if o != state["octave"]:
                        ops.append(Op(0xA5, bytes([o])))
                        state["octave"] = o
                    ex = max(1, min(127, round(110 * level * n.vel / 127 * g)))
                    if ex != state["expr"]:
                        ops.append(Op(0xA8, bytes([ex])))
                        state["expr"] = ex
                    ops += _note_ops(key, b - a)
                elif current is not None and a < current.end:
                    ops += _note_ops(0, b - a, tie=True)          # note continues across a cut
                else:
                    current = None
                    ops += _note_ops(None, b - a)

        tempos = {t: bpm for t, bpm in tempo_ticks if t != 0} if ci == 0 else {}
        mark = None
        if loop_tick is not None:                        # C8 opens a counted loop; CD (slur off) just carries the label
            mark = (loop_tick, Op(0xC8 if finite else 0xCD, label=f"{label}loop"))
        emit(lane, end, tempos, mark)
        if finite is None:
            ops.append(Op(0xEE, b"\0\0", target=f"{label}loop") if loop_tick is not None else Op(0xA0))
        else:
            passes, ticks, gain = finite
            ops.append(Op(0xC9, bytes([passes])))
            length = end - loop_tick
            body = [ev for ev in lane if loop_tick <= ev.start < end]
            tail = [_Ev(ev.start - loop_tick + k * length, min(ev.end, end) - loop_tick + k * length, ev.note)
                    for k in range(ticks // length + 1) for ev in body if ev.start - loop_tick + k * length < ticks]
            state.update(octave=None, instrument=None, expr=None)     # set everything again after the loop
            ttempos = {t - loop_tick + k * length: bpm for k in range(ticks // length + 1)
                       for t, bpm in tempo_ticks if loop_tick <= t < end} if ci == 0 else {}
            emit(tail, ticks, {t: v for t, v in ttempos.items() if t < ticks}, gain=gain)
            ops.append(Op(0xA0))
        ops[0].label = label
        blocks.append(Block("code", ops))
    if kit_used:
        used_syms = {ev.note.kit for tr, lane in channels if tr.instrument == "kit" for ev in lane}
        blocks.append(Block("drums", data=_kit_table(slots, used_syms, ending_safe=song_id in ENDS), label="kit"))
    song = Song(song_id, 3, STAMP, (1 << len(channels)) - 1, labels, blocks)
    raw = song.encode()
    if len(raw) % 4:
        song.blocks.append(Block("data", data=bytes(-len(raw) % 4)))
        raw = song.encode()
    return raw


def scores(mod: Path) -> dict[str, music.Score]:
    return {s.name: s for s in music.load_all(mod / "music")}


def load_mapsongs(mod: Path) -> list[dict]:
    """Per-map song swaps (mod/music/mapsongs.toml): a cue replaces one FF7 song in some maps only."""
    path = mod / "music" / "mapsongs.toml"
    return tomllib.loads(path.read_text()).get("swap", []) if path.exists() else []


def song_id(mod: Path, name: str) -> int:
    sid = REPLACES.get(name, NEW_IDS.get(name))
    if sid is None:
        sid = next((int(w["song"]) for w in load_mapsongs(mod) if w["cue"] == name), None)
    if sid is None:
        raise ImportError_(f"{name}.score has no song id (soundtrack.NEW_IDS, or a mod/music/mapsongs.toml swap)")
    return sid


def score_sha1(mod: Path, cue: str) -> str:
    """Version of a cue: sha1 over its .score bytes, then each `include:` file's bytes,
    depth-first in the order the include lines appear, each file once (the review
    board's fs7.review.score_sha1 uses the same rule)."""
    import hashlib
    h = hashlib.sha1()
    seen: set[Path] = set()

    def feed(path: Path) -> None:
        if path in seen or not path.exists():
            return
        seen.add(path)
        data = path.read_bytes()
        h.update(data)
        for line in data.decode("utf-8", "replace").splitlines():
            k, _, v = line.partition(":")
            if k.strip() == "include" and v.strip():
                feed(path.parent / v.strip())
    feed(mod / "music" / f"{cue}.score")
    return h.hexdigest()


def cue_for_song(mod: Path, song: int, field: str | None = None) -> str | None:
    """Which cue a song id is, where it plays (a per-map swap needs the map)."""
    for w in load_mapsongs(mod):
        if int(w["song"]) == song and field and field.upper() in {m.upper() for m in w["maps"]}:
            return w["cue"]
    by_id = {v: k for k, v in {**REPLACES, **NEW_IDS}.items()}
    return by_id.get(song)


def imports_needed(mod: Path) -> set[int]:
    return {tr.source[0] for sc in scores(mod).values() for tr in sc.tracks if tr.source}


def compiled(mod: Path, slots: dict[str, int], songs: dict[int, Song] | None = None) -> dict[str, bytes]:
    """Every cue as an AKAO sequence: replacements keep FF7's song id, the rest get NEW_IDS.
    `songs` = FF7's songs from the disc, for `import` tracks (without them those tracks are silent)."""
    voices = load_voices(mod)
    out = {}
    for name, sc in scores(mod).items():
        if songs is not None:
            sc = imported(sc, songs)
        out[name] = compile(sc, song_id(mod, name), slots, voices)
    return out


def ff7_songs(disc, ids: set[int], cache_dir: Path | None = None, field=None) -> dict[int, Song]:
    """FF7's own songs by id, each from the first place it is stored (all copies match).
    `field(name)` returns a FieldDat (a Builder's, so pending edits are seen); default: the disc's."""
    from .field import FieldDat
    places = song_places(disc, cache_dir)
    out: dict[int, Song] = {}
    for sid in sorted(ids):
        for path, _packing in places.get(sid, []):
            if path.startswith("FIELD/") and path.endswith(".DAT"):
                f = field(path[6:-4]) if field else FieldDat.from_file(disc.read(path))
                bufs = [blk for blk in f.akao_blocks() if blk[:4] == akao.MAGIC]
                found = [Song.parse(blk) for blk in bufs]
            else:
                found = [song for _p, buf in containers_of(disc.read(path)) for _o, song in akao.songs_in(buf)]
            hit = next((x for x in found if x.id == sid), None)
            if hit is not None:
                out[sid] = hit
                break
    return out


def default_slots() -> dict[str, int]:
    names = [s.name for s in samples()] + [alias_name(a, t) for a, t in ALIASES]
    return {n: FIRST_SLOT + i for i, n in enumerate(names)}


def cues(mod: Path) -> dict[str, bytes]:
    """The cues the field-script hooks play (fs7.fieldmusic): name -> AKAO bytes."""
    return {k: v for k, v in compiled(mod, default_slots()).items() if k in NEW_IDS}


# -- re-voicing FF7 tracks -------------------------------------------------------
def load_revoice(mod: Path) -> dict:
    path = mod / "music" / "revoice.toml"
    return tomllib.loads(path.read_text()) if path.exists() else {}


def _owners(song: Song) -> tuple[list[Op], dict[int, int]]:
    """All code ops of a song, and op index -> channel."""
    ops = [o for blk in song.blocks if blk.kind == "code" for o in blk.ops]
    index = {o.label: i for i, o in enumerate(ops) if o.label}
    starts = sorted((index[lab], ch) for ch, lab in enumerate(song.channels))
    owner: dict[int, int] = {}
    for k, (i, ch) in enumerate(starts):
        stop = starts[k + 1][0] if k + 1 < len(starts) else len(ops)
        for j in range(i, stop):
            owner[j] = ch
    return ops, owner


def _swaps(song: Song, plan: dict) -> tuple[dict[tuple[int, int], tuple[str, int]], list[tuple[int, str, int]]]:
    """The plan's instrument swaps and kit entries with the transpose each target needs:
    pitched samples take the plan's 4th field (semitones, for FF7 tables an octave off);
    unpitched ones are transposed so they sound as recorded at the keys the song plays."""
    pitched = {s.name: s.pitched for s in samples()}
    swaps = {}
    for entry in plan.get("swap", []):
        ch, frm, to = int(entry[0]), int(entry[1]), entry[2]
        if to not in pitched:
            raise ImportError_(f"song {song.id}: unknown sample {to!r} (mod/music/samples.toml)")
        if pitched[to]:
            t = int(entry[3]) if len(entry) > 3 else 0
        else:
            keys = sorted(e.key for e in song.timeline(ch).events
                          if e.kind == "note" and e.instrument == frm and e.key is not None)
            t = 72 - keys[len(keys) // 2] if keys else 0
        swaps[(ch, frm)] = (to, t)
    kit = []
    kits = [b for b in song.blocks if b.kind == "drums"]
    for entry in plan.get("kit_entries", []):
        k, to = int(entry[0]), entry[1]
        if not kits:
            raise ImportError_(f"song {song.id}: no drum kit")
        if to not in pitched:
            raise ImportError_(f"song {song.id}: unknown sample {to!r} (mod/music/samples.toml)")
        key = kits[0].data[5 * k + 1]
        t = (int(entry[2]) if len(entry) > 2 else 0) if pitched[to] else 72 - key
        kit.append((k, to, t))
    return swaps, kit


def revoice_aliases(song: Song, plan: dict) -> list[tuple[str, int]]:
    swaps, kit = _swaps(song, plan)
    return [st for st in swaps.values() if st[1]] + [(to, t) for _, to, t in kit if t]


def revoice(song: Song, plan: dict, slots: dict[str, int]) -> Song:
    """Channel-scoped instrument swaps, in place: `swap = [[channel, from, sample(, semitones)], ...]`
    and drum-kit entries `kit_entries = [[entry, sample(, semitones)], ...]`."""
    swaps, kit = _swaps(song, plan)
    ops, owner = _owners(song)
    done = set()
    for j, o in enumerate(ops):
        if o.code in (0xA1, 0xF2):
            key = (owner.get(j), o.args[0])
            if key in swaps:
                o.args = bytes([slots[alias_name(*swaps[key])]])
                done.add(key)
    missing = set(swaps) - done
    if missing:
        raise ImportError_(f"song {song.id}: no instrument change to swap at {sorted(missing)}")
    for k, to, t in kit:
        for blk in (b for b in song.blocks if b.kind == "drums"):
            d = bytearray(blk.data)
            if d[5 * k:5 * k + 5] != bytes(5):
                d[5 * k] = slots[alias_name(to, t)]
            blk.data = bytes(d)
    return song


def _intro_parts(song: Song, parts: list[dict], cues: dict[str, bytes]) -> None:
    """Play a one-shot part in the initial rests of each named FF7 voice.
    FF7 keeps the tempo, voice count, first orchestral note and loop targets.
    The original voice setup runs again before its first note.
    """
    for part in parts:
        cue = Song.parse(cues[part["cue"]])
        channels = part["channels"]
        if len(channels) != len(cue.channels):
            raise ImportError_(f"{part['cue']}: expected {len(channels)} voices, got {len(cue.channels)}")
        for source, dest in enumerate(channels):
            first = next(e for e in song.timeline(dest).events if e.kind == "note")
            entry = song.channels[dest]
            block = next(b for b in song.blocks if b.ops and b.ops[0].label == entry)
            stop = next(i for i, op in enumerate(block.ops) if op is first.op)
            head = block.ops[:stop]
            # Only channel setup and counted rests may precede this entry.
            setup = {0xA1, 0xA3, 0xA5, 0xA8, 0xA9, 0xAA, 0xC2, 0xC3}
            if any(op.code not in setup | {0xC8, 0xC9} and op.name != "rest" for op in head):
                raise ImportError_(f"song {song.id} voice {dest}: unsupported intro")
            if any(op.label for op in head[1:]) or any(op.target == entry for op in song.code()):
                raise ImportError_(f"song {song.id} voice {dest}: intro is a jump target")
            line = cue.timeline(source)
            offset = part["beat"] * PPQN
            gap = first.tick - offset - line.ticks
            if offset < 0 or gap < 0 or line.loop is not None:
                raise ImportError_(f"{part['cue']}: does not fit before voice {dest}'s entry")
            src = next(b for b in cue.blocks if b.ops and b.ops[0].label == cue.channels[source])
            # Straight-line pitched parts. The host owns all song-wide settings.
            if any(op.target for op in src.ops) or src.ops[-1].code != 0xA0:
                raise ImportError_(f"{part['cue']}: expected a one-shot pitched part")
            line_ops = [copy_op(op, label=None) for op in src.ops if op.code not in (0xE8, 0xEA, 0xA0)]
            prefix = _note_ops(None, offset) + line_ops + _note_ops(None, gap)
            prefix += [copy_op(op, label=None) for op in head if op.code in setup]
            prefix[0].label = entry
            block.ops[:stop] = prefix
    if parts and (pad := -len(song.encode()) % 4):
        song.blocks.append(Block("data", data=bytes(pad)))


# -- putting it on the disc ---------------------------------------------------------
SCAN = ("FIELD/", "WORLD/", "ENEMY6/", "MOVIE/", "MINI/")


def song_places(disc, cache_dir: Path | None = None) -> dict[int, list[tuple[str, str]]]:
    """song id -> [(disc path, packing)] for every stored copy (fs7.akao.find),
    cached per disc layout in work/cache."""
    import hashlib
    import json
    entries = sorted((e.path, e.size) for e in disc.iso.entries() if e.path.startswith(SCAN))
    key = hashlib.sha1(repr(entries).encode()).hexdigest()[:16]
    path = cache_dir / f"akao-places-{key}.json" if cache_dir else None
    if path and path.exists():
        return {int(k): [tuple(p) for p in v] for k, v in json.loads(path.read_text()).items()}
    out: dict[int, list[tuple[str, str]]] = {}
    for place, song in akao.find(disc):
        if place.path.startswith(SCAN):
            item = (place.path, place.packing)
            if item not in out.setdefault(song.id, []):
                out[song.id].append(item)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))
    return out


def _pad(raw: bytes, size: int, what: str) -> bytes:
    if len(raw) > size:
        raise ImportError_(f"{what}: {len(raw)} bytes, only {size} fit")
    return raw + bytes(size - len(raw))


def _patch_buffer(buf: bytes, fix, what: str) -> tuple[bytes, int]:
    """Apply fix(song) -> bytes | None to every sequence in a buffer, in place
    (the new bytes are padded to the old size). Returns (buffer, songs changed)."""
    out = bytearray(buf)
    n = 0
    for off, song in list(akao.songs_in(buf)):
        new = fix(song)
        if new is None:
            continue
        size = len(song.encode())
        out[off:off + size] = _pad(new, size, f"{what} song {song.id}")
        n += 1
    return bytes(out), n


def reverb_clamp_bytes() -> bytes:
    """18-word in-place replacement for SCUS 0x80029B18..0x80029B60 (AKAO_set_reverb).

    Clamps Sony SPU reverb modes 4..8 (STUDIO_C 0x79020, HALL, SPACE, ECHO, DELAY — every preset
    whose work area dips below BANK_LIMIT = 0x7B7C0) to mode 3 (STUDIO_B, mBASE = 0x7B7C0) while
    leaving modes 0..3 and 9 untouched.
    """
    from . import battlecode as bc, cdstream

    lines = [
        ("lw", "v0", (4, "s1")),            # current attr.mode from SpuGetReverbModeParam(s1)
        ("addiu", "v1", "s0", -4),          # (v0 load delay) v1 = requested mode - 4
        ("sltiu", "v1", "v1", 5),           # v1 = 1 iff 4 <= mode <= 8 (mBASE < 0x7B7C0)
        ("beq", "v1", "zero", "keep"),      # safe modes (0, 1, 2, 3, 9) pass through unchanged
        ("lui", "at", 0x800A),              # delay slot: base for AKAO state word 0x8009A140
        ("ori", "s0", "zero", 3),           # clamp to STUDIO_B (mBASE = 0x7B7C0)
        "keep",
        ("beq", "v0", "s0", "done"),        # already in this reverb mode? skip re-clear
        ("addu", "a0", "zero", "zero"),     # delay slot: SPU_OFF for SpuSetReverb(0)
        ("jal", _SPU_SET_REVERB),           # SpuSetReverb(SPU_OFF)
        ("sw", "s0", (-0x5EC0, "at")),      # delay slot: save clamped mode at 0x8009A140
        ("ori", "v0", "s0", 0x100),         # attr.mode = clamped | SPU_REV_MODE_CLEAR_WA
        ("sw", "v0", (4, "s1")),            # attr.mode
        ("ori", "v0", "zero", 1),           # attr.mask = SPU_REV_MODE
        ("sw", "v0", (0, "s1")),            # attr.mask
        ("jal", _SPU_SET_REVERB_PARAM),     # SpuSetReverbModeParam(s1)
        ("addu", "a0", "s1", "zero"),       # delay slot: a0 = s1
        ("jal", _SPU_SET_REVERB),           # SpuSetReverb(SPU_ON)
        ("ori", "a0", "zero", 1),           # delay slot: SPU_ON
        "done",
    ]
    cdstream.check_hazards(lines)
    blob = bc.assemble(lines, REVERB_CLAMP_ADDR)
    assert len(blob) == len(REVERB_CLAMP_FF7)
    return blob


def install_reverb_clamp(disc, log=print) -> str:
    """Patch SCUS_941.63/.64/.65 in place so AKAO reverb modes 4..8 clamp to STUDIO_B (0x7B7C0)."""
    exe_path = next(e.path for e in disc.iso.root.children if e.path.startswith(("SCUS_", "SLUS_")))
    exe = bytearray(disc.read(exe_path))
    off = 0x800 + (REVERB_CLAMP_ADDR - 0x80010000)
    new = reverb_clamp_bytes()
    have = bytes(exe[off:off + len(REVERB_CLAMP_FF7)])
    if have == new:
        return "already patched"
    if have != REVERB_CLAMP_FF7:
        raise ImportError_(f"{exe_path} {REVERB_CLAMP_ADDR:#x}: unexpected bytes for AKAO_set_reverb")
    exe[off:off + len(new)] = new
    disc.replace(exe_path, bytes(exe), "SPU reverb clamp (modes 4..8 -> STUDIO_B 0x7B7C0, T658)")
    log(f"soundtrack: {exe_path}: clamped AKAO reverb modes 4..8 -> 3 (STUDIO_B, 0x7B7C0) at {REVERB_CLAMP_ADDR:#x}")
    return "patched"


CHOIR_FIRST_SLOT = 53  # Safer loads INSTR2.DAT starting at this slot.


def final_battle_bank(primary: bytes, choir: bytes) -> bytes:
    """Keep the mod's resident samples playable while Safer's choir is loaded."""
    if len(primary) != 128 * 64 or len(choir) != len(primary):
        raise ImportError_("unexpected instrument table size for Safer's choir")
    start = (FIRST_SLOT - CHOIR_FIRST_SLOT) * 64
    entries = primary[FIRST_SLOT * 64:]
    return choir[:start] + entries + choir[start + len(entries):]


def apply(b, log=print, tail: bytes | None = None) -> list[str]:
    """Put the soundtrack on the disc a Builder is writing. Returns notes."""
    from . import config, lzss
    disc = b.disc
    notes = []
    plans = {int(p["akao"]): p for p in load_revoice(b.mod).values() if "akao" in p and ("swap" in p or "kit_entries" in p)}
    places = song_places(disc, config.WORK / "cache")
    ff7 = ff7_songs(disc, set(plans) | imports_needed(b.mod), config.WORK / "cache", b._field)
    aliases = []
    for sid, plan in sorted(plans.items()):
        if sid not in ff7:
            raise ImportError_(f"revoice: song {sid} is not on this disc")
        aliases += revoice_aliases(ff7[sid], plan)
    bank = build_bank(disc.read("SOUND/INSTR.ALL"), disc.read("SOUND/INSTR.DAT"), tail, aliases)
    disc.replace("SOUND/INSTR.ALL", bank.all_file, f"Seinfeld samples (+{bank.used} bytes at SPU {BANK_AT:#x})")
    disc.replace("SOUND/INSTR.DAT", bank.dat_file, f"instruments {FIRST_SLOT}-{FIRST_SLOT + len(bank.slots) - 1}")
    install_reverb_clamp(disc, log)
    cues = compiled(b.mod, bank.slots, ff7)
    replace = {sid: cues[name] for name, sid in REPLACES.items() if name in cues}
    per_map = {(m.upper(), int(w["song"])): cues[w["cue"]] for w in load_mapsongs(b.mod) for m in w["maps"]}

    def fix(song: Song) -> bytes | None:
        if song.id in replace:
            return replace[song.id]
        if song.id in plans:
            plan = plans[song.id]
            song = revoice(song, plan, bank.slots)
            _intro_parts(song, plan.get("intro", []), cues)
            return song.encode()
        return None

    # whole files and fixed offsets
    for sid, where in FILES.items():
        if sid not in replace:
            continue
        for path, off in where:
            data = disc.read(path)
            if off is None:
                if akao.Song.parse(data).id != sid:
                    raise ImportError_(f"{path} does not hold song {sid}")
                disc.replace(path, _pad(replace[sid], len(data), path), f"song {sid}")
            else:
                old = akao.Song.parse(data, off)
                if old.id != sid:
                    raise ImportError_(f"{path} @{off:#x} holds song {old.id}, not {sid}")
                new = data[:off] + _pad(replace[sid], len(old.encode()), path) + data[off + len(old.encode()):]
                disc.replace(path, new, f"song {sid}")
            notes.append(f"song {sid} -> {path}")
    # field maps (through the Builder, so dialog edits and these compose) and other containers
    wanted = set(replace) & FIELD_SONGS | set(plans)
    containers: dict[str, set[int]] = {}
    for sid in wanted:
        for path, packing in places.get(sid, []):
            containers.setdefault(path, set()).add(sid)
    for (m, sid) in per_map:
        containers.setdefault(f"FIELD/{m}.DAT", set()).add(sid)
    fields = files = 0
    for path, sids in sorted(containers.items()):
        if path.startswith("FIELD/") and path.endswith(".DAT"):
            name = path[6:-4]
            f = b._field(name)
            blocks = f.akao_blocks()
            new_blocks = []
            for blk in blocks:
                new = None
                if blk[:4] == akao.MAGIC:
                    song = Song.parse(blk)
                    if (name, song.id) in per_map:
                        new = per_map[(name, song.id)]
                        notes.append(f"song {song.id} -> {name} (this map only)")
                    elif song.id in sids:
                        new = fix(song)
                    if new is not None and len(new) <= len(blk):   # keep the map's layout where it fits
                        new = _pad(new, len(blk), f"{name} song {song.id}")
                new_blocks.append(new if new is not None else blk)
            if new_blocks != blocks:
                b.pending_fields[name] = f.with_akao(new_blocks)
                fields += 1
        elif path.startswith(("WORLD/", "MINI/", "ENEMY6/", "MOVIE/")):
            if path in {p for w in FILES.values() for p, _ in w}:
                continue                                   # done above
            data = disc.read(path)
            parts = list(containers_of(data))
            if len(parts) != 1 or parts[0][0] not in ("", "lzss"):
                notes.append(f"skipped {path}: songs inside packed chunks")
                continue
            packing, buf = parts[0]
            new, n = _patch_buffer(buf, lambda s, ids=sids: fix(s) if s.id in ids else None, path)
            if n:
                from .disc import DoesNotFit
                try:
                    disc.replace(path, lzss.compress(new) if packing == "lzss" else new, f"music ({n} songs)")
                except DoesNotFit as e:             # recompressed a little bigger, and the file can't move
                    notes.append(f"skipped {path}: {e}")
                    continue
                files += 1
    notes.append(f"{fields} field maps and {files} other files carry replaced or re-voiced songs")
    for line in notes:
        log(f"  music: {line}")
    return notes


def containers_of(data: bytes):
    """Like akao.containers, but only the whole-file view (no chunk scan)."""
    for packing, buf in akao.containers(data):
        if not packing.startswith("lzss@"):
            yield packing, buf


# -- hearing it in the game ------------------------------------------------------------
TITLE_SLOT = 0x800E0694         # song 96 in RAM once OPENING.BIN is loaded (base 0x800D0000)
TITLE_ROOM = 5312               # bytes song 96 had there
START_WAIT = 900                # frames after the poke (at 1300) to wait for the driver to start it
INSTR_TABLE = 0x80075F28        # INSTR.DAT in RAM, all 128 entries (loaded at boot)
DRIVER_BLOCKS = (0x76FF0, 0x77020)   # SPU RAM the driver writes after the upload (silent loop block)


def install_bank(m, instr_all: bytes, instr_dat: bytes) -> None:
    """Put a disc's instrument bank where booting that disc puts it: INSTR.ALL's
    samples in SPU RAM (through a save state) and INSTR.DAT in RAM. For a
    machine that booted another disc and had this one swapped in
    (fs7.moviescene.new_game): the bank is loaded once at boot, so without this
    the mod's slots 93 and up hold what that boot loaded (zeros on FF7's disc 1),
    and the driver divides by an instrument's zero pitch at the first
    instrument change of a cue: a BREAK the game never recovers from
    (docs/FORMATS.md "Instrument bank and the sound driver", T137)."""
    addr, data = spu.bank(instr_all)
    state = bytearray(m.save_state())
    probe = data[0x1000:0x1400]         # FF7's own samples, the same in every bank
    at = state.find(probe)
    if at < 0 or state.find(probe, at + 1) >= 0:
        raise ImportError_("SPU RAM not found (once) in the save state")
    base = at - (addr + 0x1000)
    lo, hi = DRIVER_BLOCKS
    keep = bytes(state[base + lo:base + hi])
    state[base + addr:base + addr + len(data)] = data
    state[base + lo:base + hi] = keep
    m.load_state(bytes(state))
    m.poke(INSTR_TABLE, instr_dat)


def take_in_game(m, image: Path, raw: bytes, name: str = "cue") -> tuple[bytes, float]:
    """One sequence through the game's own sound driver on machine `m`: boot
    `image` (a build, so the samples are in SPU RAM), overwrite the title song
    in RAM before the opening credits start, record from the frame the driver
    starts it (its id appears in RAM: frame 1696 on the USA disc 1), so 0 s is
    the sequence's tick 0, lead rests included. (Until T588 takes started at a
    fixed frame 1780: every cue lost its first 1.4 s, the victory fanfare its
    trumpets.) Returns (s16le stereo PCM at 44.1 kHz, seconds recorded)."""
    from .emu import ram as R
    if len(raw) > TITLE_ROOM:
        raise ImportError_(f"{name}: {len(raw)} bytes, the title slot holds {TITLE_ROOM}")
    m.load(image)
    m.core.run(1300)                     # OPENING.BIN is in RAM by now; the credits start the song ~400 on
    if m.read(TITLE_SLOT, 4) != akao.MAGIC:
        raise ImportError_("the title song is not where expected (not a build of the USA disc 1?)")
    m.poke(TITLE_SLOT, raw + bytes(TITLE_ROOM - len(raw)))
    idle = m.u16(R.SONG)
    for _ in range(START_WAIT):
        m.core.audio.clear()             # keep only the frame the song starts in, and after
        m.core.run(1)
        if m.u16(R.SONG) != idle:
            break
    else:
        raise ImportError_(f"{name}: the driver never started the song ({START_WAIT} frames after the poke)")
    secs = min(60.0, Song.parse(raw).seconds() + 3)
    m.core.run(int(secs * 60) - 1)
    return m.core.take_audio(), secs


def record_in_game(image: Path, cues: dict[str, bytes], out: Path, log=print) -> list[Path]:
    """Each sequence through the game's own sound driver (take_in_game), one
    machine for all: one WAV per cue, its 0 s the cue's tick 0."""
    import wave

    from .emu.boot import Machine
    out.mkdir(parents=True, exist_ok=True)
    written = []
    m = None
    try:
        for name, raw in cues.items():
            if m is None:
                m = Machine(image)
            pcm, secs = take_in_game(m, image, raw, name)
            path = out / f"{name}.wav"
            with wave.open(str(path), "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(44100)
                w.writeframes(pcm)
            written.append(path)
            log(f"{name}: {secs:.1f} s -> {path}")
    finally:
        if m is not None:
            m.close()
    return written
