"""Short, in-game comedy cues for Snaps, on FF7's own sound-effect driver.

The small sample shares the music bank. Bass attack windows retain their
original sample rate and pitch; their existing loops begin slightly sooner.
SFX 732-734 and instrument 127 are empty in the original US disc. Nothing
replaces a native sound. Animation D8 cues play these without replacing BGM.
"""
from __future__ import annotations

import hashlib
import struct
from functools import cache
from pathlib import Path

import numpy as np

from . import showaudio, soundtrack as st, spu

LAUGH, DOINK, CLICK = 732, 733, 734
TIE = 12
PAYOFF = 735                 # T406: the finishing "wah-wah-wah-waaah" on FF7's trombone, with the SPU reverb
LAUGH_SLOT = 127
SOURCE = "references/audio/sitcom-laughter-cc0.mp3"
TROMBONE = 33                # INSTR.DAT slot (mod/music/voices.toml), resident in SPU RAM for every song


def payoff() -> bytes:
    """Mikola, 2026-11-19: "the second hit on mic drop should have some different sound effect, like more of a wah
    sound/pay off with reverb indicating the final attack". The sad-trombone payoff on FF7's own trombone (no new
    sample): three short notes that each bend down a semitone (B-flat, A, A-flat), then a long G that sags three
    semitones with a vibrato, reverb on (0xC2) so it rings out. Fits the trailing padding of EFFECT.ALL."""
    wah = lambda note: bytes([0xA4, 0x28, 0xFF, note * 11 + 2, 13 * 11 + 4])        # bend -1 over 40 ticks; 48 + rest 12
    return (bytes([0xC2, 0xA1, TROMBONE, 0xA5, 4, 0xA8, 0x7F, 0xAD, 0x25, 0xB2, 0x10])
            + wah(10) + wah(9) + wah(8)
            + bytes([0xB4, 0x18, 0x08, 0x30, 7 * 11 + 0, 0xA4, 0xC0, 0xFD, TIE * 11 + 0]))   # G 192, then tied 192 sagging -3


def sequence(instrument: int, volume: int = 90, octave: int = 6, note: int = 0) -> bytes:
    if not 0 <= instrument < 128 or not 0 <= volume < 128 or not 0 <= note < 12:
        raise ValueError("invalid comedy sound voice")
    return bytes([0xC3, 0xA1, instrument, 0xA5, octave, 0xA8, volume, note * 11, 0xA0])


def effect_table(original: bytes, voices: dict[int, bytes], doubled: frozenset = frozenset()) -> bytes:
    """Use trailing padding for two-channel SFX; preserve the fixed load size. Each id has two channel offsets
    (SCUS 0x8002A6C4); the second normally points at the first's end (silence). An id in `doubled` plays its
    sequence on both channels: the same notes on two voices, twice as loud (T411: the payoff over the music)."""
    data = bytearray(original)
    cursor = len(original.rstrip(b"\xff"))
    for sid, code in sorted(voices.items()):
        if not 732 <= sid < 1024 or data[sid*4:sid*4+4] != b"\xff"*4:
            raise ValueError(f"sound effect {sid} is not a free slot")
        at = cursor-4096
        if at+len(code)+1 >= 65535:
            raise ValueError("sound-effect offset table exhausted")
        struct.pack_into("<HH", data, sid*4, at, at if sid in doubled else at+len(code))
        end = cursor+len(code)+1
        if end > len(original):
            raise ValueError("sound-effect padding exhausted; keep the loaded file size")
        data[cursor:end] = code+b"\xa0"
        cursor = end
    return bytes(data)


@cache
def _laughter(path: str, digest: str) -> bytes:
    pcm = showaudio.decode(Path(path), rate=8000)
    pcm = np.clip(pcm*32767, -32768, 32767).astype(np.int16)
    return spu.encode(pcm)


def bank(all_file: bytes, dat_file: bytes, laugh: bytes) -> tuple[bytes, bytes]:
    """Repack custom samples and update aliases, including older preview builds.

    Native samples and instrument entries 0-92 remain byte-for-byte intact.
    Instrument indices of every music voice remain unchanged.
    """
    addr, raw = spu.bank(all_file)
    if not addr <= st.BANK_AT <= addr+len(raw):
        raise ValueError("comedy cues require the installed music bank")
    instruments = spu.instruments(dat_file)
    samples = st.samples()
    if st.FIRST_SLOT+len(samples) >= LAUGH_SLOT:
        raise ValueError("no reserved laughter instrument")
    old = {instruments[st.FIRST_SLOT+i].addr: (i, s) for i, s in enumerate(samples)}
    data = bytearray(raw[:st.BANK_AT-addr])
    replacements = {}
    for i,s in enumerate(samples):
        start = addr+len(data)
        loop = start+(s.loop//28)*16 if s.loop is not None else start+16
        replacements[i] = (start, loop, st.pitch_table(s))
        data += st.encoded(s)
    dat = bytearray(dat_file)
    from . import spellgags
    for slot in range(st.FIRST_SLOT, LAUGH_SLOT):
        ins = instruments[slot]
        if ins is None or slot == spellgags.FART_SLOT:      # its own sample, carried over below
            continue
        if ins.addr not in old:
            raise ValueError(f"unrecognized custom music instrument {slot}")
        i,_ = old[ins.addr]
        start,loop,pitch = replacements[i]
        root = instruments[st.FIRST_SLOT+i]
        table = [round(p*new/base) for p,new,base in zip(ins.pitch,pitch,root.pitch)]
        dat[slot*64:(slot+1)*64] = spu.Instrument(start,loop,ins.adsr,table).pack()
    start = addr+len(data)
    data += laugh
    if instruments[spellgags.FART_SLOT] is not None:
        # the spell gags' sample (spellgags.install_bank) sat in the repacked region: append it again
        fart = addr+len(data)
        data += spellgags.fart_adpcm()
        dat[spellgags.FART_SLOT*64:(spellgags.FART_SLOT+1)*64] = spu.Instrument(
            fart, fart+spu.BLOCK, spellgags.FART_ADSR, spellgags.FART_PITCH).pack()
    if addr+len(data) > st.BANK_LIMIT:
        raise ValueError(f"comedy audio exceeds SPU sample budget by {addr+len(data)-st.BANK_LIMIT} bytes")
    adsr = bytes([0,15,15,127,16,1,3,3])
    pitch = [round(4096*8000/44100*2**(n/12)) for n in range(12)]
    dat[LAUGH_SLOT*64:(LAUGH_SLOT+1)*64] = spu.Instrument(start,start+16,adsr,pitch).pack()
    return spu.pack_bank(addr,bytes(data)), bytes(dat)


def apply(disc, base, mod: Path) -> list[str]:
    path = mod.parent/SOURCE
    if not path.exists():
        return []
    fx = base.read("SOUND/EFFECT.ALL")
    current = disc.read("SOUND/EFFECT.ALL")
    dat = disc.read("SOUND/INSTR.DAT")
    expected = sequence(LAUGH_SLOT)
    offset = struct.unpack_from("<H",current,LAUGH*4)[0]
    ours = current[4096+offset:4096+offset+len(expected)] == expected
    if dat[LAUGH_SLOT*64:LAUGH_SLOT*64+8] != bytes(8) and not ours:
        raise ValueError("laughter instrument 127 is already occupied")
    laugh = _laughter(str(path),hashlib.sha256(path.read_bytes()).hexdigest())
    all_file,dat_file = bank(disc.read("SOUND/INSTR.ALL"),dat,laugh)
    names = st.default_slots()
    sounds = effect_table(fx,{LAUGH:expected,DOINK:sequence(names["doink"],100),
                              CLICK:sequence(names["dead"],95,7),PAYOFF:payoff()},
                          doubled=frozenset({PAYOFF}))
    for name,new in (("INSTR.ALL",all_file),("INSTR.DAT",dat_file),("EFFECT.ALL",sounds)):
        if disc.read("SOUND/"+name) != new:
            disc.replace("SOUND/"+name,new,"Snap comedy sound cues")
    return [f"comedy sounds {LAUGH}-{PAYOFF}; laughter {len(laugh)} sample bytes"]
