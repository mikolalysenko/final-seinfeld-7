"""Hear a score without booting the game (T097: the studio's riff tester).

Plays a `mod/music/*.score` the way `fs7.soundtrack` compiles it, from the
same sounds: the samples cut from the show (`fs7.showaudio`) and FF7's own
instruments decoded from the disc's INSTR.ALL, at the pitches their INSTR.DAT
tables give (an AKAO note plays table[note] * 2^(octave - 6) / 4096 times the
sample's rate, the SPU's own rule). Voice choice, kit entries, expression,
doubling and pan follow `soundtrack.compile`. The envelopes are approximations
of the SPU's ADSR (measured points: sustain rate 0x2B silent in ~74 ms, 0x3D
in ~1.7 s; release 9 ~23 ms) and there is no reverb, so the emulator
(`fs7 music ingame`, the studio's "in game" button) stays the reference.
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass

import numpy as np

from . import music, soundtrack as st, spu

SR = 44100


@dataclass
class Sound:
    pcm: np.ndarray             # float, the raw sample data (played at pitch / 4096 * 44.1 kHz)
    loop: int | None
    adsr: bytes
    table: list[int]            # INSTR.DAT pitch values C..B for AKAO octave 6


def _attack(ar: int) -> float:
    return 0.0 if ar <= 0x10 else 0.0015 * 2 ** ((ar - 0x10) / 4)


def _sustain(sr: int) -> float | None:
    """Seconds a linear-decrease sustain takes to fall silent (None = held)."""
    return None if sr >= 0x7F else 0.074 * 2 ** ((sr - 0x2B) / 4)


def _release(rr: int) -> float:
    return max(0.004, 0.023 * 2 ** ((rr - 9) / 2))


class Sampler:
    def __init__(self, disc=None):
        self.ours: dict[int, Sound] = {}
        slots = st.default_slots()
        for s in st.samples():
            self.ours[slots[s.name]] = Sound(s.pcm * 0.9 * s.gain, s.loop, s.adsr, st.pitch_table(s))
        self.slots = slots
        self._bank = None
        self._dat = None
        if disc is not None:
            self._bank = spu.bank(disc.read("SOUND/INSTR.ALL"))
            self._dat = spu.instruments(disc.read("SOUND/INSTR.DAT"))
        self._ff7: dict[int, Sound] = {}

    def sound(self, slot: int) -> Sound | None:
        if slot in self.ours:
            return self.ours[slot]
        if slot in self._ff7:
            return self._ff7[slot]
        if self._bank is None or slot >= len(self._dat) or self._dat[slot] is None:
            return None
        addr, data = self._bank
        ins = self._dat[slot]
        start = ins.addr - addr
        end = start
        while end + 16 <= len(data):
            end += 16
            if data[end - 15] & spu.ONE_SHOT_END:      # flag bit 0: last block
                break
        blob = data[start:end]
        loops = any(blob[b + 1] & 0x02 for b in range(0, len(blob), 16))
        loop = (ins.loop - ins.addr) // 16 * spu.PER_BLOCK if loops and ins.loop >= ins.addr else None
        snd = Sound(spu.decode(blob).astype(np.float64) / 32768, loop, ins.adsr, ins.pitch)
        self._ff7[slot] = snd
        return snd

    def _note(self, snd: Sound, key: int, octave: int, hold: float, gain: float,
              env: tuple[int, int, int] | None) -> np.ndarray:
        step = snd.table[key % 12] * 2.0 ** (octave - 6) / 4096
        ar, sr, rr = env or (snd.adsr[0], snd.adsr[3], snd.adsr[4])
        rel = _release(rr)
        n = int((hold + rel) * SR)
        pos = np.arange(n) * step
        L = len(snd.pcm)
        if snd.loop is not None and snd.loop < L - 1:
            over = pos >= L - 1
            pos[over] = snd.loop + (pos[over] - snd.loop) % (L - 1 - snd.loop)
        else:
            pos = pos[pos < L - 1]
        if not len(pos):
            return np.zeros(0)
        i = pos.astype(int)
        f = pos - i
        y = snd.pcm[i] * (1 - f) + snd.pcm[i + 1] * f
        t = np.arange(len(y)) / SR
        e = np.ones(len(y))
        ta = _attack(ar)
        if ta > 0:
            e = np.minimum(e, t / ta)
        ts = _sustain(sr)
        if ts:
            e *= np.clip(1 - t / ts, 0, 1)
        k = int(hold * SR)
        if k < len(e):
            e[k:] *= np.clip(1 - (t[k:] - hold) / rel, 0, 1)
        return y * e * gain

    def render(self, score: music.Score, voices: dict[str, st.Voice] | None = None, tail: float = 1.5) -> np.ndarray:
        """Stereo float audio of one pass through the score (loops not repeated)."""
        voices = voices if voices is not None else {}
        out = np.zeros((int((score.duration + tail) * SR) + 1, 2))
        ending_safe = score.name in {"end-credits"}
        kit_map = {**st.KIT, **(st.ENDING_KIT if ending_safe else {})}
        kit_sounds = {sym: (name if isinstance(name, int) else self.slots[name], key, vol)
                      for sym, (name, key, vol) in kit_map.items()}
        for tr in score.tracks:
            inst = tr.play_as or tr.instrument
            level = tr.vol                        # doubling (vol > 1.4) = two channels at vol / 2
            ang = (tr.pan + 1) * np.pi / 4
            pan = np.array([np.cos(ang), np.sin(ang)]) * np.sqrt(2)
            env = None
            if inst in voices:
                v = voices[inst]
                base = self.sound(v.slot)
                if base is not None:
                    env = (v.attack if v.attack is not None else base.adsr[0],
                           v.sustain if v.sustain is not None else base.adsr[3],
                           v.release if v.release is not None else base.adsr[4])
            for n in tr.notes:
                if tr.instrument == "kit":
                    slot, key, vol = kit_sounds[n.kit]
                    octave, k = divmod(key, 12)
                    gain = vol * 110 * level * n.vel / 127 / 127
                    hold = 0.25 * 60 / score.bpm_at_bar(0)
                    e2 = None
                else:
                    try:
                        slot, k, octave = st._voice(inst, n, self.slots, voices)
                    except st.ImportError_:
                        continue
                    gain = 110 * level * n.vel / 127 / 127
                    hold = max(0.01, score.seconds(n.start + n.length) - score.seconds(n.start))
                    e2 = env if (inst in voices and n.slot is None) else None
                snd = self.sound(slot)
                if snd is None:
                    continue
                y = self._note(snd, k, octave, hold, gain, e2)
                a = int(score.seconds(n.start) * SR)
                b = min(len(out), a + len(y))
                if b > a:
                    out[a:b] += y[:b - a, None] * pan
        return np.tanh(out * 0.39) * 0.95          # in-game level (measured against fs7 music ingame)


def wav_bytes(audio: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()
