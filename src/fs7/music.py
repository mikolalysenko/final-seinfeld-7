"""Soundtrack cues (`mod/music/*.score`): parse, render previews, export MIDI.

A score is one cue: a few header lines, optional phrases, then tracks::

    title: Main Title
    use: title screen and New Game menu
    bpm: 112                  # "bpm: 112 9=96" switches to 96 from bar 9
    meter: 4                  # beats per bar; "meter: 4 5=2" makes bar 5 two beats
    loop: 3                   # bar the game loops back to (omit for one-shots)
    swing: 60                 # off-beat sixteenths at 60% of each eighth (the show's feel)
    include: title.score      # reuse another score's phrases

    phrase riff = E1 . . E2^ . E1 x E1 . G1 A1 . A2^ . G1 x

    [bass] slap vol=1 pan=0
    | . *2 | riff | riff*2 | E1+E2^ - - - . . . . . . . . . . . . |

Each bar (text between `|`) is split evenly among its tokens: 16 tokens are
sixteenth notes, 12 are eighth-note triplets, 8 are eighths. `(a b)` splits one
slot further. `name` expands a phrase, `bar*N` repeats a bar, and a bar of a
single `.` is a whole-bar rest.

Tokens: a pitch (`E1`, `F#2`, `Bb1`; scientific octaves, E1 = the bass's low
E), `.` rest, `-` hold the previous note, `x` dead (muted) note at the
previous pitch, `a+b` chord. Suffixes: `^` slap pop, `!` accent, `'` ghost,
`/` slide up into the note, `\\` slide down into it; in a chord
(`E1+E2^`) each note takes its own suffixes. `kit` tracks use the
letters in `KIT` instead of pitches.

`[name] import SONG:CH[,CH] [as=INST] [transpose=N]` takes FF7's own notes from the player's
disc at build time (nothing of FF7's music is stored here); `bars=`/`from=` pick bars, and
`beats=A-B[,C-D] origin=X at=N scale=F fold=LO-HI pop=NOTE len=F swing=1` re-arrange them
(which beats, where they land, double time, an octave wrap, slap pops, a length cap, the swing:
`arrange`, docs/MUSIC.md "Mashups").

Instruments are the timbres the in-game import has to supply as SPU samples:
`slap` (thumb, pop and dead notes), `kit` (snaps and mouth percussion),
`mouth` (pitched mouth pops), `brass`, `epiano`, `pad`, `sine`. The previews
here are synthesized from scratch, so nothing in them is sampled.
"""

from __future__ import annotations

import math
import re
import wave
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np

SR = 44100
PPQ = 480
INSTRUMENTS = ("slap", "kit", "mouth", "brass", "epiano", "pad", "sine")
# FF7's own voices (mod/music/voices.toml) and the synth voice that stands in
# for each in these previews; the game plays the real thing.
FF7_VOICES = {"trumpet": "brass", "horn": "brass", "trombone": "brass", "tuba": "brass", "reed": "brass",
              "bassoon": "brass", "strings": "pad", "pad": "pad", "choir": "pad", "pizz": "epiano",
              "piano": "epiano", "epiano": "epiano", "celesta": "epiano", "glock": "epiano", "harp": "epiano",
              "timpani": "brass", "clarinet": "sine", "flute": "sine", "oboe": "sine", "sine": "sine", "arp": "sine",
              "synth": "brass", "clav": "epiano", "organ": "pad", "guitar": "brass"}
KIT = {   # symbol: (description, General MIDI drum note used in .mid exports)
    "S": ("finger snap", 39),
    "s": ("soft finger snap", 39),
    "P": ("high mouth pop", 60),
    "p": ("low mouth pop", 61),
    "K": ("lip kick", 36),
    "T": ("tongue click", 75),
    "H": ("closed hi-hat", 42),
    "h": ("soft hi-hat", 42),
    "B": ("FF7 rock kick", 36),
    "N": ("FF7 rock snare", 38),
    "C": ("FF7 crash cymbal", 49),
    "R": ("FF7 hand clap / rimshot", 39),
}
GM_PROGRAM = {"slap": 36, "mouth": 115, "brass": 62, "epiano": 4, "pad": 89, "sine": 79,
              "trumpet": 56, "horn": 60, "trombone": 57, "tuba": 58, "reed": 66, "bassoon": 70, "strings": 48,
              "choir": 52, "pizz": 45, "piano": 0, "celesta": 8, "glock": 9, "harp": 46, "timpani": 47,
              "clarinet": 71, "flute": 73, "oboe": 68, "arp": 80,
              "synth": 81, "clav": 7, "organ": 18, "guitar": 30}
SLOTS = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32}   # tokens per bar; anything else is a typo
NOTE_RE = re.compile(r"^([A-G])(#|b)?(-?\d)$")
TOKEN_RE = re.compile(r"^(?P<body>[^\^!'/\\]+)(?P<mods>[\^!'/\\]*)$")
NAMES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


class ScoreError(ValueError):
    pass


@dataclass
class Note:
    start: float          # beats from the start of the cue
    length: float         # beats
    pitch: int            # MIDI note number; for kit hits the GM drum note
    vel: int              # 1..127
    art: str = ""         # "", "pop", "dead"
    slide: int = 0        # semitones the note slides in from (-2 below, +2 above)
    kit: str = ""         # kit symbol for kit tracks
    slot: int | None = None   # imported FF7 notes: the INSTR.DAT slot FF7 plays them on


@dataclass
class Track:
    name: str
    instrument: str
    vol: float = 1.0
    pan: float = 0.0
    notes: list[Note] = field(default_factory=list)
    source: tuple[int, tuple[int, ...]] | None = None   # import: (FF7 song id, its channels)
    play_as: str | None = None                          # import: play the notes on this instrument
    transpose: int = 0
    bars: int | None = None                             # import: only notes starting in bars 1..N
    first: int | None = None                            # import (from=N): only notes starting in bar N or later
    # T596: re-arranging an FF7 part without storing its notes here
    beats: tuple[tuple[float, float], ...] | None = None  # import (beats=A-B[,C-D]): only notes starting in these FF7 beats
    origin: float | None = None                         # import (origin=X): the FF7 beat that lands on bar `at` (default A)
    at: int | None = None                               # import (at=N): FF7's beat `origin` lands on bar N's downbeat
    scale: float = 1.0                                  # import (scale=F): FF7's beats last F of ours (0.5 = double time)
    fold: tuple[int, int] | None = None                 # import (fold=C2-B3): octave-fold every pitch into this range
    pop: int | None = None                              # import (pop=C3): notes at or above this pitch are slap pops
    maxlen: float | None = None                         # import (len=F): no note longer than F beats
    swing: bool = False                                 # import (swing=1): the score's swing on FF7's notes too


@dataclass
class Score:
    name: str
    title: str
    use: str
    tempo: list[tuple[int, float]]        # (bar index, bpm), bar 0 first
    meters: list[int]                     # beats in each bar
    loop: int | None                      # bar index the game loops back to
    tracks: list[Track]
    phrases: dict[str, list[str]] = field(default_factory=dict)
    swing: float = 0.5                    # share of each eighth the first sixteenth takes

    @property
    def bars(self) -> int:
        return len(self.meters)

    def bar_beat(self, bar: int) -> float:
        return float(sum(self.meters[:bar]))

    @property
    def beats(self) -> float:
        return float(sum(self.meters))

    def bpm_at_bar(self, bar: int) -> float:
        bpm = self.tempo[0][1]
        for b, t in self.tempo:
            if b <= bar:
                bpm = t
        return bpm

    def seconds(self, beat: float) -> float:
        """Wall-clock time of a beat position (tempo changes on bar lines)."""
        t, pos = 0.0, 0.0
        for bar, m in enumerate(self.meters):
            spb = 60.0 / self.bpm_at_bar(bar)
            if beat < pos + m or bar == len(self.meters) - 1:
                return t + (beat - pos) * spb
            t += m * spb
            pos += m
        return t

    @property
    def duration(self) -> float:
        return self.seconds(self.beats)

    def voices(self) -> int:
        """Most notes sounding at once (each chord note and kit hit is one
        voice): the SPU channels the cue needs in game."""
        edges = []
        for tr in self.tracks:
            for n in tr.notes:
                end = n.start + (max(n.length, 0.25) if tr.instrument != "kit" else 0.25)
                edges += [(n.start, 1), (end, -1)]
        live = best = 0
        for _, d in sorted(edges, key=lambda e: (e[0], e[1])):
            live += d
            best = max(best, live)
        return best


# --------------------------------------------------------------------------- parsing

def note_number(name: str) -> int:
    m = NOTE_RE.match(name)
    if not m:
        raise ScoreError(f"not a pitch: {name!r}")
    letter, acc, octave = m.groups()
    return 12 * (int(octave) + 1) + NAMES[letter] + {"#": 1, "b": -1, None: 0}[acc]


IMPORT_OPTIONS = ("transpose", "bars", "from", "beats", "origin", "at", "scale", "fold", "pop", "len", "swing")


def _set_option(tr: Track, k: str, v: str) -> None:
    """One `key=value` of a track line (vol/pan for any track, the rest for imports)."""
    if k in ("vol", "pan", "scale"):
        setattr(tr, k, float(v))
        if k == "scale" and tr.scale <= 0:
            raise ValueError("must be over 0")
    elif k in ("transpose", "bars", "at"):
        setattr(tr, k, int(v))
    elif k == "from":
        tr.first = int(v)
    elif k == "beats":
        ranges = []
        for part in v.split(","):
            a, _, b = part.partition("-")
            ranges.append((float(a), float(b)))
            if not ranges[-1][0] < ranges[-1][1]:
                raise ValueError("needs A-B with A < B")
        tr.beats = tuple(ranges)
    elif k == "origin":
        tr.origin = float(v)
    elif k == "fold":
        lo, _, hi = v.partition("-")
        tr.fold = (note_number(lo), note_number(hi))
        if tr.fold[1] - tr.fold[0] < 11:
            raise ValueError("the range must hold an octave")
    elif k == "pop":
        tr.pop = note_number(v)
    elif k == "len":
        tr.maxlen = float(v)
    elif k == "swing":
        tr.swing = bool(int(v))


def arrange(tr: Track, start: float, length: float, pitch: int, score: Score) -> tuple[float, float, int, str] | None:
    """Where one of FF7's notes (at FF7's beat `start`) plays in this cue under the track's
    options, as (start, length, pitch, art), or None when the options leave it out. The notes
    themselves stay on the player's disc: these are instructions for re-arranging them."""
    if tr.beats is not None:
        if not any(a <= start < b for a, b in tr.beats):
            return None
        a = tr.origin if tr.origin is not None else min(r[0] for r in tr.beats)
        base = score.bar_beat(tr.at - 1) if tr.at is not None else a
        start, length = base + (start - a) * tr.scale, length * tr.scale
    else:
        end = score.bar_beat(tr.bars) if tr.bars else score.beats
        begin = score.bar_beat(tr.first - 1) if tr.first else 0.0
        if not begin <= start < end:
            return None
        length = min(length, end - start)       # bars=/from= parts stop at their last bar
        start, length = start * tr.scale, length * tr.scale
    if not 0 <= start < score.beats:
        return None
    if tr.maxlen is not None:
        length = min(length, tr.maxlen)
    if tr.swing and score.swing != 0.5:
        end = swung(start + length, score.swing)
        start = swung(start, score.swing)
        length = end - start
    length = min(length, score.beats - start)
    pitch += tr.transpose
    if tr.fold is not None:                     # wrap round the range's whole octaves (a sweep keeps climbing
        lo, hi = tr.fold                        # through thumb and pop registers instead of piling up on top)
        span = 12 * ((hi - lo + 1) // 12)
        pitch = lo + (pitch - lo) % span
    art = "pop" if tr.pop is not None and pitch >= tr.pop else ""
    return start, length, pitch, art


def _split_bars(text: str) -> list[str]:
    return [b.strip() for b in text.split("|") if b.strip()]


def _group(tokens: list[str], where: str) -> list:
    """Nest `( ... )` groups: returns a list of tokens and sub-lists."""
    out: list = []
    stack = [out]
    for tok in tokens:
        if tok == "(":
            stack.append([])
        elif tok == ")":
            if len(stack) == 1:
                raise ScoreError(f"{where}: unbalanced ')'")
            g = stack.pop()
            stack[-1].append(g)
        else:
            stack[-1].append(tok)
    if len(stack) != 1:
        raise ScoreError(f"{where}: unbalanced '('")
    return out


def _leaves(items: list, start: float, length: float):
    step = length / len(items)
    for i, it in enumerate(items):
        if isinstance(it, list):
            if not it:
                raise ScoreError("empty ( ) group")
            yield from _leaves(it, start + i * step, step)
        else:
            yield start + i * step, step, it


def _expand(bars: list[str], phrases: dict[str, list[str]], where: str, depth: int = 0) -> list[str]:
    if depth > 8:
        raise ScoreError(f"{where}: phrases nest too deeply")
    out = []
    for bar in bars:
        n = 1
        m = re.match(r"^(.*?)\s*\*(\d+)$", bar)
        if m:
            bar, n = m.group(1).strip(), int(m.group(2))
        body = _expand(phrases[bar], phrases, where, depth + 1) if bar in phrases else [bar]
        out += body * n
    return out


def parse(text: str, name: str = "cue", base: Path | None = None) -> Score:
    header: dict[str, str] = {}
    phrases: dict[str, list[str]] = {}
    tracks: list[tuple[Track, list[str], int]] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        # comments: a line starting with '#', or ' # ...' after content ('F#2' is a note)
        s = "" if raw.lstrip().startswith("#") else re.sub(r"\s+#(\s.*)?$", "", raw).strip()
        if not s:
            continue
        if s.startswith("["):
            m = re.match(r"^\[([\w-]+)\]\s+(\w+)((?:\s+[\w:,]+(?:=[-\w.#,]+)?)*)\s*$", s)
            if not m:
                raise ScoreError(f"{name}:{lineno}: bad track line {s!r}")
            tname, inst, opts = m.groups()
            if inst not in INSTRUMENTS and inst not in FF7_VOICES and inst != "import":
                have = ", ".join(sorted(set(INSTRUMENTS) | set(FF7_VOICES)))
                raise ScoreError(f"{name}:{lineno}: unknown instrument {inst!r} (have {have}, or import)")
            tr = Track(tname, inst)
            if inst == "import":
                src = re.match(r"\s*(\d+):([\d,]+)", opts)
                if not src:
                    raise ScoreError(f"{name}:{lineno}: import needs SONG:CH[,CH...] (an FF7 song id and channels)")
                tr.source = (int(src.group(1)), tuple(int(c) for c in src.group(2).split(",")))
                opts = opts[src.end():]
                as_ = re.search(r"\bas=(\w+)", opts)
                if as_:
                    if as_.group(1) not in INSTRUMENTS and as_.group(1) not in FF7_VOICES:
                        raise ScoreError(f"{name}:{lineno}: unknown instrument {as_.group(1)!r}")
                    tr.play_as = as_.group(1)
                    opts = opts.replace(as_.group(0), "")
            for k, v in re.findall(r"(\w+)=([-\w.#,]+)", opts):
                if k not in ("vol", "pan") + IMPORT_OPTIONS or (k in IMPORT_OPTIONS and inst != "import"):
                    raise ScoreError(f"{name}:{lineno}: unknown track option {k!r}")
                try:
                    _set_option(tr, k, v)
                except ValueError as e:
                    raise ScoreError(f"{name}:{lineno}: {k}={v}: {e}") from None
            if (tr.at is not None or tr.origin is not None) and tr.beats is None:
                raise ScoreError(f"{name}:{lineno}: at=/origin= need beats=A-B (which of FF7's beats land there)")
            tracks.append((tr, [], lineno))
        elif s.startswith("|"):
            if not tracks:
                raise ScoreError(f"{name}:{lineno}: bars before any [track] line")
            tracks[-1][1].extend(_split_bars(s))
        elif s.startswith("phrase "):
            m = re.match(r"^phrase\s+([A-Za-z][\w-]*)\s*=\s*(.+)$", s)
            if not m:
                raise ScoreError(f"{name}:{lineno}: bad phrase line")
            pname, body = m.groups()
            if NOTE_RE.match(pname) or pname in KIT or pname == "x":
                raise ScoreError(f"{name}:{lineno}: phrase name {pname!r} looks like a note")
            phrases[pname] = _split_bars(body)
        elif ":" in s:
            k, v = s.split(":", 1)
            k = k.strip()
            if k == "include":
                if base is None:
                    raise ScoreError(f"{name}:{lineno}: include needs a file location")
                inc = parse((base / v.strip()).read_text(encoding="utf-8"), v.strip(), base)
                phrases = {**inc.phrases, **phrases}
            else:
                header[k] = v.strip()
        else:
            raise ScoreError(f"{name}:{lineno}: can't read {s!r}")

    if "bpm" not in header:
        raise ScoreError(f"{name}: missing 'bpm:'")
    first, *rest = header["bpm"].split()
    tempo = [(0, float(first))] + [(int(b) - 1, float(t)) for b, t in (r.split("=") for r in rest)]
    mfirst, *mrest = header.get("meter", "4").split()
    overrides = {int(b) - 1: int(m) for b, m in (r.split("=") for r in mrest)}

    expanded = [(tr, _expand(bars, phrases, f"{name} [{tr.name}]"), ln) for tr, bars, ln in tracks]
    if not expanded:
        raise ScoreError(f"{name}: no tracks")
    for tr, b, ln in expanded:
        if tr.source is not None and b:
            raise ScoreError(f"{name}:{ln}: an import track takes its notes from the disc, not from bars")
    nbars = {len(b) for tr, b, _ in expanded if tr.source is None}
    if len(nbars) != 1:
        counts = ", ".join(f"{tr.name}={len(b)}" for tr, b, _ in expanded)
        raise ScoreError(f"{name}: tracks have different bar counts ({counts})")
    total = nbars.pop()
    meters = [overrides.get(i, int(mfirst)) for i in range(total)]
    score = Score(name, header.get("title", name), header.get("use", ""), sorted(tempo), meters,
                  int(header["loop"]) - 1 if "loop" in header else None, [])
    if score.loop is not None and not 0 <= score.loop < total:
        raise ScoreError(f"{name}: loop bar {score.loop + 1} outside 1..{total}")
    if "swing" in header:
        score.swing = float(header["swing"]) / 100
        if not 0.5 <= score.swing < 0.8:
            raise ScoreError(f"{name}: swing {header['swing']} outside 50..79 (percent of an eighth)")
    for tr, bars, _ in expanded:
        if tr.source is not None:
            score.tracks.append(tr)                  # filled at build time (fs7.soundtrack.imported)
            continue
        _fill(tr, bars, score, name)
        if score.swing != 0.5:
            for n in tr.notes:
                end = swung(n.start + n.length, score.swing)
                n.start = swung(n.start, score.swing)
                n.length = end - n.start
        score.tracks.append(tr)
    score.phrases = phrases
    return score


def swung(beat: float, swing: float) -> float:
    """Swing a beat position: the off-beat sixteenth of each eighth moves from
    halfway to `swing` of the way through it (0.6 = the show's light swing)."""
    e = math.floor(beat * 2 + 1e-9) / 2
    u = beat - e
    v = u * swing / 0.25 * 0.5 if u <= 0.25 else swing * 0.5 + (u - 0.25) * (1 - swing) / 0.5
    return e + v


def _fill(tr: Track, bars: list[str], score: Score, name: str) -> None:
    current: list[Note] = []
    last_pitch = 40
    for i, bar in enumerate(bars):
        where = f"{name} [{tr.name}] bar {i + 1}"
        toks = re.findall(r"\(|\)|[^\s()]+", bar)
        items = _group(toks, where)
        if len(items) not in SLOTS:
            raise ScoreError(f"{where}: {len(items)} slots (use one of {sorted(SLOTS)}): {bar!r}")
        for start, step, tok in _leaves(items, score.bar_beat(i), float(score.meters[i])):
            if tok == "-":
                for n in current:
                    n.length += step
                continue
            current = []
            if tok == ".":
                continue
            for part in tok.split("+"):          # modifiers belong to each chord note
                m = TOKEN_RE.match(part)
                if not m:
                    raise ScoreError(f"{where}: bad token {tok!r}")
                body, mods = m.group("body"), m.group("mods")
                vel = 127 if "!" in mods else 50 if "'" in mods else 100
                if tr.instrument == "kit":
                    if body not in KIT:
                        raise ScoreError(f"{where}: kit tracks use {''.join(KIT)}, not {body!r}")
                    v = min(vel, 70) if body == "s" else vel
                    current.append(Note(start, step, KIT[body][1], v, kit=body))
                    continue
                if body == "x":
                    current.append(Note(start, step, last_pitch, vel, "dead"))
                    continue
                try:
                    pitch = note_number(body)
                except ScoreError:
                    raise ScoreError(f"{where}: bad note {body!r}") from None
                art = "pop" if "^" in mods else ""
                v = vel if vel != 100 or not art else 112
                slide = -2 if "/" in mods else 2 if "\\" in mods else 0
                current.append(Note(start, step, pitch, v, art, slide))
                last_pitch = pitch
            tr.notes += current


def load(path: Path) -> Score:
    return parse(path.read_text(encoding="utf-8"), path.stem, path.parent)


def score_paths(folder: Path) -> list[Path]:
    """List cue sources, skipping macOS resource forks on network volumes."""
    return sorted(p for p in folder.glob("*.score") if not p.name.startswith("._"))


def load_all(folder: Path) -> list[Score]:
    return [load(p) for p in score_paths(folder)]


# --------------------------------------------------------------------------- MIDI

def _vlq(n: int) -> bytes:
    out = [n & 0x7F]
    while n > 0x7F:
        n >>= 7
        out.append(0x80 | (n & 0x7F))
    return bytes(reversed(out))


def _meta(kind: int, data: bytes) -> bytes:
    return bytes([0xFF, kind]) + _vlq(len(data)) + data


def _chunk(events: list[tuple[int, int, bytes]]) -> bytes:
    body, now = b"", 0
    for tick, _, ev in sorted(events, key=lambda e: (e[0], e[1])):
        body += _vlq(tick - now) + ev
        now = tick
    body += _vlq(0) + _meta(0x2F, b"")
    return b"MTrk" + len(body).to_bytes(4, "big") + body


def to_midi(score: Score) -> bytes:
    """Type-1 SMF: a conductor track (tempo, meter, loopStart/loopEnd markers)
    and one track per score track. Kit tracks go to channel 10."""
    def tick(beat: float) -> int:
        return round(beat * PPQ)

    cond = [(0, 0, _meta(0x03, score.title.encode("latin-1", "replace")))]
    for bar, bpm in score.tempo:
        cond.append((tick(score.bar_beat(bar)), 1, _meta(0x51, round(60e6 / bpm).to_bytes(3, "big"))))
    prev = None
    for bar, m in enumerate(score.meters):
        if m != prev:
            cond.append((tick(score.bar_beat(bar)), 1, _meta(0x58, bytes([m, 2, 24, 8]))))
            prev = m
    if score.loop is not None:
        cond.append((tick(score.bar_beat(score.loop)), 2, _meta(0x06, b"loopStart")))
        cond.append((tick(score.beats), 2, _meta(0x06, b"loopEnd")))
    chunks = [_chunk(cond)]
    chan = 0
    for tr in score.tracks:
        if tr.instrument == "kit":
            ch = 9
        else:
            ch, chan = chan, chan + 1 + (chan + 1 == 9)
        ev = [(0, 0, _meta(0x03, tr.name.encode())),
              (0, 1, bytes([0xB0 | ch, 7, max(0, min(127, round(100 * tr.vol)))])),
              (0, 1, bytes([0xB0 | ch, 10, max(0, min(127, round(64 + 63 * tr.pan)))]))]
        if ch != 9:
            ev.append((0, 2, bytes([0xC0 | ch, GM_PROGRAM.get(tr.instrument, 48)])))
        for n in tr.notes:
            length = n.length if tr.instrument != "kit" else min(n.length, 0.25)
            if n.art == "dead":
                length = min(length, 0.125)
            ev.append((tick(n.start), 4, bytes([0x90 | ch, n.pitch, n.vel])))
            ev.append((max(tick(n.start) + 1, tick(n.start + length) - 1), 3, bytes([0x80 | ch, n.pitch, 0])))
        chunks.append(_chunk(ev))
    head = b"MThd" + (6).to_bytes(4, "big") + (1).to_bytes(2, "big") + len(chunks).to_bytes(2, "big") \
        + PPQ.to_bytes(2, "big")
    return head + b"".join(chunks)


# --------------------------------------------------------------------------- synthesis

def _hz(pitch: float) -> float:
    return 440.0 * 2 ** ((pitch - 69) / 12)


def _time(seconds: float) -> np.ndarray:
    return np.arange(max(1, int(seconds * SR))) / SR


def _gate(t: np.ndarray, hold: float, attack: float = 0.002, release: float = 0.05) -> np.ndarray:
    g = np.minimum(1.0, t / attack) if attack > 0 else np.ones_like(t)
    after = t > hold
    g[after] *= np.exp(-(t[after] - hold) / release)
    return g


def _noise(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n)


def _biquad(x: np.ndarray, kind: str, f0: float, q: float) -> np.ndarray:
    """RBJ cookbook biquad (only used on short one-shot sounds)."""
    w = 2 * math.pi * f0 / SR
    a = math.sin(w) / (2 * q)
    c = math.cos(w)
    if kind == "band":
        b0, b1, b2 = a, 0.0, -a
    else:  # high-pass
        b0, b1, b2 = (1 + c) / 2, -(1 + c), (1 + c) / 2
    a0, a1, a2 = 1 + a, -2 * c, 1 - a
    b0, b1, b2, a1, a2 = b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0
    y = np.zeros_like(x)
    x1 = x2 = y1 = y2 = 0.0
    for i, xi in enumerate(x):
        yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1, y2, y1 = x1, xi, y1, yi
        y[i] = yi
    return y


def _phase(freq: np.ndarray) -> np.ndarray:
    return 2 * math.pi * np.cumsum(freq) / SR


@cache
def _click(center: float, tau: float, seed: int) -> np.ndarray:
    t = _time(0.03)
    return _biquad(_noise(len(t), seed), "band", center, 1.2) * np.exp(-t / tau)


def _harmonics(ph: np.ndarray, f: float, bright: np.ndarray, tilt: float = 0.5) -> np.ndarray:
    """Band-limited harmonic stack whose brightness follows `bright` (roughly
    the harmonic number where a low-pass filter would sit)."""
    out = np.zeros_like(ph)
    norm = 0.0
    for k in range(1, max(2, min(48, int(7000 / f))) + 1):
        w = k ** -tilt * np.exp(-(k - 1) / bright) * (0.55 if k == 1 else 1.0)   # strings: weak fundamental
        out += w * np.sin(k * ph)
        norm += float(w[0]) ** 2
    return out / math.sqrt(norm)


def slap(pitch: int, hold: float, vel: int, art: str = "", slide: int = 0) -> np.ndarray:
    """Synth slap bass: a harmonic stack behind a fast filter envelope (bright
    'bwow' on the attack that closes within ~50 ms) plus a fret click. Pops
    open wider, close faster and click harder; dead notes are a muted thunk."""
    f = _hz(pitch)
    if art == "dead":
        t = _time(0.07)
        tone = _harmonics(4 * math.pi * f * t, 2 * f, 3 + 8 * np.exp(-t / 0.005)) * np.exp(-t / 0.012)
        click = np.zeros_like(t)
        c = _click(900, 0.006, 3)
        click[:len(c)] = c[:len(t)]
        return (0.6 * tone + 1.2 * click) * (vel / 127)
    pop = art == "pop"
    t = _time(hold + 0.25)
    bend = np.ones_like(t)
    if slide:
        bend = 2 ** (slide * np.clip(1 - t / 0.07, 0, 1) ** 2 / 12)
    if pop:
        bend = bend * (1 + 0.01 * np.exp(-t / 0.01))
    ph = _phase(f * bend)
    open_, rest, tau = (40.0, 9.0, 0.03) if pop else (24.0, 6.0, 0.045)
    tone = _harmonics(ph, f, rest + open_ * np.exp(-t / tau))
    decay = np.exp(-t / (0.55 if pop else 0.9))
    click = np.zeros_like(t)
    c = _click(2600 if pop else 1500, 0.005 if pop else 0.004, 1 if pop else 2)
    click[:len(c)] = c[:len(t)]
    sig = 0.8 * tone * decay + click * (0.9 if pop else 0.5)
    return sig * _gate(t, hold, 0.0015, 0.035) * (vel / 127)


@cache
def kit(symbol: str) -> np.ndarray:
    seed = ord(symbol)
    if symbol in "Ss":
        t = _time(0.16)
        body = _biquad(_noise(len(t), seed), "band", 2400, 2.2) * np.exp(-t / 0.016)
        ring = np.sin(2 * math.pi * 1750 * t) * np.exp(-t / 0.007)
        low = _biquad(_noise(len(t), seed + 1), "band", 900, 3.0) * np.exp(-t / 0.01)
        sig = 1.4 * body + 0.35 * ring + 0.5 * low
        sig *= np.minimum(1, t / 0.0006)
        return sig * (2.6 if symbol == "S" else 1.4)   # snaps sit ~4 dB under a thumbed note
    if symbol in "Pp":
        f0, f1, tau = (1400, 520, 0.035) if symbol == "P" else (820, 260, 0.045)
        return mouth_pop(f0, f1, tau)
    if symbol == "K":
        t = _time(0.3)
        ph = _phase(45 + 95 * np.exp(-t / 0.02))
        return np.tanh(1.6 * np.sin(ph) * np.exp(-t / 0.1)) * 0.9 * np.minimum(1, t / 0.002)
    if symbol == "T":
        t = _time(0.05)
        tone = np.sin(2 * math.pi * 2300 * t) * np.exp(-t / 0.004)
        hiss = _biquad(_noise(len(t), seed), "band", 3500, 2.0) * np.exp(-t / 0.003)
        return 0.6 * tone + 0.8 * hiss
    if symbol in "Hh":
        t = _time(0.12)
        return _biquad(_noise(len(t), seed), "high", 6500, 0.7) * np.exp(-t / 0.025) * (0.45 if symbol == "H" else 0.25)
    if symbol == "B":
        t = _time(0.28)
        ph = _phase(48 + 115 * np.exp(-t / 0.018))
        return np.tanh(1.8 * np.sin(ph) * np.exp(-t / 0.09)) * 1.1 * np.minimum(1, t / 0.0015)
    if symbol == "N":
        t = _time(0.22)
        snap = _biquad(_noise(len(t), seed), "band", 1800, 1.1) * np.exp(-t / 0.045)
        body = np.sin(2 * math.pi * 185 * t) * np.exp(-t / 0.025)
        return (1.1 * snap + 0.6 * body) * np.minimum(1, t / 0.001)
    if symbol == "C":
        t = _time(0.65)
        return _biquad(_noise(len(t), seed), "high", 4500, 0.6) * np.exp(-t / 0.22) * 0.55
    if symbol == "R":
        t = _time(0.14)
        return _biquad(_noise(len(t), seed), "band", 1500, 1.8) * np.exp(-t / 0.022) * 1.5
    raise ScoreError(f"no kit sound {symbol!r}")


def mouth_pop(f0: float, f1: float, tau: float) -> np.ndarray:
    """A 'plok': a sine that drops from f0 onto f1 in a few ms, then rings out."""
    t = _time(tau * 6)
    ph = _phase(f1 + (f0 - f1) * np.exp(-t / 0.006))
    puff = _biquad(_noise(len(t), int(f1)), "band", 1200, 1.5) * np.exp(-t / 0.002)
    return (np.sin(ph) * np.exp(-t / tau) + 0.15 * puff) * np.minimum(1, t / 0.001)


def mouth(pitch: int, hold: float, vel: int, art: str = "", slide: int = 0) -> np.ndarray:
    f = _hz(pitch)
    return mouth_pop(f * 2.3, f, 0.05 + min(hold, 0.4) * 0.15) * (vel / 127)


def _saw(f: float, t: np.ndarray, bright: np.ndarray, cents: float = 0.0) -> np.ndarray:
    f = f * 2 ** (cents / 1200)
    out = np.zeros_like(t)
    for k in range(1, max(2, min(40, int(9000 / f)))):
        out += np.sin(2 * math.pi * k * f * t) / k * np.exp(-(k - 1) / bright)
    return out


def brass(pitch: int, hold: float, vel: int, art: str = "", slide: int = 0) -> np.ndarray:
    f = _hz(pitch)
    t = _time(hold + 0.15)
    bright = 1 + 9 * (1 - np.exp(-t / 0.025)) * (0.55 + 0.45 * np.exp(-t / 0.2)) * (vel / 127)
    sig = 0.5 * (_saw(f, t, bright, -7) + _saw(f, t, bright, 7))
    env = np.minimum(1, t / 0.012) * (0.75 + 0.25 * np.exp(-t / 0.15))
    return 0.35 * sig * env * _gate(t, hold, 0, 0.08) * (vel / 127)


def epiano(pitch: int, hold: float, vel: int, art: str = "", slide: int = 0) -> np.ndarray:
    f = _hz(pitch)
    t = _time(hold + 0.3)
    ph = 2 * math.pi * f * t
    body = np.sin(ph + (1.1 * np.exp(-t / 0.4) + 0.1) * np.sin(ph))
    tine = np.sin(ph + 0.6 * np.exp(-t / 0.02) * np.sin(14 * ph))
    sig = (0.7 * body + 0.3 * tine) * np.exp(-t / 1.4)
    return 0.5 * sig * _gate(t, hold, 0.002, 0.12) * (vel / 127)


def pad(pitch: int, hold: float, vel: int, art: str = "", slide: int = 0) -> np.ndarray:
    f = _hz(pitch)
    t = _time(hold + 0.5)
    bright = np.full_like(t, 3.0)
    sig = 0.5 * (_saw(f, t, bright, -9) + _saw(f, t, bright, 9))
    env = np.minimum(1, t / 0.3)
    return 0.25 * sig * env * _gate(t, hold, 0, 0.35) * (vel / 127)


def sine(pitch: int, hold: float, vel: int, art: str = "", slide: int = 0) -> np.ndarray:
    t = _time(hold + 0.02)
    return 0.4 * np.sin(2 * math.pi * _hz(pitch) * t) * _gate(t, hold, 0.004, 0.006) * (vel / 127)


VOICES = {"slap": slap, "mouth": mouth, "brass": brass, "epiano": epiano, "pad": pad, "sine": sine}


def synth_of(instrument: str) -> str:
    """The preview synth voice for a score instrument (FF7 voices map to the nearest)."""
    if instrument == "import":
        return "pad"
    return instrument if instrument in VOICES or instrument == "kit" else FF7_VOICES[instrument]
LEVEL = {"slap": 0.9, "kit": 0.55, "mouth": 0.45, "brass": 0.6, "epiano": 0.55, "pad": 0.5, "sine": 0.35}


def _feedback(x: np.ndarray, d: int, g: float, allpass: bool) -> np.ndarray:
    """Comb (y = x + g·y[-d]) or Schroeder all-pass, computed d samples at a time."""
    y = np.zeros_like(x)
    for i in range(0, len(x), d):
        j = min(i + d, len(x))
        prev_y = y[i - d:j - d] if i >= d else np.zeros(j - i)
        if allpass:
            prev_x = x[i - d:j - d] if i >= d else np.zeros(j - i)
            y[i:j] = -g * x[i:j] + prev_x + g * prev_y
        else:
            y[i:j] = x[i:j] + g * prev_y
    return y


def _room(x: np.ndarray, spread: int) -> np.ndarray:
    combs = [(1557 + spread, 0.7), (1617 + spread, 0.69), (1491 + spread, 0.68), (1422 + spread, 0.67)]
    wet = sum(_feedback(x, d, g, False) for d, g in combs) / 4
    for d, g in ((225 + spread // 4, 0.6), (556 + spread // 4, 0.6)):
        wet = _feedback(wet, d, g, True)
    return np.convolve(wet, np.ones(6) / 6, mode="same")


def render(score: Score, passes: int = 2, fade: float = 2.5, reverb: float = 0.08,
           slot_voices: dict[int, str] | None = None) -> np.ndarray:
    """Stereo float preview. Looping cues play the loop section `passes` - 1
    extra times and fade out; one-shots get their reverb tail. `import` tracks
    sound only once filled from the disc (fs7.soundtrack.imported); `slot_voices`
    (INSTR.DAT slot -> FF7 voice name, mod/music/voices.toml) voices each
    imported note by the instrument FF7 plays it on, else it is a pad."""
    loops = score.loop is not None and passes > 1
    loop_sec = score.duration - score.seconds(score.bar_beat(score.loop)) if loops else 0.0
    length = score.duration + passes * loop_sec + 2.5
    mix = np.zeros((int(length * SR) + SR, 2))
    for tr in score.tracks:
        left = math.cos((tr.pan + 1) * math.pi / 4)
        right = math.sin((tr.pan + 1) * math.pi / 4)
        for n in tr.notes:
            synth = synth_of(tr.instrument)
            if n.slot is not None and slot_voices and slot_voices.get(n.slot) in FF7_VOICES:
                synth = FF7_VOICES[slot_voices[n.slot]]
            gain = tr.vol * LEVEL[synth]
            if tr.instrument == "kit":
                sig = kit(n.kit) * (n.vel / 127)
            else:
                hold = score.seconds(n.start + n.length) - score.seconds(n.start)
                sig = VOICES[synth](n.pitch, hold, n.vel, n.art, n.slide)
            starts = [score.seconds(n.start)]
            if loops and n.start >= score.bar_beat(score.loop):
                starts += [starts[0] + k * loop_sec for k in range(1, passes + 1)]
            for s in starts:
                i = int(s * SR)
                seg = sig[:max(0, len(mix) - i)] * gain
                mix[i:i + len(seg), 0] += seg * left
                mix[i:i + len(seg), 1] += seg * right
    if reverb:
        mono = mix.mean(axis=1)
        mix[:, 0] += reverb * _room(mono, 0)
        mix[:, 1] += reverb * _room(mono, 23)
    if loops:   # keep playing into the next pass while fading out
        end = int((score.duration + (passes - 1) * loop_sec + fade) * SR)
        ramp = int(fade * SR)
        mix = mix[:end]
        mix[end - ramp:] *= np.linspace(1, 0, ramp)[:, None]
    else:
        nz = np.nonzero(np.abs(mix).max(axis=1) > 1e-4)[0]
        mix = mix[:(nz[-1] + 1) if len(nz) else 1]
    # gentle limiter: the loudest 0.1 % (click transients) gets squashed by tanh
    ref = float(np.percentile(np.abs(mix), 99.9)) or 1.0
    out = np.tanh(mix * (0.9 / ref))
    return out * (0.92 / (float(np.abs(out).max()) or 1.0))


def write_wav(path: Path, audio: np.ndarray) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


# --------------------------------------------------------------------------- piano roll

def piano_roll(score: Score, px_per_beat: int = 36):
    """A PNG-ready image of the cue: one lane per track, bar lines, loop mark."""
    from PIL import Image, ImageDraw
    colors = {"slap": (232, 120, 40), "kit": (90, 160, 230), "mouth": (200, 90, 200),
              "brass": (220, 190, 40), "epiano": (90, 200, 120), "pad": (140, 140, 160), "sine": (240, 240, 240)}
    lanes = []
    for tr in score.tracks:
        if tr.instrument == "kit":
            syms = sorted({n.kit for n in tr.notes}, key=list(KIT).index)
            lanes.append((tr, syms, 12 * max(1, len(syms))))
        else:
            ps = [n.pitch for n in tr.notes] or [40]
            lanes.append((tr, (min(ps), max(ps)), 4 * (max(ps) - min(ps) + 1) + 8))
    width = int(score.beats * px_per_beat) + 80
    height = sum(h + 14 for *_, h in lanes) + 4
    img = Image.new("RGB", (width, height), (24, 24, 28))
    d = ImageDraw.Draw(img)
    x0 = 76
    for bar in range(score.bars + 1):
        x = x0 + score.bar_beat(bar) * px_per_beat if bar < score.bars else x0 + score.beats * px_per_beat
        d.line([(x, 0), (x, height)], fill=(70, 70, 80))
        if bar < score.bars:
            d.text((x + 2, 0), str(bar + 1), fill=(120, 120, 130))
    if score.loop is not None:
        x = x0 + score.bar_beat(score.loop) * px_per_beat
        d.line([(x, 0), (x, height)], fill=(80, 220, 120), width=2)
    y = 14
    for tr, info, h in lanes:
        d.text((4, y), f"{tr.name}", fill=colors[synth_of(tr.instrument)])
        for n in tr.notes:
            xa = x0 + n.start * px_per_beat
            xb = xa + max(3, (n.length if tr.instrument != "kit" else 0.2) * px_per_beat - 1)
            if tr.instrument == "kit":
                yy = y + 12 * info.index(n.kit)
                d.rectangle([xa, yy + 2, xa + 5, yy + 10], fill=colors["kit"])
                d.text((xa + 7, yy), n.kit, fill=(150, 170, 200))
            else:
                _, hi = info
                yy = y + 4 + 4 * (hi - n.pitch)
                c = colors[synth_of(tr.instrument)]
                if n.art == "pop":
                    c = (255, 210, 120)
                elif n.art == "dead":
                    c = (120, 90, 70)
                d.rectangle([xa, yy, xb, yy + 3], fill=c)
        y += h + 14
    return img
