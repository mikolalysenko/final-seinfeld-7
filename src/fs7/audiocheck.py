"""Checks on the soundtrack (T102): fast ones for `fs7 check`, a slow loudness pass.

Fast (`lint`, run by `fs7 check`): every cue parses, has a song id, compiles
(<= 16 channels) and fits where it is stored; the samples cut from the show fit
the free SPU RAM and loop on whole blocks; FF7 voices name real slots with a
known reference octave, and the end credits stay off slots 53-91 (INSTR2.ALL's
header aims it there; the ending was not seen loading it, T137, so this is
caution); no note asks the SPU for more than its
0x3FFF pitch ceiling (it would play flat) and no slap note is stretched more
than an octave from its sample; the per-map swaps find their song in each map;
unused phrases and silent tracks are flagged.

Slow (`loudness`, `make audio-check`): every cue and the FF7 track it sits next
to, recorded through the game's sound driver; active-level RMS and peak, with a
warning when a cue is more than 6 dB off its neighbour. Report in
out/<branch>/audio-check/.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from . import config, music, showaudio, soundtrack as st, spu

# Bytes a cue can take where FF7 keeps the song it replaces (files with fixed sizes;
# the inn's 500 is the field copies' own size, which keeps 32 maps' layouts).
ROOM = {"fanfare": 2420, "game-over": 1952, "nap": 500, "end-credits": 13524}
ENDING_CUES = {"end-credits"}
ENDING_SAFE = 52                    # INSTR2.ALL's header: SPU 0x38560-0x75A40 (slots 53-91). Not seen loaded in the
                                    # ending (base disc 3, headless through the logo; T137): kept as caution
SPU_MAX = 0x3FFF


def _disc():
    path = config.base_bin(1)
    if not config.readable(path, timeout=4.0):
        return None
    from .disc import Disc
    return Disc.open(path)


def _phrases_used(text: str) -> set[str]:
    body = "\n".join(line.split("#", 1)[0] for line in text.splitlines() if not line.lstrip().startswith("phrase "))
    return set(re.findall(r"[A-Za-z][\w-]*", body))


def lint(mod: Path | None = None, disc=None) -> tuple[list[str], list[str]]:
    mod = mod or config.MOD
    problems: list[str] = []
    warnings: list[str] = []
    own_disc = disc is None
    disc = disc or _disc()
    try:
        _lint(mod, disc, problems, warnings)
    finally:
        if own_disc and disc is not None:
            disc.close()
    return problems, warnings


def _lint(mod: Path, disc, problems: list[str], warnings: list[str]) -> None:
    folder = mod / "music"
    # samples
    have_samples = False
    try:
        smp = st.samples()
        have_samples = True
    except showaudio.RefError as e:
        warnings.append(f"music samples not checked: {e}")
    except FileNotFoundError as e:
        warnings.append(f"music samples not checked: {e}")
    if have_samples:
        used = sum(len(st.encoded(s)) for s in smp)
        if st.BANK_AT + used > st.BANK_LIMIT:
            problems.append(f"mod/music/samples.toml: {used} bytes of samples, {st.BANK_LIMIT - st.BANK_AT} free in SPU RAM")
        for s in smp:
            if s.loop is not None and (s.loop % spu.PER_BLOCK or (len(s.pcm) - s.loop) % spu.PER_BLOCK):
                problems.append(f"mod/music/samples.toml [{s.name}]: loop not on whole ADPCM blocks")
    # voices
    voices = st.load_voices(mod)
    for v in voices.values():
        if not 0 <= v.slot < st.FIRST_SLOT:
            problems.append(f"mod/music/voices.toml [{v.name}]: slot {v.slot} is not one of FF7's (0-{st.FIRST_SLOT - 1})")
        elif v.slot not in st.FF7_REF:
            problems.append(f"mod/music/voices.toml [{v.name}]: no measured reference octave for slot {v.slot}")
        elif v.octave != 6 - st.FF7_REF[v.slot]:
            problems.append(f"mod/music/voices.toml [{v.name}]: octave {v.octave}, the slot's table says {6 - st.FF7_REF[v.slot]}")
    if not have_samples:
        return
    slots = st.default_slots()
    tables = {slots[s.name]: st.pitch_table(s) for s in smp}
    roots = {s.name: s.base for s in smp if s.pitched}
    if disc is not None:
        dat = spu.instruments(disc.read("SOUND/INSTR.DAT"))
        tables.update({i: ins.pitch for i, ins in enumerate(dat[:st.FIRST_SLOT]) if ins is not None})
    songs = {}
    if disc is not None:
        try:
            songs = st.ff7_songs(disc, st.imports_needed(mod) | {int(w["song"]) for w in st.load_mapsongs(mod)},
                                 config.WORK / "cache")
        except Exception as e:                          # noqa: BLE001 - a lint must not crash the gate
            warnings.append(f"FF7 songs for import tracks not read: {e}")
    elif st.imports_needed(mod):
        warnings.append("base disc not readable: blended cues checked without their FF7 parts")
    for path in music.score_paths(folder):
        where = f"mod/music/{path.name}"
        text = path.read_text(encoding="utf-8")
        try:
            sc = music.parse(text, path.stem, folder)
        except music.ScoreError as e:
            problems.append(f"{where}: {e}")
            continue
        used_words = _phrases_used(text)
        for name in sc.phrases:
            if name not in used_words:
                warnings.append(f"{where}: phrase {name!r} is never used")
        for tr in sc.tracks:
            if tr.source is None and not tr.notes:
                warnings.append(f"{where}: track [{tr.name}] has no notes")
        if songs:
            try:
                sc = st.imported(sc, songs)
            except st.ImportError_ as e:
                problems.append(f"{where}: {e}")
                continue
        try:
            raw = st.compile(sc, st.song_id(mod, path.stem), slots, voices)
        except st.ImportError_ as e:
            problems.append(f"{where}: {e}")
            continue
        room = ROOM.get(path.stem)
        if room is not None and len(raw) > room:
            problems.append(f"{where}: {len(raw)} bytes, only {room} fit where FF7 keeps the song it replaces")
        for w in st.load_mapsongs(mod):
            if w["cue"] == path.stem and int(w["song"]) in songs and len(raw) > len(songs[int(w["song"])].encode()):
                warnings.append(f"{where}: {len(raw)} bytes, bigger than song {w['song']}: the maps in mapsongs.toml grow")
        akao_song = st.akao.Song.parse(raw)
        ins_used = {o.args[0] for o in akao_song.code() if o.code == 0xA1}
        for blk in akao_song.blocks:
            if blk.kind == "drums":
                for i in range(0, len(blk.data), 5):
                    if blk.data[i:i + 5] != bytes(5):
                        ins_used.add(blk.data[i])
        if path.stem in ENDING_CUES:
            bad = sorted(i for i in ins_used if ENDING_SAFE < i < st.FIRST_SLOT)
            if bad:
                problems.append(f"{where}: FF7 instrument slots {bad} may be overwritten during the ending (INSTR2.ALL; use 0-{ENDING_SAFE})")
        _pitch_lint(where, akao_song, tables, roots, slots, warnings)
    # per-map swaps
    if disc is not None:
        places = st.song_places(disc, config.WORK / "cache")
        for w in st.load_mapsongs(mod):
            have = {p[6:-4] for p, _ in places.get(int(w["song"]), []) if p.startswith("FIELD/")}
            for m in w["maps"]:
                if m.upper() not in have:
                    warnings.append(f"mod/music/mapsongs.toml: {m} holds no song {w['song']} (nothing to swap there)")


def _pitch_lint(where: str, song, tables: dict[int, list[int]], roots: dict[str, float],
                slots: dict[str, int], warnings: list[str]) -> None:
    """Walk each channel: the SPU pitch of every note (table[note] * 2^(octave - 6))."""
    by_slot = {v: k for k, v in slots.items()}
    flat, stretched = set(), set()
    for ch in range(len(song.channels)):
        for e in song.timeline(ch).events:
            if e.kind != "note" or e.drum or e.instrument is None or e.key is None:
                continue
            table = tables.get(e.instrument)
            if table is None:
                continue
            octave, note = divmod(e.key, 12)
            p = table[note] * 2.0 ** (octave - 6)
            if p > SPU_MAX:
                flat.add((e.instrument, e.key))
            name = by_slot.get(e.instrument)
            if name in roots and name != "dead":
                hz = 1046.502 * 2 ** ((e.key - 72) / 12)        # our tables: AKAO key k sounds MIDI k + 12
                if abs(12 * math.log2(hz / roots[name])) > 12.5:
                    stretched.add((name, e.key))
    for ins, key in sorted(flat):
        warnings.append(f"{where}: instrument {ins} at AKAO key {key} needs SPU pitch over 0x3FFF and plays flat")
    for name, key in sorted(stretched):
        warnings.append(f"{where}: '{name}' played more than an octave from its sample (AKAO key {key}); "
                        "another sample in its group would sound truer")


# -- slow: loudness against FF7's own tracks ------------------------------------------------
# cue -> the FF7 song it replaces or sits next to (recorded from the base disc's sequence)
NEIGHBOUR = {"fanfare": 47, "nap": 58, "game-over": 59, "susan": 13, "end-credits": 47}
STING_NEIGHBOUR = 13                # stings interrupt field music; Aerith's Theme is a typical level


def _levels(pcm: bytes) -> dict:
    x = np.frombuffer(pcm, dtype="<i2").astype(float).reshape(-1, 2).mean(axis=1) / 32768
    n = 2205
    k = len(x) // n
    frames = np.sqrt((x[:k * n].reshape(k, n) ** 2).mean(axis=1))
    active = frames[frames > 10 ** (-50 / 20)]
    rms = float(np.sqrt((active ** 2).mean())) if len(active) else 0.0
    return dict(peak_db=round(20 * math.log10(max(np.abs(x).max(), 1e-9)), 1),
                active_rms_db=round(20 * math.log10(max(rms, 1e-9)), 1), active_s=round(len(active) * n / 44100, 1))


def loudness(image: Path, out: Path, mod: Path | None = None, log=print) -> dict:
    """Record every cue and its FF7 neighbour in the emulator; write report.json and report.md."""
    import wave
    mod = mod or config.MOD
    disc = _disc()
    if disc is None:
        raise RuntimeError("base disc 1 not readable")
    try:
        need = set(NEIGHBOUR.values()) | {STING_NEIGHBOUR} | st.imports_needed(mod)
        songs = st.ff7_songs(disc, need, config.WORK / "cache")
    finally:
        disc.close()
    cues = st.compiled(mod, st.default_slots(), songs)
    takes = {f"cue-{k}": v for k, v in cues.items()}
    takes.update({f"ff7-{sid}": songs[sid].encode() for sid in set(NEIGHBOUR.values()) | {STING_NEIGHBOUR}
                  if sid in songs and len(songs[sid].encode()) <= st.TITLE_ROOM})
    out.mkdir(parents=True, exist_ok=True)
    st.record_in_game(image.with_suffix(".cue"), takes, out, log=log)
    levels = {}
    for name in takes:
        with wave.open(str(out / f"{name}.wav")) as w:
            levels[name] = _levels(w.readframes(w.getnframes()))
    rows = []
    for cue in cues:
        sid = NEIGHBOUR.get(cue, STING_NEIGHBOUR)
        ref = levels.get(f"ff7-{sid}")
        me = levels[f"cue-{cue}"]
        diff = round(me["active_rms_db"] - ref["active_rms_db"], 1) if ref else None
        rows.append(dict(cue=cue, song=st.song_id(mod, cue), file=f"cue-{cue}.wav", score_sha1=st.score_sha1(mod, cue),
                         neighbour=sid, neighbour_file=f"ff7-{sid}.wav" if ref else None, **me,
                         ref_active_rms_db=ref and ref["active_rms_db"], diff_db=diff, warn=diff is not None and abs(diff) > 6))
    report = dict(image=str(image), rows=rows,
                  ff7={k: {**v, "song": int(k[4:]), "file": f"{k}.wav"} for k, v in levels.items() if k.startswith("ff7-")})
    (out / "report.json").write_text(json.dumps(report, indent=1))
    md = ["| cue | peak dB | active RMS dB | FF7 neighbour | its RMS dB | difference |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['cue']} | {r['peak_db']} | {r['active_rms_db']} | {r['neighbour']} | {r['ref_active_rms_db']} | "
                  f"{r['diff_db']}{' ⚠' if r['warn'] else ''} |")
    (out / "report.md").write_text("\n".join(md) + "\n")
    return report
