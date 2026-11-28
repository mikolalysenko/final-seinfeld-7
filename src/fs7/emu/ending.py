"""The end of the game on disc 3, headless (T076): reach the ending and grab
frames of ENDING2E as the game plays it.

    uv run python -m fs7.emu.ending out/<branch>/final-seinfeld-7-disc3.cue --frames 640,1230,3045,5300

Disc 3 can't start a New Game, so `reach` starts one on disc 1 and swaps the
disc-3 image in (fs7.moviescene.new_game), warps into LAS4_0 (field 763) at
moment 1999 and presses Circle: its director plays ENDING01 (disc 3 id 25),
starts the last battle (925, Cloud and Sephiroth; Circle wins it), then runs
`MENU 00 05 00`, which sets the field request byte to 5. Request 5 is the
ending: ENDING2E (disc 3 id 29, 640 x 192), then the staff roll (T078).
No field script asks for ENDING2E, so a poked movie request (id 29 on an
idle field) is no stand-in: it never ran.

The ending plays ENDING2E with its own player, not the field's: its frame
counter is the u16 at COUNTER (the field's MVIEF counter stays put), and
`shots` saves the picture as it reaches each asked-for frame, with whether
the subtitle band is lit and which mod/movies/ENDING2E.toml line should be.

`through` (`--through`) plays on (T137): ENDING2E with its score (song 97,
from the movie's frame ~617), the staff roll (song 99, the mod's End Credits
cue) and into ENDING3E (the logo's song 96 comes after it); it logs each
song change and can record the staff roll to a WAV:

    uv run python -m fs7.emu.ending out/<branch>/final-seinfeld-7-disc3.cue --through --wav staff-roll.wav
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import ram as R

LAS4_0 = (763, -530, 186, 20, 0)
MOMENT = 1999
ENDING = 5                     # the field request byte for the ending (LAS4_0's MENU 00 05 00)
COUNTER = 0x8006E114           # u16: the ending's movie frame counter (counts ENDING2E's frames from ~140 frames
                               # after the request, 100 per 400 emulator frames; found by diffing RAM, T076)
AHEAD = 2                      # the counter runs ahead of the picture (as the field's MVIEF counter does)
STALL = 300                    # emulator frames without a new frame: the movie has stopped
SCORE, STAFF_ROLL, LOGO = 97, 99, 96   # the songs the ending plays: ENDING2E's score, the staff roll, the logo
LAST_FRAME = 7840              # ENDING2E's counter tops out at ~7,896 (base disc 3: 7,847 when its score ends)


def reach(m, limit: int = 60000) -> int:
    """From power-on to the ending's request (disc-3 image loaded in `m`).
    Returns the frames it took after the warp."""
    from .. import moviescene as MS
    from . import battle, savemap
    MS.new_game(m, 3)
    # The scene before LAS4_0 equips and unlocks the fourth limit for the duel.
    # A New Game warped past it would enter the duel with Braver.
    final_limit = {"limit_level": 4, "learned": 1 << savemap.LIMIT_SLOTS.index("4-1")}
    savemap.poke(m, savemap.Setup(moment=MOMENT, chars={0: savemap.CharSetup(0, final_limit)}))
    m.warp(*LAS4_0, limit=3000, settle=0)
    start = m.frames
    m.run_until(lambda: m.u16(battle.BATTLE_ID) == 925 and m.read(battle.CURRENT + 2, 4) == bytes.fromhex("00140600"),
                limit, buttons="circle", what="Jerry performing his fourth limit in the solo duel")
    while m.u8(R.REQUEST) != ENDING:
        if m.frames - start > limit:
            raise TimeoutError(f"no ending request in {limit} frames ({R.snapshot(m)})")
        m.run(1, "circle" if (m.frames - start) % 24 < 6 else None)
    return m.frames - start


def band_lit(frame) -> float:
    """Share of bright pixels in the subtitle band (rows 152-191 of 240)."""
    h = frame.shape[0]
    band = frame[int(h * 152 / 240):int(h * 192 / 240)].max(axis=2)
    return float((band > 150).mean())


def shots(m, frames: list[int], out: Path, lines: list[tuple[int, int]] | None = None,
          ahead: int = AHEAD) -> dict:
    """From the ending's request: run until ENDING2E's frame counter (RAM
    COUNTER) reaches each frame in `frames` + `ahead` and save the picture,
    with how lit the subtitle band is and which spec line should show.
    Raises if the counter stops (the movie stalled)."""
    out.mkdir(parents=True, exist_ok=True)
    t0 = m.frames
    stale = m.u16(COUNTER)                  # ENDING01's count until ENDING2E starts from 1
    while m.u16(COUNTER) >= stale and stale > 0:
        if m.frames - t0 > 3000:
            raise RuntimeError(f"ENDING2E did not start in 3000 frames (counter {m.u16(COUNTER)})")
        m.run(1)
    rows, last, since = [], -1, m.frames
    for k in sorted(frames):
        while m.u16(COUNTER) < k + ahead:
            m.run(1)
            c = m.u16(COUNTER)
            if c != last:
                last, since = c, m.frames
            elif m.frames - since > STALL and m.frames - t0 > 1200:
                raise RuntimeError(f"ENDING2E stopped at frame {c} (its counter has not moved for {STALL} frames)")
        p = m.shot(out / f"ENDING2E-f{k}.png")
        line = [list(ln) for ln in lines or [] if ln[0] <= k <= ln[1]]
        rows.append({"frame": k, "counter": m.u16(COUNTER), "file": p.name, "after_request": m.frames - t0,
                     "lit": round(band_lit(m.frame), 4), "line": line})
    return {"shots": rows}


def song_in_ram(m, sid: int) -> bytes | None:
    """The header (16 bytes) of the first copy of song `sid` in RAM, or None."""
    for a in m.find(b"AKAO"):
        if m.u16(a + 4) == sid:
            return m.read(a, 16)
    return None


def through(m, limit: int = 60000, record: bool = False, step: int = 30) -> dict:
    """From the ending's request: play ENDING2E, the staff roll and ENDING3E
    through. Returns the song changes [(frames after the request, COUNTER,
    song)], when the staff roll's song started and when ENDING3E did, the
    header of the staff roll's song as loaded, and (record) the staff roll's
    sound. Raises if ENDING2E's counter stops before its end (T137: the sound
    driver had crashed), if the staff roll's song never starts, or if ENDING3E
    does not follow it (the staff roll must not wait on its song: the mod's
    End Credits loops)."""
    t0 = m.frames
    songs: list[tuple[int, int, int]] = []
    last, since, top = -1, m.frames, 0
    staff = ending3 = header = None
    pcm = None
    while m.frames - t0 < limit:
        m.run(step)
        f, c, sid = m.frames - t0, m.u16(COUNTER), m.u16(R.SONG)
        if not songs or songs[-1][2] != sid:
            songs.append((f, c, sid))
            if sid == STAFF_ROLL and staff is None:
                staff, header = f, song_in_ram(m, STAFF_ROLL)
                if record:
                    m.record()
        if staff is None:                      # ENDING2E: its counter must keep moving
            top = max(top, c)
            if c != last:
                last, since = c, m.frames
            elif m.frames - since > STALL and f > 1200 and top < LAST_FRAME:
                raise RuntimeError(f"ENDING2E stopped at frame {c} (its counter has not moved for {STALL} frames; "
                                   f"songs {songs})")
        elif c < 1000:                         # the counter starts again from 1: ENDING3E
            ending3 = f
            break
    if staff is None:
        raise RuntimeError(f"the staff roll's song ({STAFF_ROLL}) never started in {limit} frames (songs {songs})")
    if record:
        pcm = m.recorded()
    if ending3 is None:
        raise RuntimeError(f"ENDING3E did not follow the staff roll within {limit} frames (songs {songs})")
    return {"songs": songs, "ending2e_top": top, "staff_roll": staff, "ending3e": ending3,
            "staff_header": header, "staff_pcm": pcm}


def main(argv: list[str] | None = None) -> int:
    import tomllib
    from .. import config
    from .boot import Machine
    p = argparse.ArgumentParser(prog="python -m fs7.emu.ending", description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("image", help="a disc-3 .cue (a build, or work/disc/ff7-disc3.cue)")
    p.add_argument("--frames", default="640,1230,3045,5300", help="ENDING2E frames to save")
    p.add_argument("--out", help="where the shots go (default out/<branch>/shots/ending)")
    p.add_argument("--through", action="store_true",
                   help="instead of shots: play ENDING2E, the staff roll and ENDING3E through, log the songs")
    p.add_argument("--wav", help="with --through: record the staff roll to this WAV")
    a = p.parse_args(argv)
    if a.out:
        out = Path(a.out)
    else:
        from ..tasks import channel
        out = config.OUT / channel() / "shots" / "ending"
    spec = config.MOD / "movies" / "ENDING2E.toml"
    lines = [tuple(x["frames"]) for x in tomllib.loads(spec.read_text()).get("subtitles", {}).get("line", [])] \
        if spec.exists() else []
    t = time.time()
    with Machine(a.image) as m:
        took = reach(m)
        print(f"ending requested {took} frames after the warp into LAS4_0", flush=True)
        if a.through:
            got = through(m, record=bool(a.wav))
            for f, c, sid in got["songs"]:
                print(f"  {f:6d} frames after the request: song {sid} (ENDING2E/3E counter {c})")
            print(f"ENDING2E to frame {got['ending2e_top']}; staff roll from {got['staff_roll']}, "
                  f"ENDING3E from {got['ending3e']} ({(got['ending3e'] - got['staff_roll']) / 60:.0f} s of staff roll); "
                  f"its song: {(got['staff_header'] or b'').hex()}")
            if a.wav:
                print(f"staff roll -> {m.save_wav(a.wav, got['staff_pcm'])}")
            print(f"{time.time() - t:.0f} s")
            return 0
        got = shots(m, [int(x) for x in a.frames.split(",")], out, lines)
    for r in got["shots"]:
        print(f"  f{r['frame']}: {out / r['file']}  (counter {r['counter']}, {r['after_request']} frames after the "
              f"request)  band lit {r['lit']}  line {r['line']}")
    (out / "ENDING2E-shots.json").write_text(json.dumps({"image": a.image, **got}, indent=1))
    print(f"{time.time() - t:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
