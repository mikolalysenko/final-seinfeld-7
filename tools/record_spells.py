"""Record full spell casts for Studio from a disc 1 BIN (see docs/STUDIO.md)."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from datetime import datetime, timezone

from PIL import Image

from fs7 import cameos, config, lzss, snapcode, spellfx, summons, text
from fs7.disc import Disc
from fs7.emu import battle, savemap
from fs7.emu.boot import Machine
from fs7.kernel import Kernel, decoded_texts
from fs7.tasks import channel


# Frames are measured from target confirmation. These shots show the guest
# on camera, including the two alternate performances.
CAMEO_MOMENTS = (7.2, 9.9, 13.2, 15.6, 10.7, 14.6, 11.2, 15.6, 20.8,
                 15.6, 16.2, 26.3, 26.4, 10.0, 27.6, 26.0, 9.0, 12.0)
# Seconds after target confirmation, chosen from the native effect playback.
MAGIC_MOMENTS = (
    4.3, 4.5, 4.5, 4.4, 4.1, 4.1, 4.2, 5.0, 6.4, 6.1, 6.05, 4.8, 5.4, 4.1,
    3.8, 4.3, 4.1, 4.4, 4.3, 4.8, 4.75, 5.0, 4.2, 5.2, 7.6, 5.6, 5.4,
    4.0, 4.1, 5.1, 4.0, 3.85, 5.7, 3.85, 4.2, 4.7, 4.0, 4.9, 5.8, 4.3,
    4.5, 4.5, 5.4, 5.1, 5.5, 4.45, 6.3, 7.0, 4.9, 5.0, 6.9, 5.9, 5.1, 4.3,
)
SKILL_MOMENTS = (
    4.35, 5.8, 4.45, 4.1, 4.6, 7.05, 5.3, 5.5, 4.5, 4.6, 4.4, 4.9,
    6.2, 5.05, 5.1, 5.1, 4.3, 4.3, 5.4, 5.25, 5.0, 4.25, 6.2, 14.7,
)
NATIVE_MOMENTS = dict(zip(spellfx.CASTS, MAGIC_MOMENTS + SKILL_MOMENTS, strict=True))
IDS = (*spellfx.MAGIC, *spellfx.SKILLS, *range(56, 72), 96, 97)


# The spell, the condition on the second party member, and whether it should
# still be present at the end of the shot. Esuna starts with a poisoned ally.
ALLY_EFFECTS = {5: ("Poison", False), 9: ("Small", True), 10: ("Frog", True),
                13: ("Silence", True), 14: ("Berserk", True)}
GRAVITY = {42: 1, 43: 2, 44: 3}  # quarters of the target's current HP


def select(fight, spell):
    if spell in spellfx.MAGIC:
        fight.magic(spell, target=1 if spell in ALLY_EFFECTS or spell in (7, 8) else None, who=0, wait=False)
    elif spell in spellfx.SKILLS:
        fight._command(0, "enemy-skill")
        fight.m.tap("circle", 4, 20)
        fight._goto("enemy-skill", spell - 72)
        fight.m.tap("circle", 4, 6)
        fight._target(None)
    else:
        index = {96: 0, 97: 5}.get(spell, spell - 56)
        fight.summon(index, wait=False)


def take(fight, spell, side, marks, work):
    m = fight.m
    cameo = spell not in spellfx.CASTS
    effect = {96: 16, 97: 17}.get(spell, spell - 56)
    highlight = CAMEO_MOMENTS[effect] if cameo else NATIVE_MOMENTS[spell]
    poster_frame = round(highlight * 60)
    seen = False
    poster = None
    silent = work / "video.mp4"
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", "320x240", "-r", "30", "-i", "-", "-an",
               "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "19",
               "-pix_fmt", "yuv420p", str(silent)]
    if spell == 5:
        fight.inflict(1, "Poison")
    if spell == 88:
        hp = fight.actor(0).max_hp - 100
        m.poke(battle.actor_addr(0) + battle.A_HP, struct.pack("<I", hp))
        m.poke(battle.ui_addr(0) + battle.U_HP, struct.pack("<H", hp))
    starting_hp = fight.actor(4).hp
    select(fight, spell)
    m.record()
    ending = None
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for frame in range(7800):
                m.run(1)
                if frame % 2 == 0:
                    encoder.stdin.write(cameos.same_size(m.frame, cameos.SIZE).tobytes())
                if not seen and cameo:
                    seen = m.read(summons.OVERLAY + 0xD80, 32) == marks[effect]
                if frame == poster_frame or poster is None:
                    poster = m.frame.copy()
                if ending is None and (not fight.in_battle() or fight.actor(0).atb != 0xFFFF):
                    ending = frame + 40
                if frame == ending:
                    break
            else:
                raise RuntimeError(f"cast {spell} did not end")
        finally:
            encoder.stdin.close()
    if encoder.returncode or (cameo and not seen) or frame < poster_frame:
        raise RuntimeError(f"cast {spell} did not record its expected effect")
    seconds = (frame + 1) / 60
    if spell in (7, 8):
        patient = fight.actor(1)
        if patient.dead or (spell == 8 and patient.hp != patient.max_hp):
            raise RuntimeError(f"cast {spell} did not revive its target")
    if spell in ALLY_EFFECTS:
        status, present = ALLY_EFFECTS[spell]
        if fight.actor(1).has(status) != present:
            return None
    if spell in GRAVITY and fight.actor(4).hp != starting_hp - starting_hp * GRAVITY[spell] // 4:
        return None
    if spell == 73 and not fight.actor(4).has("Small"):
        return None
    if spell == 91 and not fight.actor(4).dead:
        return None
    wav = m.save_wav(work / "audio.wav", m.recorded())
    clip = work / "cast.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(silent), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-shortest",
                    "-movflags", "+faststart", str(clip)], check=True)
    Image.fromarray(poster).save(work / "poster.jpg", quality=91)
    return seconds, highlight


def record(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    index = out / (args.side + ".json")
    manifest = args.disc.with_suffix(".json")
    build = json.loads(manifest.read_text()).get("commit") if args.side == "mod" and manifest.exists() else None
    disc = Disc.open(args.disc)
    try:
        sections = Kernel(disc.read("INIT/KERNEL.BIN")).sections
        kernel = sections[1].raw
        if args.side == "mod":
            # A graphics-only test disc can still have the retail spell names.
            stock_names = text.decode(decoded_texts(sections[18].raw)[0]) == "Cure"
            if stock_names and config.sha1(args.disc) == config.discs()[1]["sha1"]:
                raise ValueError("select a mod disc for the mod recording")
            for name in snapcode.camera_files(disc):
                camera = lzss.decompress(disc.read(name))
                if camera[spellfx.LEGACY_BANK_OFFSET:].startswith(spellfx.LEGACY_BANK_TAG):
                    raise ValueError("this build still draws the retired spell sprites")
        marks = {key: disc.read("MAGIC/" + files[0])[0xD80:0xDA0] for key, files in summons.EFFECT_FILES.items()}
    finally:
        disc.close()
    requested = set(args.ids or IDS)
    if not requested.issubset(IDS):
        raise ValueError("unknown spell ID")
    battle.CURSORS["enemy-skill"] = 0x800F90FE
    with Machine(args.disc.with_suffix(".cue")) as m:
        m.new_game()
        m.wait_field()
        m.run(60)
        field = m.save_state()
        lessons = (73, 0xFFFFFF2C)
        # Use a vulnerable target for gravity and mixed levels for the level skills.
        special = [(324, [7, 8]), (324, list(ALLY_EFFECTS)), (300, [25, 30, *GRAVITY, 92]),
                   (336, [73]), (342, [91])]
        staged = {spell for _, members in special for spell in members}
        groups = [(324, [i for i in spellfx.CASTS if i not in staged], lessons),
                  *((formation, members, lessons) for formation, members in special),
                  (324, [*range(56, 61), *range(62, 72), 96, 97], (90,)),
                  (300, [61], (90,))]
        for formation, members, slots in groups:
            ids = [i for i in members if i in requested]
            if not ids:
                continue
            m.load_state(field)
            m.hooks.clear()
            if 7 in members or 10 in members:
                patient = savemap.CharSetup(1, {"hp": 0 if 7 in members else 222})
                savemap.poke(m, savemap.Setup(party=[0, 1], chars={1: patient}))
            hero = savemap.record(0)
            m.poke(hero + savemap.WEAPON_MATERIA, struct.pack(f"<{len(slots)}I", *slots))
            for offset in (0x2C, 0x30, 0x32, 0x38, 0x3A):
                m.poke(hero + offset, struct.pack("<H", 999))
            fight = battle.Battle(m).start(formation)
            fight.freeze_enemies()
            fight.wait_turn()
            turn = m.save_state()
            hooks = m.hooks.copy()
            for spell in ids:
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    work = Path(temp)
                    # A status spell or gravity hit can miss. Recast from the same
                    # turn at a different frame and publish a take where it lands.
                    for attempt in range(8):
                        m.load_state(turn)
                        m.hooks[:] = hooks
                        m.run(attempt * 7)
                        if spell == 96:
                            # Select the rare overlay in emulator RAM for this take only.
                            table, = m.find(kernel[:140])
                            m.poke(table + 28 * 56 + 13, b"\x10")
                        result = take(fight, spell, args.side, marks, work)
                        if result is not None:
                            seconds, highlight = result
                            break
                    else:
                        raise RuntimeError(f"cast {spell} missed its target in every take")
                    clip = work / "cast.mp4"
                    with clip.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    stem = f"{spell:02d}-{args.side}-{digest[:16]}"
                    clip.replace(out / (stem + ".mp4"))
                    (work / "poster.jpg").replace(out / (stem + ".jpg"))
                    recording = {"stem": stem, "sha256": digest, "seconds": round(seconds, 2),
                              "highlight": highlight, "build": build, "disc": args.disc.name,
                              "recorded": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                    if args.side == "mod" and spell in spellfx.CASTS:
                        recording["presentation"] = "native"
                    with index.with_suffix(".lock").open("a") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        records = json.loads(index.read_text()) if index.exists() else {}
                        records[str(spell)] = recording
                        draft = work / "index.json"
                        draft.write_text(json.dumps(records, indent=2) + "\n")
                        os.replace(draft, index)
                print(f"{args.side} {spell:02d}  {seconds:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("disc", type=Path)
    parser.add_argument("--side", required=True, choices=("mod", "original"))
    parser.add_argument("--out", type=Path, default=config.OUT / channel() / "spell-casts")
    parser.add_argument("--ids", nargs="+", type=int)
    record(parser.parse_args())
