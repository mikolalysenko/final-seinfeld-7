"""Record the whole natural Super Nova turn in battle 924, from a disc 3 cue and its disc 1 sibling.

uv run python tools/record_postage_due.py out/task-T378/final-seinfeld-7-disc3.cue out/task-T378/cameos/postage-due/mod.mp4
For the reference use work/disc/ff7-disc3.cue and ff7.mp4 in the same output folder.
After both runs the tool makes compare.mp4 and report.json. Use --save-replay with the mod
to publish a live turn and a sheet of the boss forms from that specific build. Video and audio come only from the emulator.
"""

import argparse
import json
import struct
import subprocess
import tempfile
import time
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from fs7 import config, moviescene
from fs7.cameos import SIZE, same_size
from fs7.combat import Battles
from fs7.disc import Disc
from fs7.emu import ram
from fs7.emu.battle import A_HP, Battle, actor_addr, current_action
from fs7.emu.boot import Machine
from fs7.emu.savemap import REC
from fs7.play.library import slug
from fs7.scenario import image_key

FORMATION = 924
SUPERNOVA = 0x3BE


def boss_sheet(m, start, cast_stills, dest):
    """Photograph each Bizarro sculpt and the duel in their own formations."""
    shots = []
    for formation, frame, label in (
        (912, 520, "Bizarro  /  Take a number"),
        (916, 170, "Bizarro  /  Special delivery"),
        (920, 396, "Bizarro  /  Sephiroth Shock"),
        (925, 780, "Final duel  /  Letter opener"),
    ):
        m.core.load_state(start)
        m.hooks.clear()
        Battle(m).start(formation)
        m.run(frame)
        shots.append((label, Image.fromarray(same_size(m.frame, SIZE)).copy()))
    shots[3:3] = [("Safer  /  One wing", cast_stills[7560]),
                  ("Safer  /  Postage Due", cast_stills[330])]
    width, height = shots[0][1].size
    sheet = Image.new("RGB", (width * 3, (height + 27) * 2), (18, 22, 35))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    for i, (label, frame) in enumerate(shots):
        x, y = (i % 3) * width, (i // 3) * (height + 27)
        sheet.paste(frame, (x, y))
        draw.text((x + 8, y + height + 4), label, font=font, fill=(244, 235, 210))
    sheet.save(dest)


def record(cue, dest, save_replay=False):
    disc = Disc.open(cue.with_suffix(".bin"))
    try:
        battles = Battles(disc.read("BATTLE/SCENE.BIN"))
        title = battles.attack(SUPERNOVA)["name"]
        caster = battles.enemy(331)["name"]
    finally:
        disc.close()
    if not cue.with_name(cue.name.replace("disc3", "disc1")).is_file() or "disc3" not in cue.name:
        raise ValueError("supply a disc3.cue alongside the corresponding disc1.cue")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp, Machine(cue) as m:
        moviescene.new_game(m, 3)
        m.poke(ram.REQUEST, bytes(1))  # skip the opening movie request in the bootstrap field
        if save_replay:
            field_state = m.save_state()
        for field in ("base_hp", "hp", "max_hp"):
            m.poke(ram.CHAR_RECORDS + REC[field][0], struct.pack("<H", 9999))
        m.poke(ram.CHAR_RECORDS + REC["accessory"][0], bytes([18]))  # Ribbon for the lead-up
        battle = Battle(m).start(FORMATION)
        hp = actor_addr(0) + A_HP
        full_hp = battle.party()[0].max_hp
        for _ in range(24000):
            # Keep Jerry alive through the preceding turns. Stop touching HP once the cast begins.
            m.poke(hp, struct.pack("<I", full_hp))
            m.run(1)
            action = current_action(m)
            if action and action["actor"] == 4 and action["attack"] == SUPERNOVA:
                break
        else:
            raise RuntimeError("Safer did not cast Super Nova")
        print(f"{caster} cast {title} at frame {m.frames}", flush=True)
        if 0 not in action["targets"]:
            raise RuntimeError(f"Super Nova targeted {action['targets']}")
        silent = Path(tmp) / "picture.mp4"
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "320x240",
            "-r",
            "30",
            "-i",
            "pipe:0",
            "-vf",
            "scale=640:480:flags=neighbor",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(silent),
        ]
        if save_replay:
            state = m.save_state()
            thumb = m.shot(Path(tmp) / "start.jpg")
            start_frame = m.frames
        cast_stills = {}
        m.record()
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for i in range(9600):
                m.run(1)
                if current_action(m) != action:
                    break
                hp_after = m.u32(hp)
                if i % 2 == 0:
                    frame = same_size(m.frame, SIZE)
                    encoder.stdin.write(frame.tobytes())
                    if save_replay and i in (330, 7560):
                        cast_stills[i] = Image.fromarray(frame).copy()
            else:
                raise RuntimeError("Battle never advanced to the next turn")
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("ffmpeg could not encode the core frames")
        if i < 6000 or not battle.in_battle() or not 0 < hp_after < full_hp:
            raise RuntimeError(f"Unexpected return from the cast after {i + 1} frames, HP {hp_after}")
        audio = m.recorded()
        if not audio.any():
            raise RuntimeError("No sound from the core")
        sound = Path(tmp) / "sound.wav"
        with wave.open(str(sound), "wb") as w:
            w.setparams((2, 2, m.sample_rate, 0, "NONE", ""))
            w.writeframes(audio.astype("<i2").tobytes())
        movie = Path(tmp) / "cast.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                str(silent),
                "-i",
                str(sound),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(movie),
            ],
            check=True,
        )
        manifest = cue.with_suffix(".json")
        report = {
            "image": cue.name,
            "caster": caster,
            "attack": title,
            "attack_id": SUPERNOVA,
            "formation": FORMATION,
            "frames": i,
            "party_hp": [full_hp, hp_after],
            "next_action": current_action(m),
            "built": json.loads(manifest.read_text()).get("built") if manifest.exists() else None,
        }
        if save_replay:
            build = cue.parent.name
            sid = slug("postage-due-" + build)
            directory = config.WORK / "scenes" / "disc3"
            directory.mkdir(parents=True, exist_ok=True)
            metadata = {
                "id": sid,
                "name": "Postage Due · Super Nova",
                "note": "At the start of Safer·Newman’s turn.",
                "image": str(cue),
                "build": build,
                "frame": start_frame,
                "key": image_key(cue),
                "created": time.strftime("%Y-%m-%d %H:%M"),
                "module": "battle",
            }
            for suffix, data in [
                ("state", state),
                ("jpg", thumb.read_bytes()),
                ("json", json.dumps(metadata).encode()),
            ]:
                with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
                    f.write(data)
                Path(f.name).replace(directory / f"{sid}.{suffix}")
            report["replay"] = {"build": build, "disc": 3, "scene": "saved:3/" + sid}
        dest.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        movie.replace(dest)
        print(report, flush=True)
        if save_replay:
            boss_sheet(m, field_state, cast_stills, dest.with_name("sheet.png"))


def comparison(folder):
    """When both captures are ready, align them on action start and keep the mod's sound."""
    inputs = [folder / name for name in ("ff7.mp4", "mod.mp4")]
    if not all(p.is_file() and p.with_suffix(".json").is_file() for p in inputs):
        return
    original, mod = [json.loads(p.with_suffix(".json").read_text()) for p in inputs]
    if original["attack"] != "Super Nova" or mod["attack"] != "Postage Due":
        raise ValueError("Expected the original Super Nova and the built Postage Due")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        movie = Path(tmp) / "compare.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                str(inputs[0]),
                "-i",
                str(inputs[1]),
                "-filter_complex",
                "[0:v][1:v]hstack=shortest=1[v]",
                "-map",
                "[v]",
                "-map",
                "1:a",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "19",
                "-c:a",
                "copy",
                "-shortest",
                "-movflags",
                "+faststart",
                str(movie),
            ],
            check=True,
        )
        report = {
            "summon": "postage-due",
            "recorded": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "seconds": round(mod["frames"] / 60, 2),
            "original": original,
            "mod": mod,
            "replay": mod.get("replay"),
        }
        meta = Path(tmp) / "report.json"
        meta.write_text(json.dumps(report, indent=2) + "\n")
        movie.replace(folder / "compare.mp4")
        meta.replace(folder / "report.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cue", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--save-replay", action="store_true", help="save the live turn in the Play scene library"
    )
    args = parser.parse_args()
    record(args.cue.resolve(), args.output.resolve(), args.save_replay)
    comparison(args.output.resolve().parent)
