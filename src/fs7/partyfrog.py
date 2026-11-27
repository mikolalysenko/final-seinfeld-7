"""The party's frog: the model a party member becomes under FF7's Frog status (T248).

It is not a file. `BATTLE/BATTLE.X` (gzip after an 8-byte header, loaded at
0x800A0000; byte-identical on the three discs) holds one battle-model container
(docs/FORMATS.md "Battle models") in its data, at decoded offset 0x4A50C:

    0x4A50C  u32 24, 24 x u32 section offsets
    0x4A570  section 0: the skeleton (21 bones, 14 with a mesh; 172 vertices, 134
             gouraud triangles and 76 gouraud quads: the enemy Touch Me's mesh,
             ENEMY119, vertex for vertex, in greener colours)
    0x4BE34  section 1: settings and 74 animation scripts in the party's layout
             (692 bytes; Touch Me's own has an enemy's 32)
    0x4C0E8  sections 2-23: 22 animation slots (2 of them empty)
    0x4EA48  the next table in BATTLE.X (file records): the container's hard end

17,724 bytes, and nothing moves it: the battle's start-up (0x800B3D48) loads the
address 0x800EA50C as a constant, stores it at 0x800F839C and turns the offsets of
section 1 into pointers in place; a party member with the Frog bit is drawn with
this model and these scripts in place of its own (the same for all nine: there is
no palette or texture, every polygon carries its colours). No TIM, no weapons.

Slot 15 (the "cast" clip of the magic scripts 29-31) is damaged on the disc: its
u16 frame count is missing, so the game reads the size as 4 bytes and key 2 and
plays one garbage frame. `load` repairs it (9 frames) so that every slot a script
names is a clip an importer can replace.

The mod's model is `mod/models/frog/FROG.glb` (built by
mod/graphics/source/models/potato.py; T248's shrinkage.py before it), imported onto FF7's container by the
usual battle importer (`battlemodel.import_gltf`: meshes, bone lengths, the clips
the glTF selects) and written back where FF7's was. The installed battle routines use the last 520 bytes of the
retail container, leaving 17,204 bytes for the model and all its clips together.
"""

from __future__ import annotations

import struct
from dataclasses import replace
from pathlib import Path

from . import battlecode, battlemodel as bm

MODULE = "BATTLE/BATTLE.X"
OFFSET, END = 0x4A50C, 0x4EA48
ROOM = END - OFFSET                 # 17,724 bytes: the skeleton, the scripts and every clip
ADDRESS = 0x800A0000 + OFFSET       # where the game expects it (0x800B3D48 loads this constant)
MODEL_ROOM = battlecode.CAVE - ADDRESS  # BATTLE.X runs its battle hooks in the rest of the retail slot
NAME = "FROG"
SECTIONS = 24
BONES = 21
SCRIPTS = 74                        # section 1 +0x68: one u32 per party animation script
CAST_SLOT = 15                      # the clip whose frame count the disc lacks
MOD_DIR = ("models", "frog")
# animation slot -> what the frog's scripts use it for (section 1, read with the PC battle-script notes)
SLOTS = {0: "idle", 1: "hurt", 2: "attack: crouch", 3: "attack: in the air", 4: "attack: the hit", 5: "victory",
         6: "step forward", 7: "step back", 10: "run (escape)", 11: "item", 12: "item (throw)", 13: "dodge",
         14: "cast: gather", 15: "cast: up", 16: "cast: land", 17: "jump: up", 18: "jump: down", 19: "down (KO)",
         20: "attack: after the hit", 21: "attack: back in place"}


class FrogError(ValueError):
    pass


def container(module: bytes) -> bytes:
    """FF7's container out of BATTLE.X's decoded data."""
    if len(module) < END:
        raise FrogError(f"{MODULE}: {len(module)} decoded bytes, the party frog ends at {END:#x}")
    n = struct.unpack_from("<I", module, OFFSET)[0]
    offs = struct.unpack_from(f"<{SECTIONS}I", module, OFFSET + 4)
    if n != SECTIONS or offs[0] != 4 + 4 * SECTIONS or list(offs) != sorted(offs) or offs[-1] >= ROOM:
        raise FrogError(f"{MODULE}: no battle-model container of {SECTIONS} sections at {OFFSET:#x}")
    return bytes(module[OFFSET:END])


def _repair(sec: bytes, tracks: int) -> bytes | None:
    """The cast clip with the u16 frame count the disc lacks, or None when the section is not that."""
    try:
        size, key = struct.unpack_from("<HB", sec, 0)
        clip = bm.Animation.parse(b"\0\0" + bytes(sec[:3 + size]), tracks, to_end=True)
    except (bm.ModelError, struct.error):
        return None
    return clip.encode() if key in (0, 2, 4) and clip.frames else None


def parse(blob: bytes) -> bm.BattleModel:
    """A frog container as a battle model, slot 15 repaired when it is FF7's damaged one. A container shorter
    than the room (the mod's, in a built image) ends in padding, which is not part of its last clip."""
    model = bm.BattleModel.parse(blob, NAME)
    last = model.sections[-1]
    if len(last) >= 5:
        size = 5 + struct.unpack_from("<H", last, 2)[0]
        size += -size % 4
        if last[4] in (0, 2, 4) and size < len(last) and not any(last[size:]):
            model = bm.BattleModel.parse(blob[:len(blob) - (len(last) - size)], NAME)
    i = 2 + CAST_SLOT
    if len(model.sections) > i and model.kinds[i] == "data":
        fixed = _repair(model.sections[i], len(model.skeleton.bones))
        if fixed is not None:
            model.sections[i] = fixed
            model.kinds[i] = "anim"
    return model


def load(module: bytes) -> bm.BattleModel:
    raw = container(module)
    return parse(raw[:MODEL_ROOM] if battlecode.installed(module) else raw)


def encode(model: bm.BattleModel) -> bytes:
    """The container's bytes for BATTLE.X, padded to FF7's size. Raises when it does not fit."""
    raw = model.encode()
    if len(raw) > ROOM:
        raise FrogError(f"the party frog is {len(raw)} bytes with its clips, BATTLE.X holds {ROOM} "
                        f"({len(raw) - ROOM} over): fewer polygons, shorter or quieter clips")
    if len(model.skeleton.bones) != BONES + 1:
        raise FrogError(f"the party frog has {BONES} bones, not {len(model.skeleton.bones) - 1}")
    if len(model.sections) != SECTIONS or len(model.sections[1]) < 0x68 + 4 * SCRIPTS:
        raise FrogError("the party frog's sections changed (the scripts in section 1 name its 22 clip slots)")
    return raw + b"\0" * (ROOM - len(raw))


def problems(model: bm.BattleModel) -> list[str]:
    """What the game would not play of `model` (empty: fine)."""
    out = []
    body, _, bad = model.clips()
    out += bad
    for slot, what in SLOTS.items():
        if slot not in body:
            out.append(f"animation slot {slot} ({what}) is not a clip")
    try:
        encode(model)
    except FrogError as e:
        out.append(str(e))
    return out


# -- the mod's model -------------------------------------------------------------------------------

def mod_gltf(mod: Path) -> tuple[Path | None, list[str]]:
    """mod/models/frog/<one>.glb|.gltf, and what is wrong with the folder."""
    folder = mod.joinpath(*MOD_DIR)
    if not folder.is_dir():
        return None, []
    files = sorted(p for p in list(folder.glob("*.gltf")) + list(folder.glob("*.glb")) if not p.name.startswith("."))
    if len(files) != 1:
        return None, [f"mod/{'/'.join(MOD_DIR)}: needs exactly one .gltf or .glb (has {len(files)})"]
    return files[0], []


def imported(ff7: bm.BattleModel, gltf: Path) -> tuple[bm.BattleModel, bm.ImportReport]:
    """`gltf` imported onto FF7's frog, as the build does.

    The bone lengths are the glTF's, whatever they are: the battle importer's bounds on a new length (a third to
    three times FF7's, twice the height) are there so that FF7's clips still suit the model, and the frog's
    replacement brings every clip of its own (a glTF that changes a length and keeps one of FF7's clips is
    refused). FF7's frog is 318 units tall; a person is not built on those lengths."""
    lengths, _ = bm.gltf_lengths(ff7, bm.Gltf(gltf))
    changed = {b: ln for b, ln in lengths.items() if ln != ff7.skeleton.bones[b].length}
    for b, ln in changed.items():
        if not -32768 <= ln < 0:
            raise FrogError(f"bone{b:02d}: length {ln} (FF7's bones run along -z: -1 to -32768)")
    bones = [replace(b, length=changed.get(i, b.length)) for i, b in enumerate(ff7.skeleton.bones)]
    start = replace(ff7, sections=list(ff7.sections), kinds=list(ff7.kinds),
                    skeleton=bm.Skeleton(bones, list(ff7.skeleton.layout)))
    reserve = max(0, len(start.encode()) - MODEL_ROOM)
    model, rep = bm.import_gltf(start, gltf, extra_body_bytes=reserve)
    used = len(model.encode())
    if used > MODEL_ROOM:
        raise FrogError(f"the party frog uses {used} bytes; {MODEL_ROOM} fit before the battle routines")
    if changed:
        rep.lengths = {f"bone{b:02d}": (ff7.skeleton.bones[b].length, ln) for b, ln in sorted(changed.items())}
        kept = sorted(f"anim{s:02d}" for s in start.clips()[0] if f"anim{s:02d}" not in rep.animations)
        if kept:
            raise FrogError(f"the glTF changes bone lengths ({', '.join(rep.lengths)}) and keeps FF7's "
                            f"{', '.join(kept)}: FF7's clips are for FF7's lengths, so bring every clip "
                            "(extras.fs7_animation_import)")
    return model, rep


def apply_mod(disc, mod: Path, log=print, dry_run: bool = False) -> list[str]:
    """The build step: mod/models/frog/ into BATTLE.X. Returns problems."""
    gltf, bad = mod_gltf(mod)
    if gltf is None:
        return bad
    try:
        module = disc.module(MODULE)
        ff7 = load(module)
        model, rep = imported(ff7, gltf)
        bad = problems(model)
        if bad:
            return [f"mod/{'/'.join(MOD_DIR)}: {p}" for p in bad]
        raw = encode(model)
        if battlecode.installed(module):
            raw = raw[:MODEL_ROOM]
    except (bm.ModelError, FrogError, ValueError, OSError) as e:
        return [f"mod/{'/'.join(MOD_DIR)}: {e}"]
    for w in rep.warnings:
        log(f"warning: {NAME}: {w}")
    if not dry_run:
        disc.patch_module(MODULE, OFFSET, raw, "the party's frog model (Potato)")
    return []


def base(disc_no: int = 1) -> bm.BattleModel:
    """FF7's frog from the base disc."""
    from . import config
    from .disc import Disc
    disc = Disc.open(config.base_bin(disc_no))
    try:
        return load(disc.module(MODULE))
    finally:
        disc.close()


def patch_image(img: Path, gltf: Path) -> dict:
    """Import `gltf` onto FF7's frog and write it into the disc image `img` (in place, as the build does)."""
    from .disc import Disc
    ff7 = base()                       # FF7's own, whatever the image holds (a build has the mod's already)
    d = Disc.open(img, writable=True)
    try:
        module = d.module(MODULE)
        container(module)
        model, rep = imported(ff7, gltf)
        bad = problems(model)
        if bad:
            raise FrogError("; ".join(bad))
        raw = encode(model)
        if battlecode.installed(module):
            raw = raw[:MODEL_ROOM]
        d.patch_module(MODULE, OFFSET, raw, "the party's frog model (try)")
        d.finish()
        return {"changed": rep.changed, "clips": list(rep.animations), "warnings": rep.warnings, "room": ROOM,
                "bytes": len(model.encode())}
    finally:
        d.close()


def summary(model: bm.BattleModel) -> dict:
    s = bm.summary(model)
    body, _, _ = model.clips()
    return {**s, "bytes": len(model.encode()), "room": ROOM,
            "clips": {f"anim{k:02d}": {"frames": len(a.frames), "bytes": len(model.sections[sec]), "use": SLOTS.get(k, "")}
                      for k, (sec, a) in sorted(body.items())}}


def cli(args) -> None:
    import json
    import sys

    from . import config
    if args.action == "record":
        from . import frogrec
        return frogrec.cli(args)
    try:
        ff7 = base(args.disc)
        if args.action == "info":
            print(f"{MODULE} +{OFFSET:#x} ({ADDRESS:#x} in RAM), {ROOM} bytes: FF7's")
            print(json.dumps(summary(ff7), indent=1))
            gltf, bad = mod_gltf(config.MOD)
            for p in bad:
                print(f"PROBLEM: {p}")
            if gltf is not None:
                model, rep = imported(ff7, gltf)
                print(f"mod/{gltf.relative_to(config.MOD).as_posix()}: as the build imports it")
                print(json.dumps(summary(model), indent=1))
                for p in problems(model):
                    print(f"PROBLEM: {p}")
        elif args.action == "export":
            out = Path(args.out) if args.out else config.WORK / "extract" / "battle" / NAME
            print(bm.export(ff7, out, weapon=None, glb=args.glb))
    except (FrogError, bm.ModelError) as e:
        sys.exit(f"fs7 frog: {e}")
