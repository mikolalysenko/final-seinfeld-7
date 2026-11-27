"""Use Kramer's party model and human animations for the Midgar specimen."""
from dataclasses import replace

from .. import lzss
from ..midgar import specimen_fields
from . import lod
from .importer import Report
from .psx import PARTY_FILES, Animation, ModelFile


# The lab director plays slices (e.g. 29–59 of clip 5). Each substitute has
# exactly the original clip's duration. YOUGAN2 supplies the prone, jump and
# crouch poses.
CLIPS = {
    "BLIN68_2": ["prone", "prone", "prone", "walk", "stand", "jump", "stand", "crouch", "crouch"],
    "BLIN67_3": ["prone"],
    "BLIN67_2": ["prone", "rise", "stand", "crouch", "stand"],
    "BLIN70_2": ["stand"],
    "BLIN70_3": ["crouch"],
    "BLIN1": ["stand"],
    "MDS5_5": ["stand", "walk", "crouch"],
}


def resample(a: Animation, n: int, hold: int | None = None) -> Animation:
    """`a` stretched to `n` frames (nearest frame), or its frame `hold` held for `n` frames."""
    def src(k: int) -> int:
        if hold is not None:
            return min(hold, a.frames - 1)
        return min(a.frames - 1, k * a.frames // n)
    idx = [src(k) for k in range(n)]
    out = replace(a, channels=list(a.channels), translations=list(a.translations))
    out.frames = n
    out.translations = [[t[i] for i in idx] for t in a.translations]
    out.rotations = [bytes(r[i] for i in idx) for r in a.rotations]
    out.tail = b""
    return out


def rise(a: Animation, red: Animation) -> Animation:
    """`a` (a lying pose held) with the root's height following Red XIII's rise, ending where `a` lies."""
    flag, *vals = a.channels[0]
    ry = [red.pose(f)[0][1][1] for f in range(red.frames)]
    base = a.pose(0)[0][1][1]
    track = [base + y - ry[-1] for y in ry]
    out = replace(a, channels=list(a.channels), translations=list(a.translations))
    if flag & 0x20:                                  # ty already animated: overwrite its track
        out.translations[vals[4]] = track
    else:                                            # add a track for ty
        out.translations.append(track)
        ch = list(a.channels[0])
        ch[0] = flag | 0x20
        ch[5] = len(out.translations) - 1
        out.channels[0] = tuple(ch)
    return out


def bind(bsx_raw, dat_raw, name, donor, party):
    bsx = ModelFile.parse(bsx_raw)
    index, = [i for i, model in enumerate(bsx.models) if model.character == 5]
    specimen = bsx.models[index]
    human = party[7].models[0]
    forest, = [m for m in donor.models if m.character == 7]
    clips = CLIPS.get(name, [])
    if len(clips) != len(specimen.animations):
        raise ValueError(f"{name}: expected {len(clips)} specimen clips, found {len(specimen.animations)}")
    native = [party[7].animations[i] for i in human.animations]
    extra = [donor.animations[i] for i in forest.animations]
    poses = {"stand": (native[0], None), "walk": (native[1], None),
             "prone": (extra[0], 0), "rise": (extra[0], None),
             "jump": (extra[1], None), "crouch": (extra[2], 8)}
    for slot, (index_anim, pose) in enumerate(zip(specimen.animations, clips), start=3):
        original = bsx.animations[index_anim]
        source, held = poses[pose]
        sub = resample(source, original.frames, held)
        if slot == 3 and name == "BLIN68_2":
            sub = rise(sub, original)
        bsx.animations[index_anim] = sub
    header = bytearray(specimen.header)
    header[:4] = forest.header[:4]  # face, BCX character and scale; retain the map lighting
    specimen.header = bytes(header)
    bsx.buffer = lod.runtime_buffer(bsx, party)
    dat = bytearray(dat_raw)
    at, _ = lod._section7(dat_raw)
    rec = at + 4 + 8 * index
    dat[rec:rec + 4] = bytes((forest.face, len(human.bones), len(human.parts),
                              len(human.animations) + len(clips)))
    dat[rec + 7] = 7
    return bsx.build(), bytes(dat)


def apply(lib, result, mod):
    fields = specimen_fields(mod)
    if not fields:
        return

    def raw(path):
        if path in result.files:
            return result.files[path]
        if path in lib.overrides:
            return lib.overrides[path]
        return lzss.decompress(lib.disc.read(path))

    party = {k: ModelFile.parse(raw(f"FIELD/{n}.BCX")) for k, n in PARTY_FILES.items()}
    donor = ModelFile.parse(raw("FIELD/YOUGAN2.BSX"))
    for name in fields:
        bsx, dat = f"FIELD/{name}.BSX", f"FIELD/{name}.DAT"
        result.files[bsx], result.files[dat] = bind(raw(bsx), raw(dat), name, donor, party)
    result.reports.append(Report("Kramer in Midgar", notes=[", ".join(fields)]))
