"""Keep Lil Jerry offstage until he joins, and stage his beach meeting after CPR."""

import struct
import tomllib

from . import dialog, fieldmusic, text
from .field import FieldDat

# These maps load Red even when he is outside the party. Group scenes use
# his entity both for acting and for signals that let the director continue.
EARLY = {"ELMINN_1": "red13", "ELMINN_2": "red13", "CONVIL_1": "red", "UJUNON1": "red"}


def wait_for_recruit(f: FieldDat, name: str) -> FieldDat:
    entities = fieldmusic.entry_points(f.script)
    scripts = entities[fieldmusic.entity_index(f, EARLY[name])]
    inserts = []
    strings = f.strings()
    red_name = text.encode("{RED XIII}", terminate=False)
    for start, _, offsets in fieldmusic.decoded(f.script):
        if start == scripts[0]:
            ret = next(o for o in offsets if f.script[o] == 0)
            # IFMEMBQ: keep the original state when recruited. Otherwise hide
            # the actor and turn off both talk and collision before init returns.
            inserts.append((ret, bytes.fromhex("cc 04 03 10 07 a4 00 7e 01 c7 01"), True))
        for o in offsets:
            s = f.script
            size = dialog.instruction_length(s, o)
            show = start in scripts and s[o:o+2] in (b"\xa4\x01", b"\x7e\x00", b"\xc7\x00")
            # Fort Condor and Junon dispatch speakers by active party. At Kalm
            # the director also speaks Red's lines from other actors' scripts.
            spoken = name.startswith("ELMINN") and s[o] == dialog.MESSAGE and red_name in strings[s[o+2]]
            if show or spoken:
                inserts.append((o, bytes((0xCC, 4, size + 1)), True))
    return fieldmusic.insert(f, inserts)[0]


def beach(f: FieldDat, lines: list[str]) -> FieldDat:
    from . import storyinserts as si
    # The old man carries Priscilla away after successful CPR, then takes the
    # party back into town. This is the last beach beat before the inn.
    leave = si.anchor(f, bytes.fromhex("60 ac 01 66 00 67 fe 94 00 88"), "oldm1")
    wake = si.anchor(f, bytes.fromhex("40 00 08"), "red")
    entities = fieldmusic.entry_points(f.script)
    actor = fieldmusic.entity_index(f, "red")
    start = entities[actor][5]
    if not start < wake or f.script[start:start+3] != bytes.fromhex("ae 04 01"):
        raise ValueError("UJUNON4: missing Red's CPR speech")
    # Red is normally a party-only model. Enable him for his arrival even with
    # a full party. He stays offstage until requested; retain the active party.
    f = si.load_party_model(f, "red", "RED")
    # On a normal CPR request he is in the roster and delivers his regular
    # line. At the reunion the old man requests the same actor before MMBUD.
    # Triangle 26 is free sand between the departing old man and Jerry. The
    # two original companion positions are both occupied with a full party.
    position = bytes.fromhex("a5 00 00") + struct.pack("<hhhH", -462, 1895, 11, 26)
    show = position + bytes.fromhex("b3 00 c4 a4 01 24 14 00 00")
    show = bytes.fromhex("cc 04 03") + bytes((0x10, len(show)+1)) + show
    strings = f.strings()
    message = bytearray((3, actor, 0xC5))
    for line in lines:
        message.extend(bytes.fromhex("50 00 12 00 0c 00 fc 00 39 00"))
        message.extend((0x40, 0, len(strings)))
        strings.append(text.encode(line, terminate=False))
    message.extend(bytes.fromhex("cd 01 04 cf 04 83 30 85 00 49 00 06 04 6c"))
    join = bytes.fromhex("cc 04 03") + bytes((0x10, len(message)+1)) + message
    init = entities[actor][0]
    ret = next(o for a, _, oo in fieldmusic.decoded(f.script) if a == init for o in oo if f.script[o] == 0)
    hide = bytes.fromhex("cc 04 03 10 07 a4 00 7e 01 c7 01")
    f = fieldmusic.insert(f, [(ret, hide, True), (start, show, True), (leave, join, True)])[0]
    return f.with_strings(strings, append=True)


def apply(builder):
    path = builder.mod / "story/lab.toml"
    if path.is_file():
        for name in EARLY:
            builder.pending_fields[name] = wait_for_recruit(builder._field(name), name)
        story = tomllib.loads(path.read_text())
        builder.pending_fields["UJUNON4"] = beach(builder._field("UJUNON4"), story["beach_lines"])
        clearing = builder._field("YOUGAN2")
        lines = clearing.strings()
        if len(lines) != 69 or len(story["forest_lines"]) != 3:
            raise ValueError("YOUGAN2: the first-meeting script expects messages 69–71")
        lines.extend(text.encode(line, terminate=False) for line in story["forest_lines"])
        builder.pending_fields["YOUGAN2"] = clearing.with_strings(lines, append=True)
