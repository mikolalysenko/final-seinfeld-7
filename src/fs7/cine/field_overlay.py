"""Field-actor visibility and physical contacts around the movies."""

from .. import fieldmusic as fm
from ..field import FieldDat, u16


def southmk_scene(f: FieldDat) -> FieldDat:
    """Align the hanging hand and preserve the live actor until the movie starts."""
    return southmk_movie_entry(southmk_hanging_contact(f))


def southmk_movie_entry(f: FieldDat) -> FieldDat:
    """Move Jerry's hide request under the black fade after SOUTHMK.

    MVCAM 0 already suppresses field models during this authored movie. Hiding
    the actor before MOVIE instead leaves an empty girder while playback loads.
    Keep the existing hide script and run it after MOVIE and its black fade.
    """
    def require(ok, reason):
        if not ok:
            raise fm.HookError("SOUTHMK2 movie entry: " + reason)

    require(f.map_name.lower() == "southmk", "wrong field")
    require(f.entity_names == ["bridge", "rail", "init", "cloud", "ballet", "tifa", "shinra", "hover", "heli"],
            "actor layout changed")
    _, _, ops = fm.script_span(f, fm.entity_index(f, "init"), 7)
    starts = [p for p in ops if f.script[p:p + 2] == bytes([0xF8, 26])]
    require(len(starts) == 1, "expected one SOUTHMK preparation")
    at = starts[0]
    original = bytes.fromhex("f8 1a 24 01 00 01 03 4b 01 04 cd 01 05 cc fb 00 f0 02 f9 6b 00 00 00 00 00 01 04 00")
    moved = original[:5] + bytes([fm.OPCODES["NOP"]]) * 3 + original[8:]
    require(f.script[at:at + len(original)] in (original, moved), "movie preparation/fade changed")
    a, b, _ = fm.script_span(f, fm.entity_index(f, "cloud"), 11)
    hide = bytes([fm.WAIT, 1, 0, fm.OPCODES["TLKON"], 1, fm.OPCODES["SOLID"], 1, 0xA4, 0, 0])
    require(f.script[a:b] == hide, "actor hide script changed")
    end = at + len(original)
    request = bytes.fromhex("01 03 4b")
    early = f.script[at + 5:at + 8] == request
    late = f.script[end:end + 3] == request
    require(early != late, "incomplete request relocation")
    if late:
        return f
    script = bytearray(f.script)
    script[at + 5:at + 8] = bytes([fm.OPCODES["NOP"]]) * 3
    result, _ = fm.insert(f._rebuild(bytes(script)), [(end, request, False)])
    problems = fm.check(result)
    require(not problems, "; ".join(problems))
    return result


def southmk_hanging_contact(f: FieldDat) -> FieldDat:
    """Put Jerry's raised hand on SMK's lower girder, including the field return.

    The existing OFST interpolates during the blast/fall. Keep its horizontal
    movement and duration, raising the final hanging pose by eight field units.
    The following authored SOUTHMK hides this live actor as before.
    """
    def require(ok, reason):
        if not ok:
            raise fm.HookError("SOUTHMK2 hand contact: " + reason)

    # SOUTHMK2.DAT retains the internal map label "southmk" on all three discs.
    require(f.map_name.lower() == "southmk", "wrong field")
    require(f.entity_names == ["bridge", "rail", "init", "cloud", "ballet", "tifa", "shinra", "hover", "heli"],
            "actor layout changed")
    cloud = fm.entity_index(f, "cloud")
    _, _, ops = fm.script_span(f, cloud, 10)
    offsets = [p for p in ops if f.script[p] == fm.OPCODES["OFST"]]
    require(len(offsets) == 1, "expected one fall offset")
    at = offsets[0]
    original = bytes.fromhex("c3 00 00 02 1a 00 f4 ff 00 00 10 00")
    patched = original[:8] + bytes([8, 0]) + original[10:]
    require(f.script[at:at + 12] in (original, patched), "fall offset changed")
    require(f.script[at + 12:at + 22] == bytes.fromhex("ba 0a 01 bd 00 10 00 ba 0b 01"),
            "fall/hang animation sequence changed")
    if f.script[at:at + 12] == patched:
        return f
    script = bytearray(f.script)
    script[at:at + 12] = patched
    result = f._rebuild(bytes(script))
    problems = fm.check(result)
    require(not problems, "; ".join(problems))
    return result


def white2_vision(f: FieldDat) -> FieldDat:
    """Hide WHITE2's party and Poppie during WH2E2; restore under the exit fade.

    Request the current party slots, not every playable character. Priority zero
    interrupts the actors' idle loops; priority seven leaves Poppie visible.
    Asynchronous party requests also work when a party slot is empty. Two field
    ticks allow the tiny VISI/RET scripts to finish before movie playback.
    """
    def require(ok, reason):
        if not ok:
            raise fm.HookError("WHITE2 vision: " + reason)

    require(f.map_name.lower() == "white2", "wrong field")
    cl = fm.entity_index(f, "cl")
    _, _, ins = fm.script_span(f, cl, 3)
    starts = [p for p in ins if f.script[p:p + 2] == bytes([0xF8, 56])]
    require(len(starts) == 1, "expected one WH2E2 preparation")
    start = starts[0]
    movies = [p for p in ins if p > start and f.script[p] == 0xF9]
    require(len(movies) == 1, "expected one movie playback")
    restores = [p + 2 for p in ins if p > movies[0] and f.script[p:p + 2] == bytes([0xFB, 1])]
    require(len(restores) == 1, "expected camera restoration after the movie")
    restore = restores[0]
    players, npcs = [], []
    for entity in range(f.script[2]):
        _, _, init = fm.script_span(f, entity, 0)
        if any(f.script[p] == 0xA1 for p in init):
            (players if any(f.script[p] == 0xA0 for p in init) else npcs).append(entity)
    require(cl == 3 and players == list(range(3, 12)) and npcs == [12], "actor layout changed")

    def control(slot, visible):
        return bytes([0xA4, visible, 0x04, 1, slot, 0x04, 2, slot,
                      0x01, npcs[0], slot, 0x24, 2, 0])

    hide, show = control(30, 0), control(31, 1)
    entries = fm.entry_points(f.script)
    actors = players + npcs
    hidden = f.script[start - len(hide):start] == hide
    shown = f.script[restore:restore + len(show)] == show
    if hidden or shown:
        require(hidden and shown, "incomplete visibility patch")
        require(all(f.script[entries[e][slot]:entries[e][slot] + 3] == bytes([0xA4, visible, 0])
                    for e in actors for slot, visible in ((30, 0), (31, 1))), "visibility scripts changed")
        return f
    require(all(entries[e][29] == entries[e][30] == entries[e][31] for e in actors),
            "visibility script slots are occupied")
    for _, _, ops in fm.decoded(f.script):
        require(not any(1 <= f.script[p] <= 6 and f.script[p + 2] & 31 in (30, 31) for p in ops),
                "visibility script slots are referenced")
    f, locations = fm.insert(f, [(u16(f.script, 4), bytes([0xA4, 0, 0, 0xA4, 1, 0]), False)])
    script = bytearray(f.script)
    table = fm._entry_table(script)
    for entity in actors:
        for slot, offset in ((30, locations[0]), (31, locations[0] + 3)):
            at = table + 64 * entity + 2 * slot
            script[at:at + 2] = offset.to_bytes(2, "little")
    f = f._rebuild(bytes(script))
    f, _ = fm.insert(f, [(start, hide, True), (restore, show, True)])
    problems = fm.check(f)
    require(not problems, "; ".join(problems))
    return f
