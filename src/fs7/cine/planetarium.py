"""Fit the live planetarium passenger to the shooting-star camera in BUGIN1C."""

import numpy as np

from .. import fieldmusic as fm
from ..field import FieldDat
from ..fieldmodel.proportions import Body
from ..fieldmodel.psx import ModelFile


def _eyes(party: ModelFile, room: ModelFile):
    passenger = room.models[2]
    # The ordinary party slot draws BALLET.BCX and its first three animations.
    # A map-local budget variant carries all the geometry and slots itself.
    local = bool(passenger.bones)
    actor = Body.of(room, passenger) if local else Body.of(party, party.models[0])
    vertices = actor.verts[actor.bone == 3]
    if not len(vertices) or actor.bones[3][1] != 2:
        raise ValueError("BUGIN1C passenger head changed")
    heights = []
    for slot in (7, 8):
        block = room.animations[passenger.animations[slot if local else slot - 3]]
        matrices = actor.globals_(block)[:, 3]
        vertical = matrices[:, 1, :3] @ vertices.T + matrices[:, 1, 3:4]
        # The upper quarter of the rendered head is a stable brow mark for
        # both sculpts, even as the shoulders come up and the face turns.
        heights.extend(np.percentile(vertical, 25, axis=1))
    return np.asarray(heights)


def fit(
    field: FieldDat, stock_party: bytes, stock_room: bytes, party: bytes, room: bytes
) -> FieldDat:
    """Adjust only BALLET.7's temporary movie offset, preserving its reset."""
    old = _eyes(ModelFile.parse(stock_party), ModelFile.parse(stock_room))
    new = _eyes(ModelFile.parse(party), ModelFile.parse(room))
    if new.shape != old.shape:
        raise ValueError("BUGIN1C shooting-star animation timing changed")
    lift = round(float(np.median(new - old)))
    if not lift:
        return field
    guard = bytes.fromhex("c3 00 00 00 6a 01 f6 fe ae ff 00 00")
    zero = bytes.fromhex("c3 00 00 00 00 00 00 00 00 00 00 00")
    actor = fm.entity_index(field, "BALLET")
    _, _, ops = fm.script_span(field, actor, 7)
    offsets = [pos for pos in ops if field.script[pos] == fm.OPCODES["OFST"]]
    if len(offsets) != 2:
        raise fm.HookError("BUGIN1C shooting-star marks changed")
    start, end = offsets
    moved = guard[:8] + (lift - 82).to_bytes(2, "little", signed=True) + guard[10:]
    if (
        field.script[start : start + 12] not in (guard, moved)
        or field.script[end : end + 12] != zero
        or field.script[start + 12 : start + 17] != bytes.fromhex("bc 07 26 26 01")
    ):
        raise fm.HookError("BUGIN1C passenger placement or camera pose changed")
    if field.script[start : start + 12] == moved:
        return field
    script = bytearray(field.script)
    script[start : start + 12] = moved
    return field._rebuild(bytes(script))
