"""Kramer's Snap! props and effect patches (T371): real things in his hands, and FF7's glare taken out.

Each `*_apply(path)` adds a look's `scratch` (callbacks and meshes reserved in the rebuilt clip container's tail),
its checked `code` patches and, where needed, `camera` edits (fs7.snapcode; docs/LIMITS.md "Solid props and
attachment callbacks"). The callbacks are elaine_props.draw_callback: they call the effect's own job first, then
draw a rigid, world-aligned mesh at one of the caster's bones; the caster index comes from a small init shim.
"""
from __future__ import annotations

import json
import struct

import cameo_kit as C
import snap_kit as K
import kramer_snaps as R
from elaine_props import BASE, draw_callback


def _base(effect: str) -> bytes:
    from fs7 import config
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        return d.read(f"MAGIC/{effect}.BIN")
    finally:
        d.close()


def _jal(address: int) -> int:
    return 0x0C000000 | ((address >> 2) & 0x3FFFFFF)


def init_shim(caster_at: int, init: int) -> bytes:
    """Store the effect init's a1 (the actual caster index) at BASE + caster_at, then run FF7's init unchanged."""
    hi, lo = (BASE + caster_at) >> 16, (BASE + caster_at) & 0xFFFF
    if lo >= 0x8000:
        hi += 1
    return struct.pack("<10I", 0x27BDFFE8, 0xAFBF0010, 0x3C010000 | hi, 0xAC250000 | lo,
                       _jal(BASE + init), 0, 0x8FBF0010, 0x27BD0018, 0x03E00008, 0)


def _lui_addiu(blob: bytes, at: int, target: int) -> bytes:
    """The `lui a0, hi; addiu a0, a0, lo` pair at `at` (checked) re-pointed at BASE + target."""
    old = struct.unpack_from("<II", blob, at)
    assert old[0] >> 16 == 0x3C04 and old[1] >> 16 == 0x2484, f"{at:#x}: not lui/addiu a0"
    a = BASE + target
    hi, lo = a >> 16, a & 0xFFFF
    if lo >= 0x8000:
        hi += 1
    return struct.pack("<II", 0x3C040000 | hi, 0x24840000 | lo)


def _code(blob: bytes, changes) -> list[dict]:
    return [{"at": hex(at), "old": blob[at:at + len(raw)].hex(), "new": raw.hex(), "about": about}
            for at, raw, about in changes]


# -- 4-1 The Kramer (SHINRA) ----------------------------------------------------------------------------------
#
# SHINRA's code is tiny (0x000-0x9F0): init 0x950 (adds the primitive-buffer reset 0x28 and the master 0x664), the
# master's steps: 40 the dark fade and the disc job (0x1E8), 85 the colour job 0x504 and the beam sound, 155 the
# hits (0x800D5774 per target), 185 the fade back and retire. Job 0x504 is the glare: for 86 steps it writes a
# colour (0xF0 + a, b, b; white, to red, back to white; data at 0xC8BC) as a full-screen tile (0x800C4FC8, which
# returns the battle's primitive cursor, 0x80163C74): the pink-red wash over the beam and the white-out after it.

SHINRA_PRIM = 0x801CC8C0             # where 0x28 leaves the effect's primitive cursor
CORD_AFTER = 13                      # the master step (about his clip's frame) his hand reaches the cord
CORD_UNTIL = 38                      # the master step he lets go of it (the disc comes up at 40)


def curtain_cord() -> bytes:
    """A gold curtain cord hanging straight down through his right hand (the prop is drawn world-aligned at the
    hand): the rope going up out of the shot, a fat tassel under his fist."""
    gold, dark = (232, 184, 60), (150, 100, 30)
    # the rope in short lengths: the PS1 sorts each polygon by its middle, and one long quad sorted behind his head
    parts = [C.tube([(0, y, 0), (0, y + 205, 0)], [14, 14], gold, sides=4, caps=False) for y in range(-1600, 40, 205)]
    parts += [C.tube([(0, 40, 0), (0, 90, 0)], [14, 22], dark, sides=6, caps=True),
              C.tube([(0, 90, 0), (0, 200, 0)], [22, 34], gold, sides=6, caps=True)]
    return bytes.fromhex(K.mesh_json(C.Soup.join(parts))["hex"])


def the_kramer_apply(path, morph: tuple[bytes, bytes]) -> None:
    blob = _base("SHINRA")
    cord = curtain_cord()
    # the container is 0xAD68..0xC878; the clip at key 2 leaves its tail free
    wrap, init, mesh_at, caster = 0xBE00, 0xBFC0, 0xC000, 0xC870
    raw = draw_callback(0x664, mesh_at, bone=R.R_HAND, actor_ptr=BASE + caster, primitive_ptr=SHINRA_PRIM,
                        flags=0x20, after=CORD_AFTER, until=CORD_UNTIL)
    shim = init_shim(caster, 0x950)
    assert wrap + len(raw) <= init and init + len(shim) <= mesh_at and mesh_at + len(cord) <= caster
    data = json.loads(path.read_text())
    data["scratch"] = [{"at": hex(at), "hex": b.hex(), "about": about} for at, b, about in [
        (wrap, raw, "the master once, then the curtain cord in his hand until the reveal"),
        (init, shim, "capture the actual caster; FF7's init unchanged"),
        (mesh_at, cord, "the gold curtain cord and its tassel"),
        (caster, bytes(4), "the caster index"),
    ]]
    data["code"] = _code(blob, [
        (8, struct.pack("<I", _jal(BASE + init)), "init through the caster shim"),
        (0x9A8, _lui_addiu(blob, 0x9A8, wrap), "the master job through the cord wrapper"),
        # Job 0x504 keeps its clock and retirement; it no longer draws its full-screen tile (0x800C4FC8 appends it
        # to the battle's primitive buffer and returns the new cursor, 0x80163C74): the cursor is read back as is.
        (0x564, struct.pack("<II", 0x3C028016, 0x8C423C74), "no full-screen white/red wash: keep the cursor"),
        (0x900, struct.pack("<I", 0x340300A5), "retire (and fade the lights back up) at 165, not 185: no dead air"),
        (0xA5C8, morph[0], "the disc job's morph, from: the portrait and the spit at its mouth"),
        (0xA998, morph[1], "the morph's target: the portrait stays, the spit flies at the enemies"),
    ])
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")


# -- 4-1 The Entrance (SHINRA; T390) ----------------------------------------------------------------------------
#
# The same file as The Kramer (above: the wash skipped, the retirement at 165, the disc job's morph tables), with a
# real door in its frame standing at his floor spot instead of the curtain cord: shut until the bang (DOOR_BANG),
# flung open after it, to the end. Two chained draw callbacks on the master (anchor mode, the spot cached on the first
# step from the caster's actor, not the target's: `_on_caster`).

def _on_caster(raw: bytes, caster_ptr: int) -> bytes:
    """draw_callback's anchor mode caches the floor spot of the actor whose index is at the job's +0x14 (a target);
    read the caster's index from `caster_ptr` (the init shim's word) instead."""
    w = list(struct.unpack("<%dI" % (len(raw) // 4), raw))
    i = w.index(0x84430014)                      # lh v1, 0x14(v0)
    assert w[i + 1:i + 6] == [0x34090B9C, 0x00690018, 0, 0, 0x00001812], [hex(x) for x in w[i:i + 6]]
    hi, lo = caster_ptr >> 16, caster_ptr & 0xFFFF
    if lo >= 0x8000:
        hi += 1
    w[i:i + 6] = [0x3C030000 | hi, 0x8C630000 | lo, 0x34090B9C, 0x00690018, 0, 0x00001812]
    return struct.pack("<%dI" % len(w), *w)


DOOR_BAND = 400                      # the door's tall parts in bands this high: the PS1 sorts each polygon by its middle,
                                     # and one 1,180-tall panel quad sorted behind his head (seen: his hair through it)


def door(swing: float, bands: bool = True) -> bytes:
    """The door in its frame, in his actor frame (y down, the floor at 0; the camera in front of him, -z): two posts
    and a lintel round the opening at (DOOR_X, DOOR_Z), the door panel hinged on its +x post, `swing` degrees open
    (0 shut; positive towards the camera, negative into the room behind it). A brass knob on one face;
    the panel is cut into DOOR_BAND-high bands (`bands`; the open one, off to the side, needs none)."""
    import math
    import numpy as np
    wood, wood_d, panel, panel_d, brass = (150, 96, 50), (100, 62, 32), (206, 160, 104), (150, 108, 64), (240, 200, 70)
    x0, z0, w, h, t = R.DOOR_X, R.DOOR_Z, R.DOOR_W, R.DOOR_H, 60
    n = max(1, round(h / DOOR_BAND)) if bands else 1
    ys = [-h * k / n for k in range(n + 1)]                  # 0 (the floor) up to -h
    parts = [C.box((x0 - w / 2 - t, -h - t, z0 - 40), (x0 - w / 2, 0, z0 + 40), wood),
             C.box((x0 + w / 2, -h - t, z0 - 40), (x0 + w / 2 + t, 0, z0 + 40), wood),
             C.box((x0 - w / 2 - t, -h - t, z0 - 40), (x0 + w / 2 + t, -h, z0 + 40), wood_d)]
    a = math.radians(swing)
    hinge = np.array([x0 + w / 2, 0.0, z0])
    along = np.array([-math.cos(a), 0.0, -math.sin(a)])      # from the hinge across the opening, swung
    thick = np.array([math.sin(a), 0.0, -math.cos(a)]) * -1
    c = [hinge + along * (w - 10) * u + thick * 22 * v for u, v in ((0, -1), (1, -1), (1, 1), (0, 1))]
    tris = []
    for k, (y0, y1) in enumerate(zip(ys, ys[1:])):
        lo = [p + np.array([0, min(y0, -8.0), 0]) for p in c]
        hi = [p + np.array([0, max(y1, -h + 8.0), 0]) for p in c]
        faces = [(lo[0], lo[1], hi[1], hi[0]), (lo[2], lo[3], hi[3], hi[2])]          # its two broad faces only
        if k == n - 1 or not bands:
            faces += [(lo[1], lo[2], hi[2], hi[1])]                                     # and the free edge once
        tris += [tr for f in faces for tr in C.quad(*[tuple(p) for p in f])]
    centre = hinge + along * w / 2 + np.array([0, -h / 2, 0])
    parts.append(C.facets(tris, panel, centre=tuple(centre)))
    knob = hinge + along * (w - 60) + np.array([0, -h * 0.45, 0])
    k = knob - thick * 34                                    # the knob on the face the camera sees (T390: the
    parts.append(C.box(tuple(k - 18), tuple(k + 18), brass))  # other face's went, SHINRA's container is full)
    return bytes.fromhex(K.mesh_json(C.Soup.join(parts))["hex"])


def the_entrance_apply(path, morph: tuple[bytes, bytes]) -> None:
    blob = _base("SHINRA")
    shut, flung = door(0), door(-110, bands=False)
    # the container is 0xAD68..0xC878; the clip's tail holds the two callbacks, the shim, the two doors, the spot
    caster, spot = 0xC870, 0xC868
    open_at = (spot - len(flung)) & ~3
    shut_at = (open_at - len(shut)) & ~3
    shim = init_shim(caster, 0x950)
    init = shut_at - len(shim)
    size = len(draw_callback(0x664, shut_at, bone=None, anchor=spot, primitive_ptr=SHINRA_PRIM, flags=0x20,
                             until=R.DOOR_BANG - 1))
    b = init - size
    a = b - size
    wa = _on_caster(draw_callback(0x664, shut_at, bone=None, anchor=spot, primitive_ptr=SHINRA_PRIM, flags=0x20,
                                  until=R.DOOR_BANG - 1), BASE + caster)
    wb = _on_caster(draw_callback(a, open_at, bone=None, anchor=spot, primitive_ptr=SHINRA_PRIM, flags=0x20,
                                  after=R.DOOR_BANG - 1), BASE + caster)
    assert a + len(wa) <= b and b + len(wb) <= init and init + len(shim) <= shut_at, (len(wa), len(wb))
    data = json.loads(path.read_text())
    data["scratch"] = [{"at": hex(at), "hex": raw.hex(), "about": about} for at, raw, about in [
        (a, wa, "the master once, then the shut door until the bang"),
        (b, wb, "the door flung open, from the bang to the end"),
        (init, shim, "capture the actual caster; FF7's init unchanged"),
        (shut_at, shut, "the door, shut, in its frame"),
        (open_at, flung, "the door, flung open into the room behind"),
        (spot, bytes(8), "his floor spot, cached on the first step"),
        (caster, bytes(4), "the caster index"),
    ]]
    data["code"] = _code(blob, [
        (8, struct.pack("<I", _jal(BASE + init)), "init through the caster shim"),
        (0x9A8, _lui_addiu(blob, 0x9A8, b), "the master job through the door callbacks"),
        (0x88C, bytes(4), "no colour job 0x504 at step 85: the full-screen white/red wash is never added"),
        (0x900, struct.pack("<I", 0x340300A5), "retire (and fade the lights back up) at 165, not 185: no dead air"),
        (0x7D8, bytes(4), "no dark fade at step 40: the arena stays lit, so the shockwave and the foes read in the "
                          "wide shots"),
        (0xA5C8, morph[0], "the disc job's morph, from: the doorway, the shockwave's rings hidden in its light"),
        (0xA998, morph[1], "the morph's target: the doorway stays, the rings fly at the enemies, growing"),
        *flatten_cue(blob),
    ])
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")


# The shockwave knocks the foes flat (T414): SHINRA's hits (master step 155) call FF7's hit routine 0x800D5774 once per
# target from 0x8D8; that call goes through a four-word wrapper that first leaves the FLAT cue for the battle's foe-pose
# engine (fs7.battlecode "Foe poses": every foe present is drawn squashed flat for 4 s, then pops back up; nothing
# the battle keeps is changed). The wrapper sits in the colour job 0x504's code, which The Entrance never adds (0x88C).
SHINRA_HITS, SHINRA_DEAD_JOB = 0x8D8, 0x504


def flatten_cue(blob: bytes) -> list[tuple[int, bytes, str]]:
    from fs7 import battlecode as B
    hit = 0x800D5774
    assert blob[SHINRA_HITS:SHINRA_HITS + 4] == struct.pack("<I", _jal(hit))
    hi, lo = B.hi_lo(B.POSE_CUE)
    wrap = B.assemble([("lui", "t0", hi), ("ori", "t1", "zero", B.FLAT), ("j", hit), ("sb", "t1", (lo, "t0"))],
                      BASE + SHINRA_DEAD_JOB)
    return [(SHINRA_DEAD_JOB, wrap, "the hits' wrapper: the FLAT cue for the foe poses, then FF7's hit routine (job "
                                    "0x504's code: never added)"),
            (SHINRA_HITS, struct.pack("<I", _jal(BASE + SHINRA_DEAD_JOB)), "each hit through the FLAT cue")]


# -- 3-1 Commando 450 (GAISHU; retired from 3-1 by T388, kept) ----------------------------------------------
#
# GAISHU's master (0x640): step 30 the ring job (0x27C: the spray ring, mesh 0x1ED4) and a dark-blue fade; steps
# 20-79 spark jobs (0x434); step 40 the pillar job (0x94: mesh 0x1320 through the render parameters at 0x3404:
# flags 0xA8, i.e. additive; +0xA the GTE depth cue, written each step; +0x12 the scale, 0x800 growing by 600 a
# step for 30 steps, then the pillar flies up 300 a step); step 80 the hits; step 100 retire. The growing additive
# pillar is the white-out. The pillar becomes Kramer's black-market shower head, solid, kept at its size, hanging
# over the foes and blasting them, turning slowly like a loose sprinkler.

def shower_head() -> dict:
    """The Commando 450 in the pillar's own frame (y down, the floor at 0; the job draws it at half size over the
    foes): a chrome riser pipe bent over into a fat shower head, its face full of nozzles, and a cone of water jets
    from the face down to the floor round the foes."""
    import math
    import numpy as np
    chrome, chrome_d, steel, nozzle = (220, 226, 236), (120, 126, 140), (170, 176, 188), (40, 44, 54)
    water, foam = (70, 150, 245), (200, 236, 255)
    top = -2700
    parts = [
        C.tube([(-900, top - 700, 0), (-860, top - 200, 0), (-200, top - 60, 0)],
               [70, 70, 90], [steel, chrome, chrome_d], sides=4, caps=False),         # the riser, bent over
        C.tube([(0, top - 160, 0), (0, top + 40, 0)], [380, 560], [chrome, chrome_d], sides=6, caps=True),  # head
        C.tube([(0, top + 40, 0), (0, top + 70, 0)], [520, 460], nozzle, sides=6, caps=True),   # the nozzle plate
    ]
    jets = 12
    for i in range(jets):
        a = 2 * math.pi * (i + 0.25) / jets
        d = np.array([math.cos(a), 0.0, math.sin(a)])
        r0, r1 = 120 + 220 * (i % 2), 900 + 300 * (i % 3)
        p0 = np.array([0.0, top + 70, 0.0]) + d * r0
        p1 = np.array([0.0, -10.0, 0.0]) + d * r1
        parts.append(C.tube([tuple(p0), tuple(p1)], [36, 70], [foam, water], sides=3, caps=False))
    soup = C.Soup.join(parts)
    return K.mesh_json(soup, note="Commando 450: chrome shower head and its water jets")


def commando_apply(path) -> None:
    blob = _base("GAISHU")
    data = json.loads(path.read_text())
    data["code"] = _code(blob, [
        (0x3408, struct.pack("<I", 0xA0), "the shower head drawn solid (no additive glow): render flags 0xA8 -> 0xA0"),
        (0x188, struct.pack("<I", 0xA5000000), "no depth-cue whitening: +0xA stays 0"),
        (0x1C4, struct.pack("<I", 0x24420000), "the pillar's scale stays 0x800: no screen-filling growth"),
        (0x1E0, struct.pack("<I", 0x24420000), "and it no longer flies up out of the shot after step 30"),
        (0xD0, struct.pack("<I", 0x00021100), "it turns slowly (step << 4, not << 7): a loose sprinkler head"),
    ])
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")


# -- 2-1 Adopt-a-Highway (GAISEI) -----------------------------------------------------------------------------
#
# The flying floor shards are meshes 0xB464 and 0xC89C (textured from the arena floor: the green crystals), drawn
# through the render parameters at 0xEDE8 and 0xEE14; jobs 0x2600.. and 0x2900.. write their +0xA (the GTE depth
# cue, which pushes flat colours to white) each step. The asphalt chunks that replace them keep their colours.

def highway_apply(path) -> None:
    blob = _base("GAISEI")
    data = json.loads(path.read_text())
    data["code"] = _code(blob, [
        (0xEDF2, b"\x00\x00", "asphalt chunks (0xC89C) without depth-cue whitening"),
        (0xEE1E, b"\x00\x00", "asphalt chunks (0xC89C, second draw) without depth-cue whitening"),
        (0x26BC, struct.pack("<I", 0xA420EDF2), "and the job keeps it 0 (sh zero)"),
        (0x29E0, struct.pack("<I", 0xA420EE1E), "and the second job too"),
    ])
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")


# -- 2-1 Coffee Table Book (GAISEI; T390) -----------------------------------------------------------------------
#
# GAISEI's init (0x322C) adds the primitive-buffer job 0x159C (the effect's cursor at GAISEI_PRIM) and the master
# 0x2F9C (registered at 0x3288; +0x1E the caster). Two chained draw callbacks on the master put the book in his right
# hand until the slam, then the coaster until he lets go. The heap (mesh 0xC89C's polygons, its vertices morphed from
# 0xB464's to 0xBDA0's over 30 steps by the job at 0x2A88) is the book on its legs (kramer_snaps.book_table); its two
# render parameter blocks (0xEDE8, 0xEE14) get bit 5 (no back-face culling) and lose the depth-cue whitening as
# Adopt-a-Highway's chunks did; the shut book on the floor (0xABEC, block 0xEDC0) is drawn solid, not additive.

GAISEI_PRIM = 0x801D6EC0
GAISEI_MASTER = 0x2F9C


def book() -> bytes:
    """The coffee table book, held by its right edge in his right fist (drawn world-aligned at the hand, so it sticks
    out to his left, +x, the cover facing the camera, -z): red cloth, cream page edges, the cover's design in
    rectangles that never overlap (kramer_snaps.book_cover)."""
    w, h, t = R.BOOK_W, R.BOOK_H, R.BOOK_T
    x0 = 30
    parts = [C.box((x0, -h / 2, -t / 2 + 6), (x0 + w, h / 2, t / 2), R.BOOK_PAGES),
             C.box((x0 - 14, -h / 2 - 10, t / 2 - 10), (x0 + w + 10, h / 2 + 10, t / 2 + 6), R.BOOK_COVER),   # back
             C.box((x0 - 24, -h / 2 - 10, -t / 2), (x0 - 4, h / 2 + 10, t / 2 + 6), R.BOOK_COVER)]           # spine
    tris = []
    cols = []
    for u0, v0, u1, v1, col in R.mosaic(R.book_cover(w + 20, h + 20), (20, 16)):
        a, b, c, d = [(x0 + w / 2 + u, -v, -t / 2 - 2) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
        tris += C.quad(a, b, c, d)
        cols += [col, col]
    parts.append(C.facets(tris, [[c] * 3 for c in cols], centre=(x0 + w / 2, 0, 400)))
    return bytes.fromhex(K.mesh_json(C.Soup.join(parts))["hex"])


def coaster() -> bytes:
    """A cork coaster pinched between his fingers, held flat: a fat disc of cork, its rim darker."""
    return bytes.fromhex(K.mesh_json(C.tube([(40, 0, 0), (40, -26, 0)], [95, 95], [(140, 100, 60), R.CORK],
                                            sides=8, caps=True))["hex"])


def coffee_table_apply(path) -> None:
    blob = _base("GAISEI")
    held, mat = book(), coaster()
    # the container is 0xD370..0xED18: its tail after the repacked clip
    caster = 0xED14
    mat_at = (caster - len(mat)) & ~3
    book_at = (mat_at - len(held)) & ~3
    init = book_at - 0x40
    b = init - 0x1D0
    a = b - 0x1D0
    wa = draw_callback(GAISEI_MASTER, book_at, bone=R.R_HAND, actor_ptr=BASE + caster, primitive_ptr=GAISEI_PRIM,
                       flags=0x20, until=R.BOOK_SLAM)
    wb = draw_callback(a, mat_at, bone=R.R_HAND, actor_ptr=BASE + caster, primitive_ptr=GAISEI_PRIM, flags=0x20,
                       after=R.BOOK_SLAM + 1, until=R.COASTER_UNTIL)
    shim = init_shim(caster, 0x322C)
    assert a + len(wa) <= b and b + len(wb) <= init and init + len(shim) <= book_at, (len(wa), len(wb))
    data = json.loads(path.read_text())
    data["scratch"] = [{"at": hex(at), "hex": raw.hex(), "about": about} for at, raw, about in [
        (a, wa, "the master once, then the book in his right hand until the slam"),
        (b, wb, "then the coaster in his hand until he sets it down"),
        (init, shim, "capture the actual caster; FF7's init unchanged"),
        (book_at, held, "the coffee table book"),
        (mat_at, mat, "the coaster"),
        (caster, bytes(4), "the caster index"),
    ]]
    data["code"] = _code(blob, [
        (8, struct.pack("<I", _jal(BASE + init)), "init through the caster shim"),
        (0x3288, _lui_addiu(blob, 0x3288, b), "the master job through the book and coaster callbacks"),
        (0xEDC4, b"\x80", "the shut book on the floor (0xABEC) drawn solid: render flags 0x88 -> 0x80"),
        (0xEDEC, b"\x20", "the book on its legs (0xC89C): both faces drawn"),
        (0xEE18, b"\x20", "and in its second draw"),
        (0xEDF2, b"\x00\x00", "the book table without depth-cue whitening"),
        (0xEE1E, b"\x00\x00", "and in its second draw"),
        (0x26BC, struct.pack("<I", 0xA420EDF2), "and the job keeps it 0 (sh zero)"),
        (0x29E0, struct.pack("<I", 0xA420EE1E), "and the second job too"),
        # job 0x25F0's last 7 steps (23-29) set the table's render flags to 8 (semi-transparent, culled) with the depth
        # cue climbing: FF7's fade-out, which left the book table as a white outline. It stays solid to the end.
        (0x26B4, struct.pack("<I", 0x34020020), "no fade-out into a white outline: render flags stay 0x20"),
    ])
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")




# -- 1-1 Karate Class (JINRAI) --------------------------------------------------------------------------------
#
# JINRAI's init (0x2B0) runs 0x1E4 per target, which adds the master 0xE0 (job +0x1C the target, +0x1E the caster;
# steps 22 and 55 the slash sprite 0x28 and its sound, 55 the hit, 70 retire). JINRAI has no meshes and no buffer
# reset of its own: its sprites go straight into the battle's buffer (cursor 0x80163C74). Three wrappers chain on
# the master: the knee-high practice dummy stands on the foe's floor spot in front of it, is knocked flat by the
# kick, and springs back up.

JINRAI_PRIM = 0x80163C74
DUMMY_DOWN, DUMMY_UP = 22, 37        # master steps: knocked flat by the kick; springs back up (into his backside)


def dummy(lying: float = 0.0) -> bytes:
    """A padded karate practice dummy on a spring and a black rubber base, knee-high to him, standing between the
    foe and him (+z is towards the party): red pad, white belt band, a round tan head. `lying` tips it away from
    him (degrees about x)."""
    import math
    import numpy as np
    red, red_d, white, tan, black, steel = (210, 40, 36), (140, 22, 22), (240, 240, 232), (230, 190, 140), (30, 30, 34), (160, 164, 172)
    a = math.radians(lying)
    rot = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    at = np.array([0.0, 0.0, 520.0])

    def tube(pts, r, c, sides=6, caps=True):
        return C.tube([tuple(rot @ np.array(p, float) + at) for p in pts], r, c, sides=sides, caps=caps)
    parts = [C.tube([tuple(at), tuple(at + (0, -30, 0))], [140, 130], black, sides=4, caps=True),          # base
             tube([(0, -30, 0), (0, -110, 0)], [22, 22], steel, sides=3, caps=False),                        # spring
             tube([(0, -110, 0), (0, -250, 0), (0, -275, 0), (0, -340, 0)], [95, 100, 100, 85],
                  [red_d, white, red, red], sides=4, caps=True),                                            # pad, belt
             tube([(0, -345, 0), (0, -450, 0)], [55, 45], tan, sides=4, caps=True)]                          # head
    return bytes.fromhex(K.mesh_json(C.Soup.join(parts))["hex"])


def _on_target(raw: bytes) -> bytes:
    """draw_callback's anchor mode reads the target from the job's +0x14; JINRAI's master keeps it at +0x1C."""
    w = list(struct.unpack("<%dI" % (len(raw) // 4), raw))
    i = w.index(0x84430014)                      # lh v1, 0x14(v0)
    w[i] = 0x8443001C
    return struct.pack("<%dI" % len(w), *w)


def _outside(raw: bytes, lo: int, hi: int) -> bytes:
    """A draw_callback made with until=lo, after=hi draws in neither range; turn its two step checks into 'draw
    unless lo < step <= hi': the first branch (step > lo: skip) becomes 'step <= lo: go straight to drawing'."""
    w = list(struct.unpack("<%dI" % (len(raw) // 4), raw))
    i = w.index(0x28620000 | (lo + 1))          # slti v0, v1, lo + 1
    assert w[i + 3] == 0x28620000 | (hi + 1) and w[i + 1] >> 16 == 0x1040 and w[i + 4] >> 16 == 0x1440
    w[i + 1] = 0x14400004                        # bne v0, zero, past the second check's delay slot
    return struct.pack("<%dI" % len(w), *w)


def _cache_on_first_step(raw: bytes, after: int) -> bytes:
    """T393 made draw_callback's anchor mode cache the floor spot on step `after` + 1 (its first drawn step); the
    standing dummy's callback draws from step 1 under `_outside`, so it must cache on step 1 as before."""
    w = list(struct.unpack("<%dI" % (len(raw) // 4), raw))
    i = w.index(0x24630000 | (-(after + 1) & 0xFFFF))       # addiu v1, v1, -(after + 1)
    w[i] = 0x2463FFFF                                        # addiu v1, v1, -1
    return struct.pack("<%dI" % len(w), *w)


def karate_apply(path) -> None:
    blob = _base("JINRAI")
    up, down = dummy(), dummy(lying=-80)
    data = json.loads(path.read_text())
    # the container is 0x3470..0x5220; its tail after the repacked clips
    spot = 0x5218
    down_at = (spot - len(down)) & ~3
    up_at = (down_at - len(up)) & ~3
    b = up_at - 0x1E0
    a = b - 0x1E0
    wa = _outside(_cache_on_first_step(_on_target(draw_callback(0xE0, up_at, bone=None, anchor=spot,
                                                                primitive_ptr=JINRAI_PRIM, flags=0x20,
                                                                until=DUMMY_DOWN, after=DUMMY_UP)), DUMMY_UP),
                  DUMMY_DOWN, DUMMY_UP)
    wb = _on_target(draw_callback(a, down_at, bone=None, anchor=spot, primitive_ptr=JINRAI_PRIM, flags=0x20,
                                  after=DUMMY_DOWN, until=DUMMY_UP))
    assert a + len(wa) <= b and b + len(wb) <= up_at, (len(wa), len(wb))
    assert up_at + len(up) <= down_at and down_at + len(down) <= spot, (len(up), len(down))
    data["scratch"] = [{"at": hex(at), "hex": raw.hex(), "about": about} for at, raw, about in [
        (a, wa, "the master once, then the dummy standing, except while it is knocked flat"),
        (b, wb, "the dummy knocked flat"),
        (up_at, up, "the practice dummy"),
        (down_at, down, "the practice dummy, flat on its back"),
        (spot, bytes(8), "the foe's floor spot, cached on the first step"),
    ]]
    data["code"] = _code(blob, [(0x1F8, _lui_addiu(blob, 0x1F8, b), "the master through the dummy wrappers")])
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")


# -- 3-1 Double Dip: his next action happens twice (T388) -----------------------------------------------------
#
# The flag is a byte per party slot in BATTLE.X itself (DIP_FLAGS, inside the empty stub below): the module is
# loaded from the disc for every battle, so the flags start at 0 in each one. (Condition bit 19, FF7's unused
# Dual, would have been free too, but George's Do the Opposite (T386) owns it.) The hook sits where BATTLE.X's
# queue runner starts the action it popped (0x800A27C4: `jal 0x800A1798`, a0 = the current action at 0x800F692C,
# +0 priority, +2 actor, +3 command, +4 attack, +6 targets) and runs before every action:
#
# * a knocked-out party member (condition bit 0) loses his flag, so a KO always clears it before a revival;
# * only a command chosen in the menu (priority 5 or 6) by a party member goes on: not counters, condition ticks
#   (Poison is command 0x23 at priority 3) or the copies queued here;
# * Double Dip itself (command 0x14, limit DIP_LIMIT) sets the flag; another Snap! leaves it as it is;
# * with the flag on, any other command spends it, and Attack (or Mug, Slash-All, 2x/4x-Cut), Magic, E.Skill, Summon,
#   Item or their W- forms are queued
#   again at priority 3: the copy runs next, before anyone's turn; the action function zeroes the MP cost of a
#   priority-3 action (0x800A7E78), the queue runner resets the ATB only for priorities 5-6, and an Item copy finds
#   no reserved item to take (the menu takes the item when it is chosen), so one Potion heals twice.
#
# The code lives in the empty debug stub at 0x800D1530 (4 KB of nops ending in `jr ra`, called from 0x800D0B60
# and 0x800D0C98): its first word becomes `jr ra`, 0x800D2300 on holds the hook, 0x800D2500 the flags.

DIP_SITE = 0x800A27C4                 # jal 0x800A1798 (the main action function) in the queue runner
DIP_EXECUTE = 0x800A1798
DIP_QUEUE = 0x800A3D4C               # battle_copy_action_to_battle_queue(a0 = 8-byte action)
DIP_STUB = 0x800D1530
DIP_HOOK = 0x800D2300
DIP_FLAGS = 0x800D2500               # 3 bytes: party slot -> Double Dip on
DIP_LIMIT = 0xB5                     # Kramer's 3-1 (FF7 Yuffie's Gauntlet)
DIP_TINT_AT = 0x800D2200              # the tint wrapper (T390), in the stub's free part
DIP_TINT = (0xF0, 0xC8, 0x48)         # chip gold, laid half over him while he is dipped
TINT_SITE = 0x800C19A8               # jal 0x800C17A0 (copy the tint entry into the draw record) after the tint pick
TINT_COPY = 0x800C17A0
DRAW_REFRESH = 0x80151922             # + 0xB9C k: bit 0x20 = the fighter's conditions changed (refresh next frame)
DIP_COMMANDS = (1, 2, 3, 4, 0x0D, 0x11, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1B)
# Attack, Magic, Summon, Item, E.Skill, Mug, W-Magic, W-Summon, W-Item, Slash-All, 2x-Cut, 4x-Cut (Mug and the cuts
# replace Attack with their materia; they share its handler)


def _i(op, rs, rt, imm): return (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)  # noqa: E704
def _r(fn, rs=0, rt=0, rd=0, sh=0): return (rs << 21) | (rt << 16) | (rd << 11) | (sh << 6) | fn  # noqa: E704


def _refresh(slot: int) -> list[int]:
    """Set the 'conditions changed' bit (0x20 at DRAW_REFRESH + 0xB9C k) of party actor k (register `slot`): the
    next frame BATTLE.X re-runs its condition refresh, the tint included (0x800C1940..0x800C19D4). Uses v0, v1."""
    V0, V1, ZERO = 2, 3, 0
    lo = DRAW_REFRESH & 0xFFFF
    return [_i(13, ZERO, V0, 0xB9C), _r(24, slot, V0), _r(18, rd=V0), _i(15, 0, V1, DRAW_REFRESH >> 16),
            _r(33, V1, V0, V1), _i(36, V1, V0, lo), 0, _i(13, V0, V0, 0x20), _i(40, V1, V0, lo)]


def _assemble(w: list) -> list[int]:
    labels, n = {}, 0
    for x in w:
        if isinstance(x, str):
            labels[x] = n
        else:
            n += 1
    words, n = [], 0
    for x in w:
        if isinstance(x, str):
            continue
        if isinstance(x, tuple):
            op, rs, rt, name = x
            x = _i({"beq": 4, "bne": 5}[op], rs, rt, labels[name] - n - 1)
        words.append(x)
        n += 1
    return words


def _mips() -> list[int]:
    T0, T1, T2, T3, T4, T5, T6, T7, A0, SP, RA, ZERO, V0, T9 = 8, 9, 10, 11, 12, 13, 14, 15, 4, 29, 31, 0, 2, 25
    i, r = _i, _r
    mask = sum(1 << c for c in DIP_COMMANDS)
    flags = DIP_FLAGS & 0xFFFF
    w: list = [
        i(15, 0, T3, 0x8010), i(9, T3, T3, -0x7C20),          # t3 = 0x800F83E0: party actor 0
        i(15, 0, T4, DIP_FLAGS >> 16), i(9, T4, T4, flags),    # t4 = the flags
        i(13, ZERO, T5, 3),
        "ko",
        i(35, T3, T6, 0), 0,                                   # lw t6: conditions
        i(12, T6, T6, 1),                                      # knocked out?
        ("beq", T6, ZERO, "alive"),
        i(9, T5, T5, -1),                                      # (delay)
        i(36, T4, V0, 0), 0,                                   # lbu v0: his flag
        ("beq", V0, ZERO, "alive"),
        i(13, ZERO, V0, 2),                                    # (delay)
        i(40, T4, ZERO, 0),                                    # sb zero: a KO spends the flag
        r(35, V0, T5, T9),                                     # t9 = the slot (2 - t5)
        *_refresh(T9),                                         # and his tint goes
        "alive",
        i(9, T3, T3, 0x68),
        ("bne", T5, ZERO, "ko"),
        i(9, T4, T4, 1),                                       # (delay)
        i(36, A0, T1, 0), 0,                                   # lbu t1: the priority
        i(11, T1, T1, 5),
        ("bne", T1, ZERO, "run"),                              # not a command from the menu
        0,
        i(32, A0, T0, 2), 0,                                   # lb t0: the actor
        i(11, T0, T1, 3),
        ("beq", T1, ZERO, "run"),                              # not a party member
        i(15, 0, T4, DIP_FLAGS >> 16),                         # (delay)
        r(33, T4, T0, T4),                                     # t4 = 0x800D0000 + slot: his flag at flags(t4)
        i(36, A0, T5, 3), 0,                                   # lbu t5: the command
        i(12, T5, T5, 0x3F),
        i(13, ZERO, T6, 0x14),
        ("bne", T5, T6, "command"),
        i(37, A0, T7, 4),                                      # (delay) lhu t7: the attack (a limit: id - 0x80)
        i(13, ZERO, T6, DIP_LIMIT - 0x80),
        ("bne", T7, T6, "run"),                                # another Snap!: the flag stays as it is
        i(13, ZERO, T6, 1),                                    # (delay)
        i(40, T4, T6, flags),                                  # sb: Double Dip, the flag on
        *_refresh(T0),                                         # his tint comes on
        ("beq", ZERO, ZERO, "run"),
        0,
        "command",
        i(36, T4, T6, flags), 0,                               # lbu t6: his flag
        ("beq", T6, ZERO, "run"),
        i(11, T5, T6, 0x20),                                   # (delay) sltiu t6, t5, 0x20
        i(40, T4, ZERO, flags),                                # sb zero: spent on this action
        *_refresh(T0),                                         # his tint goes
        ("beq", T6, ZERO, "run"),
        i(15, 0, T7, mask >> 16),                              # (delay) lui t7, mask hi
        i(13, T7, T7, mask & 0xFFFF),
        r(6, T5, T7, T7),                                      # srlv t7, t7, t5
        i(12, T7, T7, 1),
        ("beq", T7, ZERO, "run"),                              # a command it does not double
        0,
        i(9, SP, SP, -0x20),
        i(43, SP, RA, 0x1C),
        i(43, SP, A0, 0x18),
        i(35, A0, T0, 0),                                      # the action's 8 bytes to the stack
        i(35, A0, T1, 4),
        i(43, SP, T0, 0x10),
        i(43, SP, T1, 0x14),
        i(13, ZERO, T2, 3),
        i(40, SP, T2, 0x10),                                   # sb: priority 3
        i(40, SP, T5, 0x13),                                   # sb: the command without its 0x40 bit
        0x0C000000 | ((DIP_QUEUE >> 2) & 0x3FFFFFF),
        i(9, SP, A0, 0x10),                                    # (delay) a0 = the copy
        i(35, SP, A0, 0x18),
        i(35, SP, RA, 0x1C),
        i(9, SP, SP, 0x20),
        "run",
        0x08000000 | ((DIP_EXECUTE >> 2) & 0x3FFFFFF),         # j: FF7's action function, as before
        0,
    ]
    return _assemble(w)


def _tint_mips() -> list[int]:
    """The tint wrapper (T390): FF7's 0x800C17A0 copies the condition tint's colour into the fighter's draw record;
    then, for a party member with the Double Dip flag, the chip-gold DIP_TINT goes over it (RGB at 0x8015190C, the
    blend at 0x801518F8: 0x800 = half over, as FF7's tints; flag 0x08 at 0x80151909 + 0xB9C k)."""
    T0, T1, T2, T3, T4, A0, SP, RA, ZERO = 8, 9, 10, 11, 12, 4, 29, 31, 0
    i, r = _i, _r
    rgb = DIP_TINT
    w: list = [
        i(9, SP, SP, -24), i(43, SP, RA, 16), i(43, SP, A0, 20),
        0x0C000000 | ((TINT_COPY >> 2) & 0x3FFFFFF), 0,         # FF7's copy, as before
        i(35, SP, A0, 20), 0,
        i(11, A0, T0, 3),
        ("beq", T0, ZERO, "out"),                               # not a party member
        i(15, 0, T1, DIP_FLAGS >> 16),                          # (delay)
        r(33, T1, A0, T1), i(36, T1, T1, DIP_FLAGS & 0xFFFF), 0,
        ("beq", T1, ZERO, "out"),                               # not dipped
        i(13, ZERO, T2, 0xB9C),                                 # (delay)
        r(24, A0, T2), r(18, rd=T2), i(15, 0, T3, 0x8015), r(33, T3, T2, T3),
        i(13, ZERO, T4, rgb[0]), i(40, T3, T4, 0x190C), i(13, ZERO, T4, rgb[1]), i(40, T3, T4, 0x190D),
        i(13, ZERO, T4, rgb[2]), i(40, T3, T4, 0x190E),
        i(13, ZERO, T4, 0x800), i(41, T3, T4, 0x18F8),
        i(36, T3, T4, 0x1909), 0, i(13, T4, T4, 8), i(40, T3, T4, 0x1909),
        "out",
        i(35, SP, RA, 16), i(9, SP, SP, 24), r(8, RA), 0,
    ]
    return _assemble(w)


def double_dip_tint() -> bytes:
    w = _tint_mips()
    return struct.pack("<%dI" % len(w), *w)


def double_dip_hook() -> bytes:
    w = _mips()
    return struct.pack("<%dI" % len(w), *w)


def double_dip_battle() -> list[dict]:
    """The `battle` patches (fs7.snapcode): the stub returns at once, the hook in its tail, the call site."""
    from fs7 import config
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        m = bytes(d.module("BATTLE/BATTLE.X"))
    finally:
        d.close()
    hook = double_dip_hook()
    tint = double_dip_tint()
    at = lambda a: a - 0x800A0000  # noqa: E731
    assert DIP_HOOK + len(hook) <= DIP_FLAGS and DIP_TINT_AT + len(tint) <= DIP_HOOK
    changes = [
        (DIP_TINT_AT, tint, "Double Dip's tint: chip gold over a dipped party member's condition tint"),
        (TINT_SITE, struct.pack("<I", 0x0C000000 | ((DIP_TINT_AT >> 2) & 0x3FFFFFF)),
         "the condition refresh copies the tint through the Double Dip wrapper"),
        (DIP_STUB, struct.pack("<II", 0x03E00008, 0), "the empty debug stub returns at once (frees its 4 KB)"),
        (DIP_HOOK, hook, "Double Dip: flags a party member who uses it; his next Attack/Magic/Summon/Item from the "
                         "menu is queued again at priority 3 (runs next, no MP, no item) and the flag spent; a KO "
                         "clears it"),
        (DIP_SITE, struct.pack("<I", 0x0C000000 | ((DIP_HOOK >> 2) & 0x3FFFFFF)),
         "the queue runner starts actions through the Double Dip hook"),
    ]
    assert m[at(DIP_SITE):at(DIP_SITE) + 4] == struct.pack("<I", 0x0C000000 | ((DIP_EXECUTE >> 2) & 0x3FFFFFF))
    assert m[at(TINT_SITE):at(TINT_SITE) + 4] == struct.pack("<I", 0x0C000000 | ((TINT_COPY >> 2) & 0x3FFFFFF))
    assert m[at(DIP_STUB) - 4:at(DIP_STUB) + 0x1000] == bytes(0x1004)
    return [{"at": hex(a), "old": m[at(a):at(a) + len(raw)].hex(), "new": raw.hex(), "about": about}
            for a, raw, about in changes]


# The look rides Gauntlet's file (GAISHU, Commando 450's before). The record aims at Kramer himself; GAISHU's own
# pieces are all skipped: the flame sparks (steps 20-79, 0x75C), the spray ring and the dark-blue fade (step 30,
# 0x6DC) and the pillar (step 40, 0x850). The props are his: a bowl of dip in his left hand and a chip in his right,
# drawn world-aligned at the hand bones by two chained draw callbacks (elaine_props.draw_callback): the first runs
# FF7's primitive-buffer job 0x28 and draws the chip, the second runs the first and draws the bowl. The caster's index
# comes from a shim on the init (header 0x8). Code space: the skipped jobs' code (0x27C-0x640) holds the shim, the
# chip callback and the chip; the spray ring's mesh (0x1ED4, 4,148 bytes) the bowl callback and the bowl.

GAISHU_PRIM = 0x801CB434             # the effect's primitive cursor (job 0x28 sets it each frame)
DIP_SHIM, DIP_DRAW, DIP_CHIP, DIP_CASTER = 0x27C, 0x2B0, 0x3D0, 0x63C
DIP_BOWL_DRAW, DIP_BOWL = 0x1ED4, 0x2000


def chip() -> bytes:
    """The chip in his right fist, oversized to read at 320 x 240. Drawn world-aligned, it sticks out of the fist to his
    left (+x): over the bowl its tip is in the dip, at his mouth it is across his lips. A blob of dip on the tip."""
    yellow, edge, dip = (248, 206, 80), (200, 140, 40), (240, 236, 210)
    parts = [C.tube([(20, -10, 0), (200, -30, 0)], [60, 9], [edge, yellow], sides=3, caps=True),
             C.tube([(160, -26, 0), (214, -32, 0)], [24, 8], dip, sides=4, caps=True)]
    return bytes.fromhex(K.mesh_json(C.Soup.join(parts))["hex"])


def bowl() -> bytes:
    """The bowl of dip on his left palm: a white bowl, the pale green-onion dip filling it, two chips stuck in it."""
    import math
    white, white_d, dip, dip_d = (240, 240, 232), (168, 168, 158), (236, 232, 190), (160, 190, 110)
    chip_c, chip_d = (244, 200, 74), (196, 140, 40)
    parts = [C.tube([(0, -20, 0), (0, -110, 0)], [70, 125], [white_d, white], sides=7, caps=False),
             C.tube([(0, -96, 0), (0, -104, 0)], [112, 112], [dip_d, dip], sides=7, caps=True)]
    for a in (0.7, 3.4):
        x, z = 60 * math.cos(a), 60 * math.sin(a)
        parts.append(C.tube([(x, -100, z), (x * 1.6, -190, z * 1.6)], [40, 6], [chip_d, chip_c], sides=3, caps=True))
    return bytes.fromhex(K.mesh_json(C.Soup.join(parts))["hex"])


def double_dip_apply(path) -> None:
    blob = _base("GAISHU")
    draw = draw_callback(0x28, DIP_CHIP, bone=R.R_HAND, actor_ptr=BASE + DIP_CASTER, primitive_ptr=GAISHU_PRIM,
                         flags=0x20)
    draw2 = draw_callback(DIP_DRAW, DIP_BOWL, bone=R.L_HAND, actor_ptr=BASE + DIP_CASTER, primitive_ptr=GAISHU_PRIM,
                          flags=0x20)
    shim = init_shim(DIP_CASTER, 0x94C)
    piece, dish = chip(), bowl()
    assert DIP_SHIM + len(shim) <= DIP_DRAW and DIP_DRAW + len(draw) <= DIP_CHIP, (len(shim), len(draw))
    assert DIP_CHIP + len(piece) <= DIP_CASTER and DIP_CASTER + 4 <= 0x640, len(piece)
    assert DIP_BOWL_DRAW + len(draw2) <= DIP_BOWL and DIP_BOWL + len(dish) <= 0x1ED4 + 4148, len(dish)
    data = json.loads(path.read_text())
    data["code"] = _code(blob, [
        (0x6DC, struct.pack("<I", 0x1000001B), "no spray ring and no dark-blue fade (step 30)"),
        (0x75C, struct.pack("<I", 0x1000003A), "no flame sparks (steps 20-79)"),
        (0x850, struct.pack("<I", 0x10000016), "no pillar (step 40)"),
        (0x8, struct.pack("<I", 0x0C000000 | (((BASE + DIP_SHIM) >> 2) & 0x3FFFFFF)), "init through the caster shim"),
        (0x95C, _lui_addiu(blob, 0x95C, DIP_BOWL_DRAW), "the primitive-buffer job through the prop callbacks"),
        (DIP_SHIM, shim, "keep the caster's index, then FF7's init"),
        (DIP_DRAW, draw, "FF7's job 0x28, then the chip at his right hand"),
        (DIP_CHIP, piece, "the chip, a blob of dip on its tip"),
        (DIP_BOWL_DRAW, draw2, "the chip callback, then the bowl at his left hand"),
        (DIP_BOWL, dish, "the bowl of dip"),
    ])
    data["battle"] = double_dip_battle()
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
