"""Air Bud's Snap! props (T563): the things the sports set draws in effects that have no mesh for them.

The machinery is Lil Jerry's (lil_jerry_props, T391/T414/T421), reused as it is: a wrapper on the effect's watchdog
job draws up to two keyframed **Tracks** of meshes (`keyframed_prop`), COSMO's wrapper can also draw a mesh through
every foe that is alive (`foe_spits`, with no spin: Air Buddies' pile of pups) and cue the foe-pose engine
(`pose_cue`). No MIPS is written here: only the meshes, the tracks and where they sit in the file.

* SLDFANG (Fast Break 1-1, Fetch 2-1; no meshes of its own): the basketball he dribbles up the court and the hoop he
  dunks it through; everything lives in the rebuilt clip container's tail (`sldfang_props`).
* COSMO (Air Buddies 4-1): the team bench and his five pups, each with its own ball, in the emptied sphere's tail
  (`cosmo_props`); the pups are also the pile drawn on every foe when they pile on.

Frames: FF7 units, y down, the floor at y = 0; a prop faces -z (the way the party faces the foes in battle).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cameo_kit as C  # noqa: E402
import lil_jerry_props as P  # noqa: E402  (the prop machinery: Track, the wrappers, the layouts)

Track, CAPTURE, LIVE, ACTOR, mesh_bytes = P.Track, P.CAPTURE, P.LIVE, P.ACTOR, P.mesh_bytes

# -- the pups ---------------------------------------------------------------------------------------------------------

GOLD, GOLD_LIGHT, GOLD_DARK, EAR, NOSE = (214, 150, 64), (238, 190, 108), (170, 108, 40), (128, 70, 26), (24, 18, 16)
BALLS = [(236, 108, 24), (206, 226, 60), (244, 244, 236), (132, 70, 34), (60, 120, 220)]   # basketball, tennis ball,
#   baseball, football, a blue rubber ball: each pup its own


def _faces(lo, hi, colours) -> "C.Soup":
    """A box whose faces have their own colours: `colours` = {face: rgb} for front (-z), back, left (-x), right,
    top (-y), bottom; a missing face uses "rest"."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    c = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = {"front": (0, 1, 2, 3), "back": (5, 4, 7, 6), "left": (4, 0, 3, 7), "right": (1, 5, 6, 2),
             "bottom": (3, 2, 6, 7), "top": (4, 5, 1, 0)}
    tris, cols = [], []
    for name, f in faces.items():
        col = colours.get(name, colours["rest"])
        if col is None:
            continue
        tris += C.quad(*(c[i] for i in f))
        cols += [col, col]
    return C.facets(tris, cols, centre=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), lit=(.45, .25))


PUP_SCALE = 1.25              # the pups read on a foe's head at the fire's distance (1.0 was a stack of crumbs)


def pup(x: float = 0.0, y: float = 0.0, z: float = 0.0, ball=BALLS[0]) -> "C.Soup":
    """A golden retriever pup sitting up, facing -z, about 290 tall (Air Bud is about 450 at the ears): a golden body,
    a lighter head with dark floppy ears (its sides) and a black nose (the front of the muzzle), a ball in its mouth.
    Bottoms of the parts are left open (never seen): 3 boxes, about 560 bytes."""
    body = _faces((-38, -150, -28), (38, -2, 58), {"rest": GOLD, "back": GOLD_DARK, "bottom": None})
    head = _faces((-42, -236, -66), (42, -146, 22), {"rest": GOLD_LIGHT, "left": EAR, "right": EAR,
                                                      "front": GOLD_LIGHT, "bottom": None})
    ball_ = _faces((-26, -176, -118), (26, -124, -66), {"rest": ball, "bottom": None})
    return C.Soup.join([body, head, ball_]).scaled(PUP_SCALE).moved((x, y, z))


PUP_GAP = 148                 # between pups, side by side
PILE_UP = 430                 # the row's seat above the mesh's origin: drawn at a foe's root bone (foe_spits, which has no
#                               offset), the pups sit on top of an MP's head; on the bench the track lowers them


def pup_row() -> "C.Soup":
    """His five pups, each with its own ball, in a pile: three sitting side by side at y = -PILE_UP (the mesh's
    origin under the middle one), two sitting on their shoulders. On the bench (a track step lowers them onto the
    seat) a pup pyramid; drawn on top of every foe (foe_spits), the pile-on."""
    low = [pup((k - 1) * PUP_GAP, -PILE_UP, 0, BALLS[k]) for k in range(3)]
    high = [pup((k - .5) * PUP_GAP, -PILE_UP - 185, 30, BALLS[3 + k]) for k in range(2)]
    return C.Soup.join(low + high)


BENCH_W, BENCH_H, BENCH_D = 640, 120, 150
WOOD, WOOD_TOP, WOOD_SHADE = (150, 98, 54), (196, 140, 82), (92, 58, 30)


def bench() -> "C.Soup":
    """The team bench: a long wooden box, its seat lighter, its front in shadow; the pups sit on it."""
    return _faces((-BENCH_W / 2, -BENCH_H, -BENCH_D / 2), (BENCH_W / 2, 0, BENCH_D / 2),
                  {"rest": WOOD, "top": WOOD_TOP, "front": WOOD_SHADE, "bottom": None})


# -- the basketball and the hoop ----------------------------------------------------------------------------------------

ORANGE, SEAM = (226, 104, 30), (40, 24, 16)
BALL_R = 70


def basketball(r: float = BALL_R) -> "C.Soup":
    """A basketball centred on the origin, low-poly: a five-sided double cone with a dark seam band round its
    middle (12 vertices, about 420 bytes)."""
    top, bottom = (0.0, -r, 0.0), (0.0, r, 0.0)
    ring = lambda y, w: [(w * math.cos(2 * math.pi * k / 5), y, w * math.sin(2 * math.pi * k / 5)) for k in range(5)]  # noqa: E731
    a, b = ring(-r * .3, r * .95), ring(r * .3, r * .95)
    tris, cols = [], []
    for k in range(5):
        j = (k + 1) % 5
        tris += [(top, a[k], a[j]), (bottom, b[j], b[k])]
        cols += [ORANGE, ORANGE]
        tris += C.quad(a[k], b[k], b[j], a[j])
        cols += [SEAM, SEAM]
    return C.facets(tris, cols, centre=(0, 0, 0), lit=(.6, .3))


BOARD, BOARD_EDGE, BOARD_BACK = (236, 236, 240), (200, 40, 36), (196, 198, 206)
RIM, POLE, NET = (232, 92, 26), (90, 92, 104), (230, 230, 236)
RIM_UP = 820                  # the rim's height over the floor at its anchor: over an MP's head


def hoop() -> "C.Soup":
    """A basketball hoop on the foe for the dunk (y down, the floor at 0, the rim centred a little in front of the
    origin, the backboard behind it at -z, its white face and red square towards +z: the party's side, where the
    camera looks from): a white backboard, an orange rim, the pole to the floor behind."""
    parts = [_faces((-240, -RIM_UP - 330, -200), (240, -RIM_UP + 30, -180), {"rest": BOARD_BACK, "back": BOARD}),
             _faces((-80, -RIM_UP - 140, -180), (80, -RIM_UP - 20, -176), {"rest": BOARD_EDGE, "front": None}),
             C.tube([(0, -RIM_UP + 30, -200), (0, 0, -300)], [20, 24], POLE, sides=4, caps=False, lit=(.5, .3))]
    rim = [(130 * math.cos(2 * math.pi * k / 6), -RIM_UP, 130 * math.sin(2 * math.pi * k / 6) - 40) for k in range(6)]
    tris, cols = [], []
    for k in range(6):                                    # the rim: a flat orange ring, a short net under it
        a, b = rim[k], rim[(k + 1) % 6]
        ia = (a[0] * .8, a[1], (a[2] + 40) * .8 - 40)
        ib = (b[0] * .8, b[1], (b[2] + 40) * .8 - 40)
        tris += C.quad(a, b, ib, ia)
        cols += [RIM, RIM]
        na = (a[0] * .6, a[1] + 120, (a[2] + 40) * .6 - 40)
        nb = (b[0] * .6, b[1] + 120, (b[2] + 40) * .6 - 40)
        tris += C.quad(ia, ib, nb, na)
        cols += [NET, NET]
    parts.append(C.facets(tris, cols, centre=(0, -RIM_UP + 300, -40)))
    return C.Soup.join(parts)


# -- builders -------------------------------------------------------------------------------------------------------------

def sldfang_props(blob: bytes, sled: list, blood: list, meshes: list[bytes]):
    """Lil Jerry's SLDFANG prop code with Air Bud's tracks and meshes (scratch, code)."""
    return P.sldfang_props(blob, sled, blood, meshes)


COSMO_HOLE2 = 0x2239C         # COSMO's other sphere (146 vertices, 4,260 bytes, the twin of P.COSMO_HOLE just after it)


def cosmo_props(blob: bytes, tracks: list, meshes: list[bytes], cue: tuple[int, int] | None = None,
                spits: tuple[int, int, int, int] | None = None, slots: tuple[int, ...] = (4, 8)):
    """lil_jerry_props.cosmo_props with room for the pups: the same callback, shim and wrappers (the code, state and
    tracks in the emptied sphere P.COSMO_HOLE's tail, as Rotisserie had them), and the meshes in the tail of the
    other sphere, COSMO_HOLE2, emptied too (the props' mesh table holds addresses, so a mesh may sit anywhere in the
    file). Returns ({offset: empty mesh}, code)."""
    from fs7 import battlemodel as bm
    empties = {}
    lays = {}
    for hole in (P.COSMO_HOLE, COSMO_HOLE2):
        old, end = bm.Mesh.parse(blob, hole)
        empty = bm.Mesh([], [], old.pages).encode()
        empties[hole] = {"hex": empty.hex(), "bytes": len(empty), "about": "emptied: its tail holds the props"}
        lays[hole] = P.Layout((hole + len(empty) + 15) & ~15, end)
    lay, mlay = lays[P.COSMO_HOLE], lays[COSMO_HOLE2]
    state = lay.reserve(24, "the props' state: frame, two tracks, anchor x, z, y")
    caster = lay.reserve(4, "the caster (the init's a1)")
    table = lay.reserve(4 * len(meshes), "the prop meshes' addresses")
    got = [lay.put(tr.encode(), f"prop track {k}") for k, tr in enumerate(tracks)]
    at_mesh = [mlay.put(m, f"prop mesh {k}") for k, m in enumerate(meshes)]
    lay.set(table, P.struct.pack(f"<{len(meshes)}I", *(P.BASE + a for a in at_mesh)))
    wrap = lay.put(P.keyframed_prop(P.COSMO_WATCHDOG, state, table, P.BASE + caster, P.COSMO_PRIM, slots=slots),
                   "the watchdog job, then the props")
    shim = lay.put(P.init_shim(state, tuple(got + [0] * (2 - len(got))), P.COSMO_INIT, caster=caster),
                   "the init through the shim: the caster, the tracks")
    if cue:
        wrap = lay.put(P.pose_cue(wrap, state, *cue), "the watchdog's props, then the foe-pose cue (T414)")
    if spits:
        mesh, start, length, spin = spits
        wrap = lay.put(P.foe_spits(wrap, state, at_mesh[mesh], start, length, spin, P.COSMO_PRIM),
                       "then a mesh through every foe (T421's spits)")
    assert blob[P.COSMO_STUB:P.COSMO_STUB + 4] == P.jal_bytes(P.COSMO_INIT)
    code = [{"at": hex(a), "old": bytes(len(raw)).hex(), "new": raw.hex(), "about": about}
            for a, raw, about in lay.parts + mlay.parts if any(raw)]
    for at, raw, about in ((P.COSMO_WATCHDOG_REG, P.lui_addiu_a0(blob, P.COSMO_WATCHDOG_REG, wrap),
                            "the watchdog through the props"),
                           (P.COSMO_STUB, P.jal_bytes(shim), "the init through the props' shim")):
        code.append({"at": hex(at), "old": blob[at:at + len(raw)].hex(), "new": raw.hex(), "about": about})
    room = {hex(h): l.end - l.at for h, l in lays.items()}
    return empties, code, room
