"""Mr. Stein: Alexander's summon given a creature of its own (T255).

    uv run python mod/graphics/source/models/mr_stein.py            # mod/summons/mr-stein/ALEX.glb
    uv run python mod/graphics/source/models/mr_stein.py --out DIR --sheet
    uv run python mod/graphics/source/models/mr_stein.py --cards    # and the review cards

Mikola, 2026-11-11, on the first three re-shot cameos: "the summons are great. can you go do
the rest of them?"; and before them: "the current summons are just palette swaps, they need
actual models", "the redone cameos need to be really funny".

The gag (docs/CAMEO_PITCHES.md): the show never shows the boss's face: the back of a head
behind a desk, and two arms that never stop while he talks. FF7's Alexander is a fortress
that heaves out of the ground and passes Judgement. Here a colossal desk and a high-backed
leather chair heave out of the ground with their back to you; FF7's slow, reverent close
shots go over furniture, the back of a grey head, the arms waving; then the chair rolls back
from the desk towards you, one arm stops, and the thumb goes over his shoulder: you're out.
That is the Judgement.

Never a face: he sits with his back to the enemy and to FF7's cameras, and the head has no
features at all (the eye and mouth polygons are plain skin). No likeness: a grey-haired man in a dark suit. No stills of him on the NAS
($FS7_WORK/art-ref has no folder): the show's shot is the reference, described above.

Built by cameo_kit.py on Alexander's skeleton (41 bones, clips of 5 and 45 frames), from FF7's
own polygons:

* the man: Cid's polygons from the base disc stood up straight, scaled to a giant and
  repainted: hips and chest as a dark suit jacket, a white collar, sleeves with white cuffs,
  hands as skin; his thighs, shins and shoes sit in the chair (they are part of its mesh).
  Cid's face without features under a grey head of hair (jerry_ff7's hair shell).
* the furniture is facets: a mahogany desk with a lamp, a telephone and a tray of paper; an
  oxblood leather chair on a pedestal with five feet.
* skeleton: Alexander's tree and bone count, lengths within the importer's limits. Bone 1,
  the fortress's base, carries the desk; 2 and 3 are bare and reach the chair wherever it
  rolls; 4 the chair; 6 his torso; 7 bare, his neck; 8 his head; 34-36 and 37-39, the
  fortress's shoulder blocks, his arms (the hand is part of the forearm). The turrets and
  spires carry nothing.
* clips: FF7's frame counts and FF7's root. Clip 0 is five frames that loop for seven
  seconds: the arms going. Clip 1 plays once and its last pose is held through the beam: the
  chair rolls back to where FF7's fortress bows its head, and the thumb.

Nothing is stored from the disc but the model this writes.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cameo_kit as kit  # noqa: E402
from cameo_kit import BACK, DOWN, FWD, UP, Part, Soup, turn  # noqa: E402

ROOT = kit.ROOT
FILE = "ALEX.BIN"
OUT = ROOT / "mod" / "summons" / "mr-stein" / "ALEX.glb"
CARDS = ROOT / "mod" / "graphics" / "wip" / "summon" / "alexander"
FRAMES = {0: 5, 1: 45}

S = 6.8                                          # Cid's polygons to the fortress's size: seated, his head where its head bows to
# stored colours, sRGB (the battle engine's light lifts them)
SUIT, SUIT_DARK, SHIRT, SHOE = (38, 44, 72), (26, 30, 52), (206, 204, 198), (24, 20, 20)
HAIR, HAIR_SHADE = (168, 168, 172), (120, 120, 128)
WOOD, WOOD_DARK, WOOD_LIGHT = (96, 46, 26), (62, 28, 16), (132, 70, 38)
LEATHER, LEATHER_DARK, STUD = (112, 30, 34), (72, 18, 22), (206, 168, 60)
STEEL, PAPER, PHONE, LAMP, LAMP_BRASS = (110, 112, 120), (214, 210, 196), (30, 30, 34), (40, 120, 70), (190, 150, 50)

# -- the figure's measures (units) ---------------------------------------------------------------
SEAT = 262.0 * S                                 # the floor to his pelvis: shin and ankle, thighs level
TORSO = 267.0 * S                                # pelvis to the bottom of the neck
RISE = 200.0 * S                                 # how far up the torso its bone ends: where the fortress's arms start
NECK = TORSO - RISE + 26.0 * S                   # from there to where the head turns
SHOULDER = (150.0 * S, 216.0 * S, -10.0 * S)     # the left shoulder from the pelvis
UPPER, FORE, HAND = 106.0 * S, 130.0 * S, 52.0 * S
THIGH, SHIN = 189.0 * S, 200.0 * S
HEAD_K = 512 * 1.10 * S
DESK_AT = 2500.0                                 # the desk's near edge, in front of the chair at rest (he faces it)
DESK_W, DESK_D, DESK_H = 3900.0, 2300.0, 1900.0  # half its width; its depth; its top above the floor
SPUR = (0.0, 1200.0, 1200.0)                     # where the desk's bone ends, up and back towards the chair: the reach to the chair starts here
REST = 150.0                                     # where the chair stands at rest, behind the fortress's root (towards the camera)

HUMAN = kit.Human({
    "desk": Part(None, (0, 0, 0)),               # the root: where FF7's fortress stands. He faces -Z (away from the camera)
    "chair": Part("desk", (0, 0, 0)),            # its foot on the floor; the clip moves it (`world` place below)
    "torso": Part("chair", (0, SEAT, 0)),
    "head": Part("torso", (0, RISE + NECK, 0)),
    "upper_l": Part("torso", SHOULDER),
    "fore_l": Part("upper_l", (0, -UPPER, 0)),
    "upper_r": Part("torso", (-SHOULDER[0], SHOULDER[1], SHOULDER[2])),
    "fore_r": Part("upper_r", (0, -UPPER, 0)),
})


def _len(v: float) -> int:
    return -int(round(v))


_REACH = float(np.linalg.norm(np.subtract(SHOULDER, (0, RISE, 0))))      # the end of the torso's bone to a shoulder

# Alexander's bones (docs/RIGS.md "Mr. Stein on Alexander")
BIND = kit.Binding(
    carry={
        1: ("desk", kit.unit(SPUR)), 4: ("chair", UP), 6: ("torso", UP), 8: ("head", UP),
        35: ("upper_l", DOWN), 36: ("fore_l", DOWN), 38: ("upper_r", DOWN), 39: ("fore_r", DOWN),
    },
    aim={34: ("torso", SHOULDER), 37: ("torso", (-SHOULDER[0], SHOULDER[1], SHOULDER[2]))},
    ik=[((2,), (3,), "chair", (0, 0, 0), (0, 1, 0))],                   # bare, from the desk's spur to the chair's foot
    lengths={1: _len(float(np.linalg.norm(SPUR))), 2: -1224, 3: -1600, 4: _len(SEAT), 6: _len(RISE), 7: _len(NECK),
             34: _len(_REACH), 37: _len(_REACH), 35: _len(UPPER), 38: _len(UPPER)},
)


# -- the parts ---------------------------------------------------------------------------------

def desk() -> Soup:
    """A mahogany desk across the far side of him (towards -Z in the figure's frame; he faces it), with a banker's lamp,
    a telephone and a tray of paper on it. From the root, on the floor."""
    z1, z0 = -DESK_AT, -DESK_AT - DESK_D                     # near edge (his side), far edge
    top = kit.box((-DESK_W, DESK_H - 160, z0 - 80), (DESK_W, DESK_H, z1 + 80), WOOD_LIGHT, lit=(.4, .3))
    out = [top]
    for sx in (1, -1):                                       # two pedestals of drawers
        x0, x1 = sorted((sx * (DESK_W - 100), sx * (DESK_W - 1500)))
        out.append(kit.box((x0, 0, z0), (x1, DESK_H - 160, z1), WOOD, lit=(.3, .4)))
        for k in range(3):                                   # drawer fronts on his side, a brass pull each
            y = 180 + k * 520
            out.append(kit.box((x0 + 120, y, z1), (x1 - 120, y + 420, z1 + 30), WOOD_DARK, lit=(.2, .3)))
            out.append(kit.box(((x0 + x1) / 2 - 150, y + 180, z1 + 30), ((x0 + x1) / 2 + 150, y + 240, z1 + 70), STUD, lit=(0, 0)))
    out.append(kit.box((-DESK_W + 1500, 500, z0), (DESK_W - 1500, DESK_H - 160, z0 + 120), WOOD_DARK, lit=(.2, .3)))      # the modesty panel
    y = DESK_H
    # the lamp, at his left: a brass stem, a green glass shade
    lx, lz = DESK_W - 900, (z0 + z1) / 2
    out.append(kit.tube([(lx, y, lz), (lx, y + 60, lz)], [330, 300], LAMP_BRASS, sides=8, lit=(.4, .3)))
    out.append(kit.tube([(lx, y + 60, lz), (lx, y + 760, lz)], [50, 50], LAMP_BRASS, sides=5, caps=False, lit=(.2, .4)))
    out.append(kit.tube([(lx - 520, y + 860, lz), (lx + 520, y + 860, lz)], [(260, 200)] * 2, LAMP, sides=6, lit=(.5, .3)))
    # the telephone, at his right: a black base, a handset across it
    px = -DESK_W + 1000
    out.append(kit.box((px - 420, y, lz - 320), (px + 420, y + 200, lz + 320), PHONE, lit=(.4, .4)))
    out.append(kit.box((px - 560, y + 200, lz - 110), (px + 560, y + 330, lz + 110), np.asarray(PHONE) * 1.5, lit=(.4, .4)))
    # a tray of paper in the middle
    out.append(kit.box((-620, y, lz - 420), (620, y + 150, lz + 420), PAPER, lit=(.3, .2)))
    return Soup.join(out)


def chair(legs: Soup) -> Soup:
    """An oxblood leather chair on a pedestal with five feet, and his legs in it. From its foot on the floor; he faces +Z in
    the chair's own frame (the pose turns the chair round)."""
    seat_y = SEAT - 330                                      # the cushion's top: under his thighs
    w, d = 1350.0, 1250.0                                    # half the seat's width; its half depth
    out = [kit.box((-w, seat_y - 380, -d), (w, seat_y, d + 250), LEATHER, lit=(.4, .3))]
    # the back: to his shoulder blades (his shoulders, neck and head show over it from behind); studs up its edges
    back_top = SEAT + RISE * .92
    zb = -d - 40
    out.append(kit.box((-w, seat_y - 380, zb - 330), (w, back_top, zb), LEATHER, lit=(.35, .3)))
    out.append(kit.box((-w * .8, back_top, zb - 300), (w * .8, back_top + 260, zb - 30), LEATHER_DARK, lit=(.4, .3)))
    for sx in (1, -1):
        x0, x1 = sorted((sx * w, sx * (w - 190)))
        # arms: a pad on a panel
        out.append(kit.box((x0, seat_y, -d * .8), (x1, seat_y + 620, d), LEATHER_DARK, lit=(.3, .3)))
        out.append(kit.box((min(sx * (w + 60), sx * (w - 330)), seat_y + 620, -d * .8), (max(sx * (w + 60), sx * (w - 330)), seat_y + 760, d + 80), LEATHER, lit=(.5, .3)))
        for k in range(5):                                   # brass studs up the back's edge, seen from behind
            yk = seat_y + 200 + k * (back_top - seat_y - 400) / 4
            out.append(kit.box((sx * (w - 150) - 45, yk - 45, zb - 372), (sx * (w - 150) + 45, yk + 45, zb - 330), STUD, lit=(0, 0)))
    # the pedestal: a column, five feet with a caster each
    out.append(kit.tube([(0, 260, 0), (0, seat_y - 380, 0)], [150, 190], STEEL, sides=6, caps=False, lit=(.2, .5)))
    for k in range(5):
        a = math.tau * (k + .25) / 5
        tip = np.array([1250 * math.sin(a), 150, 1250 * math.cos(a)])
        out.append(kit.tube([(0, 300, 0), tip], [(130, 90), (90, 70)], STEEL, sides=4, lit=(.3, .4)))
        out.append(kit.tube([tip + [-90, -60, 0], tip + [90, -60, 0]], [100, 100], SHOE, sides=5, lit=(.2, .3)))
    return Soup.join([*out, legs.moved((0, SEAT, 0))])


def seated_legs(cid: kit.Source) -> Soup:
    """His thighs level, his shins down, his shoes on the floor: from the pelvis, facing +Z."""
    th, sh, _ = cid.limb(19, 20, 21, folds=BACK)
    foot = cid.part(21, DOWN, hint=cid.direction(23), to=FWD, more=(23,))
    th = th.scaled(S * .98, THIGH / cid.length(19), S * .98).paint(SUIT_DARK, keep=.5)
    sh = sh.scaled(S * .92, SHIN / cid.length(20), S * .92).paint(SUIT_DARK, keep=.5)
    foot = foot.scaled(S * .95, 62.0 * S / 82.0, S * .9).paint(SHOE, keep=.4)
    out = []
    for sx in (1, -1):
        hip = np.array([sx * 70.0 * S, 0, 0])
        lift = kit.rx(-84)                                   # a hanging part's lower end swung forward
        t = (th if sx > 0 else th.mirrored()).turned(lift).moved(hip)
        knee = hip + lift @ np.array([0, -THIGH, 0])
        out += [t, (sh if sx > 0 else sh.mirrored()).moved(knee), (foot if sx > 0 else foot.mirrored()).moved(knee + [0, -SHIN, 0])]
    return Soup.join(out)


def thumb(hand: Soup, skin, sx: int) -> Soup:
    """The thumb out straight from the fist, sideways (towards the body's middle when the arm hangs): you're out."""
    y = float(hand.pos[..., 1].mean())
    x = float(hand.pos[..., 0].mean())
    return kit.tube([(x - sx * 10 * S, y + 6 * S, 4 * S), (x - sx * 96 * S, y + 16 * S, 4 * S)], [15 * S, 12 * S], np.asarray(skin) * 1.04, sides=5, lit=(.4, .3))


def body(cid: kit.Source, skin) -> dict[str, Soup]:
    out: dict[str, Soup] = {}
    hips = cid.part(1, UP).scaled(S * 1.12, S, S * 1.12).paint(SUIT_DARK, keep=.5)
    chest = cid.part(2, UP).scaled(S * 1.10, S, S * 1.12).paint(SUIT, keep=.36, hi=1.2).moved((0, 80 * S, 0))
    collar = kit.tube([(0, TORSO - 14 * S, 0), (0, TORSO + 14 * S, 0)], [(74 * S, 64 * S), (60 * S, 54 * S)], SHIRT, sides=8, caps=False, lit=(.3, .3))
    out["torso"] = Soup.join([collar, chest, hips])
    ua, fa, hand = cid.limb(7, 8, 9, folds=FWD)
    ua = ua.scaled(S * 1.05, UPPER / cid.length(7), S * 1.05).paint(SUIT, keep=.4, hi=1.2)
    fa = fa.scaled(S * .98, FORE / cid.length(8), S * .98)
    cuff = fa.centres[:, 1] < -FORE * .82
    fa.paint(SUIT, ~cuff, keep=.4, hi=1.2)
    fa.paint(SHIRT, cuff, keep=.3)
    hand = hand.scaled(S * 1.0).paint(skin, keep=.55)
    out["upper_l"], out["upper_r"] = ua, ua.mirrored()
    out["fore_l"] = Soup.join([fa, Soup.join([thumb(hand, skin, 1), hand]).moved((0, -FORE, 0))])
    out["fore_r"] = Soup.join([fa.mirrored(), hand.mirrored().moved((0, -FORE, 0))])
    out["chair"] = chair(seated_legs(cid))
    out["desk"] = desk()
    return out


def head() -> tuple[Soup, np.ndarray]:
    """Cid's head with no face on it (the eye and mouth polygons are plain skin) under a full head of grey hair."""
    import jerry_ff7 as jf
    face = kit.Face(jaw=.10, nose=(.004, .002), strap=HAIR_SHADE, tone=(1.28, 1.24, 1.22))
    base = face.base
    hair = [kit.from_fp(s) for s in (jf.forehead(base), jf.sideburns(HAIR_SHADE), jf.hair())]
    grey = hair[2]
    grey.paint(HAIR, keep=.5)
    whole = Soup.join([face.skin, face.patch(), *hair])
    return whole.scaled(HEAD_K).moved(np.asarray(jf.HEAD_AT, float) * 512 * S), base


def parts() -> tuple[dict[str, Soup], dict]:
    cid = kit.Source.party("CID")
    whole, base = head()
    out = body(cid, np.clip(np.asarray(base) * 1.03, 0, 255))
    out["head"] = whole
    return out, {"ff7_source": "CID", "scale": S, "parts": {k: len(v) for k, v in out.items()}}


# -- the performance ---------------------------------------------------------------------------

def ff7_track(clip: int, bone: int = 8) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """FF7's clip: the root's place in each frame, and where the middle of the fortress's head is (the figure's frame)."""
    model, _ = kit.creature(FILE)
    v = np.asarray(model.skeleton.bones[bone].mesh.vertices, float)
    roots, mids = [], []
    for pos, rots in model.clips()[0][clip][1].frames:
        m = model.skeleton.rest(rots, pos)[bone]
        roots.append(kit.FLIP @ np.asarray(pos, float))
        mids.append(kit.FLIP @ ((v @ m[:3, :3].T).mean(0) + m[:3, 3]))
    return roots, mids


def arm(pitch=0.0, yaw=0.0, roll=0.0, twist=0.0) -> np.ndarray:
    """An upper arm from hanging: `roll` out to the side, `pitch` forward (negative) or back, `yaw` round the body,
    `twist` about its own length (which way the elbow folds)."""
    return turn(pitch, yaw, roll) @ kit.ry(twist)


# key poses: part -> (pitch, yaw, roll[, twist]) degrees, in the chair's frame (he faces its +Z; the chair is turned to
# face away from the camera). The left arm is at +X.
# the two ends of the flail: one arm thrown up and out, the other chopping down in front of him; then the other way
FLAIL_A = {"torso": (2, 10, 5), "head": (0, 6, 0),
           "upper_l": (-10, 0, 150, 0), "fore_l": (-24, 0, 0), "upper_r": (-30, 0, -84, 90), "fore_r": (-96, 0, 0)}
FLAIL_B = {"torso": (2, -10, -5), "head": (0, -6, 0),
           "upper_l": (-30, 0, 84, -90), "fore_l": (-96, 0, 0), "upper_r": (-10, 0, -150, 0), "fore_r": (-24, 0, 0)}
# you're out: the left fist up beside his head, the thumb out sideways and back over his shoulder (FF7's shot leaves
# from a point to the left of the fortress's head: his thumb is there); the right hand on the chair's arm
OUT_BACK = {"torso": (-4, 0, 0), "head": (0, 0, 0),
            "upper_l": (-8, 0, 60, 0), "fore_l": (-70, 0, 0), "upper_r": (-8, 0, -24, 0), "fore_r": (-70, 0, 0)}
KEYS = {1: [(0, FLAIL_A), (3, FLAIL_B), (6, FLAIL_A), (9, FLAIL_B), (12, FLAIL_A), (15, FLAIL_B), (18, FLAIL_A), (21, FLAIL_B), (24, FLAIL_A),
            (30, OUT_BACK), (44, OUT_BACK)]}
# the thumb: how much the left fist is where it goes (0-1) by frame of clip 1, where that is from the head's joint (in
# the torso's frame: to his left, up, forward), and how far it jerks outwards, twice
THUMB = [(0, 0.0), (24, 0.0), (30, 1.0)]
THUMB_AT = (930.0, 120.0, -160.0)
JERK = [(0, 0.0), (31, 0.0), (33, 1.0), (36, 0.0), (38, 1.0), (41, 0.3), (44, 0.3)]
JERK_BY = (260.0, 60.0, -200.0)
THUMB_TURN = 35.0                                # the thumb points to his left and this far back towards the camera
ROLL = [(0, 0.0), (8, 0.0), (26, 1.0)]            # the chair rolling back from the desk (0-1) by frame of clip 1
# ... to this far behind the root. FF7's close camera follows the head's bone, so he is framed the same wherever the
# chair stops; FF7's shot leaves from a fixed place, and with the chair here it leaves from his thumb (1,360 units
# further back, where the fortress's own head ends up, it left from behind his ear)
ROLL_TO = 2225.0


def performance(clip: int):
    far = ROLL_TO

    def at(f: int):
        if clip == 0:                             # five frames, looped: A, towards B, B, towards A, A again
            w = (0.0, .5, 1.0, .5, 0.0)[f % 5]
            keys = [(0, FLAIL_A), (1, FLAIL_B)]
            pose = {}
            for name in FLAIL_A:
                v = kit.keyed([(k, (p[name] + (0,) * 4)[:4]) for k, p in keys], w)
                pose[name] = arm(*v) if name.startswith("upper") else turn(*v[:3])
            roll = 0.0
        else:
            pose = {}
            for name in FLAIL_A:
                v = kit.keyed([(k, (p[name] + (0,) * 4)[:4]) for k, p in KEYS[1]], f)
                pose[name] = arm(*v) if name.startswith("upper") else turn(*v[:3])
            roll = float(kit.keyed(ROLL, f))
        pose["chair"] = kit.ry(180)               # his back to the camera
        up_ = float(kit.keyed(THUMB, f)) if clip == 1 else 0.0
        if up_ > 0:                               # the left fist to beside his head, the forearm upright, the thumb out
            fig = FIGURE.fk(pose)
            tr, _ = fig["torso"]
            goal = fig["head"][1] + tr @ (np.asarray(THUMB_AT, float) + float(kit.keyed(JERK, f)) * np.asarray(JERK_BY, float))
            was = fig["fore_l"][1] + fig["fore_l"][0] @ np.array([0.0, -FORE, 0.0])
            goal = was * (1 - up_) + goal * up_
            da, db, _ = kit.two_link(fig["upper_l"][1], goal, UPPER, FORE, tr @ np.array([0.6, -1.0, 0.2]))      # the elbow down and out
            a = math.radians(THUMB_TURN)
            upper = kit.hang(da, tr @ FWD)
            lower = kit.hang(db, tr @ np.array([math.sin(a), 0.0, math.cos(a)]))
            pose["world:upper_l"], pose["world:fore_l"] = upper, lower
        z = REST + roll * (far - REST)
        return pose, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, z])
    return at


class Rolling(kit.Human):
    """The chair's place on the floor is the clip's: the tree's joint for it is moved before the pose is solved."""

    def __init__(self, parts):
        super().__init__(parts)
        self.base = dict(parts)

    def at(self, chair_at) -> None:
        self.parts = dict(self.base)
        self.parts["chair"] = Part("desk", tuple(float(v) for v in chair_at))


FIGURE = Rolling(dict(HUMAN.parts))


def staged(clip: int):
    """The kit's performance (frame -> pose, the root's place): the chair's place goes into the figure's tree."""
    root, _ = ff7_track(clip)
    act = performance(clip)

    def at(f: int):
        pose, _, chair_at = act(f)
        FIGURE.at(chair_at)
        return pose, root[min(f, len(root) - 1)]
    return at


def build(out: Path = OUT) -> dict:
    meshes, report = parts()
    kit.shade_clothing(meshes, "torso")
    return kit.build(FILE, FIGURE, BIND, meshes, {c: (staged(c), n) for c, n in FRAMES.items()}, out,
                     {"recipe": "mod/graphics/source/models/mr_stein.py", "cameo": "Mr. Stein", **report})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the result (default: mod/summons/mr-stein)")
    ap.add_argument("--sheet", action="store_true", help="also write preview sheets next to it")
    ap.add_argument("--cards", action="store_true", help="also write the review cards (mod/graphics/wip/summon/alexander/)")
    a = ap.parse_args()
    out = (a.out / "ALEX.glb") if a.out else OUT
    rep = build(out)
    print(kit.report_json(rep))
    print(kit.report_json(kit.check(FILE, out)))
    title = "Mr. Stein (Alexander's summon, ALEX)"
    if a.cards:
        kit.cards(out, CARDS, "mr-stein", title, "anim01", 3, [0, 3, 26, 40], (8,), [3], more={"anim00": [0, 2]})
    if a.sheet:
        kit.preview(out, out.with_name("ALEX-close.png"), "anim01", [0, 3, 26, 40], yaws=(0, 35, 90, 180), size=(300, 320), close=True, title=title)
        kit.preview(out, out.with_name("ALEX-wide.png"), "anim01", [0, 40], yaws=(0, 35, 90, 180), size=(300, 320), title=title)


if __name__ == "__main__":
    main()
