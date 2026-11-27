"""Lil Jerry's Snap!s (FF7: Red XIII's limits), choreographed on his own battle model (T324; docs/LIMITS.md "Snaps").

    uv run python mod/graphics/source/models/lil_jerry_snaps.py              # the look files in mod/limits/lil_jerry/
    uv run python mod/graphics/source/models/lil_jerry_snaps.py --sheets DIR # and a preview sheet per clip
    uv run fs7 limits --record lil_jerry 3-2                                 # in the engine, next to FF7's

Lil Jerry is Kramer's fighting rooster (CA-15). His model is FF7's Red XIII rebuilt as a bird (lil_jerry_ff7.py): the
wings ride Red XIII's front legs, the legs his hind legs, the comb is the weapon (on the head, bone 5).

**Marcelino's Ring** (3-2, Earth Rave: ERAVE). Mikola: "keep Red XIII's ferocious 5-hit forward blitz: a neon
"LITTLE JERRY" bodega sign flashes, Kramer in a referee shirt blows a whistle, and Lil Jerry obliterates them in 0.2
seconds". Earth Rave's effect moves him from foe to foe and lands its five hits on its own clock; what is his:

* the close-up (model slot 42): the stare-down in the ring. Crouched, wings spread low, head up at the camera and
  pumping, waiting for the whistle; then he jolts up, wings flicked: it blew;
* container entry 0 (body slot 44, FF7's 126 frames, kept for the timing): FF7's blitz with the wings out and
  beating so fast they blur, the beak forward, a flurry of spur kicks at every hit; it ends with him rising into
* entry 1 (body slot 45, empty in FF7; the script already plays it): the proud rooster, chest out, wings folded back
  like fists on hips, tail up, and a crow, head thrown back; done before anyone knew it had started;
* the effect's sheets (mod/limits/lil_jerry.toml): the sprite of every hit's flash and the shower of sparks after it
  is Kramer the referee (`kramer_ref`: a neon drawing, his pompadour, the striped shirt, the whistle at his mouth, its
  blast lines; no face), and the light rays of hits 3-5 carry the bodega's neon sign (`neon_sign`): LITTLE JERRY;
* new geometry (T327): Earth Rave's ground mesh, drawn under the foe for a few frames at hits 4 and 5, is Kramer the
  referee (`kramer_mesh`), beside the foe, pointing, the whistle at his mouth.

The close-up stays FF7's 20 frames: a longer one desyncs this effect (docs/LIMITS.md "Lil Jerry's Snaps").

The comb rides the head (bone 5) at the place the installed model's idle holds it (FF7's own limit clip moved it from
the neck: T160).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import snap_kit as K  # noqa: E402
from cameo_kit import ROOT, ease  # noqa: E402

OUT = ROOT / "mod" / "limits" / "lil_jerry"

# RED13's skeleton (Lil Jerry): bone numbers by role. The figure faces the enemy (-z), up is -y, side A is +x.
HIPS, SPINE, CHEST, NECK, HEAD, JAW = 1, 2, 3, 4, 5, 14
WING_A = (16, 17, 18, 19, 20, 21)           # collar, shoulder, upper arm, forearm, wrist, primaries (Red XIII's paw)
WING_B = (22, 23, 24, 25, 26, 27)
LEG_A = (28, 29, 30, 31, 32, 33)            # hip, thigh, shin, shank, ankle, toes
LEG_B = (41, 42, 43, 44, 45, 46)
TAIL = (34, 35, 36, 37, 38, 39, 40)
FWD, UP, SIDE = np.array([0.0, 0.0, -1.0]), np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])


def speed_limit(bones, speed: float):
    """Per clip: no bone in `bones` turns more than `speed` degrees (relative to its parent) from one frame to the
    next; a bigger change is caught up over the following frames. Wings driven by `aim` could flip their roll or
    swing half round between two frames (T391's motion check: Mikola, "arms and head move in weird ways")."""
    prev: dict[int, np.ndarray] = {}
    def apply(p, f):
        for b in bones:
            want = p.local[b]
            if b in prev:
                step = math.degrees(math.acos(np.clip((np.trace(prev[b].T @ want) - 1) / 2, -1, 1)))
                if step > speed:
                    want = K.slerp(prev[b], want, speed / step)
                    p.local[b] = want
            prev[b] = want.copy()
        return p
    return apply


WING_BONES = WING_A + WING_B


def bird_neck():
    neck, head = K.natural_neck(NECK,80,20), K.natural_neck(HEAD,50,12)
    wing = speed_limit(WING_BONES + TAIL, 38)
    def apply(p,f):
        neck(p,f)
        wing(p,f)
        return head(p,f)
    return apply


def acted_clip(*args, legs: float | None = None, **kwargs):
    guard = bird_neck()
    if legs is None:
        return K.clip(*args, extra=guard, **kwargs)
    leg = speed_limit(LEG_A + LEG_B, legs)              # a run played faster than FF7's: its strides too
    return K.clip(*args, extra=lambda p, f: leg(guard(p, f), f), **kwargs)


def comb(rig: K.Rig):
    """The weapon track: the comb on the head where the idle holds it."""
    return K.held(HEAD, rig.grip(HEAD))


def wings(p: K.Pose, k: float = 1.0, lift: float = 0.0, back: float = 0.0) -> K.Pose:
    """Both wings spread out from the body by `k` (0: as they are), raised by `lift` (-1 down .. 1 up) and swept
    `back` (0 straight out .. 1 along the body): the fighting cock's display."""
    for side, (_, sh, up, fore, wrist, paw) in ((1, WING_A), (-1, WING_B)):
        out = K.unit(p.axis([side * (1 - .6 * back), -.35 - .6 * lift, .25 + .9 * back]))
        cur = p.direction(up)
        p.aim(up, K.unit(cur * (1 - k) + out * k))
        out2 = K.unit(p.axis([side * (1 - .5 * back), -.15 - .5 * lift, .55 + .8 * back]))
        p.aim(fore, K.unit(p.direction(fore) * (1 - k) + out2 * k))
        out3 = K.unit(p.axis([side * .7 * (1 - .4 * back), .1 - .3 * lift, .8]))
        p.aim(wrist, K.unit(p.direction(wrist) * (1 - k) + out3 * k))
    return p


def folded(p: K.Pose, k: float = 1.0) -> K.Pose:
    """The wings folded back and down against the body, elbows out a little: hands on hips."""
    for side, (_, sh, up, fore, wrist, paw) in ((1, WING_A), (-1, WING_B)):
        for bone, d in ((up, [side * .45, .55, .7]), (fore, [side * .15, .2, 1]), (wrist, [side * .05, .35, 1])):
            p.aim(bone, K.unit(p.direction(bone) * (1 - k) + K.unit(p.axis(d)) * k))
    return p


def beak_forward(p: K.Pose, k: float = 1.0, low: float = 0.0) -> K.Pose:
    """Neck stretched out ahead and the head down a little behind the beak: going in."""
    p.turn(NECK, p.axis(SIDE), 30 * k)           # the neck tips forward (about the side axis, +: the top goes ahead)
    p.turn(HEAD, p.axis(SIDE), (-14 + 12 * low) * k)   # the head back up behind it: the beak level, aimed
    return p


def chest_out(p: K.Pose, k: float = 1.0, crow: float = 0.0) -> K.Pose:
    """The proud rooster: up off the wings onto his legs (the body tipped up about the hips), chest out, neck tall,
    head level, tail cocked; `crow` throws the head back, beak to the sky."""
    p.turn(HIPS, p.axis(SIDE), -40 * k)          # the front end up: he stands on his legs
    p.turn(CHEST, p.axis(SIDE), -8 * k)
    p.turn(NECK, p.axis(SIDE), 26 * k - 14 * crow)
    p.turn(HEAD, p.axis(SIDE), 12 * k - 42 * crow)
    for i, bone in enumerate(TAIL[:3]):          # the tail cocked up
        p.turn(bone, p.axis(SIDE), (40 - 12 * i) * k)
    return p


# -- the close-up: the stare-down (model slot 42) -------------------------------------------------------------------

def stare_down(rig: K.Rig, n: int = 20) -> K.Clip:
    """Slot 42: in the ring. He drops low, wings spread out low on both sides (the display), the neck low and out, the
    head up at the camera, and pumps it twice; then he jolts up, head high, wings flicked up: the whistle. `n` frames:
    as long as FF7's idle there (20), because the effect's clock does not wait for a longer close-up (seen: with 36
    frames its camera reached the foes a second before he did)."""
    idle = rig.pose()
    t = n / 20

    def pose(f: int) -> K.Pose:
        p = idle.copy()
        k = ease(min(f / (5 * t), 1.0))
        p.move(p.axis([0, 40 * k, 0]))                       # down into a crouch
        wings(p, .9 * k, lift=-.5)
        p.turn(NECK, p.axis(SIDE), 18 * k)                   # the neck low and out, the head up: he stares the
        p.turn(HEAD, p.axis(SIDE), -26 * k)                  # camera down, the comb upright
        pump = 0.0
        for t0 in (6 * t, 10 * t):
            if t0 <= f < t0 + 3 * t:
                pump = math.sin((f - t0) / (3 * t) * math.pi)
        p.turn(NECK, p.axis(SIDE), 22 * pump)
        if f >= 15 * t:                                      # the whistle: he jolts up, head high, wings flicked up
            u = ease(min((f - 15 * t) / 2.5, 1.0))
            p.turn(NECK, p.axis(SIDE), -30 * u)
            chest_out(p, .55 * u)
            wings(p, .6 * u, lift=.9)
        return p
    return acted_clip(pose, n, weapon=comb(rig), about="stare-down")


# -- Marcelino's Ring (3-2, Earth Rave: ERAVE) --------------------------------------------------------------------

HITS = (41, 56, 75, 97, 116)       # entry 0 frames of Earth Rave's five hits (seen: 5.7, 6.7, 8.0, 9.5, 10.7 s; the clip from 3.0 s)
END = 108                          # from here he rises into the proud pose


def ring(rig: K.Rig) -> dict[int, K.Clip]:
    """Earth Rave's blitz, his: FF7's root path and leaps (the effect moves him to each foe and lands the hits on its
    own clock), the wings out and beating in a blur, the beak forward, a spur kick at each hit; from frame END he
    rises into the proud pose, which entry 1 holds and crows in."""
    ff7, _ = rig.ff7("ERAVE", 0)
    n = len(ff7)

    def proud(p: K.Pose, k: float, crow: float = 0.0) -> K.Pose:
        q = p.copy()
        chest_out(q, k, crow)
        folded(q, k)
        return q

    def pose(f: int) -> K.Pose:
        p = ff7[f].copy()
        if f < END:
            beat = math.sin(f * math.pi / 2)                 # a wing beat every 4 frames (T391: every frame read as
            #                                                   jitter, not a blur)
            wings(p, .95, lift=.35 * beat, back=.15)
            beak_forward(p, .8)
            for h in HITS:
                if h - 3 <= f <= h + 1:                      # the spur kick: a leg flung ahead at the foe
                    leg = LEG_A if (h // 3) % 2 else LEG_B
                    u = math.sin((f - h + 3) / 4 * math.pi)
                    p.turn(leg[1], p.axis(SIDE), -55 * u)
            return p
        k = ease(min((f - END) / 8, 1.0))
        wings(p, .95 * (1 - k), lift=0, back=.15)
        return proud(p, k)

    blitz = acted_clip(pose, n, weapon=comb(rig), about="the blitz")
    last = pose(n - 1)

    def strut(f: int) -> K.Pose:                             # entry 1: held, then the crow
        crow = ease(min(max(f - 8, 0) / 5, 1.0)) * (1 - ease(min(max(f - 30, 0) / 5, 1.0)))
        q = last.copy()
        chest_out(q, 0.0, crow)
        if 6 <= f < 14:                                      # two flaps before the crow
            wings(q, .9 * math.sin((f - 6) / 8 * math.pi), lift=.6 * math.sin((f - 6) * math.pi / 2))
        q.move(q.axis([0, -12 * crow, 0]) * -1)
        return q
    proud_clip = acted_clip(strut, 42, weapon=comb(rig), about="proud")
    return {0: blitz, 1: proud_clip}


# -- the effect's sheets: Kramer the referee and the neon sign ------------------------------------------------------

FONT = "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf"     # macOS; any rounded bold face will do


def _to_indices(light: np.ndarray, core: float = .6, glow: float = .1) -> np.ndarray:
    """A brightness field (0..1) as the sheet's indices: 1-3 a tube's hot core (1 is the brightest entry of every
    ERAVE palette row, 15 the darkest), 5-11 its glow, 0 (transparent) elsewhere. The effect adds its sprites to the
    picture, so a dark texel shows nothing and only the light reads."""
    return np.where(light > core, np.clip(np.rint(1 + (1 - light) / (1 - core) * 2), 1, 3),
                    np.where(light > glow, np.clip(np.rint(11 - (light - glow) / (core - glow) * 6), 5, 11), 0)
                    ).astype(np.uint8)


def _neon(draw_fn, size: tuple[int, int], s: int = 8, tube: float = 1.6) -> np.ndarray:
    """Draw with `draw_fn(d, s, width)` at `s` times the size, white lines of `tube` texels on black; returns the
    light field at size: the tube itself plus a soft glow round it."""
    from PIL import Image, ImageDraw, ImageFilter
    w, h = size
    big = Image.new("L", (w * s, h * s), 0)
    draw_fn(ImageDraw.Draw(big), s, max(1, int(tube * s)))
    glow = big.filter(ImageFilter.GaussianBlur(2.2 * s))
    core = np.asarray(big.resize(size, Image.LANCZOS), float) / 255
    halo = np.asarray(glow.resize(size, Image.LANCZOS), float) / 255
    return np.clip(np.maximum(core, halo * 1.6 * .5), 0, 1)


def _save(idx: np.ndarray, path: Path, tint=(255, 90, 150)) -> Path:
    from PIL import Image
    im = Image.fromarray(idx, "P")
    im.putpalette([0, 0, 0] + [round(c * (1 - (i - 1) / 15)) for i in range(1, 16) for c in tint] + [0] * 3 * 240)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


SIGN = "LITTLE JERRY"
RAYS = [(512 + 32 * k, y) for y in (128, 0) for k in range(8)]   # Earth Rave's flame frames on its sheet, in order:
#   the bottom row grows, the top row dies down; the rays of hits 3-5 are these frames stretched out from the hit


def neon_sign(path: Path) -> Path:
    """LITTLE JERRY, the bodega's neon sign, for Earth Rave's light rays: each ray is one of the sixteen frames of the
    flame on ERAVE.BIN's sheet (32 x 128 each; `RAYS`), stretched along its length from the hit outwards, so the sign
    runs up each frame from the flame's base (a ray draws a frame about twice its size both ways: seen). Over the frames it does what a neon sign does: the letters light one after another (the dark ones are
    dead glass) and then it burns, with a flicker. Returns the 256 x 256 drawing for the sheet at 512,0."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    w, h, s = 116, 28, 8
    f = ImageFont.truetype(FONT, int(15.5 * s))
    x0 = (w * s - f.getlength(SIGN)) / 2
    edges = [x0 + f.getlength(SIGN[:i]) for i in range(len(SIGN) + 1)]

    def strip(lit: int, level: float = 1.0) -> np.ndarray:
        on = Image.new("L", (w * s, h * s), 0)
        off = Image.new("L", (w * s, h * s), 0)
        for i, c in enumerate(SIGN):
            if c != " ":
                ImageDraw.Draw(on if i < lit else off).text((edges[i], h * s // 2), c, font=f, anchor="lm", fill=255)
        ImageDraw.Draw(on if lit else off).rounded_rectangle([s, s, (w - 2) * s, (h - 2) * s], radius=6 * s,
                                                             outline=255, width=int(.7 * s))
        glow = on.filter(ImageFilter.GaussianBlur(2.2 * s))
        size = (w, h)
        light = np.maximum(np.asarray(on.resize(size, Image.LANCZOS), float),
                           np.asarray(glow.resize(size, Image.LANCZOS), float) * .45) / 255 * level
        dead = np.asarray(off.resize(size, Image.LANCZOS), float) / 255
        idx = _to_indices(light)
        idx = np.where((idx == 0) & (dead > .5), 13, idx).astype(np.uint8)     # unlit tubes: dim glass
        return np.rot90(idx)                               # 28 x 116: the base of the flame (the sign's start) below

    sheet = np.zeros((256, 256), np.uint8)
    n = len(SIGN)
    for i, (x, y) in enumerate(RAYS):
        if i < 8:
            cell = strip(lit=min(n, round(n * (i + 1) / 7)))
        else:
            cell = strip(lit=n, level=.55 if i in (10, 13) else 1.0)
        sheet[y:y + 116, x - 512 + 2:x - 512 + 30] = cell
    return _save(sheet, path)


def kramer_ref(path: Path) -> Path:
    """Kramer the referee for the sprite of every hit's flash and the sparks after it (ERAVE.BIN's 48 x 48 at 256,128:
    FF7's ring of light), drawn in neon like the sign, side on and facing left: the tall pompadour swept up off his
    head, the head's outline (no face: no eyes, no mouth), the whistle in his mouth with three blast lines, the
    referee's shirt as bright stripes over his shoulders."""
    def draw(d, s, width):
        P = lambda pts: [(x * s, y * s) for x, y in pts]           # noqa: E731
        d.line(P([(5, 47), (6, 38), (13, 33), (24, 32), (35, 33), (42, 38), (43, 47)]), fill=255, width=width,
               joint="curve")                                       # the shoulders
        for x in (11, 17, 23, 29, 35):                             # the stripes
            d.line(P([(x, 35), (x, 47)]), fill=255, width=int(width * 1.3))
        d.line(P([(21, 32), (21, 28)]), fill=255, width=width)     # the neck
        d.line(P([(29, 31), (29, 26)]), fill=255, width=width)
        d.ellipse([16 * s, 13 * s, 33 * s, 29 * s], outline=255, width=width)     # the head
        d.line(P([(18, 16), (16, 9), (19, 3), (26, 1), (33, 3), (36, 8), (34, 15), (32, 18)]), fill=255,
               width=width, joint="curve")                          # the pompadour, high and swept back
        d.line(P([(21, 10), (25, 5), (31, 6)]), fill=255, width=max(1, width * 2 // 3))
        d.rounded_rectangle([7 * s, 21 * s, 17 * s, 26 * s], radius=2 * s, fill=255)  # the whistle at his mouth
        d.ellipse([4 * s, 20 * s, 11 * s, 27 * s], outline=255, width=width)
        for x0, y0, x1, y1 in ((3, 19, 0, 15), (2, 23.5, -1, 23.5), (3, 28, 0, 32)):  # the blast
            d.line(P([(x0, y0), (x1, y1)]), fill=255, width=width)
    return _save(_to_indices(_neon(draw, (48, 48), tube=1.4)), path, tint=(255, 230, 160))


# -- Kramer the referee: new geometry in the effect (T327) ---------------------------------------------------------

GROUND = 0x1ACD0        # ERAVE's ground mesh (170 vertices, 4,260 bytes): drawn under the foe at hits 4 and 5, a few
#                         frames each, opaque (seen: a test box there stood at the foe, a little taller than an MP)
# FF7 draws this mesh additively with GTE depth-cue whitening (its render block in the scratchpad, 0x1F800000: +4 =
# 0x28, bit 3 semitransparent, bit 5 both faces; +0xA = 0x80), so any colour came out white (T324). GROUND_SOLID clears
# bit 3 and +0xA at that one draw (docs/LIMITS.md "Solid props and attachment callbacks"): he is drawn in his colours.
GROUND_SOLID = [
    {"at": "0xd6c", "old": "28000234", "new": "20000234", "about": "ground mesh render flags 0x28 -> 0x20: opaque, both faces"},
    {"at": "0xd78", "old": "80000234", "new": "00000234", "about": "ground mesh +0xA 0x80 -> 0: no depth-cue whitening"},
]
SKIN, WHITE, SILVER = (236, 184, 140), (240, 240, 236), (210, 210, 220)
HAIR, SLACKS, SHOE, BLACK = (60, 40, 28), (70, 70, 84), (28, 20, 16), (16, 16, 16)


def kramer_mesh(at=(560.0, 0.0, 0.0), size: float = 1.35) -> "object":
    """Kramer as the referee, standing beside the foe in ERAVE's ground mesh's frame (FF7 units, y down, the floor
    at y = 0), facing the camera's side: tall and lean, the black-and-white striped referee shirt (its facets
    alternate, so the stripes run down him), grey slacks, the right hand up holding the whistle at his mouth, the left
    arm out flat, pointing: foul! The tall pompadour swept up and back. No face: the head is plain skin."""
    from cameo_kit import Soup, box, facets, tube
    x0, _, z0 = at
    P = lambda x, y, z=0.0: (x + 0.0, y + 0.0, z + 0.0)      # noqa: E731  (built at the origin, then scaled and placed)
    parts = []
    for side in (-1, 1):                                    # legs and shoes
        parts.append(tube([P(side * 40, -440), P(side * 50, -30)], [40, 30], SLACKS,
                          sides=4, caps=False))
        parts.append(box(P(side * 50 - 26, -36, -20), P(side * 50 + 26, 0, 70), SHOE))
    tris, cols = [], []                                     # the shirt: vertical strips round him, black and white
    n = 12
    for k in range(n):
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        ring = lambda a, y, rx, rz: P(rx * math.cos(a), y, rz * math.sin(a))      # noqa: E731
        q = [ring(a0, -430, 78, 50), ring(a1, -430, 78, 50), ring(a1, -690, 100, 60), ring(a0, -690, 100, 60)]
        c = WHITE if k % 2 else BLACK
        tris += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
        cols += [c, c]
        tris.append((P(0, -700), ring(a0, -690, 100, 60), ring(a1, -690, 100, 60)))   # the shoulders' top
        cols.append(WHITE)
    parts.append(facets(tris, cols, P(0, -560), lit=(.4, .3)))
    sh_r, sh_l = P(-100, -680), P(100, -680)
    mouth = P(-10, -770, 60)
    parts.append(tube([sh_r, P(-130, -600, 60), mouth], [30, 26, 22], SKIN, sides=4))                 # right arm up
    parts.append(tube([sh_l, P(260, -690), P(430, -700)], [30, 26, 20], SKIN, sides=4))               # left arm out
    parts.append(tube([sh_l, P(190, -688)], [36, 32], BLACK, sides=4, caps=False))                    # its sleeve
    parts.append(tube([P(0, -690), P(0, -730)], [28, 28], SKIN, sides=4, caps=False))                # the neck
    parts.append(tube([P(0, -722, 4), P(0, -790, 10), P(0, -866, -4)], [42, 54, 34], SKIN, sides=5))                                                                       # the head
    parts.append(tube([P(0, -836, 30), P(0, -900, 10), P(0, -950, -30), P(0, -930, -80)], [46, 48, 40, 18], HAIR,
                      sides=5))                                                                       # the pompadour
    parts.append(box(P(-34, -786, 50), P(14, -762, 110), SILVER))                                     # the whistle
    return Soup.join(parts).scaled(size).moved((x0, 0.0, z0))


# -- Pecking Order (1-1, Sled Fang: SLDFANG): the effect's sheet -----------------------------------------------------

def _paletted(idx: np.ndarray, path: Path, colours: list[tuple[int, int, int]]) -> Path:
    from PIL import Image
    im = Image.fromarray(idx.astype(np.uint8), "P")
    im.putpalette([0, 0, 0] + [v for c in colours for v in c] + [0] * 3 * (255 - len(colours)))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


# SLDFANG's entries 1-15 for both palette rows, drawn solid (opaque: the whole sheet is repainted, 0 is clear).
FEATHER_COLOURS = [(250, 246, 232), (226, 206, 160), (236, 124, 36), (178, 72, 28), (104, 40, 18), (34, 96, 62),
                   (34, 26, 20)] + [(178, 72, 28)] * 8


def _feather(d, cx: float, cy: float, length: float, angle: float, width: float, fill: int, s: int) -> None:
    """One feather: a long vane pointed at both ends, a dark tip, a pale quill down the middle."""
    ux, uy = math.cos(angle), math.sin(angle)
    vx, vy = -uy, ux
    pts = []
    for t in np.linspace(-1, 1, 9):
        w = width * math.sqrt(max(0.0, 1 - t * t)) * (1.15 if t < 0 else .85)
        pts.append((cx + ux * t * length / 2 + vx * w, cy + uy * t * length / 2 + vy * w))
    for t in np.linspace(1, -1, 9):
        w = width * math.sqrt(max(0.0, 1 - t * t)) * (1.15 if t < 0 else .85)
        pts.append((cx + ux * t * length / 2 - vx * w * .8, cy + uy * t * length / 2 - vy * w * .8))
    d.polygon([(x * s, y * s) for x, y in pts], fill=7)
    d.polygon([(cx * s + (x - cx) * s * .82, cy * s + (y - cy) * s * .82) for x, y in pts], fill=fill)
    tip = [(cx + ux * length * .32 + vx * width * .5, cy + uy * length * .32 + vy * width * .5),
           (cx + ux * length * .5, cy + uy * length * .5),
           (cx + ux * length * .32 - vx * width * .4, cy + uy * length * .32 - vy * width * .4)]
    d.polygon([(x * s, y * s) for x, y in tip], fill=5 if fill != 6 else 7)
    d.line([((cx - ux * length * .62) * s, (cy - uy * length * .62) * s),
            ((cx + ux * length * .4) * s, (cy + uy * length * .4) * s)], fill=1, width=max(1, int(s * .9)))


def feather_sheet(path: Path) -> Path:
    """All of SLDFANG.BIN's sheet (256 x 192): the three glowing orbs (the sparks that fly off every hit) become a
    single big rust feather, then a white one, then a cream one (a green one read as a leaf); the eight 32 x 128 frames of the dust trail he
    kicks up become a puff of feathers that bursts and drifts apart: a cockfight."""
    from PIL import Image, ImageDraw
    s = 6
    big = Image.new("L", (256 * s, 192 * s), 0)
    d = ImageDraw.Draw(big)
    for cx, fill, ang in ((31, 4, -.7), (95, 1, .5), (159, 2, -1.1)):           # the sparks: one feather each
        _feather(d, cx, 31, 56, ang, 12, fill, s)
    rng = np.random.default_rng(3)
    for k in range(8):                                                          # the trail: feathers burst, drift
        x0 = 32 * k
        n = (3, 5, 6, 7, 7, 6, 4, 3)[k]
        spread = 6 + 3 * k
        for j in range(n):
            cy = 64 + 128 - 14 - (100 * (j + .5) / n) * min(1, .45 + .1 * k)
            cx = x0 + 16 + rng.uniform(-1, 1) * min(spread, 9)
            size = (14 + 10 * rng.random()) * (1 - .05 * k)
            fill = (4, 3, 1, 4, 6, 3, 4)[j % 7]
            _feather(d, cx, cy, size, rng.uniform(0, math.pi), size * .24, fill, s)
    idx = np.asarray(big.resize((256, 192), Image.NEAREST))
    return _paletted(idx, path, FEATHER_COLOURS)


# -- T391: the new set (Fly the Coop, Chicken Dance, Hot Wings, Pillow Fight, Rotisserie) ---------------------------

def extended(rig: K.Rig, effect: str, entry: int, action, extra: int = 0, weapon=None, about: str = "") -> K.Clip:
    """FF7's clip `entry` of `effect` with `action(pose, f, n)` on every frame, run on `extra` frames past its end
    (the pose of FF7's last frame held for the action to change): the camera waits on its last shot while a clip
    finishes (docs/LIMITS.md "Snaps: what the attacker does"), so the after-beat costs no sync."""
    ff7, _ = rig.ff7(effect, entry)
    n = len(ff7)

    def pose(f: int) -> K.Pose:
        p = ff7[min(f, n - 1)].copy()
        action(p, f, n)
        return p
    return acted_clip(pose, n + extra, weapon=weapon or comb(rig), about=about)


def pulse(f: float, centre: float, width: float) -> float:
    return max(0.0, 1.0 - abs(f - centre) / width)


def ramp(f: float, a: float, b: float) -> float:
    """0 before a, 1 after b, eased between."""
    return ease(min(max((f - a) / max(b - a, 1e-6), 0.0), 1.0))


# -- Pillow Fight (2-2, Stardust Ray: SDUST) ------------------------------------------------------------------------
#
# Stardust Ray: he leaps (entry 0, 29 frames), the night sky fills with sparkles that rain on the foes (the hits: the
# ray mesh 0x72D8 streaks in, the floor glow 0x7428 lies under them), he lands (entry 2, 8 frames) and the camera
# holds a wide shot of the arena. Here the sparkles are feathers, the hit flashes and the streaks are pillows, the
# floor glow a heap of feathers; he lands in it, freezes, stares at the feathers and is appalled (a bird, in a
# pillow fight), then shakes one off. The after-beat runs on past FF7's landing (the camera waits on its shot).

PILLOW_RAY = 0x72D8          # 13 vertices, 336 bytes: the streak that flies in at each volley (y is its length)
FEATHER_FLOOR = 0x7428       # 884 bytes: the flat glow under the foes (x, z; y = 0)
PILLOW_WHITE, PILLOW_SHADE, PILLOW_TICK = (226, 224, 216), (176, 174, 168), (130, 150, 196)
PILLOW_SIDE, PILLOW_UNDER, PILLOW_SEAM = (196, 198, 204), (168, 182, 214), (120, 140, 196)
# (the pillow is a little smaller than the streak and never pure white: it flies past the camera, and a big white
# one filled the screen for two frames: a white-out)


def pillow_mesh() -> dict:
    """A plump pillow along the streak's length (y): a puffed middle (white on top, pale blue below) and thin, wider
    ends, so the four corners poke out; the ends shade to a blue seam (gouraud colours per corner)."""
    from cameo_kit import facets
    W, Wm, H = 135, 100, 75
    ya, ym, yb = -770, -550, -330
    aL, aR, bL, bR = (-W, ya, 0), (W, ya, 0), (-W, yb, 0), (W, yb, 0)
    L, R, T, B = (-Wm, ym, 0), (Wm, ym, 0), (0, ym, H), (0, ym, -H)
    c = {aL: PILLOW_SEAM, aR: PILLOW_SEAM, bL: PILLOW_SEAM, bR: PILLOW_SEAM, L: PILLOW_SIDE, R: PILLOW_SIDE,
         T: PILLOW_WHITE, B: PILLOW_UNDER}
    tris = []
    for e0, e1 in ((aL, aR), (bL, bR)):
        for mid in (T, B):
            tris += [(e0, e1, mid), (e1, R, mid), (e0, mid, L)]
    return K.mesh_json(facets(tris, [[c[v] for v in t] for t in tris], centre=(0, ym, 0)),
                       note="a plump pillow flying in (the streak)")


def feather_floor_mesh() -> dict:
    """The floor glow as a heap of white feathers: a ragged white blob (a fan of 12, every rim point jittered) with a
    grey outer ring, flat on the floor."""
    from cameo_kit import Soup, facets
    rng = np.random.default_rng(11)
    n = 12
    inner = [700 * (0.75 + 0.35 * rng.random()) for _ in range(n)]
    outer = [r * (1.25 + 0.25 * rng.random()) for r in inner]
    tris, cols = [], []
    for k in range(n):
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        p = lambda a, r: (r * math.cos(a), 0.0, r * math.sin(a))          # noqa: E731
        tris.append([(0.0, 0.0, 0.0), p(a0, inner[k]), p(a1, inner[(k + 1) % n])])
        cols.append(PILLOW_WHITE)
        tris += [[p(a0, inner[k]), p(a0, outer[k]), p(a1, outer[(k + 1) % n])],
                 [p(a0, inner[k]), p(a1, outer[(k + 1) % n]), p(a1, inner[(k + 1) % n])]]
        cols += [PILLOW_SHADE, PILLOW_SHADE]
    soup = facets(tris, cols, centre=(0, 300, 0))
    return K.mesh_json(soup, note="a heap of feathers on the floor (the glow under the foes)")


# SDUST's palette entries 1-15 for rows 0-2 (lil_jerry.toml): drawn additively over the black sky, so the feathers
# are mid greys (dozens overlap: at full white they burned the screen, T375); 3, 9 and 15 also dot the night sky.
FEATHER_SKY = [(210, 208, 200), (170, 168, 160), (150, 150, 150), (120, 118, 112), (96, 94, 90), (72, 70, 66),
               (140, 120, 90), (60, 58, 54), (40, 40, 60), (36, 34, 30), (24, 24, 22), (16, 16, 14), (10, 10, 9),
               (5, 5, 4), (0, 0, 33)]


def pillow_sheet(path: Path) -> Path:
    """SDUST.BIN's sprite cells (paste at 0,0, 96 x 96): the big star of every sparkle is a feather, drawn on the
    diagonal (a pale quill, a grey vane, a darker tip); the two glow balls (the hit flashes) are puffs of three small
    feathers (little pillows there read as grey boxes: the pillows are the streak mesh)."""
    from PIL import Image, ImageDraw
    s = 8
    big = Image.new("L", (96 * s, 96 * s), 0)
    d = ImageDraw.Draw(big)
    # the feather in the star's 64 x 64 cell: index 5 vane, 4 its lighter half, 1 the quill, 7 the tip
    cx, cy, length, width = 32, 32, 58, 11
    ang = -math.pi / 4
    ux, uy = math.cos(ang), math.sin(ang)
    vx, vy = -uy, ux
    for side, fill in ((1, 4), (-1, 5)):
        pts = [(cx - ux * length / 2, cy - uy * length / 2)]
        for t in np.linspace(-1, 1, 11):
            w = width * math.sqrt(max(0.0, 1 - t * t)) * (1.1 if t < 0 else .8)
            pts.append((cx + ux * t * length / 2 + side * vx * w, cy + uy * t * length / 2 + side * vy * w))
        d.polygon([(x * s, y * s) for x, y in pts], fill=fill)
    for k in range(5):                                       # notches in the vane: it reads as a feather
        t = -.5 + .25 * k
        x0, y0 = cx + ux * t * length / 2, cy + uy * t * length / 2
        d.line([(x0 * s, y0 * s), ((x0 + vx * width + ux * 4) * s, (y0 + vy * width + uy * 4) * s)], fill=0, width=s)
    d.polygon([((cx + ux * length * .32 + vx * 6) * s, (cy + uy * length * .32 + vy * 6) * s),
               ((cx + ux * length * .5) * s, (cy + uy * length * .5) * s),
               ((cx + ux * length * .32 - vx * 5) * s, (cy + uy * length * .32 - vy * 5) * s)], fill=7)
    d.line([((cx - ux * length * .58) * s, (cy - uy * length * .58) * s),
            ((cx + ux * length * .45) * s, (cy + uy * length * .45) * s)], fill=1, width=int(1.6 * s))
    for bx, by in ((80, 16), (16, 80)):                      # the glow balls: a puff of three small feathers
        for k, (dx, dy, a) in enumerate(((-4, -3, .3), (4, -1, 2.1), (0, 5, -1.0))):
            fx, fy = bx + dx, by + dy
            ux2, uy2 = math.cos(a), math.sin(a)
            pts = []
            for t in np.linspace(-1, 1, 7):
                w = 3.2 * math.sqrt(max(0.0, 1 - t * t))
                pts.append((fx + ux2 * t * 8 - uy2 * w, fy + uy2 * t * 8 + ux2 * w))
            for t in np.linspace(1, -1, 7):
                w = 2.4 * math.sqrt(max(0.0, 1 - t * t))
                pts.append((fx + ux2 * t * 8 + uy2 * w, fy + uy2 * t * 8 - ux2 * w))
            d.polygon([(x * s, y * s) for x, y in pts], fill=(4, 5, 4)[k])
            d.line([((fx - ux2 * 9) * s, (fy - uy2 * 9) * s), ((fx + ux2 * 7) * s, (fy + uy2 * 7) * s)], fill=1,
                   width=s)
    idx = np.asarray(big.resize((96, 96), Image.NEAREST))
    return _paletted(idx, path, FEATHER_SKY)


def pillow_fight(rig: K.Rig) -> dict[int, K.Clip]:
    """Stardust Ray's leap and landing with the wings beating (he flies up into the sky he fills with feathers);
    entry 2 runs on 84 frames: he lands, the storm passes, and in the wide shot he looks up, freezes, stares at the feathers coming down, recoils
    appalled (head pulled back, wings up and spread, beak open) and shakes one off his comb."""
    def leap(p: K.Pose, f: int, n: int) -> None:
        wings(p, .9, lift=.6 * math.sin(f * math.pi / 2), back=.2)

    def land(p: K.Pose, f: int, n: int) -> None:
        if f < n:
            wings(p, .9 * (1 - f / n), lift=.3, back=.2)
            return
        g = f - n - 20                                        # the storm is on the foes for 20 more frames: then
        if g < 0:                                             # the wide shot, the last feathers falling
            return
        look = ramp(g, 0, 4) * (1 - ramp(g, 24, 27))          # looks up and over at them, turning to follow one
        p.turn(NECK, p.axis(SIDE), -18 * look)
        p.turn(HEAD, p.axis(SIDE), -20 * look)
        p.turn(HEAD, p.axis(UP), 30 * look * math.cos(g * math.pi / 24))
        stare = ramp(g, 12, 15) * (1 - ramp(g, 24, 27))        # freezes, leans in, head cocked: is that a feather?
        p.turn(HEAD, p.axis(FWD), 25 * stare)
        p.turn(NECK, p.axis(SIDE), 18 * stare)
        # the battle camera is back (closer) by about g = 27: the recoil is for it, big and held
        horror = ramp(g, 25, 30) * (1 - ramp(g, 53, 58))
        hop = math.sin(min(max(g - 26, 0), 6) / 6 * math.pi)  # a jump straight up in fright
        chest_out(p, 1.3 * horror)
        wings(p, horror, lift=1.0, back=0.0)
        p.turn(JAW, p.axis(SIDE), 38 * horror)
        p.move(p.axis([0, -90 * horror - 160 * hop, 120 * horror]))
        if 30 <= g < 54:                                      # up there, a shocked tremble, the wings shaking
            p.turn(HEAD, p.axis(UP), 7 * math.sin(g * math.pi / 1.5))
            wings(p, .25 * abs(math.sin(g * math.pi / 2)), lift=1.0)
        if g >= 54:                                           # and shakes it off, offended: a full-body shiver
            sh = math.sin((g - 54) * math.pi / 2) * (1 - ramp(g, 60, 64))
            p.turn(HEAD, p.axis(UP), 20 * sh)
            p.turn(HIPS, p.axis(UP), 8 * sh)
            wings(p, .7 * abs(sh), lift=.3)
    return {0: extended(rig, "SDUST", 0, leap, about="the leap, flapping"),
            1: extended(rig, "SDUST", 1, leap, about="in the sky, flapping"),
            2: extended(rig, "SDUST", 2, land, extra=84, about="lands in the feathers: appalled")}


# -- Chicken Dance (1-2, Lunatic High: LUNATIC) ---------------------------------------------------------------------
#
# Lunatic High: he rears and howls (entry 0, 29 frames) in a low front shot, the light column and the puffs rise round
# the party, the camera climbs to a top-down view. Here he does the wedding chicken dance: beak, flap, wiggle, clap,
# four beats each, twice through, the tempo climbing from three frames a beat to one and a half (the speed-up is the
# Haste), and a ta-da. The camera holds the front shot for the dance (camera 0x56's waits, `DANCE_HOLD`); the light
# column (mesh 0x1936C, the white-out at 4 s) is gone; the puffs are dimmed so his feet show.

LUNATIC_COLUMN = 0x1936C
DANCE_IN, DANCE_BEATS, DANCE_LEN, DANCE_TADA = 5, 32, 64, 14
DANCE_FRAMES = DANCE_IN + DANCE_LEN + DANCE_TADA
DANCE_YAW = -70                                  # degrees he turns from the enemy towards camera 0x56's front shot
DANCE_HOLD = 2 * (DANCE_FRAMES - 29)             # camera frames (30 a second) the front shot is held longer


def dance_phase(f: float) -> float:
    """Beats danced by frame f of the dance: the rate climbs from 1/3 to 2/3 of a beat a frame, 32 beats in 64."""
    r0, r1 = 1 / 3, 2 / 3
    f = min(max(f, 0.0), DANCE_LEN)
    return r0 * f + (r1 - r0) * f * f / (2 * DANCE_LEN)


def clap(p: K.Pose, k: float, closed: float) -> K.Pose:
    """Both wings forward, tips meeting in front of the chest when `closed` is 1, apart when 0."""
    for side, (_, sh, up, fore, wrist, paw) in ((1, WING_A), (-1, WING_B)):
        a = K.unit(p.axis([side * (.55 - .45 * closed), -.1, -1.0]))
        p.aim(up, K.unit(p.direction(up) * (1 - k) + a * k))
        b = K.unit(p.axis([side * (.35 - .65 * closed), 0, -1.0]))
        p.aim(fore, K.unit(p.direction(fore) * (1 - k) + b * k))
        p.aim(wrist, K.unit(p.direction(wrist) * (1 - k) + b * k))
    return p


def chicken_dance(rig: K.Rig) -> K.Clip:
    idle = rig.pose()

    def stance(p: K.Pose, k: float, turn: float | None = None) -> K.Pose:
        p.local[0] = K.axis_angle(UP, DANCE_YAW * (k if turn is None else turn)) @ p.local[0]   # to the camera
        chest_out(p, .8 * k)                     # up on his legs, chest out
        folded(p, .7 * k)
        return p

    def pose(f: int) -> K.Pose:
        p = idle.copy()
        if f < DANCE_IN:                         # the count-in: he straightens up, wings tucked
            return stance(p, ease(f / DANCE_IN))
        g = f - DANCE_IN
        stance(p, 1.0, turn=1 - ramp(g - DANCE_LEN, 6, DANCE_TADA - 1))   # turns back to the foes for the idle
        if g >= DANCE_LEN:                       # ta-da: wings flung wide, chest out, a crow
            t = ramp(g - DANCE_LEN, 0, 5)
            chest_out(p, .35 * t, crow=t * (1 - ramp(g - DANCE_LEN, 9, 12)))
            wings(p, t, lift=.8)
            p.turn(JAW, p.axis(SIDE), 30 * t * (1 - ramp(g - DANCE_LEN, 9, 12)))
            return K.blend(p, idle, ramp(g - DANCE_LEN, 7, DANCE_TADA - 1))   # back into the idle: no snap
        b = dance_phase(g)
        move, u = int(b // 4) % 4, b % 1.0
        beat = math.sin(math.pi * u)             # 0 -> 1 -> 0 within each beat
        inmove = b % 4                           # a move eases in and out over half a beat: no snap between moves
        env = ease(min(1.0, inmove / .5, (4 - inmove) / .5))
        p.move(p.axis([0, 10 * beat, 0]))        # a bounce on every beat
        if move == 0:                            # BEAK: the beak snaps open and shut, head pecking forward
            p.turn(JAW, p.axis(SIDE), 32 * beat)
            p.turn(NECK, p.axis(SIDE), 14 * beat)
        elif move == 1:                          # FLAP: chicken wings, elbows out and in
            wings(p, .85 * beat * env, lift=.1, back=.35)
        elif move == 2:                          # WIGGLE: down low, tail and rump wagging side to side
            side = 1 if int(b) % 2 else -1
            p.move(p.axis([0, 45 * env, 0]))
            p.turn(HIPS, p.axis(UP), 12 * side * beat)
            for i, bone in enumerate(TAIL[:3]):
                p.turn(bone, p.axis(UP), (22 - 5 * i) * side * beat)
        else:                                    # CLAP: wings clap in front of his chest
            clap(p, env, beat)
        return p
    return acted_clip(pose, DANCE_FRAMES, weapon=comb(rig), about="the chicken dance, faster and faster")


def dance_camera() -> list[dict]:
    """Camera 0x56 (Lunatic High's alone) holds its low front shot for the dance: the position script's wait before
    the climb to the top-down view (`DA F5 0A F4`) and the focus script's first wait (`F5 30 F4`), `DANCE_HOLD`
    frames longer. Offset edits, per CAMDAT file: the position script opens with a negative coordinate (an FF byte
    that is not its end) and CAMDAT2's has one byte more (`DF DC DB`)."""
    from fs7 import config, lzss, snapcode
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    out = []
    try:
        for name in snapcode.camera_files(d):
            data = lzss.decompress(d.read(name))
            pos = snapcode.script_at(data, 0, 0x56, 0)
            o = data.index(bytes.fromhex("daf50af4e400b80b"), pos, pos + 64) - pos + 2
            foc = snapcode.script_at(data, 1, 0x56, 0)
            assert data[foc + 9:foc + 12] == bytes.fromhex("f530f4"), name
            out += [{"id": 0x56, "script": 0, "offset": o, "old": "0a", "new": f"{0x0A + DANCE_HOLD:02x}", "file": name},
                    {"id": 0x56, "script": 1, "offset": 10, "old": "30", "new": f"{0x30 + DANCE_HOLD:02x}", "file": name}]
    finally:
        d.close()
    return out


def empty_mesh(effect: str, at: int, about: str) -> dict:
    from fs7 import battlemodel as bm
    old = next(m for o, _, m in K.effect_meshes(effect) if o == at)
    raw = bm.Mesh([], [], old.pages).encode()
    return {"hex": raw.hex(), "bytes": len(raw), "about": about}


# -- Fly the Coop (1-1, Sled Fang: SLDFANG) and the SLDFANG props -------------------------------------------------
#
# Sled Fang: the camera looks back from behind the foe while he runs at it (entry 1, 25 frames, its root path takes
# him from home towards the foe), dashes through (entries 2 and 3) and leaps home (entry 4). Here Kramer's apartment
# door stands in front of him at the start; he scrabbles in place behind it, revving, then bursts through it: the
# door flies off its hinges and slams flat, and he tears down the hall at the foe, feathers flying (SLDFANG's sheet).
# The door is drawn by lil_jerry_props' callback on SLDFANG's watchdog job (the file has no meshes of its own).

DOOR_AHEAD = 780             # the door's distance in front of his root at the start (his beak is 500 ahead)
DOOR_BURST = 9               # effect frames (the watchdog's count, 15 a second) until his beak hits it
RUN_HOLD = 6                 # clip frames he revs behind the door before FF7's run, played 1.3 times as fast
DOOR_SIGN = -1               # world z per "ahead" (which way the party faces in battle)


def door_track() -> "object":
    import lil_jerry_props as P
    t = P.Track()
    z = DOOR_SIGN * DOOR_AHEAD
    t.add(1, 0, off=(0, 0, z), flags=P.CAPTURE)          # the floor under him, now: the door stands in front of it
    t.add(DOOR_BURST - 1, 0, off=(0, 0, z))
    for k in range(1, 7):                                 # off its hinges: it topples forward and skids
        u = k / 6
        t.add(1, 0, rot=(DOOR_SIGN * 1024 * u * u, 0, 0), off=(0, -60 * math.sin(math.pi * u), z + DOOR_SIGN * 90 * k))
    t.add(60, 0, rot=(DOOR_SIGN * 1024, 0, 0), off=(0, 0, z + DOOR_SIGN * 560))   # flat on the floor
    return t


def fly_the_coop(rig: K.Rig) -> dict[int, K.Clip]:
    """Entry 1: behind the door he scrabbles in place (legs a blur, head down, wings back), then bursts out along
    FF7's root path, legs whirring; entries 2-4: FF7's dash, hit and leap home, wings swept back, beak first (Hot
    Wings plays them too). Entry 0, which no script plays, is cut to one frame: the container needs the room."""
    ff7, _ = rig.ff7("SLDFANG", 1)
    n1 = len(ff7)

    def run_pose(f: int) -> K.Pose:
        if f < RUN_HOLD:                                  # revving behind the door: low, scrabbling in place
            p = ff7[0].copy()
            p.move(p.axis([0, 30, 0]))
        else:                                             # then FF7's whole run in what is left: comic speed
            t = (f - RUN_HOLD) / (n1 - 1 - RUN_HOLD) * (n1 - 1)
            a, b = int(t), min(int(t) + 1, n1 - 1)
            p = K.blend(ff7[a], ff7[b], t - a)
        wings(p, .8, lift=.2, back=.9)                    # swept back: going fast
        beak_forward(p, 1.0)
        if f < RUN_HOLD:                                  # behind the door the legs whirr (a stride every 4 frames);
            kick = math.sin(f * math.pi / 2) * (1 - ramp(f, RUN_HOLD - 3, RUN_HOLD))   # then FF7's own gallop,
            p.turn(LEG_A[1], p.axis(SIDE), 35 * kick)                                  # played fast, takes over
            p.turn(LEG_B[1], p.axis(SIDE), -35 * kick)
        return p

    def dash(p: K.Pose, f: int, n: int) -> None:
        wings(p, .8, lift=.2, back=.9)
        beak_forward(p, 1.0)
    return {0: acted_clip(lambda f: rig.pose(), 1, weapon=comb(rig), about="unplayed (FF7's 48 frames: room for Hot Wings)"),
            1: acted_clip(run_pose, n1, weapon=comb(rig), legs=40, about="behind the door: revving; bursts through"),
            2: extended(rig, "SLDFANG", 2, dash, about="the dash"),
            3: extended(rig, "SLDFANG", 3, dash, about="through the foe"),
            4: extended(rig, "SLDFANG", 4, dash, about="home")}


# -- Hot Wings (2-1, Blood Fang: SLDFANG) ---------------------------------------------------------------------------
#
# Blood Fang: after the close-up the camera holds a close side shot of him, then pans with his run at the foe (entry
# 1 of the file, 25 frames); he dashes through (2, 3: the drain) and leaps home (4). Here a plate of buffalo wings
# stands in front of him; he notices it, dips, comes up with a wing in his beak and chews, happy; stops mid-chew,
# looks down at the plate, looks at us, and recoils in horror (he is a chicken); spits it out, and the run, the
# dash and the drain go on anyway. The meal is MEAL clip frames before FF7's run (entry 5, which only this Snap!
# plays: script 62, with Fly the Coop's dash, hit and leap home), so Blood Fang's master steps and camera 0x53's
# first waits are moved MEAL later (lil_jerry_props.blood_later, `wings_camera`).

MEAL = 18                     # clip frames of the meal before the run
PLATE_AHEAD = 520             # the table in front of his root (his beak is 500 ahead) ...
PLATE_SIDE = 300              # ... and to one side, so the front camera sees it beside him
COUNT_LAG = 3                 # the watchdog's count starts about this many clip frames after the clip
WING_IN_BEAK = (5, 13)        # clip frames he has a wing in his beak
TABLE_TURN = 35               # degrees his neck turns to the table (it is on his left: +)
HOT_WINGS_SCRIPT = "e8 fc 00 e0 ea f4 19 f3 ec f0 d8 0d dc 02 d8 12 1a 00 31 d1 20 03 00 00 04 f0 f7 06 2e 2f fa f0 30 e5 ee"
#   FF7's 62 with entry 5 (0x31) for the run-up, the dash sound (D8 .. 1A 00) moved to the run, a short laugh
#   (SFX 732) at the horror, and Fly the Coop's entries 2-4 (0x2E 0x2F 0x30) for the dash, hit and leap home


def plate_track() -> "object":
    import lil_jerry_props as P
    t = P.Track()
    z = DOOR_SIGN * PLATE_AHEAD
    t.add(1, 2, off=(PLATE_SIDE, 0, z), flags=P.CAPTURE)
    t.add(MEAL + 12 - COUNT_LAG, 2, off=(PLATE_SIDE, 0, z))          # until he has run past it
    return t


def wing_track() -> "object":
    import lil_jerry_props as P
    t = P.Track()
    a, b = (f - COUNT_LAG for f in WING_IN_BEAK)
    yaw = math.radians(TABLE_TURN)                           # his beak points at the table: 35 degrees to his left
    bx, bz = 170 * math.sin(yaw), DOOR_SIGN * 170 * math.cos(yaw)    # (his left is world +x, ahead world -z)
    t.add(a, -1)
    t.add(b - a, 1, rot=(0, -int(TABLE_TURN / 360 * 4096), 0), off=(bx, 20, bz), flags=P.LIVE | (HEAD << 8))
    for k in range(4):                                       # spat out: it drops to the floor in front of him
        t.add(1, 1, rot=(0, 0, 300 * k), off=(bx, 20 + 60 * k * k, bz + DOOR_SIGN * 40 * k), flags=P.LIVE | (HEAD << 8))
    return t


def hot_wings(rig: K.Rig) -> K.Clip:
    ff7, _ = rig.ff7("SLDFANG", 1)
    n1 = len(ff7)

    def pose(f: int) -> K.Pose:
        if f >= MEAL:                                        # the run, dash and drain go on anyway
            p = ff7[f - MEAL].copy()
            wings(p, .8 * ramp(f, MEAL, MEAL + 3), lift=.2, back=.9)
            beak_forward(p, ramp(f, MEAL, MEAL + 3))
            return p
        p = ff7[0].copy()
        notice = ramp(f, 0, 2)                               # sees the plate: turns to the table, head down, cocked
        dip = ramp(f, 3, 5) * (1 - ramp(f, 5, 7))            # dips and grabs one
        chew = ramp(f, 6, 7) * (1 - ramp(f, 10, 11))         # up, chewing, a happy shimmy
        stop = ramp(f, 10, 11) * (1 - ramp(f, 12, 13))       # stops mid-chew, looks down at the plate
        horror = ramp(f, 12, 14)                             # it dawns on him: recoils, wings up, beak open
        away = ramp(f, 12, 14) * (1 - ramp(f, 16, 18))
        p.turn(NECK, p.axis(UP), TABLE_TURN * (notice * (1 - horror) + .5 * stop))   # towards the table
        p.turn(NECK, p.axis(SIDE), 20 * notice + 40 * dip + 25 * stop - 20 * horror)
        p.turn(HEAD, p.axis(SIDE), 25 * notice - 10 * dip + 20 * stop - 25 * horror)
        p.turn(HEAD, p.axis(FWD), 15 * notice * (1 - dip) * (1 - horror))
        if chew:
            p.turn(JAW, p.axis(SIDE), 22 * chew * abs(math.sin(f * math.pi / 1.5)))
            wings(p, .4 * chew * abs(math.sin(f * math.pi / 2)), lift=.3)
        if 11 <= f < 13:                                     # the look at us
            p.turn(HEAD, p.axis(UP), -TABLE_TURN * pulse(f, 12, 1.5))
        if horror:                                           # (kept low: the camera follows his head, and a big
            chest_out(p, .35 * horror)                       # rear-up swung it into the dark above him)
            wings(p, horror, lift=1.0, back=.1)
            p.turn(JAW, p.axis(SIDE), 30 * horror * (1 - ramp(f, 16, 18)))
            p.turn(NECK, p.axis(UP), -TABLE_TURN * .6 * away)  # recoils from the plate
        return p
    return acted_clip(pose, MEAL + n1, weapon=comb(rig), about="Hot Wings: eats one, realises, horror; runs anyway")


def wings_camera() -> list[dict]:
    """Camera 0x53 (Blood Fang's alone) holds its first shots MEAL frames longer: the position script's first wait
    (`F5 19 F4`, before the pan with his run) and the focus script's first op (`E8 .. 44`, it follows him for 0x44
    frames: unchanged, he ran out of the shot before the hit) and its wait (`F5 44 F4`). The camera's frames are 15 a
    second, the clip's rate (T421, eye and focus read from RAM every frame next to FF7's: with 2 MEAL the whole camera
    ran 2.4 s late, 1.2 s behind his run, and held the wall beside the foe as the hit landed). Offset edits: both
    scripts have FF bytes in coordinates; the layout is the same in all three CAMDAT files."""
    return [{"id": 0x53, "script": 0, "offset": 10, "old": "19", "new": f"{0x19 + MEAL:02x}"},
            {"id": 0x53, "script": 1, "offset": 8, "old": "44", "new": f"{0x44 + MEAL:02x}"},    # the follow's own
            {"id": 0x53, "script": 1, "offset": 10, "old": "44", "new": f"{0x44 + MEAL:02x}"}]   # length, then its wait


def sldfang_props() -> tuple[list, list]:
    """The scratch and code of SLDFANG's props (the door of Fly the Coop; Hot Wings' plate), carried by the 1-1 look
    (both limits play the file; one look owns its code)."""
    import lil_jerry_props as P
    from fs7 import config
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        blob = d.read("MAGIC/SLDFANG.BIN")
    finally:
        d.close()
    return P.sldfang_props(blob, [door_track()], [plate_track(), wing_track()],
                           [P.mesh_bytes(P.door_soup()), P.mesh_bytes(P.drumette_soup(scale=1.5)), P.mesh_bytes(P.plate_soup())])


# -- Rotisserie (4-1, Cosmo Memory: COSMO) --------------------------------------------------------------------------
#
# Cosmo Memory: he crouches in a dark void while a ball of light charges in front of him (mesh 0x249A8, a cylinder
# seen end-on, growing for seven seconds), the ball becomes the beam to the foes (the same mesh, stretched along its
# axis), and the blast round them (pillars, rings, rocks) does the damage. Here the ball is the neon sign of a
# rotisserie-chicken joint (red neon, like the one across the street that kept Kramer up all night; no name on it):
# a chicken turning on a spit over neon flames. It sets him off: he stares, crows, and goes berserk. The blast round
# the foes is fire (the sheet's palettes), and they roast on spits (the pillars).

NEON_SCALE = 2.2              # the sign about 1,100 across: he is about 500 tall
SIGN_UP, SIGN_AHEAD, SIGN_SIDE, SIGN_TURN = 800, 300, -500, 700   # where it hangs (world, from his floor): above,
#   ahead and beside him, out of the charging orb's glare, turned (1/4096 turns) to face the charge's camera
SIGN_ON, SIGN_SWING, SIGN_OFF = 20, 58, 125   # the watchdog's count (15 a second): it lights, the camera swings,
#   it goes out
SIGN_TURN2 = SIGN_TURN - 1024 # facing the camera after its swing
SPIT_ON, SPIT_LEN = 150, 150  # the spit appears as the beam reaches the foes and turns to the end (the effect ends first)
SPIT_SPIN, SPIT_HALF = 160, 1000   # 1/4096 turns a frame (a turn in 1.7 s); half its length (T421: one spit per foe,
#   so it spans one foe, not the formation: T391's single 3,400 spit went through one of five foes)
NEON_RED, NEON_ORANGE, NEON_YELLOW, NEON_GREY = (255, 46, 40), (255, 140, 30), (255, 226, 96), (200, 200, 210)


def neon_shapes() -> list:
    """The rotisserie sign's tubes as (colour, points) in the sign's plane (u right, v up, about 500 across): a red
    neon chicken (a ring of tube for the body, two drumsticks with their knobs) skewered on a grey spit, three neon
    flames under it on a yellow burner line. No backing: neon on the black void."""
    shapes = []
    def tube(c, a, b, w):
        (x0, y0), (x1, y1) = a, b
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy) or 1
        nx, ny = -dy / L * w / 2, dx / L * w / 2
        shapes.append((c, [(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)]))
    tube(NEON_GREY, (-245, 20), (245, 20), 14)                       # the spit
    tube(NEON_GREY, (245, 20), (245, -40), 14)                       # its crank
    ring = [(150 * math.cos(2 * math.pi * k / 10), 20 + 95 * math.sin(2 * math.pi * k / 10)) for k in range(11)]
    for a, b in zip(ring, ring[1:]):                                  # the body
        tube(NEON_RED, a, b, 22)
    tube(NEON_RED, (60, 100), (120, 175), 18)                         # drumsticks up in the air
    tube(NEON_RED, (-20, 105), (20, 185), 18)
    tube(NEON_YELLOW, (115, 170), (145, 205), 30)
    tube(NEON_YELLOW, (15, 180), (35, 215), 30)
    for x, h in ((-90, 70), (0, 95), (90, 70)):                      # the flames
        shapes.append((NEON_ORANGE, [(x - 38, -110), (x + 38, -110), (x, -110 - h)]))
    shapes.append((NEON_YELLOW, [(-180, -114), (180, -114), (180, -128), (-180, -128)]))
    return shapes


def neon_sign_soup(scale: float = NEON_SCALE):
    """The sign as a mesh for lil_jerry_props' callback (drawn both faces, unlit): in the xy plane, y down,
    centred on the origin."""
    from cameo_kit import Soup
    tris, cols = [], []
    for c, pts in neon_shapes():
        P = [(u * scale, -v * scale, 0.0) for u, v in pts]
        for k in range(1, len(P) - 1):
            tris.append([P[0], P[k], P[k + 1]])
            cols.append(c)
    return Soup(np.array(tris, float), np.repeat(np.array(cols, float)[:, None], 3, 1))


def sign_track() -> "object":
    """It lights up as he looks up (with a neon stutter), hangs over him through the charge (turned again when the
    camera swings round), and goes out as the blast leaves. Then (T421, `foe_spits`) every foe turns on a steel spit
    of its own through its middle (its root bone), through the fire and the smoking aftermath, to the end of the
    effect: with five foes, a row of chickens on a rotisserie."""
    import lil_jerry_props as P
    t = P.Track()
    off = (SIGN_SIDE, -SIGN_UP, DOOR_SIGN * SIGN_AHEAD)
    rot = (0, SIGN_TURN, 0)
    t.add(1, -1, flags=P.CAPTURE)
    t.add(SIGN_ON - 1, -1)
    for on, n in ((1, 2), (0, 1), (1, 1), (0, 2), (1, 3), (0, 1)):  # the stutter of a neon tube striking
        t.add(n, 0 if on else -1, rot=rot, off=off)
    t.add(SIGN_SWING - t.end, 0, rot=rot, off=off)
    t.add(SIGN_OFF - t.end, 0, rot=(0, SIGN_TURN2, 0), off=off)
    return t                          # T421: the spits are lil_jerry_props.foe_spits', one through every foe


def spit_soup():
    """A rotisserie spit through the foes (world frame, its length along x, centred on the anchor): a fat steel rod,
    a pointed tip, a crank at the far end, and two pairs of long forks at right angles, so the turning shows."""
    from cameo_kit import Soup, box, tube
    steel, dark, handle = (196, 200, 212), (96, 98, 110), (60, 40, 26)
    L = SPIT_HALF
    parts = [tube([(-L, 0, 0), (L, 0, 0)], [50, 50], steel, sides=4, caps=False, lit=(.6, .3)),
             tube([(L, 0, 0), (L + 220, 0, 0)], [50, 4], steel, sides=4, caps=False, lit=(.6, .3)),
             tube([(-L, 0, 0), (-L, 0, -320)], [40, 40], dark, sides=4, caps=False, lit=(.5, .3)),
             box((-L - 40, -40, -360), (-L + 240, 40, -300), handle, lit=(.5, .3))]
    for x, (dy, dz) in ((-L * .45, (1, 0)), (L * .45, (0, 1))):
        for sgn in (-1, 1):
            parts.append(tube([(x, 0, 0), (x + 120, sgn * dy * 520, sgn * dz * 520)], [34, 14], dark, sides=3,
                              caps=False, lit=(.5, .3)))
    return Soup.join(parts)


ROT_LEN = 128                 # clip frames: FF7's 29 (COSMO's container holds no more), then the berserk part in
ROT_SLOT = 43                 # model slot 43 (the party model has the room), played by the script after entry 0
ROT_SCRIPT = f"e8 fc 00 e0 ea f4 19 f3 ec 2c {ROT_SLOT:02x} e5 ee"   # FF7's 66, then the berserk slot


def rotisserie(rig: K.Rig) -> tuple[K.Clip, K.Clip]:
    """FF7's crouch and rear (29 frames), head turning up to the sign as it appears; he stares (a tremble), crows,
    then goes berserk: hopping in place, wings beating every frame, pecking at the air, a full spin, again and
    again, through the charge; at the end he settles back into FF7's last pose (the idle follows)."""
    ff7, _ = rig.ff7("COSMO", 0)
    n = len(ff7)
    last = ff7[-1]

    def pose(f: int) -> K.Pose:
        p = ff7[min(f, n - 1)].copy()
        up = ramp(f, 18, 26)                                 # the sign lights up above him: he looks up at it
        p.turn(NECK, p.axis(SIDE), -25 * up)
        p.turn(HEAD, p.axis(SIDE), -30 * up)
        if f < n:
            return p
        g = f - n
        if g < 14:                                           # stares, beak open, a tremble
            p.turn(JAW, p.axis(SIDE), 20 * ramp(g, 0, 3))
            p.turn(HEAD, p.axis(UP), 4 * math.sin(g * math.pi / 1.5))
            return p
        if g < 24:                                           # the crow: chest out, head back
            c = pulse(g, 19, 5)
            chest_out(p, .8 * ramp(g, 14, 17), crow=c)
            p.turn(JAW, p.axis(SIDE), 35 * c)
            wings(p, .8 * ramp(g, 14, 17), lift=.8)
            return p
        h = g - 24                                           # berserk, in 24-frame rounds
        k = h % 24
        out = 1 - ramp(f, ROT_LEN - 8, ROT_LEN - 1)          # settle at the end
        hop = abs(math.sin(k * math.pi / 5)) if k < 10 else 0.0   # two hops a round
        p.move(p.axis([0, -90 * hop * out, 0]))
        chest_out(p, .6 * out)
        wings(p, out, lift=.25 + .65 * math.sin(f * math.pi / 2), back=.1)  # beating, a beat every 4 frames
        if 10 <= k < 14:                                     # pecking at the air, two jabs
            p.turn(NECK, p.axis(SIDE), 40 * math.sin((k - 10) * math.pi / 2) ** 2 * out)
        if k >= 14 and f - k + 24 <= ROT_LEN - 8:            # a spin on the spot, 36 degrees a frame (a whole one)
            p.local[0] = K.axis_angle(UP, 36 * (k - 13)) @ p.local[0]
        p.turn(JAW, p.axis(SIDE), 25 * abs(math.sin(h * math.pi / 3)) * out)
        return K.blend(p, last, 1 - out) if out < 1 else p
    return (acted_clip(pose, n, weapon=comb(rig), about="the crouch; looks up at the sign"),
            acted_clip(lambda f: pose(f + n), ROT_LEN - n, weapon=comb(rig), about="stares, crows, berserk"))


def _with(path: Path, **keys) -> Path:
    """Add keys (`camera`, `code`, `scratch`) to a written look, in snap_kit.write's layout."""
    import json
    data = json.loads(path.read_text())
    data.update(keys)
    path.write_text(json.dumps(data, separators=(",", ":")).replace("],[", "],\n[") + "\n")
    return path


def comedy() -> list[Path]:
    """Every look of the set but Marcelino's Ring (`looks`): `snap_comedy.py lil_jerry` runs this (T344, T391)."""
    import snap_comedy as SC
    rig = K.Rig.party("RED13")
    out = []
    # 1-2 Chicken Dance (T391)
    out.append(_with(K.write(OUT / "chicken-dance.json", "red_xiii", "1-2", "LUNATIC", clips={0: chicken_dance(rig)},
                             meshes={LUNATIC_COLUMN: empty_mesh("LUNATIC", LUNATIC_COLUMN,
                                                                "the light column (a white-out over the dance) gone")},
                             about="Chicken Dance: beak, flap, wiggle, clap, faster and faster (the Haste); ta-da"),
                     camera=dance_camera()))
    # 2-2 Pillow Fight (T391)
    pillow_sheet(OUT / "pillow-fight.png")
    out.append(K.write(OUT / "pillow-fight.json", "red_xiii", "2-2", "SDUST", clips=pillow_fight(rig),
                       meshes={PILLOW_RAY: pillow_mesh(), FEATHER_FLOOR: feather_floor_mesh()},
                       about="Pillow Fight: pillows fly, feathers rain on the foes; he lands in it, appalled"))
    # 1-1 Fly the Coop and 2-1 Hot Wings (T391): one effect file, SLDFANG; the 1-1 look carries both props' code
    import lil_jerry_props as P
    from fs7 import config
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        blob = d.read("MAGIC/SLDFANG.BIN")
    finally:
        d.close()
    scratch, code = sldfang_props()
    out.append(_with(K.write(OUT / "fly-the-coop.json", "red_xiii", "1-1", "SLDFANG", clips=fly_the_coop(rig),
                             about="Fly the Coop: revs behind Kramer's door, bursts through it, tears down the hall"),
                     scratch=scratch, code=code))
    out.append(_with(K.write(OUT / "hot-wings.json", "red_xiii", "2-1", "SLDFANG", clips={5: hot_wings(rig)},
                             script=HOT_WINGS_SCRIPT.replace(" ", ""),
                             about="Hot Wings: eats a buffalo wing, realises, horror; the drain goes on anyway"),
                     code=P.blood_later(blob, MEAL), camera=wings_camera()))
    # 4-1 Rotisserie (T391)
    d = Disc.open(config.base_bin(1))
    try:
        cosmo = d.read("MAGIC/COSMO.BIN")
    finally:
        d.close()
    a, b = rotisserie(rig)
    from fs7 import battlecode as BC
    assert SPIT_SPIN == BC.SPIN_STEP              # the foes turn with the spit (T414)
    meshes, code = P.cosmo_props(cosmo, [sign_track()], [P.mesh_bytes(neon_sign_soup()), P.mesh_bytes(spit_soup())],
                                 cue=(BC.SPIN, SPIT_ON), spits=(1, SPIT_ON, SPIT_LEN, SPIT_SPIN), slots=(4,))
    out.append(_with(K.write(OUT / "rotisserie.json", "red_xiii", "4-1", "COSMO", clips={0: a}, model={ROT_SLOT: b},
                             script=ROT_SCRIPT.replace(" ", ""), meshes=meshes,
                             about="Rotisserie: the neon chicken sign sets him off; berserk; the foes on the spit"),
                     code=code))
    # 3-1 (T344)
    def dawn(p, f, n):
        chest_out(p, 1, crow=SC.pulse(f, n * .55, n * .3)); wings(p, 1, lift=1)
        p.turn(JAW, SIDE, 35 * SC.pulse(f, n * .55, n * .3))
        if f > n * .7:
            p.turn(HEAD, UP, 35 * math.sin(f * math.pi / 4))
            wings(p, 1, lift=math.sin(f * math.pi / 2))
    out.append(SC.install("red_xiii", "lil_jerry", "3-1", "crack-of-dawn", "HMOON",
                          {i: extended(rig, "HMOON", i, dawn) for i in range(2)},
                          "Crack of Dawn: an enormous open-beaked alarm clock crow; immediate manic wing-flapping"))
    return out


def build(sheets: Path | None = None) -> dict:
    rig = K.Rig.party("RED13")
    out = {"stare": stare_down(rig)}
    out |= {f"ring_{k}": c for k, c in ring(rig).items()}
    if sheets:
        for name, c in out.items():
            K.preview(rig, c, sheets / f"{name}.png", title=f"Lil Jerry: {name} ({c.frames()} frames)",
                      yaws=(0, 90, 160, 270), close=True)
    return out


def _add_code(path: Path, code: list[dict]) -> None:
    """Put byte patches of the effect file (fs7.snapcode `code`) into a written look, in snap_kit.write's layout."""
    import json
    data = json.loads(path.read_text())
    data["code"] = code
    path.write_text(json.dumps(data, separators=(",", ":")).replace("],[", "],\n[") + "\n")


def looks(clips: dict) -> dict[str, Path]:
    c = clips
    neon_sign(OUT / "neon-sign.png")
    kramer_ref(OUT / "kramer-ref.png")
    feather_sheet(OUT / "feathers.png")
    out = {
        "3-2": K.write(OUT / "marcelinos-ring.json", "red_xiii", "3-2", "ERAVE",
                       clips={0: c["ring_0"], 1: c["ring_1"]}, model={42: c["stare"]}, intro=42,
                       meshes={GROUND: K.mesh_json(kramer_mesh(), note="Kramer the referee, whistle and pointing")},
                       about="Marcelino's Ring: the stare-down, the whistle; the blitz in a blur; the proud rooster crows"),
    }
    _add_code(out["3-2"], GROUND_SOLID)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", type=Path)
    a = ap.parse_args()
    clips = build(a.sheets)
    for k, c in clips.items():
        print(k, c.frames())
    for slot, path in looks(clips).items():
        print(slot, path.relative_to(ROOT), path.stat().st_size, "bytes")


if __name__ == "__main__" and "--check" not in sys.argv:
    main()


# -- motion check (T391, Mikola 2026-11-18: "make sure they are smooth and consistent with the movement") ------------

def _jumps(frames) -> np.ndarray:
    """Degrees each bone turns from frame to frame: (frames - 1, bones)."""
    from fs7 import battlemodel as bm
    mats = [[bm.rotation(r) for r in rots] for rots in frames]
    return np.array([[math.degrees(math.acos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))) for a, b in zip(m0, m1)]
                     for m0, m1 in zip(mats, mats[1:])])


def motion_report(path: Path, limit: float = 40.0) -> list[str]:
    """Every clip of a look (container entries and model slots): the frames where a bone turns more than `limit`
    degrees in one frame (15 a second) and more than FF7's own clip in that entry ever turns that bone (FF7's run and
    blitz turn the root half round in a frame: that is theirs, not ours)."""
    import json
    from fs7 import config, snapkit, snaps
    from fs7.disc import Disc
    data = json.loads(Path(path).read_text())
    d = Disc.open(config.base_bin(1))
    try:
        pack = snapkit.pack_of(data["effect"], d.read(f"MAGIC/{data['effect']}.BIN"), snaps.tracks_of("red_xiii"))
    finally:
        d.close()
    out = []
    for kind, clips in (("entry", data.get("clips") or {}), ("slot", data.get("model") or {})):
        for k, c in clips.items():
            rows = c["body"]["frames"]
            if len(rows) < 2:
                continue
            mine = _jumps([[tuple(r[3 + 3 * i:6 + 3 * i]) for i in range((len(r) - 3) // 3)] for r in rows])
            ff7 = pack.body.get(int(k)) if kind == "entry" else None
            if ff7 is None or len(ff7.frames) < 2:      # a new entry (Hot Wings' 5): against the file's own clips
                base = np.max([_jumps([r for _, r in a.frames]).max(0) for a in pack.body.values() if len(a.frames) > 1], 0)
            else:
                base = _jumps([rots for _, rots in ff7.frames]).max(0)
            over = (mine > limit) & (mine > base[None, :] + 5)
            if over.any():
                f, b = np.unravel_index(np.argmax(np.where(over, mine, 0)), mine.shape)
                out.append(f"{kind} {k} ({len(rows)} frames): {int(over.sum())} bone-frames over {limit:.0f} degrees "
                           f"and FF7's own; worst {mine[f, b]:.0f} (bone {b}, frame {f + 1})")
    return out


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--check":
    for p in sorted(OUT.glob("[!.]*.json")):
        for line in motion_report(p):
            print(p.name, line)
    raise SystemExit
