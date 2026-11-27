"""Susan's Snap! rewrites (T394; docs/LIMITS.md "Susan's rewrites"), on top of the T344 set in snap_comedy.susan().

    uv run python mod/graphics/source/models/snap_comedy.py susan     # every Susan look, these included

Susan is Aerith's skeleton (EARITH): the head 3, the left arm 9-13 (upper arm 11, hand 13), the right arm 14-18
(upper arm 16, hand 18); the staff (her weapon) is held in the right hand, its long axis the weapon's z, the grip at
its middle. Her front in the stance is (1, 0, -1) (the enemies at -z).

* 2-1 **Seating Chart** (Breath of the Earth, DAICHI): the staff as the chart's roller, the chart unrolled round her
  (the swirl ribbon, place cards for the sparkles), then the staff pointed at the foes: the worst table.
* 2-2 **Pick a Font** (Fury Brand, BRAND): the lightning bolts are invitation cards in nearly identical scripts; she
  holds each up in turn; the bloom under the party is the two finalists.
* 3-1 **Prenup** (Planet Protector, S_GUARD): she signs a contract with the staff held as a giant pen, long
  loops and a final underline jab; FF7's star sprites (the barrier that circles the party) are contract pages.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import snap_disney as D
import snap_kit as K
from cameo_kit import ROOT, ease

OUT = ROOT / "mod" / "limits" / "susan"
SPINE, CHEST_BONE, HEAD = 1, 2, 3
L_COLLAR, L_SHOULDER, L_UPPER, L_FORE, L_HAND = 9, 10, 11, 12, 13
R_COLLAR, R_SHOULDER, R_UPPER, R_FORE, R_HAND = 14, 15, 16, 17, 18
L_THIGH, L_SHIN, L_ANKLE, L_FOOT = 20, 21, 22, 23
R_THIGH, R_SHIN, R_ANKLE, R_FOOT = 28, 29, 30, 31
# Empty / 1-vertex dummy bones on Susan's GLB (Aerith's ponytail & skirt flap): keeping them quiet prevents
# fake bone-8 pops and saves ~25% clip byte budget in tight containers (S_GUARD, DAICHI, GOSPEL).
QUIET_BONES = (4, 5, 6, 7, 8, 24, 25, 26)
LEG_BONES = (L_THIGH, L_SHIN, L_ANKLE, L_FOOT, R_THIGH, R_SHIN, R_ANKLE, R_FOOT)
FRONT = K.unit(np.array([1.0, 0.0, -1.0]))
SIDE = np.array([-FRONT[2], 0.0, FRONT[0]])          # her left (legacy T394 axis)
# Susan's true anatomical chest-forward and shoulder-left axes in EARITH's idle stance (verified on EARITH.glb:
# L_sh=[72.8, 60.0], R_sh=[-91.9, 20.6] -> true left is [0.973, 0, 0.232], true front/nose is [0.232, 0, -0.973]).
BODY_LEFT = K.unit(np.array([0.973, 0.0, 0.232]))
BODY_FRONT = K.unit(np.array([0.232, 0.0, -0.973]))
UP, DOWN = np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0])
# Stash Susan's 977-unit Guard Stick cleanly under the arena floor during all 7 prop/acting Snaps
# (matches george_snaps.STASH so the wizard staff never impales her body or hovers next to props).
STASH = lambda p, f: K.pointing([0, 0, 1], [0, 24000, 0])  # noqa: E731


def body_axes(p: K.Pose) -> tuple[np.ndarray, np.ndarray]:
    """Susan's true anatomical front (out of her chest/nose) and left (out of her left shoulder) as she faces now."""
    f = p.axis(BODY_FRONT)
    f[1] = 0.0
    f = K.unit(f)
    return f, np.array([-f[2], 0.0, f[0]])


def _susan_look(p: K.Pose, target, weight: float = 0.72, ref: K.Pose | None = None) -> K.Pose:
    """Aim Susan's ACTUAL nose/face direction (`BODY_FRONT` in rest stance, NOT `snap_kit`'s +x Cloud default!)
    towards world `target`, blended by `weight`."""
    ref_p = D.rest_pose(p.rig) if ref is None else ref
    ref_rot, _ = ref_p.world()
    face_local = ref_rot[HEAD].T @ BODY_FRONT
    rot, org = p.world()
    cur_face = K.unit(rot[HEAD] @ face_local)
    want = K.unit(np.asarray(target, float) - org[HEAD])
    r = K.between(cur_face, want)
    return p.spin(HEAD, K.slerp(np.eye(3), r, weight))


def _limb_angle(p: K.Pose, upper: int, lower: int) -> float:
    return math.degrees(math.acos(float(np.clip(np.dot(-p.direction(upper), p.direction(lower)), -1.0, 1.0))))


def _quiet_unused(p: K.Pose, ref: K.Pose) -> K.Pose:
    for b in QUIET_BONES:
        p.local[b] = ref.local[b].copy()
    return p


def _susan_torso(p: K.Pose, front: np.ndarray, side: np.ndarray,
                 pitch: float = 0.0, twist: float = 0.0, lean: float = 0.0,
                 shrug_l: float = 0.0, shrug_r: float = 0.0) -> K.Pose:
    """Sinuous Disney line-of-action across Susan's lower spine (1), chest (2) and collars (9, 14).
    - `pitch > 0`: lean/bow forward; `pitch < 0`: proud arched-back posture
    - `twist > 0`: twist to her left (+side); `twist < 0`: twist to her right (-side)
    - `lean > 0`: side-bend to her right (-side); `lean < 0`: side-bend to her left (+side)
    - `shrug_l / shrug_r > 0`: hike shoulders up (indignation, shock, baffled shrug).
    """
    if abs(pitch) > 1e-4:
        p.turn(SPINE, side, pitch * 0.42)
        p.turn(CHEST_BONE, side, pitch * 0.58)
    if abs(twist) > 1e-4:
        p.turn(SPINE, UP, twist * 0.40)
        p.turn(CHEST_BONE, UP, twist * 0.60)
    if abs(lean) > 1e-4:
        p.turn(SPINE, front, lean * 0.42)
        p.turn(CHEST_BONE, front, lean * 0.58)
    if abs(shrug_l) > 1e-4:
        p.turn(L_COLLAR, front, shrug_l)
    if abs(shrug_r) > 1e-4:
        p.turn(R_COLLAR, front, -shrug_r)
    return p


def _step_clean(waypoints, f: float, lift: float = 68.0) -> tuple[np.ndarray, float]:
    """Grounded Disney footstep: lifts cleanly off the floor before travelling horizontally and settles
    vertically onto the plant point (eliminating lift-off/touch-down toe skate)."""
    cur = np.asarray(waypoints[0][2], float)
    for t0, t1, nxt in waypoints[1:]:
        nxt = np.asarray(nxt, float)
        if f <= t0:
            return cur.copy(), 0.0
        if f < t1:
            u = (f - t0) / max(t1 - t0, 1e-6)
            # Horizontal travel happens strictly while the foot is cleanly airborne
            prog = D.smoothstep((u - 0.14) / 0.72)
            arc = math.sin(math.pi * u) ** 0.75
            return cur * (1.0 - prog) + nxt * prog + UP * (lift * arc), arc
        cur = nxt
    return cur.copy(), 0.0


def _pin_feet(p: K.Pose, l_ank: np.ndarray, r_ank: np.ndarray,
              front: np.ndarray, side: np.ndarray, ref: K.Pose,
              yaw_l: float = 0.0, yaw_r: float = 0.0,
              lift_l: float = 0.0, lift_r: float = 0.0,
              max_frac: float = 0.982,
              l_ank_rot: np.ndarray | None = None,
              r_ank_rot: np.ndarray | None = None) -> K.Pose:
    """Pin Susan's left/right ankles to exact world positions with twist-clean soft IK (`D.safe_reach`)
    and grounded flat shoes matching her native EARITH stance (keeping toe clear of floor when lifted)."""
    ref_rot, _ = ref.world()
    base_l = ref_rot[L_ANKLE] if l_ank_rot is None else l_ank_rot
    base_r = ref_rot[R_ANKLE] if r_ank_rot is None else r_ank_rot
    f_flat = K.unit(np.array([front[0], 0.0, front[2]]))
    s_flat = np.array([-f_flat[2], 0.0, f_flat[0]])
    for thigh, shin, ankle, foot, ank, base_r0, sgn, yaw, lift in (
        (L_THIGH, L_SHIN, L_ANKLE, L_FOOT, l_ank, base_l, 1.0, yaw_l, lift_l),
        (R_THIGH, R_SHIN, R_ANKLE, R_FOOT, r_ank, base_r, -1.0, yaw_r, lift_r),
    ):
        pole = f_flat + s_flat * (sgn * 0.25)
        D.safe_reach(p, thigh, ank, pole, ref_pose=ref, max_frac=max_frac, min_frac=0.26)
        rot, _ = p.world()
        want_ank = K.axis_angle(UP, yaw) @ base_r0
        if lift > 1e-3:
            # Slight level toe-clearance lift so the shoe clears the floor cleanly during steps
            foot_side = K.axis_angle(UP, yaw) @ s_flat
            want_ank = K.axis_angle(foot_side, 6.0 * lift) @ want_ank
        p.local[ankle] = rot[shin].T @ want_ank
        p.local[foot] = ref.local[foot].copy()
    return p


def _unlock_limbs(p: K.Pose, ref: K.Pose, max_arm: float = 0.952, max_leg: float = 0.980) -> K.Pose:
    """Safety cushion: if any arm or leg is hyperextended (>174 deg) or collapsed (<20 deg), softly bend it
    using `D.safe_reach` without flipping axial twist or disturbing already-clean limbs."""
    front, side = axes(p)
    for upper, lower, sgn, cap, is_leg in (
        (L_UPPER, L_FORE, 1.0, max_arm, False),
        (R_UPPER, R_FORE, -1.0, max_arm, False),
        (L_THIGH, L_SHIN, 1.0, max_leg, True),
        (R_THIGH, R_SHIN, -1.0, max_leg, True),
    ):
        ang = _limb_angle(p, upper, lower)
        if ang > 174.0 or ang < 20.0:
            start, mid, end = p.joint(upper), p.joint(lower), p.tip(lower)
            pole = mid - 0.5 * (start + end)
            if np.linalg.norm(pole) < 8.0:
                pole = (front + side * (sgn * 0.25)) if is_leg else (side * sgn + DOWN * 0.5)
            D.safe_reach(p, upper, end, pole, ref_pose=ref, max_frac=cap, min_frac=0.26, reset_from_ref=False)
    return p


def _finalize_clip(poses: list[K.Pose], weapon, ref: K.Pose, about: str = "",
                   overlap_scale: float = 1.0, spring: float = 0.09,
                   skip_overlap: tuple[int, ...] = (),
                   head_limit: float = 46.5, head_speed: float = 7.4,
                   limb_speed: float = 24.0,
                   post_fn=None) -> tuple[K.Clip, list[K.Pose]]:
    """Apply Disney overlapping action (`D.apply_overlap`), optional post-overlap 15 Hz chaos tremors (`post_fn`),
    quiet dummy hair/skirt bones, unlock any edge-case hyperextension, enforce anatomical neck + limb speed bounds
    (`D.guard_poses`), and pack into a `Clip`."""
    delays = D.default_overlap_delays("EARITH", scale=overlap_scale, exclude_bones=skip_overlap)
    out = D.apply_overlap(poses, delays, spring=spring, skip=skip_overlap, fade_ends=2.5)
    for f, p in enumerate(out):
        if post_fn is not None:
            post_fn(p, f)
        _quiet_unused(p, ref)
        _unlock_limbs(p, ref)
    out = D.guard_poses(out, head_bones=[(HEAD, head_limit, head_speed)], limb_speed=limb_speed, ref_pose=ref)
    for p in out:
        _unlock_limbs(p, ref)
    return D.clip_from_poses(out, weapon=weapon, about=about), out


def _stand_base(ref: K.Pose, root_x: float, root_y: float, root_z: float, yaw_deg: float = 0.0) -> K.Pose:
    """Fresh poised EARITH pose at `(root_x, root_y, root_z)` turned `yaw_deg` about `UP`, with quiet dummy bones."""
    p = ref.copy()
    p.root = np.array([root_x, root_y, root_z], float)
    if abs(yaw_deg) > 1e-4:
        p.local[0] = K.axis_angle(UP, yaw_deg) @ ref.local[0]
    _quiet_unused(p, ref)
    return p


def ramp(f, a, b):
    return 0.0 if f <= a else 1.0 if f >= b else ease((f - a) / (b - a))


def grip_track(poses, weapons):
    """FF7's staff, kept in the hand as FF7's clip holds it, wherever the hand goes."""
    grips = [np.linalg.inv(p.hand(R_HAND)) @ w for p, w in zip(poses, weapons)]
    return lambda p, f: p.hand(R_HAND) @ grips[min(int(f), len(grips) - 1)]


def blend4(a, b, t):
    m = np.eye(4)
    m[:3, :3] = K.slerp(a[:3, :3], b[:3, :3], t)
    m[:3, 3] = a[:3, 3] * (1 - t) + b[:3, 3] * t
    return m


def limb_guard(limit: float = 26.0, then=None):
    """T408 motion pass: no bone (but the root) turns more than `limit` degrees in one 15 fps frame (snap_kit's motion
    audit: 30), so an elbow that IK would flip swings over instead; `then` (the neck guard) runs first."""
    prev = None

    def apply(p, f):
        nonlocal prev
        if then is not None:
            p = then(p, f) or p
        if prev is not None:
            for i in range(1, len(p.local)):
                step = math.degrees(math.acos(float(np.clip((np.trace(prev[i].T @ p.local[i]) - 1) / 2, -1, 1))))
                if step > limit:
                    p.local[i] = K.slerp(prev[i], p.local[i], limit / step)
        prev = [r.copy() for r in p.local]
        return p
    return apply


def axes(p: K.Pose):
    """Her front and her left as the figure faces now (the stance's (1, 0, -1) and its left)."""
    f = p.axis(FRONT)
    f[1] = 0
    f = K.unit(f)
    return f, np.array([-f[2], 0.0, f[0]])


def pen(p: K.Pose, lean: float = 0.0) -> np.ndarray:
    """The staff held like a giant pen: from her fist forwards and down to a page on the floor in front of her."""
    front, side = axes(p)
    d = K.unit(front * 0.8 + DOWN * (0.55 + lean) - side * 0.15)
    return K.pointing(d, p.joint(R_HAND) + d * 560, x_hint=side)


# -- 3-1 Prenup (Planet Protector: S_GUARD) -----------------------------------------------------------------
SIGN = (30, 92)        # FF7's twirl until 30 (the camera close, then wide); the signature 30-92; FF7's end after


def prenup_clip(rig: K.Rig) -> K.Clip:
    ff7, wp = rig.ff7("S_GUARD", 0)
    n = len(ff7)
    track = grip_track(ff7, wp)
    a, b = SIGN

    def signing(f: int) -> K.Pose:
        p = ff7[f].copy()
        h = p.joint(HEAD)
        FRONT, SIDE = axes(p)
        t = f - a
        if f < b - 8:            # the signature: big loops left to right, a pen-lift between words
            x = -150 + 300 * ((t % 28) / 28)
            loop = math.sin(t * math.pi / 2.2)
            wrist = h + FRONT * 230 + DOWN * (230 + 45 * loop) + SIDE * (x * -1)
        else:                    # the underline swipe, then a jab: the full stop
            u = ramp(f, b - 8, b - 4)
            jab = math.sin(min(1, max(0, (f - (b - 4)) / 3)) * math.pi)
            wrist = h + FRONT * (230 + 60 * jab) + DOWN * (280 + 60 * jab) + SIDE * (160 - 320 * u)
        p.reach(R_UPPER, wrist, pole=-SIDE + DOWN * 0.5)
        # the left hand holds the page flat
        p.reach(L_UPPER, h + FRONT * 200 + DOWN * 330 + SIDE * 170, pole=SIDE + DOWN * 0.4)
        p.look(h + FRONT * 500 + DOWN * 650, 0.8)     # looking down at the page
        return p

    def pose(f: int) -> K.Pose:
        k = ramp(f, a, a + 4) * (1 - ramp(f, b, b + 6))
        if not k:
            return ff7[f].copy()
        return K.blend(ff7[f], signing(f), k)

    def weapon(p, f):
        k = ramp(f, a, a + 4) * (1 - ramp(f, b, b + 6))
        return blend4(track(p, f), pen(p), k) if k else track(p, f)

    poses = [pose(f) for f in range(n)]
    return K.clip(lambda f: poses[f], n, weapon=weapon, extra=K.natural_neck(HEAD),
                  about="prenup: the staff as a giant pen, the signature, the underline and the full stop")


def contract_page(path: Path) -> Path:
    """S_GUARD's 48 x 48 star cell as a contract page: cream paper, a heading, ruled clauses, a red seal and the
    signature line. Palette: 1 paper, 2 ink, 3 red."""
    from PIL import Image, ImageDraw
    im = Image.new("P", (48, 48), 0)
    pal = [0, 0, 0, 244, 236, 214, 40, 36, 44, 196, 34, 44] + [150, 140, 120] * 12
    im.putpalette(pal + [0] * (768 - len(pal)))
    d = ImageDraw.Draw(im)
    d.rectangle((6, 1, 41, 46), fill=1)                       # the page, upright
    d.rectangle((10, 4, 37, 7), fill=2)                       # the heading
    for y in range(11, 34, 3):                                # the clauses
        d.line((9, y, 38 - (7 if y % 2 else 0), y), fill=2)
    d.line((9, 41, 30, 41), fill=2)                           # the signature line
    d.line([(10, 39), (13, 36), (15, 40), (18, 36), (21, 40), (26, 37)], fill=2)   # the scrawl
    d.ellipse((31, 35, 39, 43), fill=3)                       # the seal
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def prenup(rig: K.Rig) -> Path:
    contract_page(OUT / "contract-page.png")
    return K.write(OUT / "prenup.json", "aeris", "3-1", "S_GUARD", clips={0: prenup_clip(rig)},
                   about="Prenup: she signs a contract with the staff as a giant pen; the barrier's stars are "
                         "contract pages circling the party")


# -- 1-1 You're Invited (Healing Wind: IYASHI) ----------------------------------------------------------------
# The heal is the sparkle that flies from Susan to each ally and circles them: every sparkle cell of IYASHI's sheet
# is a sealed invitation now, so a real envelope flies to each ally. The card in her hands (mesh 0x7d5c) is a big
# envelope, twice T344's size.
IYASHI_CELLS = [(x, y, 64) for y in (0, 64) for x in (0, 64, 128, 192) if (x, y) != (192, 64)] + \
               [(x, y, 32) for y in (0, 32) for x in (256, 288, 320, 352)]


def invitations(path: Path) -> Path:
    """IYASHI's 384 x 128 sparkle sheet as invitations: cream envelopes, the brown flap, a red wax seal, a gold
    edge. Palette: 1 paper, 2 flap ink, 3 red, 4 gold."""
    from PIL import Image, ImageDraw
    im = Image.new("P", (384, 128), 0)
    pal = [0, 0, 0, 246, 238, 220, 120, 90, 70, 200, 36, 48, 214, 170, 60] + [150, 140, 120] * 11
    im.putpalette(pal + [0] * (768 - len(pal)))
    d = ImageDraw.Draw(im)
    for x, y, s in IYASHI_CELLS:
        w, h = s * 0.86, s * 0.6
        x0, y0 = x + (s - w) / 2, y + (s - h) / 2
        d.rectangle((x0, y0, x0 + w, y0 + h), fill=4)                         # gold edge
        d.rectangle((x0 + 1, y0 + 1, x0 + w - 1, y0 + h - 1), fill=1)
        lw = max(1, s // 22)
        d.line([(x0 + 1, y0 + 1), (x0 + w / 2, y0 + h * 0.58), (x0 + w - 1, y0 + 1)], fill=2, width=lw)
        r = max(1, s // 10)
        cx, cy = x0 + w / 2, y0 + h * 0.58
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def invitation_card(old, scale: float = 2.0):
    """The envelope in her hands (T344's card) at `scale`: paper, the flap and the seal."""
    w, h = 170 * scale, 110 * scale
    return K.card_mesh([K.rect((240, 226, 197), -w, -h, w, h),
                        ((170, 145, 130), [(-w, h), (w, h), (0, -h * 0.1)]),
                        K.rect((180, 35, 45), -w * 0.13, -h * 0.27, w * 0.13, h * 0.13)], old)


# -- 2-1 Seating Chart (Breath of the Earth: DAICHI) ----------------------------------------------------------
# The ribbon that swirls round her is the unrolled seating chart (cream paper, round tables with their seats, one
# table far off in the corner by the kitchen door ringed in red: the worst table); the sparkle cells are place
# cards. She holds the staff level in both hands as the chart's roller and pulls the paper out (entry 0), then
# points the staff at the foes, assigning them to that table, and holds it (entry 1, run on from 4 to 30 frames).
# Mechanics stay FF7's (the party's conditions cured).
DAICHI_CELLS = [(0, 0, 32, 16), (32, 0, 32, 16), (16, 16, 32, 32), (80, 16, 32, 32), (128, 0, 64, 64),
                (192, 0, 64, 64), (0, 64, 64, 64), (64, 64, 64, 64), (128, 64, 64, 64), (192, 64, 64, 64)]


def seating_sheet(path: Path) -> Path:
    """DAICHI's 384 x 128 sheet: place cards in the sparkle cells, the chart on the ribbon strip (x 271-297).
    Palette: 1 paper, 2 ink, 3 red, 4 table cloth, 5 white."""
    from PIL import Image, ImageDraw
    im = Image.new("P", (384, 128), 0)
    pal = [0, 0, 0, 238, 230, 208, 52, 44, 40, 200, 30, 40, 214, 200, 170, 255, 255, 250] + [150, 140, 120] * 10
    im.putpalette(pal + [0] * (768 - len(pal)))
    d = ImageDraw.Draw(im)
    for x, y, w, h in DAICHI_CELLS:                    # tent place cards: a folded card, a name line, a number
        d.polygon([(x + w * .1, y + h * .85), (x + w * .9, y + h * .85), (x + w * .8, y + h * .2), (x + w * .2, y + h * .2)],
                  fill=1)
        d.line((x + w * .25, y + h * .5, x + w * .75, y + h * .5), fill=2, width=max(1, w // 20))
        d.line((x + w * .2, y + h * .2, x + w * .8, y + h * .2), fill=4, width=max(1, w // 24))
        if w >= 32:
            r = w * .08
            d.ellipse((x + w * .5 - r, y + h * .66 - r, x + w * .5 + r, y + h * .66 + r), fill=3)
    # the chart: a long paper strip with round tables and their chairs; the last table ringed in red
    d.rectangle((271, 0, 297, 127), fill=1)
    d.line((271, 0, 271, 127), fill=2)
    d.line((297, 0, 297, 127), fill=2)
    for k, cy in enumerate(range(10, 128, 22)):
        cx = 284
        d.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=4, outline=2)
        for a in range(6):
            ang = a * math.pi / 3
            px, py = cx + 9 * math.cos(ang), cy + 9 * math.sin(ang)
            d.rectangle((px - 1, py - 1, px + 1, py + 1), fill=2)
    d.ellipse((273, 108, 295, 127), outline=3, width=2)
    d.ellipse((322, -25, 382, 25), fill=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def roller(p: K.Pose) -> np.ndarray:
    """The staff held level across her chest in both hands: the chart's roller."""
    front, side = axes(p)
    mid = (p.joint(R_HAND) + p.joint(L_HAND)) / 2
    return K.pointing(side, mid, x_hint=front)


def pointer(p: K.Pose) -> np.ndarray:
    """The staff pointed at the foes from her right fist, like a teacher's pointer."""
    front, side = axes(p)
    foe = K.unit(p.axis(np.array([0.0, 0.0, -1.0])) * np.array([1, 0, 1]) + UP * 0.12)
    return K.pointing(foe, p.joint(R_HAND) + foe * 600, x_hint=side)


def seating_clips(rig: K.Rig) -> dict:
    out = {}
    ff7, wp = rig.ff7("DAICHI", 0)
    track = grip_track(ff7, wp)
    n0 = len(ff7)

    def unroll(f: int) -> K.Pose:
        p = ff7[f].copy()
        h = p.joint(HEAD)
        front, side = axes(p)
        t = ramp(f, 3, 18)
        c = h + front * 200 + DOWN * 260
        p.reach(R_UPPER, c - side * (60 + 40 * t), pole=-side + DOWN * 0.5)      # the roller in her right hand
        p.reach(L_UPPER, c + side * (60 + 260 * t) + DOWN * 30 * t, pole=side + DOWN * 0.5)   # pulling the paper
        p.look(c + side * 200 * t + DOWN * 200, 0.7)
        return p

    poses = [K.blend(ff7[f], unroll(f), ramp(f, 0, 3)) for f in range(n0)]

    def w0(p, f):
        k = ramp(f, 0, 3)
        front, side = axes(p)
        rr = K.pointing(side, p.joint(R_HAND) + side * 300, x_hint=front)       # level, out from the right fist
        return blend4(track(p, f), rr, k)

    out[0] = K.clip(lambda f: poses[f], n0, weapon=w0, extra=K.natural_neck(HEAD),
                    about="seating chart: the staff as the roller, the chart pulled out")
    ff7b, wpb = rig.ff7("DAICHI", 1)
    end = ff7b[-1]
    n1 = 30

    def point(f: int) -> K.Pose:
        p = end.copy() if f >= len(ff7b) else ff7b[f].copy()
        h = p.joint(HEAD)
        front, side = axes(p)
        foe = K.unit(p.axis(np.array([0.0, 0.0, -1.0])) * np.array([1, 0, 1]))
        jab = math.sin(min(1.0, max(0.0, (f - 6) / 4)) * math.pi) * 0.3
        # the hold breathes: the chest rises, the pointer nudged twice more ("that table")
        breath = math.sin(f * math.pi / 9)
        nudge = sum(math.sin(min(1.0, max(0.0, (f - s) / 4)) * math.pi) for s in (14, 22)) * 0.15
        p.turn(1, side, 2.5 * breath)            # a breath in the upper body; the feet stay planted
        p.reach(R_UPPER, p.joint(R_UPPER) + foe * (330 + 60 * (jab + nudge)) + UP * (60 + 10 * breath) - side * 40,
                pole=-side + DOWN)
        p.reach(L_UPPER, p.root + side * 160 + front * 40 + DOWN * 0, pole=side)           # hand on her hip
        p.look(h + foe * 1000 + UP * 40 * breath, 0.8)
        return p

    last0 = poses[-1]
    # T394 motion pass: out of entry 0's last frame (the chart pulled out), not a jump to the point
    poses1 = [K.blend(last0, point(f), ramp(f, 0, 8)) for f in range(n1)]

    def w1(p, f):
        return blend4(w0(last0, n0 - 1), pointer(p), ramp(f, 0, 8))
    out[1] = K.clip(lambda f: poses1[f], n1, weapon=w1, extra=K.natural_neck(HEAD),
                    about="seating chart: the staff pointed at the foes: that table")
    return out


def seating_chart(rig: K.Rig) -> Path:
    seating_sheet(OUT / "seating-chart.png")
    return K.write(OUT / "seating-chart.json", "aeris", "2-1", "DAICHI", clips=seating_clips(rig),
                   about="Seating Chart: the staff as the chart's roller, the chart unrolled round her (place cards "
                         "flying), then the staff pointed at the foes: the worst table")


# -- 2-2 Pick a Font (Fury Brand: BRAND) ----------------------------------------------------------------------
# Fury Brand fills the party's Grievance (mod/limits/susan.toml: "Fills allies' Grievance, not hers"), so she makes
# them choose between nearly identical invitation fonts: BRAND's lightning bolts, which flash up round the party
# one after another, are tall invitation cards (cream, a gold border, the same lines of lettering in two almost
# identical scripts); she holds each one up in turn, the staff tucked under her arm, presenting it at arm's length,
# then folds her hands, waiting. The bloom under the party (mesh 0x4930, flat on the floor) is the two finalist
# cards side by side.

def lettering(d, x0, y0, x1, y1, ink, slant: float, loop: float, seed: int):
    """Lines of cursive 'lettering': looping strokes; two cards differ only in slant and loop size."""
    lines = max(2, int((y1 - y0) // 9))
    for li in range(lines):
        y = y0 + (li + 0.7) * (y1 - y0) / lines
        pts = []
        w = (x1 - x0) * (0.95 if li % 2 == 0 else 0.7)
        steps = max(8, int(w // 2))
        for i in range(steps + 1):
            t = i / steps
            a = t * math.pi * (w / 4.5) + seed
            pts.append((x0 + (x1 - x0 - w) / 2 + t * w + slant * math.sin(a) * loop,
                        y - loop * abs(math.sin(a)) * (1.2 if (i + seed) % 7 == 0 else 1)))
        d.line(pts, fill=ink, width=1)


def card(d, box, style: int):
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=4)                               # gold border
    d.rectangle((x0 + 2, y0 + 2, x1 - 2, y1 - 2), fill=1)  # cream card
    d.rectangle((x0 + 4, y0 + 4, x1 - 4, y1 - 4), outline=4)
    lettering(d, x0 + 6, y0 + 6, x1 - 6, y1 - 8, 2, slant=1.0 + 0.4 * style, loop=2.2 + 0.4 * style, seed=style)
    cx = (x0 + x1) / 2
    d.line((cx - 4, y1 - 6, cx + 4, y1 - 6), fill=3)       # a small red flourish


def font_cards(path: Path) -> Path:
    """BRAND's 240 x 128 sheet as invitation cards (both palette rows read it). Palette: 1 cream, 2 ink, 3 red,
    4 gold."""
    from PIL import Image, ImageDraw
    im = Image.new("P", (240, 128), 0)
    pal = [0, 0, 0, 246, 238, 220, 40, 34, 40, 196, 32, 44, 200, 160, 60] + [150, 140, 120] * 11
    im.putpalette(pal + [0] * (768 - len(pal)))
    d = ImageDraw.Draw(im)
    card(d, (2, 2, 44, 125), 0)                            # the big bolt strip
    card(d, (128, 2, 170, 125), 1)                         # the second bolt
    card(d, (180, 4, 236, 60), 2)                          # the glow band
    for x, y in [(48, 4), (80, 4), (48, 36), (80, 36), (48, 68), (80, 68), (48, 100), (80, 100)]:
        card(d, (x, y, x + 28, y + 24), (x + y) % 3)       # the sparks: small cards
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def finalists(old) -> dict:
    """The bloom (flat on the floor under the party, plane xz) as the two finalist cards side by side, gold-edged
    cream, lettering lines in ink; the left one's last line a touch more slanted."""
    shapes = []
    for sx in (-1, 1):
        cx = sx * 820
        shapes.append(K.rect((200, 160, 60), cx - 700, -950, cx + 700, 950))
        shapes.append(K.rect((246, 238, 220), cx - 640, -890, cx + 640, 890))
        for k in range(3):                    # three lines of lettering (the mesh holds about ten quads)
            y = -500 + k * 420
            w = 1000 if k != 1 else 720
            shapes.append(K.rect((40, 34, 40), cx - w / 2, y, cx + w / 2, y + 70 + (30 if sx < 0 and k == 2 else 0)))
    return K.card_mesh(shapes, old, plane="xz")


def font_clip(rig: K.Rig) -> K.Clip:
    ff7, wp = rig.ff7("BRAND", 0)
    n = len(ff7)
    track = grip_track(ff7, wp)
    shows = (24, 44, 64)          # each card held up at arm's length, then lowered; FF7's bolts come 60-100

    def present(f: int) -> K.Pose:
        p = ff7[f].copy()
        h = p.joint(HEAD)
        front, side = axes(p)
        up = max([math.sin(min(1, max(0, (f - s) / 14)) * math.pi) for s in shows] + [0.0])
        k = ramp(f, 18, 24)
        hold = h + front * (200 + 140 * up) + side * 60 + UP * (40 + 90 * up) + DOWN * 120 * (1 - up)
        if f >= 92:               # hands folded, waiting for their answer
            hold = h + front * 160 + DOWN * 300
            k = 1
        q = p.copy()
        # the right hand keeps the staff down at her side (planted), the left holds each card up
        q.reach(R_UPPER, p.root - side * 170 + front * 40 + UP * 40, pole=-side + DOWN * 0.2)
        q.reach(L_UPPER, hold if f < 92 else hold + side * 70, pole=side + DOWN * 0.6)
        q.look(hold + front * 400, 0.6 * (1 if f < 92 else 0.3))
        if f >= 92:
            q.turn(HEAD, side, 6 * math.sin(f * 0.5))
        return K.blend(p, q, k)

    poses = [present(f) for f in range(n)]

    def weapon(p, f):
        k = ramp(f, 14, 20)
        front, side = axes(p)
        tucked = K.pointing(K.unit(DOWN * 0.95 - side * 0.3), p.joint(R_HAND) + K.unit(DOWN * 0.95 - side * 0.3) * 300,
                            x_hint=side)
        return blend4(track(p, f), tucked, k) if k else track(p, f)

    return K.clip(lambda f: poses[f], n, weapon=weapon, extra=K.natural_neck(HEAD),
                  about="pick a font: each card held up in turn, then the hands folded, waiting")


def pick_a_font(rig: K.Rig) -> Path:
    font_cards(OUT / "font-cards.png")
    old = next(m for o, _, m in K.effect_meshes("BRAND") if o == 0x4930)
    return K.write(OUT / "pick-a-font.json", "aeris", "2-2", "BRAND", clips={0: font_clip(rig)},
                   meshes={0x4930: finalists(old)},
                   about="Pick a Font: invitation cards in nearly identical scripts flash up round the party one "
                         "after another as she holds each up; the two finalists open on the floor under them")


# -- 2-2 The Doll (Fury Brand: BRAND) -------------------------------------------------------------------------------
# T408 (Mikola, 2026-11-19: "much funnier ideas with susan"). Fury Brand fills the allies' Grievance: she proudly
# presents her antique doll, which looks exactly like George's mother (susan_doll.py), holds it up beside her face in
# FF7's close shot, then thrusts it at each side of the party in turn; FF7's bolts (red now: rage) strike them as the
# doll is shoved in their faces; she hugs it, rocks it, and tucks it away behind her back. The staff is stood on the
# floor beside her the whole time. The doll is a prop drawn by a callback on BRAND's watchdog (susan_props), held in
# her left hand (LIVE on bone 13) and offset to sit between her hands.
DOLL_HAND = L_HAND
DOLL_N = 105                  # FF7's entry 0
STAFF_MID = 450               # the staff stood on the floor: its grip (the middle) this high
DOLL_SHOW = 9                 # clip frame the doll comes out from behind her back
DOLL_LAG = 0                  # the watchdog's count against the clip's frame (the prop's Track is in watchdog frames)


def doll_keys():
    """(frame, what the hands do): kept for reference; `doll_clip` drives each theatrical beat with Disney timing."""
    return [(0, "grip"), (6, "plant"), (14, "back"), (22, "up"), (45, "up"), (54, "left"), (64, "left"),
            (72, "right"), (82, "right"), (90, "hug"), (96, "hug"), (100, "back"), (104, "grip")]


def doll_centre(p: K.Pose, what: str, f: int) -> np.ndarray:
    """Where the doll's waist sits for beat `what` (world, FF7 units) — kept well within Susan's 234-unit arm reach."""
    h = p.joint(HEAD)
    front, side = axes(p)
    bob = 14 * math.sin(f * math.pi / 5.5)
    return {"back": p.root - front * 115 + UP * 55,
            "up": h + front * 165 + side * 85 + DOWN * (115 + bob),
            "left": h + front * 165 + side * 190 + DOWN * (135 + bob),
            "right": h + front * 165 - side * 190 + DOWN * (135 + bob),
            "hug": h + front * 115 + DOWN * 195,
            }.get(what, p.root - front * 115 + UP * 55)


def doll_clip(rig: K.Rig) -> tuple[K.Clip, list]:
    """2-2 The Doll (BRAND c0, 105f): PURE HORROR-COMEDY — secretive gather -> eerie Stepford-sweet deadpan
    cradling Estelle beside her face -> ABRUPT 2.5-frame jump-scare lunge thrusting Estelle straight into the
    camera (`deadpan_whip`) + uncanny 15 Hz possessed jitter (`rage_tremor`) + violent whip-thrusts LEFT & RIGHT
    -> chilling instant snap back to sweet adoring hug & tuck away."""
    idle = rig.pose()
    front0, side0 = body_axes(idle)
    l_ank0, r_ank0 = idle.tip(L_SHIN).copy(), idle.tip(R_SHIN).copy()

    raw_poses: list[K.Pose] = []
    doll_meta: list[tuple[np.ndarray | None, float]] = []
    tremor_env: list[float] = []
    for f in range(DOLL_N):
        w_gather = D.window(f, 4, 17, fade_in=4.5, fade_out=4.0)
        t_reveal = D.antic_action(f, 12, 15, 22, 27, antic=-0.16, over=1.14, end=1.0)
        w_sweet = D.window(f, 21, 43, fade_in=4.5, fade_out=2.0)           # eerie deadpan sweet cradle!
        # ABRUPT HORROR JUMP-SCARE THRUST straight into the camera at f=41 -> 44.0!
        t_scare = D.deadpan_whip(f, 41.0, 44.0, 49.5, hold_amp=0.05, over=1.26, end=1.0) * (1.0 - D.ramp(f, 52, 56))
        # Second violent whip-thrust LEFT at f=52.5 -> 55.5 (+ second jab at 58.5), then RIGHT at f=64.5 -> 67.5 (+ jab at 71.5)!
        t_left = D.deadpan_whip(f, 52.5, 55.5, 60.5, hold_amp=0.0, over=1.22, end=1.0) * (1.0 - D.ramp(f, 62, 66))
        t_right = D.deadpan_whip(f, 64.5, 67.5, 73.0, hold_amp=0.0, over=1.24, end=1.0) * (1.0 - D.ramp(f, 79, 84))
        w_possessed = D.window(f, 42.5, 81.5, fade_in=2.0, fade_out=3.0)
        jolt_l = D.punch_impact_pulse(f, 58.5, antic_frames=2.2, snap_frames=2.2, settle_frames=5.0, antic=-0.22, over=1.20)
        jolt_r = D.punch_impact_pulse(f, 71.5, antic_frames=2.2, snap_frames=2.2, settle_frames=5.5, antic=-0.22, over=1.20)
        w_hug = D.window(f, 82, 97, fade_in=4.5, fade_out=4.0)
        w_active = D.ramp(f, 0, 5) * (1.0 - D.ramp(f, 100, 104))

        # Grounded hips: secretive crouch -> eerie prim poise -> violent predatory lunge on scare/thrusts -> sweet rock
        hug_rock = math.sin((f - 84) * math.tau / 7.5) * w_hug
        sweet_sway = math.sin((f - 24) * math.tau / 18.0) * w_sweet
        scare_k = max(0.0, t_scare)
        left_k = max(0.0, t_left)
        right_k = max(0.0, t_right)

        root_y = (-496.0
                  + 42.0 * w_gather
                  - 6.0 * w_sweet
                  + 44.0 * scare_k
                  + 32.0 * left_k + 12.0 * max(0.0, jolt_l)
                  + 32.0 * right_k + 12.0 * max(0.0, jolt_r)
                  + 14.0 * abs(hug_rock))
        sway = (8.0 * sweet_sway + 28.0 * left_k - 28.0 * right_k + 16.0 * hug_rock)
        fwd_shift = (-14.0 * w_gather
                     + 56.0 * scare_k
                     + 34.0 * (left_k + right_k)
                     - 12.0 * w_hug)
        root_pos = np.array([idle.root[0], root_y, idle.root[2]]) + side0 * sway + front0 * fwd_shift

        p = _stand_base(idle, root_pos[0], root_pos[1], root_pos[2])
        front, side = body_axes(p)

        # Spine & shoulders: sweet prim posture snaps violently into hunched predatory horror-lunge!
        pitch = (15.0 * w_gather
                 - 7.0 * w_sweet
                 + 25.0 * scare_k
                 + 18.0 * (left_k + right_k) + 8.0 * (max(0.0, jolt_l) + max(0.0, jolt_r))
                 + 8.0 * w_hug)
        twist = (-14.0 * w_gather
                 + 34.0 * left_k - 34.0 * right_k
                 + 10.0 * hug_rock)
        lean = (-5.0 * sweet_sway - 12.0 * left_k + 12.0 * right_k + 9.0 * hug_rock)
        shrug = (14.0 * w_possessed + 11.0 * w_hug - 4.0 * w_gather)
        _susan_torso(p, front, side, pitch=pitch, twist=twist, lean=lean, shrug_l=shrug, shrug_r=shrug)
        D.moving_hold(p, f, front, side, amp=0.55 * w_active, period=30.0,
                      spine_deg=2.2, sway_deg=1.8, head_deg=1.4, head=False)

        _pin_feet(p, l_ank0, r_ank0, front0, side0, idle, max_frac=0.982)

        # Doll waist trajectory: serene beside cheek -> EXPLOSIVE jump-scare straight into camera -> violent L/R shoves!
        h = p.joint(HEAD)
        c_back = p.root - front * 110 + UP * 55
        c_up = h + front * 150 + side * 88 + DOWN * (124 + 8 * math.sin(f * math.pi / 7.0))
        c_scare = h + front * 224 + side * 14 + DOWN * 82
        c_left = h + front * 195 + side * 188 + DOWN * 105
        c_right = h + front * 195 - side * 188 + DOWN * 105
        c_hug = h + front * 115 + DOWN * (192 - 10 * abs(hug_rock)) + side * (16 * hug_rock)

        if f < 4:
            c, yaw = None, 0.0
        elif f < 14:
            c, yaw = c_back, 0.0
        elif f < 27:
            u = min(max(t_reveal, 0.0), 1.0)
            c = D.swing_arc(p.joint(CHEST_BONE), c_back - p.joint(CHEST_BONE), c_up - p.joint(CHEST_BONE),
                            u, out_boost=0.22, lift=35.0)
            yaw = 0.0
        elif f <= 41:
            # Eerie Stepford-sweet calm cradling right beside her cheek (tiny micro-creep toward lens!)
            creep = D.ramp(f, 27, 41)
            c = c_up + front * (14.0 * creep) + side * (10.0 * sweet_sway)
            yaw = 0.08 * sweet_sway
        elif f < 53:
            # ABRUPT 2.5-frame horror jump-scare thrust straight into the camera!
            u = min(max(t_scare, 0.0), 1.0)
            c = D.arc_lerp(c_up, c_scare, u, UP * 18 + front * 28)
            if t_scare > 1.0:
                c = c + front * (34.0 * (t_scare - 1.0)) + UP * (14.0 * (t_scare - 1.0))
            yaw = 0.0
        elif f < 65:
            # Violent snap-shove LEFT into the party as red rage bolts strike!
            u = min(max(t_left, 0.0), 1.0)
            c = D.arc_lerp(c_scare, c_left, u, front * 34 + UP * 20)
            if t_left > 1.0:
                c = c + side * (32.0 * (t_left - 1.0)) + front * (20.0 * (t_left - 1.0))
            yaw = min(1.0, u)
        elif f < 82:
            # Violent whip-shove RIGHT into the other side of the party!
            u = min(max(t_right, 0.0), 1.0)
            c = D.arc_lerp(c_left, c_right, u, front * 48 + UP * 26)
            if t_right > 1.0:
                c = c - side * (32.0 * (t_right - 1.0)) + front * (20.0 * (t_right - 1.0))
            yaw = 1.0 * (1.0 - u) - 1.0 * min(1.0, u)
        elif f < 95:
            # Chilling instant return to serene loving hug & rock!
            u = D.smoothstep((f - 82) / 6.0)
            c = D.arc_lerp(c_right, c_hug, u, UP * 22 + front * 14)
            yaw = -1.0 * (1.0 - u) + 0.16 * hug_rock
        elif f < 101:
            u = D.smoothstep((f - 95) / 5.5)
            c = D.swing_arc(p.joint(CHEST_BONE), c_hug - p.joint(CHEST_BONE), c_back - p.joint(CHEST_BONE),
                            u, out_boost=0.20, lift=-10.0)
            yaw = 0.0
        else:
            c, yaw = None, 0.0

        # Solve both arms cleanly (`D.safe_reach`, max_frac=0.945 -> ZERO locks!)
        if c is not None:
            doll_blend = D.ramp(f, 4, 10) * (1.0 - D.ramp(f, 99, 103))
            across = K.unit(side * math.cos(math.radians(65.0 * yaw)) - front * math.sin(math.radians(65.0 * yaw)))
            lt, rt = c + across * 46.0, c - across * 46.0
            q = p.copy()
            D.safe_reach(q, L_UPPER, lt, side + DOWN * 0.65 - front * 0.25, ref_pose=idle, max_frac=0.945)
            D.safe_reach(q, R_UPPER, rt, -side + DOWN * 0.65 - front * 0.25, ref_pose=idle, max_frac=0.945)
            p = K.blend(p, q, doll_blend)

        # Unblinking horror-comedy gaze: sweet tilt -> intense dead-on glare -> doting hug!
        if c is not None and 22 <= f <= 41:
            _susan_look(p, h + front * 600 + side * 110 + UP * 30, 0.72, ref=idle)
            p.turn(HEAD, front, 7.0 * sweet_sway)
        elif 41 < f < 82:
            _susan_look(p, h + front * 720 + side * (420.0 * yaw) + UP * 15, 0.80, ref=idle)
        elif 82 <= f < 95:
            _susan_look(p, c_hug + front * 220 + DOWN * 50, 0.68, ref=idle)
            p.turn(HEAD, front, 8.0 * hug_rock)
        else:
            _susan_look(p, h + front * 800 + UP * 30, 0.55 * w_active, ref=idle)

        # Seamless grounded tie-in to poised idle at ends
        end_w = D.ramp(f, 0, 3.5) * (1.0 - D.ramp(f, DOLL_N - 4.5, DOLL_N - 1))
        if end_w < 1.0:
            p0 = _stand_base(idle, idle.root[0], -496.0, idle.root[2])
            _pin_feet(p0, l_ank0, r_ank0, front0, side0, idle, max_frac=0.982)
            p = K.blend(p0, p, end_w)

        raw_poses.append(p)
        doll_meta.append((c, yaw))
        # Possessed 15 Hz jitter during the camera jump-scare & both party thrusts!
        tremor_env.append(w_possessed)

    def _doll_tremor(p: K.Pose, f: int) -> None:
        amp = tremor_env[f]
        if amp > 1e-4:
            fr, sd = body_axes(p)
            D.rage_tremor(p, f, fr, sd, amp=amp, torso_deg=4.6, arm_deg=7.6, head_deg=1.8, seed=7)

    clip, final_poses = _finalize_clip(
        raw_poses, weapon=STASH, ref=idle, overlap_scale=0.85, spring=0.10,
        post_fn=_doll_tremor,
        about="the doll: eerie sweet deadpan cradle -> abrupt horror jump-scare thrust into camera with "
              "possessed 15Hz tremor and violent party shoves -> chilling snap back to sweet hug",
    )
    # Keep `off = c - p.joint(L_HAND)` smooth from the pre-tremor `raw_poses` hand midpoint so `doll_track` stays
    # compact inside BRAND's container tail while the LIVE-tracked doll automatically inherits L_HAND's 15Hz jitter!
    synced_meta: list[tuple[np.ndarray | None, float]] = []
    for f, (rp, fp, (c, yaw)) in enumerate(zip(raw_poses, final_poses, doll_meta)):
        if c is None or f < DOLL_SHOW:
            synced_meta.append((None, 0.0))
        elif 11 <= f <= 96:
            # Smooth hand-to-waist offset in world space (unchanged by 15Hz jitter -> doll shakes WITH her hands!)
            smooth_off = 0.5 * (rp.joint(R_HAND) - rp.joint(L_HAND))
            synced_meta.append((fp.joint(L_HAND) + smooth_off, yaw))
        else:
            synced_meta.append((c, yaw))
    return clip, (final_poses, synced_meta)


def doll_track(poses, doll) -> "object":
    """The doll's Track: LIVE on her left hand, offset to the doll's waist, turned to face the camera (the stance's
    front) or the side she thrusts it at; a step whenever it has moved 10 units or turned 4 degrees."""
    import snap_props as P
    t = P.Track()
    t.add(DOLL_LAG + 1, -1)
    last = None
    run = 0
    steps = []
    for f, (p, (c, yaw)) in enumerate(zip(poses, doll)):
        if c is None or f < DOLL_SHOW:
            steps.append(None)
            continue
        off = c - p.joint(DOLL_HAND)
        # the doll's face (-z) turned to the stance's front (1, 0, -1), then 70 degrees towards the side
        ang = -45.0 + 70.0 * yaw
        steps.append((np.round(off).astype(int), int(round(ang / 360 * 4096))))
    k = 0
    while k < len(steps):
        s = steps[k]
        j = k + 1
        while j < len(steps) and ((s is None and steps[j] is None) or (
                s is not None and steps[j] is not None and np.abs(steps[j][0] - s[0]).max() < 10
                and abs(steps[j][1] - s[1]) < 46)):
            j += 1
        if s is None:
            t.add(j - k, -1)
        else:
            t.add(j - k, 0, rot=(0, s[1], 0), off=tuple(s[0]), flags=P.LIVE | (DOLL_HAND << 8))
        k = j
    return t


def the_doll(rig: K.Rig) -> Path:
    import susan_doll
    import susan_props as SP
    clip, (poses, doll) = doll_clip(rig)
    track = doll_track(poses, doll)
    hole, scratch, code, _ = SP.effect_props(SP.BRAND, track, [susan_doll.doll_bytes()])
    path = K.write(OUT / "the-doll.json", "aeris", "2-2", "BRAND", clips={0: clip},
                   about="The Doll: her antique doll, which looks exactly like George's mother, held up proudly and "
                         "thrust at each side of the party; FF7's bolts, red, are their rage")
    import json
    data = json.loads(path.read_text())
    data["meshes"] = hole
    data["scratch"] = scratch
    data["code"] = code
    path.write_text(json.dumps(data, separators=(",", ":")).replace("],[", "],\n[") + "\n")
    return path


# -- 3-1 Bubble Boy (Planet Protector: S_GUARD) ---------------------------------------------------------------------
# T408. FF7's twirl in the close shot (0-22); then a giant clear plastic bubble drops out of the sky over the whole
# party (susan_bubble.py: semi-transparent panels, a solid rim, seams and glints; drawn by a callback on S_GUARD's
# watchdog, centred on the party's middle place, world x 0) and lands with a bounce; she flinches, looks round at it,
# knocks on the plastic three times, peering out, then waves out at the foes, pleased; it lifts off as FF7's stars
# finish. The stars are FF7's (white-blue now: the bubble's sparkle). Mechanics stay FF7's (Peerless on the party).
BUBBLE_N = 99                  # FF7's entry 0
BUBBLE_DROP = (22, 30)         # watchdog frames: falls from the sky, lands
BUBBLE_LIFT = (90, 99)         # floats back up
BUBBLE_Z = 1950                # world z of its middle: the party's rows stand at z 1700-2216
BUBBLE_FALL = 7000


def bubble_track(lag: int = 0) -> list:
    import snap_props as P
    tracks = []
    for mesh in (0, 1):
        t = P.Track()
        a, b = (f + lag for f in BUBBLE_DROP)
        c, d = (f + lag for f in BUBBLE_LIFT)
        t.add(a, -1)
        for f in range(a, b):                                   # it falls, accelerating
            u = (f - a + 1) / (b - a)
            t.add(1, mesh, off=(0, -BUBBLE_FALL * (1 - u * u), BUBBLE_Z))
        for k, y in enumerate((-160, -230, -120, 0, -40, 0)):  # the bounce
            t.add(1, mesh, off=(0, y, BUBBLE_Z))
        t.add(c - b - 6, mesh, off=(0, 0, BUBBLE_Z))
        for f in range(c, d):
            u = (f - c + 1) / (d - c)
            t.add(1, mesh, off=(0, -BUBBLE_FALL * u * u, BUBBLE_Z))
        tracks.append(t)
    return tracks


def bubble_clip(rig: K.Rig) -> K.Clip:
    """3-1 Bubble Boy (S_GUARD c0, 99f): prim calm setup -> bubble drops & flinch -> 2-beat deadpan realization ->
    ABRUPT CLAUSTROPHOBIC PANIC FLAILING (`deadpan_whip` + `cursed_spasm` + frantic alternating palm-slams against
    the plastic walls + 15 Hz `rage_tremor` hyperventilation) -> instant eerie Stepford recovery & polite wave!"""
    idle = rig.pose()
    front0, side0 = body_axes(idle)
    l_ank0, r_ank0 = idle.tip(L_SHIN).copy(), idle.tip(R_SHIN).copy()
    n = BUBBLE_N

    raw_poses: list[K.Pose] = []
    tremor_env: list[float] = []
    for f in range(n):
        w_calm = D.window(f, 1, 24, fade_in=4.0, fade_out=4.0)
        w_lookup = D.window(f, 19, 31, fade_in=4.0, fade_out=3.0)
        flinch = D.antic_pulse(f, 27, 29, 31, 37, antic=-0.18, over=1.18)    # dome impact squash at f=30
        bounce = D.spring_rebound(f - 30.0, freq=0.68, decay=0.22, duration=10.0)
        # ABRUPT PANIC BREAKOUT at f=38 -> 40.5!
        t_panic = D.deadpan_whip(f, 38.0, 40.5, 45.0, hold_amp=0.04, over=1.28, end=1.0) * (1.0 - D.ramp(f, 74, 79))
        w_flail = D.window(f, 39, 67, fade_in=2.5, fade_out=3.5)             # frantic double-hand plastic-wall slams!
        w_glass = D.window(f, 65, 78, fade_in=2.5, fade_out=3.0)             # palms pressed shaking against front wall!
        # Alternating frantic palm-slams against the invisible bubble dome!
        slam_l = (D.punch_impact_pulse(f, 42.5, 2.0, 1.8, 4.5, -0.35, 1.30)
                  + D.punch_impact_pulse(f, 52.5, 2.0, 1.8, 4.5, -0.35, 1.30)
                  + D.punch_impact_pulse(f, 62.5, 2.0, 1.8, 4.5, -0.35, 1.30))
        slam_r = (D.punch_impact_pulse(f, 47.5, 2.0, 1.8, 4.5, -0.35, 1.30)
                  + D.punch_impact_pulse(f, 57.5, 2.0, 1.8, 4.5, -0.35, 1.30))
        w_wave = D.window(f, 78, 92, fade_in=3.5, fade_out=4.5)              # instant Stepford-polite wave!
        w_lift = D.window(f, 89, 96, fade_in=3.0, fade_out=3.5)

        wave_sway = math.sin((f - 78) * math.tau / 10.0) * w_wave
        panic_bob = math.sin((f - 40) * math.tau / 5.0) * w_flail
        # Keep hips eerily deadpan-steady during calm setup (`f=0..22`) & Stepford recovery (`f=80..98`) so
        # the sudden dome-drop squash & claustrophobic panic breakout hit harder (and legs stay compact in S_GUARD)!
        root_y = (-496.0
                  + 54.0 * max(0.0, flinch) - 10.0 * bounce
                  + 28.0 * w_flail + 16.0 * abs(panic_bob)
                  + 32.0 * w_glass
                  - 10.0 * w_wave)
        sway = (26.0 * math.sin((f - 40) * math.pi / 4.2) * w_flail
                + 10.0 * wave_sway)
        fwd = (-14.0 * w_lookup - 16.0 * max(0.0, flinch)
               + 36.0 * w_flail + 42.0 * w_glass + 14.0 * max(0.0, slam_l + slam_r))
        root_pos = np.array([idle.root[0], root_y, idle.root[2]]) + side0 * sway + front0 * fwd

        p = _stand_base(idle, root_pos[0], root_pos[1], root_pos[2])
        front, side = body_axes(p)

        pitch = (-9.0 * w_lookup
                 + 18.0 * max(0.0, flinch) - 5.0 * bounce
                 + 18.0 * w_flail + 20.0 * w_glass
                 - 7.0 * w_wave - 7.0 * w_lift)
        twist = (24.0 * math.sin((f - 40) * math.pi / 4.2) * w_flail
                 + 9.0 * wave_sway)
        lean = (10.0 * panic_bob + 8.0 * wave_sway)
        _susan_torso(p, front, side, pitch=pitch, twist=twist, lean=lean)
        D.moving_hold(p, f, front, side, amp=0.55 * w_calm, period=26.0,
                      spine_deg=2.2, sway_deg=1.6, head_deg=1.4, head=False)

        _pin_feet(p, l_ank0, r_ank0, front0, side0, idle, max_frac=0.982)

        h = p.joint(HEAD)
        # Eerie poised calm hands (gentle poised sway keeps st <= 4 while legs stay still for S_GUARD byte budget!)
        calm_osc = math.sin(f * math.pi / 6.0) * w_calm
        l_calm = h + front * 105 + side * (125 + 14 * calm_osc) + DOWN * (170 - 16 * calm_osc)
        r_calm = h + front * 105 - side * 125 + DOWN * 170
        l_shield = h + front * 145 + side * 65 + UP * 58
        r_shield = h + front * 140 - side * 75 + UP * 42

        l_slam = h + front * (175 + 58 * slam_l) + side * (115 + 45 * math.sin((f - 40) * 0.7)) + UP * (25 + 48 * max(0.0, slam_l))
        r_slam = h + front * (175 + 58 * slam_r) - side * (115 + 45 * math.cos((f - 40) * 0.7)) + UP * (25 + 48 * max(0.0, slam_r))

        l_glass = h + front * 208 + side * 112 + UP * 26
        r_glass = h + front * 208 - side * 112 + UP * 26

        wave_osc = math.sin((f - 78) * math.pi / 3.6)
        l_wave = h + front * 110 + side * (175 + 58 * wave_osc) + UP * (82 + 18 * math.cos((f - 78) * math.pi / 3.6))
        r_wave = h + front * 105 - side * 125 + DOWN * 175

        k_sh = D.window(f, 26, 36, fade_in=3.0, fade_out=3.5)
        l_list = [(w_calm * 0.85, l_calm, side + DOWN * 0.65),
                  (k_sh, l_shield, side + DOWN * 0.4 + front * 0.3),
                  (w_flail, l_slam, side + DOWN * 0.5),
                  (w_glass, l_glass, side + DOWN * 0.5),
                  (w_wave, l_wave, side + DOWN * 0.55)]
        # Right arm stays poised in rest stance during calm setup & final left-hand wave (saves ~150B in S_GUARD!)
        r_list = [(k_sh, r_shield, -side + DOWN * 0.4 + front * 0.3),
                  (w_flail, r_slam, -side + DOWN * 0.5),
                  (w_glass, r_glass, -side + DOWN * 0.5)]
        for upper, hand_b, w_list in ((L_UPPER, L_HAND, l_list), (R_UPPER, R_HAND, r_list)):
            ws = sum(w for w, _, _ in w_list)
            if ws > 1e-4:
                tgt = sum(w * pt for w, pt, _ in w_list) / ws
                pole = sum(w * pl for w, _, pl in w_list) / ws
                q = p.copy()
                D.safe_reach(q, upper, tgt, pole, ref_pose=idle, max_frac=0.945)
                if hand_b == L_HAND and w_wave > 0.2:
                    q.turn(L_HAND, front, 26.0 * math.sin((f - 79.5) * math.pi / 3.6) * w_wave)
                p = K.blend(p, q, min(1.0, ws))

        # Layer unhinged asymmetric `D.cursed_spasm` during the panicked wall-flailing (`f=40..66`)!
        if w_flail > 0.05:
            D.cursed_spasm(p, f, front, side, amp=0.68 * w_flail, freq=1.9, head_deg=2.4)

        look_up = max(w_lookup, w_lift)
        look_target = (h + front * 540
                       + UP * (520.0 * look_up + 50.0 * w_wave - 110.0 * max(0.0, flinch) + 40.0 * w_flail)
                       + side * (320.0 * math.sin((f - 40) * math.pi / 4.2) * w_flail + 90.0 * wave_sway))
        _susan_look(p, look_target, 0.72, ref=idle)
        if w_wave > 0.1:
            p.turn(HEAD, front, 8.0 * wave_sway)

        end_w = D.ramp(f, 0, 3.5) * (1.0 - D.ramp(f, n - 4.5, n - 1))
        if end_w < 1.0:
            p0 = _stand_base(idle, idle.root[0], -496.0, idle.root[2])
            _pin_feet(p0, l_ank0, r_ank0, front0, side0, idle, max_frac=0.982)
            p = K.blend(p0, p, end_w)
        raw_poses.append(p)
        # 15 Hz claustrophobic panic tremor peaks cleanly as she hyperventilates with palms pressed on the glass (`f=64..78`)!
        tremor_env.append(w_glass * min(1.0, max(0.0, t_panic)))

    def _bubble_tremor(p: K.Pose, f: int) -> None:
        amp = tremor_env[f]
        if amp > 1e-4:
            fr, sd = body_axes(p)
            D.rage_tremor(p, f, fr, sd, amp=amp, torso_deg=7.5, arm_deg=11.5, head_deg=2.4, seed=3)

    clip, _ = _finalize_clip(
        raw_poses, weapon=STASH, ref=idle,
        overlap_scale=0.65, spring=0.07,
        skip_overlap=LEG_BONES + (19, 27, L_COLLAR, R_COLLAR, L_HAND, R_HAND),
        post_fn=_bubble_tremor,
        about="bubble boy: prim calm setup -> abrupt panicked claustrophobic flailing and frantic palm-slams "
              "against the plastic bubble walls (`cursed_spasm` + `rage_tremor`) -> eerie instant Stepford wave",
    )
    return clip


def bubble_boy(rig: K.Rig) -> Path:
    import json
    import susan_bubble as B
    import susan_props as SP
    hole, scratch, code, _ = SP.effect_props(SP.S_GUARD, bubble_track(),
                                              [B.mesh_bytes(B.glass_soup()), B.mesh_bytes(B.frame_soup())],
                                              flags=(0x28, 0x20))
    path = K.write(OUT / "bubble-boy.json", "aeris", "3-1", "S_GUARD", clips={0: bubble_clip(rig)},
                   about="Bubble Boy: a giant clear plastic bubble drops over the party; she knocks on it and waves")
    data = json.loads(path.read_text())
    data["scratch"] = scratch
    data["code"] = code
    data["camera"] = bubble_camera()
    path.write_text(json.dumps(data, separators=(",", ":")).replace("],[", "],\n[") + "\n")
    return path


# -- 4-1 The Foundation (Great Gospel: GOSPEL) ----------------------------------------------------------------------
# T408. FF7's Great Gospel, its rain, its sky and its light, but where the angels fly a giant novelty cheque from The
# Susan Ross Foundation (susan_cheque.py) floats down out of the light, rocking like a leaf, and hangs over the party
# while they are healed and protected (FF7's Full Cure and Peerless). The angel stays collapsed (T344's
# hide_gospel_angel: the effect skins its vertices, so a new mesh there tears). Susan, instead of praying: hands
# clasped, chin up, the philanthropist, then an arm swept up to present her gift.
CHEQUE_FALL = (136, 160)       # watchdog frames (from about 3.2 s): down through FF7's light onto the party
CHEQUE_END = 230
CHEQUE_HANG = (0, -1250, 1500)  # world: over the party's middle, a little towards the camera, above their heads
CHEQUE_TILT = 170              # 1/4096 turns back (x): its face towards the camera above


def cheque_track(lag: int = 0) -> "object":
    import snap_props as P
    t = P.Track()
    a, b = (f + lag for f in CHEQUE_FALL)
    x, y, z = CHEQUE_HANG
    t.add(a, -1)
    for f in range(a, b):
        u = (f - a + 1) / (b - a)
        e = 1 - (1 - u) ** 2                                  # slowing as it arrives
        rock = math.sin(u * math.pi * 3) * (1 - u)           # a falling leaf's sway
        t.add(1, 0, rot=(CHEQUE_TILT, 0, int(300 * rock)), off=(x + 500 * rock, y - 4500 * (1 - e), z))
    for f in range(b, CHEQUE_END + lag, 2):                  # it hangs there, bobbing
        bob = math.sin((f - b) * math.pi / 15)
        t.add(2, 0, rot=(CHEQUE_TILT, 0, int(25 * bob)), off=(x, y + 30 * bob, z))
    return t


def foundation_clip(rig: K.Rig) -> K.Clip:
    """4-1 The Foundation (GOSPEL c0, 157f): regal grounded 4-step entrance -> stately cursive cheque signature ->
    poised skyward presentation of the giant novelty cheque -> ABRUPT VIOLENT TWO-HANDED CHEQUE-SLAM (`deadpan_whip`
    + `punch_impact_pulse` + `recoil_knockback`) -> UNHINGED MEGALOMANIACAL POWER-POSE TREMOR (`rage_tremor`) ->
    chilling instant return to regal poise & grounded 3-step exit."""
    ff7, _ = rig.ff7("GOSPEL", 0)
    n = len(ff7)
    idle = rig.pose()
    front0, side0 = body_axes(idle)
    l_ank0, r_ank0 = idle.tip(L_SHIN).copy(), idle.tip(R_SHIN).copy()

    # Walk forward from z=0 to z=-350 (GOSPEL's exact camera spotlight mark) with crisp grounded steps!
    mark = np.array([0.0, 0.0, -350.0])
    l_way = [(-1, -1, l_ank0),
             (10, 18, l_ank0 + mark * 0.52),
             (26, 34, l_ank0 + mark),
             (143, 150, l_ank0 + mark * 0.35),
             (151, 155, l_ank0)]
    r_way = [(-1, -1, r_ank0),
             (2, 10, r_ank0 + mark * 0.48),
             (18, 26, r_ank0 + mark),
             (138, 144, r_ank0 + mark * 0.45),
             (147, 154, r_ank0)]

    raw_poses: list[K.Pose] = []
    tremor_env: list[float] = []
    for f in range(n):
        l_ank, lift_l = _step_clean(l_way, f, lift=68.0)
        r_ank, lift_r = _step_clean(r_way, f, lift=68.0)
        mid_off = 0.5 * ((l_ank - l_ank0) + (r_ank - r_ank0))
        walk_bob = 15.0 * (lift_l + lift_r) - 10.0 * (1.0 - max(lift_l, lift_r)) * (D.window(f, 2, 34, 2, 2) + D.window(f, 138, 155, 2, 2))

        # Act 1-2: Stately poise -> grand skyward cheque presentation (f=76..92)
        w_inhale = D.antic_pulse(f, 33, 36, 40, 45, antic=-0.22, over=1.0)
        w_sign = D.window(f, 41, 74, fade_in=4.5, fade_out=4.0)
        dot_jab = D.punch_impact_pulse(f, 70.0, 3.0, 2.0, 5.0, antic=-0.35, over=1.24)
        t_lift = D.antic_action(f, 74, 78, 86, 92, antic=-0.22, over=1.14, end=1.0) * (1.0 - D.ramp(f, 92, 95))
        w_lift = D.window(f, 76, 95, fade_in=4.5, fade_out=2.0)

        # Act 3: ABRUPT VIOLENT TWO-HANDED CHEQUE-SLAM at f=92.0 -> 95.2!
        t_slam = D.deadpan_whip(f, 92.0, 95.2, 102.0, hold_amp=0.03, over=1.24, end=1.0) * (1.0 - D.ramp(f, 101, 105))
        slam_hit = D.punch_impact_pulse(f, 95.5, antic_frames=2.5, snap_frames=2.4, settle_frames=6.5, antic=-0.26, over=1.24)
        w_slam = D.window(f, 92, 104, fade_in=1.5, fade_out=3.0)

        # Act 4: ABRUPT SNAP INTO UNHINGED MEGALOMANIACAL POWER-POSE TREMOR (`f=104..136`)!
        t_power = D.deadpan_whip(f, 103.5, 106.5, 111.5, hold_amp=0.0, over=1.22, end=1.0) * (1.0 - D.ramp(f, 134, 139))
        w_power = D.window(f, 104, 138, fade_in=2.0, fade_out=3.5)
        nod1 = D.punch_impact_pulse(f, 115.0, 2.8, 2.5, 5.5, -0.22, 1.14)
        nod2 = D.punch_impact_pulse(f, 127.0, 2.8, 2.5, 5.5, -0.22, 1.14)

        slam_k = max(0.0, t_slam)
        power_k = max(0.0, t_power)
        lift_sway = math.sin((f - 82) * math.tau / 11.0) * w_lift
        power_sway = math.sin((f - 106) * math.tau / 14.0) * w_power

        root_y = (-494.0
                  - walk_bob
                  - 10.0 * max(0.0, w_inhale)
                  + 16.0 * w_sign + 12.0 * max(0.0, dot_jab)
                  - 12.0 * w_lift
                  + 54.0 * slam_k + 14.0 * max(0.0, slam_hit)
                  - 14.0 * power_k + 12.0 * (max(0.0, nod1) + max(0.0, nod2)))
        sway = (12.0 * (lift_r - lift_l)
                + 16.0 * math.sin((f - 42) * math.tau / 14.0) * w_sign
                + 16.0 * lift_sway
                + 16.0 * power_sway)
        fwd = (14.0 * w_sign + 14.0 * max(0.0, dot_jab)
               - 12.0 * w_lift
               + 44.0 * slam_k
               - 18.0 * power_k)
        root_pos = np.array([idle.root[0] + mid_off[0], root_y, idle.root[2] + mid_off[2]]) + side0 * sway + front0 * fwd

        p = _stand_base(idle, root_pos[0], root_pos[1], root_pos[2])
        front, side = body_axes(p)

        pitch = (-8.0 * max(0.0, w_inhale)
                 + 11.0 * w_sign + 10.0 * dot_jab
                 - 12.0 * w_lift
                 + 28.0 * slam_k + 8.0 * max(0.0, slam_hit)
                 - 16.0 * power_k + 13.0 * (max(0.0, nod1) + max(0.0, nod2)))
        twist = (8.0 * (lift_l - lift_r)
                 + 15.0 * math.cos((f - 42) * math.tau / 14.0) * w_sign
                 + 12.0 * lift_sway
                 + 18.0 * (max(0.0, nod1) - max(0.0, nod2)))
        lean = 5.0 * (lift_l - lift_r) + 6.0 * lift_sway + 9.0 * power_sway
        shrug = 8.0 * max(0.0, w_inhale) + 7.0 * w_lift + 16.0 * slam_k + 14.0 * power_k
        _susan_torso(p, front, side, pitch=pitch, twist=twist, lean=lean, shrug_l=shrug, shrug_r=shrug)
        D.moving_hold(p, f, front, side, amp=0.75 * (1.0 - w_slam), period=24.0,
                      spine_deg=2.6, sway_deg=2.2, head_deg=1.6, head=False)

        _pin_feet(p, l_ank, r_ank, front0, side0, idle, lift_l=lift_l, lift_r=lift_r, max_frac=0.982)

        h = p.joint(HEAD)
        chest = p.joint(CHEST_BONE)
        if f < 64:
            u_sig = ((f - 41) % 22) / 22.0
            sx = 105.0 - 210.0 * u_sig
            sy = 38.0 * math.sin((f - 41) * math.pi / 2.8)
            r_sign = h + front * 168 + side * sx + DOWN * (170 + sy)
        else:
            u_und = D.ramp(f, 63, 68)
            r_sign = h + front * (168 + 56 * dot_jab) + side * (105 - 210 * u_und) + DOWN * (190 + 36 * dot_jab)
        l_steady = h + front * 145 + side * 130 + DOWN * 190

        # Regal skyward cheque lift (f=76..92)
        u_lift = min(max(t_lift, 0.0), 1.0)
        low_l = chest + front * 125 + side * 75 + DOWN * 95
        low_r = chest + front * 125 - side * 75 + DOWN * 95
        high_l = h + front * 105 + side * (186 + 18 * lift_sway) + UP * 138
        high_r = h + front * 105 - side * (186 - 18 * lift_sway) + UP * 134
        l_present = D.swing_arc(chest, low_l - chest, high_l - chest, u_lift, out_boost=0.20, lift=28.0)
        r_present = D.swing_arc(chest, low_r - chest, high_r - chest, u_lift, out_boost=0.20, lift=28.0)

        # VIOLENT TWO-HANDED CHEQUE-SLAM (f=92..103): drives both arms brutally down-forward!
        l_slam = h + front * (195 + 32 * max(0.0, slam_hit)) + side * 112 + DOWN * (248 + 26 * max(0.0, slam_hit))
        r_slam = h + front * (195 + 32 * max(0.0, slam_hit)) - side * 112 + DOWN * (248 + 26 * max(0.0, slam_hit))

        # UNHINGED MEGALOMANIACAL POWER-POSE (f=104..138): wide triumphant rigid V-pose shaking with charitable power!
        l_power = h + front * 95 + side * (198 + 18 * power_sway) + UP * (105 + 16 * math.sin((f - 106) * math.pi / 4.5))
        r_power = h + front * 95 - side * (198 - 18 * power_sway) + UP * (105 - 16 * math.sin((f - 106) * math.pi / 4.5))

        w_walk = D.window(f, 2, 35, fade_in=4.0, fade_out=4.0) + D.window(f, 138, 155, fade_in=3.0, fade_out=3.0)
        swing = lift_r - lift_l
        l_walk = chest + front * (65 + 80 * swing) + side * 135 + DOWN * 162
        r_walk = chest + front * (65 - 80 * swing) - side * 135 + DOWN * 162

        w_l_list = [(w_walk, l_walk, side + DOWN * 0.7),
                    (w_sign, l_steady, side + DOWN * 0.6),
                    (w_lift, l_present, side + DOWN * 0.35),
                    (w_slam, l_slam, side + DOWN * 0.45),
                    (w_power, l_power, side + DOWN * 0.35)]
        w_r_list = [(w_walk, r_walk, -side + DOWN * 0.7),
                    (w_sign, r_sign, -side + DOWN * 0.55),
                    (w_lift, r_present, -side + DOWN * 0.35),
                    (w_slam, r_slam, -side + DOWN * 0.45),
                    (w_power, r_power, -side + DOWN * 0.35)]
        for upper, hand_b, w_list in ((L_UPPER, L_HAND, w_l_list), (R_UPPER, R_HAND, w_r_list)):
            ws = sum(w for w, _, _ in w_list)
            if ws > 1e-4:
                tgt = sum(w * pt for w, pt, _ in w_list) / ws
                pole = sum(w * pl for w, _, pl in w_list) / ws
                q = p.copy()
                D.safe_reach(q, upper, tgt, pole, ref_pose=idle, max_frac=0.945)
                if hand_b == R_HAND and w_sign > 0.2:
                    q.turn(R_HAND, side, 18.0 * dot_jab * w_sign)
                if w_slam > 0.2:
                    q.turn(hand_b, side, 26.0 * w_slam)
                p = K.blend(p, q, min(1.0, ws))

        # Shockwave kickback recoil right after the violent cheque-slam (`f=95..103`)!
        if 95.0 < f < 103.5:
            D.recoil_knockback(p, f, 95.0, 8.5, front, side, back_deg=18.0, twist_deg=10.0, arm_flail=20.0)

        look_target = (h + front * 560
                       + UP * (-220.0 * w_sign + 440.0 * w_lift - 260.0 * w_slam + 240.0 * w_power - 160.0 * (max(0.0, nod1) + max(0.0, nod2)))
                       + side * (180.0 * (max(0.0, nod1) - max(0.0, nod2)) + 100.0 * lift_sway + 80.0 * math.cos((f - 42) * math.tau / 14.0) * w_sign))
        _susan_look(p, look_target, 0.74, ref=idle)

        end_w = D.ramp(f, 0, 3.0) * (1.0 - D.ramp(f, n - 3.5, n - 1))
        if end_w < 1.0:
            p0 = _stand_base(idle, idle.root[0], -494.0, idle.root[2])
            _pin_feet(p0, l_ank0, r_ank0, front0, side0, idle, max_frac=0.982)
            p = K.blend(p0, p, end_w)
        raw_poses.append(p)
        tremor_env.append(max(0.6 * w_slam, 1.0 * w_power))

    def _foundation_tremor(p: K.Pose, f: int) -> None:
        amp = tremor_env[f]
        if amp > 1e-4:
            fr, sd = body_axes(p)
            D.rage_tremor(p, f, fr, sd, amp=amp, torso_deg=3.8, arm_deg=6.6, head_deg=1.6, seed=11)

    clip, _ = _finalize_clip(
        raw_poses, weapon=STASH, ref=idle, overlap_scale=0.88, spring=0.10,
        post_fn=_foundation_tremor,
        about="the foundation: regal grounded walk & cheque signing -> skyward presentation -> abrupt violent "
              "two-handed cheque-slam & unhinged power-pose tremor (`deadpan_whip` + `rage_tremor`) -> regal exit",
    )
    return clip


def foundation(rig: K.Rig) -> Path:
    import json
    import snap_comedy as SC
    import susan_cheque
    import susan_props as SP
    clip = foundation_clip(rig)
    old = next(m for o, _, m in K.effect_meshes("GOSPEL") if o == 0x23AE4)
    hole, scratch, code, _ = SP.effect_props(SP.GOSPEL, cheque_track(), [susan_cheque.cheque_bytes()])
    path = K.write(OUT / "the-foundation.json", "aeris", "4-1", "GOSPEL", clips={0: clip},
                   meshes={0x23AE4: SC.hide_gospel_angel(old)},
                   about="The Foundation: FF7's heavenly light, and a giant novelty cheque from The Susan Ross "
                         "Foundation floats down over the party")
    data = json.loads(path.read_text())
    data["scratch"] = scratch
    data["code"] = code
    path.write_text(json.dumps(data, separators=(",", ":")).replace("],[", "],\n[") + "\n")
    return path


# -- 1-1 Finger Sandwiches (Healing Wind: IYASHI) -------------------------------------------------------------------
# T408. Her parents' stiff party: she passes round a silver tray of tiny crustless finger sandwiches. IYASHI's band
# near her hands (mesh 0x7D5C, the card T344 made an envelope) is the tray, held flat out; its sparkles, which fly to
# each ally and circle them (the heal), are tiny sandwiches. She offers the tray, takes one herself between finger
# and thumb, squints at how tiny it is, pops it in, and dabs her mouth. FF7's mechanics: the party's HP restored.
BREAD, CUCUMBER, SALMON, CRUMB, TRAY, TRAY_RIM, DOILY = (250, 246, 228), (110, 180, 80), (240, 150, 130), \
    (220, 200, 150), (200, 204, 214), (140, 146, 160), (255, 255, 255)


def sandwich_sheet(path: Path) -> Path:
    """IYASHI's 384 x 128 sparkle sheet: each cell a crustless triangle sandwich seen from the side (two slices of
    white bread, a cucumber or salmon layer). Palette: 1 bread, 2 cucumber, 3 salmon, 4 crumb edge."""
    from PIL import Image, ImageDraw
    im = Image.new("P", (384, 128), 0)
    pal = [0, 0, 0, *BREAD, *CUCUMBER, *SALMON, *CRUMB] + [150, 140, 120] * 11
    im.putpalette(pal + [0] * (768 - len(pal)))
    d = ImageDraw.Draw(im)
    for k, (x, y, s) in enumerate(IYASHI_CELLS):
        m = s * 0.12
        tri = [(x + m, y + s - m), (x + s - m, y + s - m), (x + s / 2, y + m * 1.6)]
        d.polygon(tri, fill=4)
        inset = max(1, s // 16)
        d.polygon([(tri[0][0] + inset, tri[0][1] - inset), (tri[1][0] - inset, tri[1][1] - inset),
                   (tri[2][0], tri[2][1] + inset * 1.5)], fill=1)
        yy = y + s * 0.62
        half = (yy - (y + m * 1.6)) / (s - m - m * 1.6) * (s / 2 - m)
        d.rectangle((x + s / 2 - half - inset, yy - max(1, s // 14), x + s / 2 + half + inset, yy + max(1, s // 14)),
                    fill=2 if k % 2 == 0 else 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def tray_card(old):
    """The tray in her hands (the band's card, facing the camera like T344's envelope): a silver tray seen from a
    little above (an oval of quads with a darker rim), a doily, and six tiny crustless sandwiches."""
    shapes = []
    rx, ry = 340, 120

    def oval(col, rx_, ry_, cy=0.0):
        pts = [(rx_ * math.cos(a), cy + ry_ * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
        out = []
        for k in range(0, 8, 2):
            out.append((col, [(0, cy), pts[k], pts[k + 1], pts[(k + 2) % 8]]))
        return out
    shapes += oval(TRAY_RIM, rx, ry, -10)
    shapes += oval(TRAY, rx - 30, ry - 18, -10)
    for k, x in enumerate((-190, -95, 0, 95, 190)):
        y = 10 + (12 if k % 2 else 0)
        shapes.append((BREAD, [(x - 34, y), (x + 34, y), (x, y + 46)]))
        shapes.append((CUCUMBER if k % 2 == 0 else SALMON, [(x - 22, y + 14), (x + 22, y + 14), (x + 18, y + 20),
                                                            (x - 18, y + 20)]))
    return K.card_mesh(shapes, old)


def sandwich_clip(rig: K.Rig) -> K.Clip:
    """1-1 Finger Sandwiches (IYASHI c0, 70f): uncanny Stepford-polite calm tray presentation -> ABRUPT aggressive
    force-feeding lunge thrust (`deadpan_whip` + `punch_impact_pulse`) + rigid passive-aggressive 15 Hz tremor
    (`rage_tremor`) -> chilling instant snap back to dainty hostess bite & napkin dab!"""
    ff7, _ = rig.ff7("IYASHI", 0)
    n = len(ff7)
    idle = rig.pose()
    front0, side0 = body_axes(idle)
    l_ank0, r_ank0 = idle.tip(L_SHIN).copy(), idle.tip(R_SHIN).copy()

    # Step neatly back ~75 units (matching IYASHI's camera mark) with lifted feet, then cleanly home
    mark = np.array([0.0, 0.0, 75.0])
    l_way = [(-1, -1, l_ank0), (3, 9, l_ank0 + mark * 0.45), (62, 68, l_ank0)]
    r_way = [(-1, -1, r_ank0), (1, 7, r_ank0 + mark * 1.15), (60, 67, r_ank0)]

    raw_poses: list[K.Pose] = []
    tremor_env: list[float] = []
    for f in range(n):
        l_ank, lift_l = _step_clean(l_way, f, lift=64.0)
        r_ank, lift_r = _step_clean(r_way, f, lift=64.0)
        mid_off = 0.5 * ((l_ank - l_ank0) + (r_ank - r_ank0))

        # Act 1 (f=4..24): Uncanny Stepford-polite curtsy & eerily calm tray poise
        curtsy = D.antic_pulse(f, 5, 10, 15, 22, antic=0.9, over=-0.35)
        w_calm = D.window(f, 12, 26, fade_in=4.0, fade_out=2.0)
        # Act 2 (f=24.5..43): ABRUPT 2.5-frame aggressive force-feeding lunge + second shove!
        t_shove = D.deadpan_whip(f, 24.5, 27.0, 32.5, hold_amp=0.05, over=1.30, end=1.0) * (1.0 - D.ramp(f, 41, 45))
        shove2 = D.punch_impact_pulse(f, 35.5, antic_frames=2.5, snap_frames=1.8, settle_frames=5.5, antic=-0.28, over=1.28)
        w_shove = D.window(f, 25, 43, fade_in=1.8, fade_out=2.8)
        # Act 3 (f=43..64): Chilling instant snap back to dainty hostess poise, tiny sandwich bite & dab!
        w_tray = D.window(f, 4, 65, fade_in=5.0, fade_out=5.0)
        t_pluck = D.antic_action(f, 43, 45.5, 49.5, 53, antic=-0.18, over=1.12, end=1.0) * (1.0 - D.ramp(f, 60, 64))
        w_squint = D.window(f, 48, 53, fade_in=2.0, fade_out=1.8)
        eat_pop = D.antic_pulse(f, 52.5, 54, 56, 59, antic=-0.22, over=1.14)
        dab = D.antic_pulse(f, 57.5, 58.5, 60, 62.5, antic=-0.15, over=1.0)

        shove_k = max(0.0, t_shove)
        calm_sway = math.sin((f - 14.0) * math.tau / 16.0) * w_calm
        root_y = (-495.0
                  + 36.0 * max(0.0, curtsy) - 10.0 * max(0.0, -curtsy)
                  - 6.0 * w_calm
                  + 42.0 * shove_k + 14.0 * max(0.0, shove2)
                  + 14.0 * w_squint
                  - 10.0 * max(0.0, eat_pop))
        sway = (12.0 * (lift_r - lift_l) + 10.0 * calm_sway + 18.0 * max(0.0, shove2) - 14.0 * w_squint)
        fwd = (10.0 * max(0.0, curtsy)
               + 52.0 * shove_k + 22.0 * max(0.0, shove2)
               - 18.0 * w_squint)
        root_pos = np.array([idle.root[0] + mid_off[0], root_y, idle.root[2] + mid_off[2]]) + side0 * sway + front0 * fwd

        p = _stand_base(idle, root_pos[0], root_pos[1], root_pos[2])
        front, side = body_axes(p)

        pitch = (10.0 * max(0.0, curtsy)
                 - 7.0 * w_calm
                 + 24.0 * shove_k + 10.0 * max(0.0, shove2)
                 - 9.0 * w_squint - 6.0 * max(0.0, eat_pop))
        twist = (8.0 * calm_sway + 16.0 * shove_k + 12.0 * shove2 - 10.0 * w_squint)
        lean = (-4.0 * calm_sway - 9.0 * shove_k + 8.0 * w_squint + 6.0 * max(0.0, dab))
        shrug = 16.0 * w_shove + 7.0 * w_squint + 6.0 * max(0.0, eat_pop)
        _susan_torso(p, front, side, pitch=pitch, twist=twist, lean=lean, shrug_l=shrug, shrug_r=shrug)
        D.moving_hold(p, f, front, side, amp=0.80 * w_tray * (1.0 - w_shove), period=24.0,
                      spine_deg=2.6, sway_deg=2.2, head_deg=1.6, head=False)

        _pin_feet(p, l_ank, r_ank, front0, side0, idle, lift_l=lift_l, lift_r=lift_r, max_frac=0.982)

        h = p.joint(HEAD)
        # Calm Stepford tray -> VIOLENTLY shoved forward into their faces -> poised dainty bite!
        tray_calm = h + front * 158 + side * (16 * calm_sway) + DOWN * 198
        tray_shove = h + front * (222 + 26 * max(0.0, shove2)) + side * (22 + 30 * shove2) + DOWN * (142 - 18 * max(0.0, shove2))
        if w_shove > 1e-4:
            u = min(max(t_shove, 0.0), 1.0)
            tray = D.arc_lerp(tray_calm, tray_shove, u, front * 28 + UP * 18)
            if t_shove > 1.0:
                tray = tray + front * (28.0 * (t_shove - 1.0)) + UP * (14.0 * (t_shove - 1.0))
        else:
            tray = tray_calm

        l_target = tray + side * 82
        r_tray = tray - side * 82
        r_inspect = h + front * 124 - side * 22 + DOWN * 42
        r_mouth = h + front * 72 - side * 10 + DOWN * 28
        r_dab = h + front * 84 - side * 38 + DOWN * 34
        u_pl = min(max(t_pluck, 0.0), 1.0)
        r_up = D.arc_lerp(r_tray, r_inspect, u_pl, -side * 52 + UP * 34)
        r_up = r_up * (1.0 - max(0.0, eat_pop)) + r_mouth * max(0.0, eat_pop)
        r_up = r_up * (1.0 - max(0.0, dab)) + r_dab * max(0.0, dab)
        r_target = r_tray * (1.0 - u_pl) + r_up * u_pl

        if w_tray > 1e-4:
            q = p.copy()
            D.safe_reach(q, L_UPPER, l_target, side + DOWN * 0.75, ref_pose=idle, max_frac=0.945)
            D.safe_reach(q, R_UPPER, r_target, -side + DOWN * 0.65, ref_pose=idle, max_frac=0.945)
            if u_pl > 0.2:
                q.turn(R_HAND, front, -22.0 * u_pl + 20.0 * max(0.0, dab))
            p = K.blend(p, q, w_tray)

        look_target = (r_inspect + front * 180) if u_pl > 0.4 else (h + front * 560 + side * (90 * calm_sway) + UP * (35 * w_calm - 30 * w_shove))
        _susan_look(p, look_target, 0.76 * w_tray, ref=idle)
        if w_squint > 0.05:
            p.turn(HEAD, side, 7.0 * w_squint)
            p.turn(HEAD, front, -8.0 * w_squint)
        if eat_pop > 0.05:
            p.turn(HEAD, side, -7.0 * eat_pop)

        end_w = D.ramp(f, 0, 3.0) * (1.0 - D.ramp(f, n - 3.5, n - 1))
        if end_w < 1.0:
            p0 = _stand_base(idle, idle.root[0], -495.0, idle.root[2])
            _pin_feet(p0, l_ank0, r_ank0, front0, side0, idle, max_frac=0.982)
            p = K.blend(p0, p, end_w)
        raw_poses.append(p)
        # Rigid passive-aggressive 15 Hz tremor during the aggressive tray force-feed!
        tremor_env.append(w_shove)

    def _sandwich_tremor(p: K.Pose, f: int) -> None:
        amp = tremor_env[f]
        if amp > 1e-4:
            fr, sd = body_axes(p)
            D.rage_tremor(p, f, fr, sd, amp=amp, torso_deg=7.5, arm_deg=11.0, head_deg=2.4, seed=5)

    clip, _ = _finalize_clip(
        raw_poses, weapon=STASH, ref=idle,
        overlap_scale=0.85, spring=0.10,
        post_fn=_sandwich_tremor,
        about="finger sandwiches: uncanny Stepford-polite calm tray -> abrupt aggressive force-feeding thrust "
              "and rigid passive-aggressive tremor -> chilling instant return to dainty bite",
    )
    return clip


IYASHI_TRAY_FLAGS = 0x8340     # the band's render block (0x833C: mesh 0x801B7D5C, flags 8 = semi-transparent)


def finger_sandwiches(rig: K.Rig) -> Path:
    import json
    import susan_props as SP
    sandwich_sheet(OUT / "finger-sandwiches.png")
    old = next(m for o, _, m in K.effect_meshes("IYASHI") if o == 0x7D5C)
    blob = SP.blob_of("IYASHI")
    assert blob[IYASHI_TRAY_FLAGS:IYASHI_TRAY_FLAGS + 4] == bytes.fromhex("08000000")
    path = K.write(OUT / "finger-sandwiches.json", "aeris", "1-1", "IYASHI",
                   clips={0: sandwich_clip(rig)},
                   meshes={0x7D5C: tray_card(old)},
                   about="Finger Sandwiches: a silver tray of tiny crustless sandwiches passed round; tiny "
                         "sandwiches fly to each ally (the heal); she eats one, squinting at how small it is")
    data = json.loads(path.read_text())
    data["code"] = [{"at": hex(IYASHI_TRAY_FLAGS), "old": "08000000", "new": "20000000",
                     "about": "The tray drawn solid and two-sided (FF7's band is semi-transparent: it washed white)"}]
    data["camera"] = sandwich_camera()
    path.write_text(json.dumps(data, separators=(",", ":")).replace("],[", "],\n[") + "\n")
    return path


# -- 2-1 Cold Shoulder (Breath of the Earth: DAICHI) ----------------------------------------------------------------
# T408. The icy Ross family stare: she folds her arms, lifts her chin and turns a shoulder on them, looking back over
# it; DAICHI's ribbon, which swirls round her, is a band of frost, its sparkles snowflakes and ice crystals that
# scatter off the party (the cure). Entry 1 runs on to 30 frames for the held stare (T394: no hang, the cure on FF7's
# clock). Narrowed eyes are not possible here: the eyes are fixed polygons of the battle model, so the stare is sold
# by the chin, the folded arms and the turned shoulder.
ICE, FROST, SNOW, DEEP = (226, 244, 255), (150, 200, 240), (255, 255, 255), (70, 120, 190)


def frost_sheet(path: Path) -> Path:
    """DAICHI's 384 x 128 sheet: snowflakes in the sparkle cells, a frost band on the ribbon strip (x 271-297).
    Palette: 1 ice, 2 frost blue, 3 snow white, 4 deep blue."""
    from PIL import Image, ImageDraw
    im = Image.new("P", (384, 128), 0)
    pal = [0, 0, 0, *ICE, *FROST, *SNOW, *DEEP] + [150, 140, 120] * 11
    im.putpalette(pal + [0] * (768 - len(pal)))
    d = ImageDraw.Draw(im)
    for k, (x, y, w, h) in enumerate(DAICHI_CELLS):
        cx, cy, r = x + w / 2, y + h / 2, min(w, h) * 0.45
        lw = max(1, int(min(w, h) // 12))
        for a in range(6):                                       # a six-armed flake with side branches
            ang = a * math.pi / 3 + (0.3 if k % 2 else 0)
            ex, ey = cx + r * math.cos(ang), cy + r * math.sin(ang)
            d.line((cx, cy, ex, ey), fill=3 if k % 2 == 0 else 1, width=lw)
            if r > 10:
                for t in (0.55,):
                    bx, by = cx + r * t * math.cos(ang), cy + r * t * math.sin(ang)
                    for s in (-1, 1):
                        d.line((bx, by, bx + r * 0.3 * math.cos(ang + s * 0.8), by + r * 0.3 * math.sin(ang + s * 0.8)),
                               fill=2, width=lw)
        d.ellipse((cx - lw, cy - lw, cx + lw, cy + lw), fill=4)
    d.rectangle((271, 0, 297, 127), fill=2)                      # the frost band: ice with white streaks
    for k in range(0, 128, 9):
        d.line((272 + (k * 7) % 22, k, 274 + (k * 7) % 22, k + 6), fill=3, width=2)
        d.line((290 - (k * 5) % 18, k + 3, 288 - (k * 5) % 18, k + 8), fill=1, width=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def cold_clips(rig: K.Rig) -> dict:
    """2-1 Cold Shoulder (DAICHI c0 [23f] + c1 [30f] = 53 continuous frames): TERRIFYING ICY WHIPLASH — rises into
    impossibly stiff polite poise -> ABRUPT 2.5-frame violent -130 deg cold-shoulder whip-turn (`deadpan_whip`) with
    grounded snap-hop pivot & vice-grip folded arms -> over-the-shoulder death glare vibrating with icy trembling
    contempt (`rage_tremor`) -> lifted two-step return home."""
    ff7, _ = rig.ff7("DAICHI", 0)
    n0 = len(ff7)
    idle = rig.pose()
    ff7b, _ = rig.ff7("DAICHI", 1)
    n1 = 30
    total = n0 + n1

    front0, side0 = body_axes(idle)
    idle_rot, _ = idle.world()
    stage_xz = np.array([float(ff7[0].root[0]), float(ff7[0].root[2])])
    l_ank_stage = np.array([ff7[0].tip(L_SHIN)[0], idle.tip(L_SHIN)[1], ff7[0].tip(L_SHIN)[2]], float)
    r_ank_stage = np.array([ff7[0].tip(R_SHIN)[0], idle.tip(R_SHIN)[1], ff7[0].tip(R_SHIN)[2]], float)
    l_rot_stage, r_rot_stage = idle_rot[L_ANKLE].copy(), idle_rot[R_ANKLE].copy()
    end_pose = ff7b[-1]
    l_ank_end = np.array([end_pose.tip(L_SHIN)[0], idle.tip(L_SHIN)[1], end_pose.tip(L_SHIN)[2]], float)
    r_ank_end = np.array([end_pose.tip(R_SHIN)[0], idle.tip(R_SHIN)[1], end_pose.tip(R_SHIN)[2]], float)
    l_rot_end, r_rot_end = idle_rot[L_ANKLE].copy(), idle_rot[R_ANKLE].copy()

    # TERRIFYING -130 DEGREE COLD-SHOULDER WHIP-TURN (nearly full back turned -> chilling over-the-shoulder glare!)
    pivot_deg = -130.0
    pivot_origin = np.array([stage_xz[0], 0.0, stage_xz[1]])
    r_rot_ank = pivot_origin + K.axis_angle(UP, pivot_deg) @ (r_ank_stage - pivot_origin)
    l_rot_ank = pivot_origin + K.axis_angle(UP, pivot_deg) @ (l_ank_stage - pivot_origin)

    # Crisp airborne snap-hop pivot synced cleanly to the -130° whip (`f=8.5..16`, `lift=96`) so both shoes clear
    # floor_band=-25 throughout the entire spin and horizontal arc -> minimal foot skate & zero bone-8 slingshot pop!
    l_way = [(-1, -1, l_ank_stage), (8.2, 15.5, l_rot_ank), (41.0, 47.0, l_ank_end)]
    r_way = [(-1, -1, r_ank_stage), (8.6, 16.0, r_rot_ank), (44.5, 50.8, r_ank_end)]

    raw_poses: list[K.Pose] = []
    tremor_env: list[float] = []
    for f in range(total):
        l_ank, lift_l = _step_clean(l_way, f, lift=96.0)
        r_ank, lift_r = _step_clean(r_way, f, lift=96.0)
        u_l_ret = D.ramp(f, 42.2, 45.8)
        u_r_ret = D.ramp(f, 45.8, 49.5)
        l_base_rot = K.slerp(l_rot_stage, l_rot_end, u_l_ret)
        r_base_rot = K.slerp(r_rot_stage, r_rot_end, u_r_ret)
        # Foot yaws rotate STRICTLY while airborne (`y < -55`) and stay synchronized with `body_yaw`!
        yaw_l = pivot_deg * D.ramp(f, 9.5, 14.2) * (1.0 - u_l_ret)
        yaw_r = pivot_deg * D.ramp(f, 9.9, 14.6) * (1.0 - u_r_ret)

        # Stiff deadpan polite poise up to f=9 -> ABRUPT VIOLENT -130° WHIP-TURN (head stays locked on enemies!)
        t_turn = D.deadpan_whip(f, 9.0, 14.5, 20.0, hold_amp=0.02, over=1.05, end=1.0) * (1.0 - D.ramp(f, 41, 49.5))
        body_yaw = pivot_deg * t_turn

        rise = D.smoothstep(min(1.0, f / 6.0))
        w_poise = D.window(f, 4.5, 10.5, fade_in=2.0, fade_out=1.5)
        t_fold = D.deadpan_whip(f, 9.5, 14.0, 19.0, hold_amp=0.04, over=1.18, end=1.0) * (1.0 - D.ramp(f, 42, 48))
        w_stare = D.window(f, 13.0, 43.5, fade_in=2.5, fade_out=4.0)
        stomp_reb = D.spring_rebound(f - 15.5, freq=0.78, decay=0.25, duration=9.0)
        frost_clamp = D.punch_impact_pulse(f, n0 + 5.0, antic_frames=2.5, snap_frames=2.0, settle_frames=7.0, antic=-0.25, over=1.24)
        haughty_shift = D.antic_pulse(f, n0 + 11, n0 + 14.5, n0 + 19, n0 + 24, antic=-0.35, over=1.0)

        ret_u = D.ramp(f, 41, 51)
        base_xz = stage_xz * (1.0 - ret_u) + np.array([end_pose.root[0], end_pose.root[2]]) * ret_u
        base_y = float(ff7[0].root[1]) * (1.0 - rise) + (-495.0) * rise
        root_y = (base_y
                  - 10.0 * w_poise
                  - 16.0 * (lift_l + lift_r) * 0.6
                  + 32.0 * max(0.0, stomp_reb)
                  + 22.0 * max(0.0, frost_clamp)
                  - 12.0 * max(0.0, haughty_shift) + 16.0 * max(0.0, -haughty_shift))
        sway = (-14.0 * w_stare + 12.0 * haughty_shift)
        root_pos = np.array([base_xz[0], root_y, base_xz[1]]) + side0 * sway

        p = _stand_base(idle, root_pos[0], root_pos[1], root_pos[2], yaw_deg=body_yaw)
        front, side = body_axes(p)

        # Spine+chest counter-twist +64 deg so her head looks dead straight back over her shoulder at -130°
        # while bone 3 (HEAD) stays safely inside < 46.5° anatomy bounds!
        pitch = (14.0 * (1.0 - rise)
                 - 7.0 * w_poise
                 - 9.0 * w_stare
                 - 6.0 * max(0.0, frost_clamp))
        tsk_env = D.window(f, n0 + 11, n0 + 21, fade_in=2.0, fade_out=2.5)
        tsk = math.sin((f - (n0 + 11)) * math.pi / 4.0) * tsk_env
        twist = 64.0 * min(1.0, max(0.0, t_turn)) + 9.0 * tsk
        lean = -7.0 * w_stare - 5.0 * haughty_shift
        shrug = 14.0 * w_stare + 10.0 * max(0.0, frost_clamp)
        _susan_torso(p, front, side, pitch=pitch, twist=twist, lean=lean, shrug_l=shrug, shrug_r=shrug)
        D.moving_hold(p, f, front, side, amp=0.65 * w_stare, period=20.0,
                      spine_deg=2.2, sway_deg=1.8, head_deg=1.4, head=False)

        # Arms whip brutally into vice-grip folded arms right on the 130° whip-turn!
        chest = p.joint(CHEST_BONE)
        if t_fold > 1e-4:
            u = min(max(t_fold, 0.0), 1.0)
            l_out = chest + front * 78 + side * 145 + DOWN * 32
            r_out = chest + front * 78 - side * 145 + DOWN * 32
            squeeze = 18.0 * max(0.0, frost_clamp)
            l_in = chest + front * (96 + 8 * max(0.0, t_fold - 1.0)) - side * (64 + squeeze) + DOWN * 18
            r_in = chest + front * (82 + 8 * max(0.0, t_fold - 1.0)) + side * (70 + squeeze) + UP * 4
            lt = D.arc_lerp(l_out, l_in, u, front * 40 + DOWN * 10)
            rt = D.arc_lerp(r_out, r_in, u, front * 52 + UP * 14)
            q = p.copy()
            D.safe_reach(q, L_UPPER, lt, side + DOWN * 0.45, ref_pose=idle, max_frac=0.945)
            D.safe_reach(q, R_UPPER, rt, -side + DOWN * 0.45, ref_pose=idle, max_frac=0.945)
            q.turn(L_HAND, UP, -26.0 * u)
            q.turn(R_HAND, UP, 26.0 * u)
            p = K.blend(p, q, D.ramp(f, 10.5, 13.0) * (1.0 - D.ramp(f, 43, 48)))

        # Chilling chin-high glare dead straight back over her turned shoulder at the enemies!
        h = p.joint(HEAD)
        chin_up = 185.0 * w_stare + 55.0 * max(0.0, frost_clamp)
        look_target = h + front0 * 900.0 + UP * chin_up + side0 * (210.0 * tsk)
        _susan_look(p, look_target, 0.88 * D.ramp(f, 3, 9) * (1.0 - D.ramp(f, 46, 51)), ref=idle)

        if f < 4:
            u0 = D.smoothstep(f / 4.0)
            src = _unlock_limbs(_quiet_unused(ff7[0].copy(), idle), idle)
            for b in range(1, 19):
                p.local[b] = K.slerp(src.local[b], p.local[b], u0)
        elif f > total - 4:
            u1 = D.smoothstep((f - (total - 4)) / 3.0)
            dst = _unlock_limbs(_quiet_unused(end_pose.copy(), idle), idle)
            for b in range(1, 19):
                p.local[b] = K.slerp(p.local[b], dst.local[b], u1)

        _pin_feet(p, l_ank, r_ank, front0, side0, idle, yaw_l=yaw_l, yaw_r=yaw_r,
                  lift_l=lift_l, lift_r=lift_r, max_frac=0.982,
                  l_ank_rot=l_base_rot, r_ank_rot=r_base_rot)
        raw_poses.append(p)
        # Icy trembling contempt (`rage_tremor`) throughout the held -130° glare!
        tremor_env.append(D.window(f, 15.0, 42.0, fade_in=2.0, fade_out=3.0))

    # Skip legs + spine/chest in overlap so the -130° whip-turn keeps her feet crisp & airborne (no drag skate)
    # and her head dead-locked staring back over her shoulder (no bone-8 slingshot pop), while arms/wrists whip!
    cold_skip = LEG_BONES + (19, 27, SPINE, CHEST_BONE)
    delays = D.default_overlap_delays("EARITH", scale=0.65, exclude_bones=cold_skip)
    all_poses = D.apply_overlap(raw_poses, delays, spring=0.09, skip=cold_skip, fade_ends=2.5)
    for f, p in enumerate(all_poses):
        amp = tremor_env[f]
        if amp > 1e-4:
            fr, sd = body_axes(p)
            D.rage_tremor(p, f, fr, sd, amp=amp, torso_deg=4.8, arm_deg=8.0, head_deg=1.8, seed=13)
        _quiet_unused(p, idle)
        _unlock_limbs(p, idle)
    all_poses = D.guard_poses(all_poses, head_bones=[(HEAD, 46.5, 7.4)], limb_speed=24.0, ref_pose=idle)
    for p in all_poses:
        _unlock_limbs(p, idle)

    poses0, poses1 = all_poses[:n0], all_poses[n0:]

    c0 = D.clip_from_poses(poses0, weapon=STASH,
                           about="cold shoulder: stiff polite poise -> abrupt 2.5-frame violent -130deg "
                                 "cold-shoulder whip-turn and vice-grip folded arms")
    c1 = D.clip_from_poses(poses1, weapon=STASH,
                           about="cold shoulder: terrifying -130deg over-the-shoulder glare vibrating with "
                                 "icy trembling contempt (`rage_tremor`) and stepped return")
    return {0: c0, 1: c1}


def cold_shoulder(rig: K.Rig) -> Path:
    frost_sheet(OUT / "cold-shoulder.png")
    return K.write(OUT / "cold-shoulder.json", "aeris", "2-1", "DAICHI", clips=cold_clips(rig),
                   about="Cold Shoulder: the icy Ross stare, arms folded, a shoulder turned; frost swirls round her and "
                         "snowflakes scatter off the party (the cure)")


# -- cameras (T412) -------------------------------------------------------------------------------------------------
def _camdat_scripts(cam: int, table: int):
    """(file, script bytes) of camera `cam`'s script `table`, variant 0, in every CAMDAT on the base disc."""
    from fs7 import config, lzss, snapcode
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        for name in snapcode.camera_files(d):
            data = lzss.decompress(d.read(name))
            at = snapcode.script_at(data, table, cam, 0)
            yield name, data[at:at + 512]
    finally:
        d.close()


# Healing Wind's camera 0x5A swings from the close front shot round behind her (ten 5-6 frame E4 moves, her own
# frame) while she holds the band, so the tray and its sandwiches were seen from the back. T412: the same ten
# moves (same lengths and timings) stay in front of her, drifting out to her right and up a little: her face, the
# tray and the sandwiches seen from the front during the offer. The last far move (the wide shot) is FF7's.
SANDWICH_ARC = [(-90, 70, -820), (-180, 95, -850), (-260, 120, -885), (-340, 140, -920), (-410, 160, -955),
                (-470, 180, -990), (-520, 200, -1025), (-560, 220, -1060), (-585, 235, -1090), (-600, 250, -1120)]


def sandwich_camera() -> list[dict]:
    import re
    import struct
    out = []
    for name, s in _camdat_scripts(0x5A, 0):
        moves = [m for m in re.finditer(rb"\xe4\x0a(.{6})(.)\xf5\2\xf4", s, re.S)]
        circle = moves[1:11]                         # after the close-up move, before the far one
        assert [m.group(2)[0] for m in circle] == [5] * 8 + [6] * 2, name
        flip = -1 if struct.unpack("<3h", circle[0].group(1))[2] > 0 else 1     # CAMDAT1 mirrors z
        a, b = circle[0].start(), circle[-1].end()
        new = bytearray(s[a:b])
        for m, (x, y, z) in zip(circle, SANDWICH_ARC):
            o = m.start() - a + 2
            new[o:o + 6] = struct.pack("<3h", x, y, z * flip)
        out.append({"file": name, "id": 0x5A, "script": 0, "offset": a, "old": s[a:b].hex(), "new": bytes(new).hex()})
    return out


# Planet Protector's camera 0x60 rises over 110 frames (E5) to a high wide shot over her, so the knock and the wave
# were specks. T412: it stops at BUBBLE_CAM_SHARE of that rise: the bubble's rim and front panels fill the frame and
# she is big enough to read inside it.
BUBBLE_CAM_SHARE = 0.5


def bubble_camera() -> list[dict]:
    import re
    import struct
    out = []
    for name, s in _camdat_scripts(0x60, 0):
        m = re.search(rb"\xe5\x00(.{6})\x6e\xf5\x6e\xf4", s, re.S)
        assert m, name
        x, y, z = struct.unpack("<3h", m.group(1))
        new = struct.pack("<3h", *(int(round(v * BUBBLE_CAM_SHARE)) for v in (x, y, z)))
        out.append({"file": name, "id": 0x60, "script": 0, "offset": m.start(1), "old": m.group(1).hex(),
                    "new": new.hex()})
    return out


def licked_shut_clip(rig: K.Rig) -> K.Clip:
    """1-2 Licked Shut (JAKI c0, 30f): MAXIMUM DARK COMEDY — eerie calm methodical deadpan envelope lick -> ABRUPT
    VIOLENT FRENZY (`deadpan_whip` -> rapid frantic lick-lick-LICK) -> toxic glue gag-shudder (`rage_tremor`) ->
    violent envelope-slam (`punch_impact_pulse`) + `recoil_knockback`! Grounded feet & stashed staff."""
    ff7, _ = rig.ff7("JAKI", 0)
    n = len(ff7)
    idle = rig.pose()
    front0, side0 = body_axes(idle)
    l_ank0, r_ank0 = idle.tip(L_SHIN).copy(), idle.tip(R_SHIN).copy()

    raw_poses: list[K.Pose] = []
    tremor_env: list[float] = []
    for f in range(n):
        # Act 1 (f=0..8): Eerie calm methodical deadpan envelope lift & slow polite first lick
        w_calm = D.window(f, 0, 9.5, fade_in=3.0, fade_out=1.5)
        # Act 2 (f=8..16): ABRUPT VIOLENT LICK-LICK-LICK FRENZY via `deadpan_whip`!
        t_frenzy = D.deadpan_whip(f, 8.0, 10.6, 14.5, hold_amp=0.06, over=1.22, end=1.0) * (1.0 - D.ramp(f, 15, 17.5))
        w_frenzy = D.window(f, 8.2, 16.5, fade_in=1.5, fade_out=1.8)
        lick_osc = math.sin((f - 8.5) * math.pi / 2.4) * w_frenzy      # rapid manic lick-lick-LICK!
        # Act 3 (f=15..22): Toxic glue sticks -> startled gag-shudder (`rage_tremor`)!
        w_gag = D.window(f, 15.0, 22.5, fade_in=1.8, fade_out=2.0)
        # Act 4 (f=21..26): VIOLENT ENVELOPE-SLAM -> immediately whips into `recoil_knockback` (`f=23.5..29`)!
        slam = D.punch_impact_pulse(f, 23.0, antic_frames=2.5, snap_frames=2.2, settle_frames=4.5, antic=-0.28, over=1.22)
        w_slam = D.window(f, 20.5, 26.5, fade_in=1.5, fade_out=2.5)

        frenzy_k = max(0.0, t_frenzy)
        slam_k = max(0.0, slam)

        root_y = (-494.0
                  + 10.0 * w_calm
                  + 32.0 * frenzy_k + 8.0 * abs(lick_osc)
                  + 48.0 * w_gag
                  + 24.0 * slam_k)
        fwd = (-6.0 * w_calm
               + 44.0 * frenzy_k
               - 34.0 * w_gag
               + 46.0 * slam_k)
        sway = (18.0 * lick_osc + 10.0 * math.sin((f - 15.0) * math.pi / 2.6) * w_gag)
        root_pos = np.array([idle.root[0], root_y, idle.root[2]]) + front0 * fwd + side0 * sway

        p = _stand_base(idle, root_pos[0], root_pos[1], root_pos[2])
        front, side = body_axes(p)

        pitch = (-5.0 * w_calm
                 + 24.0 * frenzy_k
                 - 16.0 * w_gag
                 + 24.0 * slam_k)
        twist = (16.0 * lick_osc + 10.0 * math.sin((f - 15.0) * math.pi / 2.6) * w_gag)
        lean = (-9.0 * lick_osc + 7.0 * math.cos((f - 15.0) * math.pi / 2.6) * w_gag)
        shrug_l = 16.0 * frenzy_k + 22.0 * w_gag + 12.0 * slam_k
        shrug_r = 16.0 * frenzy_k + 22.0 * w_gag + 12.0 * slam_k
        _susan_torso(p, front, side, pitch=pitch, twist=twist, lean=lean, shrug_l=shrug_l, shrug_r=shrug_r)

        _pin_feet(p, l_ank0, r_ank0, front0, side0, idle, max_frac=0.982)

        h = p.joint(HEAD)
        # Calm methodical lift -> manic rapid face-swipe lick -> gagging tug -> brutal forward envelope slam!
        l_calm = h + front * 115 + side * 102 + DOWN * 72
        r_calm = h + front * 115 - side * 102 + DOWN * 72

        env_x = 82.0 * lick_osc
        l_frz = h + front * 82 + side * (108 + env_x) + DOWN * 38
        r_frz = h + front * 82 - side * (108 - env_x) + DOWN * 38

        l_gag = h + front * 145 + side * 165 + DOWN * 58
        r_gag = h + front * 145 - side * 165 + DOWN * 58

        l_slam = h + front * (205 + 24 * slam_k) + side * 150 + DOWN * (115 + 35 * slam_k)
        r_slam = h + front * (205 + 24 * slam_k) - side * 150 + DOWN * (115 + 35 * slam_k)

        w_list_l = [(w_calm, l_calm), (w_frenzy, l_frz), (w_gag, l_gag), (w_slam, l_slam)]
        w_list_r = [(w_calm, r_calm), (w_frenzy, r_frz), (w_gag, r_gag), (w_slam, r_slam)]
        ws = sum(w for w, _ in w_list_l)
        if ws > 1e-4:
            lt = sum(w * pt for w, pt in w_list_l) / ws
            rt = sum(w * pt for w, pt in w_list_r) / ws
            q = p.copy()
            D.safe_reach(q, L_UPPER, lt, side + DOWN * 0.45 - front * 0.2, ref_pose=idle, max_frac=0.945)
            D.safe_reach(q, R_UPPER, rt, -side + DOWN * 0.45 - front * 0.2, ref_pose=idle, max_frac=0.945)
            if slam_k > 0.2:
                q.turn(L_HAND, side, 26.0 * slam_k)
                q.turn(R_HAND, side, 26.0 * slam_k)
            p = K.blend(p, q, min(1.0, ws))

        # Violent slapstick `recoil_knockback` right after the envelope-slam (`f=23.2..29`)!
        if 23.2 < f < 29.0:
            D.recoil_knockback(p, f, 23.2, 6.2, front, side, back_deg=18.0, twist_deg=12.0, arm_flail=18.0)

        look_target = (h + front * 500
                       + UP * (-80.0 * w_frenzy + 150.0 * w_gag - 120.0 * slam_k)
                       + side * (170.0 * lick_osc))
        _susan_look(p, look_target, 0.72 * D.window(f, 0, n - 1, 2.5, 3.0), ref=idle)

        end_w = D.ramp(f, 0, 2.5) * (1.0 - D.ramp(f, n - 3.5, n - 1))
        if end_w < 1.0:
            p0 = _stand_base(idle, idle.root[0], -494.0, idle.root[2])
            _pin_feet(p0, l_ank0, r_ank0, front0, side0, idle, max_frac=0.982)
            p = K.blend(p0, p, end_w)
        raw_poses.append(p)
        # Toxic glue gag-shudder 15 Hz tremor (`f=15..22`) — calibrated to stay strictly below JAKI's pop limit!
        tremor_env.append(w_gag)

    def _lick_tremor(p: K.Pose, f: int) -> None:
        amp = tremor_env[f]
        if amp > 1e-4:
            fr, sd = body_axes(p)
            D.rage_tremor(p, f, fr, sd, amp=amp, torso_deg=2.8, arm_deg=5.8, head_deg=1.5, seed=19)

    clip, _ = _finalize_clip(
        raw_poses, weapon=STASH, ref=idle,
        overlap_scale=0.75, spring=0.09,
        post_fn=_lick_tremor,
        about="licked shut: eerie calm deadpan lick -> abrupt violent lick-lick-LICK frenzy -> toxic glue "
              "gag-shudder (`rage_tremor`) -> violent envelope-slam and knockback recoil",
    )
    return clip


def wedding_cake_clip(rig: K.Rig) -> K.Clip:
    """3-2 Wedding Cake (BEAT c0, 100f): prim aristocratic bride poise -> ABRUPT MANIC SAWING & CAKE-SHOVING
    FRENZY (`deadpan_whip` + `cursed_spasm` + violent downward hacks) -> catastrophic break-through `recoil_knockback`
    -> manic cake-rise V-flourish (`rage_tremor`) -> feral frosting-shoveling frenzy -> instant prim bridal exit!"""
    ff7, _ = rig.ff7("BEAT", 0)
    n = len(ff7)
    idle = rig.pose()
    front0, side0 = body_axes(idle)
    l_ank0, r_ank0 = idle.tip(L_SHIN).copy(), idle.tip(R_SHIN).copy()

    l_brace = l_ank0 + side0 * 48.0 - front0 * 18.0
    r_brace = r_ank0 - side0 * 32.0 + front0 * 32.0
    l_way = [(-1, -1, l_ank0), (2, 7, l_brace), (91, 97, l_ank0)]
    r_way = [(-1, -1, r_ank0), (3, 8, r_brace), (92, 98, r_ank0)]

    raw_poses: list[K.Pose] = []
    tremor_env: list[float] = []
    for f in range(n):
        l_ank, lift_l = _step_clean(l_way, f, lift=64.0)
        r_ank, lift_r = _step_clean(r_way, f, lift=64.0)
        mid_off = 0.5 * ((l_ank - l_ank0) + (r_ank - r_ank0))

        # Act 1 (f=4..17): Prim bridal deadpan poise -> ABRUPT MANIC HACKING/SHOVING FRENZY (`f=17..39`)!
        w_prim = D.window(f, 4, 18.5, fade_in=3.5, fade_out=1.8)
        t_manic = D.deadpan_whip(f, 17.0, 19.5, 24.0, hold_amp=0.05, over=1.28, end=1.0) * (1.0 - D.ramp(f, 37, 40))
        w_manic = D.window(f, 17.5, 39.5, fade_in=1.8, fade_out=2.0)
        hack = (D.punch_impact_pulse(f, 22.5, 2.2, 1.8, 4.5, -0.35, 1.30)
                + D.punch_impact_pulse(f, 29.5, 2.2, 1.8, 4.5, -0.35, 1.32)
                + D.punch_impact_pulse(f, 36.5, 2.2, 1.8, 4.0, -0.38, 1.35))
        saw_wave = math.sin((f - 18.0) * math.tau / 5.5) * w_manic

        # Break-through catastrophic `recoil_knockback` at f=38.5..49!
        w_rec = D.window(f, 38.0, 49.0, fade_in=1.5, fade_out=3.0)

        # Act 2 (f=49..66): ABRUPT manic V-flourish presenting the towering 3-tier cake!
        t_flourish = D.deadpan_whip(f, 49.0, 51.8, 57.5, hold_amp=0.0, over=1.24, end=1.0) * (1.0 - D.ramp(f, 63, 67))
        w_flourish = D.window(f, 49.5, 66.5, fade_in=2.0, fade_out=3.5)
        fl_sway = math.sin((f - 52.0) * math.tau / 8.0) * w_flourish

        # Act 3 (f=64..92): Prim dainty scoop (f=64..70) -> ABRUPT FERAL TWO-HANDED FROSTING-SHOVELING (`f=70..87`)!
        w_scoop = D.window(f, 64, 71.5, fade_in=2.5, fade_out=1.8)
        w_gobble = D.window(f, 70.0, 88.5, fade_in=2.0, fade_out=3.0)
        gob_osc = math.sin((f - 70.0) * math.pi / 2.6) * w_gobble
        gob_l = max(0.0, gob_osc)
        gob_r = max(0.0, -gob_osc)

        manic_k = max(0.0, t_manic)
        root_y = (-494.0
                  - 6.0 * w_prim
                  + 36.0 * manic_k + 26.0 * max(0.0, hack)
                  + 18.0 * w_rec
                  - 14.0 * w_flourish + 8.0 * abs(fl_sway)
                  + 22.0 * w_scoop
                  + 24.0 * w_gobble + 12.0 * abs(gob_osc)
                  - 10.0 * (lift_l + lift_r))
        fwd = (-6.0 * w_prim
               + 38.0 * manic_k + 24.0 * max(0.0, hack)
               - 36.0 * w_rec
               - 12.0 * w_flourish
               + 18.0 * w_scoop + 24.0 * w_gobble)
        sway = (16.0 * saw_wave + 16.0 * fl_sway - 12.0 * w_scoop + 18.0 * gob_osc)
        root_pos = np.array([idle.root[0] + mid_off[0], root_y, idle.root[2] + mid_off[2]]) + front0 * fwd + side0 * sway

        p = _stand_base(idle, root_pos[0], root_pos[1], root_pos[2])
        front, side = body_axes(p)

        pitch = (-6.0 * w_prim
                 + 24.0 * manic_k + 16.0 * max(0.0, hack)
                 - 12.0 * w_flourish
                 + 12.0 * w_scoop + 16.0 * w_gobble)
        twist = (20.0 * saw_wave + 14.0 * fl_sway - 12.0 * w_scoop + 18.0 * gob_osc)
        lean = (-10.0 * saw_wave + 9.0 * fl_sway + 10.0 * gob_osc)
        shrug = 18.0 * manic_k + 12.0 * w_flourish + 14.0 * w_gobble
        _susan_torso(p, front, side, pitch=pitch, twist=twist, lean=lean, shrug_l=shrug, shrug_r=shrug)
        D.moving_hold(p, f, front, side, amp=0.65 * max(w_prim, w_flourish), period=22.0,
                      spine_deg=2.2, sway_deg=1.8, head_deg=1.4, head=False)

        _pin_feet(p, l_ank, r_ank, front0, side0, idle, lift_l=lift_l, lift_r=lift_r, max_frac=0.982)

        h = p.joint(HEAD)
        chest = p.joint(CHEST_BONE)

        # Prim bride hands folded neatly at waist
        l_prim = h + front * 135 + side * 42 + DOWN * 205
        r_prim = h + front * 135 - side * 42 + DOWN * 205

        # Manic cake-hacking/shoving frenzy (both hands violently slamming forward & down!)
        saw_ctr = h + front * (162 + 54 * saw_wave + 28 * max(0.0, hack)) + side * (24 * saw_wave) + DOWN * (175 + 52 * max(0.0, hack))
        l_saw = saw_ctr + side * 38 + UP * 18
        r_saw = saw_ctr - side * 32

        # Recoil recovery arms wide
        l_rec = h + front * 105 + side * 190 + DOWN * 55
        r_rec = h + front * 105 - side * 190 + DOWN * 55

        # Manic triumphant cake-rise V-flourish!
        u_fl = min(max(t_flourish, 0.0), 1.0)
        l_fl = D.swing_arc(chest, (chest + front * 115 + side * 65 + DOWN * 95) - chest,
                           (h + front * 105 + side * (192 + 20 * fl_sway) + UP * (126 + 18 * fl_sway)) - chest,
                           u_fl, out_boost=0.20, lift=26.0)
        r_fl = D.swing_arc(chest, (chest + front * 115 - side * 65 + DOWN * 95) - chest,
                           (h + front * 105 - side * (192 - 20 * fl_sway) + UP * (118 - 16 * fl_sway)) - chest,
                           u_fl, out_boost=0.20, lift=24.0)

        # Prim scoop -> FERAL TWO-HANDED FROSTING-SHOVELING straight to her mouth!
        l_scoop = h + front * 160 + side * 118 + DOWN * 192
        r_scoop = h + front * 105 - side * 115 + DOWN * 195
        l_gob = h + front * (155 - 88 * gob_l) + side * (115 - 86 * gob_l) + DOWN * (168 - 134 * gob_l)
        r_gob = h + front * (155 - 88 * gob_r) - side * (115 - 86 * gob_r) + DOWN * (168 - 134 * gob_r)

        l_list = [(w_prim, l_prim, side + DOWN * 0.7),
                  (w_manic, l_saw, side + DOWN * 0.6),
                  (w_rec, l_rec, side + DOWN * 0.4),
                  (w_flourish, l_fl, side + DOWN * 0.4),
                  (w_scoop, l_scoop, side + DOWN * 0.7),
                  (w_gobble, l_gob, side + DOWN * 0.7)]
        r_list = [(w_prim, r_prim, -side + DOWN * 0.7),
                  (w_manic, r_saw, -side + DOWN * 0.6),
                  (w_rec, r_rec, -side + DOWN * 0.4),
                  (w_flourish, r_fl, -side + DOWN * 0.4),
                  (w_scoop, r_scoop, -side + DOWN * 0.65),
                  (w_gobble, r_gob, -side + DOWN * 0.7)]
        for upper, hand_b, w_list in ((L_UPPER, L_HAND, l_list), (R_UPPER, R_HAND, r_list)):
            ws = sum(w for w, _, _ in w_list)
            if ws > 1e-4:
                tgt = sum(w * pt for w, pt, _ in w_list) / ws
                pole = sum(w * pl for w, _, pl in w_list) / ws
                q = p.copy()
                D.safe_reach(q, upper, tgt, pole, ref_pose=idle, max_frac=0.945)
                p = K.blend(p, q, min(1.0, ws))

        # Layer unhinged `D.cursed_spasm` during BOTH manic cake-hacking (`f=19..38`) AND feral gobbling (`f=71..87`)!
        spasm_amp = max(0.70 * w_manic, 0.58 * w_gobble)
        if spasm_amp > 0.05:
            D.cursed_spasm(p, f, front, side, amp=spasm_amp, freq=1.95, head_deg=2.4)

        # Violent catastrophic break-through `D.recoil_knockback` at `f=38..49`!
        if 38.0 < f < 49.0:
            D.recoil_knockback(p, f, 38.0, 11.0, front, side, back_deg=28.0, twist_deg=18.0, arm_flail=30.0)

        look_target = (h + front * 540
                       + UP * (40.0 * w_prim - 240.0 * w_manic + 180.0 * w_rec + 340.0 * w_flourish - 170.0 * w_scoop - 40.0 * w_gobble)
                       + side * (-190.0 * w_flourish + 140.0 * fl_sway + 120.0 * gob_osc))
        _susan_look(p, look_target, 0.74 * D.window(f, 0, n - 1, 3.0, 4.0), ref=idle)

        end_w = D.ramp(f, 0, 3.0) * (1.0 - D.ramp(f, n - 3.5, n - 1))
        if end_w < 1.0:
            p0 = _stand_base(idle, idle.root[0], -494.0, idle.root[2])
            _pin_feet(p0, l_ank0, r_ank0, front0, side0, idle, max_frac=0.982)
            p = K.blend(p0, p, end_w)
        raw_poses.append(p)
        tremor_env.append(0.75 * w_flourish)

    def _cake_tremor(p: K.Pose, f: int) -> None:
        amp = tremor_env[f]
        if amp > 1e-4:
            fr, sd = body_axes(p)
            D.rage_tremor(p, f, fr, sd, amp=amp, torso_deg=6.2, arm_deg=10.5, head_deg=2.1, seed=23)

    clip, _ = _finalize_clip(
        raw_poses, weapon=STASH, ref=idle,
        overlap_scale=0.85, spring=0.10,
        post_fn=_cake_tremor,
        about="wedding cake: prim bridal poise -> abrupt manic cake-hacking frenzy (`deadpan_whip` + `cursed_spasm`) "
              "-> catastrophic break-through recoil -> triumphant flourish tremor -> feral frosting-shoveling frenzy",
    )
    return clip


def comedy() -> list[Path]:
    """Build all seven of Susan's Snap! looks (delegated from snap_comedy.susan)."""
    import json
    import struct
    import snap_comedy as SC
    import susan_cake
    from fs7 import config
    from fs7.disc import Disc

    rig = K.Rig.party("EARITH")
    results = []

    results.append(finger_sandwiches(rig))
    results.append(SC.install(
        "aeris", "susan", "1-2", "licked-shut", "JAKI",
        {0: licked_shut_clip(rig)},
        "Licked Shut: an overenthusiastic lick; glue sticks to her mouth; shake it loose and seal the enemies",
    ))
    results.append(cold_shoulder(rig))
    results.append(the_doll(rig))
    results.append(bubble_boy(rig))

    cake_card = susan_cake.card(next(m for o, _, m in K.effect_meshes("BEAT") if o == 0xB010))
    results.append(SC.install(
        "aeris", "susan", "3-2", "wedding-cake", "BEAT",
        {0: wedding_cake_clip(rig)},
        "Wedding Cake: saw through an immovable slice; a towering three-tier cake; eat frosting while everybody recovers",
        meshes={0xB010: cake_card},
    ))
    results.append(foundation(rig))

    disc = Disc.open(config.base_bin(1))
    try:
        blob = disc.read("MAGIC/BEAT.BIN")
        path = OUT / "wedding-cake.json"
        data = json.loads(path.read_text())
        edits = [(0xD508, struct.pack("<I", 0x20))]
        edits += [(at, struct.pack("<I", 0xA420D50E)) for at in (0xA8, 0xC8, 0x124)]
        data["code"] = [
            {"at": hex(at), "old": blob[at:at + len(new)].hex(), "new": new.hex(),
             "about": "Solid frosting and readable cake tiers"}
            for at, new in edits
        ]
        path.write_text(json.dumps(data, separators=(",", ":")).replace("],[", "],\n[") + "\n")
    finally:
        disc.close()
    return results


if __name__ == "__main__":
    import snap_comedy as SC
    for p in comedy():
        print(p.relative_to(ROOT))
    SC.accent_textures()
