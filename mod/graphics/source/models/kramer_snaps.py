"""Kramer's Snap!s (FF7: Yuffie's limits), choreographed on his own battle model (T340; docs/LIMITS.md "Snaps").

    uv run python mod/graphics/source/models/kramer_snaps.py              # the look files in mod/limits/kramer/
    uv run python mod/graphics/source/models/kramer_snaps.py --sheets DIR # and a preview sheet per clip
    uv run fs7 limits --record kramer 1-1                                 # in the engine, next to FF7's

Mikola, 2026-11-14: the old pitches are "way too polite". "Kramer isn't just 'the guy who likes bagels and cologne'.
He is a walking physical disaster, a mooch, and a delusional schemer who causes catastrophic property damage wherever
he goes." The seven, one per slot (the choice and the parked alternatives: mod/ideas/snaps.toml):

    1-1 Karate Class      (Greased Lightning, JINRAI)  bow to a knee-high dummy, kick it flat; it springs back
    1-2 Cuban Rollers     (Clear Tranquil, MEIKYO)     real cigar, an enormous drag, three coughs; smoke heals
    2-1 Adopt-a-Highway   (Landscaper, GAISEI)         paints luxury lanes; cones, the road comes up in asphalt
    2-2 Make Your Own Pizza (Bloodfest, CHI)           a pizza in every face, cucumbers and all
    3-1 Double Dip        (Gauntlet, GAISHU)           dips, bites, double-dips: his next action happens twice
    3-2 Da Vinci's Sleep  (Doom of the Living, SEIJA)  sleepwalks with a pillow; an unkillable alarm becomes his hat
    4-1 The Kramer        (All Creation, SHINRA)       yanks the curtain cord; his portrait spits at the foes

Kramer's skeleton is Yuffie's (YUFI: 32 bones; kramer_ff7.py dresses it as him), so this file has its own bone names.
What differs from Jerry's (CLOUD):

* he faces the enemies (-z), the waist (bone 1) turned about 25 degrees to his left; the waist's +y is his front and
  the root never turns;
* the arms hang from the waist (7-12 left, 15-19 right: collar, shoulder, upper arm, forearm, hand; 11 and 13-14 are
  Yuffie's leftovers), the chest (2) carries the neck and head (3: his head's mesh; its +y is where the face looks);
* the legs hang from the root (20-25 left, 26-31 right: hip, thigh, shin, ankle, ball, toes); his left is +x.

His weapon (whatever junk he has equipped: a mug, a banana, a plunger ..., kramer_throwables.py) is stashed inside his
jacket for every Snap! (`stash`): none of the seven is about what he happens to be holding, and a banana karate-chop
would be a different joke. The close-ups are FF7's idle's length (10 frames; Kramer's installed idle is 30, which made
every limit 20 frames late before this): model slot 42 the hand rub (Giddyup!), 43 the dojo bow, 37 the nod-off.
"""
from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import snap_disney as D  # noqa: E402
import snap_kit as K  # noqa: E402
from cameo_kit import ROOT, ease  # noqa: E402

OUT = ROOT / "mod" / "limits" / "kramer"

# YUFI's skeleton (Kramer): bone numbers by role
WAIST, CHEST, HEAD = 1, 2, 3
L_COLLAR, L_SHOULDER, L_UPPER, L_FORE, L_HAND = 7, 8, 9, 10, 12
R_COLLAR, R_SHOULDER, R_UPPER, R_FORE, R_HAND = 15, 16, 17, 18, 19
L_HIP, L_THIGH, L_SHIN, L_ANKLE, L_BALL, L_TOE = 20, 21, 22, 23, 24, 25
R_HIP, R_THIGH, R_SHIN, R_ANKLE, R_BALL, R_TOE = 26, 27, 28, 29, 30, 31
UPV = np.array([0.0, -1.0, 0.0])      # up (FF7 is y down)
DOWNV = -UPV
FOE = np.array([0.0, 0.0, -1.0])      # the enemies
TOWARDS = -FOE                        # the party side, and most of FF7's cameras
ANKLE_H = 60                          # the ankle joint above the floor, the foot flat
INTRO_N = 10                          # FF7's idle for YUFI: the close-up plays it once


LIMB_SPEED = 40                       # degrees a 15 fps frame any bone may turn (T390 motion pass: no pops)
BREATH = 1.2                          # degrees of chest sway: a held pose still breathes


def motion_guard(speed: float = LIMB_SPEED):
    """Per-clip continuity guard, before the neck's: every bone (not the root) turns at most `speed` degrees from
    the last frame, eased towards the authored pose, so a key change, an aim flipping its twist or an Euler branch
    never pops in one frame; and the chest breathes, so a hold on camera is never a statue (Mikola, 2026-11-18:
    "make sure they are smooth and consistent with the movement")."""
    previous = None

    def turned(a, b):
        return math.degrees(math.acos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))

    def apply(p, f):
        nonlocal previous
        if previous is not None:
            steps = [turned(previous[b], p.local[b]) for b in range(1, len(p.local))]
            if max(steps) < 1.0:                       # a hold: breathe (only then: the containers are small)
                p.turn(CHEST, np.array([1.0, 0.0, 0.0]), BREATH * math.sin(f * 0.42))
            for b in range(1, len(p.local)):
                want = p.local[b]
                step = turned(previous[b], want)
                if step > speed:
                    p.local[b] = K.slerp(previous[b], want, speed / step)
        previous = [m.copy() for m in p.local]
        return p
    return apply


def acted_clip(keys, frames, guard: bool = True, speed: float = LIMB_SPEED, **kwargs):
    neck = K.natural_neck(HEAD)
    if not guard:
        return K.clip(keys, frames, extra=neck, **kwargs)
    limbs = motion_guard(speed)
    return K.clip(keys, frames, extra=lambda p, f: neck(limbs(p, f) or p, f), **kwargs)


def disney_clip(poses_or_fn, frames: int, overlap: bool = True, overlap_scale: float = 0.8,
                spring: float = 0.08, exclude_overlap: tuple[int, ...] = (),
                speed: float = LIMB_SPEED - 1.5, head_limit: float = 46.5, head_speed: float = 7.5,
                fade_ends: float = 2.5, skip_speed: tuple[int, ...] = (),
                weapon=None, about: str = "") -> K.Clip:
    """Encode an authored Kramer clip with Disney overlapping action (SO(3) successive breaking of joints),
    anatomical neck limits, and per-frame angular speed guards (leaves world-anchored legs untouched)."""
    if callable(poses_or_fn):
        poses = [poses_or_fn(f) for f in range(frames)]
    else:
        poses = [p.copy() for p in poses_or_fn]
    if overlap and len(poses) >= 4:
        delays = D.default_overlap_delays("YUFI", scale=overlap_scale, exclude_bones=exclude_overlap)
        poses = D.apply_overlap(poses, delays, spring=spring, fade_ends=fade_ends)
    poses = D.guard_poses(
        poses,
        head_bones=[(HEAD, head_limit, head_speed)],
        limb_speed=speed,
        skip_speed=skip_speed,
    )
    return D.clip_from_poses(poses, weapon=weapon, about=about)


def kramer_step(pos_a, pos_b, f: float, f_start: float, f_end: float, lift: float = 100.0) -> tuple[np.ndarray, float]:
    """Grounded cartoon footstep from `pos_a` to `pos_b`: locks 100% before `f_start` and after `f_end`,
    peels cleanly off the floor before horizontal travel (`smootherstep`) so toes never drag or skate."""
    pa, pb = np.asarray(pos_a, float), np.asarray(pos_b, float)
    if f <= f_start:
        return pa.copy(), 0.0
    if f >= f_end:
        return pb.copy(), 0.0
    u = (f - f_start) / max(f_end - f_start, 1e-6)
    prog = D.smootherstep(u)
    arc = math.sin(math.pi * u) ** 0.55
    pos = pa * (1.0 - prog) + pb * prog + UPV * (lift * arc)
    return pos, arc


def kramer_step_seq(waypoints, f: float, lift: float = 100.0) -> tuple[np.ndarray, float]:
    """Multi-step world-space track for a single foot using `kramer_step`."""
    cur = np.asarray(waypoints[0][2], float)
    for t0, t1, nxt in waypoints[1:]:
        nxt = np.asarray(nxt, float)
        if f <= t0:
            return cur.copy(), 0.0
        if f < t1:
            return kramer_step(cur, nxt, f, t0, t1, lift=lift)
        cur = nxt
    return cur.copy(), 0.0


def flat(v) -> np.ndarray:
    v = np.asarray(v, float).copy()
    v[1] = 0.0
    return K.unit(v)


def left_of(front) -> np.ndarray:
    """His left, for a figure facing `front` (horizontal): +x when he faces -z."""
    f = flat(front)
    return np.array([-f[2], 0.0, f[0]])


def yawed(front, deg: float) -> np.ndarray:
    """`front` turned `deg` degrees towards his left."""
    f, l = flat(front), left_of(front)
    a = math.radians(deg)
    return K.unit(f * math.cos(a) + l * math.sin(a))


def lerp(a, b, t):
    return np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t


def bump(f: float, at: float, rise: float, fall: float) -> float:
    """0 -> 1 -> 0 around frame `at`."""
    if f <= at - rise or f >= at + fall:
        return 0.0
    if f <= at:
        return ease((f - (at - rise)) / rise)
    return 1.0 - ease((f - at) / fall)


def ramp(f: float, a: float, b: float) -> float:
    """0 before frame a, 1 after b, eased between."""
    if f <= a:
        return 0.0
    if f >= b:
        return 1.0
    return ease((f - a) / (b - a))


def mix(a: K.Pose, b: K.Pose, t: float) -> K.Pose:
    return K.blend(a, b, min(max(t, 0.0), 1.0))


class Kramer:
    """The rig plus his stance, and the verbs his body needs."""

    def __init__(self, name: str = "YUFI"):
        self.rig = K.Rig.party(name)
        self.stance = self.rig.pose()
        rot, org = self.stance.world()
        self.rot0, self.org0 = rot, org
        self.front0 = flat(rot[WAIST][:, 1])               # the waist's +y: the way his body faces (25 deg left)
        self.rig.face_dir = np.array([0.0, 1.0, 0.0])      # the head's +y is where his face looks
        self.arm = abs(self.rig.lengths[R_UPPER]) + abs(self.rig.lengths[R_FORE])
        self.leg_len = abs(self.rig.lengths[L_THIGH]) + abs(self.rig.lengths[L_SHIN])
        self.stance_ankles = {
            "L": self.stance.tip(L_SHIN).copy(),
            "R": self.stance.tip(R_SHIN).copy(),
        }
        self.stance_toes = {
            "L": flat(self.stance.tip(L_TOE) - self.stance.tip(L_SHIN)),
            "R": flat(self.stance.tip(R_TOE) - self.stance.tip(R_SHIN)),
        }

    # -- a whole figure ------------------------------------------------------------------------------
    def torso(self, p: K.Pose, front, bow: float = 0.0, side: float = 0.0, twist: float = 0.0) -> K.Pose:
        """The waist (and the chest, head and both arms it carries) turned to face `front`, bowed `bow` degrees
        forward (negative: leaning back), `side` degrees to his left; the chest twisted `twist` degrees to his left
        over the hips. Works on any pose (the root's own turn in FF7's clips is allowed for)."""
        front = flat(front)
        rot, _ = p.world()
        want = K.between(self.front0, front) @ self.rot0[WAIST]
        p.local[WAIST] = rot[0].T @ want
        for b in (CHEST, HEAD, 4, L_COLLAR, L_SHOULDER, R_COLLAR, R_SHOULDER, 13, 14):
            p.local[b] = self.stance.local[b].copy()
        if bow:
            p.turn(WAIST, np.cross(UPV, front), bow)
        if side:
            p.turn(WAIST, np.cross(UPV, left_of(front)), side)
        if twist:
            p.turn(CHEST, UPV, twist)
        return p

    def facing(self, p: K.Pose) -> np.ndarray:
        rot, _ = p.world()
        return flat(rot[WAIST][:, 1])

    def leg(self, p: K.Pose, side: int, ankle, knee, toe, lift: float = 0.0, max_frac: float = 0.960) -> K.Pose:
        """A leg (side +1 left, -1 right) with its ankle at `ankle`, soft-clamped & twist-clean via `D.safe_reach`,
        the knee pushed towards `knee`, the sole flat along `toe` (or gently dipped when `lift > 0`)."""
        thigh, ank, ball, tip = (L_THIGH, L_ANKLE, L_BALL, L_TOE) if side > 0 else (R_THIGH, R_ANKLE, R_BALL, R_TOE)
        D.safe_reach(p, thigh, ankle, pole=knee, ref_pose=self.stance, max_frac=max_frac)
        for b in (ank, ball, tip):
            p.local[b] = self.stance.local[b].copy()
        toe = K.unit(toe)
        p.aim(ank, K.unit(DOWNV - toe * (0.08 - 0.08 * lift)))
        p.aim(ball, K.unit(toe + DOWNV * (0.10 * lift)))
        p.aim(tip, K.unit(toe + DOWNV * (0.12 * lift)))
        return p

    def anchor(self, p: K.Pose, feet_world: dict[str, tuple[np.ndarray, float]], front,
               splay: float = 10.0, max_frac: float = 0.960, toes: dict[str, np.ndarray] | None = None,
               preserve_stance_feet: bool = False) -> K.Pose:
        """Pin left/right legs to exact world ankle positions `(ankle_pos, lift_w)` with soft-clamped knees
        and grounded flat feet. Pass `toes={"L": dir, "R": dir}` to hold exact foot headings without twisting,
        or `preserve_stance_feet=True` to match `self.stance`'s exact foot orientation at the floor."""
        F = flat(front)
        L = left_of(F)
        for key, side in (("L", 1), ("R", -1)):
            if key not in feet_world:
                continue
            ank, lift_w = feet_world[key]
            tdir = toes[key] if (toes is not None and key in toes) else yawed(F, side * splay)
            kdir = K.unit(flat(tdir) + L * side * 0.18)
            if preserve_stance_feet and lift_w < 1e-3:
                thigh, shin, ankle_b, ball, tip = (
                    (L_THIGH, L_SHIN, L_ANKLE, L_BALL, L_TOE) if side > 0
                    else (R_THIGH, R_SHIN, R_ANKLE, R_BALL, R_TOE)
                )
                D.safe_reach(p, thigh, ank, pole=kdir, ref_pose=self.stance, max_frac=max_frac)
                rot, _ = p.world()
                p.local[ankle_b] = rot[shin].T @ self.rot0[ankle_b]
                p.local[ball] = self.stance.local[ball].copy()
                p.local[tip] = self.stance.local[tip].copy()
            else:
                self.leg(p, side, ank, kdir, tdir, lift=lift_w, max_frac=max_frac)
        return p

    def plant(self, p: K.Pose, front, width: float = 95.0, step: float = 0.0, splay: float = 12.0,
              max_frac: float = 0.960) -> K.Pose:
        """Both feet flat on the floor beside the root (the left `step` ahead), the knees forward."""
        F = flat(front)
        L = left_of(F)
        base = np.array([p.root[0], -ANKLE_H, p.root[2]])
        for side in (1, -1):
            foot = base + L * side * width + F * (step if side > 0 else -step * 0.3)
            self.leg(p, side, foot, F + L * side * 0.22, yawed(F, side * splay), max_frac=max_frac)
        return p

    def stand(self, front=None, height: float = 505.0, at=None, bow: float = 0.0, side: float = 0.0,
              twist: float = 0.0, width: float = 95.0, step: float = 0.0, feet=None, splay: float = 12.0,
              toes=None, preserve_stance_feet: bool = False, leg_max_frac: float = 0.960) -> K.Pose:
        """Standing facing `front`, the root `height` above the floor at `at` (x, z; default the stance's).
        Pass `feet={"L": (pos, lift), "R": (pos, lift)}` to pin feet in world space instead of under the root."""
        front = self.front0 if front is None else flat(front)
        p = self.stance.copy()
        x, z = (self.stance.root[0], self.stance.root[2]) if at is None else at
        p.root = np.array([x, -height, z], float)
        p.local[0] = np.eye(3)
        self.torso(p, front, bow, side, twist)
        if feet is not None:
            self.anchor(p, feet, front, splay=splay, max_frac=leg_max_frac, toes=toes,
                        preserve_stance_feet=preserve_stance_feet)
        else:
            self.plant(p, front, width, step, splay=splay, max_frac=leg_max_frac)
        return p

    def hand(self, p: K.Pose, side: int, wrist, point, pole, max_frac: float = 0.955) -> K.Pose:
        """A hand (side +1 left, -1 right): the wrist at `wrist`, soft-clamped & twist-clean via `D.safe_reach`,
        the elbow towards `pole`, the hand along `point`."""
        upper, hb = (L_UPPER, L_HAND) if side > 0 else (R_UPPER, R_HAND)
        D.safe_reach(p, upper, wrist, pole=pole, ref_pose=self.stance, max_frac=max_frac)
        p.local[hb] = self.stance.local[hb].copy()
        p.aim(hb, K.unit(point))
        return p

    def look(self, p: K.Pose, direction, weight: float = 1.0) -> K.Pose:
        return p.look(p.joint(HEAD) + K.unit(direction) * 1000, weight)

    def nod(self, p: K.Pose, deg: float, front=None) -> K.Pose:
        """The head tipped forward (chin down) `deg` degrees about his own left-right axis."""
        return p.turn(HEAD, np.cross(UPV, self.facing(p) if front is None else flat(front)), deg)

    def tilt(self, p: K.Pose, deg: float) -> K.Pose:
        """The head tipped towards his left shoulder."""
        return p.turn(HEAD, self.facing(p), -deg)

    def chest(self, p: K.Pose) -> np.ndarray:
        """The middle of his chest, in front of the breastbone."""
        return p.joint(HEAD) + DOWNV * 120 + self.facing(p) * 70

    def face(self, p: K.Pose) -> np.ndarray:
        """Just in front of his face."""
        rot, _ = p.world()
        return p.joint(HEAD) + rot[HEAD] @ np.array([0.0, 0.0, -1.0]) * 95 + K.unit(rot[HEAD] @ np.array([0, 1.0, 0])) * 95

    def stash(self):
        """The weapon track: parked cleanly under the floor (y = 24000), out of sight and never clipping his body."""
        return lambda pose, f: K.pointing([0.0, 0.0, 1.0], [0.0, 24000.0, 0.0])


# -- the close-ups (model slots 42, 43, 37; 10 frames each, FF7's idle length) ----------------------------------

def giddyup(kr: Kramer) -> K.Clip:
    """Slot 42: Giddyup! Eager coil into a rubber-limbed Kramer hand rub, hips bouncing over anchored stance feet
    (matching stance toe headings for zero skate!), shoulders scrunched and head cocked."""
    F = kr.front0
    L = left_of(F)
    feet = {"L": (kr.stance_ankles["L"], 0.0), "R": (kr.stance_ankles["R"], 0.0)}
    toes = kr.stance_toes
    st_r = kr.stance.tip(R_FORE)
    st_l = kr.stance.tip(L_FORE)

    def pose(f: int) -> K.Pose:
        if f == 0:
            return kr.stance.copy()
        k = D.ramp(f, 0.0, 3.2, D.ease_in_out)
        rub_w = D.ramp(f, 2.5, 4.0)
        r = math.sin((f - 3.2) * 2.4) * rub_w
        bounce = 14.0 * math.sin((f - 2.5) * 1.3) * rub_w
        sway = 14.0 * math.sin((f - 2.5) * 1.1) * rub_w
        root_xz = (kr.stance.root[0] + L[0] * sway, kr.stance.root[2] + L[2] * sway)
        p = kr.stand(
            F,
            height=520.0 - 44.0 * k + bounce,
            at=root_xz,
            bow=17.0 * k,
            side=-5.0 * k + 4.0 * math.sin((f - 2.5) * 1.1) * rub_w,
            twist=6.0 * math.sin((f - 3.0) * 1.3) * rub_w,
            feet=feet,
            toes=toes,
            preserve_stance_feet=True,
            leg_max_frac=0.978,
        )
        p.turn(L_COLLAR, F, 8.0 * k + 3.0 * r)
        p.turn(R_COLLAR, F, -8.0 * k + 3.0 * r)
        c = kr.chest(p) + F * (95.0 * k) + DOWNV * 12.0
        wr = D.arc_lerp(st_r, c - L * 22.0 + UPV * (28.0 * r), k, -L * 32.0 + UPV * 24.0)
        wl = D.arc_lerp(st_l, c + L * 22.0 - UPV * (28.0 * r), k, L * 32.0 + UPV * 24.0)
        kr.hand(p, -1, wr, UPV * 0.7 + F * 0.4 + L * 0.35, pole=DOWNV - L * 0.85)
        kr.hand(p, 1, wl, UPV * 0.7 + F * 0.4 - L * 0.35, pole=DOWNV + L * 0.85)
        kr.look(p, F + UPV * (0.16 * k), 0.85)
        kr.tilt(p, 11.0 * k + 3.0 * r)
        return p

    return disney_clip(pose, INTRO_N, overlap_scale=0.5, spring=0.06, fade_ends=1.5,
                       weapon=kr.stash(), about="giddyup: eager coil and rubbery hand rub")


def dojo_bow(kr: Kramer) -> K.Clip:
    """Slot 43: the dojo bow. Proud chest-puff anticipation, fist snaps into palm along a smooth curved arc,
    sharp waist bow with counterbalancing hip dip, and crisp cartoon snap-up with anchored stance feet."""
    F = yawed(kr.front0, -14)
    L = left_of(F)
    feet = {"L": (kr.stance_ankles["L"], 0.0), "R": (kr.stance_ankles["R"], 0.0)}
    toes = kr.stance_toes
    st_r = kr.stance.tip(R_FORE)
    st_l = kr.stance.tip(L_FORE)

    def pose(f: int) -> K.Pose:
        if f == 0:
            return kr.stance.copy()
        in_w = D.ramp(f, 0.0, 3.2, D.ease_in_out)
        b_env = D.antic_pulse(f, 0.8, 2.4, 5.6, 9.4, antic=-0.18, over=1.06)
        bow_deg = 40.0 * b_env
        back_shift = -26.0 * max(0.0, b_env)
        root_xz = (kr.stance.root[0] + F[0] * back_shift, kr.stance.root[2] + F[2] * back_shift)
        p = kr.stand(
            F,
            height=520.0 - 32.0 * max(0.0, b_env) + 10.0 * max(0.0, -b_env),
            at=root_xz,
            bow=bow_deg,
            feet=feet,
            toes=toes,
            preserve_stance_feet=True,
            leg_max_frac=0.978,
        )
        c = kr.chest(p) + F * 110.0 + DOWNV * 8.0
        wr = D.arc_lerp(st_r, c - L * 12.0, in_w, -L * 30.0 + UPV * 24.0)
        wl = D.arc_lerp(st_l, c + L * 24.0, in_w, L * 30.0 + UPV * 24.0)
        kr.hand(p, -1, wr, L * 0.65 + UPV * 0.45, pole=DOWNV - L)
        kr.hand(p, 1, wl, -L * 0.3 + UPV * 0.9, pole=DOWNV + L)
        kr.look(p, F + UPV * (0.12 * max(0.0, -b_env)), 0.7 * max(0.25, 1.0 - max(0.0, b_env) * 0.7))
        return p

    return disney_clip(pose, INTRO_N, overlap_scale=0.5, spring=0.06, fade_ends=1.5,
                       weapon=kr.stash(), about="karate class: proud anticipation and sharp dojo bow")


def nod_off(kr: Kramer) -> K.Clip:
    """Slot 37: the Da Vinci nap. Knees buckle and head drops into dead weight on anchored stance feet, then
    springs awake in a lively cushioned cartoon startle."""
    F = kr.front0
    L = left_of(F)
    feet = {"L": (kr.stance_ankles["L"], 0.0), "R": (kr.stance_ankles["R"], 0.0)}
    toes = kr.stance_toes
    st_r = kr.stance.tip(R_FORE)
    st_l = kr.stance.tip(L_FORE)

    def pose(f: int) -> K.Pose:
        if f == 0:
            return kr.stance.copy()
        droop = D.ramp(f, 0.0, 4.5, D.ease_in_out) * (1.0 - D.ramp(f, 5.5, 8.2, D.ease_in_out))
        j = D.ramp(f, 5.8, 8.8, D.ease_out_back)
        jc = max(0.0, min(1.0, j))
        sway = 20.0 * droop - 10.0 * jc
        root_xz = (kr.stance.root[0] + L[0] * sway, kr.stance.root[2] + L[2] * sway)
        p = kr.stand(
            F,
            height=520.0 - 66.0 * droop + 14.0 * j,
            at=root_xz,
            bow=20.0 * droop - 10.0 * jc,
            side=8.0 * droop - 4.0 * jc,
            feet=feet,
            toes=toes,
            preserve_stance_feet=True,
            leg_max_frac=0.978,
        )
        for s, st_w in ((1, st_l), (-1, st_r)):
            sh = p.joint(L_UPPER if s > 0 else R_UPPER)
            limp = sh + DOWNV * (kr.arm * 0.88) + L * s * 34.0 + F * 28.0
            startled = sh + L * s * (kr.arm * 0.56) + F * 95.0 + DOWNV * 18.0
            w = D.arc_lerp(st_w, limp, D.ramp(f, 0.0, 4.0, D.ease_in_out), L * s * 16.0)
            w = D.arc_lerp(w, startled, jc, L * s * 28.0 + F * 25.0)
            kr.hand(p, s, w, K.unit(DOWNV * (1.0 - jc) + (L * s * 0.55 + F * 0.6 + UPV * 0.35) * jc),
                    pole=-F * (1.0 - jc) + (DOWNV + L * s * 0.6) * jc)
        kr.nod(p, 34.0 * droop - 12.0 * jc)
        kr.tilt(p, 14.0 * droop - 5.0 * jc)
        return p

    return disney_clip(pose, INTRO_N, overlap_scale=0.5, spring=0.06, fade_ends=1.5,
                       weapon=kr.stash(), about="da vinci's sleep: heavy nod-off and spring-loaded jolt awake")


# -- 1-1 Karate Class (Greased Lightning: JINRAI) ---------------------------------------------------------------
#
# He takes karate with nine-year-olds, and wins. FF7's four clips (entries 0-3, 15, 17, 15, 22 frames; the script
# moves him between them) keep their root paths: the hop; the dash past the foe (the slash about frame 9 of entry 1);
# the slide and the leap home; the landing. Kramer: the bow and the stance in the hop; a flying side kick through the
# foe, the leg out straight, the arms flung back (KAI-YAH!); a flurry of chops in the slide, flailing on the way home;
# the crane on one leg at home, then the bow. The slash's crescent is white (the gi), mod/limits/kramer.toml.

def karate(kr: Kramer) -> dict[int, K.Clip]:
    clips = {}
    stash = kr.stash()
    F = FOE
    LF = left_of(F)

    def karate_upper(p: K.Pose, facing, guard: float = 1.0, side_on: float = 1.0,
                     bow: float = 0.0, side: float = 0.0, twist: float = 0.0):
        """The karate stance upper body: dramatic side-on knife-hand guard with sweeping arcs and coiled fist."""
        G = yawed(facing, -72 * side_on)
        kr.torso(p, G, bow=bow, side=side, twist=twist)
        Lg = left_of(G)
        sh_r, sh_l = p.joint(R_UPPER), p.joint(L_UPPER)
        # Left knife-hand sweeps out along a wide dramatic martial-arts arc
        l_rest = sh_l + DOWNV * 145 + facing * 60 + Lg * 50
        l_guard = sh_l + facing * (kr.arm * 0.72) + UPV * 75 + Lg * 25
        wl = D.arc_lerp(l_rest, l_guard, guard, Lg * 70 + UPV * 45)
        kr.hand(p, 1, wl, UPV * 0.8 + facing * 0.45, pole=DOWNV + Lg * 0.55)
        # Right fist chambers tightly at his ribs
        r_rest = sh_r + DOWNV * 165 - G * 30
        r_guard = sh_r + DOWNV * 185 - G * 55 + facing * 25
        wr = D.arc_lerp(r_rest, r_guard, guard, -Lg * 55 + DOWNV * 20)
        kr.hand(p, -1, wr, facing + UPV * 0.35, pole=-G + DOWNV * 0.5)
        kr.look(p, facing + DOWNV * 0.04)
        return p

    # entry 0 (15): hop in -> grounded theatrical dojo bow -> crisp grounded step into wide karate guard
    p0, _ = kr.rig.ff7("JINRAI", 0)
    z0_mid = -524.0
    ank_l_bow = np.array([82.0, -ANKLE_H, z0_mid])
    ank_r_bow = np.array([-82.0, -ANKLE_H, z0_mid])
    ank_l_fight = np.array([105.0, -ANKLE_H, z0_mid - 115.0])
    ank_r_fight = np.array([-95.0, -ANKLE_H, z0_mid + 60.0])

    def e0(f: int) -> K.Pose:
        r = p0[f].root
        # Keep each foot's toe yaw fixed while planted, rotating ONLY while lifted in mid-step!
        l_toe = yawed(F, 14.0 - 44.0 * D.ramp(f, 7.2, 10.2))
        r_toe = yawed(F, -14.0 - 36.0 * D.ramp(f, 10.4, 13.0))
        toes0 = {"L": l_toe, "R": r_toe}
        if f == 0:
            p = kr.stand(F, height=495.0, at=(r[0], r[2]), bow=-8.0, feet={
                "L": (np.array([r[0] + 85.0, -175.0, r[2] - 20.0]), 1.0),
                "R": (np.array([r[0] - 85.0, -185.0, r[2] + 30.0]), 1.0),
            }, toes=toes0)
            c = kr.chest(p) + F * 90.0
            kr.hand(p, -1, c - LF * 30.0, LF * 0.6 + UPV * 0.5, pole=DOWNV - LF)
            kr.hand(p, 1, c + LF * 40.0, -LF * 0.3 + UPV * 0.9, pole=DOWNV + LF)
            kr.look(p, F)
            return p
        # Ridiculously solemn deadpan dojo bow (f=1..6) -> ABRUPT deadpan_whip explosion into unhinged karate stance!
        bow_hold = D.ramp(f, 1.0, 3.2, D.ease_out) * (1.0 - D.ramp(f, 6.8, 8.6, D.ease_out))
        whip = D.deadpan_whip(f, 6.8, 9.4, 14.0, hold_amp=0.03, over=1.28, end=1.0)
        sc = max(0.0, min(1.0, whip))
        l_pos, l_lift = kramer_step(ank_l_bow, ank_l_fight, f, 7.0, 10.2, lift=110.0)
        r_pos, r_lift = kramer_step(ank_r_bow, ank_r_fight, f, 9.8, 12.8, lift=110.0)
        land_sq = 28.0 * math.exp(-0.9 * (f - 1)) if f <= 4 else 0.0
        h = 508.0 - land_sq - 44.0 * bow_hold - 72.0 * sc + 14.0 * max(0.0, whip - 1.0)
        rz = z0_mid - 32.0 * sc + 26.0 * bow_hold
        feet = {"L": (l_pos, l_lift), "R": (r_pos, r_lift)}
        p = kr.stand(F, height=h, at=(0.0, rz), bow=46.0 * bow_hold, feet=feet, toes=toes0)
        if f < 7:
            # Eerie solemn stillness during the bow (tiny dignified micro-creep)
            c = kr.chest(p) + F * (102.0 + 3.0 * (f / 6.0))
            kr.hand(p, -1, c - LF * 12.0, LF * 0.65 + UPV * 0.45, pole=DOWNV - LF)
            kr.hand(p, 1, c + LF * 24.0, -LF * 0.3 + UPV * 0.9, pole=DOWNV + LF)
            kr.look(p, F)
            return p
        q_bow = p.copy()
        c = kr.chest(q_bow) + F * 105.0
        kr.hand(q_bow, -1, c - LF * 12.0, LF * 0.65 + UPV * 0.45, pole=DOWNV - LF)
        kr.hand(q_bow, 1, c + LF * 24.0, -LF * 0.3 + UPV * 0.9, pole=DOWNV + LF)
        kr.look(q_bow, F)
        q_fight = p.copy()
        karate_upper(q_fight, F, guard=sc, side_on=sc, bow=12.0 * sc)
        # Unhinged twitchy karate-frenzy spasm as he snaps into fighting stance!
        D.cursed_spasm(q_fight, f, F, LF, amp=0.52 * D.ramp(f, 8.0, 10.5), freq=1.85, head_deg=2.2)
        out_p = mix(q_bow, q_fight, D.ramp(f, 6.8, 9.2, D.ease_out))
        kr.anchor(out_p, feet, F, toes=toes0)
        return out_p

    clips[0] = disney_clip(e0, len(p0), overlap_scale=0.65, spring=0.08, weapon=stash,
                           about="karate class: solemn deadpan bow -> abrupt whip explosion into feral stance")

    # entry 1 (17): coiled tremor -> ABRUPT UNHINGED LIMB-FLAILING KICK EXPLOSION -> recoil stumble landing
    p1, _ = kr.rig.ff7("JINRAI", 1)
    land_xz = (float(p1[14].root[0]), float(p1[14].root[2]))
    land_l = np.array([land_xz[0] + 105.0, -ANKLE_H, land_xz[1] + 75.0])
    land_r = np.array([land_xz[0] - 95.0, -ANKLE_H, land_xz[1] - 70.0])
    toes_fight = {"L": yawed(F, -30.0), "R": yawed(F, -50.0)}
    toes_land = {"L": yawed(TOWARDS, -30.0), "R": yawed(TOWARDS, -55.0)}

    def e1(f: int) -> K.Pose:
        r = p1[f].root
        if f <= 2:
            coil = D.ramp(f, 0.0, 2.0)
            p = kr.stand(yawed(F, -72.0), height=442.0 - 52.0 * coil, at=(r[0], r[2]),
                         bow=14.0 + 14.0 * coil, feet={"L": (ank_l_fight, 0.0), "R": (ank_r_fight, 0.0)},
                         toes=toes_fight)
            karate_upper(p, F, guard=1.0 - 0.3 * coil, side_on=1.0, bow=14.0 + 14.0 * coil)
            D.rage_tremor(p, f, F, LF, amp=0.50 * (0.4 + 0.6 * coil), torso_deg=6.0, arm_deg=7.5, head_deg=1.8)
            kr.anchor(p, {"L": (ank_l_fight, 0.0), "R": (ank_r_fight, 0.0)}, F, toes=toes_fight)
            return p
        # f=3..11: ABRUPT UNHINGED LIMB-FLAILING FLYING KICK EXPLOSION (deadpan_whip + cursed_spasm!)
        if f <= 11:
            whip = D.deadpan_whip(f, 2.2, 4.4, 9.2, hold_amp=0.05, over=1.30, end=1.0)
            k = max(0.0, min(1.25, whip)) * (1.0 - D.ramp(f, 7.6, 10.8, D.ease_in_out))
            prep = D.ramp(f, 6.2, 11.8, D.ease_in_out)
            G = yawed(F, -85.0 + 193.0 * prep)
            Lg = left_of(G)
            p = kr.stance.copy()
            loft = 105.0 * math.sin(math.pi * (f - 2.5) / 9.5)
            p.root = np.array([r[0], min(r[1] - loft, -520.0) * (1.0 - prep) + (-455.0) * prep, r[2]], float)
            p.local[0] = np.eye(3)
            kr.torso(p, G, bow=-26.0 * min(1.0, k), side=-18.0 * min(1.0, k))
            hip_r = p.joint(R_THIGH)
            hip_l = p.joint(L_THIGH)
            kick_r = hip_r + F * (kr.leg_len * (0.45 + 0.50 * min(1.0, k))) + UPV * (85.0 * min(1.0, k) - 110.0 * (1.0 - min(1.0, k)))
            kick_l = hip_l + F * 105.0 + DOWNV * 195.0 + G * 45.0
            rel_r = np.array([land_r[0] - land_xz[0], 285.0, land_r[2] - land_xz[1]])
            rel_l = np.array([land_l[0] - land_xz[0], 285.0, land_l[2] - land_xz[1]])
            foot_r = lerp(kick_r, p.root + rel_r, prep)
            foot_l = lerp(kick_l, p.root + rel_l, prep)
            foot_r[1] = min(foot_r[1], -170.0)
            foot_l[1] = min(foot_l[1], -170.0)
            r_tdir = yawed(F, 125.0 * prep)
            l_tdir = yawed(F, 150.0 * prep)
            kr.leg(p, -1, foot_r, K.unit(UPV * (0.7 * (1.0 - prep)) + r_tdir * (0.4 + 0.6 * prep)),
                   K.unit(UPV * (0.45 * (1.0 - prep)) + r_tdir), lift=1.0, max_frac=0.945)
            kr.leg(p, 1, foot_l, K.unit(UPV * (0.25 * (1.0 - prep)) + l_tdir), l_tdir, lift=1.0, max_frac=0.945)
            # Keep elbows soft-bent (max_frac=0.86) before cursed_spasm so wild arm flailing stays 100% lk=0!
            sh_r, sh_l = p.joint(R_UPPER), p.joint(L_UPPER)
            kr.hand(p, -1, sh_r + F * 125.0 + DOWNV * 110.0, F + DOWNV * 0.5, pole=-F + UPV * 0.35, max_frac=0.86)
            kr.hand(p, 1, sh_l - F * (kr.arm * 0.72) + UPV * 85.0, -F + UPV * 0.3, pole=UPV + Lg * 0.45, max_frac=0.86)
            kr.look(p, yawed(F, 180.0 * prep) + DOWNV * 0.1)
            kr.tilt(p, -11.0 * min(1.0, k))
            # Unhinged limb-flailing kick explosion during mid-air flight!
            spasm_w = D.window(f, 2.8, 10.2, fade_in=1.2, fade_out=2.2)
            D.cursed_spasm(p, f, F, LF, amp=0.90 * spasm_w, freq=1.95, head_deg=2.6)
            return p
        # f=12..16: chaotic recoil stumble landing past the foe, feet firmly anchored!
        touch = D.ramp(f, 11.4, 13.2, D.ease_out)
        sq = D.spring_rebound(f - 12.8, freq=0.75, decay=0.32, duration=4.8)
        h = 450.0 - 52.0 * max(0.0, sq) + 12.0 * (f - 12)
        fl = land_l + UPV * (110.0 * (1.0 - touch))
        fr = land_r + UPV * (110.0 * (1.0 - touch))
        feet = {"L": (fl, 1.0 - touch), "R": (fr, 1.0 - touch)}
        p = kr.stand(TOWARDS, height=h, at=(land_xz[0], land_xz[1]), bow=18.0 * max(0.0, sq), feet=feet, toes=toes_land)
        karate_upper(p, TOWARDS, guard=D.ramp(f, 12.0, 15.0), side_on=1.0, bow=18.0 * max(0.0, sq))
        D.recoil_knockback(p, f, 11.6, 5.2, TOWARDS, left_of(TOWARDS), back_deg=22.0, twist_deg=16.0, arm_flail=18.0)
        kr.anchor(p, feet, TOWARDS, toes=toes_land)
        return p

    clips[1] = disney_clip(e1, len(p1), overlap_scale=0.62, spring=0.09, weapon=stash,
                           about="karate class: coiled tremor, unhinged limb-flailing kick explosion, recoil stumble")

    # entry 2 (15): cocky deadpan-whip champion boast -> WHACK! violent recoil launch home with frantic flail
    p2, _ = kr.rig.ff7("JINRAI", 2)
    home_l = kr.stance_ankles["L"]
    home_r = kr.stance_ankles["R"]

    def e2(f: int) -> K.Pose:
        r = p2[f].root
        if f < 6:
            boast = D.deadpan_whip(f, 0.8, 3.0, 5.8, hold_amp=0.04, over=1.28, end=1.0)
            bc = max(0.0, boast)
            feet = {"L": (land_l, 0.0), "R": (land_r, 0.0)}
            p = kr.stand(TOWARDS, height=455.0 + 60.0 * min(1.15, bc), at=(land_xz[0], land_xz[1] + 25.0 * min(1.0, bc)),
                         bow=-22.0 * min(1.15, bc), feet=feet, toes=toes_land)
            Lg = left_of(TOWARDS)
            for s in (1, -1):
                sh = p.joint(L_UPPER if s > 0 else R_UPPER)
                lo = sh + DOWNV * 100.0 + Lg * s * 80.0 + TOWARDS * 60.0
                hi = sh + UPV * (kr.arm * 0.84) + Lg * s * 115.0 + TOWARDS * 35.0
                w = D.arc_lerp(lo, hi, min(1.0, bc), Lg * s * 65.0 + TOWARDS * 40.0)
                kr.hand(p, s, w, UPV + Lg * s * 0.2, pole=-TOWARDS + Lg * s * 0.5, max_frac=0.90)
            kr.look(p, TOWARDS + UPV * (0.42 * min(1.0, bc)))
            kr.tilt(p, 7.0 * math.sin(f * 1.1) * min(1.0, bc))
            return p
        # f=6..12: WHACK! Dummy springs violently into his backside -> recoil knockback + frantic cursed spasm!
        if f <= 12:
            jig = math.sin((f - 6) * 1.45)
            k = D.ramp(f, 5.8, 7.6, D.ease_out)
            turn = D.ramp(f, 6.0, 13.0, D.ease_in_out)
            prep = D.ramp(f, 9.0, 13.0, D.ease_in_out)
            face_v = yawed(TOWARDS, 154.0 * turn)
            Lfv = left_of(face_v)
            p = kr.stance.copy()
            p.root = np.array([r[0], min(r[1], -530.0) * (1.0 - prep) + (-450.0) * prep, r[2]], float)
            p.local[0] = np.eye(3)
            kr.torso(p, face_v, bow=-22.0 * k * (1.0 - 0.3 * prep),
                     side=10.0 * jig * (1.0 - 0.35 * prep), twist=9.0 * jig * (1.0 - 0.35 * prep))
            t_dir = yawed(TOWARDS, 180.0 * turn)
            for s, h_ank in ((1, home_l), (-1, home_r)):
                hip = p.joint(L_THIGH if s > 0 else R_THIGH)
                kr.hand(p, s, hip - face_v * 112.0 + Lfv * s * 54.0 + UPV * 30.0,
                        -face_v + DOWNV * 0.3, pole=Lfv * s - face_v * 0.5, max_frac=0.88)
                cyc = (f - 6) * 1.05 + (0.0 if s > 0 else math.pi)
                air_ank = hip + DOWNV * (295.0 + 38.0 * math.sin(cyc)) + t_dir * (55.0 * math.cos(cyc)) + Lfv * s * 68.0
                rel_land = np.array([h_ank[0], 280.0, h_ank[2] - 2.0])
                ank = lerp(air_ank, p.root + rel_land, prep)
                ank[1] = min(ank[1], -170.0)
                kr.leg(p, s, ank, t_dir + Lfv * s * 0.2, t_dir, lift=1.0, max_frac=0.945)
            kr.look(p, face_v + UPV * (0.42 * k))
            kr.tilt(p, 10.0 * jig)
            # Violent self-inflicted dummy-payback recoil + frantic midair spasm (kept clean under pop cap!)
            D.recoil_knockback(p, f, 5.8, 6.8, face_v, Lfv, back_deg=20.0, twist_deg=15.0, arm_flail=14.0)
            D.cursed_spasm(p, f, face_v, Lfv, amp=0.52 * k * (1.0 - prep), freq=1.85, head_deg=2.2)
            return p
        touch = D.ramp(f, 11.8, 13.0, D.ease_out)
        sq = 1.0 - 0.35 * (f - 13)
        feet = {
            "L": (home_l + UPV * (90.0 * (1.0 - touch)), 1.0 - touch),
            "R": (home_r + UPV * (90.0 * (1.0 - touch)), 1.0 - touch),
        }
        p = kr.stand(kr.front0, height=435.0 + 25.0 * (f - 13), at=(0.0, 2.0), bow=-15.0 * sq,
                     side=8.0 * sq, feet=feet, toes=kr.stance_toes)
        Lh = left_of(kr.front0)
        for s in (1, -1):
            hip = p.joint(L_THIGH if s > 0 else R_THIGH)
            kr.hand(p, s, hip - kr.front0 * 115.0 + Lh * s * 58.0 + UPV * 30.0, -kr.front0 + DOWNV * 0.3,
                    pole=Lh * s - kr.front0 * 0.5, max_frac=0.90)
        kr.look(p, kr.front0 + UPV * 0.35)
        return p

    clips[2] = disney_clip(e2, len(p2), overlap_scale=0.62, spring=0.09, weapon=stash,
                           about="karate class: cocky boast -> violent dummy-payback recoil launch home")

    # entry 3 (22): home: violent self-inflicted recoil stumble & pain-hop -> ABRUPT deadpan solemn bow -> stance
    p3, _ = kr.rig.ff7("JINRAI", 3)
    Fh = kr.front0
    Lh = left_of(Fh)

    def e3(f: int) -> K.Pose:
        if f <= 5:
            hop_w = 1.0 - D.ramp(f, 3.5, 5.5)
            jig = math.sin(f * 1.9)
            l_foot = home_l + UPV * (145.0 * hop_w) + Fh * (45.0 * hop_w)
            feet = {"L": (l_foot, hop_w), "R": (home_r, 0.0)}
            p = kr.stand(Fh, height=450.0 + 32.0 * abs(jig) * hop_w + 45.0 * (1.0 - hop_w),
                         at=(0.0 - 18.0 * hop_w, 2.0), bow=-16.0 * hop_w, side=11.0 * jig * hop_w,
                         feet=feet, toes=kr.stance_toes)
            for s in (1, -1):
                hip = p.joint(L_THIGH if s > 0 else R_THIGH)
                kr.hand(p, s, hip - Fh * 114.0 + Lh * s * 56.0 + UPV * 30.0, -Fh + DOWNV * 0.3,
                        pole=Lh * s - Fh * 0.5, max_frac=0.88)
            kr.look(p, Fh + UPV * (0.38 * hop_w))
            kr.tilt(p, 12.0 * jig * hop_w)
            # Violent self-inflicted recoil stumble + pain-shudder on landing home!
            D.recoil_knockback(p, f, -0.5, 6.0, Fh, Lh, back_deg=22.0, twist_deg=18.0, arm_flail=14.0)
            D.rage_tremor(p, f, Fh, Lh, amp=0.58 * hop_w, torso_deg=7.0, arm_deg=8.0, head_deg=2.2)
            kr.anchor(p, feet, Fh, toes=kr.stance_toes)
            return p
        if f <= 16:
            # ABRUPT deadpan whip straight from chaotic pain-hop into absurdly solemn dojo bow!
            b_w = D.deadpan_whip(f, 5.5, 8.8, 12.8, hold_amp=0.05, over=1.18, end=1.0)
            breath = D.breath_wave(f, period=22.0) * D.ramp(f, 10.0, 12.0)
            back_s = -28.0 * max(0.0, min(1.0, b_w))
            feet = {"L": (home_l, 0.0), "R": (home_r, 0.0)}
            p = kr.stand(Fh, height=518.0 - 42.0 * max(0.0, min(1.0, b_w)) + 6.0 * breath,
                         at=(Fh[0] * back_s, 2.0 + Fh[2] * back_s),
                         bow=44.0 * b_w + 2.5 * breath, side=2.0 * breath, feet=feet, toes=kr.stance_toes)
            D.moving_hold(p, f, Fh, Lh, amp=0.55, period=24.0, head=False)
            c = kr.chest(p) + Fh * 105.0 + DOWNV * 8.0
            in_arm = D.ramp(f, 5.5, 8.2, D.ease_out)
            for s, tgt, pt, pl, blg in (
                (-1, c - Lh * 12.0, Lh * 0.65 + UPV * 0.45, DOWNV - Lh, -Lh * 90.0),
                (1, c + Lh * 24.0, -Lh * 0.3 + UPV * 0.9, DOWNV + Lh, Lh * 90.0),
            ):
                hip = p.joint(L_THIGH if s > 0 else R_THIGH)
                frm = hip - Fh * 100.0 + Lh * s * 55.0 + UPV * 30.0
                kr.hand(p, s, D.arc_lerp(frm, tgt, in_arm, blg), pt, pole=pl)
            kr.look(p, Fh, 0.35)
            return p
        u = D.ramp(f, 16.0, 21.0, D.ease_in_out)
        q = e3(16)
        p = mix(q, kr.stance, u)
        kr.anchor(p, {"L": (home_l, 0.0), "R": (home_r, 0.0)}, Fh, toes=kr.stance_toes)
        return p

    clips[3] = disney_clip(e3, len(p3), overlap_scale=0.62, spring=0.08, weapon=stash,
                           about="karate class: violent recoil stumble pain-hop -> abrupt deadpan solemn bow")
    return clips


# -- 1-2 Cuban Rollers (Clear Tranquil: MEIKYO; Mikola's pick) -------------------------------------------------
#
# T355 keeps Mikola's Cuban Rollers pick and replaces the long smoking mime.
# A real cigar, one drag, three escalating coughs, then the shameless sales pose.
# kramer_cigar owns the prop/particle callbacks, compact timing and held camera.

def cuban_rollers(kr: Kramer) -> dict[int, K.Clip]:
    import kramer_cigar
    return kramer_cigar.performance(kr)


# -- 2-1 Adopt-a-Highway (Landscaper: GAISEI) ------------------------------------------------------------------
#
# He adopted a stretch of the highway and painted over the lines: luxury wide lanes. FF7's clip (entry 0, 90 frames;
# the camera low on him to about 36, the stab into the ground at 29-30, then the spikes, the glow on the floor under
# the enemies, the dust, the floor shattering): he backs along FF7's path painting a stripe with an invisible long
# roller, both hands on its pole; lifts it and slaps it down on FF7's stab; then crouches there admiring his lanes,
# arms spread wide: luxury! Where the effect's spikes shoot up they are traffic cones (the sheet repainted), the glow
# under the enemies is his road with its two wide lanes (mesh 0xabec), and the floor flies up in chunks of asphalt
# with lane paint on them (mesh 0xbda0 recoloured): the pile-up.

HIGHWAY_DISC, HIGHWAY_SHARDS = 0xABEC, 0xBDA0


def adopt_a_highway(kr: Kramer) -> dict[int, K.Clip]:
    ff7, _ = kr.rig.ff7("GAISEI", 0)
    n = len(ff7)
    F = yawed(kr.front0, -25)                # square to the enemies: the stripe runs back from them to him
    L = left_of(F)

    def roller(f: int, push: float, lift: float = 0.0, crouch: float = 0.0) -> K.Pose:
        r = ff7[f].root
        p = kr.stand(F, height=505 - 120 * crouch, at=(r[0], r[2]), bow=10 + 30 * crouch - 10 * lift, width=110,
                     step=80)
        floor = np.array([p.root[0], 0.0, p.root[2]]) + F * (520 + 80 * push)
        pole = K.unit(UPV * (0.75 + 0.6 * lift) - F)                # the pole from the roller back up to his hands
        hi = floor + pole * 760 + UPV * 600 * lift
        lo = floor + pole * 520 + UPV * 600 * lift
        kr.hand(p, -1, hi - L * 15, -pole, pole=DOWNV - L)
        kr.hand(p, 1, lo + L * 15, -pole, pole=DOWNV + L)
        kr.look(p, K.unit(floor - p.joint(HEAD)) * 0.4 + F * 0.6 + UPV * 0.1, 0.8)    # proud, at the camera
        return p

    def admire(f: int, k: float) -> K.Pose:
        p = ff7[f].copy()
        kr.torso(p, F, bow=10 - 18 * k)
        for s in (1, -1):
            sh = p.joint(L_UPPER if s > 0 else R_UPPER)
            kr.hand(p, s, sh + L * s * kr.arm * 0.8 * k + F * 160 + UPV * (60 + 40 * k), F * 0.5 + L * s * 0.5 + UPV * 0.3,
                    pole=DOWNV + L * s * 0.4)
        kr.look(p, F + UPV * 0.12)
        kr.tilt(p, 10 * math.sin(f * 0.25) * k)
        return p

    def pose(f: int) -> K.Pose:
        if f < 24:
            return roller(f, math.sin(f * 0.9))
        if f < 28:
            return roller(f, 0.0, lift=ramp(f, 24, 27))
        if f < 31:
            return roller(f, 0.6, lift=1 - ramp(f, 28, 30), crouch=ramp(f, 28, 30))
        if f < 36:
            return mix(roller(f, 0.6, crouch=1), admire(f, 0.4), ramp(f, 31, 35))
        return admire(f, 0.4 + 0.6 * ramp(f, 36, 44))

    return {0: acted_clip(pose, n, weapon=kr.stash(), about="adopt-a-highway: the roller, the slap, luxury")}


def highway_disc() -> dict:
    """The glow on the floor under the enemies (GAISEI 0xabec, flat on the floor, 1,508 bytes) as Kramer's stretch
    of road: dark asphalt, a white edge line each side, the double yellow down the middle and one dashed white line
    each way, far out: two luxury wide lanes. On the floor (the mesh's x-z plane)."""
    like = next(m for o, _, m in K.effect_meshes("GAISEI") if o == HIGHWAY_DISC)
    ASPHALT, WHITE, YELLOW = (52, 52, 58), (235, 235, 230), (240, 200, 40)
    shapes = [K.rect(ASPHALT, -980, -980, 980, 980)]
    shapes += [K.rect(WHITE, -940, -980, -900, 980), K.rect(WHITE, 900, -980, 940, 980)]
    shapes += [K.rect(YELLOW, -38, -980, -14, 980), K.rect(YELLOW, 14, -980, 38, 980)]
    for x in (-470, 450):
        for y in range(-980, 980, 420):
            shapes.append(K.rect(WHITE, x, y, x + 22, y + 220))
    return K.card_mesh(shapes, like, plane="xz")


def highway_shards() -> dict:
    """The floor that flies up (GAISEI 0xbda0, 112 flat triangles) in asphalt: dark greys, now and then a chunk of
    yellow or white lane paint."""
    like = next(m for o, _, m in K.effect_meshes("GAISEI") if o == HIGHWAY_SHARDS)
    greys = [(60, 60, 66), (78, 78, 84), (46, 46, 52), (92, 90, 96)]

    def colour(p, k):
        if k % 9 == 4:
            return (240, 200, 40)
        if k % 13 == 7:
            return (230, 230, 225)
        return greys[k % 4]
    return K.recoloured(like, colour)


HIGHWAY_CHUNKS = (0xB464, 0xC89C)      # the floor that flies up in shards: textured from the arena's floor (green)


def highway_chunks(at: int) -> dict:
    """GAISEI's two flying-shard meshes (112 triangles each, textured from the battle floor's page: the green
    crystal shards) as chunks of asphalt: flat dark greys, now and then a chip of lane paint. A flat triangle takes
    more bytes than a textured one, so every fourth is dropped (the vertices, which the effect throws, all stay)."""
    from fs7 import battlemodel as bm
    like = next(m for o, _, m in K.effect_meshes("GAISEI") if o == at)
    greys = [(58, 58, 64), (76, 76, 82), (44, 44, 50), (90, 88, 94)]

    def colour(k):
        return (238, 196, 40) if k % 11 == 5 else (228, 228, 222) if k % 17 == 9 else greys[k % 4]
    polys = [bm.Poly("ct", p.v, rgb=(colour(k),) * 3, code=0x30) for k, p in enumerate(like.polys) if k % 4 != 3]
    raw = bm.Mesh(like.vertices, polys, like.pages).encode()
    return {"hex": raw.hex(), "vertices": len(like.vertices), "polygons": len(polys), "bytes": len(raw)}


def traffic_cones(path: Path) -> Path:
    """GAISEI's five spikes (the sheet's top left, palette row 0, index 1 the brightest, 15 the darkest) as traffic
    cones of the same five sizes: an orange cone, two white reflective bands, a dark square foot. Indices only (an
    indexed PNG over the 112 x 110 corner, 0 = not drawn); mod/limits/kramer.toml sets row 0's colours."""
    from PIL import Image
    w, h = 112, 112
    idx = np.zeros((h, w), np.uint8)
    # (x0, width, top, bottom) of each spike, measured on FF7's sheet
    for x0, bw, top, bot in ((0, 32, 0, 110), (38, 19, 25, 110), (64, 16, 27, 110), (82, 10, 28, 110), (98, 11, 38, 112)):
        foot = max(3, int((bot - top) * 0.08))
        body_bot = bot - foot
        for y in range(top, bot):
            if y >= body_bot:                                            # the square rubber foot
                for x in range(x0, x0 + bw):
                    idx[y, x] = 13 if (y - body_bot) < foot - 1 else 15
                continue
            t = (y - top) / max(body_bot - top, 1)
            half = 0.5 + (bw / 2 - 1) * (0.12 + 0.88 * t)               # a cone: a narrow tip, wide at the foot
            cx = x0 + bw / 2
            for x in range(x0, x0 + bw):
                u = (x + 0.5 - cx) / half
                if abs(u) > 1:
                    continue
                band = 0.32 < t < 0.44 or 0.6 < t < 0.72
                shade = 0.5 - 0.5 * u                                    # lit from his left
                if band:
                    idx[y, x] = 1 if shade > 0.35 else 2
                else:
                    idx[y, x] = int(round(4 + 5 * (1 - shade)))          # 4 (lit) .. 9 (shadow)
                if abs(u) > 0.86:
                    idx[y, x] = 10
    im = Image.fromarray(idx, "P")
    im.putpalette(CONE_PREVIEW + [0] * 3 * 240)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


# the colours GAISEI's row 0 gets (index 1-15; also the cones' preview palette): white, orange, then dark browns, so
# the small rocks of the same row stay plausible brown-orange rocks
CONE_COLOURS = ["#f4f4f0", "#d8d8d4", "#ffd080", "#ffa040", "#ff8a28", "#f87418", "#e06010", "#c05010", "#a04410",
                "#803410", "#602818", "#482018", "#302020", "#221818", "#140c0c"]
CONE_PREVIEW = [0, 0, 0] + [int(c[i:i + 2], 16) for c in CONE_COLOURS for i in (1, 3, 5)]


# -- 2-1 Coffee Table Book (Landscaper: GAISEI; T390, replaces Adopt-a-Highway, whose recipe above is kept) -------
#
# His coffee table book about coffee tables, which turns into a coffee table. FF7's clip (entry 0, 90 frames; the
# camera low on him to about 36, the stab into the ground at 29-30): he presents the book, cover to the camera, both
# hands, proud; heaves it over his head and slams it edge first into the floor on FF7's stab; it is gone, and he
# kneels and sets a coaster down where it went (kramer_snap_props.coffee_table_apply: the book, then the coaster, in
# his right hand). Over by the foes: FF7's five spikes are table legs shooting out of the floor (the sheet repainted),
# the glow under them is the book, shut, lying flat (mesh 0xabec), and the heap that heaves up is the book itself on
# four legs, its coaster on top: the effect morphs mesh 0xc89c's vertices from 0xb464's to 0xbda0's over 30 steps
# (docs/LIMITS.md "Coffee Table Book"), so 0xb464 holds the book flat on the floor, legs folded, 0xbda0 the table up.

BOOK_W, BOOK_H, BOOK_T = 600, 440, 80              # the book in his hands (x across, y up, thickness)
BOOK_SLAM = 23                                     # the master step / clip frame it hits the floor (before FF7's
                                                   # stab at 30, so the coaster is set while the camera is on him)
COASTER_UNTIL = 36                                 # he lets go of the coaster
BOOK_COVER, BOOK_GOLD, BOOK_PAGES, BOOK_PANEL = (150, 28, 30), (232, 190, 80), (240, 232, 210), (236, 222, 190)
WALNUT, WALNUT_D, CORK = (128, 74, 36), (84, 46, 22), (196, 146, 92)


def coffee_table_book(kr: Kramer) -> dict[int, K.Clip]:
    """2-1 Coffee Table Book: proud showroom presentation -> deep coiled overhead heave -> explosive floor slam
    with huge hip squash & shock recoil -> delicate coaster placement -> lively proud finale (zero statues/skate)."""
    ff7, _ = kr.rig.ff7("GAISEI", 0)
    n = len(ff7)
    F = flat(FOE)
    L = left_of(F)
    # World-space grounded foot waypoints (starts right on ff7[0]'s floor contacts -> zero skate!)
    l0 = np.array([float(ff7[0].tip(L_SHIN)[0]), -float(ANKLE_H), float(ff7[0].tip(L_SHIN)[2])])
    r0 = np.array([float(ff7[0].tip(R_SHIN)[0]), -float(ANKLE_H), float(ff7[0].tip(R_SHIN)[2])])
    l_show = np.array([100.0, -ANKLE_H, 28.0])
    r_show = np.array([-100.0, -ANKLE_H, 38.0])
    l_slam = np.array([118.0, -ANKLE_H, -60.0])         # bold grounded lunge forward for the slam & coaster
    r_slam = np.array([-112.0, -ANKLE_H, 108.0])
    l_adm = np.array([96.0, -ANKLE_H, 80.0])            # proud showroom finale stance
    r_adm = np.array([-104.0, -ANKLE_H, 102.0])

    l_track = [(-1, -1, l0), (1.0, 4.0, l_show), (16.5, 20.0, l_slam), (41.0, 46.0, l_adm)]
    r_track = [(-1, -1, r0), (2.0, 5.5, r_show), (18.0, 21.5, r_slam), (43.5, 48.5, r_adm)]

    def feet_at(f: float) -> dict[str, tuple[np.ndarray, float]]:
        return {
            "L": kramer_step_seq(l_track, f, lift=100.0),
            "R": kramer_step_seq(r_track, f, lift=100.0),
        }

    # Grip half-span slightly inside BOOK_W/2 so elbows stay soft-bent (zero locks) while framing the cover!
    grip_half = 235.0

    def pose(f: int) -> K.Pose:
        feet = feet_at(f)
        # Base root xz tracks smoothly between the two planted feet, plus cartoon contrapposto sway
        mid_xz = 0.5 * (feet["L"][0] + feet["R"][0])
        if f < 3:
            # Smooth rise out of ff7[0] with feet anchored
            q = pose(3)
            u = D.ramp(f, 0.0, 2.5, D.ease_out)
            p = mix(ff7[0], q, u)
            kr.anchor(p, feet, F, splay=12.0)
            return p

        # Phase A (3..13): Proud showroom presentation — two jaunty bouncy show-off flourishes!
        if f < 14:
            p1 = D.antic_pulse(f, 3.0, 4.5, 6.8, 9.5, antic=-0.18, over=1.10)
            p2 = D.antic_pulse(f, 8.5, 9.8, 11.8, 14.0, antic=-0.16, over=1.12)
            flourish = p1 + p2
            sway = 34.0 * math.sin((f - 3.0) * 0.55)
            h = 505.0 + 22.0 * flourish - 18.0 * abs(math.sin((f - 3.0) * 0.55))
            p = kr.stand(F, height=h, at=(mid_xz[0] + sway, mid_xz[2]),
                         bow=-5.0 - 7.0 * flourish, side=6.0 * math.sin((f - 3.0) * 0.55),
                         twist=7.0 * math.sin((f - 3.0) * 0.55), feet=feet, splay=12.0)
            D.moving_hold(p, f, F, L, amp=0.55, period=26.0, head=False)
            c = kr.chest(p) + F * (145.0 + 38.0 * flourish) + UPV * (-125.0 + 48.0 * flourish)
            right = c - L * grip_half
            kr.hand(p, -1, right, L * 0.65 + F * 0.35, pole=DOWNV - L * 0.85 + F * 0.2)
            kr.hand(p, 1, right + L * (2.0 * grip_half), -L * 0.65 + F * 0.35, pole=DOWNV + L * 0.85 + F * 0.2)
            kr.look(p, F + UPV * (0.14 + 0.12 * flourish) - L * 0.12)
            kr.tilt(p, 11.0 * math.sin((f - 3.0) * 0.55))
            return p

        # Phase B (14..20): Deep coil -> eerie tense overhead hoist (trembling under the heavy book!)
        if f < BOOK_SLAM - 2:
            coil = bump(f, 15.8, 2.0, 2.0)
            heave = D.antic_action(f, 14.0, 15.8, 19.2, 20.8, antic=-0.22, over=1.08, end=1.0)
            hc = max(0.0, heave)
            h = 505.0 - 54.0 * coil + 32.0 * hc
            p = kr.stand(F, height=h, at=(mid_xz[0], mid_xz[2] + 22.0 * hc),
                         bow=14.0 * coil - 18.0 * hc, feet=feet, splay=14.0)
            low_c = kr.chest(p) + F * 150.0 + UPV * (-120.0 - 30.0 * coil)
            hi_c = kr.chest(p) + F * 62.0 + UPV * 332.0
            c = D.arc_lerp(low_c, hi_c, min(1.0, hc), F * 85.0)
            right = c - L * grip_half
            kr.hand(p, -1, right, L * 0.6 + UPV * (0.4 * hc), pole=DOWNV - L * 0.85 + F * 0.25, max_frac=0.91)
            kr.hand(p, 1, right + L * (2.0 * grip_half), -L * 0.6 + UPV * (0.4 * hc), pole=DOWNV + L * 0.85 + F * 0.25, max_frac=0.91)
            kr.look(p, F + UPV * (0.12 + 0.36 * hc))
            # Taut heavy-book strain tremor at the peak of the hoist right before the violent slam!
            D.rage_tremor(p, f, F, L, amp=0.40 * D.ramp(f, 18.0, 20.0), torso_deg=4.5, arm_deg=5.0, head_deg=1.6)
            return p

        # Phase C (21..27): ABRUPT VIOLENT FLOOR-SLAM (deadpan_whip + punch_impact_pulse) + erupting-legs recoil stagger!
        if f < BOOK_SLAM + 5:
            whip = D.deadpan_whip(f, BOOK_SLAM - 2.4, BOOK_SLAM + 0.1, BOOK_SLAM + 3.8, hold_amp=0.04, over=1.24, end=1.0)
            imp = D.punch_impact_pulse(f, BOOK_SLAM, antic_frames=2.5, snap_frames=1.8, settle_frames=4.5, antic=-0.22, over=1.28)
            k = max(0.0, min(1.0, whip))
            slam_over = max(0.0, imp)
            recoil = D.spring_rebound(f - BOOK_SLAM, freq=0.95, decay=0.32, duration=5.5)
            h = 532.0 - 210.0 * k + 32.0 * recoil
            p = kr.stand(F, height=h, at=(mid_xz[0], mid_xz[2] - 22.0 * k),
                         bow=-16.0 + 54.0 * k + 8.0 * max(0.0, slam_over - 1.0) - 10.0 * recoil, feet=feet, splay=14.0)
            hi_c = kr.chest(p) + F * 62.0 + UPV * 332.0
            floor_c = np.array([p.root[0], -BOOK_H * 0.42, p.root[2]]) + F * 222.0 + UPV * (24.0 * recoil)
            c = D.arc_lerp(hi_c, floor_c, k, F * 105.0)
            right = c - L * grip_half
            kr.hand(p, -1, right, L * 0.55 + DOWNV * 0.45, pole=DOWNV - L, max_frac=0.89)
            kr.hand(p, 1, right + L * (2.0 * grip_half), -L * 0.55 + DOWNV * 0.45, pole=DOWNV + L, max_frac=0.89)
            kr.look(p, F + DOWNV * (0.45 * k - 0.1 * recoil))
            # Violent recoil stagger + shock tremor as the walnut table legs erupt out of the floor!
            D.recoil_knockback(p, f, BOOK_SLAM + 0.2, 4.8, F, L, back_deg=24.0, twist_deg=18.0, arm_flail=16.0)
            shock_w = D.window(f, BOOK_SLAM, BOOK_SLAM + 4.5, fade_in=0.8, fade_out=1.8)
            D.rage_tremor(p, f, F, L, amp=0.68 * shock_w, torso_deg=7.5, arm_deg=8.5, head_deg=2.2)
            return p

        # Phase D (28..39): ABSURDLY CALM DEADPAN COASTER-PLACING FLOURISH!
        if f < COASTER_UNTIL + 4:
            place = D.antic_action(f, 27.5, 29.0, 32.8, 34.8, antic=-0.14, over=1.05, end=1.0)
            pat = D.antic_pulse(f, 33.8, 34.7, 35.9, 37.5, antic=-0.16, over=1.14)
            look_up = D.deadpan_whip(f, COASTER_UNTIL - 2.0, COASTER_UNTIL + 1.2, COASTER_UNTIL + 3.8,
                                     hold_amp=0.04, over=1.18, end=1.0)
            lu = max(0.0, min(1.0, look_up))
            h = 324.0 + 20.0 * lu - 12.0 * max(0.0, pat)
            p = kr.stand(F, height=h, at=(mid_xz[0] + 12.0 * lu, mid_xz[2] - 12.0),
                         bow=36.0 - 22.0 * lu + 6.0 * max(0.0, pat), side=5.0 * lu, feet=feet, splay=14.0)
            D.moving_hold(p, f, F, L, amp=0.40, period=22.0, head=False)
            spot = np.array([p.root[0], -42.0, p.root[2]]) + F * 245.0 - L * 38.0
            held = kr.chest(p) + F * 165.0 - L * 95.0 + UPV * 45.0
            rw = D.arc_lerp(held, spot, max(0.0, min(1.0, place)), UPV * 75.0 - L * 40.0) + UPV * (46.0 * max(0.0, pat))
            kr.hand(p, -1, rw, DOWNV * 0.65 + F * 0.45, pole=DOWNV - L)
            kr.hand(p, 1, p.joint(L_UPPER) + DOWNV * 195.0 + F * 135.0 + L * 45.0, DOWNV, pole=L + F * 0.35)
            kr.look(p, lerp(F + DOWNV * 0.52, F + UPV * 0.24, lu))
            kr.tilt(p, 13.0 * lu)
            return p

        # Phase E (40..89): Abrupt whip-up into a LIVELY proud showroom host finale (ZERO statues, crisp GAISEI bytes!)
        rise = D.deadpan_whip(f, 40.2, 44.5, 50.5, hold_amp=0.04, over=1.16, end=1.0)
        rc = max(0.0, min(1.0, rise))
        beat_a = D.window(f, 46.0, 64.0, fade_in=4.0, fade_out=5.0)
        beat_b = D.window(f, 62.0, 79.0, fade_in=5.0, fade_out=5.0)
        beat_c = D.ramp(f, 76.0, 82.0, D.ease_out_back)
        # Keep hips smoothly settled after f=52 so GAISEI's container keeps plenty of spare bytes while upper body acts!
        settle_legs = D.ramp(f, 50.0, 54.0)
        sway = (28.0 * math.sin((f - 46.0) * 0.28)) * rc * (1.0 - settle_legs)
        bob = 14.0 * D.breath_wave(f, period=20.0) * rc * (1.0 - settle_legs)
        h = 335.0 + 175.0 * rise + bob
        p = kr.stand(
            F,
            height=h,
            at=(mid_xz[0] + sway, mid_xz[2]),
            bow=16.0 * (1.0 - rc) - 10.0 * rc - 5.0 * beat_a + 4.5 * math.sin((f - 46.0) * 0.35) * rc,
            side=7.5 * math.sin((f - 46.0) * 0.28) * rc,
            twist=(15.0 * math.sin((f - 46.0) * 0.25) - 10.0 * beat_a + 12.0 * beat_b) * rc,
            feet=feet,
            splay=13.0,
        )
        D.moving_hold(p, f, F, L, amp=0.95 * rc, period=24.0, spine_deg=4.5, sway_deg=3.5, head=False)
        for s in (1, -1):
            sh = p.joint(L_UPPER if s > 0 else R_UPPER)
            lo_w = sh + DOWNV * 180.0 + F * 115.0 + L * s * 65.0
            gest_y = 65.0 + 55.0 * math.sin((f - 46.0) * 0.42 + (0.0 if s > 0 else 1.4)) * rc
            gest_x = kr.arm * (0.72 + 0.10 * beat_c - 0.14 * beat_b * (1.0 if s > 0 else 0.3))
            if s > 0 and beat_b > 0.1:
                hi_w = lerp(
                    sh + L * gest_x + F * 125.0 + UPV * gest_y,
                    sh + DOWNV * 165.0 + L * 115.0 + F * 35.0,
                    beat_b * 0.75,
                )
            else:
                hi_w = sh + L * s * gest_x + F * (125.0 + 35.0 * beat_a * (-s)) + UPV * gest_y
            w = D.arc_lerp(lo_w, hi_w, rc, L * s * 65.0 + F * 45.0)
            pt = K.unit(F * 0.5 + L * s * 0.55 + UPV * (0.35 + 0.2 * math.sin(f * 0.35)))
            kr.hand(p, s, w, pt, pole=DOWNV + L * s * 0.55)
        kr.look(p, F + UPV * (0.16 + 0.08 * math.sin((f - 46.0) * 0.3)) + L * (0.28 * math.sin((f - 46.0) * 0.24) * rc))
        kr.tilt(p, 11.0 * math.sin((f - 46.0) * 0.31) * rc)
        return p

    return {0: disney_clip(pose, n, overlap_scale=0.72, spring=0.08, exclude_overlap=(L_COLLAR, R_COLLAR),
                           weapon=kr.stash(),
                           about="coffee table book: proud showcase, deep coil slam, coaster tap, lively finale")}


def book_cover(w: float, h: float) -> list:
    """The cover's design in (u, v) on a w x h cover, v up: the red cloth, a gold rule, a cream panel with a coffee
    table on it (its top and two legs), and a gold title bar (no letters: the picture is the joke)."""
    s = [K.rect(BOOK_COVER, -w / 2, -h / 2, w / 2, h / 2),
         K.rect(BOOK_GOLD, -w * 0.42, -h * 0.40, w * 0.42, h * 0.40),
         K.rect(BOOK_PANEL, -w * 0.38, -h * 0.36, w * 0.38, h * 0.18),
         K.rect(WALNUT, -w * 0.28, -h * 0.02, w * 0.28, h * 0.06),                  # the pictured table's top
         K.rect(WALNUT_D, -w * 0.25, -h * 0.26, -w * 0.20, -h * 0.02),              # and its legs
         K.rect(WALNUT_D, w * 0.20, -h * 0.26, w * 0.25, -h * 0.02),
         K.rect(BOOK_GOLD, -w * 0.30, h * 0.24, w * 0.30, h * 0.32)]                # the title bar
    return s


def book_floor() -> dict:
    """The glow under the enemies (GAISEI 0xabec, flat on the floor, 1,508 bytes) as the book lying shut, cover up."""
    like = next(m for o, _, m in K.effect_meshes("GAISEI") if o == HIGHWAY_DISC)
    return K.card_mesh(book_cover(1900, 1500), like, plane="xz")


BOOK_TABLE = (0xB464, 0xBDA0, 0xC89C)              # the heap: from (flat), to (up), drawn (the polygons)
TABLE_HX, TABLE_HZ, TABLE_TOP, TABLE_SLAB = 1250, 950, 560, 190   # the book on its legs (half sizes, top height, thickness)


def book_table() -> dict[int, dict]:
    """The three meshes of the heap (same vertex count, FF7's 69): the book on four walnut legs, a coaster on top. Up
    (0xbda0): the slab TABLE_TOP high, the legs down to the floor. Flat (0xb464, and 0xc89c's own pool): the slab on the
    floor, the legs folded up under it. Drawn (0xc89c): flat quads, both sides (its render flags get bit 5)."""
    from fs7 import battlemodel as bm
    like = next(m for o, _, m in K.effect_meshes("GAISEI") if o == 0xC89C)
    up, down, polys = [], [], []

    def v(x, y, z, y_flat=None) -> int:
        up.append((int(x), int(-y), int(z)))
        down.append((int(x), int(-(y if y_flat is None else y_flat)), int(z)))
        return len(up) - 1

    def quad(a, b, c, d, col):                      # corners in order round the quad; PSX order a, b, d, c
        polys.append(bm.Poly("cq", (a, b, d, c), rgb=(tuple(col),) * 4, code=0x38))
    X, Z, T, S = TABLE_HX, TABLE_HZ, TABLE_TOP, TABLE_SLAB
    drop = T - S                                    # flat: the slab lies on the floor
    layers = [T, T - 34, T - S + 34, T - S]         # cover top, the pages, cover bottom
    ring = [[v(x, y, z, y - drop) for x, z in ((-X, -Z), (X, -Z), (X, Z), (-X, Z))] for y in layers]
    for j, col in enumerate((BOOK_COVER, BOOK_PAGES, BOOK_COVER)):
        for i in range(4):
            a, b = ring[j][i], ring[j][(i + 1) % 4]
            c, d = ring[j + 1][(i + 1) % 4], ring[j + 1][i]
            quad(a, b, c, d, col)
    quad(*ring[3], BOOK_COVER)                      # the underside
    # the cover on top: a 3 x 3 grid of quads sharing their corners (the slab's top corners at the outside), the
    # middle one the cream panel; the PS1 sorts each polygon by its middle, so nothing lies on top of anything but
    # the coaster, a small cork square just above the cover at the front right
    xs, zs = (-X, -X * 0.5, X * 0.5, X), (-Z, -Z * 0.42, Z * 0.42, Z)
    corner = {(0, 0): ring[0][0], (3, 0): ring[0][1], (3, 3): ring[0][2], (0, 3): ring[0][3]}
    grid = {(i, j): corner.get((i, j)) for i in range(4) for j in range(4)}
    for key, at_ in grid.items():
        if at_ is None:
            grid[key] = v(xs[key[0]], T, zs[key[1]], T - drop)
    for i in range(3):
        for j in range(3):
            col = BOOK_PANEL if (i, j) == (1, 1) else BOOK_COVER
            quad(grid[(i, j)], grid[(i + 1, j)], grid[(i + 1, j + 1)], grid[(i, j + 1)], col)
    cx, cz = X * 0.74, -Z * 0.70
    co = [v(cx + dx * 150, T + 12, cz + dz * 150, T + 12 - drop) for dx, dz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    quad(*co, CORK)
    for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1)):            # the legs, tapered, folded flat under the slab
        cx, cz = sx * (X - 160), sz * (Z - 160)
        hi = [v(cx + dx * 70, T - S, cz + dz * 70, 4) for dx, dz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        lo = [v(cx + dx * 45, 0, cz + dz * 45, 2) for dx, dz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for i in range(4):
            quad(hi[i], hi[(i + 1) % 4], lo[(i + 1) % 4], lo[i], WALNUT if i % 2 else WALNUT_D)
    assert len(up) <= 69, len(up)
    while len(up) < 69:                             # FF7's 69: the shards' job may count on them
        up.append(up[0])
        down.append(down[0])
    drawn = bm.Mesh(down, polys, like.pages)
    one = [bm.Poly("ct", (0, 1, 2), rgb=((0, 0, 0),) * 3, code=0x30)]
    out = {}
    for at, verts, ps in ((0xB464, down, one), (0xBDA0, up, one), (0xC89C, down, polys)):
        m = bm.Mesh(verts, ps, like.pages)
        raw = m.encode()
        out[at] = {"hex": raw.hex(), "vertices": len(verts), "polygons": len(ps), "bytes": len(raw)}
    assert drawn
    return out


def table_legs(path: Path) -> Path:
    """GAISEI's five spikes (the sheet's top left, palette row 0) as turned walnut table legs of the same five sizes,
    shooting up out of the floor: a ball foot at the top (they come up upside down, unfolding), a turned shaft with
    two rings, a square block at the floor. Indices 1 (lit) .. 15 (dark) as the cones; kramer.toml sets the row."""
    from PIL import Image
    w, h = 112, 112
    idx = np.zeros((h, w), np.uint8)
    for x0, bw, top, bot in ((0, 32, 0, 110), (38, 19, 25, 110), (64, 16, 27, 110), (82, 10, 28, 110), (98, 11, 38, 112)):
        cx = x0 + bw / 2
        for y in range(top, bot):
            t = (y - top) / max(bot - top, 1)
            if t < 0.12:
                half = bw / 2 * (0.55 + 0.45 * math.sin(math.pi * t / 0.12))          # the ball foot
            elif t > 0.82:
                half = bw / 2 * 0.95                                                 # the square block
            else:
                ring = 0.25 if (0.3 < t < 0.36 or 0.6 < t < 0.66) else 0.0
                half = bw / 2 * (0.42 + 0.18 * (t - 0.12) + ring)                     # the turned shaft
            for x in range(x0, x0 + bw):
                u = (x + 0.5 - cx) / max(half, 0.5)
                if abs(u) > 1:
                    continue
                shade = 0.5 - 0.5 * u
                idx[y, x] = int(round(3 + 8 * (1 - shade)))                          # 3 (lit) .. 11 (shadow)
                if abs(u) > 0.85:
                    idx[y, x] = 12
    im = Image.fromarray(idx, "P")
    im.putpalette([0, 0, 0] + [int(c[i:i + 2], 16) for c in LEG_COLOURS for i in (1, 3, 5)] + [0] * 3 * 240)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


# GAISEI's row 0 for the legs (index 1-15): highlights, walnut browns, dark; the row's small rocks stay brown
LEG_COLOURS = ["#fff0d8", "#f0c890", "#d8a060", "#c08848", "#a87038", "#946030", "#805028", "#6c4220", "#5a361a",
               "#4a2c16", "#3c2412", "#2e1c0e", "#22140a", "#180e08", "#100a06"]


# -- 2-2 Make Your Own Pizza (Bloodfest: CHI) ------------------------------------------------------------------
#
# His make-your-own-pizza place, and nobody will make their own. Bloodfest's leaps and its ten hits stay FF7's (the
# root path, the clock); between the hits he spins a dough overhead on one finger, at each hit he slams it down on the
# foe with both hands. Every hit's splat (the sheet's eight frames) is a pizza smashed in the foe's face: crust, sauce,
# cheese, pepperoni and cucumber slices ("You cannot put cucumbers on a pizza!"), coming apart.

CHI_HITS = {0: [20, 25, 31, 41, 47], 1: [4, 8, 15, 17, 28], 2: [0, 2]}     # FF7's fastest hand moves, per entry


def pizza(kr: Kramer, effect: str = "CHI") -> dict[int, K.Clip]:
    """2-2 Make Your Own Pizza: joyful rubber-limbed dough spinning between sweeping cartoon two-handed
    pizza face-slams, with clean airborne leaps during dashes and anchored feet when planted (zero skate/locks)."""
    clips = {}

    def pizza_legs(p: K.Pose, f: int, ff7: list[K.Pose], F: np.ndarray, air_flags: list[bool],
                   clusters: list[tuple[float, float] | None], slam_k: float) -> None:
        """Keep Kramer's feet 100% anchored during stationary clusters and dynamically bounding HIGH off the floor
        during FF7's fast dashes so toes never drag near floor_band (-25)."""
        L = left_of(F)
        air = air_flags[f]
        if not air and clusters[f] is not None:
            cx, cz = clusters[f]
            # First frame after an airborne leap: poise directly above the landing spot so legs drop straight down!
            touch_lift = 1.0 if (f > 0 and air_flags[f - 1]) else 0.0
            p.root[1] = min(max(p.root[1], -505.0), -330.0) + 40.0 * slam_k * (1.0 - touch_lift)
            ay = -ANKLE_H - 95.0 * touch_lift
            ank_l = np.array([cx, ay, cz]) + L * 92.0 + F * 40.0
            ank_r = np.array([cx, ay, cz]) - L * 92.0 - F * 35.0
            kr.anchor(p, {"L": (ank_l, touch_lift), "R": (ank_r, touch_lift)}, F, splay=12.0, max_frac=0.958)
            return
        # Airborne/bounding chef leap: scissor legs tucked HIGH off the floor (ankle y <= -205 -> toe y <= -135!)
        p.root[1] = min(p.root[1], -475.0)
        cyc = f * 1.1
        for side in (1, -1):
            hip = p.joint(L_THIGH if side > 0 else R_THIGH)
            ph = cyc + (0.0 if side > 0 else math.pi)
            ank = hip + DOWNV * (205.0 + 42.0 * math.sin(ph)) + F * (80.0 * math.cos(ph)) + L * side * 78.0
            ank[1] = min(ank[1], -205.0)
            kr.leg(p, side, ank, F + L * side * 0.25, F, lift=1.0, max_frac=0.955)

    def build_entry(e: int) -> K.Clip:
        ff7, _ = kr.rig.ff7(effect, e)
        n = len(ff7)
        hits = CHI_HITS[e]
        # Classify frames: airborne/dashing vs stationary/slow planted clusters (require >= 3 slow frames to plant)
        air_flags = []
        for f in range(n):
            hprev = math.hypot(ff7[f].root[0] - ff7[f - 1].root[0], ff7[f].root[2] - ff7[f - 1].root[2]) if f > 0 else 0.0
            hnext = math.hypot(ff7[f + 1].root[0] - ff7[f].root[0], ff7[f + 1].root[2] - ff7[f].root[2]) if f + 1 < n else 0.0
            moving = max(hprev, hnext) > 22.0
            high = ff7[f].root[1] < -535.0
            air_flags.append(moving or high)
        clusters: list[tuple[float, float] | None] = [None] * n
        i = 0
        while i < n:
            if air_flags[i]:
                i += 1
                continue
            j = i
            while j < n and not air_flags[j]:
                j += 1
            if j - i < 3:
                for k in range(i, j):
                    air_flags[k] = True
            else:
                cx = float(np.mean([ff7[k].root[0] for k in range(i, j)]))
                cz = float(np.mean([ff7[k].root[2] for k in range(i, j)]))
                for k in range(i, j):
                    clusters[k] = (cx, cz)
            i = j

        def pose(f: int) -> K.Pose:
            p = kr.stance.copy()
            p.root = ff7[f].root.copy()
            p.local[0] = np.eye(3)
            # Violent Tex-Avery frisbee-hurl impact pulse around every hit in CHI_HITS[e]!
            slam_env = 0.0
            last_hit = -99.0
            for h in hits:
                v = D.punch_impact_pulse(f, h, antic_frames=2.2, snap_frames=1.5, settle_frames=3.2,
                                         antic=-0.36, over=1.30)
                if abs(v) > abs(slam_env):
                    slam_env = v
                if 0.0 < f - h < 4.0:
                    last_hit = h
            F = flat(FOE)
            L = left_of(F)
            slam_pos = max(0.0, slam_env)
            antic_neg = max(0.0, -slam_env)
            twist_dir = 1.0 if (f // 6) % 2 == 0 else -1.0
            # Chef pride setup on c0 f=0..15 -> FRANTIC OUT-OF-CONTROL DOUGH-TOSS SPASM once the hurling starts!
            chaos = D.ramp(f, 15.0, 19.0) if e == 0 else 1.0
            kr.torso(
                p,
                F,
                bow=-10.0 - 12.0 * antic_neg + 48.0 * min(1.15, slam_pos),
                side=8.0 * math.sin(f * 0.65) * (1.0 - min(1.0, slam_pos)) + 10.0 * twist_dir * min(1.0, slam_pos),
                twist=16.0 * math.sin(f * 0.55) * (1.0 - min(1.0, slam_pos)) + 22.0 * twist_dir * min(1.0, slam_pos),
            )
            pizza_legs(p, f, ff7, F, air_flags, clusters, min(1.0, slam_pos))
            # Upper body: proud chef spin -> manic high-speed dough-toss spasm -> violent frisbee-hurl face-splat!
            sh_r, sh_l = p.joint(R_UPPER), p.joint(L_UPPER)
            a = f * (1.25 + 0.45 * chaos)
            circ = (L * math.cos(a) + F * math.sin(a)) * (38.0 + 18.0 * chaos) + UPV * (18.0 * math.sin(a * 2.0))
            spin_r = sh_r + UPV * (kr.arm * 0.80) - L * 36.0 + F * 28.0 + circ
            spin_l = sh_l + L * (kr.arm * 0.58) + F * 110.0 + DOWNV * 50.0 + UPV * (28.0 * math.sin(a))
            c = kr.chest(p)
            slam_top_r = c + UPV * 235.0 + F * 50.0 - L * 76.0
            slam_top_l = c + UPV * 235.0 + F * 50.0 + L * 76.0
            slam_hit_r = c + F * (kr.arm * 0.82) + DOWNV * 24.0 - L * 66.0
            slam_hit_l = c + F * (kr.arm * 0.82) + DOWNV * 24.0 + L * 66.0
            # Keep max_frac=0.87 so cursed_spasm + rage_tremor + recoil_knockback NEVER hyperextend an elbow!
            if slam_env < -0.02:
                t_a = min(1.0, antic_neg / 0.36)
                wr = D.arc_lerp(spin_r, slam_top_r, t_a, -L * 35.0 + UPV * 30.0)
                wl = D.arc_lerp(spin_l, slam_top_l, t_a, L * 55.0 + UPV * 60.0)
                kr.hand(p, -1, wr, UPV * 0.8 + F * 0.3, pole=-L + DOWNV * 0.3, max_frac=0.87)
                kr.hand(p, 1, wl, UPV * 0.7 + F * 0.4, pole=L + DOWNV * 0.3, max_frac=0.87)
            elif slam_pos > 0.02:
                t_s = min(1.0, slam_pos)
                wr = D.arc_lerp(slam_top_r, slam_hit_r, t_s, -L * 55.0 + UPV * 45.0)
                wl = D.arc_lerp(slam_top_l, slam_hit_l, t_s, L * 55.0 + UPV * 45.0)
                pt = K.unit(F * t_s + UPV * (1.0 - t_s))
                kr.hand(p, -1, wr, pt, pole=DOWNV - L * 0.65, max_frac=0.87)
                kr.hand(p, 1, wl, pt, pole=DOWNV + L * 0.65, max_frac=0.87)
            else:
                kr.hand(p, -1, spin_r, UPV, pole=-L + DOWNV * 0.25, max_frac=0.87)
                kr.hand(p, 1, spin_l, L * 0.55 + F * 0.6 + UPV * 0.25, pole=DOWNV + L * 0.55, max_frac=0.87)
            kr.look(p, K.unit((UPV * 0.65 + F * 0.55) * (1.0 - min(1.0, slam_pos)) + (F + DOWNV * 0.18) * min(1.0, slam_pos)))
            kr.tilt(p, 10.0 * math.sin(f * 0.5) * (1.0 - min(1.0, slam_pos)))
            # Frantic out-of-control dough-toss spasm + rage tremor + violent frisbee-hurl recoil knockback!
            if chaos > 0.01:
                D.cursed_spasm(p, f, F, L, amp=0.78 * chaos * (1.0 - 0.35 * min(1.0, slam_pos)), freq=1.95, head_deg=2.6)
                D.rage_tremor(p, f, F, L, amp=0.52 * chaos, torso_deg=6.5, arm_deg=8.0, head_deg=1.8, seed=e * 7)
            if last_hit > -90.0:
                D.recoil_knockback(p, f, last_hit, 3.8, F, L, back_deg=24.0, twist_deg=18.0, arm_flail=20.0)
            return p

        return disney_clip(pose, n, overlap_scale=0.58, spring=0.08, weapon=kr.stash(),
                           about=f"make your own pizza: frantic dough-toss spasm & violent frisbee-hurl recoil (entry {e})")

    for e in (0, 1, 2):
        clips[e] = build_entry(e)
    for e in (4, 5, 6):                                       # 1-2 frame bridge frames: FF7's, junk stashed
        ff7, _ = kr.rig.ff7(effect, e)
        clips[e] = acted_clip(lambda f, ff7=ff7: ff7[f].copy(), len(ff7), weapon=kr.stash(), about=f"FF7's entry {e}")
    # entry 7 (7 frames): bounding leap home -> cushioned landing squash -> proud finish into stance
    ff7_7, _ = kr.rig.ff7(effect, 7)
    home_l, home_r = kr.stance_ankles["L"], kr.stance_ankles["R"]

    def e7(f: int) -> K.Pose:
        r = ff7_7[f].root
        F = kr.front0
        L = left_of(F)
        if f < 2:
            p = kr.stance.copy()
            p.root = np.array([r[0], min(r[1], -470.0), r[2]], float)
            p.local[0] = np.eye(3)
            kr.torso(p, F, bow=-10.0)
            for s in (1, -1):
                hip = p.joint(L_THIGH if s > 0 else R_THIGH)
                ank = hip + DOWNV * 225.0 + F * (85.0 * s) + L * s * 70.0
                ank[1] = min(ank[1], -165.0)
                kr.leg(p, s, ank, F + L * s * 0.25, kr.stance_toes["L" if s > 0 else "R"], lift=1.0, max_frac=0.955)
                sh = p.joint(L_UPPER if s > 0 else R_UPPER)
                kr.hand(p, s, sh + L * s * 155.0 + UPV * 55.0, L * s + UPV * 0.4, pole=DOWNV + L * s * 0.5)
            kr.look(p, F)
            return p
        sq = D.spring_rebound(f - 1.5, freq=0.75, decay=0.35, duration=5.5)
        u_st = D.ramp(f, 3.0, 6.0, D.ease_in_out)
        p = kr.stand(F, height=520.0 - 105.0 * max(0.0, sq), at=(0.0, 2.0), bow=18.0 * max(0.0, sq),
                     feet={"L": (home_l, 0.0), "R": (home_r, 0.0)}, toes=kr.stance_toes)
        for s in (1, -1):
            sh = p.joint(L_UPPER if s > 0 else R_UPPER)
            kr.hand(p, s, sh + L * s * 130.0 + F * 85.0 + DOWNV * 40.0, F + L * s * 0.4, pole=DOWNV + L * s * 0.6, max_frac=0.88)
        kr.look(p, F)
        D.recoil_knockback(p, f, 1.5, 4.5, F, L, back_deg=18.0, twist_deg=14.0, arm_flail=16.0)
        out_p = mix(p, kr.stance, u_st)
        kr.anchor(out_p, {"L": (home_l, 0.0), "R": (home_r, 0.0)}, F, toes=kr.stance_toes)
        return out_p

    clips[7] = disney_clip(e7, len(ff7_7), overlap_scale=0.55, spring=0.07, weapon=kr.stash(),
                           about="make your own pizza: airborne leap home, cushioned landing")
    return clips


def pizza_sheet(path: Path) -> Path:
    """CHI's eight splat frames (64 x 64 each, four across, two down) as a pizza slammed into a face: frames 1-4 the pie
    arriving, spinning and flattening; 5-8 it comes apart in slices, sauce flying. Indices for `PIZZA_COLOURS`
    (mod/limits/kramer.toml sets entries 1-14 exactly; 15, black, is not drawn; 0 is FF7's red, unused)."""
    from PIL import Image
    T = 15
    CRUST, CRUST_D, SAUCE, SAUCE_D, CHEESE, CHEESE_L, PEP, PEP_D, CUC, CUC_L, CUC_D, BASIL = range(1, 13)
    img = np.full((128, 256), T, np.uint8)
    rng = np.random.default_rng(7)
    topping = [(rng.uniform(0, 2 * math.pi), rng.uniform(0.25, 0.75), "pep" if i % 3 else "cuc") for i in range(9)]

    def disc(cx, cy, r, rot, squash, pieces=0.0):
        yy, xx = np.mgrid[0:128, 0:256]
        dx, dy = xx + 0.5 - cx, (yy + 0.5 - cy) / squash
        d = np.hypot(dx, dy)
        ang = np.arctan2(dy, dx) - rot
        out = np.full((128, 256), -1, int)
        inside = d < r
        if pieces:                                                    # cut into six slices pushed apart
            sl = np.floor(((ang % (2 * math.pi)) / (2 * math.pi)) * 6)
            mid = (sl + 0.5) * (2 * math.pi / 6) + rot
            ox, oy = np.cos(mid) * pieces * r, np.sin(mid) * pieces * r * squash
            dx2, dy2 = dx - ox, (dy * squash - oy) / squash
            d = np.hypot(dx2, dy2)
            gap = np.abs(((ang % (2 * math.pi / 6)) - math.pi / 6)) > (math.pi / 6 - 0.08)
            inside = (d < r) & ~gap
            dx, dy = dx2, dy2
            ang = np.arctan2(dy, dx) - rot
        crust = inside & (d > r * 0.84)
        out[inside] = SAUCE
        lx, ly = d * np.cos(ang), d * np.sin(ang)                       # the pie's own frame: the cheese turns with it
        melt = np.sin(lx * 0.55) * np.sin(ly * 0.6 + 1.0) + 0.6 * np.sin((lx + ly) * 0.33)
        cheese = inside & ~crust & (melt > -0.35) & (d < r * 0.8)
        out[cheese] = CHEESE
        out[cheese & (melt > 0.75)] = CHEESE_L
        out[inside & ~crust & (d > r * 0.78)] = SAUCE_D
        out[crust] = CRUST
        out[crust & (dy > 0)] = CRUST_D
        for a, rr, kind in topping:
            tx, ty = math.cos(a + rot) * rr * r, math.sin(a + rot) * rr * r
            dd = np.hypot(dx - tx, dy - ty)
            s = r * (0.16 if kind == "pep" else 0.15)
            m = inside & (dd < s)
            if kind == "pep":
                out[m] = PEP
                out[m & (dd > s * 0.75)] = PEP_D
            else:
                out[m] = CUC_D
                out[m & (dd < s * 0.8)] = CUC
                out[m & (dd < s * 0.45)] = CUC_L
        return out

    def splash(cx, cy, r, k):
        yy, xx = np.mgrid[0:128, 0:256]
        out = np.full((128, 256), -1, int)
        for i in range(10):
            a = i * 2 * math.pi / 10 + 0.3
            px, py = cx + math.cos(a) * r * (0.9 + 0.6 * k), cy + math.sin(a) * r * (0.9 + 0.6 * k)
            dd = np.hypot(xx + 0.5 - px, yy + 0.5 - py)
            out[dd < 3.2 * (1.2 - 0.5 * k)] = SAUCE if i % 3 else SAUCE_D
        return out

    frames = [  # (radius, rotation, squash, pieces, splash)
        (14, 0.0, 1.0, 0.0, 0), (21, 0.6, 0.95, 0.0, 0), (27, 1.2, 0.85, 0.0, 0.0), (29, 1.5, 0.7, 0.0, 0.3),
        (28, 1.6, 0.66, 0.15, 0.6), (27, 1.7, 0.62, 0.3, 0.8), (25, 1.8, 0.58, 0.48, 1.0), (22, 1.9, 0.52, 0.66, 1.2)]
    for i, (r, rot, sq, pc, sp) in enumerate(frames):
        x0, y0 = (i % 4) * 64, (i // 4) * 64
        cx, cy = x0 + 32, y0 + 32
        layer = disc(cx, cy, r, rot, sq, pc)
        if sp:
            s = splash(cx, cy, r, sp)
            layer = np.where(layer >= 0, layer, s)
        cell = (slice(y0, y0 + 64), slice(x0, x0 + 64))
        img[cell] = np.where(layer[cell] >= 0, layer[cell], T)
    im = Image.fromarray(img.astype(np.uint8), "P")
    pal = [255, 0, 33] + [int(c[i:i + 2], 16) for c in PIZZA_COLOURS for i in (1, 3, 5)]
    im.putpalette(pal + [0] * (768 - len(pal)))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


# entries 1-14 of CHI's palette (15 stays black: not drawn): crust, crust shadow, sauce, dark sauce, cheese, cheese
# highlight, pepperoni, its rim, cucumber, its pale seeds, its dark skin, basil; 13-14 spare
PIZZA_COLOURS = ["#e0a860", "#a86c30", "#d02818", "#901408", "#f8d850", "#fff4b0", "#b02020", "#701010", "#88c850",
                 "#e8f8c0", "#2c6818", "#307020", "#000000", "#000000"]


# -- 3-1 Commando 450 (Gauntlet: GAISHU; retired from 3-1 by T388, kept) ------------------------------------
#
# The black-market shower head (a "Commando 450"): ten thousand PSI. FF7's clip (entry 0, 11 frames, then YUFI's own
# slot 30) is lengthened to 25 frames for the close camera on him: he crouches to an invisible valve on the floor,
# cranks it round with both hands, full on, then springs back with his hands up in front of his face; and over by the
# enemies FF7's pillar of light comes up out of the floor as a pillar of water (the mesh recoloured, 0x1320) out of a
# ring of spray (the flame sheet recoloured).

PILLAR = 0x1320
COMMANDO_N = 25


def commando(kr: Kramer) -> dict[int, K.Clip]:
    ff7, _ = kr.rig.ff7("GAISHU", 0)
    F = yawed(kr.front0, -25)
    L = left_of(F)
    out = kr.rig.pose(30, 0)                                 # where YUFI's own slot 30 starts: the clip ends there

    def valve(f: float, crank: float) -> K.Pose:
        r = ff7[min(int(f), len(ff7) - 1)].root
        p = kr.stand(F, height=330, at=(r[0], r[2]), bow=48, width=140, step=90)
        wheel = np.array([p.root[0], -150.0, p.root[2]]) + F * 260
        a = crank * 2 * math.pi
        for s, ph in ((1, 0.0), (-1, math.pi)):
            spot = wheel + (L * math.cos(a + ph) + F * math.sin(a + ph)) * 85
            kr.hand(p, s, spot + UPV * 30, DOWNV * 0.6 + F * 0.3, pole=L * s + UPV * 0.4)
        kr.look(p, K.unit(wheel - p.joint(HEAD)), 0.8)
        return p

    def recoil(k: float, flail: float = 0.0) -> K.Pose:
        """Blown back by his own water pressure: leaning way back, one knee up, the arms flung over his head."""
        p = kr.stand(F, height=500 + 20 * k, bow=-26 * k, side=8 * flail, width=110, step=-90 * k)
        hip = p.joint(L_THIGH)
        kr.leg(p, 1, hip + F * 200 * k + DOWNV * (430 - 200 * k), F + UPV * 0.3, F * 0.6 + DOWNV * 0.6)
        for s_ in (1, -1):
            sh = p.joint(L_UPPER if s_ > 0 else R_UPPER)
            wave = math.sin(flail * 6 + s_)
            kr.hand(p, s_, sh + UPV * kr.arm * 0.8 + L * s_ * (160 + 60 * wave) - F * 120 * k,
                    UPV + L * s_ * 0.4, pole=-F + L * s_ * 0.5)
        kr.look(p, F + UPV * (0.4 * k))
        kr.tilt(p, 10 * math.sin(flail * 5))
        return p

    def pose(f: int) -> K.Pose:
        if f < 4:
            return mix(ff7[min(f, 10)], valve(f, 0.0), ramp(f, 0, 3))
        if f < 15:
            # three jerky wrenches, each one harder: the wheel jumps a quarter, a half, then all the way round
            turn = 0.25 * ramp(f, 4, 6) + 0.5 * ramp(f, 7, 9) + 1.25 * ramp(f, 10, 13)
            return valve(f, turn)
        if f < 18:
            return mix(valve(f, 2.0), recoil(1.0), ramp(f, 15, 16.5))            # WHOOSH: thrown back
        if f < 21:
            return recoil(1.0, (f - 18) / 3)
        return mix(recoil(1.0, 1.0), out, ramp(f, 21, 24))

    return {0: acted_clip(pose, COMMANDO_N, weapon=kr.stash(), about="commando 450: the valve, full blast")}


# -- 3-1 Double Dip (Gauntlet's file, GAISHU; T388) -----------------------------------------------------------
#
# The party-snack gag, on Cuban Rollers' held camera (0x73): a bowl of dip in his left hand, a chip in his right (both
# real props, drawn at the hands: kramer_snap_props.double_dip_apply). He dips, bites, looks left and right (nobody
# watching), plunges the bitten chip back in, crunches, and shrugs at us with both palms up: what? A click on the
# crunch and the short laugh on the shrug (the script's D8 cues). GAISHU's container is small (1,268 bytes): 38 frames,
# the legs still.

DIP_N = 38                                   # frames (15 a second): all GAISHU's 1,268-byte container holds
DIP_CRUNCH, DIP_SHRUG = 24, 29               # frames: the second bite, the shrug (the script's click and laugh)
CHIP_REACH = 170                             # the chip's tip from his right fist, to his left (kramer_snap_props.chip)


def double_dip(kr: Kramer) -> dict[int, K.Clip]:
    """3-1 Double Dip: sneaky party-snack gag inside GAISHU's tight 1,268-byte container.
    Anchored legs stay fixed to base_legs (zero skate, zero locks, huge byte savings for GAISHU's 1,268 B!)
    while the upper body plays out a hilarious curved dip, ecstatic crunch, guilty glance, shameless double-dip
    plunge, and big 'what?' shrug with smooth cushioned transitions."""
    ff7, _ = kr.rig.ff7("GAISHU", 0)
    F = flat(FOE)
    L = left_of(F)
    out = kr.rig.pose(30, 0)
    r0 = ff7[0].root
    ank_l = np.array([float(ff7[0].tip(L_SHIN)[0]), -float(ANKLE_H), float(ff7[0].tip(L_SHIN)[2])])
    ank_r = np.array([float(ff7[0].tip(R_SHIN)[0]), -float(ANKLE_H), float(ff7[0].tip(R_SHIN)[2])])
    feet = {"L": (ank_l, 0.0), "R": (ank_r, 0.0)}
    # Fixed planted lower body matching ff7[0] & slot 30 so unused/leg bones take ~1 bit/frame in GAISHU!
    base_legs = kr.stand(F, height=495.0, at=(r0[0], r0[2]), feet=feet, splay=10.0)
    active_upper = {WAIST, CHEST, HEAD, L_UPPER, L_FORE, L_HAND, R_UPPER, R_FORE, R_HAND}

    def copy_upper_only(src: K.Pose, dst: K.Pose, u: float) -> K.Pose:
        """Blend only the active upper-body bones between `src` and `dst`, keeping legs & unused bones fixed."""
        p = base_legs.copy()
        for b in active_upper:
            p.local[b] = K.slerp(src.local[b], dst.local[b], u)
        return p

    def act(f: float) -> K.Pose:
        # Casual party-snack setup (f=0..12) -> tense guilty glance (13..18) ->
        # ABRUPT MANIC DOUBLE-DIP FRENZY (deadpan_whip + rage_tremor at 19..25) ->
        # ABRUPT GUILTY MANIC WIDE-ARM JAZZ-HANDS SHRUG (deadpan_whip at 27..33)!
        dip1 = D.antic_pulse(f, 2.5, 4.0, 6.2, 9.2, antic=-0.16, over=1.06)
        bite1 = D.antic_pulse(f, 8.5, 9.5, 11.2, 13.4, antic=-0.10, over=1.08)
        look_l = D.antic_pulse(f, 12.2, 13.0, 14.5, 16.4, antic=-0.08, over=1.05)
        look_r = D.antic_pulse(f, 15.2, 16.0, 17.4, 18.8, antic=-0.08, over=1.05)
        # Abrupt manic double-dip plunge via deadpan_whip -> rabid crunch impact pulse!
        dip2_whip = D.deadpan_whip(f, 18.0, 20.6, 23.0, hold_amp=0.04, over=1.34, end=0.0) * (1.0 - D.ramp(f, 21.8, 23.4))
        bite2 = D.punch_impact_pulse(f, DIP_CRUNCH, antic_frames=1.8, snap_frames=1.4, settle_frames=3.2, antic=-0.20, over=1.24)
        shrug = D.deadpan_whip(f, DIP_SHRUG - 2.4, DIP_SHRUG + 0.4, DIP_SHRUG + 4.2, hold_amp=0.03, over=1.30, end=1.0)
        d1, d2 = max(0.0, dip1), max(0.0, dip2_whip)
        b1, b2 = max(0.0, bite1), max(0.0, bite2)
        sh = max(0.0, shrug)
        hunch = D.window(f, 12.0, 19.0, fade_in=1.5, fade_out=1.2)
        frenzy_w = D.window(f, 18.6, 25.8, fade_in=1.0, fade_out=1.4)
        jazz_w = D.window(f, DIP_SHRUG - 0.5, DIP_SHRUG + 4.0, fade_in=1.0, fade_out=1.5)
        lean = max(0.55 * d1, 1.15 * min(1.2, d2))
        p = base_legs.copy()
        kr.torso(
            p,
            F,
            bow=8.0 + 30.0 * lean + 15.0 * hunch - 17.0 * min(1.25, sh) - 8.0 * max(b1, b2),
            side=6.5 * (max(0.0, look_l) - max(0.0, look_r)) - 7.0 * min(1.0, sh),
            twist=16.0 * (max(0.0, look_l) - max(0.0, look_r)),
        )
        l_sh = p.joint(L_UPPER)
        bowl_hold = l_sh + DOWNV * (kr.arm * 0.56) + F * 165.0 - L * 25.0 + UPV * (18.0 * hunch)
        bowl_shrug = l_sh + F * 150.0 + L * 182.0 + UPV * (48.0 + 18.0 * math.sin(f * 2.4) * jazz_w)
        bowl = D.arc_lerp(bowl_hold, bowl_shrug, min(1.0, sh), L * 55.0 + DOWNV * 25.0)
        kr.hand(p, 1, bowl, K.unit(lerp(F - L * 0.25, F + UPV * 0.65 + L * 0.45, min(1.0, sh))),
                pole=DOWNV + L * 0.9, max_frac=0.89)
        dip_spot = bowl + UPV * 100.0 - L * (CHIP_REACH - 10.0)
        mouth = kr.face(p) + DOWNV * 55.0 + F * 35.0 - L * (CHIP_REACH - 50.0)
        r_sh = p.joint(R_UPPER)
        rest = r_sh + DOWNV * (kr.arm * 0.48) + F * 155.0 - L * 55.0
        shrug_r = r_sh + F * 150.0 - L * 182.0 + UPV * (48.0 - 18.0 * math.sin(f * 2.4) * jazz_w)
        dip_w = max(d1, min(1.0, d2))
        bite_w = max(b1, min(1.0, b2), hunch * 0.72)
        hand = D.arc_lerp(rest, dip_spot + UPV * (42.0 - 52.0 * min(1.0, d2)), min(1.0, dip_w), UPV * 55.0 - L * 30.0)
        hand = D.arc_lerp(hand, mouth, min(1.0, bite_w), F * 35.0 + UPV * 30.0)
        hand = D.arc_lerp(hand, shrug_r, min(1.0, sh), -L * 55.0 + UPV * 35.0)
        kr.hand(p, -1, hand, K.unit(lerp(L + F * 0.3, UPV * 0.75 - L * 0.5, min(1.0, sh))),
                pole=DOWNV - L * 0.9, max_frac=0.89)
        look = lerp(F + DOWNV * (0.55 * dip_w), L + F * 0.25, max(0.0, look_l))
        look = lerp(look, -L + F * 0.25, max(0.0, look_r))
        look = lerp(look, F + UPV * 0.18, min(1.0, sh))
        kr.look(p, look)
        kr.nod(p, 11.0 * b1 + 17.0 * min(1.0, b2) - 6.0 * min(1.0, sh))
        kr.tilt(p, 16.0 * min(1.0, sh) + 6.0 * (max(0.0, look_l) - max(0.0, look_r)))
        # Manic 15Hz double-dip frenzy tremor + guilty jazz-hands shiver (collars kept fixed for GAISHU 1,268 B!)
        if frenzy_w > 0.02:
            D.rage_tremor(p, f, F, L, amp=0.58 * frenzy_w, torso_deg=7.5, arm_deg=8.0, head_deg=2.2)
            p.local[L_COLLAR] = base_legs.local[L_COLLAR].copy()
            p.local[R_COLLAR] = base_legs.local[R_COLLAR].copy()
        if jazz_w > 0.02:
            D.rage_tremor(p, f, F, L, amp=0.45 * jazz_w, torso_deg=5.0, arm_deg=7.0, head_deg=1.8, seed=3)
            p.local[L_COLLAR] = base_legs.local[L_COLLAR].copy()
            p.local[R_COLLAR] = base_legs.local[R_COLLAR].copy()
        return p

    def pose(f: int) -> K.Pose:
        if f < 3:
            return copy_upper_only(ff7[0], act(f), D.ramp(f, 0.0, 2.5, D.ease_out))
        if f >= DIP_N - 6:
            # Smooth 6-frame upper-body return to slot 30 (zero pop, zero foot skate, tiny byte footprint!)
            return copy_upper_only(act(f), out, D.ramp(f, DIP_N - 6.0, DIP_N - 1.0, D.ease_in_out))
        return act(f)

    c = disney_clip(pose, DIP_N, overlap_scale=0.5, spring=0.06, exclude_overlap=(L_COLLAR, R_COLLAR),
                    fade_ends=2.0, about="double dip: sneaky dip, ecstatic crunch, guilty glance, shameless double-dip, shrug")
    return {0: K.Clip(c.body, [((0, 24000, 0), [(0, 0, 0)])], c.about)}


def water_spray(path: Path) -> Path:
    """GAISHU's 64 x 72 flame (the ring of blue fire round the enemies; index 1 the brightest, 15 the darkest, 0 not
    drawn) as a ring of spray: a bright foaming band at the bottom, jets of water going straight up out of it, thinning,
    breaking into drops at the top. mod/limits/kramer.toml recolours the row white and cyan. Indices only."""
    from PIL import Image
    w, h = 64, 72
    rng = np.random.default_rng(450)
    idx = np.zeros((h, w), np.uint8)
    foam = 58                                                        # the foam line: FF7's flame base is about here
    for y in range(foam, h):
        idx[y, :] = np.clip(1 + (y - foam) // 2 + rng.integers(0, 2, w), 1, 9)
    for x0 in range(0, w, 4):                                        # a jet every four texels, each its own height
        top = int(rng.integers(6, 34))
        x = x0 + int(rng.integers(0, 2))
        for y in range(top, foam):
            t = (foam - y) / (foam - top)                            # 0 at the foam, 1 at its top
            idx[y, x] = int(np.clip(1 + 7 * t, 1, 9))
            if t < 0.5 and x + 1 < w:
                idx[y, x + 1] = int(np.clip(3 + 8 * t, 1, 11))
        for _ in range(3):                                           # the drops it breaks into
            dy = top - int(rng.integers(2, 9))
            dx = x + int(rng.integers(-1, 2))
            if 0 <= dy < h and 0 <= dx < w:
                idx[dy, dx] = int(rng.integers(3, 8))
    im = Image.fromarray(idx, "P")
    im.putpalette([0, 8, 0] + [v for i in range(15) for v in (int(255 - 16 * i), int(255 - 12 * i), 255)] + [0] * 3 * 240)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


# -- 3-2 Da Vinci's Sleep (Doom of the Living: SEIJA) ---------------------------------------------------------
#
# A continuous sleepwalking performance, real alarm and pillow, and a failed
# attempt to smother the clock. The clock returns as a ringing hat. Native
# fifteen-hit damage jobs remain; random poses, teleports and glare do not.

def da_vinci(kr: Kramer) -> dict[int, K.Clip]:
    from kramer_sleep import performance
    return performance(kr)


# -- 4-1 The Kramer (All Creation: SHINRA) ---------------------------------------------------------------------
#
# The portrait an art student painted of him, which everybody finds hideous and he finds magnificent. FF7's clip
# (entry 0, 111 frames; the same as Clear Tranquil's: the camera close on him in the dark 18-45, the disc in front of
# the camera about 48, the purple cloud, the disc from the side and the beam out of it 90-120): he slicks his hair back
# with both hands; stands tall, then flings both arms wide, parting curtains; then stands beside it with his arms
# folded and his chin up while it fires. The disc (mesh 0x9044) is the portrait in a gilt frame: the hair, the long
# face, and two eyes glowing white; the cloud that fills the screen is red velvet (the sheet recoloured): the curtains.

PORTRAIT = 0x9044                    # the great disc: a shallow cone 9,000 across (0x89b0 is a glow on the floor)


def the_kramer(kr: Kramer) -> dict[int, K.Clip]:
    ff7, _ = kr.rig.ff7("SHINRA", 0)
    n = len(ff7)
    F = yawed(kr.front0, -15)
    L = left_of(F)

    def at(f: int) -> tuple[float, float]:
        r = ff7[min(f, n - 1)].root
        return r[0], r[2]

    def slick(f: int, k: float) -> K.Pose:
        p = kr.stand(F, at=at(f), bow=-4)
        top = p.joint(HEAD) + UPV * 150
        for s in (1, -1):
            w = top + F * (80 - 200 * k) + L * s * 60 + DOWNV * 40 * k
            kr.hand(p, s, w, -F * 0.6 + UPV * 0.4, pole=L * s + UPV * 0.5)
        kr.nod(p, -10 * k)
        return p

    def cord(f: int, pull: float, dip: float = 0.0) -> K.Pose:
        """The right fist on the curtain cord: up high at pull 0, yanked down to his hip at 1, his knees and his
        head going with it; the left hand on his hip, the elbow out: so proud."""
        p = kr.stand(F, at=at(f), height=505 - 45 * dip, bow=-6 + 16 * dip, side=-8 * dip, width=125)
        sh = p.joint(R_UPPER)
        top = sh + UPV * kr.arm * 0.95 + F * 40 - L * 90
        low = sh + UPV * 10 + F * 230 - L * 110
        kr.hand(p, -1, lerp(top, low, pull), K.unit(UPV * 0.2 - L), pole=-L + DOWNV * 0.3)
        hip = p.joint(L_UPPER) + DOWNV * 260 + L * 90 + F * 10
        kr.hand(p, 1, hip, DOWNV - L * 0.4, pole=L + DOWNV * 0.2 - F * 0.4)
        kr.look(p, F + UPV * (0.5 - 0.6 * pull))
        kr.nod(p, 14 * dip)
        return p

    def present(f: int, k: float) -> K.Pose:
        """Let go of the cord and fling both arms wide at the picture: ta-da."""
        p = kr.stand(F, at=at(f), bow=-10 * k, width=125)
        for side in (1, -1):
            sh = p.joint(L_UPPER if side > 0 else R_UPPER)
            w = sh + L * side * kr.arm * (0.3 + 0.6 * k) + F * kr.arm * 0.4 + UPV * (60 + 140 * k)
            kr.hand(p, side, w, L * side + UPV * 0.4, pole=DOWNV + L * side * 0.4)
        kr.look(p, F + UPV * 0.25)
        return p

    def proud(f: int, nod: float = 0.0) -> K.Pose:
        p = kr.stand(yawed(F, 20), at=at(f), bow=-8, width=100)
        c = kr.chest(p)
        G = kr.facing(p)
        Lg = left_of(G)
        kr.hand(p, -1, c + G * 70 + Lg * 70 + DOWNV * 30, Lg, pole=DOWNV - Lg)     # arms folded
        kr.hand(p, 1, c + G * 50 - Lg * 70 + DOWNV * 60, -Lg, pole=DOWNV + Lg)
        kr.look(p, G + UPV * 0.25)
        kr.nod(p, -6 + 5 * nod)
        return p

    def fuss(f: int) -> K.Pose:
        """Two fast, jerky slicks of the hair, a twitch of the head between them."""
        k = ramp(f, 4, 6) - ramp(f, 7, 8) + ramp(f, 8, 10) - ramp(f, 11, 12) * 0.2
        p = slick(f, k)
        kr.tilt(p, 12 * bump(f, 7.5, 1, 1) - 8 * bump(f, 11, 1, 1))
        return p

    def pose(f: int) -> K.Pose:
        if f < 4:
            return mix(ff7[f], slick(f, 0.0), ramp(f, 0, 3))
        if f < 13:
            return fuss(f)
        if f < 17:
            return mix(fuss(12), cord(f, 0.0), ramp(f, 13, 15))          # the hand shoots up to the cord
        if f < 22:
            t = ramp(f, 17, 20)                                         # YANK: all of him goes with it
            return cord(f, t, dip=t * (1 - 0.5 * ramp(f, 20, 22)))
        if f < 34:
            tug = bump(f, 27, 1.5, 2.0)                                 # one more tug, for luck
            return cord(f, 1.0 - 0.25 * bump(f, 25.5, 1, 1) + 0.0 * tug, dip=0.5 + 0.5 * tug)
        if f < 40:
            return mix(cord(f, 1.0, dip=0.5), present(f, 0.0), ramp(f, 34, 38))
        if f < 50:
            return present(f, ramp(f, 40, 44))
        if f < 58:
            return mix(present(f, 1.0), proud(f), ramp(f, 50, 56))
        return proud(f, math.sin((f - 58) * 0.3))

    return {0: acted_clip(pose, n, weapon=kr.stash(), about="the kramer: the hair, the curtain cord, the portrait")}


def portrait() -> dict:
    """SHINRA's great disc (0x9044: a shallow cone about 9,000 across, its point up, 5,508 bytes; it faces the camera
    full-screen, then is seen from the side as the beam comes out of it) as the portrait, flat in the rim's plane
    inside a gilt ring that the effect stretches into the beam: a gilt frame, a dark ground, his jacket and collar, the long face (no features but the
    eyes), the tall brush of hair, and two eyes glowing white. Not a likeness: the hair, the length of the face and
    the glare are the joke."""
    from fs7 import battlemodel as bm
    like = next(m for o, _, m in K.effect_meshes("SHINRA") if o == PORTRAIT)
    GOLD, GOLD_D, GROUND, JACKET, SHIRT, SKIN, SKIN_D, HAIR, EYE = (
        (220, 170, 60), (150, 100, 30), (40, 28, 30), (120, 60, 34), (210, 200, 170), (226, 172, 132), (186, 128, 96),
        (60, 34, 24), (255, 255, 255))
    PUPIL, LIPS, MOUTH, TAG, STRING = (16, 12, 12), (200, 60, 70), (60, 8, 16), (250, 248, 236), (250, 214, 90)
    s = []
    s.append(K.rect(GOLD_D, -660, -940, 660, 940))                     # the frame, its shadow edge
    s.append(K.rect(GOLD, -620, -900, 620, 900))
    s.append(K.rect(GROUND, -520, -800, 520, 800))                     # the canvas
    s.append(K.rect(JACKET, -480, -800, 480, -470))                                    # shoulders
    s.append(K.rect(SHIRT, -100, -800, 100, -470))                                     # the shirt
    s.append(K.rect(SKIN_D, -90, -520, 90, -330))                                      # the neck
    s.append(K.rect(SKIN, -220, -400, 220, 200))                                       # the long face, lower
    s.append(K.rect(SKIN, -240, 200, 240, 430))                                        # and upper
    s.append(K.rect(HAIR, -270, 380, 290, 860))                                        # the brush of hair, way up
    s.append(K.rect(HAIR, -200, 300, -50, 345))                        # the brows, hoisted high: so proud
    s.append(K.rect(HAIR, 50, 320, 200, 365))
    s.append(K.rect(EYE, -200, 160, -50, 270))                         # the eyes, big and white
    s.append(K.rect(EYE, 50, 160, 200, 270))
    s.append(K.rect(PUPIL, -110, 170, -50, 255))                       # looking sideways, shifty
    s.append(K.rect(PUPIL, 140, 170, 200, 255))
    s.append((SKIN_D, [(-45, 0), (45, 0), (30, 130), (-30, 130)]))     # the nose
    s.append((LIPS, [(-120, -150), (-60, -60), (60, -60), (120, -150)]))   # the pucker: lips pushed out
    s.append((LIPS, [(-120, -150), (120, -150), (60, -240), (-60, -240)]))
    s.append(K.rect(MOUTH, -40, -190, 40, -110))                       # the hole the spit comes out of
    # the price tag tied to the frame's lower corner: a white card on a string, a black eyelet, a red price line
    s.append(K.rect(STRING, 500, -640, 540, -540))
    s.append(K.rect(TAG, 340, -900, 640, -640))
    s.append(K.rect(PUPIL, 480, -700, 540, -660))
    s.append(K.rect(LIPS, 380, -840, 600, -790))
    # The effect grows the disc, spins it about its axis (y) and, for the beam, stretches it along that axis towards
    # the enemies (the point's side, -y). So the card lies in the plane of the rim (y = 0, stacked a unit apart: the
    # stretch spreads any gap along the beam), and a hollow tube round it, open at both ends, carries the beam: seen
    # end on it is a round gilt frame round the portrait, stretched it is the beam coming out of the canvas.
    # Coplanar layers don't work at this size: the PS1 sorts each polygon by its own middle's depth, so as the disc
    # turns, a big frame quad sorts in front of the small face quads on it (seen: a gold card). So the design is
    # painted on a grid and cut into rectangles that never overlap (`mosaic`), all in the rim's plane, each drawn
    # once per face (the PS1 culls the face turned away).
    verts, polys, index = [], [], {}
    # The spit comes first: SHINRA's disc job (0x1E8, steps 45-48) morphs the mesh's first 122 vertices from a table
    # at 0xA5C8 to one at 0xA998 (FF7: the disc pulled out along -y into the beam), 3/4 of the way. Our tables
    # (`portrait_morph`) leave the card where it is and fling the gobs of spit out of the mouth instead.
    mx, mz = PORTRAIT_TURN(0, SPIT_V * PORTRAIT_SCALE)
    n = 4
    flung = []
    for k, ((y0, y1, r), (f0, f1, fr)) in enumerate(zip(SPIT_GOBS, SPIT_FLUNG)):
        base = len(verts)
        for i in range(n):
            a = 2 * math.pi * (i + 0.5) / n
            for y, fy in ((y0, f0), (y1, f1)):
                verts.append((int(round(mx + r * math.cos(a))), -2 - y, int(round(mz + r * math.sin(a)))))
                flung.append((int(round(mx + fr * math.cos(a))), -2 - fy, int(round(mz + fr * math.sin(a)))))
        for i in range(n):
            a0, a1, b0, b1 = base + 2 * i, base + 2 * ((i + 1) % n), base + 2 * i + 1, base + 2 * ((i + 1) % n) + 1
            c0, c1 = SPIT[i % 2], SPIT[(i + 1) % 2]
            for q in ((a0, a1, b0, b1), (a1, a0, b1, b0))[:SPIT_SIDES]:
                polys.append(bm.Poly("cq", q, rgb=(c0, c1, c0, c1), code=0x38))

    def vert(x, y, z):                               # the mosaic's rectangles share their corners
        key = (int(round(x)), int(round(y)), int(round(z)))
        if key not in index:
            index[key] = len(verts)
            verts.append(key)
        return index[key]
    for u0, v0, u1, v1, col in mosaic(s, PORTRAIT_GRID):
        c = [vert(x, 0, z) for x, z in (PORTRAIT_TURN(u * PORTRAIT_SCALE, v * PORTRAIT_SCALE)
                                         for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1)))]
        q = (c[0], c[1], c[3], c[2])
        for w in (q, (q[1], q[0], q[3], q[2])):
            polys.append(bm.Poly("cq", w, rgb=(tuple(col),) * 4, code=0x38))
    m = bm.Mesh(verts, polys, like.pages)
    raw = m.encode()
    return {"hex": raw.hex(), "vertices": len(verts), "polygons": len(polys), "bytes": len(raw),
            "about": "The Kramer: the portrait across the great disc; the gobs of spit at its mouth",
            "morph": (verts, flung)}


def portrait_morph(morph) -> tuple[bytes, bytes]:
    """SHINRA's two 122-vertex morph tables (0xA5C8 from, 0xA998 to) for `portrait()`: every vertex stays put but
    the spit's, which lands where SPIT_FLUNG says (the job stops 3/4 of the way, so the target is overshot 4/3)."""
    verts, flung = morph
    assert len(verts) >= 122
    a = [tuple(v) for v in verts[:122]]
    b = list(a)
    for i, f in enumerate(flung):
        b[i] = tuple(int(round(a[i][j] + (f[j] - a[i][j]) * 4 / 3)) for j in range(3))
    pack = lambda vs: b"".join(struct.pack("<4h", *v, 0) for v in vs)   # noqa: E731
    return pack(a), pack(b)


def mosaic(shapes, grid: tuple[int, int]) -> list[tuple[float, float, float, float, tuple]]:
    """Paint `shapes` ((colour, convex polygon in (u, v)), later on top) on a grid of cells over their extent, then cut
    the picture into rectangles of one colour that never overlap: runs along each row, merged down the rows where a
    run below matches. Returns (u0, v0, u1, v1, colour)."""
    pts = np.array([q for _, poly in shapes for q in poly], float)
    (ulo, vlo), (uhi, vhi) = pts.min(0), pts.max(0)
    nu, nv = grid
    du, dv = (uhi - ulo) / nu, (vhi - vlo) / nv
    pic = [[None] * nu for _ in range(nv)]

    def inside(poly, u, v):
        sgn = 0
        for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1]):
            c = (bx - ax) * (v - ay) - (by - ay) * (u - ax)
            if c and sgn and (c > 0) != (sgn > 0):
                return False
            sgn = sgn or c
        return True
    for j in range(nv):
        for i in range(nu):
            u, v = ulo + (i + 0.5) * du, vlo + (j + 0.5) * dv
            for col, poly in shapes:
                if inside(list(poly), u, v):
                    pic[j][i] = tuple(col)
    open_: dict[tuple, list] = {}                    # (i0, i1, colour) -> [j0, j1] still growing down
    rects = []
    for j in range(nv + 1):
        runs = []
        if j < nv:
            i = 0
            while i < nu:
                k = i
                while k + 1 < nu and pic[j][k + 1] == pic[j][i]:
                    k += 1
                if pic[j][i] is not None:
                    runs.append((i, k + 1, pic[j][i]))
                i = k + 1
        nxt = {}
        for r in runs:
            if r in open_:
                nxt[r] = [open_[r][0], j + 1]
            else:
                nxt[r] = [j, j + 1]
        for r, (j0, j1) in open_.items():
            if r not in nxt:
                rects.append((ulo + r[0] * du, vlo + j0 * dv, ulo + r[1] * du, vlo + j1 * dv, r[2]))
        open_ = nxt
    return rects


PORTRAIT_GRID = (34, 48)              # cells across and down the card (its rectangles must fit the disc's 5,508 bytes)
PORTRAIT_SCALE = 0.45                 # the card 850 tall: whole on the screen when the disc is at its biggest
SPIT_V = -150                         # the mouth on the card (v)
SPIT_GOBS = [(0, 30, 30), (0, 24, 26), (0, 18, 22), (0, 12, 18)]          # at rest: (from, to, radius) along -y
SPIT_FLUNG = [(200, 2800, 150), (3400, 5800, 200), (6400, 8600, 250), (9400, 11400, 300)]   # flung at the foes
SPIT = [(230, 246, 255), (150, 200, 235)]
SPIT_SIDES = 2
PORTRAIT_TURN = lambda u, v: (u, v)   # noqa: E731  the card's (u, v) on the disc's plane (x, z): v up the screen


# -- 4-1 The Entrance (All Creation: SHINRA; T390, replaces The Kramer, whose recipe above is kept) --------------
#
# His signature: the door bangs open and he slides in sideways, flicks his hair, and his arrival flattens every foe.
# FF7's clip (entry 0, 111 frames: the banner close-up to about 13; the camera close on him in the dark 14-45, Yuffie
# stepped forward to z = -500; the disc grows in front of him at 45-52; the wide shots and the beam 55-111). A real
# door in its frame stands beside him (kramer_snap_props.the_entrance_apply: drawn at his floor spot, shut until the
# bang, then flung open); in the banner shot he scurries behind it; BANG, he skids out sideways, leaning back, arms
# flung up; the hair flick; he straightens up and smooths his hair. The disc is that doorway (`doorway`): the frame,
# the blinding light, his silhouette mid-slide; the beam is the shockwave out of it, rings flung at the foes. In the
# wide shots he looks left, right, palms up: what's going on?

DOOR_X, DOOR_Z = 210, -400             # the doorway's middle (his actor frame; FF7's root stands at about z = -500)
DOOR_W, DOOR_H = 420, 1180             # the opening
DOOR_BANG = 15                         # the master step / clip frame the door flies open (the dark close shot)
ENTRANCE_HOME = (0.0, -520.0)          # where his skid ends (x, z): FF7's root in the close shots


def the_entrance(kr: Kramer) -> dict[int, K.Clip]:
    """4-1 The Entrance: eager hand-rub & sly glance -> coil behind the door -> BANG! explosive airborne burst
    through the doorway into a rubber-limbed heel-brake stop & whiplash overshoot -> iconic tall hair-flick & torso
    pop -> double hair-smooth -> proud lapel tugs -> baffled 'what happened?' comedy -> smooth return.
    (Keeps settled legs constant during wide shots 34..103 so SHINRA fits cleanly inside 3,888 bytes!)"""
    ff7, _ = kr.rig.ff7("SHINRA", 0)
    n = len(ff7)
    F = flat(FOE)
    L = left_of(F)
    hx, hz = ENTRANCE_HOME
    hide = (DOOR_X, DOOR_Z + 260.0)
    sill = (DOOR_X - 30.0, DOOR_Z - 115.0)
    start_l = np.array([float(ff7[0].tip(L_SHIN)[0]), -float(ANKLE_H), float(ff7[0].tip(L_SHIN)[2])])
    start_r = np.array([float(ff7[0].tip(R_SHIN)[0]), -float(ANKLE_H), float(ff7[0].tip(R_SHIN)[2])])
    hide_l = np.array([hide[0] + 85.0, -ANKLE_H, hide[1] - 20.0])
    hide_r = np.array([hide[0] - 85.0, -ANKLE_H, hide[1] + 25.0])
    stop_l = np.array([hx + 122.0, -ANKLE_H, hz - 32.0])
    stop_r = np.array([hx - 118.0, -ANKLE_H, hz + 36.0])
    home_l = np.array([hx + 102.0, -ANKLE_H, hz - 12.0])
    home_r = np.array([hx - 102.0, -ANKLE_H, hz + 14.0])
    # Pre-solved fixed cool-guy stance & relaxed-arms poses at ENTRANCE_HOME (saves ~900 bytes in SHINRA!)
    cool_legs = kr.stand(F, height=512.0, at=(hx, hz), feet={"L": (home_l, 0.0), "R": (home_r, 0.0)}, splay=12.0)
    cool_arms = cool_legs.copy()
    for _s in (1, -1):
        _sh = cool_arms.joint(L_UPPER if _s > 0 else R_UPPER)
        kr.hand(cool_arms, _s, _sh + DOWNV * (kr.arm * 0.84) + L * _s * 65.0 + F * 20.0, DOWNV,
                pole=DOWNV + L * _s * 0.65)
    l_arm_bones = (L_UPPER, L_FORE, L_HAND)
    r_arm_bones = (R_UPPER, R_FORE, R_HAND)

    def scurry(f: float) -> K.Pose:
        t_hop = D.ramp(f, 11.2, 13.5, D.smootherstep)
        r0 = ff7[0].root
        if f < 11.5:
            hop = 16.0 * abs(math.sin(f * 1.45))
            feet = {"L": (start_l, 0.0), "R": (start_r, 0.0)}
            p = kr.stand(F, height=478.0 + hop, at=(r0[0], r0[2]), bow=18.0, feet=feet, splay=10.0)
            c = kr.chest(p) + F * 112.0 + DOWNV * 24.0
            r = math.sin(f * 2.1)
            kr.hand(p, -1, c - L * 20.0 + UPV * (26.0 * r), UPV * 0.7 + F * 0.4 + L * 0.3, pole=DOWNV - L * 0.85)
            kr.hand(p, 1, c + L * 20.0 - UPV * (26.0 * r), UPV * 0.7 + F * 0.4 - L * 0.3, pole=DOWNV + L * 0.85)
            glance = D.antic_pulse(f, 4.5, 5.8, 7.8, 10.5, antic=-0.10, over=1.06)
            kr.look(p, lerp(F + UPV * 0.1, L + F * 0.25, max(0.0, glance)))
            kr.tilt(p, 8.0 * (1.0 - max(0.0, glance)))
            return p
        l_pos, l_lift = kramer_step(start_l, hide_l, f, 11.2, 13.4, lift=115.0)
        r_pos, r_lift = kramer_step(start_r, hide_r, f, 11.2, 13.4, lift=115.0)
        x = r0[0] * (1.0 - t_hop) + hide[0] * t_hop
        z = r0[2] * (1.0 - t_hop) + hide[1] * t_hop
        coil = D.ramp(f, 13.0, 14.5, D.ease_out)
        # Lift arms smoothly toward launch readiness at f=14 so f=15 doorway burst has zero pop!
        launch_prep = D.ramp(f, 13.2, 14.8)
        p = kr.stand(F, height=485.0 - 85.0 * coil, at=(x, z), bow=18.0 + 14.0 * coil, side=-8.0 * coil,
                     feet={"L": (l_pos, l_lift), "R": (r_pos, r_lift)}, splay=12.0)
        for s in (1, -1):
            sh = p.joint(L_UPPER if s > 0 else R_UPPER)
            lo_a = sh + F * 135.0 + DOWNV * 75.0 + L * s * 75.0
            hi_a = sh + UPV * 65.0 + L * s * 135.0 + F * 85.0
            kr.hand(p, s, lerp(lo_a, hi_a, launch_prep), F + L * s * 0.4 + UPV * (0.5 * launch_prep),
                    pole=DOWNV + L * s * 0.8)
        kr.look(p, F - L * 0.2)
        return p

    def burst_and_skid(f: float) -> K.Pose:
        """ICONIC EXPLOSIVE SLAPSTICK (f=15..26): blistering doorway burst (deadpan_whip) -> violent skid-brake
        heel-slide with full torso whip-back (recoil_knockback) + chaotic limb-flailing balance save (cursed_spasm)!"""
        if f < 19.0:
            u1 = D.deadpan_whip(f, DOOR_BANG - 0.5, DOOR_BANG + 1.8, DOOR_BANG + 3.5, hold_amp=0.02, over=1.12, end=1.0)
            u2 = D.ramp(f, DOOR_BANG + 1.0, 19.0, D.ease_out)
            pos_mid = lerp(hide, sill, min(1.0, max(0.0, u1)))
            x, z = lerp(pos_mid, (hx + 45.0, hz), u2)
            p = kr.stance.copy()
            p.root = np.array([x, -500.0 - 52.0 * math.sin(math.pi * (f - 14.5) / 4.8), z], float)
            p.local[0] = np.eye(3)
            u_lean = min(1.22, max(0.0, u1))
            kr.torso(p, F, bow=-18.0 * u_lean, side=26.0 * u_lean, twist=-16.0 * u_lean)
            hip_r, hip_l = p.joint(R_THIGH), p.joint(L_THIGH)
            r_ank = lerp(hip_r + DOWNV * 225.0 - L * 115.0 + F * 85.0, stop_r + UPV * 95.0, D.ramp(f, 16.5, 19.0))
            r_ank[1] = min(r_ank[1], -165.0)
            l_ank = hip_l + DOWNV * 195.0 + L * 140.0 - F * 45.0
            l_ank[1] = min(l_ank[1], -170.0)
            kr.leg(p, -1, r_ank, F - L * 0.35, yawed(F, -14.0), lift=1.0, max_frac=0.95)
            kr.leg(p, 1, l_ank, F + L * 0.4, yawed(F, 14.0), lift=1.0, max_frac=0.95)
            wm = (f - 15.0) * 1.2
            arm_up = D.ramp(f, 14.5, 16.6)
            for s in (1, -1):
                sh = p.joint(L_UPPER if s > 0 else R_UPPER)
                ang = wm + (0.0 if s > 0 else 2.2)
                w = sh + UPV * (kr.arm * (0.28 + 0.36 * arm_up) + 42.0 * math.sin(ang) * arm_up) + L * s * (kr.arm * 0.54) + F * (55.0 * math.cos(ang))
                kr.hand(p, s, w, UPV + L * s * 0.55, pole=DOWNV + L * s * 0.85, max_frac=0.87)
            kr.look(p, F + L * 0.35 + UPV * 0.14)
            kr.tilt(p, -13.0 * min(1.0, u_lean))
            D.cursed_spasm(p, f, F, L, amp=0.58 * D.ramp(f, 15.0, 16.8), freq=1.85, head_deg=2.0)
            p.local[L_COLLAR] = kr.stance.local[L_COLLAR].copy()
            p.local[R_COLLAR] = kr.stance.local[R_COLLAR].copy()
            return p
        l_start = np.array([hx + 185.0, -175.0, hz - 35.0])
        if f < 22.0:
            u_l = D.ramp(f, 19.0, 22.0, D.ease_in)
            l_pos = l_start * (1.0 - u_l) + stop_l * u_l
            l_lift = 1.0 - u_l
        else:
            l_pos, l_lift = stop_l, 0.0
        feet = {"L": (l_pos, l_lift), "R": (stop_r, 0.0)}
        brake = D.antic_pulse(f, 18.5, 20.5, 23.2, 26.5, antic=-0.92, over=0.62)
        reb = D.spring_rebound(f - 21.5, freq=0.9, decay=0.32, duration=6.0)
        x_slide = lerp(hx + 36.0, hx - 24.0, D.ramp(f, 19.0, 22.5, D.ease_out)) + 24.0 * D.ramp(f, 22.5, 26.0)
        h = 468.0 - 88.0 * max(0.0, -brake) + 32.0 * max(0.0, brake) - 18.0 * reb
        lean_side = 26.0 * (1.0 - D.ramp(f, 19.0, 22.8, D.ease_out)) - 12.0 * max(0.0, brake)
        bow = -18.0 * (1.0 - D.ramp(f, 19.0, 22.0)) + 18.0 * max(0.0, brake)
        p = kr.stand(F, height=h, at=(x_slide, hz), bow=bow, side=lean_side, twist=-14.0 * (1.0 - D.ramp(f, 19.0, 23.5)),
                     feet=feet, splay=14.0)
        wm = (f - 15.0) * 1.15
        damp = 1.0 - D.ramp(f, 22.5, 26.2)
        for s in (1, -1):
            sh = p.joint(L_UPPER if s > 0 else R_UPPER)
            ang = wm + (0.0 if s > 0 else 2.2)
            w = sh + UPV * (kr.arm * (0.58 * damp + 0.14) + 38.0 * math.sin(ang) * damp) + L * s * (kr.arm * 0.54) + F * 62.0
            kr.hand(p, s, w, UPV * (0.7 + 0.3 * damp) + L * s * 0.55, pole=DOWNV + L * s * 0.85, max_frac=0.87)
        kr.look(p, F + UPV * 0.12 + L * (0.25 * damp))
        # Violent heel-brake full torso whip-back + chaotic limb-flailing balance save (zero skate, zero collar bloat!)
        D.recoil_knockback(p, f, 18.8, 7.2, F, L, back_deg=26.0, twist_deg=18.0, arm_flail=20.0)
        D.cursed_spasm(p, f, F, L, amp=0.68 * D.window(f, 18.8, 26.0, fade_in=1.0, fade_out=2.0), freq=1.9, head_deg=2.2)
        p.local[L_COLLAR] = kr.stance.local[L_COLLAR].copy()
        p.local[R_COLLAR] = kr.stance.local[R_COLLAR].copy()
        return p

    def settled_feet(f: float) -> dict[str, tuple[np.ndarray, float]]:
        return {
            "L": kramer_step(stop_l, home_l, f, 27.0, 30.2, lift=100.0),
            "R": kramer_step(stop_r, home_r, f, 29.0, 32.2, lift=100.0),
        }

    def flick(f: float) -> K.Pose:
        """ABRUPT deadpan_whip snap out of chaotic balance save into the legendary cocky hair-flick & torso pop!"""
        pop = D.deadpan_whip(f, 26.8, 29.6, 33.5, hold_amp=-0.16, over=1.28, end=1.0)
        pc = max(0.0, pop)
        feet = settled_feet(f)
        h = 512.0 - 42.0 * max(0.0, -pop) + 36.0 * min(1.2, pc)
        p = kr.stand(F, height=h, at=(hx, hz), bow=-4.0 - 15.0 * min(1.2, pc) + 10.0 * max(0.0, -pop),
                     side=7.0 * min(1.0, pc), feet=feet, splay=12.0)
        top = p.joint(HEAD) + UPV * 115.0
        sweep = D.ramp(f, 27.5, 31.2, D.ease_out_back)
        rw = D.arc_lerp(top + F * 155.0 - L * 45.0, top - F * 105.0 - L * 65.0, min(1.0, max(0.0, sweep)),
                        UPV * 55.0 - L * 40.0)
        kr.hand(p, -1, rw, UPV * 0.35 - F * 0.85, pole=-L + UPV * 0.45)
        kr.hand(p, 1, p.joint(L_UPPER) + DOWNV * 215.0 + L * 82.0 + F * 20.0, DOWNV - L * 0.2,
                pole=L + DOWNV * 0.25)
        kr.nod(p, -22.0 * min(1.1, pc) + 8.0 * max(0.0, -pop))
        kr.tilt(p, 17.0 * min(1.1, pc))
        return p

    def smooth(f: float) -> K.Pose:
        s1 = D.antic_pulse(f, 33.0, 34.2, 36.5, 38.8, antic=-0.12, over=1.08)
        s2 = D.antic_pulse(f, 38.0, 39.2, 41.5, 44.0, antic=-0.12, over=1.08)
        k = max(0.0, s1) + max(0.0, s2)
        p = cool_legs.copy()
        kr.torso(p, F, bow=-6.0 - 6.0 * k, side=5.0 * math.sin((f - 34.0) * 0.6))
        top = p.joint(HEAD) + UPV * 125.0
        for s in (1, -1):
            w = D.arc_lerp(top + F * 85.0 + L * s * 68.0, top - F * 110.0 + L * s * 72.0 + DOWNV * 35.0,
                           min(1.0, k), UPV * 35.0 + L * s * 25.0)
            kr.hand(p, s, w, -F * 0.6 + UPV * 0.4, pole=L * s + UPV * 0.5)
        kr.nod(p, -9.0 * k)
        kr.tilt(p, 6.0 * math.sin((f - 34.0) * 0.55))
        return p

    def lapels(f: float) -> K.Pose:
        tug = max(0.0, D.antic_pulse(f, 45.5, 46.8, 48.8, 51.0, antic=-0.14, over=1.10)) + max(
            0.0, D.antic_pulse(f, 50.2, 51.5, 53.4, 55.8, antic=-0.14, over=1.10))
        p = cool_legs.copy()
        kr.torso(p, F, bow=-10.0 - 5.0 * tug)
        c = kr.chest(p)
        for s in (1, -1):
            kr.hand(p, s, c + L * s * 86.0 + DOWNV * (15.0 + 58.0 * tug) + F * 48.0, DOWNV, pole=L * s + DOWNV * 0.35)
        kr.look(p, F + UPV * (0.28 + 0.08 * tug))
        return p

    def baffled(f: float) -> K.Pose:
        look_l = max(0.0, D.antic_pulse(f, 57.5, 59.0, 62.5, 67.5, antic=-0.10, over=1.08))
        look_r = max(0.0, D.antic_pulse(f, 67.0, 68.5, 72.5, 77.5, antic=-0.10, over=1.08))
        shrug = D.antic_pulse(f, 79.0, 81.8, 86.0, 94.0, antic=-0.22, over=1.15)
        sh_pos, sh_ant = max(0.0, shrug), max(0.0, -shrug)
        pat = max(0.0, D.antic_pulse(f, 92.5, 95.0, 98.5, 103.8, antic=-0.10, over=1.05))
        p = cool_legs.copy()
        kr.torso(p, F, bow=-4.0 + 12.0 * sh_ant - 10.0 * sh_pos,
                 side=5.5 * (look_l - look_r) - 6.0 * sh_pos,
                 twist=16.0 * (look_l - look_r))
        # Subtle alive chest breath without moving collars/shoulders on idle frames (fits SHINRA's 3,888 B budget!)
        p.turn(CHEST, L, -2.2 * D.breath_wave(f, period=26.0))
        if sh_pos > 1e-3:
            for s in (1, -1):
                sh_j = p.joint(L_UPPER if s > 0 else R_UPPER)
                rest = sh_j + DOWNV * (kr.arm * 0.84) + L * s * 65.0 + F * 20.0
                up = sh_j + DOWNV * 95.0 + F * 165.0 + L * s * 185.0 + UPV * (35.0 * sh_pos)
                w = D.arc_lerp(rest, up, min(1.0, sh_pos), L * s * 55.0 + F * 35.0)
                kr.hand(p, s, w, K.unit(lerp(DOWNV, F + UPV * 0.8 + L * s * 0.45, min(1.0, sh_pos))),
                        pole=DOWNV + L * s * 0.65)
        else:
            # Keep idle arms riding cleanly in relaxed local pose (saves ~550 B in SHINRA while torso/head act!)
            for b in l_arm_bones:
                p.local[b] = cool_arms.local[b].copy()
            if pat > 1e-3:
                sh_r = p.joint(R_UPPER)
                rest_r = sh_r + DOWNV * (kr.arm * 0.84) - L * 65.0 + F * 20.0
                w = D.arc_lerp(rest_r, p.joint(HEAD) + UPV * 115.0 + F * 25.0 - L * 20.0, min(1.0, pat),
                               -L * 55.0 + UPV * 40.0)
                kr.hand(p, -1, w, K.unit(lerp(DOWNV, -F * 0.5 + UPV * 0.5, min(1.0, pat))),
                        pole=DOWNV - L * 0.65)
            else:
                for b in r_arm_bones:
                    p.local[b] = cool_arms.local[b].copy()
        look = lerp(lerp(F, L + F * 0.35, look_l), -L + F * 0.35, look_r)
        kr.look(p, look + UPV * (0.08 + 0.14 * sh_pos))
        kr.tilt(p, 15.0 * min(1.0, sh_pos) + 5.0 * (look_l - look_r))
        return p

    def pose(f: int) -> K.Pose:
        if f < 3:
            p = mix(ff7[0], scurry(3), D.ramp(f, 0.0, 2.5, D.ease_out))
            kr.anchor(p, {"L": (start_l, 0.0), "R": (start_r, 0.0)}, F, splay=10.0)
            return p
        if f < DOOR_BANG:
            return scurry(f)
        if f < 27:
            return burst_and_skid(f)
        if f < 34:
            return mix(burst_and_skid(26), flick(f), D.ramp(f, 26.5, 28.0)) if f < 28 else flick(f)
        if f < 45:
            return mix(flick(33), smooth(f), D.ramp(f, 33.5, 35.0)) if f < 35 else smooth(f)
        if f < 56:
            return mix(smooth(44), lapels(f), D.ramp(f, 44.5, 46.5)) if f < 47 else lapels(f)
        if f < n - 7:
            return mix(lapels(55), baffled(f), D.ramp(f, 55.5, 57.5)) if f < 58 else baffled(f)
        # Smooth return to kr.stance: rotate each foot's toe yaw ONLY while lifted in mid-step (zero skate!)
        u = D.ramp(f, n - 7.0, n - 1.0, D.ease_in_out)
        p = mix(baffled(n - 8), kr.stance, u)
        lf = kramer_step(home_l, kr.stance_ankles["L"], f, n - 7.0, n - 3.5, lift=105.0)
        rf = kramer_step(home_r, kr.stance_ankles["R"], f, n - 4.2, n - 1.0, lift=105.0)
        l_toe = K.unit(lerp(yawed(F, 12.0), kr.stance_toes["L"], D.ramp(f, n - 6.8, n - 3.8)))
        r_toe = K.unit(lerp(yawed(F, -12.0), kr.stance_toes["R"], D.ramp(f, n - 4.0, n - 1.2)))
        kr.anchor(p, {"L": lf, "R": rf}, F, toes={"L": l_toe, "R": r_toe})
        return p

    c = disney_clip(pose, n, overlap_scale=0.65, spring=0.08, exclude_overlap=(L_COLLAR, R_COLLAR),
                    about="the entrance: behind the door, BANG, airborne doorway burst, rubbery brake, hair flick")
    # Constant underground hidden weapon (like double_dip): keeps junk invisible and frees ~500 B in SHINRA!
    return {0: K.Clip(c.body, [((0, 24000, 0), [(0, 0, 0)])], c.about)}


def doorway() -> dict:
    """SHINRA's great disc (0x9044) as the doorway he came through, flat in the rim's plane (the portrait's layout,
    `portrait`): the wooden frame, the door flung open to its right, the blinding light inside and his black
    silhouette mid-skid in it, the tall brush of hair, arms flung up. Its first vertices are the shockwave: rings
    that the disc job's morph (`entrance_morph`) flings out of the doorway at the foes, growing as they go."""
    from fs7 import battlemodel as bm
    like = next(m for o, _, m in K.effect_meshes("SHINRA") if o == PORTRAIT)
    WOOD, WOOD_D, DOOR, DOOR_D, KNOB = (150, 96, 50), (96, 58, 30), (196, 150, 96), (140, 100, 60), (240, 200, 70)
    LIGHT, GLOW, SIL = (255, 255, 250), (255, 236, 170), (14, 10, 12)
    s = []
    s.append(K.rect(WOOD_D, -560, -940, 560, 940))                     # the frame
    s.append(K.rect(WOOD, -520, -940, 520, 900))
    s.append(K.rect(GLOW, -420, -940, 420, 800))                       # the opening, all light
    s.append(K.rect(LIGHT, -360, -940, 360, 740))
    # the door, flung open: a panel seen at an angle, hinged on the frame's right
    s.append((DOOR_D, [(520, -940), (780, -820), (780, 820), (520, 900)]))
    s.append((DOOR, [(560, -900), (760, -800), (760, 800), (560, 860)]))
    s.append(K.rect(KNOB, 720, -60, 760, 0))
    # his silhouette mid-skid: leaning back to his right, arms flung up, legs wide, the hair
    s.append((SIL, [(-220, -940), (-150, -940), (-10, -380), (-90, -360)]))     # left leg, out wide
    s.append((SIL, [(150, -940), (230, -940), (90, -360), (10, -380)]))         # right leg
    s.append((SIL, [(-110, -400), (110, -400), (150, 160), (-50, 180)]))        # the long body, leaning
    s.append((SIL, [(-40, 120), (20, 170), (-260, 560), (-320, 520)]))          # an arm flung up
    s.append((SIL, [(80, 150), (140, 110), (360, 520), (300, 560)]))            # the other
    s.append((SIL, [(-30, 170), (130, 160), (150, 330), (-10, 340)]))           # the head
    s.append((SIL, [(-70, 300), (170, 290), (200, 520), (-60, 540)]))           # the brush of hair, way up
    verts, polys, index = [], [], {}
    n = WAVE_SIDES
    flung = []
    for k, (fy, fr) in enumerate(WAVE_FLUNG):
        # a flat ring (a washer) across the beam: at rest a speck in the light, flung it is a ring of air round the
        # beam's path, seen as an ellipse; its inner edge a fifth of the outer: thick enough to read in the far wide shots
        base = len(verts)
        for i in range(n):
            a = 2 * math.pi * (i + 0.5) / n
            for rr in (1.0, WAVE_INNER):
                c, sn = math.cos(a) * rr, math.sin(a) * rr
                verts.append((int(round(16 * c)), -2 - 4 * k, int(round(16 * sn))))
                flung.append((int(round(fr * c)), -2 - fy, int(round(fr * sn))))
        for i in range(n):
            o0, i0, o1, i1 = base + 2 * i, base + 2 * i + 1, base + 2 * ((i + 1) % n), base + 2 * ((i + 1) % n) + 1
            c0, c1 = WAVE[i % 2], WAVE[(i + 1) % 2]
            for q in ((o0, o1, i0, i1), (o1, o0, i1, i0))[:WAVE_FACES]:
                polys.append(bm.Poly("cq", q, rgb=(c0, c1, c0, c1), code=0x38))

    def vert(x, y, z):
        key = (int(round(x)), int(round(y)), int(round(z)))
        if key not in index:
            index[key] = len(verts)
            verts.append(key)
        return index[key]
    for u0, v0, u1, v1, col in mosaic(s, DOORWAY_GRID):
        c = [vert(u * PORTRAIT_SCALE, 0, v * PORTRAIT_SCALE) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
        q = (c[0], c[1], c[3], c[2])
        for w in (q, (q[1], q[0], q[3], q[2])):
            polys.append(bm.Poly("cq", w, rgb=(tuple(col),) * 4, code=0x38))
    m = bm.Mesh(verts, polys, like.pages)
    raw = m.encode()
    return {"hex": raw.hex(), "vertices": len(verts), "polygons": len(polys), "bytes": len(raw),
            "about": "The Entrance: the doorway, the light, his silhouette; the shockwave's rings at its middle",
            "morph": (verts, flung)}


DOORWAY_GRID = (19, 32)                # cells across and down (its rectangles and the rings must fit 5,508 bytes)
WAVE_SIDES = 6                         # each ring of the shockwave: 6 sides
WAVE_FACES = 1                         # drawn from the side that faces back at the doorway (the foes' cameras)
WAVE_INNER = 0.22
WAVE_FLUNG = [(700, 600), (2300, 900), (3900, 1200), (5500, 1500), (7100, 1800), (8700, 2200), (10300, 2600)]  # (-y, r)
WAVE = [(255, 255, 250), (210, 226, 255)]


# -- the look files ---------------------------------------------------------------------------------------

def build(sheets: Path | None = None) -> dict:
    kr = Kramer()
    out = {"giddyup": giddyup(kr), "dojo_bow": dojo_bow(kr), "nod_off": nod_off(kr)}
    out |= {f"karate_{k}": c for k, c in karate(kr).items()}
    out |= {f"cuban_{k}": c for k, c in cuban_rollers(kr).items()}
    out |= {f"highway_{k}": c for k, c in adopt_a_highway(kr).items()}
    out |= {f"book_{k}": c for k, c in coffee_table_book(kr).items()}
    out |= {f"pizza_{k}": c for k, c in pizza(kr).items()}
    out |= {f"commando_{k}": c for k, c in commando(kr).items()}
    out |= {f"dip_{k}": c for k, c in double_dip(kr).items()}
    out |= {f"davinci_{k}": c for k, c in da_vinci(kr).items()}
    out |= {f"kramer_{k}": c for k, c in the_kramer(kr).items()}
    out |= {f"entrance_{k}": c for k, c in the_entrance(kr).items()}
    if sheets:
        for name, c in out.items():
            if c.frames() < 3:
                continue
            step = 1 if c.frames() <= 12 else 2 if c.frames() <= 24 else 4 if c.frames() <= 60 else 8
            K.preview(kr.rig, c, sheets / f"{name}.png", title=f"Kramer: {name} ({c.frames()} frames)",
                      frames=list(range(0, c.frames(), step)), yaws=(0, 60, 150, 250), close=True, size=(180, 220))
    return out


def looks(clips: dict) -> dict[str, Path]:
    """Write the look files: slot -> file. Close-ups: 42 the hand rub, 43 the dojo bow, 37 the nod-off."""
    c = clips
    table_legs(OUT / "table-legs.png")
    water_spray(OUT / "water-spray.png")
    pizza_sheet(OUT / "pizza.png")
    art = doorway()
    morph = portrait_morph(art.pop("morph"))
    import kramer_snap_props
    pick = lambda prefix: {int(k.rsplit("_", 1)[1]): v for k, v in c.items() if k.startswith(prefix + "_")}  # noqa: E731
    paths = {
        "1-1": K.write(OUT / "karate-class.json", "yuffie", "1-1", "JINRAI", clips=pick("karate"),
                       model={43: c["dojo_bow"]}, intro=43,
                       about="Karate Class: the dojo bow; the flying side kick through the foe (KAI-YAH!); chops; the crane"),
        "1-2": K.write(OUT / "cuban-rollers.json", "yuffie", "1-2", "MEIKYO", clips=pick("cuban"),
                       model={42: c["giddyup"]}, intro=42,
                       about="Cuban Rollers: a real oversized cigar; an overconfident drag turns into three coughs"),
        # Adopt-a-Highway (adopt-a-highway.json) is kept as it was, unused (T390)
        "2-1": K.write(OUT / "coffee-table-book.json", "yuffie", "2-1", "GAISEI", clips=pick("book"), intro=42,
                       meshes={HIGHWAY_DISC: book_floor(), **book_table()},
                       about="Coffee Table Book: he presents it, slams it into the floor, sets a coaster; it comes up "
                             "under the foes on four legs"),
        "2-2": K.write(OUT / "make-your-own-pizza.json", "yuffie", "2-2", "CHI", clips=pick("pizza"), intro=42,
                       about="Make Your Own Pizza: the dough spun overhead, a pizza slammed in a face on every hit"),
        "3-1": K.write(OUT / "double-dip.json", "yuffie", "3-1", "GAISHU", clips=pick("dip"),
                       script=f"e8 fc 2a e0 ea f4 19 f3 ec d8 {DIP_CRUNCH:02x} de 02 d8 {DIP_SHRUG:02x} dc 02 2c e5 ee",
                       about="Double Dip: a chip in the dip, a bite, a look round, the bitten chip back in, a shrug"),
        "3-2": K.write(OUT / "da-vincis-sleep.json", "yuffie", "3-2", "SEIJA", clips=pick("davinci"),
                       model={37: c["nod_off"]}, intro=37,
                       about="Da Vinci's Sleep: clock blows, smother with the pillow, then the alarm becomes his hat"),
        # The Kramer (the-kramer.json, the portrait) is kept as it was, unused (T390)
        "4-1": K.write(OUT / "the-entrance.json", "yuffie", "4-1", "SHINRA", clips=pick("entrance"),
                       script=f"e8 df 2a e0 ea f4 19 f3 ec d8 {DOOR_BANG:02x} dd 02 d8 56 dc 02 2c e5 ee",
                       meshes={PORTRAIT: art},
                       about="The Entrance: the door bangs open, he skids in, the hair; the shockwave out of the door"),
    }

    import kramer_cigar
    kramer_cigar.apply(paths["1-2"])
    kramer_snap_props.double_dip_apply(paths["3-1"])
    kramer_snap_props.coffee_table_apply(paths["2-1"])
    kramer_snap_props.karate_apply(paths["1-1"])
    import kramer_sleep
    kramer_sleep.apply(paths["3-2"])
    kramer_snap_props.the_entrance_apply(paths["4-1"], morph)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", type=Path)
    a = ap.parse_args()
    clips = build(a.sheets)
    for k, c in clips.items():
        print(k, c.frames())
    for slot, path in looks(clips).items():
        print(slot, path.relative_to(ROOT), path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
