"""George's Snap!s (FF7: Barret's limits), choreographed on his own battle model (T323; docs/LIMITS.md "Snaps").

    uv run python mod/graphics/source/models/george_snaps.py              # the look files in mod/limits/george/
    uv run python mod/graphics/source/models/george_snaps.py --sheets DIR # and a preview sheet per clip
    uv run fs7 limits --record george 2-1                                 # in the engine, next to FF7's

George's skeleton is Barret's (BARRETT, BARRETT2-4 share it; the equipped arm prop picks the file, and the build
writes the same look into all four), not Cloud's, so this file has its own bone names and its own `stand`
(snap_kit's `upright` is for CLOUD's bones). What differs from Jerry's:

* the arms and the head hang from the waist (bone 1), not the chest: a bow or a lean turns bone 1;
* the stance faces the enemies (-z), turned about 22 degrees to his left, not side-on; the root never turns (bone 1
  carries the facing);
* the right forearm (bone 12) ends in the arm prop (tube, golf iron, oven mitt or toupee cannon): no right hand.
  The left hand (bone 8, the palm about 55 along it from the wrist) does everything a hand does.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import snap_disney as D  # noqa: E402
import snap_kit as K  # noqa: E402
from cameo_kit import ROOT, ease  # noqa: E402

OUT = ROOT / "mod" / "limits" / "george"

# BARRETT's skeleton (George): bone numbers by role
WAIST, CHEST, HEAD = 1, 2, 3
L_COLLAR, L_SHOULDER, L_UPPER, L_FORE, L_HAND = 4, 5, 6, 7, 8
R_COLLAR, R_SHOULDER, R_UPPER, R_FORE = 9, 10, 11, 12          # R_FORE carries the arm prop
L_HIP, L_THIGH, L_SHIN, L_ANKLE, L_FOOT = 13, 14, 15, 16, 17
R_HIP, R_THIGH, R_SHIN, R_ANKLE, R_FOOT = 18, 19, 20, 21, 22
PALM = 55                         # the palm's middle, along the hand bone from the wrist
ANKLE_H = 98                      # the ankle joint above the floor when the foot is flat
UPV = np.array([0.0, -1.0, 0.0])  # up (FF7 is y down)
ENEMY = np.array([0.0, 0.0, -1.0])


def flat(v) -> np.ndarray:
    v = np.asarray(v, float).copy()
    v[1] = 0.0
    return K.unit(v)


def left_of(front) -> np.ndarray:
    """His left, for a figure facing `front` (horizontal)."""
    f = flat(front)
    return np.array([-f[2], 0.0, f[0]])


def yawed(front, deg: float) -> np.ndarray:
    """`front` turned `deg` degrees towards his left."""
    f, l = flat(front), left_of(front)
    a = math.radians(deg)
    return K.unit(f * math.cos(a) + l * math.sin(a))


def feet_at(at_xz, front, width: float = 85.0, step: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """World-space `(L_ankle, R_ankle)` flat on the floor beside `(x, z)` facing `front`."""
    f = flat(front)
    l = left_of(f)
    base = np.array([float(at_xz[0]), -ANKLE_H, float(at_xz[1])])
    return (base + l * width + f * (12.0 + step), base - l * width - f * 12.0)


def step_foot_clean(pa, pb, fa, fb, f: float, t0: float, t1: float,
                    lift: float = 68.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Disney grounded footstep from `(pa, fa)` to `(pb, fb)` over `[t0, t1]`.
    Peels vertically off the floor before moving horizontally and plants vertically so grounded feet never skate."""
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    fa, fb = flat(fa), flat(fb)
    if f <= t0:
        return pa.copy(), fa.copy(), 0.0
    if f >= t1:
        return pb.copy(), fb.copy(), 0.0
    u = (f - t0) / max(t1 - t0, 1e-6)
    arc = math.sin(math.pi * u) ** 0.52
    prog = D.smootherstep(min(max((u - 0.14) / 0.72, 0.0), 1.0))
    pos = pa * (1.0 - prog) + pb * prog + UPV * (lift * arc)
    ang = math.degrees(math.atan2(float(np.dot(left_of(fa), fb)), float(np.dot(fa, fb))))
    return pos, yawed(fa, ang * prog), arc


def foot_track(waypoints, f: float, lift: float = 68.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Multi-step world track for one foot: `[(t0, t1, pos, front), ...]` where entry 0 is initial planted spot."""
    cur_p, cur_f = np.asarray(waypoints[0][2], float), flat(waypoints[0][3])
    for t0, t1, nxt_p, nxt_f in waypoints[1:]:
        nxt_p, nxt_f = np.asarray(nxt_p, float), flat(nxt_f)
        if f <= t0:
            return cur_p.copy(), cur_f.copy(), 0.0
        if f < t1:
            return step_foot_clean(cur_p, nxt_p, cur_f, nxt_f, f, t0, t1, lift=lift)
        cur_p, cur_f = nxt_p, nxt_f
    return cur_p.copy(), cur_f.copy(), 0.0


def finish_clip(g: "George", poses: list[K.Pose], weapon=None, overlap: float = 0.55,
                spring: float = 0.06, exclude_overlap=(), limb_speed: float = 37.5,
                hand_speed: float | None = 22.0, fade_ends: float = 2.5, about: str = "") -> K.Clip:
    """Apply Disney follow-through/overlap + elbow anti-lock + strict anatomy & angular-speed guards, then encode."""
    seq = [p.copy() for p in poses]
    if overlap > 0.0 and len(seq) >= 4:
        delays = D.default_overlap_delays("BARRETT", scale=overlap, exclude_bones=exclude_overlap)
        seq = D.apply_overlap(seq, delays, spring=spring, fade_ends=fade_ends)
    # Prevent violent chaos tremors/recoils from hyperextending (>177.5 deg) or collapsing (<16 deg) elbows
    for p in seq:
        for upper, fore in ((L_UPPER, L_FORE), (R_UPPER, R_FORE)):
            for _ in range(5):
                ang = math.degrees(math.acos(float(np.clip(np.dot(-p.direction(upper), p.direction(fore)), -1.0, 1.0))))
                if 20.0 <= ang <= 173.5:
                    break
                p.local[fore] = K.slerp(p.local[fore], g.stance.local[fore], 0.30)
    seq = D.guard_poses(seq, head_bones=[(HEAD, 47.0, 7.4)], limb_speed=limb_speed, ref_pose=g.stance)
    if hand_speed is not None and len(seq) >= 2:
        prev_h = seq[0].local[L_HAND].copy()
        for p in seq[1:]:
            ang = D._angle_deg(prev_h, p.local[L_HAND])
            if ang > hand_speed:
                p.local[L_HAND] = K.slerp(prev_h, p.local[L_HAND], hand_speed / ang)
            prev_h = p.local[L_HAND].copy()
    return D.clip_from_poses(seq, weapon=STASH if weapon is None else weapon, about=about)


class George:
    """The rig plus his stance, and the verbs his body needs."""

    def __init__(self, name: str = "BARRETT"):
        self.rig = K.Rig.party(name)
        self.stance = self.rig.pose()
        rot, org = self.stance.world()
        self.rot0, self.org0 = rot, org
        self.front0 = flat(self.stance.local[WAIST][:, 1])     # the waist's +y is his front (stance: 22 deg left)
        self.rig.face_dir = rot[HEAD].T @ self.front0             # the face looks where the body does
        self.grip = self.rig.grip(R_FORE)
        # Precomputed relaxed lock-free arm poses in waist-local space (zero delta bytes when relaxed!)
        tmp = self.stance.copy()
        fl0 = left_of(self.front0)
        self.prop_to(tmp, tmp.joint(R_UPPER) + UPV * -225.0 - self.front0 * 20.0 - fl0 * 45.0, pole=-fl0 - UPV * 0.6)
        self.hand_to(tmp, tmp.joint(L_UPPER) + UPV * -205.0 + self.front0 * 65.0 + fl0 * 48.0,
                     self.front0 * 0.55 - UPV * 0.80, roll=-45.0, pole=fl0 - UPV * 0.6)
        self._rest_r = (tmp.local[R_UPPER].copy(), tmp.local[R_FORE].copy())
        self._rest_l = (tmp.local[L_UPPER].copy(), tmp.local[L_FORE].copy(), tmp.local[L_HAND].copy())

    def rest_right(self, p: K.Pose) -> K.Pose:
        """Relaxed non-locked right arm at his side in waist-local space."""
        p.local[R_UPPER] = self._rest_r[0].copy()
        p.local[R_FORE] = self._rest_r[1].copy()
        return p

    def rest_left(self, p: K.Pose) -> K.Pose:
        """Relaxed non-locked left arm at his side in waist-local space."""
        p.local[L_UPPER] = self._rest_l[0].copy()
        p.local[L_FORE] = self._rest_l[1].copy()
        p.local[L_HAND] = self._rest_l[2].copy()
        return p

    # -- a whole figure --------------------------------------------------------------------------------
    def stand(self, front=None, height: float = 408.0, at=None, bow: float = 0.0, side: float = 0.0,
              back: float = 0.0, width: float = 85.0, step: float = 0.0, feet=None,
              foot_fronts=None, foot_lifts: tuple[float, float] = (0.0, 0.0)) -> K.Pose:
        """Standing (the stance's arms and head) facing `front`, the root `height` above the floor at `at` (x, z;
        default the stance's), bowed `bow` degrees forward from the waist (negative: leaning back), leaning
        `side` degrees to his left; the feet planted `width` either side of the root (or at world `feet`)."""
        front = self.front0 if front is None else flat(front)
        p = self.stance.copy()
        x, z = (self.stance.root[0], self.stance.root[2]) if at is None else at
        p.root = np.array([x, -height, z], float)
        r = K.between(self.front0, front)
        p.local[WAIST] = r @ self.stance.local[WAIST]
        if bow:
            p.turn(WAIST, np.cross(UPV, front), bow)
        if side:
            p.turn(WAIST, np.cross(UPV, left_of(front)), side)
        self.plant(p, front, width, step, feet=feet, foot_fronts=foot_fronts, foot_lifts=foot_lifts)
        return p

    def plant(self, p: K.Pose, front, width: float = 85.0, step: float = 0.0, feet=None,
              foot_fronts=None, foot_lifts: tuple[float, float] = (0.0, 0.0), max_frac: float = 0.96) -> K.Pose:
        """Both feet flat on the floor beside the root (or at world `feet`), knees forward, soft-clamped against lock."""
        front = flat(front)
        l = left_of(front)
        if feet is None:
            base = np.array([p.root[0], -ANKLE_H, p.root[2]])
            feet = (base + l * width + front * (12 + step), base - l * width - front * 12)
        ff = (front, front) if foot_fronts is None else (flat(foot_fronts[0]), flat(foot_fronts[1]))
        for idx, (thigh, ankle, target, f_dir, lift_w) in enumerate((
            (L_THIGH, L_ANKLE, feet[0], ff[0], foot_lifts[0]),
            (R_THIGH, R_ANKLE, feet[1], ff[1], foot_lifts[1]),
        )):
            side = 1 if idx == 0 else -1
            fl = left_of(f_dir)
            r_yaw = K.between(self.front0, f_dir)
            # Pre-yaw the thigh to face `f_dir` before two-bone IK so turning 90-180 deg never hits an axial twist flip!
            rot_cur, _ = p.world()
            p.local[thigh] = rot_cur[p.rig.parents[thigh]].T @ r_yaw @ self.rot0[thigh]
            p.local[thigh + 1] = self.stance.local[thigh + 1].copy()
            D.safe_reach(p, thigh, target, pole=f_dir + fl * (side * 0.24),
                         ref_pose=self.stance, max_frac=max_frac, min_frac=0.24, reset_from_ref=False)
            rot, _ = p.world()
            want = r_yaw @ self.rot0[ankle]
            if lift_w > 1e-3:
                want = K.axis_angle(fl, -5.0 * lift_w) @ want
            p.local[ankle] = rot[ankle - 1].T @ want
        return p

    # -- parts ---------------------------------------------------------------------------------------
    def palm(self, p: K.Pose) -> np.ndarray:
        return p.joint(L_HAND) + p.direction(L_HAND) * PALM

    def hand_to(self, p: K.Pose, palm, point, roll: float = 0.0, pole=None, max_frac: float = 0.955) -> K.Pose:
        """The left palm at `palm`, the fingers along `point`, rolled `roll` deg about them; twist-clean & lock-free."""
        d = K.unit(point)
        wrist = np.asarray(palm, float) - d * PALM
        pl = pole if pole is not None else left_of(self.facing(p)) + UPV * -0.6
        D.safe_reach(p, L_UPPER, wrist, pole=pl, ref_pose=self.stance,
                     max_frac=max_frac, min_frac=0.24, reset_from_ref=True)
        p.local[L_HAND] = self.stance.local[L_HAND].copy()
        cur = p.direction(L_HAND)
        if float(np.dot(cur, d)) < -0.90:
            mid = pl - float(np.dot(pl, cur)) * cur
            if np.linalg.norm(mid) > 1e-6:
                p.aim(L_HAND, K.unit(cur + K.unit(mid)))
        p.aim(L_HAND, d)
        if roll:
            p.turn(L_HAND, d, roll)
        return p

    def prop_to(self, p: K.Pose, tip, pole=None, max_frac: float = 0.955) -> K.Pose:
        """The right forearm's end (the arm prop) at `tip`, soft-clamped against elbow lock."""
        pl = pole if pole is not None else -left_of(self.facing(p)) + UPV * -0.6
        D.safe_reach(p, R_UPPER, tip, pole=pl, ref_pose=self.stance,
                     max_frac=max_frac, min_frac=0.24, reset_from_ref=True)
        return p

    def facing(self, p: K.Pose) -> np.ndarray:
        rot, _ = p.world()
        return flat(rot[WAIST][:, 1])

    def face(self, p: K.Pose) -> np.ndarray:
        rot, _ = p.world()
        return K.unit(rot[HEAD] @ self.rig.face_dir)

    def mouth(self, p: K.Pose) -> np.ndarray:
        return p.joint(HEAD) + p.direction(HEAD) * 52 + self.face(p) * 78

    def look(self, p: K.Pose, direction, weight: float = 1.0) -> K.Pose:
        return p.look(p.joint(HEAD) + K.unit(direction) * 1000, weight)

    def held(self):
        """The arm prop where his stance holds it, on the right forearm."""
        return K.held(R_FORE, self.grip)


STASH = lambda p, f: K.pointing([0, 0, 1], [0, 24000, 0])   # the arm prop under the floor while he acts
BREAKUP_LAUNCH = 57              # It's Not You: H_BLOW's hit step that sends the foe off (FF7: 15), on the push


# -- Trash Eclair (2-1, Grenade Bomb: GRENADE) ---------------------------------------------------------------
#
# Better Idea 2: George fishes a half-eaten eclair, still on its doily, out of a garbage can, takes a bite,
# realises Mrs. Enright has seen him, panics, and hurls it into the enemies, where it goes off.
# "It was hovering! Like an angel!" (the help line). The garbage can and the eclair in his hand are mimed (the
# close-up plays before the effect file loads, and the effect's meshes sit at the enemies); the giant eclair where
# it lands is geometry: GRENADE's flash ring replaced (`giant_eclair`, below).
#
# FF7's cameras keep their own clock (seen in the engine: a 64-frame close-up let the throw's camera pass before
# he threw), so every beat sits where FF7's camera looks at that moment:
#   close-up (model slot 42, 24 frames; FF7's idle there is 20): low at his front right, his upper body: the can,
#     the eclair, to the mouth; its last pose (the bite) is held through the aura and the banner (a face shot);
#   Grenade Bomb's clip (entry 0, 70 frames): 0-8 close on his face from his right: the chomp, the savour, the
#     freeze, the take round at her (at the camera); 8-15 from behind, looking up: the second take, the eclair high
#     over his head; 16-24 behind him, the arm pointing at the enemies: the hurl; 24-35 above, down along the arm:
#     the follow-through; then the enemies (the blast on the effect's clock, about frame 46); he flinches, pleads
#     with her, and is back in his stance for FF7's last frame.

def _beats(g: George):
    """The poses Trash Eclair is made of, facing the enemies (the stance turned 20 degrees to his right: square to
    -z, and to FF7's close-up camera)."""
    st = g.stance
    F = yawed(g.front0, -20)
    L = left_of(F)
    her = K.unit(yawed(F, 115) + UPV * 0.12)  # Mrs. Enright: behind his left shoulder, where FF7's camera is at the take
    T = yawed(F, 40)                          # the savour and the take turn him that way, his face to the camera
    can = np.array([st.root[0], -330.0, st.root[2]]) + L * 300 - F * 110    # the can's mouth, knee height
    down = lambda p: p.joint(R_UPPER) + UPV * -240 - F * 30 - L * 50            # the prop arm down at his side
    B = argparse.Namespace(F=F, L=L, her=her, can=can)

    def stooped(dip: float = 0.0, stir: float = 0.0) -> K.Pose:
        p = g.stand(yawed(F, 25), height=365, bow=50, side=16, width=100, step=40)
        palm = can + UPV * (-dip * 80) + F * (stir * 45) + L * (-stir * 25)
        g.hand_to(p, palm, -UPV * 0.8 + F * 0.3 + L * 0.3, roll=0)
        g.prop_to(p, p.joint(R_UPPER) - F * 120 + UPV * -150 - L * 120)             # the prop arm out behind: balance
        g.look(p, can - p.joint(HEAD))
        return p

    def holding(lift: float, tilt: float = 0.0) -> K.Pose:
        """Upright, the left palm up in front of his chest: the eclair on its doily. `lift` 0 low, 1 chest high."""
        p = g.stand(F, height=418, bow=6, width=85)
        palm = p.joint(CHEST) + UPV * (20 + 70 * lift) + F * 235 + L * 90
        g.hand_to(p, palm, F * 1 + L * -0.35, roll=-95)                                 # palm up, fingers ahead
        g.prop_to(p, down(p))
        g.look(p, palm - p.joint(HEAD) + L * tilt * 60)
        return p

    def biting(close: float, chew: float = 0.0) -> K.Pose:
        p = g.stand(F, height=418, bow=6 + 12 * close, width=85)
        mouth = g.mouth(p)
        palm = mouth + F * (40 + 120 * (1 - close)) + UPV * (-40 - 60 * (1 - close)) + L * 20
        g.hand_to(p, palm, -F * 0.6 + L * -0.4 + UPV * 0.3, roll=-60)
        g.prop_to(p, down(p))
        p.turn(HEAD, np.cross(UPV, F), 12 * close + 8 * chew)                        # in to the bite, the chomp
        return p

    def savour(k: float, sway: float) -> K.Pose:
        """Mmm: the chin up, the head tipped back and rocking, the shoulders let go; the eclair at his chest."""
        G = yawed(F, 40 * k)
        Lg = left_of(G)
        p = g.stand(G, height=414 - 4 * k, bow=-8 * k, width=85)
        palm = p.joint(CHEST) + UPV * 110 + G * 170 + Lg * 60
        g.hand_to(p, palm, G * 1 + Lg * -0.35, roll=-95)
        g.prop_to(p, p.joint(R_UPPER) + UPV * -240 - G * 30 - Lg * 50)
        p.turn(HEAD, np.cross(UPV, G), -30 * k)                                          # chin up, eyes to the sky
        p.turn(HEAD, G, 12 * sway * k)                                                   # rocking with the taste
        return p

    def caught(snap: float, jolt: float = 0.0) -> K.Pose:
        """Frozen mid-savour, the head round at her (`snap` 0 ahead, 1 at her); `jolt` lifts him off his heels."""
        p = g.stand(yawed(T, 25 * snap), height=414 + 18 * jolt, bow=-4 - 6 * jolt, width=85)
        Lt = left_of(T)
        palm = p.joint(CHEST) + UPV * (110 + 40 * jolt) + T * 170 + Lt * 60
        g.hand_to(p, palm, T * 1 + Lt * -0.35, roll=-95)
        g.prop_to(p, p.joint(R_UPPER) + UPV * (-240 + 60 * jolt) - T * 30 - Lt * 50)
        g.look(p, K.unit(T * (1 - snap) + her * snap + UPV * 0.05))
        return p

    def windup(k: float, shake: float = 0.0) -> K.Pose:
        """Panic: the eclair back over his head, a big overhand load, rocked back, the prop arm out at the enemies;
        the face still on her, then round to the target."""
        p = g.stand(F, height=410 - 15 * k, bow=-16 * k, side=8 * k, width=110, step=60 * k)
        palm = p.joint(HEAD) + UPV * (160 + 60 * k) + L * (120 - 40 * k + 15 * shake) - F * (80 + 120 * k)
        g.hand_to(p, palm, UPV * 0.6 - F * 0.8, roll=-95)
        g.prop_to(p, p.joint(R_UPPER) + F * 230 + UPV * 60 - L * 40)
        g.look(p, F + UPV * 0.25)
        return p

    def hurl(k: float) -> K.Pose:
        """`k` 0 at the top, 1 through: the arm whips over and down at the enemies, the body after it."""
        p = g.stand(F, height=395 - 15 * k, bow=-16 + 46 * k, side=8 - 12 * k, width=110, step=60)
        a = math.radians(-40 + 150 * k)                          # the hand's arc in his own plane, over the top
        palm = p.joint(L_UPPER) + L * 20 + UPV * (288 * math.cos(a)) + F * (288 * math.sin(a))
        g.hand_to(p, palm, K.unit(UPV * math.cos(a + 1.2) + F * math.sin(a + 1.2)), roll=-60)
        g.prop_to(p, p.joint(R_UPPER) - F * 60 + UPV * -200 - L * 120)              # the prop arm swings back
        g.look(p, F + UPV * (0.25 - 0.35 * k))
        return p

    def watch(k: float) -> K.Pose:
        """Leaning after it, arm still out; then both hands to his face: what has he done."""
        p = g.stand(F, height=380, bow=24 - 10 * k, width=110, step=60)
        if k < 0.5:
            palm = p.joint(L_UPPER) + L * 30 + F * 270 + UPV * -40
            g.hand_to(p, palm, F, roll=-60)
            g.prop_to(p, p.joint(R_UPPER) - F * 60 + UPV * -200 - L * 120)
        else:
            m = g.mouth(p)
            g.hand_to(p, m + F * 70 + L * 60 + UPV * -10, -L * 0.5 + UPV * 0.6, roll=-90)
            g.prop_to(p, p.joint(R_UPPER) + UPV * -200 + F * 60 - L * 60)
        g.look(p, F + UPV * (0.25 - 0.4 * k))
        return p

    def flinch(k: float) -> K.Pose:
        """The blast: shoulders up, head down, the arms up round his head."""
        p = g.stand(F, height=380 - 25 * k, bow=24 + 10 * k, side=-4 * k, width=110, step=60)
        m = g.mouth(p)
        g.hand_to(p, m + UPV * (60 * k) + F * 90 + L * 80, -L * 0.6 + UPV * 0.7, roll=-90)
        g.prop_to(p, p.joint(R_UPPER) + UPV * (40 * k) + F * 200 - L * 40)
        p.turn(HEAD, np.cross(UPV, F), 14 * k)
        return p

    def plead(k: float, bob: float = 0.0) -> K.Pose:
        """Round to her, the left arm out low, palm up: it was hovering! like an angel!"""
        G = yawed(F, 70 * k)                    # round to her, on his left
        p = g.stand(G, height=405 + 6 * bob, bow=6, width=95)
        Lg = left_of(G)
        palm = p.joint(L_UPPER) + Lg * 90 + G * 170 + UPV * (-150 + 30 * bob)
        g.hand_to(p, palm, G * 0.8 + Lg * 0.4, roll=-100)
        g.prop_to(p, p.joint(R_UPPER) + G * 180 - Lg * 140 + UPV * (-140 + 30 * bob))
        g.look(p, K.unit(G + UPV * 0.12))
        return p

    for f in (stooped, holding, biting, savour, caught, windup, hurl, watch, flinch, plead):
        setattr(B, f.__name__, f)
    return B


def trash_closeup(g: George) -> K.Clip:
    """Slot 42 (24 frames, FF7's close-up camera): down to the garbage can, a rummage, up with the eclair on his
    palm, a look at it, and in to the bite, held through the aura."""
    b = _beats(g)
    keys = [(0, g.stance), (5, b.stooped(0)), (7, b.stooped(1)), (9, b.stooped(1, 1)), (11, b.stooped(1, -0.6)),
            (16, b.holding(0.6)), (19, b.holding(0.7, 1)), (23, b.biting(1))]
    return K.clip(keys, 24, weapon=STASH, extra=guarded(), about="trash eclair: the can, the eclair, the bite")


# T419 (Mikola: the can first, alone, in the centre of the camera, to build anticipation; it must read as a trash can;
# only then does George dig, pull out the eclair, bite it and throw it). The can stands a walk away on his right
# (george_snap_props.CAN_AT), so the first shot can hold it alone: George is out of the frame at home. In front of
# Grenade Bomb's own motion, while the delay stub holds FF7's master back TRASH_DELAY steps (clip frame = step):
#   0-17   the can alone (shot A, close and centred, the lid on);
#   18-30  George sidles in from the edge of shot B, glancing round (nobody looking?);
#   30-37  turns to it, lifts the lid off, flicks it down beside the can (the lid prop swaps at LID_OFF);
#   37-52  stoops into the can and rummages;
#   52-60  comes up with the eclair, holds it up to the light: a find;
#   60-70  walks home with it (shot C: FF7's own close-up framing, so its camera glides on from there);
#   70-72  in to the bite: Grenade Bomb's clip (the chomp, the savour, Mrs. Enright, the hurl) follows.
SHOT_B, SHOT_C = 18, 62
LID_OFF = 35                      # the last step with the lid on the can
ECLAIR_FROM = 52                  # the eclair appears in his hand (inside the can)


def _walk(g: George, a, b, front, u: float, steps: int, width: float = 85.0, lift: float = 45.0, side: bool = False):
    """Feet planted while the root goes from floor point `a` to `b` (x, z), `steps` steps, facing `front`; each foot
    is lifted and set down in turn, the lead foot first (`side`: a sidestep, the feet apart along his left)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    front = flat(front)
    l = left_of(front)
    d = b - a
    move = np.array([d[0], 0.0, d[1]])
    lead_left = float(np.dot(move, l)) > 0
    k = u * steps
    feet = []
    for foot in (0, 1):                                  # 0 lead, 1 trail
        n_moves = (steps + 1 - foot) // 2
        done = sum(1 for j in range(steps) if j % 2 == foot and j + 1 <= k)
        cur = next((j for j in range(steps) if j % 2 == foot and j <= k < j + 1), None)
        frac_of = lambda m: min(1.0, m / max(n_moves, 1))                        # noqa: E731
        f0 = frac_of(done)
        up = 0.0
        if cur is not None:
            t = k - cur
            f0 = frac_of(done) + (frac_of(done + 1) - frac_of(done)) * ease(t)
            up = lift * math.sin(math.pi * t)
        side_sign = (1 if lead_left else -1) * (1 if foot == 0 else -1)
        base = np.array([a[0], -ANKLE_H, a[1]]) + move * f0
        feet.append(base + l * width * side_sign + UPV * up)
    root = a + d * ease(u)
    p = g.stand(front, height=420 - 6 * math.sin(math.pi * k) ** 2, at=root, width=width)
    g.plant(p, front, feet=(feet[0], feet[1]) if lead_left else (feet[1], feet[0]))
    return p


def trash_dig(g: George, b) -> list:
    """The first TRASH_DELAY clip frames (poses, one a frame): the can alone, the sidle, the lid, the dig, the find,
    home, in to the bite."""
    import george_snap_props as P
    st = g.stance
    home = st.root[[0, 2]]
    aside = home + np.array([200.0, 0.0])                                    # shot A's edge is ~150 off his right hand
    F = b.F
    can = np.array([P.CAN_AT[0], -330.0, P.CAN_AT[1]])                     # the can's mouth (his floor point at 0, 0)
    spot = np.array([P.CAN_AT[0] + 330.0, P.CAN_AT[1] - 40.0])                 # where he stands to dig: the can at his front
    Fd = flat(np.array([can[0] - spot[0], 0.0, can[2] - spot[1]]))
    Ld = left_of(Fd)
    down = lambda p, front: p.joint(R_UPPER) + UPV * -240 - flat(front) * 30 - left_of(front) * 50     # noqa: E731

    def sneak(u, glance):
        """Sidling to his right, facing the front, hunched a little; the head glancing left and right."""
        p = _walk(g, aside, spot, F, u, 4, side=True)
        p.turn(WAIST, np.cross(UPV, F), 10)
        g.prop_to(p, down(p, F))
        g.hand_to(p, g.palm(st) + np.array([p.root[0] - st.root[0], 0, p.root[2] - st.root[2]]) + UPV * 10, F, roll=-60)
        g.look(p, yawed(F, 70 * glance) + UPV * -0.05)
        return p

    def at_can(front_k, reach=0.0, flick=0.0):
        """At the can, turning to it (`front_k` 0 front, 1 the can); the left hand to the lid's handle (`reach`), then
        flicking it off to his left and down (`flick`)."""
        G_ = flat(F * (1 - front_k) + Fd * front_k)
        p = g.stand(G_, height=410 - 20 * reach, bow=14 * reach, at=spot)
        handle = can + UPV * 70
        rest = p.joint(L_UPPER) + UPV * -260 + G_ * 40
        palm = rest * (1 - reach) + handle * reach
        palm = palm + (Ld * 260 + UPV * -40 + Fd * 60) * flick
        g.hand_to(p, palm, -UPV * 0.6 + G_ * 0.4, roll=-80)
        g.prop_to(p, down(p, G_))
        g.look(p, can - p.joint(HEAD) if front_k > 0.3 else yawed(F, -60))
        return p

    def dig(dip, stir=0.0):
        """Stooped into the can, the left arm in it to the elbow, rummaging; the head over the rim."""
        p = g.stand(Fd, height=360, bow=52, side=-6, width=105, step=30, at=spot)
        palm = can + UPV * (-dip * 140) + Fd * (stir * 50) + Ld * (stir * 30)
        g.hand_to(p, palm, -UPV * 0.8 + Fd * 0.3, roll=-70)
        g.prop_to(p, p.joint(R_UPPER) - Fd * 120 + UPV * -150 - Ld * 120)               # the prop arm out behind
        g.look(p, can + UPV * -60 - p.joint(HEAD))
        return p

    def find(lift, tilt=0.0):
        """Up with the eclair held high to the light, palm up, admiring it."""
        p = g.stand(Fd, height=420, bow=-6 * lift, at=spot)
        palm = p.joint(CHEST) + UPV * (40 + 250 * lift) + Fd * 200 + Ld * 80
        g.hand_to(p, palm, Fd * 1 + Ld * -0.35, roll=-95)
        g.prop_to(p, down(p, Fd))
        g.look(p, palm - p.joint(HEAD) + Ld * tilt * 60)
        return p

    def going_home(u):
        G_ = flat(Fd * (1 - ease(u)) + F * ease(u))                          # sidesteps home, turning to the front
        p = _walk(g, spot, home, G_, u, 4)
        palm = p.joint(CHEST) + UPV * 90 + G_ * 200 + left_of(G_) * 70
        g.hand_to(p, palm, G_ * 1 + left_of(G_) * -0.35, roll=-95)
        g.prop_to(p, down(p, G_))
        g.look(p, palm - p.joint(HEAD))
        return p

    keyed = [(30, sneak(1, 0)), (32, at_can(0.6)), (34, at_can(1, 0.6)), (35, at_can(1, 1)), (36, at_can(1, 1, 0.5)),
             (37, at_can(1, 1, 1)), (39, at_can(1, 0.4)), (42, dig(0.4)), (44, dig(1)), (46, dig(1, 1)), (48, dig(1, -0.8)),
             (50, dig(1, 1)), (52, dig(0.9, 0.3)), (55, find(0.4)), (57, find(1, 1)), (59, find(1, -1)),
             (60, find(0.8))]
    out = []
    for f in range(TRASH_DELAY):
        if f < SHOT_B:                                                       # a step to his left, clear of shot A
            p = _walk(g, home, aside, F, min(1.0, f / 4), 1) if f < 4 else _walk(g, home, aside, F, 1.0, 1)
        elif f < 30:
            u = (f - SHOT_B) / (30 - SHOT_B)
            p = sneak(u, math.sin((f - SHOT_B) * math.pi / 4))
            if f < SHOT_B + 3:                                                  # eased in from standing aside
                p = K.blend(_walk(g, home, aside, F, 1.0, 1), p, ease((f - SHOT_B + 1) / 4))
        elif f < 60:
            p = K.keyed_pose(keyed, f)
        elif f < 70:
            p = going_home((f - 60) / 10)
            if f < 63:
                p = K.blend(find(0.8), p, ease((f - 59) / 4))
        else:
            p = K.blend(going_home(1), b.biting(0.5), ease((f - 70) / 2))
        out.append(p)
    return out


def trash_throw(g: George) -> dict[int, K.Clip]:
    """Grenade Bomb's clip (124 frames = TRASH_DELAY 72 + 52): Disney-upgraded grounded choreography!
    Shot A (0..17): can alone while George sneaks aside; Shot B (18..61): stealth sidle, lid flick at LID_OFF=35,
    juicy cartoon rummage (39..52), eclair find at ECLAIR_FROM=52, proud admiration; Shot C (62..72): trots home
    with eclair; 72..123: chomp, heavenly savour, explosive cartoon double-take at Mrs. Enright, deep grounded
    overhand windup + whip hurl (eclair leaves at D+19=91), horrified watch, blast flinch, and clean stance return."""
    import george_snap_props as P
    st = g.stance
    home = st.root[[0, 2]].copy()
    aside = home + np.array([200.0, 0.0])
    F = yawed(g.front0, -20.0)
    L = left_of(F)
    T = yawed(F, 40.0)
    her = K.unit(yawed(F, 115.0) + UPV * 0.12)
    can = np.array([P.CAN_AT[0], -330.0, P.CAN_AT[1]])
    spot = np.array([P.CAN_AT[0] + 330.0, P.CAN_AT[1] - 40.0])
    Fd = flat(np.array([can[0] - spot[0], 0.0, can[2] - spot[1]]))
    Ld = left_of(Fd)
    DL = TRASH_DELAY
    N = DL + 52

    # Grounded world-space footstep schedule across all 124 frames (zero foot skate!)
    Lh, Rh = feet_at(home, F, width=85.0)
    La, Ra = feet_at(aside, F, width=85.0)
    m1 = 0.5 * aside + 0.5 * spot
    Lm1, Rm1 = feet_at(m1, F, width=88.0)
    Ls0, Rs0 = feet_at(spot, F, width=88.0)
    Lsd, Rsd = feet_at(spot, Fd, width=100.0, step=28.0)
    m2 = 0.5 * spot + 0.5 * home
    Fm2 = flat(Fd * 0.5 + F * 0.5)
    Lm2, Rm2 = feet_at(m2, Fm2, width=86.0)
    Lw, Rw = feet_at(home, F, width=106.0, step=58.0)
    Lst, Rst = st.joint(L_ANKLE).copy(), st.joint(R_ANKLE).copy()
    Lst[1] = Rst[1] = -ANKLE_H

    l_track = [
        (-1.0, -1.0, Lh, F),
        (0.0, 3.0, La, F),
        (20.5, 24.5, Lm1, F),
        (26.5, 30.0, Ls0, F),
        (31.2, 37.5, Lsd, Fd),      # generous 6.3f pivot step for the ~93 deg turn so L_ANKLE stays well under speed limit
        (60.0, 64.0, Lm2, Fm2),
        (65.0, 69.0, Lh, F),
        (DL + 10.5, DL + 15.5, Lw, F),
        (DL + 44.0, DL + 48.5, Lst, g.front0),
    ]
    r_track = [
        (-1.0, -1.0, Rh, F),
        (1.5, 4.5, Ra, F),
        (18.0, 21.8, Rm1, F),
        (23.5, 27.5, Rs0, F),
        (29.5, 35.5, Rsd, Fd),      # generous 6.0f pivot step -> zero ankle clamp, zero floor skate!
        (62.2, 66.2, Rm2, Fm2),
        (66.8, 70.5, Rh, F),
        (DL + 11.8, DL + 16.2, Rw, F),
        (DL + 45.8, DL + 50.2, Rst, g.front0),
    ]

    # Precompute waist-local poses for brief hold beats & smooth SLERP transitions so GRENADE packs cleanly under 3688B!
    _ref_snk = g.stand(F, height=396.0, at=aside, bow=15.0, feet=(La, Ra), foot_fronts=(F, F))
    g.hand_to(_ref_snk, _ref_snk.joint(CHEST) + UPV * -45.0 + F * 155.0 + L * 95.0, F * 0.7 - UPV * 0.65, roll=-65.0)
    l_sneak_loc = (_ref_snk.local[L_UPPER].copy(), _ref_snk.local[L_FORE].copy(), _ref_snk.local[L_HAND].copy())

    _ref_dig = g.stand(Fd, height=354.0, at=spot, bow=52.0, side=-5.0, feet=(Lsd, Rsd), foot_fronts=(Fd, Fd))
    g.prop_to(_ref_dig, _ref_dig.joint(R_UPPER) - Fd * 120.0 + UPV * -155.0 - Ld * 105.0)
    r_bal_loc = (_ref_dig.local[R_UPPER].copy(), _ref_dig.local[R_FORE].copy())

    _ref_find = g.stand(Fd, height=412.0, at=spot, bow=-6.0, feet=(Lsd, Rsd), foot_fronts=(Fd, Fd))
    g.hand_to(_ref_find, _ref_find.joint(CHEST) + UPV * 212.0 + Fd * 192.0 + Ld * 68.0, Fd * 0.95 - Ld * 0.30, roll=-95.0)
    l_find_loc = (_ref_find.local[L_UPPER].copy(), _ref_find.local[L_FORE].copy(), _ref_find.local[L_HAND].copy())

    _ref_bite = g.stand(F, height=404.0, at=home, bow=19.0, feet=(Lh, Rh), foot_fronts=(F, F))
    g.hand_to(_ref_bite, g.mouth(_ref_bite) + F * 45.0 + UPV * -36.0 + L * 22.0,
              K.unit(-F * 0.25 - L * 0.45 + UPV * 0.45), roll=-75.0)
    l_bite_loc = (_ref_bite.local[L_UPPER].copy(), _ref_bite.local[L_FORE].copy(), _ref_bite.local[L_HAND].copy())

    _ref_sav = g.stand(T, height=404.0, at=home, bow=-10.0, feet=(Lh, Rh), foot_fronts=(F, F))
    g.hand_to(_ref_sav, _ref_sav.joint(CHEST) + UPV * 105.0 + T * 170.0 + left_of(T) * 62.0, T * 0.95 - left_of(T) * 0.32, roll=-93.0)
    l_sav_loc = (_ref_sav.local[L_UPPER].copy(), _ref_sav.local[L_FORE].copy(), _ref_sav.local[L_HAND].copy())

    _ref_fl = g.stand(F, height=350.0, at=home, bow=36.0, side=-5.0, feet=(Lw, Rw), foot_fronts=(F, F))
    _m_fl = g.mouth(_ref_fl)
    g.hand_to(_ref_fl, _m_fl + F * 82.0 + L * 78.0 + UPV * 62.0, K.unit(-L * 0.55 + UPV * 0.72 + F * 0.25), roll=-88.0)
    g.prop_to(_ref_fl, _ref_fl.joint(R_UPPER) + UPV * 40.0 + F * 185.0 - L * 45.0)
    l_fl_loc = (_ref_fl.local[L_UPPER].copy(), _ref_fl.local[L_FORE].copy(), _ref_fl.local[L_HAND].copy())
    r_fl_loc = (_ref_fl.local[R_UPPER].copy(), _ref_fl.local[R_FORE].copy())

    # Precomputed waist-local windup -> overhead release -> follow-through poses for a buttery-smooth,
    # zero-pop, zero-pole-flip cartoon overhand hurl (f=84..95; eclair releases right at f=91 = D+19!)
    def _arm_pair(pose_obj):
        return ((pose_obj.local[L_UPPER].copy(), pose_obj.local[L_FORE].copy(), pose_obj.local[L_HAND].copy()),
                (pose_obj.local[R_UPPER].copy(), pose_obj.local[R_FORE].copy()))

    _rc = g.stand(yawed(T, 26.0), height=424.0, at=home, bow=-14.0, side=-4.0, feet=(Lh, Rh), foot_fronts=(F, F))
    _Gc = yawed(T, 26.0); _Lgc = left_of(_Gc)
    g.hand_to(_rc, _rc.joint(CHEST) + UPV * 151.0 + _Gc * 165.0 + _Lgc * 62.0, _Gc * 0.90 - _Lgc * 0.28 + UPV * 0.28, roll=-90.0)
    g.prop_to(_rc, _rc.joint(R_UPPER) + UPV * -152.0 - _Gc * 25.0 - _Lgc * 50.0)
    l_cgt_loc, r_cgt_loc = _arm_pair(_rc)

    _rw = g.stand(F, height=384.0, at=home, bow=-19.0, side=8.0, feet=(Lw, Rw), foot_fronts=(F, F))
    g.hand_to(_rw, _rw.joint(L_UPPER) + L * 65.0 + UPV * 215.0 - F * 75.0, K.unit(UPV * 0.85 - F * 0.45), roll=-88.0, pole=L + F * 0.25 + UPV * 0.2)
    g.prop_to(_rw, _rw.joint(R_UPPER) + F * 210.0 + UPV * 45.0 - L * 45.0)
    l_wnd_loc, r_wnd_loc = _arm_pair(_rw)

    _rrel = g.stand(F, height=374.0, at=home, bow=8.0, side=0.0, feet=(Lw, Rw), foot_fronts=(F, F))
    g.hand_to(_rrel, _rrel.joint(L_UPPER) + L * 45.0 + UPV * 145.0 + F * 185.0, K.unit(UPV * 0.35 + F * 0.92), roll=-80.0, pole=L + F * 0.2)
    g.prop_to(_rrel, _rrel.joint(R_UPPER) + F * 65.0 + UPV * -120.0 - L * 95.0)
    l_rel_loc, r_rel_loc = _arm_pair(_rrel)

    _rhrl = g.stand(F, height=366.0, at=home, bow=31.0, side=-7.0, feet=(Lw, Rw), foot_fronts=(F, F))
    g.hand_to(_rhrl, _rhrl.joint(L_UPPER) + L * 36.0 + UPV * 48.0 + F * 232.0, K.unit(F * 0.92 - UPV * 0.32), roll=-76.0, pole=L - UPV * 0.45)
    g.prop_to(_rhrl, _rhrl.joint(R_UPPER) - F * 70.0 + UPV * -185.0 - L * 115.0)
    l_hrl_loc, r_hrl_loc = _arm_pair(_rhrl)

    def _slerp_arms(p: K.Pose, la, lb, ra, rb, t: float):
        p.local[L_UPPER] = K.slerp(la[0], lb[0], t)
        p.local[L_FORE] = K.slerp(la[1], lb[1], t)
        p.local[L_HAND] = K.slerp(la[2], lb[2], t)
        p.local[R_UPPER] = K.slerp(ra[0], rb[0], t)
        p.local[R_FORE] = K.slerp(ra[1], rb[1], t)

    def pose_at(f: int) -> K.Pose:
        lf_pos, lf_dir, lf_w = foot_track(l_track, float(f), lift=82.0)
        rf_pos, rf_dir, rf_w = foot_track(r_track, float(f), lift=82.0)
        feet = (lf_pos, rf_pos)
        ff = (lf_dir, rf_dir)
        flifts = (lf_w, rf_w)

        # -- Phase 1: f < 18 (step clear of Shot A; light off-camera breath saves ~285B!) --
        if f < SHOT_B:
            u = D.smoothstep(f / 4.5)
            at_xz = home * (1.0 - u) + aside * u
            b = 1.0 if f in (11, 12) else 0.0
            h = 406.0 - 8.0 * math.sin(math.pi * u) if f < 5 else 406.0
            p = g.stand(F, height=h, at=at_xz, bow=5.0 + 3.0 * b,
                        feet=feet, foot_fronts=ff, foot_lifts=flifts)
            g.rest_left(p)
            g.rest_right(p)
            p.turn(HEAD, UPV, -12.0 + 9.0 * b)
            return p

        # -- Phase 2: f = 18..29 (Shot B: sneaky hunched deadpan look left-right; steady waist-local sneak arm saves ~100B!) --
        if f < 30:
            u = (f - SHOT_B) / 12.0
            at_xz = aside * (1.0 - D.smoothstep(u)) + spot * D.smoothstep(u)
            sneak_in = D.ramp(f, 18.0, 20.5)
            p = g.stand(F, height=390.0 if f >= 20 else 406.0 - 16.0 * sneak_in, at=at_xz,
                        bow=22.0 if f >= 21 else 22.0 * sneak_in,
                        side=-5.5 * math.sin(u * 2.0 * math.pi),
                        feet=feet, foot_fronts=ff, foot_lifts=flifts)
            if f >= 21:
                p.local[L_UPPER], p.local[L_FORE], p.local[L_HAND] = l_sneak_loc[0].copy(), l_sneak_loc[1].copy(), l_sneak_loc[2].copy()
            else:
                p.local[L_UPPER] = K.slerp(g._rest_l[0], l_sneak_loc[0], sneak_in)
                p.local[L_FORE] = K.slerp(g._rest_l[1], l_sneak_loc[1], sneak_in)
                p.local[L_HAND] = K.slerp(g._rest_l[2], l_sneak_loc[2], sneak_in)
            g.rest_right(p)
            # Paranoid sneaky look left -> deadpan pause -> sharp look right!
            gl_l = D.deadpan_whip(f, 19.5, 22.0, 24.5, hold_amp=0.04, over=1.18, end=1.0)
            gl_r = D.deadpan_whip(f, 24.5, 27.0, 29.5, hold_amp=0.0, over=1.18, end=1.0)
            glance = gl_l - 2.0 * gl_r
            g.look(p, yawed(F, 48.0 * glance) + UPV * -0.06)
            return p

        # -- Phase 3: f = 30..39 (turn to can, grab handle, crisp lid flick at LID_OFF=35!) --
        if f < 39:
            turn_k = D.ramp(f, 30.0, 35.5)
            G_ = flat(F * (1.0 - turn_k) + Fd * turn_k)
            Lg = left_of(G_)
            reach_k = D.ramp(f, 31.5, 35.0)
            flick_k = D.antic_action(f, 34.0, 35.0, 37.0, 39.0, antic=-0.04, over=1.06, end=0.85)
            h = 390.0 - 14.0 * reach_k if f <= 35 else 388.0
            bow = 20.0 + 14.0 * reach_k - 12.0 * max(0.0, flick_k)
            p = g.stand(G_, height=h, at=spot, bow=bow, side=-5.0 * max(0.0, flick_k),
                        feet=feet, foot_fronts=ff, foot_lifts=flifts)
            rest_palm = p.joint(CHEST) + UPV * -45.0 + G_ * 155.0 + Lg * 95.0
            handle = can + UPV * 72.0
            tossed = handle + Ld * 215.0 + UPV * 22.0 + Fd * 45.0
            if f <= 35:
                palm = D.arc_lerp(rest_palm, handle, reach_k, UPV * 35.0 + Lg * 25.0)
            else:
                palm = D.arc_lerp(handle, tossed, min(max(flick_k, 0.0), 1.08), UPV * 50.0 + Fd * 25.0)
            g.hand_to(p, palm, K.unit(-UPV * 0.55 + G_ * 0.55 + Lg * (0.28 * max(0.0, flick_k))), roll=-78.0)
            g.rest_right(p)
            g.look(p, can - p.joint(HEAD))
            return p

        # -- Phase 4: f = 39..52 (ABRUPT FERAL TRASH-GREMLIN LUNGE & frantic rummage!) --
        if f < 52:
            dip = min(1.12, max(0.0, D.deadpan_whip(f, 38.2, 42.4, 46.0, hold_amp=0.04, over=1.14, end=1.0)))
            dip_arm = D.ramp(f, 38.5, 43.0, D.smoothstep)
            stir_ph = (f - 42.5) * math.pi / 2.6 if f >= 43 else 0.0
            stir_w = D.window(f, 42.5, 51.5, 1.5, 1.5)
            sx = math.sin(stir_ph) * stir_w
            sy = math.cos(stir_ph) * stir_w
            # Legs settle cleanly via dip_arm at f=43 (0-bit delta f=44..51!) while torso whips via deadpan_whip!
            h = 388.0 - 44.0 * dip_arm
            bow = 18.0 + 40.0 * dip - 4.5 * sy
            side = -6.0 * dip_arm + 9.0 * sx
            p = g.stand(Fd, height=h, at=spot, bow=bow, side=side,
                        feet=feet, foot_fronts=ff, foot_lifts=flifts)
            tossed = can + UPV * 72.0 + Ld * 185.0 + Fd * 40.0
            deep = can + UPV * (-126.0 + 18.0 * sy) + Fd * (50.0 * sx) + Ld * (32.0 * sy)
            palm = D.arc_lerp(tossed, deep, dip_arm, UPV * 70.0)
            g.hand_to(p, palm, K.unit(-UPV * 0.78 + Fd * (0.34 + 0.14 * sx)), roll=-74.0)
            if f >= 43:
                p.local[R_UPPER], p.local[R_FORE] = r_bal_loc[0].copy(), r_bal_loc[1].copy()
            else:
                p.local[R_UPPER] = K.slerp(g._rest_r[0], r_bal_loc[0], dip_arm)
                p.local[R_FORE] = K.slerp(g._rest_r[1], r_bal_loc[1], dip_arm)
            g.look(p, can + UPV * -55.0 - p.joint(HEAD))
            if 44 <= f <= 48:
                # Feral trash-gremlin torso shudder while diving into the garbage (arms untouched to protect budget & pop!)
                p.turn(WAIST, Fd, 5.5 * (1.0 if (f & 1) == 0 else -1.0))
            return p

        # -- Phase 5: f = 52..60 (THE FIND! Rises holding the eclair to the heavenly light) --
        if f < 60:
            up_k = D.ramp(f, 51.8, 56.5, D.ease_out)
            admire = 1.0 if f >= 57 else D.ramp(f, 55.0, 57.0)
            h = 354.0 + 58.0 * up_k
            bow = 50.0 * (1.0 - up_k) - 6.0 * up_k
            p = g.stand(Fd, height=h, at=spot, bow=bow, side=4.5 * admire,
                        feet=feet, foot_fronts=ff, foot_lifts=flifts)
            if f >= 57:
                p.local[L_UPPER], p.local[L_FORE], p.local[L_HAND] = l_find_loc[0].copy(), l_find_loc[1].copy(), l_find_loc[2].copy()
            else:
                deep = can + UPV * -108.0
                aloft = p.joint(CHEST) + UPV * 212.0 + Fd * 192.0 + Ld * 68.0
                palm = D.arc_lerp(deep, aloft, up_k, Fd * 58.0 + Ld * 42.0)
                pt = K.unit((-UPV * 0.78 + Fd * 0.32) * (1.0 - up_k) + (Fd * 0.95 - Ld * 0.30) * up_k)
                g.hand_to(p, palm, pt, roll=-74.0 - 21.0 * up_k)
            g.rest_right(p)
            g.look(p, (p.joint(CHEST) + UPV * 212.0 + Fd * 192.0 + Ld * 68.0) - p.joint(HEAD) + Ld * (45.0 * admire))
            return p

        # -- Phase 6: f = 60..70 (trots happily home with the eclair; Shot C starts at 62) --
        if f < 70:
            u = (f - 60.0) / 10.0
            su = D.smoothstep(u)
            G_ = flat(Fd * (1.0 - su) + F * su)
            Lg = left_of(G_)
            at_xz = spot * (1.0 - su) + home * su
            bob = abs(math.sin(u * 2.0 * math.pi))
            p = g.stand(G_, height=404.0, at=at_xz, bow=-4.0 * (1.0 - su) + 4.0 * su,
                        side=4.0 * math.sin(u * 2.0 * math.pi),
                        feet=feet, foot_fronts=ff, foot_lifts=flifts)
            palm = p.joint(CHEST) + UPV * (170.0 * (1.0 - su) + 88.0 * su + 10.0 * bob) + G_ * 190.0 + Lg * 68.0
            g.hand_to(p, palm, G_ * 0.95 - Lg * 0.32, roll=-95.0)
            g.rest_right(p)
            g.look(p, palm - p.joint(HEAD))
            return p

        # -- Phase 7: f = 70..73 (D-2..D+1: juicy cartoon chomp! Steady legs to fit GRENADE 3688B!) --
        if f <= DL + 1:
            bk = D.ramp(f, 69.8, DL + 0.8, D.ease_out)
            chomp = D.ramp(f, DL - 0.5, DL + 1.0)
            p = g.stand(F, height=404.0, at=home, bow=5.0 + 14.0 * bk,
                        feet=feet, foot_fronts=ff, foot_lifts=flifts)
            mouth = g.mouth(p)
            carry = p.joint(CHEST) + UPV * 88.0 + F * 190.0 + L * 68.0
            at_mouth = mouth + F * 45.0 + UPV * -36.0 + L * 22.0
            palm = D.arc_lerp(carry, at_mouth, bk, UPV * 24.0 + L * 20.0)
            pt = K.unit((F * 0.95 - L * 0.32) * (1.0 - bk) + (-F * 0.25 - L * 0.45 + UPV * 0.45) * bk)
            g.hand_to(p, palm, pt, roll=-95.0 + 20.0 * bk)
            g.rest_right(p)
            p.turn(HEAD, np.cross(UPV, F), 12.0 * bk + 5.0 * chomp)
            return p

        # -- Phase 8: f = DL+2..DL+6 (74..78: blissful heaven savour, pure SLERP mouth->sav kills f=75 pop!) --
        if f <= DL + 6:
            k = D.ramp(f, DL + 1.0, DL + 4.0, D.smoothstep)
            sway = math.sin((f - (DL + 1.0)) * math.pi / 2.8)
            G_ = yawed(F, 40.0 * k)
            p = g.stand(G_, height=404.0, at=home, bow=16.0 * (1.0 - k) - 10.0 * k, side=5.5 * sway * k,
                        feet=feet, foot_fronts=ff, foot_lifts=flifts)
            if f >= DL + 4:
                p.local[L_UPPER], p.local[L_FORE], p.local[L_HAND] = l_sav_loc[0].copy(), l_sav_loc[1].copy(), l_sav_loc[2].copy()
            else:
                p.local[L_UPPER] = K.slerp(l_bite_loc[0], l_sav_loc[0], k)
                p.local[L_FORE] = K.slerp(l_bite_loc[1], l_sav_loc[1], k)
                p.local[L_HAND] = K.slerp(l_bite_loc[2], l_sav_loc[2], k)
            g.rest_right(p)
            p.turn(HEAD, np.cross(UPV, G_), 14.0 * (1.0 - k) - 24.0 * k)
            p.turn(HEAD, G_, 11.0 * sway * k)
            return p

        # -- Phase 9: f = DL+7..DL+11 (79..83: CAUGHT! Abrupt deadpan_whip electro-shock double-take at Mrs. Enright!) --
        if f <= DL + 11:
            wh = min(1.22, max(0.0, D.deadpan_whip(f, DL + 6.5, DL + 9.0, DL + 11.5, hold_amp=0.05, over=1.24, end=1.0)))
            snap = min(1.0, wh)
            jolt = min(1.15, wh)
            G_ = yawed(T, 28.0 * snap)
            Lg = left_of(G_)
            # Legs snap to full shocked height on f=80 and hold steady f=80..83 -> punchier shock AND saves ~36B in GRENADE!
            h = 424.0 if f >= DL + 8 else 404.0
            p = g.stand(G_, height=h, at=home, bow=-8.0 - 9.0 * jolt, side=-5.5 * jolt,
                        feet=feet, foot_fronts=ff, foot_lifts=flifts)
            palm = p.joint(CHEST) + UPV * (105.0 + 48.0 * min(jolt, 1.0)) + G_ * 165.0 + Lg * 62.0
            g.hand_to(p, palm, G_ * 0.90 - Lg * 0.28 + UPV * (0.28 * min(jolt, 1.0)), roll=-90.0)
            g.prop_to(p, p.joint(R_UPPER) + UPV * (-220.0 + 72.0 * min(jolt, 1.0)) - G_ * 25.0 - Lg * 50.0)
            g.look(p, K.unit(T * (1.0 - snap) + her * snap + UPV * 0.08))
            D.rage_tremor(p, f, G_, Lg, amp=0.32 * snap, torso_deg=6.0, arm_deg=1.8, head_deg=1.6, seed=11)
            p.local[L_COLLAR] = g.stance.local[L_COLLAR].copy()
            p.local[R_COLLAR] = g.stance.local[R_COLLAR].copy()
            return p

        # -- Phase 10+11: f = DL+12..DL+23 (84..95: pure SLERP windup -> 1f apex hold -> violent whip release at f=91 -> self-endangering over-rotation stumble!) --
        if f <= DL + 23:
            w_k = D.ramp(f, DL + 11.0, DL + 15.0, D.ease_in_out)
            h_k = D.ramp(f, DL + 16.0, DL + 23.0, D.ease_in_out)
            G_ = yawed(F, 66.0 * (1.0 - w_k))
            h = 424.0 - 40.0 * w_k - 22.0 * h_k
            bow = -14.0 - 5.0 * w_k + 54.0 * h_k
            side = -4.0 * (1.0 - w_k) + 8.0 * w_k - 18.0 * h_k
            p = g.stand(G_, height=h, at=home, bow=bow, side=side,
                        feet=feet, foot_fronts=ff, foot_lifts=flifts)
            if f <= DL + 15:
                _slerp_arms(p, l_cgt_loc, l_wnd_loc, r_cgt_loc, r_wnd_loc, w_k)
            elif f == DL + 16:
                _slerp_arms(p, l_wnd_loc, l_wnd_loc, r_wnd_loc, r_wnd_loc, 0.0)
            elif f <= DL + 19:
                t1 = D.ramp(f, DL + 16.0, DL + 19.2, D.smoothstep)
                _slerp_arms(p, l_wnd_loc, l_rel_loc, r_wnd_loc, r_rel_loc, t1)
            else:
                t2 = D.ramp(f, DL + 19.2, DL + 23.0, D.smoothstep)
                _slerp_arms(p, l_rel_loc, l_hrl_loc, r_rel_loc, r_hrl_loc, t2)
            g.look(p, K.unit(her * (1.0 - w_k) + (F + UPV * (0.20 - 0.34 * h_k)) * w_k))
            if f >= DL + 19:
                # Self-endangering over-rotation stumble right on the whip follow-through!
                D.recoil_knockback(p, f, DL + 18.8, 6.5, F, L, back_deg=-16.0, twist_deg=22.0, arm_flail=3.5)
            return p

        # -- Phase 12: f = DL+24..DL+35 (96..107: over-rotation stumble settle -> horrified hand to mouth; steady legs + rest right!) --
        if f <= DL + 35:
            u = D.ramp(f, DL + 26.0, DL + 30.0)
            face_k = D.ramp(f, DL + 29.5, DL + 33.5)
            p = g.stand(F, height=362.0, at=home, bow=35.0 - 15.0 * u, side=-9.0 * (1.0 - u),
                        feet=feet, foot_fronts=ff, foot_lifts=flifts)
            if f <= DL + 29:
                p.local[L_UPPER], p.local[L_FORE], p.local[L_HAND] = l_hrl_loc[0].copy(), l_hrl_loc[1].copy(), l_hrl_loc[2].copy()
            else:
                out_palm = p.joint(L_UPPER) + L * 36.0 + UPV * 48.0 + F * 232.0
                m = g.mouth(p)
                mouth_palm = m + F * 75.0 + L * 58.0 + UPV * -12.0
                palm = D.arc_lerp(out_palm, mouth_palm, face_k, L * 42.0 + UPV * 30.0)
                pt = K.unit((F * 0.92 - UPV * 0.32) * (1.0 - face_k) + (-L * 0.45 + UPV * 0.60 + F * 0.35) * face_k)
                g.hand_to(p, palm, pt, roll=-76.0 - 12.0 * face_k)
            if f <= DL + 26:
                t_r = D.ramp(f, DL + 24.0, DL + 26.0)
                p.local[R_UPPER] = K.slerp(r_hrl_loc[0], g._rest_r[0], t_r)
                p.local[R_FORE] = K.slerp(r_hrl_loc[1], g._rest_r[1], t_r)
            else:
                g.rest_right(p)
            g.look(p, F + UPV * (-0.12 - 0.12 * u))
            return p

        # -- Phase 13: f = DL+36..DL+45 (108..117: HORRIFIED GUILTY BLAST CROUCH + 15Hz guilt tremor! Local-steady arms save ~90B!) --
        if f <= DL + 45:
            fk = D.ramp(f, DL + 35.5, DL + 39.0, D.ease_out)
            shudder = (1.0 if (f & 1) == 0 else -1.0) if (DL + 39 <= f <= DL + 42) else 0.0
            h = 362.0 - 20.0 * fk
            bow = 20.0 + 24.0 * fk + 4.5 * shudder
            p = g.stand(F, height=h, at=home, bow=bow, side=-6.0 * fk + 7.0 * shudder,
                        feet=feet, foot_fronts=ff, foot_lifts=flifts)
            if f >= DL + 40:
                p.local[L_UPPER], p.local[L_FORE], p.local[L_HAND] = l_fl_loc[0].copy(), l_fl_loc[1].copy(), l_fl_loc[2].copy()
                p.local[R_UPPER], p.local[R_FORE] = r_fl_loc[0].copy(), r_fl_loc[1].copy()
            else:
                m = g.mouth(p)
                p0 = m + F * 75.0 + L * 58.0 + UPV * -12.0
                p1 = m + F * 82.0 + L * 78.0 + UPV * 62.0
                g.hand_to(p, D.arc_lerp(p0, p1, fk, L * 28.0),
                          K.unit(-L * 0.55 + UPV * 0.72 + F * 0.25), roll=-88.0)
                g.prop_to(p, p.joint(R_UPPER) + UPV * (-215.0 + 255.0 * fk) + F * (30.0 + 155.0 * fk) - L * 45.0)
            p.turn(HEAD, np.cross(UPV, F), 18.0 * fk)
            p.turn(HEAD, UPV, 2.5 * shudder)
            return p

        # -- Phase 14: f = DL+46..DL+51 (118..123: grounded step back to g.stance! Pure SLERP arms kills f=120 pop!) --
        rec = D.ramp(f, DL + 45.0, DL + 50.5)
        G_ = flat(F * (1.0 - rec) + g.front0 * rec)
        h = 350.0 + (abs(st.root[1]) - 350.0) * rec
        p = g.stand(G_, height=h, at=home, bow=36.0 * (1.0 - rec), side=-4.0 * (1.0 - rec),
                    feet=feet, foot_fronts=ff, foot_lifts=flifts)
        p.local[L_UPPER] = K.slerp(l_fl_loc[0], st.local[L_UPPER], rec)
        p.local[L_FORE] = K.slerp(l_fl_loc[1], st.local[L_FORE], rec)
        p.local[L_HAND] = K.slerp(l_fl_loc[2], st.local[L_HAND], rec)
        p.local[R_UPPER] = K.slerp(r_fl_loc[0], st.local[R_UPPER], rec)
        p.local[R_FORE] = K.slerp(r_fl_loc[1], st.local[R_FORE], rec)
        if rec > 0.55:
            p = K.blend(p, st, D.smoothstep((rec - 0.55) / 0.45))
        return p

    poses = [pose_at(f) for f in range(N)]
    return {0: finish_clip(g, poses, weapon=STASH, overlap=0.0,
                           limb_speed=37.5, hand_speed=22.0,
                           about="trash eclair: the can, the dig, the bite, the hurl")}


def build(sheets: Path | None = None) -> dict:
    g = George()
    out = {"trash_closeup": trash_closeup(g)} | {f"trash_{k}": c for k, c in trash_throw(g).items()}
    if sheets:
        for name, c in out.items():
            K.preview(g.rig, c, sheets / f"{name}.png", title=f"George: {name} ({c.frames()} frames)",
                      frames=list(range(0, c.frames(), 4)), yaws=(0, -40, 90, 200), close=True)
    return out


def eclair_bits(path: Path) -> Path:
    """Trash Eclair: the three shards Grenade Bomb's blast throws (the 26 x 25, 24 x 22 and 15 x 13 corners of
    GRENADE.BIN's sheet at (261, 2), (283, 2), (315, 0)) as bits of eclair: choux pastry, a chocolate top, cream
    squeezed out of the broken side. In that palette row (row 0) index 1 is the brightest and 15 the darkest, and
    mod/limits/george.toml recolours the row from chocolate to cream, so: dark = chocolate, middle = pastry, bright
    = cream. Indices only (an indexed PNG, 0 = not drawn): drawn here, nothing of FF7's picture."""
    from PIL import Image
    w, h = 70, 27
    idx = np.zeros((h, w), np.uint8)
    for x0, y0, bw, bh, tilt in ((0, 0, 26, 25, 0.25), (22, 0, 24, 22, -0.3), (54, 0, 15, 13, 0.15)):
        yy, xx = np.mgrid[0:bh, 0:bw]
        u = (xx - bw / 2 + 0.5) / (bw / 2 - 0.5)
        v = (yy - bh / 2 + 0.5) / (bh / 2 - 0.5)
        u, v = u * math.cos(tilt) - v * math.sin(tilt), u * math.sin(tilt) + v * math.cos(tilt)
        inside = (u ** 2 / 1.0 + v ** 2 / 0.62) < 1.0                     # a fat lozenge: a chunk of eclair
        shade = 0.5 + 0.5 * (-u * 0.35 - v * 0.65)                         # lit from the top left
        pastry = np.clip(np.rint(9 - 3 * shade), 6, 10)
        top = v < -0.05 + 0.08 * np.sin(u * 7)                               # the chocolate glaze, a wavy edge
        glaze = np.clip(np.rint(14 - 2 * shade), 12, 14)
        glaze = np.where((v < -0.45) & (u > -0.5) & (u < 0.1), 11, glaze)    # its shine
        cream = (u > 0.62) & (np.abs(v) < 0.45)                              # the broken end: cream
        c = np.where(cream, np.clip(np.rint(3 - 2 * shade), 1, 3), np.where(top, glaze, pastry))
        c = np.where(inside, c, 0).astype(np.uint8)
        sub = idx[y0:y0 + bh, x0:x0 + bw]
        idx[y0:y0 + bh, x0:x0 + bw] = np.where(c > 0, c, sub)
    im = Image.fromarray(idx, "P")
    im.putpalette([v for i in range(16) for v in (255 - 16 * i, 220 - 14 * i, 170 - 11 * i)] + [0] * 3 * 240)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def cream_blast(path: Path) -> Path:
    """Trash Eclair's blast: the palette of the 8-bit fire page beside GRENADE.BIN's 4-bit sheet, which is the
    sheet's last row (y 255, all 1024 texels: 256 colours, four 4-bit texels each). FF7's runs from white (0)
    through yellow and orange to dark red (129), then 126 unused zeros. This is the mod's own ramp in the same
    order: whipped cream, custard, caramel, milk chocolate, dark chocolate; every colour with the STP bit FF7's
    have (the blast is drawn additively), the unused ones left 0. Written as 4-bit indices (`paste`)."""
    from PIL import Image
    stops = [(0, (31, 31, 29)), (1, (31, 30, 25)), (20, (30, 27, 18)), (48, (28, 20, 9)), (90, (20, 11, 4)),
             (129, (7, 3, 1))]
    cols = []
    for i in range(256):
        if i > 129:
            cols.append(0)
            continue
        for (a, ca), (b, cb) in zip(stops, stops[1:]):
            if a <= i <= b:
                t = (i - a) / max(b - a, 1)
                r, gg, bb = (round(x + (y - x) * t) for x, y in zip(ca, cb))
                break
        cols.append(0x8000 | (bb << 10) | (gg << 5) | r)
    nib = np.array([(c >> s) & 15 for c in cols for s in (0, 4, 8, 12)], np.uint8)[None, :]
    nib = np.where(nib == 0, 0, nib)
    im = Image.fromarray(nib, "P")
    im.putpalette([v for i in range(16) for v in (16 * i, 16 * i, 16 * i)] + [0] * 3 * 240)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


# -- the eclair and the cream: GRENADE's own meshes (T327) ---------------------------------------------------------
#
# Grenade Bomb's blast is drawn from five battle-format meshes in GRENADE.BIN (docs/LIMITS.md "New geometry"):
# 0x21EC4 the textured blast dome, 0x22870 the glow dome over it (flat orange, drawn additively), 0x23384 the
# band, 0x24378 the flat ring that flashes out and grows where it lands (an annulus, r 1360-2000, grey inside, black
# outside: drawn additively) and 0x2460C the ground disc. Two are replaced, in their own frames and sizes:

RING, GLOW = 0x24378, 0x22870
CHOC, CHOC_LIT = (70, 34, 12), (112, 58, 22)
PASTRY, PASTRY_LIT = (196, 140, 66), (226, 176, 98)
CREAM = (255, 246, 220)


def giant_eclair():
    """The ring as the eclair where it lands. The effect lays the ring flat on the floor, grows it from a speck to
    wider than the enemy party and draws it additively (seen: a round eclair came out flattened to its outline,
    and a doily under it washed it out to a white octagon), so the eclair is drawn as seen from above, flat: a long
    bun with a round end, golden choux pastry at the edges, the chocolate glaze down the middle (dark: it adds
    least, so it reads as the darker stripe), the other end bitten off, cream showing, with a bite out of it.
    In the ring's frame (y down, the ring at y 0, radius 2000; the eclair a little longer), within its 660 bytes."""
    from cameo_kit import facets, quad
    xs = (-2100, -1850, -1350, 0, 1250, 1650)                 # stations along it, the round end first
    ws = (260, 560, 700, 740, 710, 690)                       # its half-width at each
    bite = 1460                                               # the bite: the middle of the last station pulled back
    rows = []
    for x, w in zip(xs, ws):
        mid = bite if x == xs[-1] else x
        rows.append([(x, 0.0, -w), (mid, 0.0, -0.5 * w), (mid, 0.0, 0.5 * w), (x, 0.0, w)])
    tris, cols = [], []
    for s_, (a, b) in enumerate(zip(rows, rows[1:])):
        last = s_ == len(rows) - 2
        for k in range(3):
            for t in quad(a[k], b[k], b[k + 1], a[k + 1]):
                tris.append(t)
                cols.append(CREAM if last else CHOC if k == 1 else PASTRY_LIT)
    return facets(tris, cols, centre=(0, 1000, 0))


def cream_glow():
    """The glow dome as cream with a chocolate top: the same kind of dome as FF7's (about 18,000 across and
    15,800 high, drawn additively), the crown chocolate and the rest whipped cream."""
    from cameo_kit import facets, quad
    rx, ry, n = 18300.0, 15800.0, 12
    rows = [math.radians(a) for a in (24, 48, 70, 88)]
    pts = [[(rx * math.sin(a) * math.cos(2 * math.pi * i / n), -ry * math.cos(a) - 0.0,
             rx * math.sin(a) * math.sin(2 * math.pi * i / n)) for i in range(n)] for a in rows]
    top = (0.0, -ry, 0.0)
    tris, cols = [], []
    for i in range(n):
        tris.append((top, pts[0][i], pts[0][(i + 1) % n]))
        cols.append((150, 76, 30))
    for j in range(len(rows) - 1):
        for i in range(n):
            for t in quad(pts[j][i], pts[j + 1][i], pts[j + 1][(i + 1) % n], pts[j][(i + 1) % n]):
                tris.append(t)
                cols.append((150, 76, 30) if j == 0 else (255, 232, 180))
    return facets(tris, cols, centre=(0, 0, 0))


def mesh_entry(soup, at: int, semi: bool = False, note: str = "") -> dict:
    """snap_kit.mesh_json, with the polygons semi-transparent if `semi` (the glow dome is drawn additively, as
    FF7's is) and the old mesh's page fields."""
    from fs7 import battlemodel as bm
    like = {o: m for o, _, m in K.effect_meshes("GRENADE")}[at]
    if not semi:
        return K.mesh_json(soup, like, note)
    pos = np.rint(soup.pos).astype(int)
    col = np.clip(np.rint(soup.col), 0, 255).astype(int)
    tris = [("semi", 0, tuple((tuple(int(v) for v in pos[t, k]), tuple(int(v) for v in col[t, k])) for k in range(3)))
            for t in range(len(pos)) if len({tuple(pos[t, k]) for k in range(3)}) == 3]
    m = bm.build_mesh(tris, like)
    raw = m.encode()
    return {"hex": raw.hex(), "vertices": len(m.vertices), "polygons": len(m.polys), "bytes": len(raw),
            **({"about": note} if note else {})}


# The garbage can and the eclair in his hand are real meshes (T369): GRENADE's ring band (0x23384, 3,764 bytes) is
# emptied and its allocation holds a prop wrapper and the two meshes. The wrapper replaces the master thread
# (0x801B0C64, spawned at 0xF98) and draws after it, which is after the primitive-buffer reset thread (spawned first).
BAND, MASTER, PRIM = 0x23384, 0xC64, 0x801E4EB8
ECLAIR_UNTIL = 19                 # the hurl leaves his hand (clip frame ~20); the giant eclair lands at the enemies
TRASH_DELAY = 72                  # T418/T419: steps (15 a second) of the can and the dig before Grenade Bomb's own motion


GROUND = 0x2460C                  # T419: the blast's ground disc (r 22,161, flat on the floor): emptied, it holds the can
# T419 shots (george_snap_props.table_props), by raw step: (first, last, eye, focus), offsets from his floor point
# (world axes, y down; the can at CAN_AT, on his right; the props start at step 2: a written camera shows two frames late).
# Framed with the engine's projection (H 512, 320 x 240, the battle menu over the bottom 75 lines). A: the can alone, close and centred, the lid on; B: a wider
# two-shot from the front, his home just out of it, so he sidles in; C: FF7's own first framing of camera 0x48 (read
# back from the engine: eye (-1504, 117, -2250), focus (0, -430, 3)), so its glide carries on from it at TRASH_DELAY.
TRASH_SHOTS = [(0, SHOT_B - 1, (-1300, -560, -1550), (-790, -190, 100)),
               (SHOT_B, SHOT_C - 1, (-700, -650, -3300), (-450, -200, 40)),
               (SHOT_C, TRASH_DELAY - 1, (-1504, 117, -2250), (0, -430, 3))]


def band_props():
    """(mesh entries, code patches): the band and the ground disc emptied; the delay stub, the prop wrapper (props
    from a table, the T419 shots) and the lid, the garbage and the eclair in the band's allocation; the can in the
    ground disc's."""
    import george_snap_props as P
    from fs7 import battlemodel as bm, config
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        blob = d.read("MAGIC/GRENADE.BIN")
    finally:
        d.close()
    import elaine_storyboards as SB
    D = TRASH_DELAY
    entries, patches = {}, []
    alloc = {}
    for at in (BAND, GROUND):
        old = bm.Mesh.parse(blob, at)[0]
        empty = bm.Mesh([], [], old.pages).encode()
        entries[at] = {"hex": empty.hex(), "bytes": len(empty),
                       "about": "emptied: it houses the trash can's props" if at == BAND else "the blast's ground disc emptied: it houses the trash can"}
        alloc[at] = [at + ((len(empty) + 15) & ~15), at + len(old.encode())]

    def put(where, raw, what):
        at = alloc[where][0]
        assert at + len(raw) <= alloc[where][1], (what, hex(at + len(raw)), hex(alloc[where][1]))
        alloc[where][0] = (at + len(raw) + 15) & ~15
        patches.append({"at": hex(at), "old": bytes(len(raw)).hex(), "new": raw.hex(), "about": what})
        return at

    mesh = lambda soup: bytes.fromhex(K.mesh_json(soup)["hex"])          # noqa: E731
    can_at = put(GROUND, mesh(P.trash_can()), "the trash can: ribs, a rolled rim, dents (T419)")
    stub_at = put(BAND, SB.delay_stub(alloc[BAND][0], MASTER, D), "delay stub: FF7's master held back TRASH_DELAY steps (the can and the dig)")
    lid_at = put(BAND, mesh(P.can_lid()), "the lid on the can")
    top_at = put(BAND, mesh(P.can_top()), "the lid off: garbage in the can, the lid on the floor")
    eclair_at = put(BAND, mesh(P.hand_eclair()), "the eclair in his hand")
    shots = P.shot_table(TRASH_SHOTS)
    shots_at = put(BAND, shots, "the T419 camera shots: the can alone, the two-shot, FF7's close-up")
    table = P.prop_table([(can_at, -1, 2, D + 69, 0x20), (lid_at, -1, 2, LID_OFF, 0x20), (top_at, -1, LID_OFF + 1, D + 69, 0x20),
                          (eclair_at, L_HAND, ECLAIR_FROM, D + ECLAIR_UNTIL, 0x20)])
    table_at = put(BAND, table, "the prop table: can, lid, garbage and lid on the floor, eclair")
    code_at = alloc[BAND][0]
    code = P.table_props(stub_at, PRIM, code_at, table_at, shots_at, turn=True)      # T432: turned with him (back, pincer)
    put(BAND, code, "prop wrapper: the stub, the T419 shots, then the props")
    w = 0x801B0000 + code_at
    hook = struct.pack("<II", 0x3C040000 | ((w + 0x8000) >> 16), 0x24840000 | (w & 0xFFFF))
    patches.append({"at": "0xf98", "old": blob[0xF98:0xFA0].hex(), "new": hook.hex(),
                    "about": "spawn the prop wrapper in place of the master thread"})
    return entries, patches


def looks(clips: dict) -> dict[str, Path]:
    """Write the look files: slot -> file. Close-ups: 42 the garbage can (Trash Eclair)."""
    c = clips
    eclair_bits(OUT / "eclair-bits.png")
    cream_blast(OUT / "cream-blast.png")
    {
        "2-1": K.write(OUT / "trash-eclair.json", "barret", "2-1", "GRENADE", clips={0: c["trash_0"]},
                       intro=43,      # T418: the can can only be drawn once the effect runs, so the dig moved into clip 0
                       meshes={RING: mesh_entry(giant_eclair(), RING, note="the giant eclair, where it lands"),
                               GLOW: mesh_entry(cream_glow(), GLOW, semi=True, note="the glow dome: cream, a chocolate top"),
                               **band_props()[0]},
                       about="Trash Eclair: the eclair out of the garbage, a bite, Mrs. Enright sees, the hurl"),
    }
    path = OUT / "trash-eclair.json"
    data = json.loads(path.read_text())
    # T419: both scripts wait until the shots (george_snap_props.table_props) are done: camera frame 0 is about 41 steps
    # before the effect's step 0, so the glide starts at raw step TRASH_DELAY, from shot C (FF7's own framing)
    # FF7's camera runs about 36 steps ahead of the master (its first glide starts at camera frame 5, the master's
    # step 0 is camera frame ~41), so after the shots its first moves are shortened by that much: the glide round him
    # takes 9 frames (FF7: 45), the focus settles in 6 (25) and holds 18 (30); from the rise on, FF7's timing.
    data["camera"] = [{"id": 0x48, "script": 0, "offset": 11, "old": "05", "new": f"{42 + TRASH_DELAY:02x}"},
                      {"id": 0x48, "script": 0, "offset": 21, "old": "2d", "new": "09"},
                      {"id": 0x48, "script": 0, "offset": 23, "old": "2d", "new": "09"},
                      {"id": 0x48, "script": 1, "offset": 10, "old": "0a", "new": f"{42 + TRASH_DELAY:02x}"},
                      {"id": 0x48, "script": 1, "offset": 20, "old": "19", "new": "06"},
                      {"id": 0x48, "script": 1, "offset": 22, "old": "19", "new": "06"},
                      {"id": 0x48, "script": 1, "offset": 25, "old": "1e", "new": "12"}]
    data["code"] = band_props()[1] + [{"at": "0xcb0", "old": "4e54030c", "new": "00000000",
                                       "about": "no white-out at the blast (0x800D5138 at the master's step 40): it hid the eclair"}]
    path.write_text(json.dumps(data, separators=(",", ":")).replace("],[", "],\n[") + "\n")
    return {"2-1": path}



def closeup(g: George) -> K.Clip:
    """Model slot 43, the close-up every Snap! but Trash Eclair opens on (20 frames, FF7's idle length for BARRETT):
    vain smoothing of his crown with a proud Disney squash-rise, curved hand arc, smug double-pat and breathing hold."""
    F = yawed(g.front0, -10.0)
    L = left_of(F)
    home = g.stance.root[[0, 2]]
    feet0 = feet_at(home, F, width=85.0)
    ff0 = (F, F)

    def pose_at(f: int) -> K.Pose:
        # Anticipation dip (0..3) -> proud rise & double hair-smooth (4..12) -> confident sweeping return + breath (12..19)
        up = D.antic_action(f, 0.0, 2.5, 6.5, 9.0, antic=-0.16, over=1.08, end=1.0)
        down = D.ramp(f, 12.5, 18.0, D.ease_in_out)
        k = max(0.0, min(1.08, up)) * (1.0 - down)
        pat = math.sin((f - 5.5) * math.pi / 3.0) * D.window(f, 4.5, 13.0, 2.0, 2.5)
        b = D.breath_wave(f, period=24.0)
        h = 408.0 - 14.0 * max(0.0, -up) + 12.0 * min(k, 1.0) + 3.0 * b
        bow = 4.0 * max(0.0, -up) - 7.0 * min(k, 1.0) - 2.0 * down * (0.5 + 0.5 * b)
        p = g.stand(F, height=h, at=home, bow=bow, side=3.5 * pat + 2.0 * b,
                    feet=feet0, foot_fronts=ff0)
        rest_palm = p.joint(L_UPPER) + UPV * -195.0 + F * 80.0 + L * 55.0
        crown = p.joint(HEAD) + UPV * (158.0 + 16.0 * pat) - F * (35.0 + 20.0 * pat) + L * (56.0 + 12.0 * pat)
        palm = D.arc_lerp(rest_palm, crown, min(k, 1.0), L * 95.0 + F * 45.0)
        pt = K.unit((F * 0.45 - UPV * 0.85) * (1.0 - min(k, 1.0)) + (-L * 0.68 + F * 0.42 + UPV * 0.12) * min(k, 1.0))
        g.hand_to(p, palm, pt, roll=-25.0 - 55.0 * min(k, 1.0), pole=L + UPV * (-0.3 + 0.85 * min(k, 1.0)))
        g.prop_to(p, p.joint(R_UPPER) + UPV * (-225.0 + 14.0 * min(k, 1.0)) + F * 45.0 - L * 45.0)
        chin = D.ramp(f, 2.0, 14.0)
        p.turn(HEAD, np.cross(UPV, F), 5.0 * max(0.0, -up) - 13.0 * chin - 2.5 * b)
        p.turn(HEAD, F, 6.0 * pat)
        return p

    poses = [pose_at(f) for f in range(20)]
    return finish_clip(g, poses, weapon=STASH, overlap=0.55, spring=0.06,
                       limb_speed=30.0, hand_speed=22.0, fade_ends=2.0,
                       about="close-up: the vain head smooth")


# -- It's Not You (2-2, Hammerblow: H_BLOW) -------------------------------------------------------------------------
#
# Hammerblow removes the foe from the battle, so the Snap! is a break-up. FF7's clips: 0 and 1 (3 frames each) the
# run to the foe (the script's D1 move between them), 2 (14) the step in and the punch (frame 7-8), 3 (3) the step
# back. Entry 2 becomes the break-up, entry 3 the relief. The arm prop is stashed under the floor throughout: it
# would poke the foe while he holds its hands.

def its_not_you(g: George) -> dict[int, K.Clip]:
    F = ENEMY                                   # square to the foe for the scene
    L = left_of(F)
    ff7 = {e: g.rig.ff7("H_BLOW", e)[0] for e in range(4)}

    def at_xz(e: int, f: int) -> np.ndarray:
        if e == 2:                              # the talk: an arm's length from the foe (FF7's punch is inside it)
            return np.array([-50.0, -800.0])
        r = ff7[e][min(f, len(ff7[e]) - 1)].root
        return np.array([float(r[0]), float(r[2])])

    talk_xz = np.array([-50.0, -800.0])
    back_xz = at_xz(3, 2)
    Lt, Rt = feet_at(talk_xz, F, width=82.0)
    Lb, Rb = feet_at(back_xz, F, width=84.0)

    def prop_side(p: K.Pose) -> np.ndarray:
        return p.joint(R_UPPER) + UPV * -225.0 + F * 38.0 - L * 46.0

    # Clip 0 (3f): brisk animated trot toward the foe (compact & skate-free!)
    c0_poses = []
    for f in range(3):
        xz = at_xz(0, f)
        Lf, Rf = feet_at(xz, F, width=80.0)
        if f == 0:
            feet, lifts = (Lf + UPV * 60.0 - F * 35.0, Rf + F * 20.0), (0.85, 0.0)
        elif f == 1:
            feet, lifts = (Lf + UPV * 75.0 + F * 20.0, Rf + UPV * 45.0 - F * 20.0), (1.0, 0.6)
        else:
            feet, lifts = (Lf + F * 25.0, Rf + UPV * 68.0 + F * 15.0), (0.0, 0.9)
        h = 398.0 + (12.0 if f == 1 else 0.0)
        p = g.stand(F, height=h, at=xz, bow=9.0,
                    feet=feet, foot_fronts=(F, F), foot_lifts=lifts)
        g.rest_left(p)
        g.rest_right(p)
        c0_poses.append(p)

    # Precompute waist-local arm poses for H_BLOW's tight 2316B budget: holding hands, resting on shoulder,
    # open shrug, watch-check — during holds, WAIST & HEAD act warmly while arm bones encode as 0-bit deltas!
    _ref = g.stand(F, height=408.0, at=talk_xz, bow=10.0, feet=(Lt, Rt), foot_fronts=(F, F))
    g.hand_to(_ref, _ref.joint(CHEST) + F * 275.0 + UPV * 12.0 + L * 28.0, F * 0.82 - L * 0.48, roll=-24.0)
    g.prop_to(_ref, _ref.joint(CHEST) + F * 250.0 + UPV * -35.0 - L * 40.0)
    l_hold_loc = (_ref.local[L_UPPER].copy(), _ref.local[L_FORE].copy(), _ref.local[L_HAND].copy())
    r_cuff_loc = (_ref.local[R_UPPER].copy(), _ref.local[R_FORE].copy())

    _ref2 = g.stand(F, height=408.0, at=talk_xz, bow=11.0, feet=(Lt, Rt), foot_fronts=(F, F))
    g.hand_to(_ref2, _ref2.joint(CHEST) + F * 295.0 + UPV * 145.0 + L * 68.0, F * 0.72 + UPV * 0.20, roll=-74.0)
    l_pat_loc = (_ref2.local[L_UPPER].copy(), _ref2.local[L_FORE].copy(), _ref2.local[L_HAND].copy())
    # Hinge only the forearm upward for the 3 shoulder pats -> natural elbow pat, pop < 75, AND 0-bit deltas on L_UPPER & L_HAND!
    _ref2u = _ref2.copy()
    _ref2u.turn(L_FORE, np.cross(UPV, F), -16.5)
    l_pat_up = (l_pat_loc[0].copy(), _ref2u.local[L_FORE].copy(), l_pat_loc[2].copy())

    _ref3 = g.stand(F, height=412.0, at=back_xz, bow=-11.0, side=5.0, feet=(Lb, Rb), foot_fronts=(F, F))
    g.hand_to(_ref3, _ref3.joint(L_UPPER) + L * 185.0 + F * 112.0 + UPV * -110.0, L * 0.62 + F * 0.75, roll=-96.0)
    g.prop_to(_ref3, _ref3.joint(R_UPPER) - L * 185.0 + F * 112.0 + UPV * -110.0)
    l_shrug_loc = (_ref3.local[L_UPPER].copy(), _ref3.local[L_FORE].copy(), _ref3.local[L_HAND].copy())
    r_shrug_loc = (_ref3.local[R_UPPER].copy(), _ref3.local[R_FORE].copy())

    _ref4 = g.stand(F, height=412.0, at=back_xz, bow=7.5, side=-3.0, feet=(Lb, Rb), foot_fronts=(F, F))
    _w_pt = _ref4.joint(CHEST) + F * 185.0 + UPV * 82.0 - L * 22.0
    g.hand_to(_ref4, _w_pt, -L * 0.85 + F * 0.30 + UPV * 0.15, roll=-108.0)
    l_watch_loc = (_ref4.local[L_UPPER].copy(), _ref4.local[L_FORE].copy(), _ref4.local[L_HAND].copy())

    def set_l_arm(p: K.Pose, loc):
        p.local[L_UPPER], p.local[L_FORE], p.local[L_HAND] = loc[0].copy(), loc[1].copy(), loc[2].copy()

    def set_r_arm(p: K.Pose, loc):
        p.local[R_UPPER], p.local[R_FORE] = loc[0].copy(), loc[1].copy()

    def lerp_l_arm(p: K.Pose, a, b, t: float):
        p.local[L_UPPER] = K.slerp(a[0], b[0], t)
        p.local[L_FORE] = K.slerp(a[1], b[1], t)
        p.local[L_HAND] = K.slerp(a[2], b[2], t)

    # Precompute waist-local coil & push poses for ultra-compact, snappy Disney shove in H_BLOW (2316B)!
    _rcoil = g.stand(F, height=384.0, at=talk_xz, bow=-4.0, feet=(Lt, Rt), foot_fronts=(F, F))
    g.hand_to(_rcoil, _rcoil.joint(CHEST) + F * 155.0 + UPV * 65.0 + L * 55.0, K.unit(UPV * 0.85 + F * 0.35), roll=-84.0)
    g.prop_to(_rcoil, _rcoil.joint(CHEST) + F * 145.0 + UPV * 40.0 - L * 68.0)
    l_coil_loc = (_rcoil.local[L_UPPER].copy(), _rcoil.local[L_FORE].copy(), _rcoil.local[L_HAND].copy())
    r_coil_loc = (_rcoil.local[R_UPPER].copy(), _rcoil.local[R_FORE].copy())

    _rpush0 = g.stand(F, height=414.0, at=talk_xz, bow=20.0, feet=(Lt, Rt), foot_fronts=(F, F))
    g.hand_to(_rpush0, _rpush0.joint(CHEST) + F * 315.0 + UPV * 68.0 + L * 45.0, K.unit(UPV * 0.88 + F * 0.22), roll=-86.0)
    g.prop_to(_rpush0, _rpush0.joint(CHEST) + F * 305.0 + UPV * 55.0 - L * 55.0)
    l_push_loc = (_rpush0.local[L_UPPER].copy(), _rpush0.local[L_FORE].copy(), _rpush0.local[L_HAND].copy())
    r_push_loc = (_rpush0.local[R_UPPER].copy(), _rpush0.local[R_FORE].copy())

    def lerp_r_arm(p: K.Pose, a, b, t: float):
        p.local[R_UPPER] = K.slerp(a[0], b[0], t)
        p.local[R_FORE] = K.slerp(a[1], b[1], t)

    # Clip 1 (41f): insincere eerie deadpan setup (0..25) -> ABRUPT passive-aggressive meltdown slaps & agitation (26..40)!
    c1_poses = []
    for f in range(41):
        land_k = 0.0 if f == 0 else 1.0
        hold_k = D.ramp(f, 3.0, 6.0, D.smoothstep)
        # Abrupt deadpan_whip snap from insincere calm into frantic passive-aggressive shoulder-slapping!
        pat_wh = min(1.0, max(0.0, D.deadpan_whip(f, 26.0, 27.4, 28.0, hold_amp=0.0, over=1.18, end=1.0)))
        # Insincere overly-stiff nod (keeps deadpan hold quiet -> saves bytes in H_BLOW for c2/c3 chaos!)
        nod = 1.0 if f == 15 else 0.0
        pat_lift = 1.0 if f in (30, 34, 38) else 0.0
        agit = (1.0 if f == 30 else -1.0) if f in (30, 38) else 0.0
        h = 392.0 + 16.0 * land_k
        bow = 14.0 * (1.0 - land_k) + 8.0 * land_k * (1.0 - hold_k) + (10.0 + 9.0 * nod) * hold_k * (1.0 - pat_wh) + (14.0 + 3.0 * pat_lift) * pat_wh
        p = g.stand(F, height=h, at=talk_xz, bow=bow, side=6.5 * agit,
                    feet=(Lt, Rt), foot_fronts=(F, F))

        if f <= 2:
            g.rest_left(p)
            g.rest_right(p)
        elif f <= 6:
            lerp_l_arm(p, g._rest_l, l_hold_loc, hold_k)
            lerp_r_arm(p, g._rest_r, r_cuff_loc, hold_k)
        elif f <= 25:
            set_l_arm(p, l_hold_loc)
            set_r_arm(p, r_cuff_loc)
        elif f <= 28:
            lerp_l_arm(p, l_hold_loc, l_pat_loc, pat_wh)
            set_r_arm(p, r_cuff_loc)
        else:
            lerp_l_arm(p, l_pat_loc, l_pat_up, pat_lift)
            set_r_arm(p, r_cuff_loc)

        tilt_k = D.ramp(f, 2.5, 6.0)
        tilt = 22.0 * tilt_k * (1.0 - 0.55 * pat_wh)
        p.turn(HEAD, F, tilt)
        p.turn(HEAD, np.cross(UPV, F), 7.0 * hold_k + 9.0 * nod + 3.0 * pat_lift)
        c1_poses.append(p)

    # Clip 2 (18f): insincere calm pause (0..8) -> ABRUPT PASSIVE-AGGRESSIVE MELTDOWN + held Tex-Avery freeze-frame shove (f=14..17)!
    c2_poses = []
    for f in range(18):
        if f == 12:
            # Crisp 1-frame held meltdown coil (copies f=11 spasm pose -> punchier anticipation AND 0-bit delta in H_BLOW!)
            c2_poses.append(c2_poses[11].copy())
            continue
        if f >= 15:
            # Held asymmetric cursed-spasm shove freeze-frame on f=15..17 -> hilarious shock hold AND 0-bit deltas in H_BLOW!
            c2_poses.append(c2_poses[14].copy())
            continue
        sigh = 1.0 if f == 4 else 0.0
        melt_wh = D.deadpan_whip(f, 8.8, 11.0, 14.0, hold_amp=0.0, over=1.26, end=1.0)
        c_in = min(1.0, max(0.0, melt_wh))
        p_out = D.ramp(f, 12.0, 14.0, D.ease_out)
        h = 408.0 if f <= 10 else (376.0 if f == 11 else 416.0)
        bow = 11.0 - 5.0 * sigh - 22.0 * c_in * (1.0 - p_out) + 18.0 * p_out
        p = g.stand(F, height=h, at=talk_xz, bow=bow, feet=(Lt, Rt), foot_fronts=(F, F))

        if f <= 9:
            set_l_arm(p, l_pat_loc)
            set_r_arm(p, r_cuff_loc)
        elif f <= 11:
            lerp_l_arm(p, l_pat_loc, l_coil_loc, c_in)
            lerp_r_arm(p, r_cuff_loc, r_coil_loc, c_in)
        else:
            lerp_l_arm(p, l_coil_loc, l_push_loc, p_out)
            lerp_r_arm(p, r_coil_loc, r_push_loc, p_out)

        tilt = 14.0 * (1.0 - c_in)
        p.turn(HEAD, F, tilt)
        p.turn(HEAD, np.cross(UPV, F), -5.0 * sigh - 6.0 * c_in * (1.0 - p_out) + 8.0 * p_out)
        if f in (11, 13, 14):
            D.cursed_spasm(p, f, F, L, amp=0.80, freq=1.85, head_deg=2.6)
            p.local[L_COLLAR] = g.stance.local[L_COLLAR].copy()
            p.local[R_COLLAR] = g.stance.local[R_COLLAR].copy()
        c2_poses.append(p)

    # Clip 3 (36f): DRAMATIC RECOIL SLUMP step-back (0..5) -> exhausted palms-up slump shrug (5..15) -> deadpan watch check (16..35)!
    l_c3 = [(-1.0, -1.0, Lt, F), (0.0, 3.6, Lb, F)]
    r_c3 = [(-1.0, -1.0, Rt, F), (0.8, 4.6, Rb, F)]
    c3_poses = []
    for f in range(36):
        bk_u = D.ramp(f, 0.0, 4.6)
        xz = talk_xz * (1.0 - bk_u) + back_xz * bk_u
        lp, lf, lw = foot_track(l_c3, float(f), lift=72.0)
        rp, rf, rw = foot_track(r_c3, float(f), lift=72.0)
        sh_in = D.ramp(f, 2.0, 5.0, D.smoothstep)
        sh_out = D.ramp(f, 16.0, 18.0, D.smoothstep)
        shrug_k = sh_in * (1.0 - sh_out)
        shrug_b = 1.0 if f == 11 else 0.0
        w_in = D.ramp(f, 16.0, 19.0, D.smoothstep)
        done_k = 1.0 if f >= 33 else 0.0
        watch_k = w_in * (1.0 - done_k)
        watch_t = 1.0 if f == 24 else 0.0
        h = 390.0 if f == 3 else 412.0
        bow = 18.0 * (1.0 - bk_u) - 16.0 * shrug_k - 5.0 * shrug_b + 7.5 * watch_k - 3.0 * done_k
        side = 6.5 * shrug_k - 3.0 * watch_k
        p = g.stand(F, height=h, at=xz, bow=bow, side=side,
                    feet=(lp, rp), foot_fronts=(lf, rf), foot_lifts=(lw, rw))

        if f <= 5:
            lerp_l_arm(p, l_push_loc, l_shrug_loc, sh_in)
            lerp_r_arm(p, r_push_loc, r_shrug_loc, sh_in)
        elif f <= 15:
            set_l_arm(p, l_shrug_loc)
            set_r_arm(p, r_shrug_loc)
        elif f <= 19:
            lerp_l_arm(p, l_shrug_loc, l_watch_loc, w_in)
            lerp_r_arm(p, r_shrug_loc, g._rest_r, sh_out)
        else:
            set_l_arm(p, l_watch_loc)
            g.rest_right(p)

        p.turn(HEAD, F, 14.0 * shrug_k + 6.0 * watch_t)
        p.turn(HEAD, np.cross(UPV, F), -14.0 * shrug_k - 5.0 * shrug_b + 20.0 * watch_k + 4.5 * watch_t - 5.0 * done_k)
        p.turn(HEAD, UPV, -12.0 * watch_k)
        # Dramatic torso/head recoil slump as he staggers back from his own shove (arm_flail=0 keeps H_BLOW <= 2316B!)
        if 1 <= f <= 4:
            D.recoil_knockback(p, f, 0.3, 4.7, F, L, back_deg=24.0, twist_deg=14.0, arm_flail=0.0)
        c3_poses.append(p)

    return {0: finish_clip(g, c0_poses, weapon=STASH, overlap=0.0, limb_speed=37.5, hand_speed=22.0,
                           about="it's not you: brisk trot in"),
            1: finish_clip(g, c1_poses, weapon=STASH, overlap=0.0, limb_speed=37.5, hand_speed=22.0,
                           about="it's not you: the hands, the tilt, the pats"),
            2: finish_clip(g, c2_poses, weapon=STASH, overlap=0.0, limb_speed=37.5, hand_speed=22.0,
                           about="it's not you: the send-off"),
            3: finish_clip(g, c3_poses, weapon=STASH, overlap=0.0, limb_speed=37.5, hand_speed=20.0,
                           about="it's not you: the relieved shrug, the watch")}


# -- The Fire (1-1, Big Shot: HVSHOT; T389) ----------------------------------------------------------------------------
#
# The birthday party: George smells smoke, screams and bowls straight through the foe in a panic sprint, arms
# flailing, the way he shoved past the kids and the old ladies. Big Shot's camera, by time: the close-up (model slot
# 37: the sniff, the take, the scream, held through the aura and the banner); clip 0 (24 frames) on him from his front
# left: head whipping round, arms up, running on the spot, the crouch to bolt; then the script's D1 move carries him
# PAST the foe (a negative distance: he stops beyond it) while clip 1 (the sprint) plays, so he goes through it as
# Big Shot's hit lands (the effect's clock: the camera cuts to the foe for the hit about 1.8 s into clip 0); clip 2 on
# the far side, in the foe's shot: hands on knees, panting; he looks back, sees everyone looking, straightens up and
# tugs his jacket; FA takes him home as the wide shot comes.

def speed_guard(limit: float = 40.0):
    """Per-clip continuity guard for every bone (degrees per 15 fps frame): a faster turn (a flail, an IK flip) is
    slerped part of the way (Mikola: no limbs swinging through odd in-betweens); applied after the neck guard."""
    prev = None

    def apply(p, f):
        nonlocal prev
        if prev is not None:
            for i, (a, b) in enumerate(zip(prev, p.local)):
                ang = math.degrees(math.acos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))
                if ang > limit:
                    p.local[i] = K.slerp(a, b, limit / ang)
        prev = [m.copy() for m in p.local]
        return p
    return apply


def guarded():
    neck, speed = K.natural_neck(HEAD), speed_guard()
    return lambda p, f: speed(neck(p, f), f)


FIRE_PAST = -1800                # D1's distance: beyond the foe (FF7's Hammerblow stops 1200 short of it)
FIRE_SIDE = 600                  # D1's second operand (a sideways offset?): clear of the foe that hides him
FIRE_DASH = 6                    # D1's frames: the sprint clip's length


def the_fire(g: George) -> tuple[K.Clip, dict[int, K.Clip]]:
    F = ENEMY
    L = left_of(F)
    home = g.stance.root[[0, 2]].copy()
    L0, R0 = feet_at(home, F, width=85.0)
    Ls, Rs = feet_at(home, F, width=104.0, step=-18.0)   # wide startled stance for the scream

    # -- Model slot 37 (20f): deadpan calm sniff (0..9) -> ABRUPT deadpan_whip FERAL SCREAM + terror spasm (10..19)! --
    l_m37 = [(-1.0, -1.0, L0, F), (10.5, 14.5, Ls, F)]
    r_m37 = [(-1.0, -1.0, R0, F), (11.2, 15.2, Rs, F)]
    m37_poses = []
    for f in range(20):
        lp, lf, lw = foot_track(l_m37, float(f), lift=62.0)
        rp, rf, rw = foot_track(r_m37, float(f), lift=62.0)
        sniff_k = D.ramp(f, 0.5, 3.8)
        sn1 = D.antic_pulse(f, 2.0, 2.8, 3.8, 5.0, antic=-0.12, over=1.0)
        sn2 = D.antic_pulse(f, 5.0, 5.8, 6.8, 8.2, antic=-0.12, over=1.0)
        sn_nod = sn1 + sn2
        # Eerie calm setup -> ABRUPT deadpan_whip snap into feral scream (arms smoothstep so L_HAND pop < 84!)
        scr_wh = D.deadpan_whip(f, 9.6, 14.8, 18.5, hold_amp=0.04, over=1.14, end=1.0)
        scr_v = min(1.0, max(0.0, scr_wh))
        scr_arm = D.ramp(f, 10.5, 16.0, D.smoothstep)
        coil_w = D.window(f, 8.8, 13.0, 1.8, 1.8)
        h = 408.0 - 6.0 * sniff_k * (1.0 - scr_v) - 34.0 * coil_w + 12.0 * scr_wh
        bow = 10.0 * sniff_k * (1.0 - scr_v) + 14.0 * coil_w - 16.0 * scr_wh
        p = g.stand(F, height=h, at=home, bow=bow,
                    feet=(lp, rp), foot_fronts=(lf, rf), foot_lifts=(lw, rw))
        m = g.mouth(p)
        p_calm = p.joint(L_UPPER) + UPV * -195.0 + F * 65.0 + L * 48.0
        p_sniff = m + F * (140.0 - 34.0 * sn_nod) + L * 88.0 + UPV * (-18.0 + 22.0 * sn_nod)
        p_scream = p.joint(HEAD) + UPV * 68.0 + L * 132.0 + F * 82.0
        p_mid = D.arc_lerp(p_calm, p_sniff, sniff_k, L * 42.0)
        palm = D.arc_lerp(p_mid, p_scream, scr_arm, L * 44.0 + UPV * 18.0) - F * (20.0 * coil_w)
        pt_mid = K.unit((F * 0.45 - UPV * 0.82) * (1.0 - sniff_k) + (-L * 0.55 + UPV * 0.58 + F * 0.30) * sniff_k)
        pt = K.unit(pt_mid * (1.0 - scr_arm) + (UPV * 0.82 - L * 0.38 + F * 0.24) * scr_arm)
        roll = -30.0 * (1.0 - max(sniff_k, scr_arm)) - 82.0 * max(sniff_k, scr_arm)
        g.hand_to(p, palm, pt, roll=roll, pole=L - UPV * 0.45)

        r_calm = p.joint(R_UPPER) + UPV * -225.0 + F * 40.0 - L * 45.0
        r_scream = p.joint(HEAD) + UPV * 80.0 - L * 140.0 + F * 82.0
        rtip = D.arc_lerp(r_calm, r_scream, scr_arm, -L * 45.0 + UPV * 20.0)
        g.prop_to(p, rtip, pole=-L - UPV * 0.45)

        look_yaw = 24.0 * math.sin((f - 7.0) * math.pi / 2.2) * D.window(f, 6.5, 11.2, 1.2, 1.2)
        p.turn(HEAD, np.cross(UPV, F), -18.0 * sniff_k + 8.0 * sn_nod + 9.0 * coil_w - 24.0 * scr_v)
        p.turn(HEAD, UPV, look_yaw)
        if f >= 14:
            # Sharp terror shudder on scream peak (calibrated so m37 pop < 86!)
            D.rage_tremor(p, f, F, L, amp=0.45 * scr_v, torso_deg=6.0, arm_deg=2.2, head_deg=2.0, seed=3)
        m37_poses.append(p)

    closeup_clip = finish_clip(g, m37_poses, weapon=STASH, overlap=0.40, spring=0.05,
                               limb_speed=37.5, hand_speed=19.0, fade_ends=2.0,
                               about="the fire: deadpan sniff -> abrupt feral scream")

    # -- Clip 0 (24f): ABRUPT FERAL WINDMILL PANIC shoving imaginary grandmas/kids out of the way! (ff7 pop=228 -> limit 296!) --
    Lc0, Rc0 = feet_at(home, F, width=94.0, step=44.0)
    c0_poses = []
    for f in range(24):
        fl_w = min(1.0, max(0.0, D.deadpan_whip(f, 0.8, 4.2, 7.5, hold_amp=0.06, over=1.22, end=1.0)))
        run_w = D.window(f, 4.5, 17.5, 2.5, 2.5)
        coil_w = D.ramp(f, 17.0, 23.0)
        ph = (f - 4.5) * math.pi / 3.4
        l_lift = (max(0.0, math.sin(ph)) ** 1.35) * run_w
        r_lift = (max(0.0, -math.sin(ph)) ** 1.35) * run_w
        l_fwd = max(0.0, l_lift - 0.38) * 34.0
        r_fwd = max(0.0, r_lift - 0.38) * 34.0
        if f < 17:
            lp = Ls + UPV * (70.0 * l_lift) + F * l_fwd
            rp = Rs + UPV * (70.0 * r_lift) + F * r_fwd
            flifts = (l_lift, r_lift)
        else:
            lp, _, lw = step_foot_clean(Ls, Lc0, F, F, float(f), 17.0, 21.0, lift=74.0)
            rp, _, rw = step_foot_clean(Rs, Rc0, F, F, float(f), 18.5, 22.5, lift=70.0)
            flifts = (lw, rw)

        bounce = abs(math.sin(ph)) * run_w
        shove = math.sin(f * 0.85)
        shove_c = math.cos(f * 0.85)
        h = 408.0 - 24.0 * bounce - 52.0 * coil_w
        bow = -15.0 * (1.0 - fl_w) + (18.0 + 10.0 * run_w) * fl_w * (1.0 - coil_w) + 36.0 * coil_w
        side = 10.0 * shove * run_w
        p = g.stand(F, height=h, at=home, bow=bow, side=side,
                    feet=(lp, rp), foot_fronts=(F, F), foot_lifts=flifts)

        # Violent windmill shoves pushing imaginary grandmas & children aside left-right-left-right!
        p_scr = p.joint(HEAD) + UPV * 68.0 + L * 132.0 + F * 82.0
        p_flail = p.joint(HEAD) + UPV * (95.0 + 62.0 * shove_c) + L * (155.0 + 55.0 * shove) + F * (90.0 + 68.0 * max(0.0, shove))
        p_sprint0 = p.joint(HEAD) + UPV * 112.0 + L * 150.0 + F * 55.0
        palm = D.arc_lerp(D.arc_lerp(p_scr, p_flail, fl_w, L * 36.0), p_sprint0, coil_w, L * 25.0)
        pt_fl = K.unit(UPV * (0.55 + 0.30 * shove_c) + L * (0.35 * shove) + F * (0.60 + 0.25 * max(0.0, shove)))
        pt = K.unit(pt_fl * (1.0 - coil_w) + (UPV * 0.72 + F * 0.58) * coil_w)
        g.hand_to(p, palm, pt, roll=-82.0, pole=L - UPV * 0.45)

        r_scr = p.joint(HEAD) + UPV * 80.0 - L * 140.0 + F * 82.0
        r_flail = p.joint(HEAD) + UPV * (95.0 - 62.0 * shove_c) - L * (155.0 - 55.0 * shove) + F * (90.0 + 68.0 * max(0.0, -shove))
        r_sprint0 = p.joint(HEAD) + UPV * 102.0 - L * 150.0 + F * 55.0
        rtip = D.arc_lerp(D.arc_lerp(r_scr, r_flail, fl_w, -L * 36.0), r_sprint0, coil_w, -L * 25.0)
        g.prop_to(p, rtip, pole=-L - UPV * 0.45)

        look_yaw = 36.0 * math.sin((f - 2.0) * math.pi / 2.4) * D.window(f, 2.0, 12.0, 1.5, 2.0)
        p.turn(HEAD, np.cross(UPV, F), -22.0 * (1.0 - fl_w) - 12.0 * coil_w)
        p.turn(HEAD, UPV, look_yaw)
        # Feral panic spasm + 15Hz terror tremor (collars kept 0-delta -> saves ~120B in HVSHOT, pop < 260!)
        panic_amp = fl_w * (1.0 - 0.75 * coil_w)
        D.cursed_spasm(p, f, F, L, amp=0.55 * panic_amp, freq=1.65, head_deg=2.2)
        D.rage_tremor(p, f, F, L, amp=0.62 * panic_amp, torso_deg=8.5, arm_deg=6.0, head_deg=2.2, seed=7)
        p.local[L_COLLAR] = g.stance.local[L_COLLAR].copy()
        p.local[R_COLLAR] = g.stance.local[R_COLLAR].copy()
        c0_poses.append(p)

    # -- Clip 1 (6f, FIRE_DASH): full-tilt feral windmill charge plowing straight through everyone! --
    c1_poses = []
    for f in range(FIRE_DASH):
        u = f / max(FIRE_DASH - 1, 1)
        ph = u * math.pi
        a = math.sin(ph)
        c = math.cos(ph)
        h = 372.0 + 40.0 * a
        p = g.stand(F, height=h, at=home, bow=36.0 - 4.0 * a, side=10.0 * c)
        base = np.array([p.root[0], -ANKLE_H, p.root[2]])
        lf = base + L * 76.0 + F * (72.0 * c) + UPV * (72.0 + 54.0 * a)
        rf = base - L * 76.0 - F * (72.0 * c) + UPV * (72.0 + 54.0 * (1.0 - a))
        g.plant(p, F, feet=(lf, rf), foot_fronts=(F, F), foot_lifts=(0.85, 0.85))
        top = p.joint(HEAD) + UPV * 106.0
        g.hand_to(p, top + L * (150.0 + 28.0 * a) + F * (62.0 - 22.0 * a) + UPV * (20.0 * c),
                  K.unit(UPV * 0.70 + F * 0.62 + L * (0.14 * a)), roll=-82.0, pole=L - UPV * 0.45)
        g.prop_to(p, top - L * (150.0 - 28.0 * a) + F * (62.0 + 22.0 * a) - UPV * (20.0 * c),
                  pole=-L - UPV * 0.45)
        p.turn(HEAD, np.cross(UPV, F), -12.0)
        p.turn(HEAD, F, 7.0 * c)
        D.cursed_spasm(p, f, F, L, amp=0.45, freq=1.70, head_deg=2.0)
        p.local[L_COLLAR] = g.stance.local[L_COLLAR].copy()
        p.local[R_COLLAR] = g.stance.local[R_COLLAR].copy()
        c1_poses.append(p)

    # -- Clip 2 (26f): violent stumble recoil +600*L -> hyperventilating terror pant -> abrupt deadpan_whip jacket tug! --
    aside_xz = home + L[[0, 2]] * 600.0
    L_c2_0, R_c2_0 = feet_at(home, F, width=85.0)
    L_c2_1, R_c2_1 = feet_at(aside_xz, F, width=106.0)
    L_c2_2, R_c2_2 = feet_at(aside_xz, yawed(F, 26.0), width=92.0)

    l_c2 = [
        (-1.0, -1.0, L_c2_0 + UPV * 68.0, F),
        (0.0, 5.2, L_c2_1, F),
        (17.2, 21.8, L_c2_2, yawed(F, 26.0)),
    ]
    r_c2 = [
        (-1.0, -1.0, R_c2_0 + UPV * 68.0, F),
        (1.2, 6.4, R_c2_1, F),
        (18.5, 23.0, R_c2_2, yawed(F, 26.0)),
    ]
    c2_poses = []
    for f in range(26):
        stag_u = D.ramp(f, 0.0, 6.2)
        xz = home * (1.0 - stag_u) + aside_xz * stag_u
        lp, lf, lw = foot_track(l_c2, float(f), lift=84.0)
        rp, rf, rw = foot_track(r_c2, float(f), lift=84.0)
        pant_in = D.ramp(f, 2.0, 7.2)
        straight = min(1.0, max(0.0, D.deadpan_whip(f, 16.5, 21.2, 24.5, hold_amp=0.02, over=1.10, end=1.0)))
        straight_arm = D.ramp(f, 17.0, 22.0, D.smoothstep)
        back_k = D.ramp(f, 12.5, 17.5) * (1.0 - 0.35 * D.ramp(f, 22.0, 24.5))
        gasp = (math.sin((f - 7.0) * math.pi / 2.2) ** 2) * D.window(f, 7.0, 14.0, 1.5, 1.5)
        tug = D.antic_pulse(f, 20.5, 21.8, 23.0, 24.5, antic=-0.22, over=1.05)
        G_ = yawed(F, 26.0 * D.ramp(f, 16.5, 21.5))
        Lg = left_of(G_)

        # Steady pant crouch on f=14..16 and upright f=22..25 saves ~65B in HVSHOT while torso/arms still act!
        h_pant = 358.0 + (24.0 * gasp if f <= 13 else 0.0)
        h = (398.0 * (1.0 - pant_in)
             + h_pant * pant_in * (1.0 - straight_arm)
             + 410.0 * straight_arm)
        bow = (30.0 * (1.0 - pant_in)
               + (52.0 - 11.0 * gasp) * pant_in * (1.0 - straight)
               + (-4.0 + 5.0 * max(0.0, tug)) * straight)
        p = g.stand(G_, height=h, at=xz, bow=bow, side=6.0 * math.sin(f * 0.75) * (1.0 - pant_in),
                    feet=(lp, rp), foot_fronts=(lf, rf), foot_lifts=(lw, rw))

        top = p.joint(HEAD) + UPV * 100.0
        knee_base = np.array([p.root[0], -228.0, p.root[2]])
        p_fl = top + L * 148.0 + F * 45.0
        p_kn = knee_base + Lg * 105.0 + G_ * 92.0
        p_jkt = p.joint(CHEST) + G_ * 148.0 + Lg * 58.0 + UPV * (-48.0 - 24.0 * tug)

        p_low = D.arc_lerp(p_fl, p_kn, pant_in, L * 65.0 + F * 45.0)
        palm = D.arc_lerp(p_low, p_jkt, straight_arm, Lg * 52.0 + UPV * 32.0)
        pt_low = K.unit((UPV * 0.72 + F * 0.58) * (1.0 - pant_in) + (-UPV * 0.58 + G_ * 0.65) * pant_in)
        pt = K.unit(pt_low * (1.0 - straight_arm) + (-UPV * 0.85 + G_ * 0.35) * straight_arm)
        roll = (-82.0 * (1.0 - pant_in) - 35.0 * pant_in) * (1.0 - straight_arm) - 78.0 * straight_arm
        g.hand_to(p, palm, pt, roll=roll, pole=Lg - UPV * 0.45)

        r_fl = top - L * 148.0 + F * 45.0
        r_kn = knee_base - Lg * 105.0 + G_ * 92.0
        r_jkt = p.joint(R_UPPER) + UPV * (-220.0 - 16.0 * tug) + G_ * 45.0 - Lg * 45.0
        rtip = D.arc_lerp(D.arc_lerp(r_fl, r_kn, pant_in, -L * 65.0 + F * 45.0), r_jkt, straight_arm, -Lg * 40.0)
        g.prop_to(p, rtip, pole=-Lg - UPV * 0.45)

        p.turn(HEAD, UPV, 42.0 * back_k)
        p.turn(HEAD, np.cross(UPV, G_), 8.0 * gasp - 11.0 * straight)
        # Violent stumble recoil on arrival (f=1..7) + trembling panic pant (f=8..16, collars 0-delta, pop < 86!)
        D.recoil_knockback(p, f, 0.5, 7.0, F, L, back_deg=16.0, twist_deg=14.0, arm_flail=6.0)
        if 8 <= f <= 16:
            D.rage_tremor(p, f, G_, Lg, amp=0.35 * (0.4 + 0.6 * gasp), torso_deg=4.5, arm_deg=1.5, head_deg=1.6, seed=5)
            p.local[L_COLLAR] = g.stance.local[L_COLLAR].copy()
            p.local[R_COLLAR] = g.stance.local[R_COLLAR].copy()
        c2_poses.append(p)

    clips = {
        0: finish_clip(g, c0_poses, weapon=STASH, overlap=0.0, limb_speed=39.0, hand_speed=24.0,
                       about="the fire: feral windmill panic shoving grandmas/kids"),
        1: finish_clip(g, c1_poses, weapon=STASH, overlap=0.0, limb_speed=37.5, hand_speed=22.0,
                       about="the fire: feral windmill sprint"),
        2: finish_clip(g, c2_poses, weapon=STASH, overlap=0.0, limb_speed=37.5, hand_speed=20.0,
                       about="the fire: stumble recoil, panting, everyone saw"),
    }
    return closeup_clip, clips


def fire_script() -> str:
    """Big Shot's script ('ec 2c e5 ee') with the close-up in slot 37, the dash past the foe and the walk home."""
    d = struct.pack("<hhB", FIRE_PAST, FIRE_SIDE, FIRE_DASH).hex()
    return f"e8 fc 25 e0 ea f4 19 f3 ec 2c d1 {d} 2d 2e fa f0 1d e5 ee"




# Toupee (1-2, Mindblow: M_BREAK): the hairpiece on his head (T389), flying at the foe and landing on its head (T445)
TOUPEE_PRIM = 0x801D5FE0         # M_BREAK's primitive pointer (lw a3, 0x5FE0 before its mesh draws)
# T445: one routine round M_BREAK's buffer-reset thread (0x9F4, spawned at 0xA84: it lives from the effect's start to its
# end) draws the toupee on his head, in flight and on the foe, on its own count of calls (c: 1 on the effect's first
# frame, as the master's step + 1; 15 a second). Mindblow's hit is the master's step 22 (c 23).
TOUPEE_LAUNCH = 10               # the last call with the toupee on his head (T389-T438: step 14, a flight of 0.5 s nobody saw)
TOUPEE_FLIGHT = 12               # calls in the air: it lands on the foe's head at c 22, the hit (the sparkles) at 23
TOUPEE_LIFT = 520                # the arc's height over the straight line
TOUPEE_SPIN = 0x1C0              # a frisbee: 1/4096 turns a call about the vertical (2.4 turns in the flight)
TOUPEE_TILT = 0x120              # tipped towards the camera in the air, so its spinning top shows
TOUPEE_LAND_DY = -150            # its rim from the foe's focus bone (y down; the mesh's own rim is 100 over its origin)
TOUPEE_SCALES = (4096, 6144, 6144)   # on his head (life size), in flight (growing to 1.5), on the foe (1.5)
# The camera (T445), from the caster's and the target's floor points (george_snap_props._shot: d = target - caster,
# p its perpendicular, each point = caster + d fd + p fp, y up): a side-on two-shot, George at the left edge and the foe at
# the right, for the launch and the whole flight; then close on the foe from George's side, the toupee on its head
# in the sparkles. Offline projection (battle 300): heads at line 83, feet 153, 270 px apart (above the menu, 165).
# T446: the launch reads. From the effect's first call (the toupee's first frame) a close shot from his side, a little
# to his front (0.4 |d| off the line: head, toupee and the patting hands), through the fuss and three calls of the flight:
# the toupee lifts off his head and leaves the frame upwards towards the foe. Then a tracking shot (track 1: offsets from
# the toupee's own position, george_snap_props._shots; d and p still George -> foe) pans with it to the foe's head (the
# toupee grows from life size to TOUPEE_SCALES[1] over the flight, so it does not jump at the launch); then close on
# the foe from George's side, wearing it in the sparkles.
TOUPEE_LAUNCH_SHOT = (1, TOUPEE_LAUNCH + 3, (600, 1600, -820), (0, 0, -650), 0, 0)
# the camera's position takes effect ~2 calls after it is written (seen: the toupee sat ~140 px ahead of the frame's
# centre), so the tracking points lead it by two calls of its flight along d (TOUPEE_LEAD)
TOUPEE_LEAD = round(2 * 4096 / TOUPEE_FLIGHT)
TOUPEE_TRACK = (TOUPEE_LAUNCH_SHOT[1] + 1, TOUPEE_LAUNCH + TOUPEE_FLIGHT + 2, (TOUPEE_LEAD, 2600, -150),
                (TOUPEE_LEAD, 0, 100), 1, 1)
TOUPEE_ON_FOE = (TOUPEE_TRACK[1] + 1, 400, (2050, 1840, -850), (4096, 0, -460), 1)
# a big target (its focus bone over 900 up: the Guard Scorpion in battle 324; the tracking eye would pass through its
# claws): T445's wide two-shot for the flight, and the toupee lands on top of its dome (the cone over its body, ~2,800
# up; T445 landed it 600 over the focus bone, inside the cone): over its floor point (TOUPEE_PULL_BIG: all the way from
# the focus bone's x, z), TOUPEE_LAND_BIG over the focus bone (1,748 up), at TOUPEE_LAND_S_BIG; after the landing a high
# shot from George's side, level with the dome, holds it with the toupee on top (offline projection: the dome's top at
# x 160, line 69)
TOUPEE_FLIGHT_BIG = (TOUPEE_TRACK[0], TOUPEE_TRACK[1], (2048, 10600, -1600), (2250, 0, -900), 2)
TOUPEE_ON_BIG = (TOUPEE_TRACK[1] + 1, 400, (2800, 5200, -3600), (4096, 0, -2300), 2)
TOUPEE_LAND_BIG = -1080
TOUPEE_PULL_BIG = 4096
TOUPEE_LAND_S_BIG = 10240
TOUPEE_SHOTS = [TOUPEE_LAUNCH_SHOT, TOUPEE_TRACK, TOUPEE_ON_FOE, TOUPEE_FLIGHT_BIG, TOUPEE_ON_BIG]
# T446: Mindblow's ball thread (0x28) as a stub that ends itself on its first call (state -1)
TOUPEE_BALL_STUB = struct.pack("<9I", 0x3C028015, 0x8442169C, 0x3C038016, 0x24632978, 0x00021140, 0x00431021,
                               0x2403FFFF, 0x03E00008, 0xA4430000)
TOUPEE_SPARE = 0x5090            # M_BREAK's one mesh (Mindblow's ball, 2,076 bytes): emptied, it holds the counter, the
                                 # routine and the toupee

TOUPEE_LEAVES = TOUPEE_LAUNCH + 1   # Toupee: the clip frame the hairpiece leaves his head


def toupee_clip(g: George) -> K.Clip:
    """Mindblow's clip (30 frames): preposterously vain deadpan petting of the toupee (0..9) -> ABRUPT VIOLENT
    RIP/FLING at TOUPEE_LEAVES=11 with recoil_knockback stagger -> terrifying narcissistic rage_tremor bald-spot meltdown!"""
    F = yawed(g.front0, -10.0)
    L = left_of(F)
    home = g.stance.root[[0, 2]].copy()
    L0, R0 = feet_at(home, F, width=85.0)
    Lb, Rb = feet_at(home, F, width=106.0, step=-38.0)   # violent knockback stumble back on rip/launch!
    l_tr = [(-1.0, -1.0, L0, F), (11.0, 14.8, Lb, F)]
    r_tr = [(-1.0, -1.0, R0, F), (11.8, 15.6, Rb, F)]

    poses = []
    for f in range(30):
        lp, lf, lw = foot_track(l_tr, float(f), lift=64.0)
        rp, rf, rw = foot_track(r_tr, float(f), lift=58.0)

        # Beat 1 (0..9): preposterously vain deadpan petting (serene narcissist chin-up strokes)
        pet = math.sin(f * math.pi / 4.2) * (1.0 - D.ramp(f, 8.2, 9.5))
        proud = D.ramp(f, 1.5, 8.0) * (1.0 - D.ramp(f, 9.2, 10.6))
        # Beat 2 (9..16): ABRUPT VIOLENT RIP/FLING right at TOUPEE_LEAVES=11!
        rip_wh = D.deadpan_whip(f, 9.0, 11.6, 16.5, hold_amp=0.04, over=1.32, end=1.0)
        rip_pulse = D.punch_impact_pulse(f, 11.6, antic_frames=2.0, snap_frames=2.0, settle_frames=5.5, antic=-0.35, over=1.32)
        l_coil = max(0.0, -rip_pulse) / 0.35
        l_up = max(0.0, min(1.25, rip_wh)) * (1.0 - D.ramp(f, 14.0, 17.5))
        # Beat 3 (15..29): terrifying narcissistic rage_tremor & frantic bald-spot clutching!
        bald_k = D.ramp(f, 14.5, 18.0)
        nerv = math.sin((f - 18.0) * math.pi / 3.0) * D.ramp(f, 17.5, 19.5)
        look_yaw = (32.0 * math.sin((f - 20.5) * math.pi / 2.4)) * D.ramp(f, 20.0, 22.0)

        h = (408.0 + 10.0 * proud + 4.0 * pet
             - 18.0 * l_coil - 36.0 * min(l_up, 1.0)
             - 30.0 * bald_k + 8.0 * nerv)
        bow = (-8.0 * proud + 8.0 * l_coil - 18.0 * min(l_up, 1.0)
               + 26.0 * bald_k + 4.0 * abs(nerv))
        side = 4.0 * pet - 6.0 * bald_k + 4.5 * nerv
        p = g.stand(F, height=h, at=home, bow=bow, side=side,
                    feet=(lp, rp), foot_fronts=(lf, rf), foot_lifts=(lw, rw))

        top = p.joint(HEAD) + UPV * 172.0
        p_fuss = top + L * (44.0 + 16.0 * pet) + F * 12.0 + UPV * (12.0 * pet - 12.0 * l_coil)
        p_launch = p.joint(HEAD) + UPV * 224.0 + L * 145.0 + F * 155.0
        p_bald = p.joint(HEAD) + UPV * (158.0 + 8.0 * nerv) + L * 28.0 + F * 8.0

        l_w = min(l_up, 1.0)
        palm = D.arc_lerp(D.arc_lerp(p_fuss, p_launch, l_w, L * 42.0 + F * 40.0), p_bald, bald_k, L * 42.0 + UPV * 22.0)
        pt_1 = K.unit((-L * 0.60 + F * 0.40 - UPV * 0.28) * (1.0 - l_w) + (UPV * 0.55 + F * 0.65 - L * 0.15) * l_w)
        pt = K.unit(pt_1 * (1.0 - bald_k) + (-L * 0.72 + F * 0.26 - UPV * 0.35) * bald_k)
        g.hand_to(p, palm, pt, roll=-80.0 - 6.0 * l_w, pole=L - UPV * 0.45)

        r_fuss = top - L * (126.0 - 10.0 * pet) + F * 22.0 + UPV * (-32.0 + 10.0 * pet)
        r_launch = p.joint(HEAD) + UPV * 212.0 - L * 152.0 + F * 142.0
        r_bald = p.joint(HEAD) + UPV * (116.0 + 10.0 * nerv) - L * 90.0 + F * 78.0
        rtip = D.arc_lerp(D.arc_lerp(r_fuss, r_launch, l_w, -L * 38.0 + F * 35.0), r_bald, bald_k, -L * 35.0)
        g.prop_to(p, rtip, pole=-L - UPV * 0.45)

        p.turn(HEAD, F, 7.0 * pet + 5.0 * nerv)
        p.turn(HEAD, np.cross(UPV, F), -14.0 * proud - 20.0 * l_w + 15.0 * bald_k)
        p.turn(HEAD, UPV, look_yaw)

        # Self-endangering recoil knockback on the rip/fling (f=11..18) + terrifying 15Hz narcissistic rage_tremor (f=15..29)!
        D.recoil_knockback(p, f, 10.8, 7.5, F, L, back_deg=26.0, twist_deg=18.0, arm_flail=24.0)
        if bald_k > 0.05:
            D.rage_tremor(p, f, F, L, amp=0.95 * bald_k, torso_deg=11.0, arm_deg=11.0, head_deg=2.6, seed=13)
            D.cursed_spasm(p, f, F, L, amp=0.50 * bald_k, freq=1.90, head_deg=2.0)
        poses.append(p)

    return finish_clip(g, poses, weapon=STASH, overlap=0.35, spring=0.06,
                       limb_speed=39.0, hand_speed=24.0, fade_ends=2.0,
                       about="toupee: vain deadpan petting -> violent rip/fling + narcissistic rage tremor")


# T422: never bald on screen before the toupee flies. The close-up and the aura play before M_BREAK is loaded, so the
# toupee cannot draw there. Mindblow's camera (0x49, its alone) gets new scripts: through the close-up a close shot of
# his face from the front, framed below the hairline (the vain smoothing goes up out of frame: he is fixing his hair);
# through the aura the same, re-aimed for the idle pose (the attachment 0x0A frame turns with his pose); at
# TOUPEE_CUT, once the effect and so the toupee are drawn, a cut to a medium front shot with his head below the
# banner for the fuss; then FF7's own moves: the eye up and back for the launch, the focus to the foe. Camera frames
# count 15 a second from the confirm (the cut at frame 49 showed at 3.53 s of a take; the toupee first draws at
# 3.13 s, frame 43). The new scripts (49 + 48 bytes) do not fit FF7's (40 + 39), so they are written back to back
# into the space of a camera script no attack, item or enemy names (TOUPEE_SPACE, per CAMDAT file) and camera 0x49's
# table entries (every variant) point at them (`alias_id`, `skip`: snapcode.edit_camera).
TOUPEE_AURA = 20                  # the close-up clip (model slot 43) is 20 frames; then the aura, in the idle pose
TOUPEE_HOLD = 200                 # then the script waits (T446: the routine's shots hold the camera from the effect's start)
TOUPEE_CLOSE = ((-135, -150, -410), -195)    # eye (att 0x0A + x, y, z: -x/-z is his front) and focus height
TOUPEE_AURA_SHOT = ((-115, -110, -420), -245)
# Where the scripts go: a free script's space (id, table, variant) holding both, or the eye's and the focus's. Camera 188
# was used at first in CAMDAT1/2, but it is a KERNEL command's camera (section 0 names 180-197). T422 then took 369
# (CAMDAT0) and 230 (CAMDAT1/2), but SCENE.BIN's per-attack camera overrides name both (369: Schizo's attacks
# 0x2C6/0x2C7/0x2CD/0x2CE in scene 185; 230: attacks 0x49/0x52 in scenes 8, 9, 12, 48, 165, 187, 188), which
# `camera_users` did not read before T438.
# T438: camera 49 (0x31), which no limit, attack, command, item or override names, owns 0xA0 bytes in six cells (its
# three variants in both tables, after 48's, also unnamed; the same in all three files and on all three discs): both
# scripts go back to back at the start of its first eye script (97 bytes, its cells only; `snapcode.space_problems`).
# Not 48: five formations' battle-setup byte 0x13 (the pre-battle camera, a u8) is 48; that byte most likely indexes
# the scene's own camera placements, not CAMDAT, but 49 is named by nothing either way.
TOUPEE_SPACE = {"CAMDAT0.LZS": [(49, 0, 0)], "CAMDAT1.LZS": [(49, 0, 0)], "CAMDAT2.LZS": [(49, 0, 0)]}


def toupee_scripts() -> tuple[bytes, bytes]:
    """The close-up and the aura as T422; then the script waits out the effect: from the effect's first call (the toupee's
    first frame) the routine round the reset thread holds its own shots (T446: TOUPEE_TRACK, TOUPEE_ON_FOE; T445's
    medium front cut at camera frame 45 is gone)."""
    w = lambda n: bytes([0xF5, n, 0xF4])                                            # noqa: E731
    pack = lambda x, y, z: struct.pack("<hhh", x, y, z)                             # noqa: E731
    (ae, af), (be, bf) = TOUPEE_CLOSE, TOUPEE_AURA_SHOT
    eye = (b"\xdc\xf0\x0a" + pack(*ae) + w(TOUPEE_AURA) + b"\xe4\x0a" + pack(*be) + b"\x01" + w(TOUPEE_HOLD) + b"\xff")
    focus = (b"\xf9\x0a" + pack(0, af, 0) + w(TOUPEE_AURA) + b"\xe4\x0a" + pack(0, bf, 0) + b"\x01" + w(TOUPEE_HOLD)
             + b"\xff")
    return eye, focus


def toupee_camera(disc) -> list[dict]:
    """Camera edits for every CAMDAT file of `disc` (the base disc): the two scripts into TOUPEE_SPACE, camera 0x49's six
    table entries pointed at them (relocated_camera)."""
    return relocated_camera(disc, 0x49, *toupee_scripts(), TOUPEE_SPACE,
                            "Toupee: close on his face below the hairline (close-up, aura), medium on the toupee from the effect's start")


def relocated_camera(disc, cam: int, eye: bytes, focus: bytes, spaces: dict, about: str) -> list[dict]:
    """T422 (as toupee_camera): camera `cam`'s two scripts written into free scripts' space per CAMDAT file (`spaces`:
    file name -> [(id, table, variant)]: one space holds both back to back, two hold the eye and the focus) and the
    camera's six table entries pointed at them."""
    from fs7 import lzss, snapcode
    out, users = [], set(snapcode.camera_users(disc))       # T438: commands, items and enemy camera overrides too
    for name in snapcode.camera_files(disc):
        where = spaces[name.split("/")[-1]]
        data = lzss.decompress(disc.read(name))
        parts = [(where[0], eye + focus)] if len(where) == 1 else [(where[0], eye), (where[1], focus)]
        for (free, table, variant), blob in parts:
            assert free == cam or free not in users, (name, free)
            at = snapcode.script_at(data, table, free, variant)
            out.append({"id": free, "script": table, "variant": variant, "offset": 0, "file": name,
                        "old": data[at:at + len(blob)].hex(), "new": blob.hex(), "about": about + " (in a free script's space)"})
        mine = [e for e in out if e["file"] == name]
        assert not snapcode.space_problems(data, mine, {cam} | {w[0] for w in where}), snapcode.space_problems(
            data, mine, {cam} | {w[0] for w in where})
        targets = [(where[0], 0), (where[0], len(eye))] if len(where) == 1 else [(where[0], 0), (where[1], 0)]
        out += [{"id": cam, "script": s, "variant": v, "alias": w[2], "alias_id": w[0], "alias_script": w[1], "skip": skip,
                 "file": name} for s, (w, skip) in enumerate(targets) for v in range(3)]
    return out


# T422: Frogger had every shot from behind him (Ungarmax's camera 0x4E: front for the close-up and the aura, then
# behind him towards the foes for the whole effect), so his hands on the stick and the screen were never seen. A
# three-quarter front shot from his left (the cabinet stands at his front right, its screen turned to him) holds from
# FROG_FRONT[0] to FROG_FRONT[1] (camera frames, 15 a second from the confirm: the effect starts at ~45, the play clip at
# ~53): his face, the left hand on the knob, the glowing screen side-on; then FF7's shot behind him for the foes, its
# last move shortened to end where it did. Offsets from his floor point in attachment 0's frame (-z his front, the cabinet at +x, y from about his waist; it turns with him; found by trial). He faces the screen and the screen faces him, so no shot has both head-on: the eye is at his left, a little in front, so his face, his left hand on the knob and the slanted glowing screen all show.
FROG_FRONT = (46, 52)             # T446: was (50, 66); camera frame 50 is the effect's call ~7 (measured), so the close-up now ends
                                  # as the first frog leaves (call 4) and the shot behind him starts at the first hit (call 9)
FROG_BOW = 12                     # his hunch over the panel (T421: 22, with the knob at his chest; T430: the panel at his hips)
# T430: the shot from his left (+x, a little behind: the cabinet's side hides the knob from anywhere further front),
# looking down past his shoulder at the left hand on the red knob, his profile and the screen's glowing edge. Found
# by writing the camera in RAM per frame (eye 1,700 to his left, 1,540 up, 490 behind; focus 430 up just behind the
# knob), then scaled to the script: these offsets come out x1.5 for the eye (y a little more) and +155 up for the
# focus (read back from the camera in RAM)
FROG_FRONT_EYE, FROG_FRONT_FOCUS = (1133, -910, 333), (150, -275, -192)
FROG_CLOSE = (-400, -450, -500)   # T419's raised close-up, mirrored to his right (held through the aura: its 30-frame
                                  # drift is dropped for bytes, and at +x the eye stood inside the cabinet once it draws)


def frogger_scripts() -> tuple[bytes, bytes]:
    """T430: both scripts fit Ungarmax's own bytes (52 + 52, the same in CAMDAT0-2), so they are written in place.
    T422 relocated them into other cameras' space, and CAMDAT0's id 392 is the One-Winged Postman's (battle 924's AI names
    it through its enemy record's camera overrides, which `camera_users` reads since T438; supernova's camera.toml edits it): the build stopped there (a later fix moved it to
    198 v1, another camera's bytes); in place nothing else is touched. Dropped for bytes: the
    close-up's drift (the eye holds FROG_CLOSE through the aura) and the focus's 50-unit rise."""
    w = lambda n: bytes([0xF5, n, 0xF4])                                            # noqa: E731
    pk = lambda x, y, z: struct.pack("<hhh", x, y, z)                               # noqa: E731
    a, b = FROG_FRONT
    eye = (b"\xdf\xdc\xf0\x00" + pk(*FROG_CLOSE) + w(a)
           + b"\xe4\x00" + pk(*FROG_FRONT_EYE) + b"\x01" + w(b - a)
           + b"\xe4\x00" + pk(-400, -100, 700) + b"\x01" + w(1)
           + b"\xe4\x00" + pk(300, -200, 4200) + bytes([117 - b - 1]) + w(117 - b - 1) + b"\xff")
    focus = (b"\xdf\xf9\x00" + pk(0, -500, 0) + w(a)
             + b"\xe4\x00" + pk(*FROG_FRONT_FOCUS) + b"\x01" + w(b - a)
             + b"\xe5\x00" + pk(0, -500, 0) + b"\x01" + w(1)
             + b"\xe5\x00" + pk(0, -700, 0) + bytes([30]) + w(30) + b"\xff")
    return eye, focus


def frogger_camera(disc) -> list[dict]:
    """Camera 0x4E's two scripts rewritten in place in every CAMDAT file (its three variants share one script)."""
    from fs7 import lzss, snapcode
    out = []
    for name in snapcode.camera_files(disc):
        data = lzss.decompress(disc.read(name))
        for table, blob in enumerate(frogger_scripts()):
            at = snapcode.script_at(data, table, 0x4E, 0)
            room = snapcode.script_at(data, table ^ 1, 0x4E, 0) - at if table == 0 else snapcode.script_at(data, 0, 0x4F, 0) - at
            assert len(blob) <= room, (name, table, len(blob), room)
            out.append({"id": 0x4E, "script": table, "offset": 0, "file": name, "old": data[at:at + len(blob)].hex(),
                        "new": blob.hex(), "about": "Frogger: close-up and aura from the front, his hand on the stick from his left, then behind him to the foes"})
    return out


WIG_DROP = -100                   # T422: the wig's rim above the head bone's joint (the neck; y down): the fringe line
WIG_AT = (-8, -32)                # T422: its centre (world x, z) from the neck: his dome sits ~40 towards his face (-z)


def head_wig():
    """The toupee on his own head: a brown cap of hair over his crown with a fringe, world-aligned at his head
    bone (y down), small enough to read as hair, not a hat."""
    import cameo_kit as C
    # T422: the point 0x800D3994 gives is the head bone's joint (the neck; a marker pole seen in the engine), and his
    # crown is 144 above it, so the T389 cap (35-108 above the neck) was inside his head and never seen. The rim now
    # sits at his fringe line, the crown and the top just over his dome: a thin brown cap on the bald top
    ox, oz = WIG_AT
    rim = [(ox + 78 * math.cos(i * math.pi / 4), WIG_DROP + max(0.0, -math.sin(i * math.pi / 4)) * 40,
            oz + 72 * math.sin(i * math.pi / 4)) for i in range(8)]
    crown = [(ox + (x - ox) * .62, WIG_DROP - 50, oz + (z - oz) * .62) for x, _, z in rim]
    tris = []
    for i in range(8):
        j = (i + 1) % 8
        tris += C.quad(crown[i], crown[j], rim[j], rim[i])
        tris.append([crown[j], crown[i], (ox, WIG_DROP - 66, oz)])
    return C.facets(tris, (70, 36, 14), centre=(ox, WIG_DROP, oz), lit=(.2, .15))

# -- The Wallet (3-2, Ungarmax: ANGERMAX; T389) ------------------------------------------------------------------------
#
# His overstuffed Costanza wallet. Clip 0 (8 frames, the camera close behind his shoulder): he pats the back pocket and
# hauls the fat wallet out, both hands on it at his chest; clip 1 (8 frames, played five times while Ungarmax fires on
# its own clock): the wallet held out at the foes, bucking in his hands with every shot: each shot is a burst of
# receipts and cards (the muzzle flash disc 0xCCC0 rebuilt as a fan of paper and drawn solid), the spent casings
# (0xD560) are single receipts; clip 2: he stoops, picks up one receipt, tucks it into his jacket. The wallet is a
# real mesh in his left hand (a prop wrapper in place of the buffer-reset thread 0xB8C, in the flash disc's spare
# bytes). The look owns model slot 43 (see below).

WALLET_FLASH, WALLET_CASING = 0xCCC0, 0xD560
WALLET_RESET, WALLET_PRIM = 0xB8C, 0x801DDED4       # the primitive-buffer reset thread (spawned at 0xC1C)


def wallet_clips(g: George) -> dict[int, K.Clip]:
    F = ENEMY
    L = left_of(F)

    def arms(p, lh, rh, point, roll=-90.0):
        for bone in (L_UPPER, L_FORE, L_HAND, R_UPPER, R_FORE):
            p.local[bone] = g.stance.local[bone].copy()
        g.hand_to(p, lh, point, roll=roll, pole=L - UPV * 0.5)
        g.prop_to(p, rh, pole=-L - UPV * 0.5)

    def pocket(k):
        """The left hand at his back pocket (k 1: in it), the head turned to it."""
        p = g.stand(F, height=420, bow=4, side=-6 * k, width=85)
        hip = p.joint(L_THIGH)
        arms(p, hip - F * (90 + 60 * k) + L * 70 + UPV * -40, p.joint(R_UPPER) + UPV * -300 + F * 40 - L * 40,
             point=-UPV * 0.8 - F * 0.2, roll=0)
        p.turn(HEAD, UPV, 35 * k)
        return p

    def hold(out=0.0, kick=0.0, duck=0.0):
        """Both hands on the wallet at his chest (`out` 1: thrust at the foes); `kick` the recoil of a burst."""
        p = g.stand(F, height=420 - 20 * duck, bow=6 - 14 * kick + 10 * duck, width=95, step=30)
        c = p.joint(CHEST) + F * (170 + 140 * out - 60 * kick) + UPV * (-40 + 50 * kick)
        arms(p, c + L * 35, c - L * 45 + UPV * -20, point=F * 0.8 - L * 0.4, roll=-100)
        p.turn(HEAD, np.cross(UPV, F), 10 * kick - 6 * duck)
        return p

    def stoop(k, grab=0.0):
        p = g.stand(F, height=420 - 110 * k, bow=55 * k, width=110, step=40 * k)
        floor = np.array([p.root[0], -40.0, p.root[2]]) + F * 230 + L * 60
        arms(p, floor + UPV * (60 + 120 * (1 - k)) + UPV * 80 * grab, p.joint(R_UPPER) + UPV * -260 + F * 80 - L * 40,
             point=-UPV * 0.9 + F * 0.2, roll=0)
        return p

    def tuck(k):
        """Upright, the receipt tucked into the jacket at his chest, a pat, chin up: saved."""
        p = g.stand(F, height=420, bow=-4 * k, width=85)
        ch = p.joint(CHEST) + F * 120 + L * 80 + UPV * -30
        arms(p, ch, p.joint(R_UPPER) + UPV * -300 + F * 40 - L * 40, point=-UPV * 0.6 - L * 0.4, roll=-90)
        p.turn(HEAD, np.cross(UPV, F), -10 * k)
        return p

    neck = K.natural_neck(HEAD)
    c0 = [(0, g.stand(F, height=420)), (2, pocket(1)), (4, pocket(1)), (6, hold(0.2)), (7, hold(0.4))]
    c1 = [(0, hold(1, 0)), (2, hold(1, 1, 0.5)), (4, hold(1, 0)), (6, hold(1, 1, 0.5)), (7, hold(1, 0.3))]
    c2 = [(0, hold(0.6)), (4, stoop(1)), (7, stoop(1, 1)), (11, stoop(0.4, 1)), (14, tuck(1)), (17, tuck(1))]
    return {0: K.clip(c0, 8, weapon=STASH, extra=neck, about="the wallet: out of the back pocket"),
            1: K.clip(c1, 8, weapon=STASH, extra=guarded(), about="the wallet: bucking with every burst"),
            2: K.clip(c2, 18, weapon=STASH, extra=guarded(), about="the wallet: one receipt picked up and kept")}


def paper(w, h, col, at=(0, 0, 0), turn=0.0, both=False):
    """A flat card/receipt in the xy plane, centred at `at`, turned `turn` degrees about z (render flag 0x20 draws
    its back too; `both` adds the other winding for a renderer that culls)."""
    from cameo_kit import facets, quad
    a = math.radians(turn)
    rot = lambda x, y: (at[0] + x * math.cos(a) - y * math.sin(a), at[1] + x * math.sin(a) + y * math.cos(a), at[2])  # noqa: E731
    pts = [rot(-w / 2, -h / 2), rot(w / 2, -h / 2), rot(w / 2, h / 2), rot(-w / 2, h / 2)]
    return facets(quad(*pts) + (quad(*pts[::-1]) if both else []), col, lit=(0, 0))


def paper_burst():
    """The flash disc (flat, radius 2000, z 0) as a burst of paper: white receipts and coloured cards fanned out."""
    import cameo_kit as C
    cols = [(250, 250, 240), (60, 170, 80), (250, 250, 240), (230, 190, 40), (250, 250, 240), (60, 110, 220),
            (250, 250, 240), (220, 60, 50)]
    parts = []
    for i, col in enumerate(cols):
        a = i * math.tau / len(cols) + 0.3
        r = 700 + 500 * (i % 2)
        w, h = (420, 900) if col == (250, 250, 240) else (700, 450)
        parts.append(paper(w, h, col, (r * math.cos(a), r * math.sin(a), 0), math.degrees(a) + 20 * (i % 3)))
    parts.append(paper(500, 1000, (250, 250, 240), (0, 0, 0), 15))
    return C.Soup.join(parts)


def receipt():
    """A casing as a single receipt: a long white slip, in the casing's frame (radius 181)."""
    import cameo_kit as C
    from cameo_kit import facets, quad
    pts = [(-70, 0, -170), (70, 0, -170), (70, 0, 170), (-70, 0, 170)]
    return C.Soup.join([facets(quad(*pts) + quad(*pts[::-1]), (250, 250, 236), lit=(0, 0))])


def wallet_mesh():
    """George's wallet: a fat brown leather brick bursting with paper, for his left palm (world-aligned)."""
    import cameo_kit as C
    brown, paperc = (110, 62, 28), (245, 240, 220)
    return C.Soup.join([C.box((-110, -70, -45), (110, 70, 45), brown),
                        C.box((-95, -105, -30), (95, -70, 30), paperc)]).moved((0, -40, 0))


def wallet_patches(blob):
    """(the flash disc's mesh entry, the code patches): paper burst + wrapper + wallet in the disc's allocation,
    the burst and the receipt drawn solid, the wrapper spawned in place of the master thread."""
    import george_snap_props as P
    from fs7 import battlemodel as bm
    like = {o: m for o, _, m in K.effect_meshes("ANGERMAX")}
    cap = {o: n for o, n, _ in K.effect_meshes("ANGERMAX")}[WALLET_FLASH]
    burst = K.mesh_json(paper_burst(), like[WALLET_FLASH], "a burst of receipts and cards")
    raw = bytes.fromhex(burst["hex"])
    wallet = bytes.fromhex(K.mesh_json(wallet_mesh())["hex"])
    code_at = WALLET_FLASH + ((len(raw) + 15) & ~15)
    probe = P.bone_props(WALLET_RESET, [(0, 0, 0, 0, 0)], WALLET_PRIM, code_at)
    wallet_at = code_at + ((len(probe) + 15) & ~15)
    end = wallet_at + len(wallet)
    assert end <= WALLET_FLASH + cap, (hex(end), hex(WALLET_FLASH + cap))
    code = P.bone_props(WALLET_RESET, [(wallet_at, L_HAND, 0, 0x7FFE, 0x20)], WALLET_PRIM, code_at)
    wa = P.BASE + code_at
    hook = struct.pack("<II", 0x3C040000 | ((wa + 0x8000) >> 16), 0x24840000 | (wa & 0xFFFF))
    patches = [{"at": hex(code_at), "old": bytes(len(code)).hex(), "new": code.hex(),
                "about": "prop wrapper: the buffer reset, then the wallet at his left hand"},
               {"at": hex(wallet_at), "old": bytes(len(wallet)).hex(), "new": wallet.hex(), "about": "the wallet"},
               {"at": "0xc1c", "old": blob[0xc1c:0xc24].hex(), "new": hook.hex(),
                "about": "spawn the wallet wrapper in place of the buffer-reset thread (0xB8C)"},
               {"at": "0xddc8", "old": "a8000000", "new": "a0000000", "about": "the paper burst drawn solid, not added"},
               {"at": "0xde84", "old": "88000000", "new": "80000000", "about": "the receipts drawn solid"}]
    return burst, patches


# -- Frogger (3-2, Ungarmax: ANGERMAX; T389, after The Wallet was scrapped) -----------------------------------------
#
# The Frogger episode: a big arcade cabinet stands at his left (a mesh on the floor at his feet, drawn by a wrapper
# round ANGERMAX's buffer-reset thread). Clip 0: he steps up to it and grabs the joystick; clip 1 (x5, Ungarmax's
# shots): plays furiously, whole body waggling with the stick; every shot's flash disc (0xCCC0) is a big bright green
# frog, the casings (0xD560) little green frogs, the bursts at the foes green; clip 2: arms up in triumph, then he
# hugs the cabinet ("you're not taking this away from me").

def empty_mesh(effect, at, about):
    from fs7 import battlemodel as bm
    old = next(m for o, _, m in K.effect_meshes(effect) if o == at)
    raw = bm.Mesh([], [], old.pages).encode()
    return {"hex": raw.hex(), "bytes": len(raw), "about": about}


def frogger_clips(g: George) -> dict[int, K.Clip]:
    F = ENEMY
    L = left_of(F)
    home = np.array([g.stance.root[0], 0.0, g.stance.root[2]])               # his floor point: the cabinet's anchor
    home_xz = g.stance.root[[0, 2]].copy()
    G_cab = yawed(F, 35.0)
    L_cab = left_of(G_cab)
    stick_pt = home + cab_point(CAB_STICK_X, KNOB_TIP, 215)                 # the joystick's knob (T421)
    buttons_pt = home + cab_point(CAB_BUTTONS_X, 410, 215)                  # the panel's buttons, at his right
    hug_lft = home + cab_point(CAB_X + 150, 640, 120)
    hug_rgt = home + cab_point(CAB_X - 190, 640, 120)

    L0, R0 = feet_at(home_xz, F, width=85.0)
    Lc, Rc = feet_at(home_xz, G_cab, width=98.0, step=12.0)

    # -- Clip 0 (8f): tense arcade deadpan crouch slamming onto joystick & buttons (2f held tension on f=6..7 saves ~32B!) --
    l_c0 = [(-1.0, -1.0, L0, F), (0.3, 3.0, Lc, G_cab)]
    r_c0 = [(-1.0, -1.0, R0, F), (2.4, 5.0, Rc, G_cab)]
    c0_poses = []
    for f in range(8):
        if f >= 6:
            c0_poses.append(c0_poses[5].copy())
            continue
        k = min(1.0, max(0.0, D.deadpan_whip(f, 0.4, 4.4, 5.0, hold_amp=0.04, over=1.08, end=1.0)))
        lp, lf, lw = foot_track(l_c0, float(f), lift=65.0)
        rp, rf, rw = foot_track(r_c0, float(f), lift=60.0)
        G_ = yawed(F, 35.0 * k)
        h = 408.0 - 28.0 * k
        p = g.stand(G_, height=h, at=home_xz, bow=(FROG_BOW + 4.0) * k,
                    feet=(lp, rp), foot_fronts=(lf, rf), foot_lifts=(lw, rw))
        p_start = p.joint(L_UPPER) + UPV * -205.0 + F * 65.0 + L * 48.0
        p_stick = stick_pt + UPV * 16.0
        palm = D.arc_lerp(p_start, p_stick, k, L_cab * 38.0 + UPV * 32.0)
        pt = K.unit((F * 0.45 - UPV * 0.82) * (1.0 - k) + (-UPV * 0.78 + G_cab * 0.35) * k)
        g.hand_to(p, palm, pt, roll=-35.0 - 25.0 * k, pole=left_of(G_) - UPV * 0.48)
        if f <= 1:
            g.rest_right(p)
        else:
            kr = D.ramp(f, 1.5, 5.0)
            r_start = p.joint(R_UPPER) + UPV * -220.0 + F * 40.0 - L * 45.0
            g.prop_to(p, D.arc_lerp(r_start, buttons_pt + UPV * 24.0, kr, -L_cab * 30.0 + UPV * 28.0),
                      pole=-left_of(G_) - UPV * 0.48)
        p.turn(HEAD, np.cross(UPV, G_), 14.0 * k)
        c0_poses.append(p)

    # -- Clip 1 (8f, LOOPED x5!): FRANTIC UNHINGED JOYSTICK-MASHING 15Hz TREMOR! (ZERO foot skate, compact for 1396B!) --
    c1_poses = []
    for f in range(8):
        ph = f * math.tau / 8.0
        wag = math.sin(ph)
        dodge = 1.0 if f in (2, 3, 6, 7) else 0.0
        mash = 0.5 + 0.5 * math.sin(2.0 * ph + 0.6)
        h = 380.0 - 30.0 * dodge
        bow = FROG_BOW + 14.0 * (0.5 - 0.5 * math.cos(2.0 * ph))
        side = 18.0 * wag
        p = g.stand(G_cab, height=h, at=home_xz, bow=bow, side=side,
                    feet=(Lc, Rc), foot_fronts=(G_cab, G_cab))
        l_target = stick_pt + UPV * (14.0 + 12.0 * dodge) + G_cab * (28.0 * math.cos(ph)) + L_cab * (32.0 * wag)
        g.hand_to(p, l_target, K.unit(-UPV * 0.78 + G_cab * 0.36 + L_cab * (0.16 * wag)),
                  roll=-60.0, pole=L_cab - UPV * 0.48)
        hand_ik = p.local[L_HAND].copy()
        r_target = buttons_pt + UPV * (18.0 + 52.0 * mash) - L_cab * (18.0 * wag)
        g.prop_to(p, r_target, pole=-L_cab - UPV * 0.48)
        p.turn(HEAD, G_cab, 14.0 * wag)
        p.turn(HEAD, np.cross(UPV, G_cab), 14.0 + 6.0 * (0.5 - 0.5 * math.cos(2.0 * ph)))
        # Calibrated 15Hz unhinged gamer rage_tremor (palm stays glued to stick & collars 0-delta -> fits ANGERMAX 1396B!)
        D.rage_tremor(p, f, G_cab, L_cab, amp=0.55, torso_deg=8.0, arm_deg=4.0, head_deg=2.2, seed=19)
        p.local[L_HAND] = hand_ik
        p.local[L_COLLAR] = g.stance.local[L_COLLAR].copy()
        p.local[R_COLLAR] = g.stance.local[R_COLLAR].copy()
        c1_poses.append(p)

    # -- Clip 2 (18f): SUICIDAL TRAFFIC-DODGING DIVE-FLAIL (cursed_spasm + recoil_knockback) -> possessive cabinet hug! --
    _rhug = g.stand(G_cab, height=392.0, at=home_xz, bow=26.0, side=7.0, feet=(Lc, Rc), foot_fronts=(G_cab, G_cab))
    g.hand_to(_rhug, hug_lft, K.unit(-L_cab * 0.85 + G_cab * 0.35), roll=-85.0, pole=L_cab - UPV * 0.42)
    g.prop_to(_rhug, hug_rgt, pole=-L_cab - UPV * 0.42)
    l_hug_loc = (_rhug.local[L_UPPER].copy(), _rhug.local[L_FORE].copy(), _rhug.local[L_HAND].copy())
    r_hug_loc = (_rhug.local[R_UPPER].copy(), _rhug.local[R_FORE].copy())

    c2_poses = []
    for f in range(18):
        if f >= 16:
            # 2-frame held possessive cabinet cuddle at clip end -> saves ~20B in ANGERMAX 1396B!
            c2_poses.append(c2_poses[15].copy())
            continue
        coil_w = D.window(f, 0.0, 3.8, 1.6, 1.6)
        tri_v = D.ramp(f, 1.5, 5.5, D.ease_out) * (1.0 - D.ramp(f, 6.5, 12.0))
        hug_k = D.ramp(f, 6.5, 12.0, D.ease_in_out)
        sqz = math.sin((f - 12.0) * math.pi / 2.2) * D.window(f, 12.0, 15.5, 1.0, 1.0)
        hop = math.sin(math.pi * D.ramp(f, 2.0, 7.5)) * 42.0
        lp = Lc + UPV * hop
        rp = Rc + UPV * hop
        lw = min(1.0, hop / 30.0)
        dodge_s = math.sin(f * 1.1) * (1.0 - hug_k)
        G_ = yawed(F, 35.0 - 20.0 * tri_v + 8.0 * dodge_s)
        Lg = left_of(G_)
        # Keep root.y settled at 392 from f=8..17 so legs encode as 0-bit deltas -> fits ANGERMAX 1396B!
        h = (380.0 - 28.0 * coil_w + (38.0 + hop) * tri_v) if f < 8 else 392.0
        bow = FROG_BOW * (1.0 - tri_v - hug_k) + 18.0 * coil_w - 15.0 * tri_v + (26.0 + 6.0 * sqz) * hug_k
        side = 10.0 * dodge_s + 7.0 * hug_k + 4.5 * sqz
        p = g.stand(G_, height=h, at=home_xz, bow=bow, side=side,
                    feet=(lp, rp), foot_fronts=(G_cab, G_cab), foot_lifts=(lw, lw))

        if f >= 12:
            p.local[L_UPPER], p.local[L_FORE], p.local[L_HAND] = l_hug_loc[0].copy(), l_hug_loc[1].copy(), l_hug_loc[2].copy()
            p.local[R_UPPER], p.local[R_FORE] = r_hug_loc[0].copy(), r_hug_loc[1].copy()
        else:
            p_stick = stick_pt + UPV * 15.0
            p_tri = p.joint(HEAD) + UPV * 215.0 + Lg * 155.0 + G_ * 25.0
            up_p = D.arc_lerp(p_stick, p_tri, tri_v, Lg * 62.0 + G_ * 38.0) - UPV * (20.0 * coil_w)
            palm = D.arc_lerp(up_p, hug_lft, hug_k, L_cab * 36.0 + G_cab * 32.0)
            pt_up = K.unit((-UPV * 0.78 + G_cab * 0.36) * (1.0 - tri_v) + (UPV * 0.85 + Lg * 0.25 + G_ * 0.30) * tri_v)
            pt = K.unit(pt_up * (1.0 - hug_k) + (-L_cab * 0.85 + G_cab * 0.35) * hug_k)
            roll = -60.0 - 25.0 * max(tri_v, hug_k)
            g.hand_to(p, palm, pt, roll=roll, pole=Lg - UPV * 0.42)

            r_tri = p.joint(HEAD) + UPV * 215.0 - Lg * 155.0 + G_ * 25.0
            r_up = D.arc_lerp(buttons_pt + UPV * 20.0, r_tri, tri_v, -Lg * 55.0 + G_ * 35.0) - UPV * (20.0 * coil_w)
            rtip = D.arc_lerp(r_up, hug_rgt, hug_k, -L_cab * 36.0 + G_cab * 32.0)
            g.prop_to(p, rtip, pole=-Lg - UPV * 0.42)

        p.turn(HEAD, np.cross(UPV, G_), 12.0 * (1.0 - tri_v - hug_k) - 18.0 * tri_v + 6.0 * hug_k)
        p.turn(HEAD, UPV, 28.0 * hug_k + 8.0 * sqz)
        # Smooth-tapered traffic-dodging dive-flail (f=2..7) + near-miss torso recoil (f=6..9) -> pop < 92!
        spasm_w = D.window(f, 2.0, 7.2, 1.8, 2.0)
        if spasm_w > 1e-3:
            h_ik = p.local[L_HAND].copy()
            D.cursed_spasm(p, f, G_, Lg, amp=0.11 * spasm_w, freq=1.20, head_deg=1.4)
            p.local[L_HAND] = h_ik
            p.local[L_COLLAR] = g.stance.local[L_COLLAR].copy()
            p.local[R_COLLAR] = g.stance.local[R_COLLAR].copy()
        if 6 <= f <= 9:
            D.recoil_knockback(p, f, 5.8, 4.0, G_cab, L_cab, back_deg=4.0, twist_deg=5.0, arm_flail=0.0)
        c2_poses.append(p)

    return {0: finish_clip(g, c0_poses, weapon=STASH, overlap=0.0,
                           limb_speed=37.5, hand_speed=22.0,
                           about="frogger: tense deadpan crouch onto joystick"),
            1: finish_clip(g, c1_poses, weapon=STASH, overlap=0.0,
                           limb_speed=37.5, hand_speed=22.0,
                           about="frogger: frantic unhinged joystick-mashing tremor"),
            2: finish_clip(g, c2_poses, weapon=STASH, overlap=0.0,
                           limb_speed=37.5, hand_speed=20.0,
                           about="frogger: suicidal traffic-dodge dive-flail & cabinet hug")}


FROG_GREEN, FROG_DARK, FROG_EYE = (60, 210, 60), (25, 110, 25), (250, 250, 240)


FROG_BELLY, FROG_PUPIL = (190, 235, 120), (10, 10, 10)


def frog_card():
    """T445: one hopping frog, a card in xy (frogger_props draws it as a billboard, always facing the camera; y down,
    origin at its middle, about 350 wide with the feet): a squat green body under a domed head, a pale belly, back legs
    splayed out at the sides with big feet, two bulging white eyes over the head with black pupils. The billboard's z
    is the camera's depth, so the parts that must sort in front (belly, eyes, pupils) sit at smaller z."""
    import cameo_kit as C
    from cameo_kit import facets, quad

    def q(pts, col, z):
        return facets(quad(*[(x, y, z) for x, y in pts]), col, lit=(0, 0))

    def t(pts, col, z):
        return facets([tuple((x, y, z) for x, y in pts)], col, lit=(0, 0))
    parts = []
    for m in (1, -1):                                                    # m: right, then the mirror
        parts += [q([(m * 70, 40), (m * 160, 60), (m * 140, -10), (m * 90, -20)], FROG_DARK, 0),        # back leg and foot
                  q([(m * 14, -150), (m * 68, -150), (m * 68, -96), (m * 14, -96)], FROG_EYE, -10),      # eye
                  t([(m * 26, -140), (m * 58, -140), (m * 42, -108)], FROG_PUPIL, -16)]                 # pupil
    body = [(-70, 40), (70, 40), (90, -20), (62, -105), (-62, -105), (-90, -20)]
    parts += [facets([tuple((x, y, 0) for x, y in tri) for tri in ((body[0], body[1], body[2]), (body[0], body[2], body[5]),
                                                                    (body[5], body[2], body[3]), (body[5], body[3], body[4]))],
                     FROG_GREEN, lit=(0, 0)),                                                           # body and head
              q([(-42, 34), (42, 34), (58, -40), (-58, -40)], FROG_BELLY, -6)]                          # belly
    return C.Soup.join(parts)


def frogger_warmup(g: George) -> K.Clip:
    """T445: model slot 42 (25f), Frogger's warm-up: knuckle-crack with squash anticipation & pop, athletic neck
    roll with counter-sway, smug 'this is my moment' hand rub, and a crisp lifted pivot into ENEMY stance."""
    F0 = yawed(g.front0, -10.0)
    L0_v = left_of(F0)
    home_xz = g.stance.root[[0, 2]].copy()
    La, Ra = feet_at(home_xz, F0, width=85.0)
    Lb, Rb = feet_at(home_xz, ENEMY, width=85.0)
    l_tr = [(-1.0, -1.0, La, F0), (21.2, 24.0, Lb, ENEMY)]
    r_tr = [(-1.0, -1.0, Ra, F0), (21.8, 24.4, Rb, ENEMY)]

    poses = []
    for f in range(25):
        lp, lf, lw = foot_track(l_tr, float(f), lift=55.0)
        rp, rf, rw = foot_track(r_tr, float(f), lift=55.0)
        end_k = D.ramp(f, 21.0, 24.0)
        G_ = flat(F0 * (1.0 - end_k) + ENEMY * end_k)
        Lg = left_of(G_)

        # 0..4: bring hands together; 4..9: abrupt deadpan_whip explosive knuckle crack + gamer tremor!
        lace_k = D.ramp(f, 0.0, 3.8) * (1.0 - end_k)
        push_k = D.punch_impact_pulse(f, 7.0, antic_frames=2.0, snap_frames=1.8, settle_frames=3.5, antic=-0.28, over=1.22)
        crack = D.window(f, 6.0, 8.6, 0.8, 1.0)
        # 10..17: aggressive neck-crack rolls right -> left -> center with counter-hip sway
        neck_w = D.window(f, 10.0, 17.0, 1.8, 1.8)
        neck_side = math.sin((f - 10.5) * math.pi / 2.8) * neck_w
        # 17..22: maniacal "this is my moment" chest puff + feverish hand rub
        mom_k = D.window(f, 16.5, 23.0, 2.2, 2.2)
        rub = math.sin((f - 17.5) * math.pi / 1.6) * mom_k

        h = (408.0 - 18.0 * max(0.0, -push_k) / 0.28
             + 12.0 * max(0.0, push_k) - 6.0 * abs(neck_side)
             + 14.0 * mom_k)
        bow = 6.0 * max(0.0, -push_k) / 0.28 - 9.0 * crack - 10.0 * mom_k
        side = -6.0 * neck_side + 4.5 * rub
        p = g.stand(G_, height=h, at=home_xz, bow=bow, side=side,
                    feet=(lp, rp), foot_fronts=(lf, rf), foot_lifts=(lw, rw))

        p_rest = p.joint(L_UPPER) + UPV * -205.0 + G_ * 65.0 + Lg * 48.0
        c_chest = p.joint(HEAD) + UPV * (-12.0 + 72.0 * max(0.0, push_k) - 18.0 * mom_k) + G_ * (175.0 + 185.0 * max(0.0, push_k) + 18.0 * crack) + Lg * (24.0 * rub)
        palm = D.arc_lerp(p_rest, c_chest + Lg * 22.0, lace_k, Lg * 48.0 + UPV * 20.0)
        pt = K.unit((G_ * 0.45 - UPV * 0.82) * (1.0 - lace_k) + (-Lg * 0.78 + G_ * (0.32 + 0.15 * max(0.0, push_k)) + UPV * 0.35) * lace_k)
        g.hand_to(p, palm, pt, roll=-30.0 - 58.0 * lace_k, pole=Lg - UPV * 0.55)

        r_rest = p.joint(R_UPPER) + UPV * -220.0 + G_ * 40.0 - Lg * 45.0
        rtip = D.arc_lerp(r_rest, c_chest - Lg * 24.0, lace_k, -Lg * 48.0 + UPV * 20.0)
        g.prop_to(p, rtip, pole=-Lg - UPV * 0.55)

        p.turn(HEAD, G_, 30.0 * neck_side)
        p.turn(HEAD, np.cross(UPV, G_), -11.0 * (1.0 - D.ramp(f, 1.0, 5.0)) - 15.0 * mom_k - 6.0 * crack)
        if crack > 0.15 or mom_k > 0.35:
            D.rage_tremor(p, f, G_, Lg, amp=0.35 * max(crack, mom_k), torso_deg=6.0, arm_deg=3.5, head_deg=1.6, seed=23)
        poses.append(p)

    return finish_clip(g, poses, weapon=STASH, overlap=0.50, spring=0.06,
                       limb_speed=32.0, hand_speed=22.0, fade_ends=2.0,
                       about="frogger warm-up: knuckles, neck roll, this is my moment")


def _ears(poly):
    """Triangles (index triples) of a simple polygon given clockwise in (z, h): ear clipping."""
    idx, out = list(range(len(poly))), []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    while len(idx) > 3:
        for k in range(len(idx)):
            i, j, m = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cross(poly[i], poly[j], poly[m]) >= 0:
                continue                       # a reflex corner (clockwise: convex corners turn negative)
            if any(cross(poly[i], poly[j], poly[q]) < 0 and cross(poly[j], poly[m], poly[q]) < 0
                   and cross(poly[m], poly[i], poly[q]) < 0 for q in idx if q not in (i, j, m)):
                continue
            out.append((i, j, m))
            idx.pop(k)
            break
        else:
            raise ValueError("no ear")
    out.append(tuple(idx))
    return out


# T420: the cabinet's side profile (z toward the camera, h up), clockwise seen from +x: back, top, the marquee's
# front, its overhang, the screen (slanted back), the control-panel ledge sticking out, the lower front.
# T430: the panel at his hips (FF7's George stands ~850: the hips at ~400): the T420 panel at 470-520 and the knob at
# 585 were at his chest, and once the cabinet stood on the floor (it had floated at his hips: `bone_props` bone 0) his
# hand on the knob was above his shoulder, his head over it, and the knob hidden from every side
CAB_PROFILE = [(-150, 0), (-150, 900), (140, 900), (140, 770), (110, 760), (170, 430), (260, 380), (260, 330),
               (170, 290), (170, 0)]
KNOB_BASE, KNOB_TIP = 390, 490            # the joystick (h), rising out of the panel (its top ~405 there)
CAB_X, CAB_HALF = 330, 170                # at his left; half its width
CAB_TURN = 35                             # degrees its front turns from the camera (+z) towards him (-x): the battle
                                          # camera then sees the slanted profile on its far side, and the screen
CAB_SHIFT = (-28, -308)                   # T421: the whole cabinet moved (world x, z) so its control panel is in front of
                                          # him (236 along the way he faces, 200 to his right): he plays it, hands on the
                                          # panel, instead of working at hip height beside it
CAB_STICK_X = CAB_X - 30                  # the joystick along the panel (profile x before the turn): at his left hand
CAB_BUTTONS_X = CAB_X - 130               # the buttons, at his right (the stub)
CAB_BODY, CAB_SIDE, CAB_BEZEL = (30, 80, 40), (25, 65, 32), (18, 18, 24)
# T445 (coordinator: "a darker trim and an edge highlight"): the sides in a darker trim green so the front reads as a
# separate face, the top lit (a light green edge over the marquee), the back darker still
CAB_TRIM, CAB_TOP, CAB_BACK = (14, 44, 20), (110, 190, 110), (12, 30, 16)


def cab_point(x: float, h: float, z: float) -> np.ndarray:
    """A point of the cabinet in its own frame (x along its width, h up, z its profile's depth, toward the camera)
    where it stands: turned CAB_TURN about x = CAB_X, then moved CAB_SHIFT (world, from his floor point, y down)."""
    c, s = math.cos(math.radians(CAB_TURN)), math.sin(math.radians(CAB_TURN))
    return np.array([CAB_X + (x - CAB_X) * c - z * s + CAB_SHIFT[0], -h, (x - CAB_X) * s + z * c + CAB_SHIFT[1]])
CAB_GLOW, CAB_MARQUEE, CAB_PANEL, CAB_STICK = (120, 255, 110), (255, 220, 40), (50, 50, 60), (210, 30, 30)


def cabinet_mesh():
    """The Frogger cabinet at his left on the floor (world-aligned at his root's floor point, y down; the front
    faces +z, the battle camera's side). T420: an arcade silhouette instead of a green box: a tall dark-green body
    extruded from CAB_PROFILE (the yellow marquee strip over a recessed, slanted black screen face, the control-panel
    ledge sticking out under it), a glowing frog-green screen a little proud of the bezel, a red joystick nub on the
    ledge, at the end nearest his hand. Faces nobody sees (the bottom, the overhang's and the ledge's undersides) are
    left out for bytes; the back stays (FF7's face shots look back at him from the foes' side)."""
    import cameo_kit as C
    from cameo_kit import facets, quad
    x0, x1, n = CAB_X - CAB_HALF, CAB_X + CAB_HALF, len(CAB_PROFILE)

    def at(x, i):
        return (x, -CAB_PROFILE[i][1], CAB_PROFILE[i][0])
    strips = {0: CAB_BACK, 1: CAB_TOP, 2: CAB_MARQUEE, 4: CAB_BEZEL, 5: CAB_PANEL, 6: CAB_BODY, 8: CAB_BODY}   # i -> i + 1
    tris, cols = [], []
    for i, col in strips.items():
        q = quad(at(x0, i), at(x0, (i + 1) % n), at(x1, (i + 1) % n), at(x1, i))
        tris += q
        cols += [col] * len(q)
    for a, b, c in _ears(CAB_PROFILE):
        tris += [(at(x0, a), at(x0, c), at(x0, b)), (at(x1, a), at(x1, b), at(x1, c))]
        cols += [CAB_TRIM, CAB_TRIM]
    parts = [facets(tris, cols, None, (.5, .3))]
    top, bottom = np.array([113.0, 750.0]), np.array([167.0, 440.0])       # along the bezel (z, h)
    out = np.array([330.0, 60.0]) / np.hypot(330.0, 60.0)                   # its outward normal

    def screen(s, x):
        z, h = top + (bottom - top) * s + out * 24     # proud enough to sort in front of the bezel (per-polygon depth)
        return (x, -h, z)
    parts.append(facets(quad(screen(.08, x0 + 40), screen(.08, x1 - 40), screen(.92, x1 - 40), screen(.92, x0 + 40)),
                        CAB_GLOW, None, None))
    jx, jz = CAB_STICK_X, 215
    tip = (jx, -KNOB_TIP, jz)
    base = [(jx + dx, -KNOB_BASE, jz + dz) for dx, dz in ((-28, -28), (28, -28), (28, 28), (-28, 28))]
    parts.append(facets([(tip, base[i], base[(i + 1) % 4]) for i in (1, 2, 3)], CAB_STICK, None, (.5, .3)))
    soup = C.Soup.join(parts)
    # turned about its own upright axis after shading, so each face keeps one colour and its triangles pair into quads
    c, s = math.cos(math.radians(CAB_TURN)), math.sin(math.radians(CAB_TURN))
    x, z = soup.pos[..., 0] - CAB_X, soup.pos[..., 2].copy()
    soup.pos[..., 0], soup.pos[..., 2] = CAB_X + x * c - z * s, x * s + z * c       # +z goes to (-s, 0, c)
    soup.pos[..., 0] += CAB_SHIFT[0]
    soup.pos[..., 2] += CAB_SHIFT[1]
    return soup


# T445 layout. The hopping frogs need a routine (~1 KB) and a frog card (452 bytes), the cabinet with its trim 752:
#   the flash disc 0xCCC0 (1,508 bytes; emptied, no big flat frog): its empty mesh, the counters, the routine, the
#     linger stub, a first part of the cabinet;
#   the emptied mesh 0xD2A4 (500): its empty mesh, the frog card;
#   the casing 0xD560 (340; emptied, no little frogs): its empty mesh, a second part of the cabinet;
#   the clip container's tail (snaps `scratch`; the clips then pack at key 4): the rest of the cabinet.
FROG_SPARE = 0xD2A4               # T419: an ANGERMAX mesh (500 bytes) emptied
FROG_LINGER_N = 30                # calls of the reset thread past the effect's end: the hug ends with the cabinet there
FROG_CONTAINER = (0xD6B4, 1808)   # ANGERMAX's clip container (snapkit.find, 23 tracks)
# T446: one frog per hit, on the hit (george_snap_props.frogger_props): Ungarmax's master lands hit k at its step
# FROG_HITS[k] (its own table at 0xDEAC: 19 hits, steps 8-46, every 2 to 3 steps) on HIT_TARGETS[k], the foe the battle
# picked for that hit; frog k leaves his hand on the stick, raised FROG_RISE to the screen, FROG_HOP calls before the hit
# (call FROG_HITS[k] + FROG_HIT_CALL), arcs FROG_LIFT high and lands on that foe's focus bone on the hit, where FF7's
# (green) burst comes up; it sits there FROG_STAY calls. A big foe (the Guard Scorpion): landed on its front
# (FROG_BIG_PULL of the way back towards him, FROG_BIG_RISE higher) on a higher arc, not inside its body.
FROG_HITS_AT, FROG_NHITS = 0xDEAC, 19
FROG_HIT_THREAD = 0x8C0           # Ungarmax's per-hit thread (spawned at 0xACC): drew the flash disc and the casing, both emptied
FROG_HIT_CALL = 1                 # the reset thread runs before the master each frame: its call c sees the master's step c - 1
FROG_HOP, FROG_STAY, FROG_LIFT = 5, 1, 240
FROG_BIG_PULL, FROG_BIG_RISE, FROG_BIG_LIFT = 960, 400, -200
FROG_RISE = -260
FROG_SCALE = 5120                 # 1.25: the frog about 400 wide, its eyes ~6 px at the foes
FROG_SCALE0 = 1640                # T446: its size leaving the screen (0.4): it grows over the hop (near the camera it filled a corner)


def split_soup(soup, caps):
    """The soup's triangles in consecutive runs whose meshes each take at most caps[i] bytes: [mesh hex]."""
    import cameo_kit as C
    out, start, n = [], 0, len(soup.pos)
    for cap in caps:
        if start >= n:
            break
        lo, hi = start, n
        while lo < hi:                                   # the longest run from `start` that fits
            mid = (lo + hi + 1) // 2
            part = C.Soup(soup.pos[start:mid], soup.col[start:mid])
            if K.mesh_json(part)["bytes"] <= cap:
                lo = mid
            else:
                hi = mid - 1
        if lo > start:
            out.append(K.mesh_json(C.Soup(soup.pos[start:lo], soup.col[start:lo]))["hex"])
            start = lo
        else:
            out.append(None)
    assert start >= n, f"the cabinet does not fit: {n - start} triangles left"
    return out


def frogger_patches(blob):
    """(meshes, code patches, scratch) for ANGERMAX (T445 layout above): the three meshes emptied, the routine
    (george_snap_props.frogger_props) spawned in place of the buffer-reset thread, the frog card, the cabinet in parts."""
    import george_snap_props as P
    hits = struct.unpack_from(f"<{FROG_NHITS}h", blob, FROG_HITS_AT)
    assert hits == (8, 10, 12, 14, 16, 18, 22, 24, 26, 28, 30, 32, 35, 37, 39, 41, 43, 45, 46), hits   # Ungarmax's hit steps
    caps = {o: n for o, n, _ in K.effect_meshes("ANGERMAX")}
    meshes = {WALLET_FLASH: empty_mesh("ANGERMAX", WALLET_FLASH, "emptied (T445: no big flat frog): it holds the frogs' routine, the linger stub and part of the cabinet"),
              FROG_SPARE: empty_mesh("ANGERMAX", FROG_SPARE, "emptied: it holds the frog card (T445)"),
              WALLET_CASING: empty_mesh("ANGERMAX", WALLET_CASING, "emptied (T445: no little frogs as casings): it holds part of the cabinet")}
    empty = len(bytes.fromhex(meshes[WALLET_FLASH]["hex"]))
    up = lambda x: (x + 15) & ~15                                                    # noqa: E731
    counter_at = (WALLET_FLASH + empty + 3) & ~3          # the frogs' call count, then the linger stub's count
    code_at = up(counter_at + 8)
    frog = bytes.fromhex(K.mesh_json(frog_card())["hex"])
    frog_at = (FROG_SPARE + empty + 3) & ~3
    assert frog_at + len(frog) <= FROG_SPARE + caps[FROG_SPARE], len(frog)

    def routine(cabs, linger_at):
        return P.frogger_props(linger_at, WALLET_PRIM, code_at, counter_at, cabs, frog_at, hand=L_HAND, rise=FROG_RISE,
                               hits_at=FROG_HITS_AT, nhits=FROG_NHITS, hit_call=FROG_HIT_CALL, hop=FROG_HOP,
                               stay=FROG_STAY, lift=FROG_LIFT, frog_scale=FROG_SCALE, frog_scale0=FROG_SCALE0, big_pull=FROG_BIG_PULL,
                               big_rise=FROG_BIG_RISE, big_lift=FROG_BIG_LIFT, no_crit_flash=True)
    size = len(routine([0, 0, 0, 0], 0))
    # T446: the linger stub lives in the per-hit thread 0x8C0 (304 bytes), which is no longer spawned: it only drew the
    # flash disc and the casing, both emptied
    linger_at = FROG_HIT_THREAD
    linger = P.linger_stub(WALLET_RESET, linger_at, counter_at + 4, FROG_LINGER_N)
    assert len(linger) <= 0x9F0 - FROG_HIT_THREAD and blob[0xACC:0xAD4] == bytes.fromhex("abef020c00000000")
    cab_a = up(code_at + size)
    cab_c = (WALLET_CASING + empty + 3) & ~3
    cab_h = up(linger_at + len(linger))                   # T446: the rest of the old per-hit thread's bytes
    room_a = WALLET_FLASH + caps[WALLET_FLASH] - cab_a
    room_c = WALLET_CASING + caps[WALLET_CASING] - cab_c
    room_h = 0x9F0 - cab_h
    parts = split_soup(cabinet_mesh(), [room_a, room_c, room_h, 600])
    tail_len = len(bytes.fromhex(parts[3])) if len(parts) > 3 and parts[3] else 0
    cab_s = (FROG_CONTAINER[0] + FROG_CONTAINER[1] - tail_len) & ~3
    where = [cab_a, cab_c, cab_h, cab_s][:len(parts)]
    code = routine([w for w, p in zip(where, parts) if p], linger_at)
    assert len(code) == size
    wa = P.BASE + code_at
    hook = struct.pack("<II", 0x3C040000 | ((wa + 0x8000) >> 16), 0x24840000 | (wa & 0xFFFF))
    patches = [{"at": hex(code_at), "old": bytes(len(code)).hex(), "new": code.hex(),
                "about": "T445: the buffer reset (through the linger stub), the cabinet at his feet, the hopping frogs"},
               {"at": hex(linger_at), "old": blob[linger_at:linger_at + len(linger)].hex(), "new": linger.hex(),
                "about": "T419: the buffer reset revived FROG_LINGER_N times after the effect's end, so the cabinet stays through the hug (T446: in the per-hit thread 0x8C0's bytes)"},
               {"at": "0xacc", "old": blob[0xACC:0xAD0].hex(), "new": "00000000",
                "about": "T446: no per-hit thread 0x8C0 (it drew the emptied flash disc and casing): its bytes hold the linger stub"},
               {"at": hex(frog_at), "old": bytes(len(frog)).hex(), "new": frog.hex(), "about": "T445: the frog card"},
               {"at": "0xc1c", "old": blob[0xc1c:0xc24].hex(), "new": hook.hex(),
                "about": "spawn the frogs' routine in place of the buffer-reset thread (0xB8C)"}]
    scratch = []
    for w, p, about in zip(where, parts, ("the cabinet (1)", "the cabinet (2)", "the cabinet (3)", "the cabinet (4)")):
        if not p:
            continue
        n = len(bytes.fromhex(p))
        if w == cab_s:
            scratch.append({"at": hex(w), "hex": p, "about": about + ", in the clip container's tail"})
        elif w == cab_h:
            patches.append({"at": hex(w), "old": blob[w:w + n].hex(), "new": p, "about": about + ", in the old per-hit thread's bytes"})
        else:
            patches.append({"at": hex(w), "old": bytes(n).hex(), "new": p, "about": about})
    return meshes, patches, scratch

# -- the acted Snaps (T344/T355; T369) ----------------------------------------------------------------------

# T422: CATASTRO builds its camera program's frame at 0x4B38: RotMatrix(0, 0x800 if *0x801C882C < his z, 0) (0 in
# battle 300, 0x800 in the back attack 315 while he still faces -z: his back in every shot); now his own facing (draw
# record +0x166), which is FF7's 0 in a normal battle and follows him in back and pincer attacks
OPP_FRAME = bytes.fromhex("1580013c21082200461a228400000000000000001d80013c268722a40000000000000000000000000000000000000000")
OPP_CAM = 0x18518                # CATASTRO's camera program (the camera thread 0xC68 is spawned with 0x801C8518)


def grid_init_wrapper(at: int) -> bytes:
    """T434: CATASTRO's ground-grid init (0x801B2278, called on the grid thread's step 0 with a0/a1 set), the store the
    thread makes after it (0x801C864E = 0), then back past the thread's call of the grid's draw (0x801B2B54)."""
    from fs7.battlecode import assemble
    return assemble([("addiu", "sp", "sp", -24), ("sw", "ra", (16, "sp")), ("jal", 0x801B2278), ("nop",),
                     ("lui", "at", 0x801D), ("sh", "zero", (-0x79B2, "at")), ("lw", "ra", (16, "sp")),
                     ("addiu", "sp", "sp", 24), ("addiu", "ra", "ra", 0x18), ("jr", "ra"), ("nop",)], at)


def opposite_camera(blob: bytes) -> bytes:
    """T419: Do the Opposite's camera. CATASTRO's camera thread reads u16 words: an opcode (+0x40 the eye, +0x80 the
    focus; low bits: 0 wait n, 1 place (x, y, z), 2 / 3 / 5 move over n frames (5 with a curve word first), 6 relative
    to an actor (0 = the caster) and bone (-1: its floor point), 7 world), -1 the end; 15 frames a second from the
    effect's start; offsets in world axes (his front, after the about-face, is +z). FF7 pulls back 8000 for the strut
    and flies to 15,000 up for the bursts, so George read as a speck for seven seconds; here every shot keeps him
    large. Same words up to FF7's length (its last words unused)."""
    W = [134, 0, -1, 70, 0, -1,
         129, 0, -720, 0, 65, 0, -760, 1500,              # the face shot (FF7 1000 back: the near plane cut his scalp)
         128, 10, 64, 10,
         133, 43, 1279, 0, -550, -150, 69, 43, 1279, 1100, -950, 2700,   # the strut, a medium shot from his front left
         130, 8, 0, -600, 0, 66, 8, 420, -700, 1250,        # in close for the folded arms and the cup (T434: level; it
         128, 21, 64, 21,                                   # looked up from 240 to dodge the ground grid's junk frame)
         130, 15, 0, -520, 0, 69, 15, 511, -1300, -900, 2100,            # round to his other side, a medium shot
         128, 100, 67, 100, -1700, -1100, 2500,           # drifting back slowly while he sips, the bursts on him
         129, 0, 0, 0, 65, -3000, -500, 3000,             # FF7's last two moves
         128, 20, 66, 20, -3000, -2000, 3000, -1]
    old = struct.unpack_from("<96h", blob, OPP_CAM)
    end = next(i for i in range(len(old)) if old[i] == -1 and i > 80)
    assert len(W) <= end + 1, (len(W), end + 1)
    assert old[:6] == tuple(W[:6]) and old[end] == -1
    return struct.pack(f"<{len(W)}h", *W)


def comedy():
    """George's six acted Snaps (moved from snap_comedy.py, T369)."""
    import sys as _sys
    G=_sys.modules[__name__]
    from snap_comedy import native, install, mesh, pulse, OUT, C
    import json
    g=G.George(); rig=g.rig; results=[]
    F,L,U=g.front0,G.left_of(g.front0),G.UPV
    def hand(p,at):
        # Every solve starts from the same arm, including a second solve in
        # one frame. Re-aiming an already posed arm changed its roll with the
        # first target and caused near-half-turns in the covering-face beat.
        for bone in (G.L_UPPER,G.L_FORE,G.L_HAND):
            p.local[bone]=g.stance.local[bone].copy()
        g.hand_to(p,at,F,pole=L-U*.5)

    def acted(effect,entry,action,joins=(),weapon=None):
        def perform(p,f,n):
            # These are George's small physical bits, not gunfire layered
            # with a hand gesture. Preserve the native travel/hit clock but
            # build the whole supported stance before posing the arms.
            def at(frame):
                q=g.stand(height=420,at=p.root[[0,2]])
                action(q,frame,n)
                return q
            q=at(f)
            for lo,hi in joins:
                if lo<=f<=hi:
                    q=K.blend(at(lo),at(hi),ease((f-lo)/(hi-lo)))
                    break
            if effect=='CATASTRO':
                # Its overlay drives two very tight face shots while lifting
                # the actor. Retain the native head-height path, not the
                # inherited gunfire rotations, so the new stance stays in
                # those shots instead of leaving only a forehead on screen.
                q.root[1]+=p.joint(G.HEAD)[1]-q.joint(G.HEAD)[1]
            p.root,p.local=q.root,q.local
        return native(rig,effect,entry,perform,weapon)

    # The Fire (1-1, T389; Human Fund retired): the panic sprint through the foe. Big Shot's ball (mesh 0x4a98) is
    # emptied (nothing is fired), its white flash at the shot (0x1F8, 0x800D5138) is not started.
    from fs7 import battlemodel as _bm
    fire_close,fire_clips=G.the_fire(g)
    _old=next(m for o,_,m in K.effect_meshes('HVSHOT') if o==0x4a98)
    _raw=_bm.Mesh([],[],_old.pages).encode()
    results.append(install('barret','george','1-1','the-fire','HVSHOT',fire_clips,
        'The Fire: smells smoke, screams, and plows through the foe in a panic sprint; pants on the far side, '
        'notices everyone looking and straightens up',
        meshes={0x4a98:{'hex':_raw.hex(),'bytes':len(_raw),'about':'no ball: nothing is fired'}},
        script=G.fire_script(),model={37:fire_close}))

    # Toupee (1-2, T389 rework, Mikola: "the toupee on george should be on his head... and it should launch at
    # them"): the toupee sits on his own head (a mesh at his head bone, drawn until it leaves); he fusses with it,
    # pats it, chin up; it launches off his head on Mindblow's shot (the projectile starts at his focus bone) and
    # flies at the foe; he clamps a hand over the bald spot, hunched and mortified, looking round.
    toupee_clip=G.toupee_clip(g)
    # T445: Mindblow's ball (mesh 0x5090) is emptied: it grew at his stashed arm prop under the floor and flew off at 640
    # a frame, never on screen (T389-T438's flying wig). The toupee's flight is drawn by the routine below instead.
    results.append(install('barret','george','1-2','toupee','M_BREAK',
        {0:toupee_clip},'Toupee: on his head, fussed and patted; it flies off spinning and lands on the foe\'s head; bald, mortified',
        meshes={G.TOUPEE_SPARE:G.empty_mesh('M_BREAK',G.TOUPEE_SPARE,'emptied: it holds the toupee routine, its counter and the toupee (T445)')}))

    results.append(install('barret','george','2-2','its-not-you','H_BLOW',its_not_you(g),
        "It's Not You: he takes the foe's hands, the head tilt, a pat on the shoulder; it leaves; relieved shrug, a look at his watch",
        # FF7's Hammerblow script with F7 01 moved after the push clip (2e): the foe's death dissolve follows F7 01
        script='e8 fc 2b e0 ea f4 19 f3 ec f0 d8 00 1a 00 2c d1 b0 04 00 00 04 f0 2d 2e f7 01 2f fa f0 1d e5 ee'))

    # Summer of George (3-1, S_BEAM, 139 frames): genuinely ALIVE in the deckchair (zero frozen statue frames!)
    # 0..103: reclining blissfully — sighs, kicking/bouncing legs, lounging sway, fanning himself, satisfied belly pat,
    #         basking stretch, then noticing it's getting hot!
    # 104..109: SUN_FROM=104 (camera cuts close & sunburn hits!) -> startled scalp touch -> deep spring coil!
    # 110..138: explosive cartoon BOING leap out of the chair, frantic hot-scalp hopping with squash landings & agony!
    sb = rig.ff7('S_BEAM', 0)[0]
    sb_end_xz = np.array([float(sb[-1].root[0]), float(sb[-1].root[2])])
    L_sun, R_sun = feet_at(sb_end_xz, F, width=102.0)

    def summer_pose(f: int) -> K.Pose:
        xz = np.array([float(sb[min(f, len(sb) - 1)].root[0]), float(sb[min(f, len(sb) - 1)].root[2])])
        if f < 110:
            # Keep chair root grounded at height=240 while lounging (chair legs stay on the floor!)
            b = D.breath_wave(f, period=30.0)
            sway = math.sin(f * math.tau / 44.0)
            settle = D.ramp(f, 0.0, 12.0)
            fan_w = D.window(f, 38.0, 60.0, 5.5, 5.5)
            fan_wave = math.sin((f - 43.0) * math.pi / 3.2) * fan_w
            belly_w = D.window(f, 59.0, 74.0, 4.5, 4.5)
            belly_pat = math.sin((f - 63.5) * math.pi / 2.8) * belly_w
            stretch_w = D.window(f, 74.0, 91.0, 5.0, 5.0)
            hot_w = D.window(f, 92.0, 105.0, 4.0, 2.0)
            # 104..109: ORBITAL SUNBEAM STRIKES! Abrupt deadpan_whip electrocution jolt -> deep tucked spring coil!
            burn_wh = D.deadpan_whip(f, 103.0, 105.5, 109.5, hold_amp=0.04, over=1.32, end=1.0)
            burn_jolt = max(0.0, min(1.30, burn_wh)) * (1.0 - D.ramp(f, 107.0, 109.8))
            coil_k = D.ramp(f, 105.5, 109.5, D.ease_in_out)

            bow = (-22.0 - 11.0 * settle
                   - 5.5 * stretch_w
                   - 3.0 * b
                   + 8.0 * hot_w
                   - 14.0 * burn_jolt
                   + 54.0 * coil_k)
            side = 5.5 * sway * (1.0 - coil_k) + 4.0 * fan_wave
            h = 240.0 + 38.0 * coil_k
            q = g.stand(F, height=h, at=xz, bow=bow, side=side, width=124.0)

            # Legs: comfortably kicked out in the deckchair, lazily bouncing/swinging in the breeze (NEVER locked!),
            # then tucking cleanly THROUGH THE AIR before planting straight down at f=109 (ZERO floor skate!)
            base_xz = np.array([xz[0], 0.0, xz[1]])
            l_kick = math.sin(f * math.tau / 22.0) * (1.0 - coil_k)
            r_kick = math.cos(f * math.tau / 16.0) * (1.0 - coil_k)
            l_lounge = base_xz + L * 112.0 + F * (215.0 + 30.0 * l_kick) + UPV * (150.0 + 34.0 * l_kick + 22.0 * stretch_w)
            r_lounge = base_xz - L * 112.0 + F * (215.0 + 28.0 * r_kick) + UPV * (155.0 + 38.0 * r_kick + 22.0 * stretch_w)
            tuck_prog = D.smootherstep(min(max(coil_k / 0.82, 0.0), 1.0))
            tuck_arc = math.sin(math.pi * coil_k) * 58.0
            lf = l_lounge * (1.0 - tuck_prog) + L_sun * tuck_prog + UPV * tuck_arc
            rf = r_lounge * (1.0 - tuck_prog) + R_sun * tuck_prog + UPV * tuck_arc
            g.plant(q, F, feet=(lf, rf), foot_fronts=(F, F), foot_lifts=(1.0 - coil_k * 0.9, 1.0 - coil_k * 0.9))

            # Left arm: behind head lounging -> fanning face -> belly pat -> basking stretch -> shading brow -> scalp touch & coil!
            head_p = q.joint(G.HEAD)
            p_behind = head_p + L * (112.0 + 18.0 * stretch_w) + F * (14.0 - 10.0 * stretch_w) + UPV * (18.0 + 16.0 * stretch_w + 10.0 * b)
            p_fan = head_p + L * (128.0 + 32.0 * fan_wave) + F * (125.0 + 28.0 * fan_wave) + UPV * (22.0 + 20.0 * fan_wave)
            p_belly = q.joint(G.WAIST) + L * 48.0 + F * 145.0 + UPV * (75.0 + 26.0 * belly_pat)
            p_shade = head_p + L * 55.0 + F * 115.0 + UPV * (95.0 + 12.0 * math.sin(f * 0.9))
            p_coil = head_p + L * 68.0 + F * 65.0 + UPV * (138.0 + 12.0 * min(burn_jolt, 1.0))

            palm = p_behind.copy()
            pt = F * 0.72 - L * 0.45 + UPV * 0.25
            roll = -68.0
            if fan_w > 1e-3:
                palm = D.arc_lerp(palm, p_fan, fan_w, L * 45.0 + F * 30.0)
                pt = K.unit(pt * (1.0 - fan_w) + (-L * 0.58 + UPV * (0.42 + 0.18 * fan_wave) + F * 0.45) * fan_w)
                roll = -68.0 - 12.0 * fan_w
            if belly_w > 1e-3:
                palm = D.arc_lerp(palm, p_belly, belly_w, L * 36.0)
                pt = K.unit(pt * (1.0 - belly_w) + (-L * 0.65 + F * 0.52 - UPV * 0.12) * belly_w)
            if hot_w > 1e-3:
                palm = D.arc_lerp(palm, p_shade, hot_w, L * 35.0 + UPV * 25.0)
                pt = K.unit(pt * (1.0 - hot_w) + (-L * 0.78 + F * 0.42 + UPV * 0.15) * hot_w)
            w_sc = D.ramp(f, 102.5, 107.0)
            if w_sc > 1e-3:
                palm = D.arc_lerp(palm, p_coil, w_sc, L * 28.0 + UPV * 24.0)
                pt = K.unit(pt * (1.0 - w_sc) + (-L * 0.85 + UPV * 0.05 + F * 0.22) * w_sc)
                roll = -68.0 - 12.0 * w_sc
            g.hand_to(q, palm, pt, roll=roll, pole=L - UPV * 0.5)

            # Right arm: relaxes behind head, arches out during stretch, springs up on burn jolt/coil!
            r_behind = head_p - L * (112.0 + 22.0 * stretch_w) + F * (18.0 + 18.0 * hot_w) + UPV * (12.0 + 18.0 * stretch_w + 10.0 * b)
            r_coil = head_p - L * 78.0 + F * 65.0 + UPV * (130.0 + 16.0 * min(burn_jolt, 1.0))
            rtip = D.arc_lerp(r_behind, r_coil, max(min(burn_jolt, 1.0), coil_k), -L * 35.0)
            g.prop_to(q, rtip, pole=-L - UPV * 0.5)

            q.turn(G.HEAD, L, -14.0 - 6.0 * stretch_w - 4.0 * b + 16.0 * hot_w - 16.0 * min(burn_jolt, 1.0) + 10.0 * coil_k)
            q.turn(G.HEAD, F, 8.0 * sway * (1.0 - coil_k))
            q.turn(G.HEAD, UPV, 10.0 * math.sin(f * math.tau / 34.0) * (1.0 - coil_k))
            # Instant 15Hz electrocution crackle the moment SUN_FROM=104 hits!
            if f >= 104:
                D.rage_tremor(q, f, F, L, amp=0.85 * D.ramp(f, 103.5, 106.0), torso_deg=10.5, arm_deg=10.5, head_deg=2.6, seed=31)
            return q

        # -- f = 110..138: VIOLENT 15Hz ELECTROCUTION / SUNSTROKE SEIZURE, BUCKLING KNEES & FLAILING! --
        if f < 116:
            u = (f - 110.0) / 5.5
            hop = math.sin(math.pi * min(max(u, 0.0), 1.0)) ** 0.72
            h = 278.0 * (1.0 - D.smoothstep(min(u * 1.4, 1.0))) + 344.0 * D.smoothstep(min(u * 1.4, 1.0)) + 230.0 * hop
            kick_s = 1.0
        elif f < 122:
            u = (f - 116.0) / 5.5
            hop = math.sin(math.pi * min(max(u, 0.0), 1.0)) ** 0.78
            h = 344.0 + 186.0 * hop
            kick_s = -1.0
        elif f < 128:
            u = (f - 122.0) / 5.5
            hop = math.sin(math.pi * min(max(u, 0.0), 1.0)) ** 0.78
            h = 342.0 + 168.0 * hop
            kick_s = 1.0
        elif f < 134:
            u = (f - 128.0) / 5.5
            hop = math.sin(math.pi * min(max(u, 0.0), 1.0)) ** 0.78
            h = 338.0 + 142.0 * hop
            kick_s = -1.0
        else:
            # Buckling-knee sunstroke collapse quivering on the floor!
            u = (f - 134.0) / 4.0
            hop = 0.0
            h = 336.0 + 14.0 * math.sin(f * 2.5) * (1.0 - 0.4 * u)
            kick_s = 0.0

        slap = math.sin((f - 110.0) * math.pi / 2.4)
        bow = 28.0 - 12.0 * hop + 16.0 * D.ramp(f, 132.0, 137.0)
        side = 11.0 * kick_s * hop + 7.0 * math.sin(f * 2.1) * D.ramp(f, 133.0, 136.0)
        q = g.stand(F, height=h, at=sb_end_xz, bow=bow, side=side, width=106.0)

        # Grounded landing / wild electro-kicking mid-air legs (ZERO lock, ZERO floor skate!)
        air_lift = max(0.0, h - 388.0)
        lf = L_sun + UPV * (air_lift * 0.92 + (52.0 if kick_s > 0 else 14.0) * hop) + F * (42.0 * kick_s * hop)
        rf = R_sun + UPV * (air_lift * 0.92 + (52.0 if kick_s < 0 else 14.0) * hop) - F * (42.0 * kick_s * hop)
        lw = min(1.0, (air_lift + 50.0 * hop) / 45.0)
        g.plant(q, F, feet=(lf, rf), foot_fronts=(F, F), foot_lifts=(lw, lw))

        # Both hands frantically alternating between slapping his fried bald dome & flailing outward in electro-seizure!
        top = q.joint(G.HEAD) + UPV * 142.0 + F * 30.0
        flail_out = 0.5 + 0.5 * math.cos((f - 110.0) * 1.35)
        g.hand_to(q, top + L * (56.0 + 72.0 * flail_out) + UPV * (36.0 * max(0.0, slap) + 24.0 * hop),
                  K.unit(-L * (0.88 - 0.55 * flail_out) + UPV * (0.55 * flail_out - 0.18) + F * 0.25),
                  roll=-80.0, pole=L - UPV * 0.45)
        g.prop_to(q, top - L * (68.0 + 72.0 * (1.0 - flail_out)) + UPV * (36.0 * max(0.0, -slap) + 24.0 * hop),
                  pole=-L - UPV * 0.45)
        q.turn(G.HEAD, np.cross(U, F), -18.0 * (0.6 + 0.4 * hop) + 12.0 * D.ramp(f, 133.0, 137.0))
        q.turn(G.HEAD, F, 9.0 * slap)

        # FULL-POWER 15Hz ELECTROCUTION / SUNSTROKE SEIZURE (ff7 pop=323 -> limit 420, calibrated to pop ~360!)
        seiz_amp = 1.0 if f <= 135 else 0.72
        D.rage_tremor(q, f, F, L, amp=seiz_amp, torso_deg=9.0, arm_deg=8.5, head_deg=2.6, seed=31)
        D.cursed_spasm(q, f, F, L, amp=0.60 * seiz_amp, freq=1.80, head_deg=2.2)
        return q

    summer_poses = [summer_pose(f) for f in range(139)]
    results.append(install('barret','george','3-1','summer-of-george','S_BEAM',
        {0: finish_clip(g, summer_poses, weapon=STASH, overlap=0.35, spring=0.06,
                        limb_speed=39.0, hand_speed=24.0, fade_ends=2.0,
                        about='summer of george: deadpan lounging -> violent 15Hz sunstroke electrocution seizure')},
        'Summer of George: reclines under the parasol in sunshine while the beams fall; then leaps up, his bald head sunburnt',
        script='e8 fc 2b e0 ea f4 19 f3 ec d8 76 dc 02 2c e5 ee'))

    # Frogger (3-2, T389; The Wallet scrapped by Mikola: "it's not funny and just falls flat").
    from fs7 import config as _cfg
    from fs7.disc import Disc as _Disc
    _d=_Disc.open(_cfg.base_bin(1))
    try:
        _am=_d.read('MAGIC/ANGERMAX.BIN')
    finally:
        _d.close()
    _fmeshes,_wpatches,_scratch=G.frogger_patches(_am)
    results.append(install('barret','george','3-2','frogger','ANGERMAX',G.frogger_clips(g),
        'Frogger: the arcade cabinet; he plays furiously, a frog hops out of the screen at the foes for every shot; triumph, then he hugs it',
        meshes=_fmeshes,model={43:closeup(g),42:G.frogger_warmup(g)},
        script='e8 fc 2b e0 ea 2a f3 ec 2c 2d 2d 2d 2d 2d 2e e5 ee'))
    # owns model slot 43, the vain close-up the others name with intro=43 (Human Fund owned it); T445: and 42, his warm-up
    # (knuckles, neck, the moment) through the aura in place of its 25-frame wait (F4 19)
    _p=OUT/'george'/'frogger.json';_data=json.loads(_p.read_text());_data['code']=_wpatches;_data['scratch']=_scratch
    # Ungarmax's camera (0x4E) opens low under him looking up (the crotch shot) and comes in from below behind him:
    # both positions raised to chest height and the focus to his chest and face (position script 0, focus script 1).
    # T422: the whole camera rewritten (frogger_scripts: T419's raised close-up and focus kept, a three-quarter front
    # shot of his hands on the stick and the screen added), relocated into free script space (it outgrew FF7's).
    from fs7 import config as _cfg
    from fs7.disc import Disc as _Disc
    _d=_Disc.open(_cfg.base_bin(1))
    try:
        _data['camera']=frogger_camera(_d)     # T430: in place (T422's relocation took Safer's camera 392)
    finally:
        _d.close()
    # T420: T419's focus 420 to his left (script 1 offsets 3 and 14) is gone: that shot is the close-up, which plays
    # before the effect file (and so the cabinet) is loaded, so it framed empty floor with George cut off at the edge.
    _p.write_text(json.dumps(_data,separators=(',',':')).replace('],[','],\n[')+'\n')

    # Do the Opposite (4-1 since T386): 152 frames — crisp airborne hop-turn (0..6, ZERO foot skate!), smug "aha!"
    # epiphany with teacup flourish (6..33), swaggering grounded 6-step Disney backwards strut with contrapposto hip
    # bounce (34..94, ZERO foot skate!), and aristocratic tea-sipping & over-the-shoulder snubs (95..151, ZERO statue!).
    AWAY = -F
    opp_n = len(rig.ff7('CATASTRO', 0)[0])
    opp_home = g.stance.root[[0, 2]].copy()
    opp_fl = left_of(AWAY)

    # Exact grounded world-space foot tracks for the 6-step backwards strut (34..94):
    # Going backwards along +F (while facing AWAY = -F) out to +380*F and proudly back to home!
    def _opp_feet(d_along: float) -> tuple[np.ndarray, np.ndarray]:
        xz = opp_home + F[[0, 2]] * d_along
        return feet_at(xz, AWAY, width=82.0)

    Lo0, Ro0 = _opp_feet(0.0)
    Lo1, Ro1 = _opp_feet(125.0)
    Lo2, Ro2 = _opp_feet(255.0)
    Lo3, Ro3 = _opp_feet(380.0)
    # 6 alternating steps out (34..64) and 6 back (64..94): stance foot stays 100% locked while swing foot arcs!
    opp_l_track = [
        (-1.0, -1.0, Lo0, AWAY),
        (34.0, 39.0, Lo1, AWAY),
        (44.0, 49.0, Lo2, AWAY),
        (54.0, 59.0, Lo3, AWAY),
        (69.0, 74.0, Lo2, AWAY),
        (79.0, 84.0, Lo1, AWAY),
        (89.0, 94.0, Lo0, AWAY),
    ]
    opp_r_track = [
        (-1.0, -1.0, Ro0, AWAY),
        (39.0, 44.0, Ro1, AWAY),
        (49.0, 54.0, Ro2, AWAY),
        (59.0, 64.0, Ro3, AWAY),
        (64.0, 69.0, Ro2, AWAY),
        (74.0, 79.0, Ro1, AWAY),
        (84.0, 89.0, Ro0, AWAY),
    ]

    def opposite_pose(f: int) -> K.Pose:
        # 1. Pathetic hunched timid setup (f=0..4) -> 6-frame airborne 180° hop-turn (f=5..11, ZERO foot skate!)
        if f <= 11:
            if f <= 4:
                # Pathetic cowering loser George: hunched low, knees quaking, arms timidly pulled inward!
                quiver = 1.0 if (f & 1) == 0 else -1.0
                q = g.stand(front=F, height=368.0 + 4.0 * quiver, at=opp_home, bow=26.0, side=3.5 * quiver,
                            feet=(feet_at(opp_home, F, width=76.0)[0], feet_at(opp_home, F, width=76.0)[1]),
                            foot_fronts=(F, F))
                chest = q.joint(G.CHEST)
                g.hand_to(q, chest + F * 112.0 + L * 36.0 + UPV * -24.0, K.unit(F * 0.72 - L * 0.45 - UPV * 0.25),
                          roll=-78.0, pole=L - UPV * 0.45)
                g.prop_to(q, chest + F * 105.0 - L * 38.0 + UPV * -42.0, pole=-L - UPV * 0.45)
                q.turn(G.HEAD, np.cross(UPV, F), 18.0)
                q.turn(G.HEAD, UPV, 2.5 * quiver)
                return q
            turn = D.smoothstep(min(max((f - 5.2) / 5.6, 0.0), 1.0))
            front = yawed(F, 180.0 * turn)
            fl = left_of(front)
            air_u = min(max((f - 5.0) / 6.0, 0.0), 1.0)
            hop = 88.0 * (math.sin(math.pi * air_u) ** 0.55) if 5 < f < 11 else 0.0
            squash = 24.0 if f == 5 else (22.0 if f == 11 else 0.0)
            h = 408.0 - squash + hop
            bow = 24.0 * (1.0 - turn) - 10.0 * turn
            q = g.stand(front=front, height=h, at=opp_home, bow=bow, width=82.0)
            base = np.array([opp_home[0], -ANKLE_H - hop * 0.92, opp_home[1]])
            lw = min(1.0, hop / 38.0)
            g.plant(q, front, feet=(base + fl * 82.0, base - fl * 82.0),
                    foot_fronts=(front, front), foot_lifts=(lw, lw))
            chest = q.joint(G.CHEST)
            g.hand_to(q, chest + front * 145.0 + fl * 75.0 + UPV * -15.0,
                      K.unit(front * 0.85 + fl * 0.35), roll=-85.0, pole=fl - UPV * 0.45)
            g.prop_to(q, q.joint(G.R_UPPER) + UPV * -210.0 + front * 45.0 - fl * 45.0, pole=-fl - UPV * 0.45)
            q.turn(G.HEAD, np.cross(UPV, front), 14.0 * (1.0 - turn) - 10.0 * turn)
            return q

        front = AWAY
        fl = opp_fl
        b = D.breath_wave(f, period=30.0)

        # Root path & feet: anchored during alpha-chad transformation (12..33), grounded 6-step strut (34..94), anchored during tea (95..151)
        if 34 <= f <= 94:
            lp, lf_dir, lw = foot_track(opp_l_track, float(f), lift=72.0)
            rp, rf_dir, rw = foot_track(opp_r_track, float(f), lift=72.0)
            mid_xz = 0.5 * (lp[[0, 2]] + rp[[0, 2]])
            step_ph = (f - 34.0) * math.pi / 5.0
            sway_lat = math.sin(step_ph) * 26.0
            at_xz = mid_xz + fl[[0, 2]] * sway_lat
            pass_bob = abs(math.sin(step_ph))
            h = 392.0 + 28.0 * pass_bob
            bow = -17.0 - 4.5 * pass_bob
            side = -10.5 * math.sin(step_ph)
            sw = math.sin(step_ph)
        else:
            lp, lf_dir, lw = Lo0, AWAY, 0.0
            rp, rf_dir, rw = Ro0, AWAY, 0.0
            land_sq = 18.0 * (1.0 - D.ramp(f, 11.0, 13.5))
            sway_idle = math.sin(f * math.tau / 42.0)
            at_xz = opp_home + fl[[0, 2]] * (10.0 * sway_idle * D.ramp(f, 14.0, 18.0))
            h = 408.0 - land_sq + 4.5 * b
            bow = -12.0 - 2.5 * b
            side = 3.5 * sway_idle
            sw = 0.0

        # ABRUPT VIOLENT ALPHA-CHAD TRANSFORMATION SNAP (deadpan_whip!) + chest-puff power-tremor!
        alpha_wh = D.deadpan_whip(f, 11.8, 15.0, 21.5, hold_amp=0.05, over=1.34, end=1.0)
        idea_dn = D.ramp(f, 26.0, 33.5, D.ease_in_out)
        idea = max(0.0, min(1.34, alpha_wh)) * (1.0 - idea_dn)
        fold = D.ramp(f, 94.0, 102.5, D.ease_in_out)
        sip1 = max(0.0, D.antic_pulse(f, 105.0, 107.5, 112.5, 119.0, antic=-0.18, over=1.10))
        sip2 = max(0.0, D.antic_pulse(f, 129.0, 131.5, 136.5, 143.0, antic=-0.18, over=1.10))
        sip = min(1.10, sip1 + sip2)
        glance = (D.window(f, 116.0, 129.0, 4.5, 4.5) + D.window(f, 139.0, 151.0, 4.5, 3.5))
        flex_w = D.window(f, 121.0, 128.0, 2.0, 2.0)

        h = h + 16.0 * min(idea, 1.0) - 7.0 * sip + 8.0 * flex_w
        bow = bow - 13.0 * min(idea, 1.2) - 5.0 * fold + 10.0 * sip - 8.0 * flex_w
        q = g.stand(front=front, height=h, at=at_xz, bow=bow, side=side + 3.5 * glance,
                    feet=(lp, rp), foot_fronts=(lf_dir, rf_dir), foot_lifts=(lw, rw))

        chest = q.joint(G.CHEST)
        waist = q.joint(G.WAIST)
        mouth = g.mouth(q)

        p_carry = chest + front * (145.0 + 42.0 * sw) + fl * 78.0 + UPV * (-12.0 + 20.0 * abs(sw))
        p_idea = q.joint(G.HEAD) + UPV * (186.0 + 12.0 * math.sin(f * 0.6)) + fl * 145.0 + front * 95.0
        p_tea_hold = chest + front * 165.0 + fl * 62.0 + UPV * (-6.0 + 8.0 * b)
        p_tea_sip = mouth + front * 96.0 + fl * 28.0 + UPV * -36.0
        p_tea = D.arc_lerp(p_tea_hold, p_tea_sip, min(sip, 1.0), UPV * 24.0 + fl * 22.0)

        if f < 34:
            palm = D.arc_lerp(p_carry, p_idea, min(idea, 1.0), fl * 52.0 + front * 28.0)
            pt = K.unit((front * 0.85 + fl * 0.35) * (1.0 - min(idea, 1.0)) + (UPV * 0.78 + front * 0.50) * min(idea, 1.0))
            roll = -85.0
        elif f < 94:
            palm = p_carry
            pt = K.unit(front * 0.85 + fl * 0.35 + UPV * (0.18 * sw))
            roll = -85.0
        else:
            palm = D.arc_lerp(p_carry, p_tea, fold, fl * 22.0 + UPV * 14.0)
            pt = K.unit(front * 0.88 + fl * 0.32 + UPV * (0.15 * sip))
            roll = -85.0
        g.hand_to(q, palm, pt, roll=roll, pole=fl - UPV * 0.45)

        # Alpha-chad flexing arm during transformation (f=12..33), swagger swing on strut, folded on tea!
        r_flex = chest - fl * 175.0 + front * 65.0 + UPV * 55.0
        r_swing = waist - fl * 155.0 + front * (45.0 - 82.0 * sw) + UPV * (-95.0 + 22.0 * abs(sw))
        r_fold = chest + front * 148.0 + fl * 62.0 + UPV * (-72.0 + 6.0 * b)
        if f < 34:
            rtip = D.arc_lerp(r_swing, r_flex, min(idea, 1.0), -fl * 45.0 + UPV * 28.0)
        else:
            rtip = D.arc_lerp(r_swing, r_fold, fold, -fl * 45.0 + front * 45.0)
        g.prop_to(q, rtip, pole=-fl - UPV * 0.45)

        q.turn(G.HEAD, np.cross(UPV, front), -17.0 * min(idea, 1.0) - 11.0 * fold + 13.0 * sip + 3.0 * b - 7.0 * flex_w)
        q.turn(G.HEAD, UPV, 44.0 * glance + 8.0 * sw)
        q.turn(G.HEAD, front, 5.5 * sw)

        # TERRIFYING UNHINGED ALPHA-CHAD POWER-TREMOR on transformation peak (f=14..28) & smug flex (f=122..127)!
        power_w = D.window(f, 13.5, 29.0, 2.0, 3.5)
        if power_w > 0.05:
            D.rage_tremor(q, f, front, fl, amp=0.95 * power_w, torso_deg=9.5, arm_deg=9.5, head_deg=2.5, seed=41)
        elif flex_w > 0.1:
            D.rage_tremor(q, f, front, fl, amp=0.65 * flex_w, torso_deg=7.5, arm_deg=6.5, head_deg=2.0, seed=43)
        return q

    opp_poses = [opposite_pose(f) for f in range(opp_n)]
    opp_clip = finish_clip(g, opp_poses, weapon=STASH, overlap=0.35, spring=0.06,
                           limb_speed=39.0, hand_speed=24.0, fade_ends=2.5,
                           about='do the opposite: pathetic hunch -> violent alpha-chad transformation & power tremor')
    # CATASTRO's three meshes emptied (the shot column from the sky, the two blast discs that read as a dark
    # crater under him): the Snap! is George, not a bombardment.
    def empty(at,about):
        from fs7 import battlemodel as bm
        old=next(m for o,_,m in K.effect_meshes('CATASTRO') if o==at)
        raw=bm.Mesh([],[],old.pages).encode()
        return {'hex':raw.hex(),'bytes':len(raw),'about':about}
    results.append(install('barret','george','4-1','do-the-opposite','CATASTRO',
        {0: opp_clip},
        'Do the Opposite: the idea, an about-face, a proud backwards strut, arms folded with his back to the fight; '
        'no bombardment',
        meshes={0x14d54:empty(0x14d54,'no shot column'),0x15fa0:empty(0x15fa0,'no blast disc'),
                0x1655c:empty(0x1655c,'no blast disc')},
        intro=43))
    import george_snap_props
    CODE_ABOUT={0x4b38:"T422: the camera program's frame turns with George's own facing (yaw), not with his z against "
                       "a reference (FF7: 0x800 when the reference is less than his z): in a back attack he kept facing -z while the frame "
                       "turned, so every shot after the about-face showed his back",
                0x4894:"one hurt event, not ten: the record's other nine results re-apply a condition he has and show Miss",
                0x4380:"he stays on the ground: no lift into the sky (the caster's y, 0x80151A4E + 0xB9C k)",
                0x450c:"no descent from the sky either",
                0x4578:"no white fade at the landing (0x800D5138)",
                0x423c:"T419: the take-off smoke (thread 0x40C8) puffs are spawned at size 1 (FF7: 4096-6143): they smeared grey noise over the floor at his feet; no puff at all (its spawns or the 0x800D3F0C call nopped) put a frame of rainbow junk on the floor (seen both ways)",
                OPP_CAM:"T419: CATASTRO's own camera program (u16 words, read by its camera thread 0xC68; spawned at 0x4C8C) rewritten on George: the face shot 1500 back (at 1000 the near plane cut his scalp: a dark box), a medium shot for the strut, close for the cup, and no flight to the sky (FF7: 8000 back, then a shot from 15,000 up: he was a speck)",
                0x1f8:"The Fire: no white flash at the shot (0x800D5138)",
                # It's Not You (H_BLOW): the launch thread (0x801B078C, spawned at hit step 15 only when the removal
                # lands: the hit mask 0x80161DE8 is tested first) becomes a sulky walk away along the floor
                0xeec:"the foe is not thrown up: no upward speed",
                0x91c:"no gravity: it stays on the floor",
                0x954:"it turns its back as it goes (half a turn in 16 steps), no spin",
                0xebc:"it walks off to the side (x from the cosine of George's facing), not straight away from the camera",
                0xf1c:"(z from the sine)",
                0x7d4:"the walk lasts 40 steps, not the 20-step flight (it must end before the hit thread does: the removal is its last act)",
                0xaa0:"no dissolve on the way (0x18EA stays full: any less draws the foe see-through); it pops only at the end, off in the distance",
                **{at:about for at,_,about in george_snap_props.breakup(None,BREAKUP_LAUNCH)},
                0xb88:"the launch thread draws no mesh of its own on the foe (render record 0x13480; the primitive pointer passes through)"}
    # Native projectiles use GTE depth-cue whitening and a second additive
    # glow pass. Disable those for solid props so the card/hair/cabinet read.
    import struct
    from fs7 import config
    from fs7.disc import Disc
    disc=Disc.open(config.base_bin(1))
    try:
        for stem,effect,edits in [
            ('the-fire','HVSHOT',[(0x1f8,bytes(4))]),
            ('toupee','M_BREAK',[(0x593e,b'\0\0')]),
            ('its-not-you','H_BLOW',[(0xeec,bytes.fromhex('0e0020a6')),(0x91c,bytes.fromhex('00004224')),
                                     (0x954,bytes.fromhex('80006324')),(0x7d4,bytes.fromhex('28004228')),
                                     (0xebc,bytes.fromhex('d0e6000c')),(0xf1c,bytes.fromhex('9de6000c')),
                                     (0xaa0,bytes.fromhex('2128a000')),(0xb88,bytes.fromhex('2110e000'))]
                                    +[(at,new) for at,new,_ in george_snap_props.breakup(None,BREAKUP_LAUNCH)]),
            ('do-the-opposite','CATASTRO',[(0x186b4,struct.pack('<I',0x20)),(0x4894,bytes.fromhex('01004228')),
                                           (0x4380,bytes(4)),(0x450c,bytes(4)),(0x4578,bytes(4)),
                                           (0x423c,bytes.fromhex('01000524')),(0x4b38,OPP_FRAME),(OPP_CAM,G.opposite_camera(disc.read('MAGIC/CATASTRO.BIN')))]),
        ]:
            path=OUT/'george'/(stem+'.json');data=json.loads(path.read_text())
            blob=disc.read('MAGIC/'+effect+'.BIN')
            data['code']=[{'at':hex(at),'old':blob[at:at+len(new)].hex(),'new':new.hex(),
                          'about':CODE_ABOUT.get(at,'Solid prop colours instead of projectile glow')}
                          for at,new in edits]
            path.write_text(json.dumps(data,separators=(',',':')).replace('],[','],\n[')+'\n')
        # Toupee (T445): one routine round the buffer-reset thread (0x9F4, spawned at 0xA84; it outlives the master and
        # the sparkles) draws the toupee on his head (to TOUPEE_LAUNCH), in flight to the foe's head and on it to the
        # end, and holds the camera on the two-shot and then on the foe; the counter, the routine and the toupee live
        # in the emptied ball's allocation (0x5090). No white flash (0x1F8, 0x800D5138).
        import george_snap_props as P
        path=OUT/'george'/'toupee.json';data=json.loads(path.read_text())
        blob=disc.read('MAGIC/M_BREAK.BIN')
        room=next(n for o,n,_ in K.effect_meshes('M_BREAK') if o==G.TOUPEE_SPARE)
        empty=len(bytes.fromhex(data['meshes'][hex(G.TOUPEE_SPARE)]['hex']))
        wig=bytes.fromhex(K.mesh_json(G.head_wig())['hex'])
        counter_at=(G.TOUPEE_SPARE+empty+3)&~3
        code_at=(counter_at+12+15)&~15
        # T446: Mindblow's ball thread (0x28, spawned at 0x54C; it drew the emptied ball) is a stub that ends itself,
        # and its bytes hold the toupee's shot table and camera subroutine (the routine and the toupee fill the ball's allocation)
        stub=G.TOUPEE_BALL_STUB
        table_at=0x28+len(stub)
        table=P.shot_rows(G.TOUPEE_SHOTS)
        sub_at=(table_at+len(table)+3)&~3
        sub=P.toupee_shots_sub(sub_at,table_at)
        assert sub_at+len(sub)<=0x258,hex(sub_at+len(sub))
        def flight(wig_at):
            return P.toupee_flight(0x9f4,G.TOUPEE_PRIM,code_at,counter_at,wig_at,head=G.HEAD,launch=G.TOUPEE_LAUNCH,
                                   frames=G.TOUPEE_FLIGHT,lift=G.TOUPEE_LIFT,spin=G.TOUPEE_SPIN,tilt=G.TOUPEE_TILT,
                                   land_dy=G.TOUPEE_LAND_DY,land_dy_big=G.TOUPEE_LAND_BIG,land_pull_big=G.TOUPEE_PULL_BIG,land_s_big=G.TOUPEE_LAND_S_BIG,
                                   scales=G.TOUPEE_SCALES,shots=G.TOUPEE_SHOTS,table_at=table_at,sub_at=sub_at)
        wig_at=code_at+((len(flight(0))+15)&~15)
        code=flight(wig_at)
        assert wig_at+len(wig)<=G.TOUPEE_SPARE+room,(hex(wig_at+len(wig)),hex(G.TOUPEE_SPARE+room))
        wa=0x801b0000+code_at
        hook=struct.pack('<II',0x3c040000|((wa+0x8000)>>16),0x24840000|(wa&0xffff))
        assert blob[0xa84:0xa8c]==bytes.fromhex('1b80043cf4098424'),blob[0xa84:0xa8c].hex()
        data['code']+=[{'at':hex(code_at),'old':bytes(len(code)).hex(),'new':code.hex(),'about':'T445: the reset thread, then the toupee on his head, in flight and on the foe, and the camera on the two-shot and the foe'},
                       {'at':hex(wig_at),'old':bytes(len(wig)).hex(),'new':wig.hex(),'about':'the toupee'},
                       {'at':'0xa84','old':blob[0xa84:0xa8c].hex(),'new':hook.hex(),'about':'T445: spawn the toupee routine in place of the buffer-reset thread 0x9F4'},
                       {'at':'0x28','old':blob[0x28:sub_at+len(sub)].hex(),'new':(stub+table+bytes(sub_at-table_at-len(table))+sub).hex(),'about':'T446: the ball thread ends itself at once (its ball is emptied; no white flash, 0x800D5138, either); its bytes hold the toupee\'s shot table and camera subroutine'}]
        data['camera']=G.toupee_camera(disc)     # T422: never bald on screen before it flies
        path.write_text(json.dumps(data,separators=(',',':')).replace('],[','],\n[')+'\n')
        # Do the Opposite's cup of tea (T389): a prop wrapper in place of CATASTRO's master thread (0x42A8, spawned at
        # 0x4C70) draws it at his left hand; wrapper and cup live in the emptied shot column's allocation (0x14D54).
        path=OUT/'george'/'do-the-opposite.json';data=json.loads(path.read_text())
        blob=disc.read('MAGIC/CATASTRO.BIN')
        empty_len=len(bytes.fromhex(data['meshes']['0x14d54']['hex']))
        cup=bytes.fromhex(K.mesh_json(P.teacup())['hex'])
        code_at=(0x14d54+empty_len+15)&~15
        probe=P.bone_props(0x42a8,[(0,0,0,0,0)],0x80163c74,code_at)
        cup_at=code_at+((len(probe)+15)&~15)
        assert cup_at+len(cup)<=0x14d54+4684
        code=P.bone_props(0x42a8,[(cup_at,G.L_HAND,0,0x7ffe,0x20)],0x80163c74,code_at)
        wa=0x801b0000+code_at
        hook=struct.pack('<II',0x3c040000|((wa+0x8000)>>16),0x24840000|(wa&0xffff))
        data['code']+=[{'at':hex(code_at),'old':bytes(len(code)).hex(),'new':code.hex(),'about':'prop wrapper: the master thread, then the teacup at his left hand'},
                       {'at':hex(cup_at),'old':bytes(len(cup)).hex(),'new':cup.hex(),'about':'the cup of tea on its saucer'},
                       {'at':'0x4c70','old':blob[0x4c70:0x4c78].hex(),'new':hook.hex(),'about':'spawn the teacup wrapper in place of the master thread'}]
        # T434: the floor junk (one frame of 15-bit-coloured blocks round his feet, T419/T422): CATASTRO's ground grid
        # (thread 0x2AC4: 32 x 16 cells of GT4, tpage 0x14E, 138 steps) samples a snapshot of the screen that its init
        # (0x2278 -> 0x2020: a draw environment and a copy into VRAM 896,0) queues on step 0, and that copy is drawn
        # after the grid, so the grid's first frame showed whatever VRAM held there. GRID_INIT wraps the init and returns
        # past the grid's draw call (0x2B44-0x2B50) on that step only; from step 1 the grid draws on the snapshot (FF7's
        # warped floor), as before.
        grid_at=(cup_at+len(cup)+15)&~15
        grid=G.grid_init_wrapper(0x801b0000+grid_at)
        assert grid_at+len(grid)<=0x14d54+4684
        jal=(0x0c000000|(((0x801b0000+grid_at)>>2)&0x3ffffff)).to_bytes(4,'little')
        assert blob[0x2b34:0x2b38]==(0x0c000000|((0x801b2278>>2)&0x3ffffff)).to_bytes(4,'little')
        data['code']+=[{'at':hex(grid_at),'old':bytes(len(grid)).hex(),'new':grid.hex(),'about':'T434: the ground grid\'s init, then past its first draw (its screen snapshot is not in VRAM yet: the floor junk)'},
                       {'at':'0x2b34','old':blob[0x2b34:0x2b38].hex(),'new':jal.hex(),'about':'T434: the grid thread calls the init wrapper on step 0'}]
        path.write_text(json.dumps(data,separators=(',',':')).replace('],[','],\n[')+'\n')
        import george_snap_props
        path=OUT/'george'/'summer-of-george.json';data=json.loads(path.read_text())
        hidden,patches=george_snap_props.changes(disc.read('MAGIC/S_BEAM.BIN'))
        data['meshes']={hex(k):v for k,v in hidden.items()}|{'0x12448':george_snap_props.sunbeam(disc.read('MAGIC/S_BEAM.BIN'))};data['code']=patches+george_snap_props.sunshine(disc.read('MAGIC/S_BEAM.BIN'))
        path.write_text(json.dumps(data,separators=(',',':')).replace('],[','],\n[')+'\n')
    finally:
        disc.close()
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", type=Path)
    a = ap.parse_args()
    clips = build(a.sheets)
    for k, c in clips.items():
        print(k, c.frames())
    for slot, path in looks(clips).items():
        print(slot, path.relative_to(ROOT), path.stat().st_size, "bytes")
    for path in comedy():
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
