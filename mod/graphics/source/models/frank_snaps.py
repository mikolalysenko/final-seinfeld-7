"""Frank's Snap!s (FF7: Cid's limits), choreographed on his own battle model (T335; docs/LIMITS.md "Snaps").

    uv run python mod/graphics/source/models/frank_snaps.py              # the look files in mod/limits/frank/
    uv run python mod/graphics/source/models/frank_snaps.py --sheets DIR # and a preview sheet per clip
    uv run fs7 limits --record frank 1-2                                 # in the engine, next to FF7's

Frank's skeleton is Cid's (CID; frank_ff7.py dresses it in Rude's cardigan and slacks), so this file has its own
bone names. What differs from Jerry's (CLOUD):

* the arms hang from the waist (bone 1), as George's do; the chest (2) carries only the head (3);
* each arm is collar, shoulder, upper arm, forearm, hand (5-9 left, 13-17 right): the IK runs on the upper arm;
* the stance stands side-on like Cloud's (the enemy at -z, the right arm and leg towards it), the waist turned 45
  degrees towards them; the root never turns (the waist carries the facing);
* the left hand (9) holds the pole (his weapon, the Festivus pole) and the right hand is free.

Mikola, 2026-11-14: "for frank, replace garage sale with 'OUR WATERPIK!'"; and "keep Cid's rapid lunging motion and
make it Stop Short!: Frank lunges across the 8 enemies slamming an invisible car brake and throwing his right arm
across their chests with a giant screeching tire sound".
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import snap_disney as D  # noqa: E402
import snap_kit as K  # noqa: E402
from cameo_kit import ROOT, ease  # noqa: E402

OUT = ROOT / "mod" / "limits" / "frank"

# CID's skeleton (Frank): bone numbers by role
WAIST, CHEST, HEAD = 1, 2, 3
L_COLLAR, L_SHOULDER, L_UPPER, L_FORE, L_HAND = 5, 6, 7, 8, 9
R_COLLAR, R_SHOULDER, R_UPPER, R_FORE, R_HAND = 13, 14, 15, 16, 17
L_THIGH, L_SHIN, L_ANKLE, L_BALL, L_TOE = 19, 20, 21, 22, 23
R_THIGH, R_SHIN, R_ANKLE, R_BALL, R_TOE = 25, 26, 27, 28, 29
UPV = np.array([0.0, -1.0, 0.0])      # up (FF7 is y down)
DOWNV = -UPV
TOWARDS = np.array([0.0, 0.0, 1.0])   # away from the enemies: towards the party, and most of FF7's cameras
STASH = lambda pose, f: K.pointing([0.0, 0.0, 1.0], [0.0, 24000.0, 0.0])  # hide 10-ft pole under floor for prop/car gags


def acted_clip(*args, **kwargs):
    return K.clip(*args, extra=K.natural_neck(HEAD), **kwargs)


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


def lerp(a, b, t):
    return np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t


def blend4(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Two 4x4s blended (rotation slerped)."""
    m = np.eye(4)
    m[:3, :3] = K.slerp(a[:3, :3], b[:3, :3], t)
    m[:3, 3] = a[:3, 3] * (1 - t) + b[:3, 3] * t
    return m


def bump(f: float, at: float, rise: float, fall: float) -> float:
    """0 -> 1 -> 0 around frame `at`: up over `rise` frames before it, down over `fall` after."""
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


def _limb_deg(p: K.Pose, upper: int, lower: int) -> float:
    a = -p.direction(upper)
    b = p.direction(lower)
    return math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))


class Frank:
    """The rig plus his stance, and the verbs his body needs."""

    def __init__(self, name: str = "CID"):
        self.rig = K.Rig.party(name)
        self.stance = self.rig.pose()
        rot, _ = self.stance.world()
        self.rot0 = rot
        self.front0 = flat(self.stance.local[WAIST][:, 1])        # the waist's +y: the way his body faces
        self.rig.face_dir = rot[HEAD].T @ flat([1.0, 0.0, 0.0])    # his face looks where the stance's chest does
        self.arm = abs(self.rig.lengths[R_UPPER]) + abs(self.rig.lengths[R_FORE])
        self.leg_len = abs(self.rig.lengths[R_THIGH]) + abs(self.rig.lengths[R_SHIN])
        self.stance_ankles = (self.stance.tip(L_SHIN).copy(), self.stance.tip(R_SHIN).copy())
        self.stance_knee_poles = tuple(
            K.unit(self.stance.joint(shin) - 0.5 * (self.stance.joint(thigh) + self.stance.tip(shin)))
            for thigh, shin in ((L_THIGH, L_SHIN), (R_THIGH, R_SHIN))
        )
        self.closeup_end: dict[str, K.Pose] = {}

    # -- a whole figure ------------------------------------------------------------------------------
    def torso(self, p: K.Pose, front, bow: float = 0.0, side: float = 0.0, chest_bow: float = 0.0) -> K.Pose:
        """The waist (and everything it carries: chest, head, both arms) turned to face `front`, bowed `bow`
        degrees forward (negative: leaning back) and `side` degrees to his left."""
        front = flat(front)
        p.local[WAIST] = K.between(self.front0, front) @ self.stance.local[WAIST]
        for b in (CHEST, HEAD, L_COLLAR, L_SHOULDER, R_COLLAR, R_SHOULDER):
            p.local[b] = self.stance.local[b].copy()
        if bow:
            p.turn(WAIST, np.cross(UPV, front), bow)
        if side:
            p.turn(WAIST, np.cross(UPV, left_of(front)), side)
        if chest_bow:
            p.turn(CHEST, np.cross(UPV, front), chest_bow)
        return p

    def chest_center(self, p: K.Pose) -> np.ndarray:
        """Upper chest sternum center (between the two shoulder sockets, y ~ -658 in stance)."""
        return 0.5 * (p.joint(L_UPPER) + p.joint(R_UPPER))

    def facing(self, p: K.Pose) -> np.ndarray:
        rot, _ = p.world()
        return flat(rot[WAIST][:, 1])

    def leg(self, p: K.Pose, side: int, ankle, knee, toe,
            max_frac: float = 0.96, min_frac: float = 0.28, ref_pose: K.Pose | None = None) -> K.Pose:
        """A leg (side +1 left, -1 right) with its ankle at `ankle`, soft-clamped so knees never lock."""
        thigh, ank, ball, tip = (L_THIGH, L_ANKLE, L_BALL, L_TOE) if side > 0 else (R_THIGH, R_ANKLE, R_BALL, R_TOE)
        D.safe_reach(p, thigh, ankle, knee, ref_pose=ref_pose or self.stance,
                     max_frac=max_frac, min_frac=min_frac, reset_from_ref=True)
        toe = K.unit(toe)
        p.aim(ank, K.unit(DOWNV - toe * 0.15))
        p.aim(ball, toe)
        p.aim(tip, toe)
        return p

    def hand(self, p: K.Pose, side: int, wrist, point, pole,
             max_frac: float = 0.955, min_frac: float = 0.30, ref_pose: K.Pose | None = None) -> K.Pose:
        """A hand (side +1 left, -1 right): soft-clamped, twist-clean two-bone IK without locked elbows."""
        upper, hb = (L_UPPER, L_HAND) if side > 0 else (R_UPPER, R_HAND)
        D.safe_reach(p, upper, wrist, pole, ref_pose=ref_pose or self.stance,
                     max_frac=max_frac, min_frac=min_frac, reset_from_ref=True)
        p.aim(hb, K.unit(point))
        return p

    def anchor_stance_feet(self, p: K.Pose, l_pos=None, r_pos=None, l_lift: float = 0.0, r_lift: float = 0.0,
                           max_frac: float = 0.96) -> K.Pose:
        """Pin Frank's boots to exact world ankle positions (default: his stance floor contact) so hip
        squash, leans, and weight shifts never slide his feet."""
        left_ax = left_of(self.front0)
        targets = (self.stance_ankles[0] if l_pos is None else np.asarray(l_pos, float),
                   self.stance_ankles[1] if r_pos is None else np.asarray(r_pos, float))
        lifts = (l_lift, r_lift)
        chains = ((L_THIGH, L_SHIN, L_ANKLE, L_BALL, L_TOE), (R_THIGH, R_SHIN, R_ANKLE, R_BALL, R_TOE))
        for idx, (thigh, shin, ank, ball, toe) in enumerate(chains):
            D.safe_reach(p, thigh, targets[idx], self.stance_knee_poles[idx],
                         ref_pose=self.stance, max_frac=max_frac, min_frac=0.26, reset_from_ref=True)
            rot, _ = p.world()
            want_ank = self.rot0[ank]
            if lifts[idx] > 1e-3:
                want_ank = K.axis_angle(left_ax, -16.0 * lifts[idx]) @ want_ank
            p.local[ank] = rot[shin].T @ want_ank
            p.local[ball] = self.stance.local[ball].copy()
            p.local[toe] = self.stance.local[toe].copy()
        return p

    def replant(self, p: K.Pose, ff7_pose: K.Pose, floor_tol: float = 58.0, max_frac: float = 0.96) -> K.Pose:
        """Keep FF7's grounded feet pinned to their exact world contact after hip/torso acting."""
        return D.replant_ff7_feet(p, ff7_pose, floor_tol=floor_tol,
                                  knee_front=self.facing(ff7_pose), max_frac=max_frac)

    def soften_limbs(self, p: K.Pose, max_deg: float = 171.0, min_deg: float = 24.0) -> K.Pose:
        """Smoothly cushion any hyperextended (>171 deg) or over-folded (<24 deg) arm/leg without pops."""
        F = self.facing(p)
        L = left_of(F)
        limbs = (
            (L_UPPER, L_FORE, L + DOWNV * 0.4, 0.955, 0.30, None),
            (R_UPPER, R_FORE, -L + DOWNV * 0.4, 0.955, 0.30, None),
            (L_THIGH, L_SHIN, F + L * 0.25, 0.96, 0.28, L_ANKLE),
            (R_THIGH, R_SHIN, F - L * 0.25, 0.96, 0.28, R_ANKLE),
        )
        for upper, lower, fb_pole, max_f, min_f, ank in limbs:
            ang = _limb_deg(p, upper, lower)
            w = 0.0
            if ang > max_deg:
                w = D.smoothstep((ang - max_deg) / max(177.0 - max_deg, 1.0))
            elif ang < min_deg:
                w = D.smoothstep((min_deg - ang) / max(min_deg - 16.0, 1.0))
            if w <= 1e-4:
                continue
            rot_before, _ = p.world()
            start = p.joint(upper)
            mid = p.joint(lower)
            tip = p.tip(lower)
            pole = mid - 0.5 * (start + tip)
            if float(np.linalg.norm(pole)) < 8.0:
                pole = fb_pole
            q = p.copy()
            D.safe_reach(q, upper, tip, pole, max_frac=max_f, min_frac=min_f, reset_from_ref=False)
            p.local[upper] = K.slerp(p.local[upper], q.local[upper], w)
            p.local[lower] = K.slerp(p.local[lower], q.local[lower], w)
            if ank is not None:
                rot_after, _ = p.world()
                p.local[ank] = K.slerp(p.local[ank], rot_after[lower].T @ rot_before[ank], w)
        return p

    def polish(self, poses: list[K.Pose], overlap_scale: float = 0.75, spring: float = 0.08,
               skip_overlap: tuple[int, ...] = (), limb_speed: float | None = 34.0,
               skip_speed: tuple[int, ...] = (), fade_ends: float = 2.5) -> list[K.Pose]:
        """Apply Disney overlapping action / follow-through + CID neck & angular speed guards."""
        out = poses
        if overlap_scale > 0.0:
            delays = D.default_overlap_delays("CID", scale=overlap_scale, exclude_bones=skip_overlap)
            out = D.apply_overlap(out, delays, spring=spring, fade_ends=fade_ends)
        out = [self.soften_limbs(p) for p in out]
        return D.guard_poses(out, limb_speed=limb_speed, skip_speed=skip_speed, ref_pose=self.stance)

    def look(self, p: K.Pose, direction, weight: float = 1.0) -> K.Pose:
        return p.look(p.joint(HEAD) + K.unit(direction) * 1000, weight)

    def nod(self, p: K.Pose, deg: float) -> K.Pose:
        """The head tipped forward (chin down) `deg` degrees, about his own left-right axis."""
        return p.turn(HEAD, np.cross(UPV, self.facing(p)), deg)

    def pole_in(self, ff7: list[K.Pose], fw: list[np.ndarray]):
        """A weapon track: the pole held in his left hand the way FF7's clip holds it that frame, wherever the
        recipe has put the hand."""
        def at(pose: K.Pose, f: float) -> np.ndarray:
            i = min(int(f), len(fw) - 1)
            g = np.linalg.inv(ff7[i].hand(L_HAND)) @ fw[i]
            return pose.hand(L_HAND) @ g
        return at

    def _collision_geom(self):
        """Cached non-hand body bone OBBs and weapon00 dense sample points for collision-free pole placement."""
        geom = getattr(self, "_geom_cache", None)
        if geom is not None:
            return geom
        boxes = {}
        for i, b in enumerate(self.rig.model.skeleton.bones):
            if i in (L_HAND, R_HAND) or b.mesh is None or not b.mesh.vertices:
                continue
            v = np.array(b.mesh.vertices, float)
            vmin, vmax = v.min(axis=0), v.max(axis=0)
            ext = vmax - vmin
            if float(np.max(ext)) >= 12.0:
                thresh = max(16.0, 0.18 * float(min(ext)))
                boxes[i] = (vmin, vmax, thresh)
        wl = self.rig.model.weapon_list()
        wm = self.rig.model.weapons[wl[0]].bones[0].mesh
        wv = np.array(wm.vertices, float)
        wmin, wmax = wv.min(axis=0), wv.max(axis=0)
        zs = np.linspace(wmin[2], wmax[2], 74)
        corners = ((wmin[0], wmin[1]), (wmax[0], wmin[1]), (wmin[0], wmax[1]), (wmax[0], wmax[1]), (0.0, 0.0))
        pts = np.vstack([np.column_stack([np.full_like(zs, x), np.full_like(zs, y), zs]) for x, y in corners])
        geom = (boxes, pts, float(wmin[2]), float(wmax[2]))
        self._geom_cache = geom
        return geom

    def pole_margin(self, pose: K.Pose, wmat: np.ndarray, safety: float = 6.5) -> float:
        """Worst penetration above `(thresh - safety)` across all non-hand body bones (<= 0 means cleanly clear)."""
        boxes, pts, _, _ = self._collision_geom()
        W = wmat[:3, 3][None, :] + (wmat[:3, :3] @ pts.T).T
        rot, org = pose.world()
        worst = -1e9
        for b, (vmin, vmax, thresh) in boxes.items():
            loc = (W - org[b][None, :]) @ rot[b]
            pen = np.minimum(loc - vmin[None, :], vmax[None, :] - loc).min(axis=1)
            ex = float(pen.max()) - (thresh - safety)
            if ex > worst:
                worst = ex
        return worst

    def clear_pole_track(self, poses: list[K.Pose], base_track, safety: float = 6.5):
        """Wrap a pole weapon track so Frank's 1,461-unit Festivus pole stays visibly gripped in `L_HAND`
        while NEVER clipping his head, spine, pelvis, arms, or legs on any frame."""
        n = len(poses)
        mats = [base_track(poses[f], f) for f in range(n)]
        changed = [False] * n
        for f, p in enumerate(poses):
            if self.pole_margin(p, mats[f], safety=safety) <= 0.0:
                continue
            changed[f] = True
            F = self.facing(p)
            L = left_of(F)
            palm = p.tip(L_HAND)
            # Base pole direction (long end is -z) and current grip slide
            z0 = K.unit(mats[f][:3, 2])
            long0 = -z0
            # Build clean pivot directions away from Frank's torso/head/legs while remaining naturally held
            body_out = K.unit(palm - p.joint(CHEST))
            pivots = [
                K.unit(L * 0.65 + UPV * 0.55 + F * 0.45),
                K.unit(UPV * 0.80 + L * 0.45 + F * 0.38),
                K.unit(L * 0.85 + F * 0.35 + UPV * 0.38),
                K.unit(L * 0.80 + DOWNV * 0.40 + F * 0.42),
                K.unit(F * 0.65 + L * 0.58 + UPV * 0.48),
                K.unit(-F * 0.45 + L * 0.65 + UPV * 0.60),
                body_out,
                K.unit(L * 0.92 + UPV * 0.30 + F * 0.20),
                K.unit(DOWNV * 0.55 + L * 0.68 + F * 0.48),
            ]
            best_m = None
            best_score = 1e9
            found_clear = False
            # Try small tilts from long0 toward safe outward directions, plus grip slides so butt clears L_FORE
            for out_shift in (0.0, 22.0, 44.0, 74.0):
                for slide in (310.0, 355.0, 240.0, 385.0):
                    # First test pure slide + small outward knuckle offset along original direction
                    cand_dirs = [(0.0, long0)]
                    for ang_frac in (0.20, 0.38, 0.58, 0.78, 1.0):
                        for pv in pivots:
                            d = K.unit(long0 * (1.0 - ang_frac) + pv * ang_frac)
                            cand_dirs.append((ang_frac, d))
                    for ang_frac, ld in cand_dirs:
                        orig = palm + L * (out_shift * 0.8) + F * (out_shift * 0.4) + ld * slide
                        m = K.pointing(-ld, orig, x_hint=F)
                        ex = self.pole_margin(p, m, safety=safety)
                        # Cost prefers minimal rotation from FF7/base pole, minimal shift, and natural grip slide
                        ang = math.degrees(math.acos(float(np.clip(np.dot(long0, ld), -1.0, 1.0))))
                        score = ang + 0.35 * out_shift + 0.04 * abs(slide - 310.0)
                        if ex <= 0.0:
                            if not found_clear or score < best_score:
                                found_clear = True
                                best_score = score
                                best_m = m
                        elif not found_clear and ex < best_score:
                            best_score = ex
                            best_m = m
                    if found_clear and best_score < 28.0:
                        break
                if found_clear and best_score < 28.0:
                    break
            if best_m is not None:
                mats[f] = best_m
        # Smooth 1-frame neighbor lead-in/out around adjusted frames (only when still collision-free!)
        smoothed = [m.copy() for m in mats]
        for f in range(n):
            if changed[f]:
                continue
            nb = [j for j in (f - 1, f + 1) if 0 <= j < n and changed[j]]
            if nb:
                cand = blend4(mats[f], mats[nb[0]], 0.35)
                if self.pole_margin(poses[f], cand, safety=safety) <= 0.0:
                    smoothed[f] = cand
        return lambda pose, f: smoothed[min(int(f), n - 1)]


# -- OUR WATERPIK! (1-2, Dynamite: DYNAMITE) ------------------------------------------------------------------
#
# Somebody has been at the family's Waterpik. Frank, outraged, a small domestic grievance blown up huge: in the
# close-up he jabs a finger at the enemies (model slot 42); in Dynamite's clip (entry 0, 111 frames, FF7's camera)
# he pulls the Waterpik out from behind his back (FF7 pulls the stick), shakes it at the camera at arm's length
# ("OUR WATERPIK!"), peers into its nozzle where Cid lit the fuse at his cigarette (FF7's fuse sparks come out of the
# nozzle, in his face: he jerks back, sputtering), and hurls it at them (FF7's throw). The thrown stick is
# DYNAMITE.BIN's mesh 0x11424 (68 vertices, 2,224 bytes): rebuilt as the Waterpik (`waterpik`), in his hand and in
# the air; the blast is repainted as a water burst (mod/limits/frank.toml: the sheet blue-white, the three flying
# rocks as water drops, `water_drops`).
#
# FF7's clip, by frame (the camera on him to about 75): 0-16 the hand goes behind his back; 18-36 the stick held
# out at the camera; 40-58 to his face, the fuse lit (the sparks about 45-60); 60-72 the wind-up and the throw;
# then the enemies (the blast about frame 98).

STICK = 0x11424
DYNAMITE_N = 111


def outrage_closeup(fr: Frank) -> K.Clip:
    """Slot 42 (20 frames): proud deadpan homeowner posture -> ABRUPT whip-snap explosion into apoplectic
    15 Hz rage-tremor finger jabs ("YOU'RE NOT GIVING AWAY OUR WATERPIK!!")."""
    st = fr.stance
    F = fr.front0
    L = left_of(F)
    foe = K.unit(np.array([0.15, 0.0, -1.0]))                    # the enemies, a little to his front

    def pose(f: int) -> K.Pose:
        p = st.copy()
        # Deadpan proud presentation (f=0..8) -> ABRUPT 3-frame whip-snap explosion at f=8.5..11.5!
        snap = D.deadpan_whip(f, 8.2, 11.4, 16.5, hold_amp=0.06, over=1.24, end=1.0)
        snap_c = min(max(snap, 0.0), 1.0)
        # Escalating punch jab surges on top of the snap (f=12 and f=16)
        j1 = D.punch_impact_pulse(f, 12.0, antic_frames=2.5, snap_frames=1.8, settle_frames=4.5, antic=-0.25, over=1.18)
        j2 = D.punch_impact_pulse(f, 16.5, antic_frames=2.5, snap_frames=1.8, settle_frames=5.0, antic=-0.28, over=1.22)
        jab = max(0.0, snap_c * 0.72 + 0.35 * max(j1, j2))
        calm_w = 1.0 - snap_c
        # Deadpan subtle proud chest-out breath -> deep coil dip -> sudden violent forward hip lunge!
        b = D.breath_wave(f, period=26.0) * calm_w
        coil_dip = D.window(f, 5.5, 10.5, fade_in=2.2, fade_out=1.8)
        hip_drop = -14.0 * calm_w + 6.0 * b + 44.0 * coil_dip - 26.0 * snap_c + 22.0 * max(0.0, -min(j1, j2))
        lunge = -10.0 * calm_w + 38.0 * snap_c + 16.0 * max(0.0, max(j1, j2))
        p.root = st.root + DOWNV * hip_drop + foe * lunge + L * (-10.0 * snap_c)
        # Calm upright homeowner -> violent leaning-forward apoplectic rage twist!
        yaw = 4.0 * calm_w - 22.0 * snap_c - 7.0 * max(j1, j2)
        bow = -6.0 * calm_w - 3.0 * b + 18.0 * snap_c + 7.0 * max(j1, j2)
        side = -9.0 * snap_c
        fr.torso(p, yawed(F, yaw), bow=bow, side=side, chest_bow=-4.0 * calm_w + 8.0 * snap_c)
        p.turn(R_COLLAR, np.cross(UPV, F), -18.0 * snap_c)
        p.turn(L_COLLAR, np.cross(UPV, F), -10.0 * snap_c)
        # Right hand: calm polite gesture near chest -> blistering accusatory stab at the enemies!
        sh = p.joint(R_UPPER)
        polite = sh + F * 125.0 + UPV * 25.0 - L * 20.0
        stab = sh + foe * 234.0 + UPV * 42.0 + F * 28.0 - L * 18.0
        engage = D.ramp(f, 0.0, 3.5, D.smoothstep)
        t_arm = min(max(snap, 0.0), 1.08)
        arc_w = D.arc_lerp(polite, stab, min(t_arm, 1.0), UPV * 34.0 - L * 24.0) + foe * (18.0 * max(0.0, jab - 0.8))
        wrist = lerp(st.joint(R_HAND), arc_w, engage)
        hand_dir = K.unit(lerp(st.direction(R_HAND), foe + UPV * (0.22 - 0.14 * snap_c), engage))
        fr.hand(p, -1, wrist, hand_dir, pole=DOWNV * 0.75 - L * 0.55 + F * 0.25)
        # 15 Hz apoplectic rage tremor once snapped (calibrated for close-up pop <= 85!)
        rage_w = D.ramp(f, 10.5, 13.0)
        if rage_w > 1e-4:
            D.rage_tremor(p, f, fr.facing(p), left_of(fr.facing(p)), amp=rage_w,
                          torso_deg=3.0, arm_deg=3.4, head_deg=1.8, root_shift=3.5, seed=2)
        fr.anchor_stance_feet(p)
        fr.look(p, foe + UPV * 0.05, 0.88 * engage)
        fr.nod(p, -4.0 * calm_w + 13.0 * snap_c)
        return fr.soften_limbs(p)

    poses = [pose(f) for f in range(20)]
    poses = fr.polish(poses, overlap_scale=0.35, spring=0.05, skip_overlap=(L_UPPER, L_FORE, L_HAND), limb_speed=33.5)
    for p in poses:
        fr.anchor_stance_feet(p)
        fr.soften_limbs(p)
    fr.closeup_end["outrage"] = poses[-1].copy()
    return acted_clip(lambda f: poses[int(f)], 20, weapon=STASH, about="our waterpik: deadpan setup into apoplectic jab")


def waterpik_clip(fr: Frank) -> K.Clip:
    ff7, fw = fr.rig.ff7("DYNAMITE", 0)
    n = len(ff7)
    cam = K.unit(np.array([1.0, -0.15, 0.35]))                   # FF7's close camera: his front, a little to his left

    def pose(f: int) -> K.Pose:
        p = ff7[f].copy()
        F = fr.facing(p)
        L = left_of(F)
        cam_f = flat(cam)
        cam_l = left_of(cam_f)

        # 16-43: PROUD DEADPAN DENTAL-APPLIANCE DEMONSTRATION (serene infomercial pride before disaster!)
        b = D.window(f, 16.0, 44.0, fade_in=4.0, fade_out=2.2)
        if b > 1e-4:
            q = p.copy()
            proud_b = D.breath_wave(f, period=20.0) * b
            present_nod = D.window(f, 24.0, 31.0, 2.5, 2.5) + 0.8 * D.window(f, 32.0, 39.0, 2.5, 2.5)
            peek = D.window(f, 39.5, 44.5, fade_in=2.2, fade_out=1.2)
            # Dignified upright homeowner posture, gently tilting the appliance to show it off, then peeking closely at the nozzle
            q.root = q.root + UPV * (14.0 * b + 6.0 * proud_b) + cam_f * (16.0 * b + 24.0 * peek)
            q.turn(WAIST, np.cross(UPV, cam_f), (-6.0 * b + 16.0 * peek))
            q.turn(CHEST, np.cross(UPV, cam_f), (-4.0 * b + 8.0 * peek))
            sh = q.joint(R_UPPER)
            ff7_rel = ff7[f].joint(R_HAND) - ff7[f].joint(R_UPPER)
            base_off = K.unit(ff7_rel) * min(float(np.linalg.norm(ff7_rel)), fr.arm * 0.84)
            wrist = sh + base_off + UPV * (32.0 * b + 14.0 * present_nod - 18.0 * peek) + cam_f * (28.0 * b - 12.0 * peek)
            hand_dir = K.unit(ff7[f].direction(R_HAND) + UPV * (0.22 * b))
            fr.hand(q, -1, wrist, hand_dir, pole=DOWNV * 0.8 - cam_l * 0.55, ref_pose=ff7[f])
            fr.replant(q, ff7[f], floor_tol=62.0)
            fr.look(q, cam + UPV * 0.04, 0.85 * b)
            fr.nod(q, (-6.0 * b + 7.0 * present_nod + 14.0 * peek))
            p = q

        # 44-67: ABRUPT OUT-OF-CONTROL FIRE-HOSE BLAST!! Violent self-endangering recoil_knockback & 15 Hz rage_tremor!
        blast = D.window(f, 44.0, 67.0, fade_in=1.5, fade_out=4.5)
        if blast > 1e-4:
            q = p.copy()
            Fq = fr.facing(q)
            Lq = left_of(Fq)
            # First massive fire-hose blast at f=44.5 rips Frank violently backward off-balance!
            D.recoil_knockback(q, f, 44.3, 21.0, cam_f, cam_l,
                               back_deg=32.0, twist_deg=22.0, arm_flail=34.0, drop=46.0, root_back=54.0)
            # Second rogue pressure surge at f=53.5 whips him violently the opposite way!
            D.recoil_knockback(q, f, 53.5, 13.0, cam_f, -cam_l,
                               back_deg=20.0, twist_deg=24.0, arm_flail=28.0, drop=24.0, root_back=24.0)
            # Full-body 15 Hz fire-hose electrocution/rage shudder ripping through his entire torso & arms!
            D.rage_tremor(q, f, Fq, Lq, amp=blast, torso_deg=11.0, arm_deg=14.0, head_deg=2.6, root_shift=9.0, seed=5)
            # Keep the rogue Waterpik arm thrashing out in front of him while he fights for his life!
            sh = q.joint(R_UPPER)
            ff7_rel = ff7[f].joint(R_HAND) - ff7[f].joint(R_UPPER)
            base_off = K.unit(ff7_rel) * min(float(np.linalg.norm(ff7_rel)), fr.arm * 0.86)
            hose_whip = math.sin((f - 45.0) * 1.9) * 48.0 * blast
            wrist = sh + base_off + cam_f * (64.0 * blast) + UPV * (32.0 * blast + hose_whip) + cam_l * (hose_whip * 0.6)
            fr.hand(q, -1, wrist, K.unit(ff7[f].direction(R_HAND) + UPV * (0.4 * math.sin(f * 2.1))),
                    pole=DOWNV * 0.8 - cam_l * 0.5, ref_pose=ff7[f])
            fr.replant(q, ff7[f], floor_tol=62.0)
            fr.nod(q, -32.0 * blast)
            p = q

        # 66-76: Blistering punch_impact_pulse furious chuck at the enemies!
        chuck = D.punch_impact_pulse(f, 70.5, antic_frames=3.5, snap_frames=2.0, settle_frames=5.5, antic=-0.38, over=1.28)
        if abs(chuck) > 1e-4:
            p.turn(WAIST, UPV, 20.0 * chuck)
            p.turn(CHEST, np.cross(UPV, F), 14.0 * chuck)
            fr.replant(p, ff7[f], floor_tol=58.0)

        return fr.soften_limbs(p)

    poses = [pose(f) for f in range(n)]
    end = fr.closeup_end.get("outrage")
    if end is not None:          # T394 motion pass: out of the close-up's jab, not a jump to FF7's first frame
        for f in range(6):
            q = end.copy()
            q.root = poses[f].root
            poses[f] = fr.soften_limbs(K.blend(q, poses[f], ramp(f, 0, 5)))
    poses = D.guard_poses(poses, limb_speed=0, ref_pose=fr.stance)
    return acted_clip(lambda f: poses[int(f)], n, weapon=STASH,
                      about="our waterpik: deadpan demo -> violent fire-hose knockback & rage tremor -> hurled")


def waterpik() -> dict:
    """The thrown stick as the family's Waterpik, in the stick's own frame (it ran 324 long, the hand at its lower
    third, the fuse at the top): a white countertop base with a blue power button, the water tank on it (pale
    blue), its white lid; the wand stood in its holder on the side, white, a blue tip at the top (where the fuse
    was: FF7's sparks come out of it), the grey hose coiled from the base to the wand. Built in the figure's frame
    (y up), turned into the effect's (y down), within the stick's 2,224 bytes."""
    import cameo_kit as ck
    WHITE, SHADE, TANK, BLUE, GREY = (236, 236, 228), (196, 198, 194), (150, 205, 240), (40, 110, 220), (176, 180, 184)
    parts = [
        ck.box((-62, -100, -46), (62, -24, 46), WHITE, lit=(.5, .35)),           # the base: the hand holds it
        ck.box((-18, -78, 46), (18, -50, 54), BLUE, lit=(.3, .3)),               # the power button, at the front
        ck.box((-56, -24, -42), (56, 150, 42), TANK, lit=(.5, .35)),             # the water tank
        ck.box((-60, 150, -45), (60, 168, 45), WHITE, lit=(.6, .3)),             # its lid
        ck.tube([(84, -70, 0), (84, 150, 0)], [15, 13], SHADE, sides=5),          # the wand, in its holder
        ck.tube([(84, 150, 0), (86, 222, 0)], [6, 3], BLUE, sides=4),             # the jet tip (the fuse's place)
        ck.tube([(40, -96, 30), (86, -122, 34), (108, -96, 18), (84, -70, 0)], [6, 6, 6, 6], GREY, sides=4,
                caps=False),                                                       # the hose
    ]
    soup = ck.Soup.join(parts).turned(ck.FLIP)
    stick = next(m for o, n, m in K.effect_meshes("DYNAMITE") if o == STICK)
    return K.mesh_json(soup, stick, note="OUR WATERPIK!: the family's Waterpik for the dynamite stick")


def water_drops(path: Path) -> Path:
    """The blast's three flying rocks (DYNAMITE.BIN's sheet, the 32 x 36, 28 x 35 and 25 x 26 at (0, 4), (35, 5),
    (68, 3)) as water drops: a teardrop each, the point up, a bright highlight on the upper left. In that palette
    row index 1 is the brightest and 15 the darkest (the recolour in mod/limits/frank.toml turns the row blue-white).
    Indices only (an indexed PNG, 0 = not drawn): drawn here, nothing of FF7's picture."""
    from PIL import Image
    w, h = 93, 40
    idx = np.zeros((h, w), np.uint8)
    for x0, y0, bw, bh in ((0, 4, 32, 36), (35, 5, 28, 35), (68, 3, 25, 26)):
        yy, xx = np.mgrid[0:bh, 0:bw]
        u = (xx - bw / 2 + 0.5) / (bw / 2 - 1)
        v = (yy - bh / 2 + 0.5) / (bh / 2 - 1)               # -1 top, 1 bottom
        r = np.clip((v + 1) / 2, 0, 1) ** 0.6 * 0.95 + 0.05   # the drop's half-width down its length: a point on top
        inside = (np.abs(u) < r) & (v > -1) & (v < 1)
        lower = v > 0.25
        round_ = (u ** 2 + ((v - 0.25) / 0.75) ** 2) < 1.0
        inside &= ~lower | round_
        shade = 0.5 + 0.5 * (-u * 0.55 - v * 0.45)            # lit from the top left
        body = np.clip(np.rint(10 - 6 * shade), 3, 12)
        edge = inside & ~np.roll(inside, 1, 1) | inside & ~np.roll(inside, -1, 1) | inside & ~np.roll(inside, 1, 0)
        c = np.where(edge, 13, body)
        hi = ((u + 0.35) ** 2 / 0.05 + (v - 0.2) ** 2 / 0.12) < 1.0
        c = np.where(hi & inside, 1, c)
        c = np.where(inside, c, 0).astype(np.uint8)
        sub = idx[y0:y0 + bh, x0:x0 + bw]
        idx[y0:y0 + bh, x0:x0 + bw] = np.where(c > 0, c, sub)
    im = Image.fromarray(idx, "P")
    im.putpalette([v for i in range(16) for v in (230 - 14 * i, 245 - 13 * i, 255 - 10 * i)] + [0] * 3 * 240)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


# -- Stop Short! (3-2, Big Brawl: RANTO) ----------------------------------------------------------------------
#
# The parent's arm at a sudden stop. Cid's lunging flurry stays: FF7's root path (the lunges, the leaps among the
# enemies) and its clock (the eight hits); on each hit Frank, sat in an invisible driver's seat, stomps the brake
# with his right foot and flings his right arm straight out across the foe's chest, palm flat, his body thrown
# forward against it; between hits he drives (the right hand on the invisible wheel, the left on the pole, stood up
# like a gear stick). The close-up (model slot 43) is the seatbelt: the right hand over his left shoulder, the belt
# pulled across his chest, clicked in at his right hip. RANTO's dust clouds are tyre smoke (the sheet greyed,
# mod/limits/frank.toml).
#
# FF7's clips: entry 0 (16 frames, the close camera, low): Cid twirls the spear: Frank shifts the pole like a gear
# stick, grips the wheel and floors it; entry 1 (13, the dash to them): he drives in; entries 2 (38) and 3 (16):
# the flurry, the camera wide and high; the hits by the sound, at entry 2's frames 4, 7, 13, 18, 24, 29 and 35 and
# entry 3's 2; entry 4 (9): the way back (FF7's).

HITS = [(2, 4), (2, 7), (2, 13), (2, 18), (2, 24), (2, 29), (2, 35), (3, 2)]
SEAT = 95                     # driver's seat hip drop above road clearance (feet stay on invisible pedals!)


def driving(fr: Frank, base: K.Pose, F, lean: float = 0.0, gas: float = 0.0, shift: float = 0.0,
            brake: float = 0.0, brake_antic: float = 0.0, arm: float = 0.0, steer: float = 0.0,
            look_right: float = 0.0, seat: float = 1.0, road_bump: float = 0.0) -> K.Pose:
    """Frank in the invisible driver's seat at `base`'s root (FF7's path), facing `F`: knees bent ~90 deg with
    boots poised cleanly on invisible gas/brake pedals above the road (zero floor drag, zero locked limbs).
    `brake_antic` lifts the right foot & coils back before `brake` stomps the pedal with a screeching-halt hip
    drop; `arm` swings his right arm in a sweeping horizontal Stop Short arc across the passenger's chest!"""
    p = fr.stance.copy()
    # Smoothly cap seated hip drop near ground so pedals always have realistic road clearance
    drop = min(SEAT, max(0.0, -340.0 - float(base.root[1]))) if base.root[1] > -460.0 else SEAT
    nose_dive = 26.0 * brake - 14.0 * brake_antic + road_bump
    p.root = base.root + DOWNV * (drop * seat + nose_dive * seat)
    F = flat(F)
    L = left_of(F)
    R = -L
    jolt = 28.0 * brake - 10.0 * brake_antic
    fr.torso(p, yawed(F, -9.0 * arm + 6.0 * steer),
             bow=lean + jolt - 5.0 * seat,
             side=-8.0 * arm + 4.0 * steer,
             chest_bow=7.0 * brake - 4.0 * brake_antic)
    # Legs: seated cleanly with knees bent ~90 deg, boots poised on invisible pedals above road (y < -65!)
    # During seat-in (seat < 1), lift feet smoothly UP onto the pedals instead of dragging along the floor!
    lift_in = math.sin(math.pi * max(0.0, min(1.0, seat))) * 55.0
    root = p.root
    # Left foot: resting on invisible clutch/dead-pedal
    l_ank_stand = root + F * 35.0 + DOWNV * 345.0 + L * 92.0
    l_ank_seat = root + F * 225.0 + DOWNV * 165.0 + L * 88.0 + UPV * (10.0 + 0.4 * lift_in)
    l_ank = lerp(l_ank_stand, l_ank_seat, seat) + UPV * lift_in
    l_toe = K.unit(lerp(F * 0.95 + DOWNV * 0.25, F * 0.65 + UPV * 0.72, seat))
    fr.leg(p, 1, l_ank, F * 0.9 + L * 0.25 + UPV * 0.2, l_toe, max_frac=0.95)
    # Right foot: lifts up/back on brake anticipation, then STOMPS forward-down onto brake/gas pedal!
    stamp = max(gas, brake)
    r_ank_stand = root + F * 35.0 + DOWNV * 345.0 + R * 92.0
    r_ank_seat = (root + F * (215.0 + 82.0 * stamp - 35.0 * brake_antic)
                  + DOWNV * (162.0 + 18.0 * stamp - 48.0 * brake_antic) + R * 88.0)
    r_ank = lerp(r_ank_stand, r_ank_seat, seat) + UPV * lift_in
    r_toe = K.unit(lerp(F * 0.95 + DOWNV * 0.25,
                        F * (0.68 + 0.26 * stamp - 0.12 * brake_antic) + UPV * (0.70 - 0.58 * stamp + 0.16 * brake_antic),
                        seat))
    fr.leg(p, -1, r_ank, F * 0.9 + R * 0.25 + UPV * (0.25 + 0.25 * brake_antic), r_toe, max_frac=0.95)
    # Left hand: gripping the Festivus pole as a floor gear stick (well inside 264-unit arm reach!)
    lsh = p.joint(L_UPPER)
    lw = lsh + F * (128.0 - 78.0 * shift) + L * (46.0 + 14.0 * steer) + DOWNV * (112.0 + 18.0 * shift)
    fr.hand(p, 1, lw, K.unit(F * 0.55 + DOWNV * 0.25 + L * 0.2), pole=L * 0.8 + DOWNV * 0.5 - F * 0.25)
    # Right hand: gripping the invisible steering wheel -> sweeping horizontal Stop Short arc across chest!
    rsh = p.joint(R_UPPER)
    on_wheel = rsh + F * (168.0 - 18.0 * brake_antic) + R * (12.0 - 24.0 * brake_antic + 22.0 * steer) + DOWNV * (18.0 - 16.0 * steer)
    # Wide sweeping arc across the passenger's chest (radius ~225 < 252 so elbow stays naturally alive!)
    stop_arm = rsh + R * 218.0 + F * 66.0 + UPV * 14.0
    if arm > 1e-4:
        # Radial swing_arc pushes the hand forward-out in an unmistakable sweeping karate-chop barrier!
        rw = D.swing_arc(rsh, on_wheel - rsh, stop_arm - rsh, min(arm, 1.0), out_boost=0.12, lift=22.0)
        if arm > 1.0:
            rw = rw + R * (16.0 * (arm - 1.0)) + UPV * (10.0 * (arm - 1.0))
    else:
        rw = on_wheel
    r_dir = K.unit(lerp(F * 0.65 + R * 0.45 + UPV * 0.15, R * 0.92 + F * 0.25 + UPV * 0.1, min(arm, 1.0)))
    r_pole = K.unit(lerp(DOWNV * 0.75 + R * 0.55 - F * 0.15, -F * 0.55 + DOWNV * 0.65 + R * 0.35, min(arm, 1.0)))
    fr.hand(p, -1, rw, r_dir, pole=r_pole)
    p.turn(R_COLLAR, np.cross(UPV, F), -9.0 * min(arm, 1.0) - 5.0 * brake)
    fr.look(p, K.unit(F + R * 1.45 * look_right + DOWNV * 0.05))
    fr.nod(p, 13.0 * brake - 7.0 * brake_antic)
    return p


def driving_pole(fr: Frank, F_of):
    """The pole in his left hand, stood up beside him like a gear stick: its long end up and a little forward."""
    def at(pose: K.Pose, f: float) -> np.ndarray:
        F = flat(F_of(f))
        palm = pose.joint(L_HAND) + pose.direction(L_HAND) * 35
        up = K.unit(UPV + F * 0.18)
        return K.pointing(-up, palm + up * 60, x_hint=F)          # the pole's long end is its -z
    return at


def seatbelt_closeup(fr: Frank) -> K.Clip:
    """Slot 43 (20 frames): Frank reaches up over his left shoulder with a contrapposto torso twist, pulls the
    seatbelt smoothly down across his chest along a curved arc, snaps it into the buckle at his right hip with
    a crisp hip-bounce CLICK, then grips the invisible steering wheel ready to floor it."""
    st = fr.stance
    F = fr.front0
    L, R = left_of(F), -left_of(F)

    def pose(f: int) -> K.Pose:
        p = st.copy()
        # Phases: reach (0..5), grab & pull across chest (5..12), click into buckle (12..15), pop onto wheel (15..19)
        engage = D.ramp(f, 0.0, 3.5, D.ease_out)
        pull = D.ramp(f, 5.5, 13.0, D.ease_in_out)
        click = D.antic_pulse(f, 11.5, 12.8, 14.2, 16.5, antic=-0.18, over=1.15)
        to_wheel = D.ramp(f, 15.0, 18.8, D.ease_out_back)
        rev = math.sin((f - 16.0) * 1.9) * D.ramp(f, 16.0, 18.5)
        # Whole-body hip settle & tactile bounce on the buckle click!
        hip_drop = 22.0 * engage + 24.0 * max(0.0, click) - 10.0 * D.window(f, 2.0, 7.0, 2.0, 2.0) + 5.0 * rev
        sway = -14.0 * D.window(f, 1.5, 8.0, 2.5, 2.5) + 16.0 * D.window(f, 10.0, 16.5, 2.5, 2.5)
        p.root = st.root + DOWNV * hip_drop + L * sway + F * (12.0 * min(to_wheel, 1.0))
        # Torso turns right to grab shoulder belt, twists left as he pulls across & clicks, then squares to wheel
        yaw = 14.0 * D.window(f, 1.0, 8.5, 2.5, 3.0) - 12.0 * D.window(f, 9.5, 16.0, 2.5, 2.5) - 4.0 * min(to_wheel, 1.0)
        bow = -5.0 * D.window(f, 1.5, 7.0, 2.0, 2.0) + 10.0 * max(0.0, click) + 7.0 * min(to_wheel, 1.0)
        side = 6.0 * D.window(f, 1.5, 7.5, 2.0, 2.5) - 8.0 * max(0.0, click)
        fr.torso(p, yawed(F, yaw), bow=bow, side=side)
        # Shoulder-relative targets (always well inside CID's 264-unit arm reach -> zero elbow locks!)
        rsh = p.joint(R_UPPER)
        reach_pt = rsh + L * 175.0 + UPV * 115.0 + F * 55.0
        hip_pt = rsh + R * 55.0 + DOWNV * 175.0 + F * 75.0
        click_pt = hip_pt + DOWNV * 24.0
        wheel_pt = rsh + F * 175.0 + UPV * 18.0 + R * 28.0 + UPV * (6.0 * rev)
        if f <= 5:
            t = D.ramp(f, 0.0, 5.0, D.ease_out)
            w = D.arc_lerp(st.joint(R_HAND), reach_pt, t, F * 65.0 + R * 45.0)
            d = K.unit(lerp(st.direction(R_HAND), UPV * 0.65 + L * 0.55 - F * 0.25, t))
            pole = R * 0.75 + DOWNV * 0.55 + F * 0.35
        elif f <= 14:
            # Sweep belt across chest along an outward curved arc (never clips torso!)
            w = D.arc_lerp(reach_pt, hip_pt, pull, F * 115.0 + R * 35.0) + DOWNV * (24.0 * max(0.0, click))
            d = K.unit(lerp(UPV * 0.5 + L * 0.5, DOWNV * 0.85 + F * 0.3, pull))
            pole = R * 0.85 + DOWNV * 0.5 + F * 0.25
        else:
            t = min(max(to_wheel, 0.0), 1.08)
            w = D.arc_lerp(click_pt, wheel_pt, min(t, 1.0), R * 55.0 + F * 45.0) + UPV * (8.0 * max(0.0, t - 1.0))
            d = K.unit(lerp(DOWNV * 0.85 + F * 0.3, F * 0.7 + R * 0.35 + UPV * 0.2, min(t, 1.0)))
            pole = R * 0.75 + DOWNV * 0.65
        fr.hand(p, -1, w, d, pole=pole)
        fr.anchor_stance_feet(p)
        look_w = K.unit(w - p.joint(HEAD)) * 0.55 + F * 0.45
        fr.look(p, look_w, 0.7 * engage)
        fr.nod(p, 9.0 * max(0.0, click))
        return p

    poses = [pose(f) for f in range(20)]
    poses = fr.polish(poses, overlap_scale=0.55, spring=0.06, skip_overlap=(L_UPPER, L_FORE, L_HAND), limb_speed=33.5)
    fr.closeup_end["seatbelt"] = poses[-1].copy()
    return acted_clip(lambda f: poses[int(f)], 20, weapon=STASH, about="stop short: the seatbelt")


def stop_short(fr: Frank) -> dict[int, K.Clip]:
    clips = {}
    ff7 = {e: fr.rig.ff7("RANTO", e) for e in range(5)}
    flat_hits = [(h if e2 == 2 else 38 + h) for e2, h in HITS]
    # which way he faces at each hit: square to the party and the camera, a little to one side then the other
    yaws = [18, -22, 10, -16, 24, -10, 16, 0]

    def facing(e: int, f: float) -> np.ndarray:
        """His facing over entries 2-3: held through each hit, turned smoothly between them."""
        t = (f if e == 2 else 38 + f)
        if t <= flat_hits[0]:
            return yawed(TOWARDS, yaws[0])
        for (a, ya), (b, yb) in zip(zip(flat_hits, yaws), zip(flat_hits[1:], yaws[1:])):
            if t <= b:
                return yawed(TOWARDS, ya + (yb - ya) * D.ramp(t, a + 1.5, b - 1.2, D.smootherstep))
        return yawed(TOWARDS, yaws[-1])

    def brake_curve(e: int, f: float) -> tuple[float, float]:
        """Blistering Tex-Avery punch_impact_pulse brake-check stomps seamless across c2+c3."""
        t = (f if e == 2 else 38 + f)
        stomp, antic = 0.0, 0.0
        for h in flat_hits:
            p_val = D.punch_impact_pulse(t, h, antic_frames=2.2, snap_frames=1.5, settle_frames=3.8,
                                         antic=-0.42, over=1.32)
            if p_val < 0.0:
                antic = max(antic, -p_val / 0.42)
            else:
                stomp = max(stomp, p_val)
        return stomp, antic

    def arm_out(e: int, f: float) -> float:
        """Flung out in a violent Stop Short whip across the chest on every single brake-check!"""
        t = (f if e == 2 else 38 + f)
        out = 0.0
        for idx, h in enumerate(flat_hits):
            later = flat_hits[idx + 1] if idx + 1 < len(flat_hits) else None
            hold = 6.5 if idx == len(flat_hits) - 1 else max(2.0, min(4.6, (later - h) - 2.0))
            v = D.deadpan_whip(t, h - 2.0, h + 0.1, h + 2.4, hold_amp=0.04, over=1.28, end=1.0)
            fade = 1.0 - D.ramp(t, h + hold, h + hold + 1.8, D.smootherstep)
            out = max(out, v * fade)
        return out

    # entry 0 (16f): casual relaxed driving settle — leaning back on the seat, cruising easily before the chaos!
    p0, w0 = ff7[0]
    F0 = yawed(fr.front0, -20)

    def e0(f: int) -> K.Pose:
        sit = D.ramp(f, 0.5, 8.0, D.smootherstep)
        shift = D.antic_pulse(f, 4.0, 5.8, 8.5, 12.2, antic=-0.18, over=1.08)
        gas_antic = D.window(f, 9.0, 12.2, fade_in=1.5, fade_out=1.5)
        gas = D.ramp(f, 11.2, 15.0, D.ease_out)
        # Casual cruising lean-back groove before flooring it
        lean = -4.0 * sit + 14.0 * D.ramp(f, 9.5, 14.8, D.smootherstep)
        steer = 0.45 * math.sin(f * 0.48) * sit
        return driving(fr, p0[f], F0, lean=lean, gas=gas, shift=shift,
                       brake_antic=gas_antic * 0.65, steer=steer, seat=sit)

    poses0 = [e0(f) for f in range(len(p0))]
    end = fr.closeup_end.get("seatbelt")
    if end is not None:
        for f in range(5):
            q = end.copy()
            q.root = poses0[f].root
            poses0[f] = K.blend(q, poses0[f], D.ramp(f, 0.0, 4.0, D.smootherstep))
    poses0 = fr.polish(poses0, overlap_scale=0.35, spring=0.04, skip_overlap=(L_UPPER, L_FORE, L_HAND), limb_speed=33.5)
    clips[0] = acted_clip(lambda f: poses0[int(f)], len(p0),
                          weapon=STASH,
                          about="stop short: casual driving posture, gear shift, gas")

    # entry 1 (13f): casual confident one-handed cruising drift turning smoothly 173 deg toward the party!
    p1, _ = ff7[1]
    F1_end = yawed(TOWARDS, yaws[0])
    turn_deg = math.degrees(math.atan2(-float(np.cross(F0, F1_end)[1]), float(np.dot(F0, F1_end))))
    F1 = lambda f: yawed(F0, turn_deg * D.ramp(f, 1.5, 11.5, D.smootherstep))
    poses1 = []
    for f in range(len(p1)):
        steer = math.sin(f * 0.65) * 0.8 * (1.0 - D.ramp(f, 9.5, 12.0))
        road = math.sin(f * 1.4) * 14.0 * (1.0 - D.ramp(f, 9.5, 12.0))
        gas_hold = 1.0 - D.ramp(f, 0.0, 10.0)
        b_antic = D.ramp(f, 10.0, 12.0) * 0.25
        lean1 = 10.0 + 4.0 * math.sin(f * 0.5) * (1.0 - D.ramp(f, 9.0, 12.0))
        poses1.append(driving(fr, p1[f], F1(f), lean=lean1,
                              gas=gas_hold, brake_antic=b_antic, steer=steer, road_bump=road))
    poses1 = fr.polish(poses1, overlap_scale=0.35, spring=0.04, skip_overlap=(L_UPPER, L_FORE, L_HAND), limb_speed=0.0)
    clips[1] = acted_clip(lambda f: poses1[int(f)], len(p1), weapon=STASH, about="stop short: casual cruising drift")

    # entries 2 and 3: 8 ABRUPT VIOLENT BRAKE-CHECK WHIPLASH SNAPS (punch_impact_pulse + recoil_knockback + rage_tremor!)
    for e in (2, 3):
        pe, fe = ff7[e]
        n = len(pe)
        poses = []
        for f in range(n):
            t_glob = f if e == 2 else 38 + f
            stomp, antic = brake_curve(e, f)
            a_out = arm_out(e, f)
            F_cur = facing(e, f)
            L_cur = left_of(F_cur)
            steer = math.sin(t_glob * 0.55) * (1.0 - min(a_out, 1.0)) * 0.65
            road = math.sin(t_glob * 1.1) * 10.0 * max(0.0, 1.0 - stomp)
            q = driving(fr, pe[f], F_cur, lean=11.0, brake=stomp, brake_antic=antic,
                        arm=a_out, steer=steer, look_right=0.80 * min(a_out, 1.0), road_bump=road)
            # Violent whiplash recoil_knockback & screeching-tire rage_tremor on EVERY single stop!
            if not (e == 3 and f > 8):
                for idx, h in enumerate(flat_hits):
                    sgn = 1.0 if (idx & 1) == 0 else -1.0
                    # Immediate seatback whiplash rebound right after the nose-dive brake stomp!
                    D.recoil_knockback(q, t_glob, h + 0.6, 4.2, F_cur, L_cur * sgn,
                                       back_deg=24.0, twist_deg=18.0, arm_flail=20.0, drop=0.0, root_back=0.0)
                screech = min(1.0, max(0.0, stomp))
                if screech > 0.15:
                    D.rage_tremor(q, t_glob, F_cur, L_cur, amp=screech * 0.85,
                                  torso_deg=8.5, arm_deg=10.5, head_deg=2.2, root_shift=0.0, seed=e * 7)
                q = fr.soften_limbs(q)
            if e == 3 and f > 8:
                # Smoothly step out of the invisible driver's seat back into FF7's return stance (zero floor skate!)
                k = D.ramp(f, 8.0, 13.5, D.smootherstep)
                q2 = fr.soften_limbs(pe[f].copy())
                q = K.blend(q, q2, k)
                if 9 <= f <= 12:
                    lift = math.sin(math.pi * (f - 8.0) / 5.0) * 58.0
                    for thigh, shin in ((L_THIGH, L_SHIN), (R_THIGH, R_SHIN)):
                        ank_t = q.tip(shin) + UPV * lift
                        D.safe_reach(q, thigh, ank_t, fr.facing(q), ref_pose=q2, max_frac=0.95, reset_from_ref=False)
                q = fr.soften_limbs(q)
            poses.append(q)
        poses = fr.polish(poses, overlap_scale=0.25, spring=0.04, skip_overlap=(L_UPPER, L_FORE, L_HAND),
                          limb_speed=0 if e == 3 else 33.5)
        clips[e] = acted_clip((lambda ps: lambda f: ps[int(f)])(poses), n, weapon=STASH,
                              about=f"stop short: 8 violent brake-check whiplash snaps (entry {e})")
    return clips


# -- Serenity Now! (1-1, Boost Jump: BOOST) ---------------------------------------------------------------------
#
# The doctor's tape: calm zen breathing -> ABRUPT APOPLECTIC VOLCANIC SCREAM EXPLOSION (`deadpan_whip` +
# full-body 15 Hz `rage_tremor`!) shaking his fists skyward until he nearly blows a gasket, roaring into
# Boost Jump's lunge, and ending in a sudden eerie quiet breath!

SERENITY_N = 46      # close-up frames: calm zen breathing 0-18, ABRUPT deadpan_whip explosion 18-22, 15Hz rage tremor 22-46


def scream(fr: Frank, base: K.Pose, k: float, f: float, shake: float = 1.0,
           hip_drive: float = 0.0, anchor: bool = False,
           tremor_torso: float = 5.6, tremor_arm: float = 7.0, tremor_root: float = 5.0) -> K.Pose:
    """`base` with the Serenity Now! apoplectic skyward eruption laid on by `k` (0-1): open heroic silhouette,
    both fists thrust high & wide clear of his torso, chest burst open, full-body 15 Hz `rage_tremor`!"""
    p = base.copy()
    F = fr.facing(base)
    L = left_of(F)
    heave = D.breath_wave(f, period=11.0) * k
    # Hip launches proudly tall on eruption with intense rage breathing heave
    p.root = p.root + UPV * (hip_drive * k + 12.0 * heave * shake)
    fr.torso(p, F, bow=-16.0 * k - 3.5 * heave, side=0.0, chest_bow=-9.0 * k)
    for b, sgn in ((L_COLLAR, 1.0), (R_COLLAR, -1.0)):
        p.turn(b, np.cross(UPV, F), -14.0 * k)
        p.turn(b, F, sgn * 6.0 * k)
    # Clean, bold open silhouette computed relative to EACH SHOULDER (never clipped across the chest!)
    for side, out, hb, up_b in ((1, L, L_HAND, L_UPPER), (-1, -L, R_HAND, R_UPPER)):
        sh = p.joint(up_b)
        up_h = 148.0 if side > 0 else 182.0
        out_w = 152.0 if side > 0 else 164.0
        fwd_w = 88.0 if side > 0 else 92.0
        target = sh + out * out_w + UPV * (up_h + 18.0 * heave) + F * fwd_w
        d = K.unit(UPV * 0.88 + out * 0.35 + F * 0.22)
        mine = base.joint(hb)
        w = D.arc_lerp(mine, target, min(k, 1.0), out * 55.0 + UPV * 38.0)
        fr.hand(p, side, w, K.unit(lerp(base.direction(hb), d, min(k, 1.0))),
                pole=out * 0.72 + DOWNV * 0.52 - F * 0.35, ref_pose=base)
    # Full-body 15 Hz gasket-blowing cartoon rage tremor!
    if shake * k > 1e-4:
        D.rage_tremor(p, f, F, L, amp=shake * min(k, 1.0),
                      torso_deg=tremor_torso, arm_deg=tremor_arm, head_deg=2.2,
                      root_shift=tremor_root, seed=1)
    if anchor:
        fr.anchor_stance_feet(p)
    fr.nod(p, -36.0 * min(k, 1.0))
    return fr.soften_limbs(p)


def scream_pole(fr: Frank, p: K.Pose) -> np.ndarray:
    """The Festivus pole gripped near its butt in the raised left fist, shaft thrust proudly up-and-out
    clear of Frank's forearm, shoulder, and head (zero clipping!)."""
    F = fr.facing(p)
    L = left_of(F)
    long_end = K.unit(UPV * 0.80 + F * 0.44 + L * 0.40)
    return K.pointing(-long_end, p.tip(L_HAND) + L * 24.0 + F * 20.0 + long_end * 355.0, x_hint=F)


def serenity_closeup(fr: Frank) -> K.Clip:
    st = fr.stance
    F = fr.front0
    L = left_of(F)
    R = -L

    def pose(f: int) -> K.Pose:
        p = st.copy()
        # Phase 1 (0..18): Eerie calm zen breathing — hand peacefully on heart, gentle meditative breath, ZERO shakes!
        zen_in = D.ramp(f, 0.0, 5.5, D.smoothstep)
        zen_breath = D.breath_wave(f, period=22.0) * zen_in
        # Phase 2 (16.5..24): ABRUPT APOPLECTIC VOLCANIC SCREAM EXPLOSION via deadpan_whip!
        erupt = D.deadpan_whip(f, 17.5, 22.5, 28.5, hold_amp=0.04, over=1.24, end=1.0)
        erupt_c = D.ramp(f, 16.5, 23.8, D.smootherstep)
        over_b = max(0.0, erupt - 1.0)

        if erupt_c < 0.999:
            # Serene meditative posture: gentle inhale lift, quiet palm resting on heart
            hip_y = 14.0 * zen_in - 18.0 * zen_breath
            p.root = st.root + DOWNV * hip_y
            fr.torso(p, F, bow=-6.0 * zen_breath + 3.0 * zen_in, side=0.0, chest_bow=-5.0 * zen_breath)
            p.turn(R_COLLAR, np.cross(UPV, F), -5.0 * zen_breath)
            p.turn(L_COLLAR, np.cross(UPV, F), -4.0 * zen_breath)
            if zen_in > 1e-4:
                sternum = fr.chest_center(p) + F * 112.0 + L * 22.0 + DOWNV * 18.0
                w = D.arc_lerp(st.joint(R_HAND), sternum, zen_in, R * 52.0 + F * 36.0) + UPV * (8.0 * zen_breath)
                d = K.unit(lerp(st.direction(R_HAND), L * 0.8 + F * 0.45 + UPV * 0.25, zen_in))
                fr.hand(p, -1, w, d, pole=R * 0.85 + DOWNV * 0.55 - F * 0.2)
            fr.anchor_stance_feet(p)
            fr.nod(p, -10.0 * zen_breath + 4.0 * zen_in)

        if erupt_c > 1e-4:
            shk = D.ramp(f, 21.0, 25.0) * (0.8 + 0.2 * D.ramp(f, 26.0, 36.0))
            s_pose = scream(fr, st, 1.0, f, shake=shk, hip_drive=32.0 + 22.0 * over_b,
                            anchor=True, tremor_torso=2.4, tremor_arm=2.7, tremor_root=2.6)
            if erupt_c >= 0.999:
                p = s_pose
            else:
                p = K.blend(p, s_pose, erupt_c)
                fr.anchor_stance_feet(p)
        return fr.soften_limbs(p)

    poses = [pose(f) for f in range(SERENITY_N)]
    poses = fr.polish(poses, overlap_scale=0.35, spring=0.05, limb_speed=33.5)
    for p in poses:
        fr.anchor_stance_feet(p)
        fr.soften_limbs(p)
    fr.closeup_end["serenity"] = poses[-1].copy()
    pole = fr.pole_in([st] * 2, [st.hand(L_HAND) @ fr.rig.grip(L_HAND)] * 2)
    wpn_track = fr.clear_pole_track(poses, lambda p, f: blend4(pole(p, 0), scream_pole(fr, p), D.ramp(f, 16.0, 24.0, D.smootherstep)))
    return acted_clip(lambda f: poses[int(f)], SERENITY_N,
                      weapon=wpn_track,
                      about="serenity now: eerie calm zen breath -> abrupt apoplectic 15Hz rage explosion")


def serenity_clip(fr: Frank) -> K.Clip:
    ff7, fw = fr.rig.ff7("BOOST", 0)
    n = len(ff7)
    end_m37 = fr.closeup_end.get("serenity")

    def pose(f: int) -> K.Pose:
        k = 1.0 - D.ramp(f, 13.5, 20.0, D.smootherstep)
        if k <= 1e-4:
            p = ff7[f].copy()
            # SUDDEN EERIE QUIET BREATH punchline right after landing (f=62..78): "...serenity now."
            quiet = D.window(f, 62.0, 78.0, fade_in=2.5, fade_out=3.5)
            if quiet > 1e-4:
                Fq = fr.facing(p)
                Lq = left_of(Fq)
                b = D.breath_wave(f, period=20.0)
                p.root = p.root + DOWNV * (14.0 * quiet - 14.0 * quiet * b)
                p.turn(WAIST, np.cross(UPV, Fq), -7.0 * quiet * b)
                p.turn(CHEST, np.cross(UPV, Fq), -6.0 * quiet * b)
                # Polite palm-on-heart quiet zen breath right after obliterating the enemy!
                sternum = fr.chest_center(p) + Fq * 112.0 + Lq * 20.0 + DOWNV * 16.0
                w = lerp(ff7[f].joint(R_HAND), sternum, quiet)
                fr.hand(p, -1, w, K.unit(Lq * 0.8 + Fq * 0.45 + UPV * 0.2),
                        pole=-Lq * 0.85 + DOWNV * 0.55 - Fq * 0.2, ref_pose=ff7[f])
                fr.nod(p, -10.0 * quiet * b)
                fr.replant(p, ff7[f], floor_tol=55.0)
            return fr.soften_limbs(p)
        # Full-strength 15 Hz gasket-blowing apoplectic scream carrying straight out of m37!
        roar = scream(fr, ff7[f], 1.0, f + SERENITY_N, shake=1.0, hip_drive=28.0, anchor=False,
                      tremor_torso=10.5, tremor_arm=13.0, tremor_root=8.5)
        if end_m37 is not None and f < 4:
            q0 = end_m37.copy()
            q0.root = roar.root
            roar = K.blend(q0, roar, D.ramp(f, 0.0, 3.0))
        p = K.blend(ff7[f], roar, k)
        fr.replant(p, ff7[f], floor_tol=60.0)
        return fr.soften_limbs(p)

    poses = [pose(f) for f in range(n)]
    poses = D.guard_poses(poses, limb_speed=0, ref_pose=fr.stance)
    ff7pole = fr.pole_in(ff7, fw)
    wpn_track = fr.clear_pole_track(poses, lambda p, f: blend4(scream_pole(fr, p), ff7pole(p, f), D.ramp(f, 13.5, 20.0)))
    return acted_clip(lambda f: poses[int(f)], n,
                      weapon=wpn_track,
                      about="serenity now: gasket-blowing 15Hz eruption -> savage lunge -> sudden eerie quiet breath")


def serenity(fr: Frank) -> Path:
    return K.write(OUT / "serenity-now.json", "cid", "1-1", "BOOST", clips={0: serenity_clip(fr)},
                   model={37: serenity_closeup(fr)}, intro=37,
                   about="Serenity Now!: calm zen breath -> abrupt apoplectic 15Hz volcanic scream -> lunge -> sudden eerie quiet breath")


# -- Feats of Strength (2-1, Hyper Jump: HYPER) ------------------------------------------------------------
#
# Festivus' feats of strength: solemn Greco-Roman wrestling crouch -> ABRUPT feral trembling flex snap ->
# rabid vibrating flying tackle-pin -> VIOLENT mat-slamming 3-count (`punch_impact_pulse` x 3 + `rage_tremor`)!

FEATS_SLAPS = (64, 70, 76)


def flex(fr: Frank, p: K.Pose, f: int, k: float) -> K.Pose:
    """Solemn low wrestling crouch (f=0..7) -> ABRUPT deadpan_whip feral double-biceps snap with 15 Hz rage_tremor!"""
    F = fr.facing(p)
    L = left_of(F)
    q = p.copy()
    # Phase 1 (0..7): Solemn, intense low wrestling crouch -> Phase 2 (7..16): EXPLOSIVE whip into trembling flex!
    snap = D.deadpan_whip(f, 6.8, 9.8, 15.0, hold_amp=0.05, over=1.24, end=1.0)
    snap_c = min(max(snap, 0.0), 1.0)
    crouch = 1.0 - snap_c
    # Second roaring muscle pulse right at f=14 before diving into launch
    pump2 = D.punch_impact_pulse(f, 14.0, antic_frames=2.5, snap_frames=1.5, settle_frames=3.8, antic=-0.22, over=1.22)
    # Deep solemn crouch (+50 hip drop) -> explosive pop tall (-26 hip rise)!
    q.root = q.root + DOWNV * (52.0 * crouch - (24.0 + 14.0 * max(0.0, pump2)) * snap_c)
    fr.torso(q, F,
             bow=18.0 * crouch - (14.0 + 6.0 * max(0.0, pump2)) * snap_c,
             side=0.0,
             chest_bow=6.0 * crouch - (9.0 + 4.0 * max(0.0, pump2)) * snap_c)
    for cb, sgn in ((L_COLLAR, 1.0), (R_COLLAR, -1.0)):
        q.turn(cb, np.cross(UPV, F), -14.0 * snap_c)
        q.turn(cb, F, sgn * 6.0 * snap_c)
    for side, out, up_b in ((1, L, L_UPPER), (-1, -L, R_UPPER)):
        sh = q.joint(up_b)
        ready_w = sh + out * 115.0 + DOWNV * 115.0 + F * 115.0
        flex_w = sh + out * (142.0 - 14.0 * max(0.0, pump2)) + UPV * (152.0 + 24.0 * max(0.0, pump2)) + F * 55.0
        wrist = D.arc_lerp(ready_w, flex_w, snap_c, out * 45.0 + F * 25.0)
        h_dir = K.unit(lerp(F * 0.7 + DOWNV * 0.5, UPV * 0.82 - out * 0.45 + F * 0.2, snap_c))
        fr.hand(q, side, wrist, h_dir, pole=out * 0.85 + DOWNV * 0.45 + F * 0.15, max_frac=0.92, ref_pose=p)
    # 15 Hz feral isometric rage tremor during the flex!
    if snap_c > 0.2:
        D.rage_tremor(q, f, F, L, amp=snap_c * 0.9, torso_deg=9.0, arm_deg=11.5, head_deg=2.2, root_shift=6.5, seed=3)
    fr.nod(q, 14.0 * crouch - 16.0 * snap_c)
    out_p = K.blend(p, q, k)
    fr.replant(out_p, p, floor_tol=58.0)
    return fr.soften_limbs(out_p)


def lying(fr: Frank, p: K.Pose, k: float, f: float = 0.0, slap_lift: float | None = None,
          slap_impact: float = 0.0, air_wave: float = 0.0, rage_amp: float = 0.0) -> K.Pose:
    """`p` laid face down along his facing by `k` (feral vibrating flying tackle-pin, then violent 3-count!),
    with big shoulder-rolled right-arm mat slams (`punch_impact_pulse`) and full-body 15 Hz `rage_tremor`."""
    q = p.copy()
    q.local[0] = fr.stance.local[0].copy()
    F = flat([0.0, 0.0, -1.0])                    # head towards the foes
    L = left_of(F)
    R = -L
    # Huge shoulder roll up on windup -> violent flat torso slam on impact!
    roll_deg = (18.0 * (slap_lift or 0.0) - 12.0 * slap_impact) * k
    arch_deg = (-16.0 * air_wave - 9.0 * slap_impact) * k
    fr.torso(q, F, bow=arch_deg, side=roll_deg, chest_bow=-7.0 * air_wave * k - 5.0 * slap_impact * k)
    # Legs: feral wrestling kick on every booming mat slap (soft bend -> ZERO locks!)
    kick = 42.0 * slap_impact + 26.0 * math.sin(f * 0.65) * air_wave
    for side, out, th_b in ((1, L, L_THIGH), (-1, R, R_THIGH)):
        hip = q.joint(th_b)
        bend_f = 55.0 + kick * (1.0 if side < 0 else -0.7)
        ank = hip + DOWNV * 370.0 + out * 92.0 - F * bend_f
        fr.leg(q, side, ank, F * 0.9 + out * 0.25, F * 0.5 + DOWNV * 0.85, max_frac=0.94)
    pitch = (83.0 if air_wave > 0.1 else 89.0) + 3.5 * slap_impact
    q.spin(0, K.axis_angle(L, pitch * k))
    for side, out, up_b in ((1, L, L_UPPER), (-1, R, R_UPPER)):
        sh = q.joint(up_b)
        if side < 0 and slap_lift is not None:
            # Blistering shoulder-rolled arc HIGH over back -> WHAM onto the mat past 1.0!
            mat_pt = sh + R * 155.0 + F * 95.0 + DOWNV * (142.0 + 28.0 * slap_impact)
            high_pt = sh + R * 130.0 + F * 58.0 + UPV * 185.0
            t_s = float(np.clip(slap_lift, 0.0, 1.15))
            wrist = D.swing_arc(sh, mat_pt - sh, high_pt - sh, min(t_s, 1.0), out_boost=0.16)
            if t_s > 1.0:
                wrist = wrist + UPV * (26.0 * (t_s - 1.0))
            hand_dir = K.unit(lerp(F * 0.6 + R * 0.4 + DOWNV * 0.45, UPV * 0.7 + R * 0.5 + F * 0.3, min(t_s, 1.0)))
            pole = K.unit(lerp(UPV * 0.65 + R * 0.6 - F * 0.3, R * 0.6 - F * 0.6 + DOWNV * 0.3, min(t_s, 1.0)))
            fr.hand(q, side, wrist, hand_dir, pole=pole, max_frac=0.93)
        else:
            flap = 44.0 * math.sin(f * 0.7 + (0.0 if side > 0 else 0.7)) * air_wave
            wrist = sh + out * 195.0 + F * 95.0 + DOWNV * (115.0 * k - flap)
            fr.hand(q, side, wrist, K.unit(DOWNV * 0.55 + out * 0.55 + F * 0.45),
                    pole=UPV * 0.65 - F * 0.4 + out * 0.4, max_frac=0.93)
    # Feral 15 Hz rage tremor in the dive & slamming through every mat count!
    if rage_amp > 1e-4:
        D.rage_tremor(q, f, F, L, amp=rage_amp * k, torso_deg=9.0, arm_deg=11.0, head_deg=2.2, root_shift=0.0, seed=4)
    fr.nod(q, -22.0 * k + 14.0 * slap_impact)
    return fr.soften_limbs(K.blend(p, q, k))


def feats_clip(fr: Frank) -> K.Clip:
    ff7, fw = fr.rig.ff7("HYPER", 0)
    n = len(ff7)

    def pose(f: int) -> K.Pose:
        p = ff7[f].copy()
        if f < 22:
            k = D.ramp(f, 0.0, 4.5, D.ease_out) * (1.0 - D.ramp(f, 16.5, 21.5, D.smootherstep))
            return fr.soften_limbs(flex(fr, p, f, k) if k > 1e-4 else p)
        if 29 <= f < 60:
            # Start feral belly-flop ONLY after takeoff (f=29, airborne!) so feet never drag on floor!
            k_air = D.ramp(f, 29.0, 35.0, D.smootherstep)
            brace = D.ramp(f, 56.0, 59.5)
            p.local[0] = K.slerp(p.local[0], fr.stance.local[0], D.ramp(f, 29.0, 34.0))
            return fr.soften_limbs(lying(fr, p, k_air * 0.96, f, air_wave=k_air * (1.0 - 0.5 * brace),
                                         rage_amp=0.80 * k_air))
        if 60 <= f < 86:
            q = p.copy()
            # Violent splashdown pancake bounce at f=60..63 + punch_impact_pulse x 3 mat slams!
            splash = D.spring_rebound(f - 60.0, freq=1.35, decay=0.28, duration=9.0)
            slap_imp, slap_lift = 0.0, 0.0
            for s in FEATS_SLAPS:
                pv = D.punch_impact_pulse(f, s, antic_frames=2.8, snap_frames=1.8, settle_frames=3.4,
                                          antic=-0.42, over=1.32)
                if pv < 0.0:
                    slap_lift = max(slap_lift, (-pv / 0.42) * 1.12)
                else:
                    slap_imp = max(slap_imp, pv)
            slap_lift = max(slap_lift, D.window(f, 77.2, 81.5, fade_in=1.8, fade_out=2.0) * 0.72)
            pin_y = -172.0 + 24.0 * splash + 18.0 * slap_imp
            q.root = np.array([ff7[60].root[0], pin_y, ff7[60].root[2]])
            k = 1.0 - D.ramp(f, 80.0, 86.0, D.smootherstep)
            rage_pin = min(1.0, 0.55 * abs(splash) + 0.85 * slap_imp)
            out = lying(fr, q, 1.0, f, slap_lift=slap_lift * D.ramp(f, 60.0, 61.5),
                        slap_impact=slap_imp, rage_amp=rage_pin)
            if k < 1.0:
                out = K.blend(p, out, k)
            return fr.soften_limbs(out)
        return fr.soften_limbs(p)

    poses = [pose(f) for f in range(n)]
    poses = D.guard_poses(poses, limb_speed=0, ref_pose=fr.stance)
    wpn_track = fr.clear_pole_track(poses, fr.pole_in(ff7, fw))
    return acted_clip(lambda f: poses[int(f)], n, weapon=wpn_track,
                      about="feats of strength: solemn crouch -> feral vibrating tackle-pin & violent 3-count")


# -- Insanity Later (3-1, Dragon Dive: DIVE): household junk ---------------------------------------------------
#
# DIVE.BIN's only mesh (0x8C64, 5,508 bytes: the purple-blue pillar that stands on each of the six hits) is a pile of
# the Costanzas' household junk he has hurled in a rage: a floor lamp, a TV dinner tray, a toaster, the Waterpik's
# box and a kitchen chair, flat-coloured, lying where it landed on the foe. One mesh plays every hit, so every
# landing shows the same pile. In each dive (entry 1) he winds up and hurls overhand.

DIVE_PILLAR = 0x8C64
DIVE_MORPH = (0xA1E8, 0xA5B8)    # the pillar job (0x274) lerps the mesh's first 122 vertices from table A to B
MORPHED = 122


# T416 (coordinator: "every hit shows the same junk pile ... so it reads as a growing heap of different junk"): the
# heap grows by one piece of junk a hit. The pieces are listed in the order they land; the first group is there from
# the first hit (the chair and the lamp), then one more piece on each of the next five hits. Every piece but the
# first group sits in the mesh's first 122 vertices (the ones the pillar job's morph tables hold, so the draw wrapper
# can restore them from table A); the first group comes after them and is always drawn.
def junk_pieces() -> list[tuple[str, list]]:
    """[(name, parts)] in the y-up figure frame, in landing order: hits 2-6's pieces, then hit 1's group."""
    import cameo_kit as C
    wood, dark = (150, 96, 52), (96, 60, 32)
    toaster = [C.box((-150, 0, 250), (230, 300, 460), (196, 200, 206), lit=(.7, .4)),          # chrome, one slot
               C.box((-100, 300, 300), (180, 314, 410), (20, 20, 22)),
               C.box((230, 160, 330), (275, 200, 380), (200, 30, 30))]                         # the red lever
    dinner = [C.box((350, 0, 100), (900, 40, 520), (176, 180, 186), lit=(.7, .4)),            # the foil tray
              C.box((380, 40, 130), (640, 72, 490), (150, 80, 40)),                            # the turkey slab
              C.box((660, 40, 130), (870, 72, 490), (70, 150, 50))]                            # the peas
    waterpik = [C.box((-300, 0, -900), (150, 480, -620), (240, 240, 236)),                     # the white carton
                C.box((-310, 120, -890), (-299, 380, -630), (40, 100, 200)),
                C.box((-200, 120, -621), (60, 380, -610), (40, 100, 200))]
    tv = [C.box((480, 0, -980), (940, 420, -600), (110, 72, 40)),                              # the wood cabinet
          C.box((520, 70, -601), (860, 360, -590), (70, 90, 96), lit=(.8, .3)),                # the grey screen
          C.box((640, 420, -820), (780, 470, -740), (40, 40, 44))]                             # the knob box on top
    guides = [C.box((-130, 314, 262), (210, 346, 452), (230, 40, 40)),                          # Frank's TV Guides,
              C.box((-110, 346, 270), (190, 378, 444), (240, 236, 220)),                        # a stack on the toaster
              C.box((-140, 378, 258), (200, 410, 456), (250, 210, 40))]
    chair = [C.box((-700, 0, -300), (-260, 60, 140), wood),                                    # the seat, on its edge
             C.box((-700, 0, 140), (-260, 520, 200), wood),                                    # the back
             C.box((-680, 60, -300), (-640, 420, 140), dark),                                  # the legs, a pair a slab
             C.box((-300, 60, -300), (-260, 420, 140), dark)]
    lamp = [C.tube([(200, 0, -500), (200, 40, -500)], [150, 150], (60, 60, 64), sides=6),
            C.tube([(200, 40, -500), (380, 900, -420)], [22, 22], (180, 170, 140), sides=4),
            C.tube([(360, 800, -430), (470, 1120, -380)], [260, 120], (238, 222, 160), sides=6, lit=(.6, .4))]
    return [("toaster", toaster), ("TV dinner", dinner), ("Waterpik box", waterpik), ("TV set", tv),
            ("TV Guides", guides), ("chair and lamp", chair + lamp)]


def junk_pile(scale: float = 1.0):
    import cameo_kit as C
    soup = C.Soup.join([part for _, parts in junk_pieces() for part in parts]).turned(C.FLIP)
    soup.pos *= scale
    return soup


def junk_ranges(pile: dict, scale: float = 1.0) -> list[int]:
    """The mesh vertex count up to the end of each of hits 2-6's pieces, checked: each piece's vertices follow the
    one before, inside the morphed 122, and hit 1's group comes after them all."""
    import cameo_kit as C
    from fs7 import battlemodel as bm
    m, _ = bm.Mesh.parse(bytes.fromhex(pile["hex"]), 0)
    index = {tuple(v): i for i, v in enumerate(m.vertices)}
    ends, lo = [], 0
    pieces = junk_pieces()
    for k, (name, parts) in enumerate(pieces):
        soup = C.Soup.join(parts).turned(C.FLIP)
        idx = {index[tuple(int(c) for c in np.rint(v * scale))] for tri in soup.pos for v in tri}
        assert min(idx) == lo and max(idx) == lo + len(idx) - 1, (name, min(idx), max(idx), lo)
        lo += len(idx)
        if k < len(pieces) - 1:
            ends.append(lo)
    assert ends[-1] <= MORPHED, ends
    return ends


def insanity_pile(scale: float = 1.0) -> dict:
    old = next(m for o, _, m in K.effect_meshes("DIVE") if o == DIVE_PILLAR)
    data = K.mesh_json(junk_pile(scale), old, note="Insanity Later: the household junk he hurls, a piece more a hit "
                                                   "(chair and lamp, toaster, TV dinner, Waterpik box, TV set, TV Guides)")
    assert data["bytes"] <= DIVE_CAP - WRAP_ROOM, (data["bytes"], DIVE_CAP - WRAP_ROOM)
    return data


DIVE_CAP = 5508                  # the pillar mesh's span (0x8C64 .. 0xA1E8, where morph table A starts)
WRAP_ROOM = 256                  # the draw wrapper and its table at the end of that span (zeroed by put_mesh)
DIVE_DRAW = 0x340                # job 0x274's `jal 0x800D29D4`: the pile's draw
DIVE_DIVES = 0x801BCFC8          # s16: dives launched so far (the dive spawner, 0x940-0xA94)


def heap_wrapper(ends: list[int]) -> tuple[int, bytes]:
    """The pile's draw through a wrapper: at the pillar's step 0 it keeps the dive count in the job (+0x1A), then
    writes the mesh's first 122 vertices from morph table A up to the count of pieces landed so far and collapses
    the rest to the origin (drawn as nothing), then draws. Hit n (1-6) shows hit 1's group and the next n-1 pieces."""
    from fs7 import battlecode as B
    base = 0x801B0000
    at = DIVE_PILLAR + DIVE_CAP - WRAP_ROOM
    table = bytes([0] + [0] + ends + [ends[-1]])[:8]          # index by hit (1-6); 0 and 7 clamp
    table_at = base + at + WRAP_ROOM - 8

    def la(reg, addr):
        hi, lo = B.hi_lo(addr)
        return [("lui", reg, hi), ("addiu", reg, reg, lo)]
    a = [("addiu", "sp", "sp", -0x28), ("sw", "ra", (0x20, "sp")), ("sw", "a0", (0x10, "sp")),
         ("sw", "a1", (0x14, "sp")), ("sw", "a2", (0x18, "sp")), ("sw", "a3", (0x1C, "sp")),
         ("lh", "t0", (2, "s1")), ("nop",), ("bne", "t0", "zero", "have"), ("nop",)]
    a += la("t1", DIVE_DIVES) + [("lh", "t2", (0, "t1")), ("nop",), ("sh", "t2", (0x1A, "s1"))]
    a += ["have", ("lh", "t2", (0x1A, "s1")), ("nop",),
          ("slti", "t3", "t2", 1), ("beq", "t3", "zero", "ok1"), ("nop",), ("addiu", "t2", "zero", 1),
          "ok1", ("slti", "t3", "t2", 7), ("bne", "t3", "zero", "ok2"), ("nop",), ("addiu", "t2", "zero", 6), "ok2"]
    a += la("t4", table_at) + [("addu", "t4", "t4", "t2"), ("lbu", "t5", (0, "t4"))]
    a += la("t6", base + DIVE_MORPH[0]) + la("t7", base + DIVE_PILLAR + 4) + [("addiu", "t8", "zero", 0)]
    a += ["loop", ("slt", "t3", "t8", "t5"), ("beq", "t3", "zero", "hide"), ("nop",),
          ("lw", "t0", (0, "t6")), ("lw", "t1", (4, "t6")), ("sw", "t0", (0, "t7")), ("beq", "zero", "zero", "next"),
          ("sw", "t1", (4, "t7")),
          "hide", ("sw", "zero", (0, "t7")), ("sw", "zero", (4, "t7")),
          "next", ("addiu", "t8", "t8", 1), ("addiu", "t6", "t6", 8), ("slti", "t3", "t8", MORPHED),
          ("bne", "t3", "zero", "loop"), ("addiu", "t7", "t7", 8)]
    a += [("lw", "a0", (0x10, "sp")), ("lw", "a1", (0x14, "sp")), ("lw", "a2", (0x18, "sp")), ("lw", "a3", (0x1C, "sp")),
          ("jal", 0x800D29D4), ("nop",), ("lw", "ra", (0x20, "sp")), ("nop",), ("jr", "ra"), ("addiu", "sp", "sp", 0x28)]
    code = B.assemble(a, base + at)
    assert len(code) <= WRAP_ROOM - 8, len(code)
    return at, code + bytes(WRAP_ROOM - 8 - len(code)) + table


def insanity_code(pile: dict) -> list[dict]:
    """The pillar is a vertex morph: job 0x274 lerps the mesh's first 122 vertices (written at 0x8C68) from the
    table at 0xA1E8 to the one at 0xA5B8 over steps 0-4 and copies table A back at step 15. Both tables become the
    pile's own first 122 vertices, so the morph keeps the junk as built (the pile has more than 122 vertices)."""
    import struct
    from fs7 import battlemodel as bm
    from fs7 import config
    from fs7.disc import Disc
    m, _ = bm.Mesh.parse(bytes.fromhex(pile["hex"]), 0)
    assert len(m.vertices) >= MORPHED, len(m.vertices)
    table = b"".join(struct.pack("<3hh", *v, 0) for v in m.vertices[:MORPHED])
    d = Disc.open(str(config.base_bin(1)))
    try:
        blob = d.read("MAGIC/DIVE.BIN")
    finally:
        d.close()
    out = [{"at": hex(at), "old": blob[at:at + len(table)].hex(), "new": table.hex(),
            "about": "the pillar's morph tables hold the junk pile's vertices (no stretch)"} for at in DIVE_MORPH]
    # The purple-then-blue screen wash on every hit is job 0x88: a full-screen tile through 0x800C4FC8, its
    # returned primitive cursor stored to 0x80163C74. The call and the store become nops: the job keeps its clock
    # and its colour ramp, and draws nothing (the cursor is left as it was).
    for at, want in ((0xBC, 0x0C0313F2), (0xD0, 0xAC223C74)):
        assert struct.unpack_from("<I", blob, at)[0] == want, hex(at)
        out.append({"at": hex(at), "old": blob[at:at + 4].hex(), "new": "00000000",
                    "about": "no purple/blue screen wash on the hits"})
    # The pillar's scale (job +0xC/+0xE/+0x10, the vector handed to 0x8003B35C before the draw) grows y by 0x190
    # a step on steps 5-9, then shrinks x and z by 0x190 and grows y by 0xC8 a step: the pile drawn as a spike.
    # The four increments become 0, so the pile keeps its size.
    for at in (0x480, 0x4A4, 0x4B0, 0x4B8):
        word = struct.unpack_from("<I", blob, at)[0]
        assert word >> 16 == 0x2442 or word >> 16 == 0x2463, hex(at)
        out.append({"at": hex(at), "old": blob[at:at + 4].hex(), "new": struct.pack("<I", word & 0xFFFF0000).hex(),
                    "about": "the junk pile keeps its size (no stretch into a spike)"})
    # T416: a piece more on every hit (heap_wrapper)
    at, code = heap_wrapper(junk_ranges(pile, 3.0))
    out.append({"at": hex(at), "old": bytes(len(code)).hex(), "new": code.hex(),
                "about": "the junk heap's draw wrapper: a piece more a hit"})
    word = struct.unpack_from("<I", blob, DIVE_DRAW)[0]
    assert word == 0x0C034A75, hex(word)                     # jal 0x800D29D4
    out.append({"at": hex(DIVE_DRAW), "old": blob[DIVE_DRAW:DIVE_DRAW + 4].hex(),
                "new": struct.pack("<I", 0x0C000000 | ((0x801B0000 + at) >> 2) & 0x3FFFFFF).hex(),
                "about": "the pile drawn through the heap wrapper"})
    return out




HYPER_GLARE = (   # the landing: blast dome, rays, column, rings, the blue crystals and the dome under it
    0x1D888, 0x1DFFC, 0x1E0C0, 0x1E294, 0x1E608, 0x1E7FC, 0x1F720, 0x20644)


def hidden(effect: str, at: int) -> dict:
    """An effect mesh with its faces collapsed (same vertex and polygon counts, same bytes): drawn as nothing."""
    from fs7 import battlemodel as bm
    old = next(m for o, _, m in K.effect_meshes(effect) if o == at)
    polys = [bm.Poly(p.kind, (0,) * len(p.v), uv=p.uv, clut=p.clut, extra=p.extra) if p.kind in ("tt", "tq")
             else bm.Poly(p.kind, (0,) * len(p.v), rgb=((0, 0, 0),) * len(p.v), code=p.code, extra=p.extra)
             for p in old.polys]
    raw = bm.Mesh([(0, 0, 0)] * len(old.vertices), polys, old.pages).encode()
    assert len(raw) == len(old.encode())
    return {"hex": raw.hex(), "bytes": len(raw), "about": "faces collapsed: the white-out hid the pin"}


# Hyper Jump's camera 0x67 (103; only limit 0x9E names it). Its eye script (the caster's frame, the same bytes in
# every CAMDAT) is: close on him (-100, 300, -800), a 45-frame swing to (-1100, 350, 1500) for the flex, then
# `E4 00 (2500, -3500, 500) 14`: 3,500 over him for the crouch, the leap and the landing (the pin seen from above,
# Frank and the foe small and flattened), and `E4 00 (7000, -3500, 7000) 6` far and high for the numbers.
# T416 (coordinator: "the camera is too high. Bring it down so Frank and the foe read clearly"): the same two moves
# with the eye brought down and nearer, so the pin and the slaps are seen from the side over the foe.
FEATS_EYE = {(2500, -3500, 500): (2500, -900, 500), (7000, -3500, 7000): (5000, -1500, 5000)}


def feats_camera() -> list[dict]:
    """Operand edits of camera 0x67's eye moves (FEATS_EYE), in every CAMDAT file."""
    import re
    import struct
    from fs7 import config, lzss, snapcode
    from fs7.disc import Disc
    out = []
    d = Disc.open(config.base_bin(1))
    try:
        for name in snapcode.camera_files(d):
            data = lzss.decompress(d.read(name))
            at = snapcode.script_at(data, 0, 0x67, 0)
            end = snapcode.script_at(data, 1, 0x67, 0)
            found = 0
            for m in re.finditer(rb"\xe4\x00(.{6})", data[at:end], re.S):
                xyz = struct.unpack("<3h", m.group(1))
                if xyz in FEATS_EYE:
                    found += 1
                    out.append({"file": name, "id": 0x67, "script": 0, "offset": m.start(1), "old": m.group(1).hex(),
                                "new": struct.pack("<3h", *FEATS_EYE[xyz]).hex()})
            assert found == len(FEATS_EYE), (name, found)
    finally:
        d.close()
    return out


def feats(fr: Frank, meshes: dict | None = None, code: list | None = None) -> Path:
    import json
    path = K.write(OUT / "feats-of-strength.json", "cid", "2-1", "HYPER", clips={0: feats_clip(fr)}, meshes=meshes,
                   about="Feats of Strength: a double biceps, a flying belly-flop onto the foe, the pin and a "
                         "three-count slapped on the floor")
    data = json.loads(path.read_text())
    if code:
        data["code"] = code
    data["camera"] = feats_camera()
    path.write_text(json.dumps(data, separators=(",", ":")).replace("],[", "],\n[") + "\n")
    return path


# -- the look files ---------------------------------------------------------------------------------------

def build(sheets: Path | None = None) -> dict:
    fr = Frank()
    out = {"outrage": outrage_closeup(fr), "waterpik": waterpik_clip(fr), "seatbelt": seatbelt_closeup(fr)}
    out |= {f"stop_{k}": c for k, c in stop_short(fr).items()}
    if sheets:
        for name, c in out.items():
            step = 2 if c.frames() <= 20 else 3 if c.frames() <= 40 else 6
            K.preview(fr.rig, c, sheets / f"{name}.png", title=f"Frank: {name} ({c.frames()} frames)",
                      frames=list(range(0, c.frames(), step)), yaws=(0, 70, 160, 250), close=True)
    return out


def looks(clips: dict) -> dict[str, Path]:
    """Write the look files: slot -> file. Close-ups: 42 the finger at them (OUR WATERPIK!), 43 the seatbelt
    (Stop Short!)."""
    c = clips
    water_drops(OUT / "water-drops.png")
    return {
        "1-2": K.write(OUT / "our-waterpik.json", "cid", "1-2", "DYNAMITE", clips={0: c["waterpik"]},
                       model={42: c["outrage"]}, intro=42, meshes={STICK: waterpik()},
                       about="OUR WATERPIK!: the finger at them, the Waterpik shaken at the camera, a squirt in the "
                             "face, hurled; the blast a burst of water"),
        "3-2": K.write(OUT / "stop-short.json", "cid", "3-2", "RANTO",
                       clips={k: c[f"stop_{k}"] for k in range(4)}, model={43: c["seatbelt"]}, intro=43,
                       about="Stop Short!: the seatbelt; Cid's lunges as eight sudden stops, the brake stamped and "
                             "the right arm flung across the foe's chest"),
    }


def comedy() -> list[Path]:
    """Build Frank's five snap_comedy looks (Serenity Now!, Feats of Strength, Air Grievances,
    Insanity Later, Festivus) in one place; OUR WATERPIK! and Stop Short! live in `build`/`looks`."""
    import json
    import cameo_kit as C
    import frank_grievances as G
    import snap_comedy as SC

    fr = Frank()
    rig = fr.rig
    results = []
    U = UPV

    def make_disney(effect: str, entry: int, build_pose, overlap_scale: float = 0.0,
                    limb_speed: float = 0.0, skip_overlap: tuple[int, ...] = (L_UPPER, L_FORE, L_HAND),
                    replant_tol: float | None = 58.0, weapon_mode: str = "clear",
                    weapon_fn=None) -> K.Clip:
        """Build an acted clip layered on FF7's `effect/entry` with grounded foot replanting, lock softening,
        optional Disney overlapping action, CID neck guards, and collision-free or stashed weapon tracking."""
        base, wp = rig.ff7(effect, entry)
        n = len(base)
        poses = []
        for f in range(n):
            p = base[f].copy()
            res = build_pose(p, base[f], f, n)
            if res is not None:
                p = res
            if replant_tol is not None:
                fr.replant(p, base[f], floor_tol=replant_tol)
            p = fr.soften_limbs(p)
            poses.append(p)
        poses = fr.polish(poses, overlap_scale=overlap_scale, spring=0.06,
                          skip_overlap=skip_overlap, limb_speed=limb_speed)
        if replant_tol is not None:
            for f in range(n):
                fr.replant(poses[f], base[f], floor_tol=replant_tol)
                poses[f] = fr.soften_limbs(poses[f])
        if weapon_mode == "stash":
            wpn = STASH
        else:
            raw_wpn = weapon_fn if weapon_fn is not None else fr.pole_in(base, wp)
            wpn = fr.clear_pole_track(poses, raw_wpn) if weapon_mode == "clear" else raw_wpn
        return acted_clip(lambda f: poses[int(f)], n, weapon=wpn)

    results.append(serenity(fr))
    results.append(feats(fr, meshes={at: hidden("HYPER", at) for at in HYPER_GLARE}))

    # -- Air Grievances (2-2, MOD c0=26f, c1=10f, c2=9f): Calm clearing throat -> UNHINGED FINGER-WAGGING RAGE SPASM! --
    def griev_c0(p, base_f, f, n):
        front = fr.facing(base_f)
        side = left_of(front)
        R = -side
        engage = D.ramp(f, 0.0, 3.0, D.smoothstep) * (1.0 - D.ramp(f, 23.0, 25.5, D.smootherstep))
        if engage <= 1e-4:
            return p
        # Phase 1 (0..7): Prim, calm throat-clearing with ruled paper ("Ahem...")
        # Phase 2 (7..25): ABRUPT deadpan_whip snap -> UNHINGED finger-wagging cursed_spasm + 15Hz rage_tremor!
        snap = D.deadpan_whip(f, 6.8, 9.4, 13.5, hold_amp=0.04, over=1.28, end=1.0)
        snap_c = min(max(snap, 0.0), 1.0)
        calm = (1.0 - snap_c) * engage
        rage = snap_c * engage
        # Blistering punch_impact_pulse accusing jabs at f=10.5, 16.0, 21.0
        j1 = D.punch_impact_pulse(f, 10.5, antic_frames=2.5, snap_frames=1.8, settle_frames=4.0, antic=-0.35, over=1.28)
        j2 = D.punch_impact_pulse(f, 16.0, antic_frames=2.5, snap_frames=1.8, settle_frames=4.0, antic=-0.35, over=1.30)
        j3 = D.punch_impact_pulse(f, 21.0, antic_frames=2.5, snap_frames=1.8, settle_frames=4.0, antic=-0.35, over=1.32)
        jab = max(j1, j2, j3)
        cough = D.window(f, 2.0, 6.5, 1.8, 1.8) * calm
        # Calm upright posture -> violent forward-lunging stomping rage!
        p.root = (p.root + DOWNV * (-10.0 * calm + 12.0 * cough - 24.0 * max(0.0, jab) * rage + 16.0 * max(0.0, -jab) * rage)
                  + front * (34.0 * max(0.0, jab) * rage))
        p.turn(WAIST, UPV, (-20.0 * jab) * rage)
        p.turn(WAIST, np.cross(UPV, front), (5.0 * cough + 16.0 * jab * rage))
        p.turn(CHEST, np.cross(UPV, front), (4.0 * cough + 8.0 * jab * rage))
        p.turn(R_COLLAR, np.cross(UPV, front), -15.0 * rage)
        # Right hand: polite hand raised to clear throat -> unhinged flailing accusing finger stabs!
        sh = p.joint(R_UPPER)
        throat_pt = sh + front * 108.0 + U * 58.0 + side * 48.0
        point_pt = sh + front * 224.0 + U * (58.0 + 36.0 * math.sin(f * 2.2)) + R * (42.0 + 38.0 * math.cos(f * 1.7))
        w_act = D.arc_lerp(throat_pt, point_pt, snap_c, R * 55.0 + U * 35.0)
        w = lerp(base_f.joint(R_HAND), w_act, engage)
        h_dir = K.unit(lerp(side * 0.7 + U * 0.5, front * 0.92 + U * 0.25, snap_c))
        fr.hand(p, -1, w, h_dir, pole=R * 0.75 + DOWNV * 0.6 - front * 0.2, ref_pose=base_f)
        # Unhinged asymmetric cursed_spasm + 15 Hz rage_tremor flinging grievances everywhere!
        if rage > 0.05:
            D.cursed_spasm(p, f, front, side, amp=0.88 * rage, freq=2.0, head_deg=2.6)
            D.rage_tremor(p, f, front, side, amp=0.78 * rage, torso_deg=8.5, arm_deg=11.0,
                          head_deg=2.0, root_shift=6.0, seed=6)
        fr.nod(p, 7.0 * cough + 14.0 * jab * rage)
        return p

    def griev_c1(p, base_f, f, n):
        # Unhinged climactic blaming lunge-slam with punch_impact_pulse + cursed_spasm + rage_tremor!
        front = fr.facing(base_f)
        side = left_of(front)
        R = -side
        slam = D.punch_impact_pulse(f, 7.2, antic_frames=3.2, snap_frames=3.2, settle_frames=4.0, antic=-0.24, over=1.18)
        wind = max(0.0, -slam / 0.24)
        hit = max(0.0, slam)
        p.turn(WAIST, np.cross(UPV, front), -13.0 * wind + 18.0 * min(hit, 1.15))
        p.turn(CHEST, np.cross(UPV, front), -6.0 * wind + 9.0 * min(hit, 1.15))
        p.turn(R_COLLAR, np.cross(UPV, front), -13.0 * max(wind, min(hit, 1.0)))
        sh = p.joint(R_UPPER)
        high_w = sh + U * 185.0 - front * 45.0 + R * 92.0
        low_point = sh + front * 224.0 + DOWNV * 20.0 + R * 38.0
        t_s = float(np.clip(0.22 + 0.78 * min(hit, 1.0) - 0.22 * wind, 0.0, 1.0))
        w = D.swing_arc(sh, high_w - sh, low_point - sh, t_s, out_boost=0.14, lift=20.0)
        act_w = D.ramp(f, 0.0, 2.0, D.smoothstep)
        w = lerp(base_f.joint(R_HAND), w, act_w)
        h_dir = K.unit(lerp(U * 0.8 + R * 0.3, front * 0.95 + DOWNV * 0.15, t_s))
        fr.hand(p, -1, w, h_dir, pole=R * 0.72 + DOWNV * 0.55 - front * 0.25, ref_pose=base_f)
        D.cursed_spasm(p, f + 26, front, side, amp=0.38 * act_w, freq=1.60, head_deg=2.2)
        D.rage_tremor(p, f + 26, front, side, amp=0.35 * act_w, torso_deg=4.2, arm_deg=4.8, head_deg=1.6, seed=7)
        fr.nod(p, -11.0 * wind + 14.0 * min(hit, 1.0))
        return p

    def griev_c2(p, base_f, f, n):
        # Furious cursed_spasm finger-wagging follow-through -> abrupt composed huff back to stance!
        front = fr.facing(base_f)
        side = left_of(front)
        R = -side
        fade = 1.0 - D.ramp(f, 4.0, 7.8, D.smootherstep)
        if fade <= 1e-4:
            return p
        shake = math.sin(f * math.pi / 2.2) * fade
        p.root = p.root + DOWNV * (14.0 * fade + 6.0 * shake)
        p.turn(WAIST, np.cross(UPV, front), (14.0 + 5.0 * shake) * fade)
        p.turn(R_COLLAR, np.cross(UPV, front), -12.0 * fade)
        sh = p.joint(R_UPPER)
        fist = sh + front * 208.0 + U * (32.0 + 26.0 * shake) + R * 42.0
        w = lerp(base_f.joint(R_HAND), fist, fade)
        fr.hand(p, -1, w, K.unit(front * 0.9 + U * (0.25 + 0.22 * shake)),
                pole=R * 0.72 + DOWNV * 0.58 - front * 0.2, ref_pose=base_f)
        D.cursed_spasm(p, f + 36, front, side, amp=0.28 * fade, freq=1.45, head_deg=2.0)
        fr.nod(p, 10.0 * fade)
        return p

    receipts = G.receipts(SC.mesh)
    G.pages(OUT / "grievance-pages.png")
    results.append(SC.install(
        "cid", "frank", "2-2", "air-grievances", "MOD",
        {
            0: make_disney("MOD", 0, griev_c0, overlap_scale=0.25, replant_tol=55.0, weapon_mode="stash"),
            1: make_disney("MOD", 1, griev_c1, overlap_scale=0.0, replant_tol=46.0, weapon_mode="stash"),
            2: make_disney("MOD", 2, griev_c2, overlap_scale=0.0, replant_tol=55.0, weapon_mode="stash"),
        },
        "Air Grievances: calm throat-clearing -> abrupt unhinged finger-wagging rage spasm flinging pages",
        meshes=receipts,
    ))

    # -- Insanity Later (3-1, DIVE c0=70f, c1=23f, c2=7f, c3=5f): Eerie deadpan calm -> COMPLETE MENTAL SNAP! --
    def insanity_c0(p, base_f, f, n):
        # Grounded deadpan calm (0..16) -> ABRUPT COMPLETE MENTAL SNAP (16..50) -> manic mid-air flailing (51..66)!
        front = fr.facing(base_f)
        side = left_of(front)
        R = -side
        if f >= 52:
            # Wild unhinged mid-air flailing as he rockets upward, fading cleanly before c0->c1 seam!
            air_w = D.window(f, 52.0, 66.5, fade_in=2.5, fade_out=4.0)
            if air_w > 1e-4:
                D.cursed_spasm(p, f, front, side, amp=0.45 * air_w, freq=1.65, head_deg=2.0)
                D.rage_tremor(p, f, front, side, amp=0.35 * air_w, torso_deg=3.5, arm_deg=4.2, head_deg=1.4, seed=9)
            return p
        env = D.ramp(f, 0.0, 4.0, D.smoothstep) * (1.0 - D.ramp(f, 43.0, 51.0, D.smootherstep))
        if env <= 1e-4:
            return p
        # Eerie deadpan calm (0..16) -> ABRUPT deadpan_whip COMPLETE MENTAL SNAP at f=16..20!
        snap = D.deadpan_whip(f, 16.0, 20.0, 26.0, hold_amp=0.04, over=1.24, end=1.0)
        snap_c = min(max(snap, 0.0), 1.0)
        calm = (1.0 - snap_c) * env
        manic = snap_c * env
        surge = D.window(f, 33.0, 48.0, fade_in=3.5, fade_out=6.0) * manic
        # Eerie serene breath during deadpan hold -> manic stomping mental breakdown!
        b = D.breath_wave(f, period=24.0) * calm
        rock = math.sin(f * 1.05)
        stomp = abs(math.sin(f * 1.05))
        hip_y = (-12.0 * calm + 7.0 * b) + (38.0 - 42.0 * stomp) * manic - 28.0 * surge
        p.root = p.root + DOWNV * hip_y + side * (24.0 * rock * manic)
        p.turn(WAIST, front, 16.0 * rock * manic)
        p.turn(WAIST, np.cross(UPV, front), (-5.0 * calm + 10.0 * math.cos(f * 1.05) * manic - 16.0 * surge))
        p.turn(CHEST, np.cross(UPV, front), (-4.0 * b - 9.0 * surge))
        p.turn(R_COLLAR, np.cross(UPV, front), -15.0 * manic)
        p.turn(L_COLLAR, np.cross(UPV, front), -11.0 * manic)
        # Right hand: eerie relaxed deadpan hang -> frantic head-clutching flail -> manic sky-punch!
        sh = p.joint(R_UPPER)
        calm_w = sh + DOWNV * 175.0 + R * 45.0 + front * 35.0
        flail_w = sh + U * (155.0 + 32.0 * math.sin(f * 1.9)) + R * (95.0 + 40.0 * rock) + front * (55.0 + 26.0 * math.cos(f * 1.8))
        sky_w = sh + U * 204.0 + R * 96.0 + front * 72.0
        manic_w = lerp(flail_w, sky_w, surge)
        w = lerp(base_f.joint(R_HAND), lerp(calm_w, manic_w, snap_c), env)
        h_dir = K.unit(lerp(DOWNV * 0.8 + front * 0.3, lerp(U * 0.8 + side * 0.45, U * 0.95 + front * 0.25, surge), snap_c))
        fr.hand(p, -1, w, h_dir, pole=R * 0.8 + DOWNV * 0.45 - front * 0.2, ref_pose=base_f)
        # COMPLETE MENTAL SNAP: unhinged cursed_spasm + 15 Hz rage_tremor (calibrated for pop <= 190 & clean pole!)
        if manic > 0.05:
            spin_damp = 1.0 - 0.55 * D.window(f, 32.0, 48.0, fade_in=2.5, fade_out=4.0)
            D.cursed_spasm(p, f, front, side, amp=0.44 * manic * spin_damp, freq=1.65, head_deg=2.4)
            D.rage_tremor(p, f, front, side, amp=0.40 * manic * spin_damp, torso_deg=3.3, arm_deg=3.8,
                          head_deg=1.6, root_shift=4.0, seed=8)
        fr.nod(p, (-5.0 * b - 18.0 * surge + 8.0 * math.sin(f * 1.4) * manic))
        return p

    def insanity_c1(p, base_f, f, n):
        # Wild mid-air flailing -> blistering punch_impact_pulse overhand junk pitch -> violent recoil_knockback stumble!
        env = D.ramp(f, 1.5, 4.0, D.ease_out) * (1.0 - D.ramp(f, 18.5, 22.0, D.smootherstep))
        if env <= 1e-4:
            return p
        front = fr.facing(base_f)
        side = left_of(front)
        R = -side
        # Blistering overhand pitch right on f=11.5 via punch_impact_pulse!
        pv = D.punch_impact_pulse(f, 11.5, antic_frames=4.5, snap_frames=2.0, settle_frames=6.5, antic=-0.42, over=1.32)
        u = float(np.clip((pv + 0.42) / 1.74, 0.0, 1.0))
        coil_w = max(0.0, -pv / 0.42)
        whip_w = max(0.0, pv)
        p.turn(WAIST, UPV, (-24.0 * coil_w + 26.0 * min(whip_w, 1.2)) * env)
        p.turn(WAIST, np.cross(UPV, front), (-20.0 * coil_w + 24.0 * min(whip_w, 1.2)) * env)
        p.turn(CHEST, np.cross(UPV, front), (-10.0 * coil_w + 12.0 * min(whip_w, 1.2)) * env)
        p.turn(R_COLLAR, np.cross(UPV, front), -14.0 * env)
        sh = p.joint(R_UPPER)
        wind_pt = sh - front * 160.0 + U * 140.0 + R * 98.0
        follow_pt = sh + front * 202.0 + DOWNV * 58.0 + side * 48.0
        arc_w = D.swing_arc(sh, wind_pt - sh, follow_pt - sh, u, out_boost=0.16, lift=78.0)
        w = lerp(base_f.joint(R_HAND), arc_w, env)
        h_dir = K.unit(lerp(U * 0.75 - front * 0.55, front * 0.85 + DOWNV * 0.45, u))
        fr.hand(p, -1, w, h_dir, pole=R * 0.75 + U * (0.45 * coil_w) + DOWNV * (0.55 * (1.0 - coil_w)),
                max_frac=0.94, min_frac=0.34, ref_pose=base_f)
        # Mid-air cursed flailing before release (notched around FF7's native f=7 flip) -> violent grounded recoil_knockback & rage_tremor stumble after!
        if f < 10:
            flip_notch = 1.0 - 0.65 * D.window(f, 5.2, 9.2, fade_in=1.5, fade_out=1.5)
            D.cursed_spasm(p, f + 70, front, side, amp=0.72 * env * flip_notch, freq=2.0, head_deg=2.2)
        else:
            D.recoil_knockback(p, f, 11.2, 8.8, front, side,
                               back_deg=24.0, twist_deg=18.0, arm_flail=24.0, drop=36.0, root_back=24.0)
            D.rage_tremor(p, f, front, side, amp=0.75 * env, torso_deg=8.5, arm_deg=11.0,
                          head_deg=2.0, root_shift=6.0, seed=10)
        fr.nod(p, (-14.0 * coil_w + 15.0 * min(whip_w, 1.1)) * env)
        return p

    def noop(p, base_f, f, n):
        return p

    results.append(SC.install(
        "cid", "frank", "3-1", "insanity-later", "DIVE",
        {
            0: make_disney("DIVE", 0, insanity_c0, overlap_scale=0.25, replant_tol=55.0),
            1: make_disney("DIVE", 1, insanity_c1, overlap_scale=0.0, replant_tol=46.0),
            2: make_disney("DIVE", 2, noop, overlap_scale=0.0, replant_tol=None),
            3: make_disney("DIVE", 3, noop, overlap_scale=0.0, replant_tol=None),
        },
        "Insanity Later: eerie deadpan calm -> abrupt complete mental snap, flailing and hurling household junk",
        meshes={DIVE_PILLAR: insanity_pile(3.0)},
    ))
    path = OUT / "insanity-later.json"
    data = json.loads(path.read_text())
    data["code"] = insanity_code(insanity_pile(3.0))
    path.write_text(json.dumps(data, separators=(",", ":")).replace("],[", "],\n[") + "\n")

    # -- Festivus (4-1, HIWIND c0=57f): Ceremonial deadpan pole reveal -> APOCALYPTIC RAGE-TREMOR SUMMONING! --
    def festivus(p, base_f, f, n):
        front = fr.facing(base_f)
        side = left_of(front)
        R = -side
        # Phase 1 (0..11): Ceremonial, solemn deadpan aluminum-pole reveal ("I find tinsel distracting...")
        # Phase 2 (11..36): ABRUPT deadpan_whip -> APOCALYPTIC 15Hz rage_tremor summoning + 2 recoil_knockback blasts!
        # Phase 3 (36..56): Sudden deadpan squinting inspection of his beloved pole!
        snap = D.deadpan_whip(f, 11.2, 14.5, 20.0, hold_amp=0.05, over=1.30, end=1.0)
        invoke = min(max(snap, 0.0), 1.0) * (1.0 - D.ramp(f, 34.0, 40.5, D.smootherstep))
        reveal = D.ramp(f, 0.0, 4.0, D.smoothstep) * (1.0 - min(max(snap, 0.0), 1.0))
        inspect = D.ramp(f, 35.0, 41.5, D.smootherstep) * (1.0 - D.ramp(f, 51.5, 56.0, D.smootherstep))
        squint_scan = math.sin((f - 40.0) * 0.72) * inspect
        approve_nod = D.window(f, 47.0, 52.0, 1.8, 2.2) * inspect
        b_rev = D.breath_wave(f, period=22.0) * reveal
        # Whole-body posture: solemn ceremonial upright -> apocalyptic sky-thrust -> fussy bent-over inspection!
        hip_y = (-14.0 * reveal + 6.0 * b_rev) - 28.0 * invoke + 28.0 * inspect
        p.root = p.root + DOWNV * hip_y + side * (14.0 * squint_scan)
        p.turn(WAIST, np.cross(UPV, front), (-5.0 * reveal - 17.0 * invoke + 16.0 * inspect))
        p.turn(WAIST, front, (9.0 + 5.0 * squint_scan) * inspect)
        p.turn(CHEST, np.cross(UPV, front), (-4.0 * reveal - 10.0 * invoke + 7.0 * inspect))
        p.turn(R_COLLAR, np.cross(UPV, front), -15.0 * invoke)
        p.turn(L_COLLAR, np.cross(UPV, front), -11.0 * invoke)
        # Right arm: ceremonial open gesture presenting the aluminum pole -> EXPLODES skyward -> inspects pole!
        sh = p.joint(R_UPPER)
        reveal_pt = sh + front * 135.0 + side * 22.0 + DOWNV * (15.0 - 10.0 * b_rev)
        sky_pt = sh + U * (206.0 + 18.0 * max(0.0, snap - 1.0)) + R * 82.0 + front * 44.0
        pole_pt = sh + front * 158.0 + side * 42.0 + DOWNV * (25.0 + 48.0 * squint_scan)
        if f < 34:
            t_up = min(max(snap, 0.0), 1.0)
            w = D.swing_arc(sh, reveal_pt - sh, sky_pt - sh, t_up, out_boost=0.14)
            h_dir = K.unit(lerp(side * 0.6 + front * 0.7 + U * 0.2, U * 0.94 + front * 0.25, t_up))
            pole_v = R * 0.75 + DOWNV * 0.55 - front * 0.25
        else:
            t_dn = D.ramp(f, 34.0, 41.0, D.smootherstep)
            w = D.arc_lerp(sky_pt, pole_pt, t_dn, R * 65.0 + front * 55.0)
            h_dir = K.unit(lerp(U * 0.9 + front * 0.25, side * 0.65 + front * 0.65 + DOWNV * 0.15, t_dn))
            pole_v = R * 0.78 + DOWNV * 0.55 - front * 0.2
            out_fade = D.ramp(f, 51.5, 56.0, D.smootherstep)
            if out_fade > 1e-4:
                w = lerp(w, base_f.joint(R_HAND), out_fade)
                h_dir = K.unit(lerp(h_dir, base_f.direction(R_HAND), out_fade))
        in_fade = D.ramp(f, 0.0, 3.0, D.smoothstep)
        w = lerp(base_f.joint(R_HAND), w, in_fade)
        fr.hand(p, -1, w, h_dir, pole=pole_v, max_frac=0.94, ref_pose=base_f)
        # APOCALYPTIC RAGE-TREMOR SUMMONING + 2 bombardment shockwave recoil_knockbacks!
        if invoke > 0.05:
            D.recoil_knockback(p, f, 16.5, 11.0, front, side,
                               back_deg=24.0, twist_deg=18.0, arm_flail=16.0, drop=28.0, root_back=26.0)
            D.recoil_knockback(p, f, 26.0, 10.5, front, -side,
                               back_deg=22.0, twist_deg=20.0, arm_flail=16.0, drop=24.0, root_back=22.0)
            D.rage_tremor(p, f, front, side, amp=invoke, torso_deg=5.6, arm_deg=6.4,
                          head_deg=2.2, root_shift=5.5, seed=11)
        fr.nod(p, -6.0 * reveal - 28.0 * invoke + (18.0 + 8.0 * approve_nod) * inspect)
        p.turn(HEAD, front, 10.0 * squint_scan)
        return p

    def festivus_pole(p: K.Pose, f: float) -> np.ndarray:
        """Frank's beloved aluminium Festivus pole presented ceremonially -> raised skyward during apocalyptic
        summoning -> tilted cleanly forward-left right in front of his squinting gaze & inspecting right hand."""
        F = fr.facing(p)
        L = left_of(F)
        insp = D.ramp(f, 34.0, 41.5, D.smootherstep) * (1.0 - D.ramp(f, 51.5, 56.0, D.smootherstep))
        d_sky = K.unit(UPV * 0.86 + L * 0.42 + F * 0.30)
        d_insp = K.unit(UPV * 0.62 + F * 0.56 + L * 0.55)
        long_end = K.unit(lerp(d_sky, d_insp, insp))
        orig = p.tip(L_HAND) + L * (28.0 + 14.0 * insp) + F * (22.0 + 18.0 * insp) + long_end * 355.0
        return K.pointing(-long_end, orig, x_hint=F)

    pole = C.Soup.join([
        C.tube([(-150, 0, 0), (330, 0, 0)], [38, 38], (118, 124, 132), sides=6, lit=(0.75, 0.5)),
        C.tube([(-175, 0, 0), (-150, 0, 0)], [42, 42], (52, 54, 58), sides=6, lit=(0.5, 0.3)),
        C.tube([(330, 0, 0), (355, 0, 0)], [42, 42], (52, 54, 58), sides=6, lit=(0.5, 0.3)),
    ])
    results.append(SC.install(
        "cid", "frank", "4-1", "festivus", "HIWIND",
        {0: make_disney("HIWIND", 0, festivus, overlap_scale=0.25, replant_tol=60.0,
                        weapon_mode="clear", weapon_fn=festivus_pole)},
        "Festivus: ceremonial deadpan pole reveal -> apocalyptic rage-tremor summoning -> fussy pole inspection",
        meshes={0x20FEC: SC.mesh("HIWIND", 0x20FEC, pole, "Unadorned aluminium poles instead of missiles")},
    ))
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


if __name__ == "__main__":
    main()
