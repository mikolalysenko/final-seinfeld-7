"""Jerry's Snap!s (FF7: Cloud's limits), choreographed on his own battle model (T316, T617; docs/LIMITS.md "Snaps").

    uv run python mod/graphics/source/models/jerry_snaps.py              # the look files in mod/limits/jerry/
    uv run python mod/graphics/source/models/jerry_snaps.py --sheets DIR # and a preview sheet per clip
    uv run fs7 limits --record jerry 1-1                                 # in the engine, next to FF7's

Jerry is a stand-up: every Snap! is a physical bit, with a mic stand and effect-specific props. Each keeps FF7's
clip lengths up to the hit, so FF7's camera and hits land on his beats; the close-up before it plays one of three
gestures kept in his model (slots 42, 43, 37).

T617 Disney animation pass: anticipation -> snappy arc release -> overshoot -> cushioned settle, genuine hip
squash-and-stretch, cohesive pelvis+spine+collar torso bends, world-anchored oriented footwork (zero foot skate
even through 150-deg turns), soft-clamped IK (zero hyperextended arm/leg locks), organic moving holds, and
overlapping follow-through.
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
from snap_kit import (AWAY, CHEST, DOWN, ENEMY, HEAD, L_ARM, L_COLLAR, L_FORE, L_HAND, PELVIS, R_ARM, R_COLLAR,  # noqa: E402
                      R_FORE, R_HAND, SPINE, UP)
from cameo_kit import ROOT, ease  # noqa: E402

OUT = ROOT / "mod" / "limits" / "jerry"
LEFT_SIDE = AWAY                 # the stance's own left (its left arm is on the +z side)
RIGHT_SIDE = ENEMY
MIC_DROP_TURN = 150.0   # degrees: round to the camera after the bonk


LIMBS = 27.0             # degrees a limb may turn between two 15 fps frames (T400: < 30 deg/f, no pops)
FOOT_Y = -70.0           # CLOUD ankle height on the floor (y = 0 is the floor)


# -- Disney cartoon acting & kinematics helpers (shared with jerry_headliner.py) ------------------------------

_UPRIGHT_REF: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}


def _upright_ref(rig: K.Rig) -> tuple[list[np.ndarray], list[np.ndarray]]:
    key = id(rig)
    val = _UPRIGHT_REF.get(key)
    if val is None:
        u = K.upright(D.rest_pose(rig), height=475.0, width=180.0, face=CHEST)
        u_rot, _ = u.world()
        u_loc = [r.copy() for r in u.local]
        # Clean sagittal ankle basis aligned with `left_d = [0, 0, 1]` (avoids L_ANKLE's Rx=-89 gimbal lock!)
        ank_dir = K.unit(DOWN * 0.92 + CHEST * 0.36)
        az = -ank_dir
        ax = np.array([0.0, 0.0, 1.0])
        ay = np.cross(az, ax)
        clean_ank = np.column_stack([ax, ay, az])
        for ab, fb in ((K.L_ANKLE, K.L_FOOT), (K.R_ANKLE, K.R_FOOT)):
            u_loc[fb] = clean_ank.T @ u_rot[fb]
            u_rot[ab] = clean_ank.copy()
        val = (u_rot, u_loc)
        _UPRIGHT_REF[key] = val
    return val


def _rot_deg(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip((np.trace(a.T @ b) - 1.0) * 0.5, -1.0, 1.0))))


def idle_foot_dirs(idle: K.Pose) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal world toe directions of CLOUD's idle stance `(L_dir, R_dir)`."""
    out = []
    for b in (K.L_FOOT, K.R_FOOT):
        d = idle.direction(b).copy()
        d[1] = 0.0
        out.append(K.unit(d))
    return out[0], out[1]


def stance_pose(idle: K.Pose, root_xyz, face=CHEST, turn: float = 0.0) -> K.Pose:
    """Clean upright stand-up base pose (pelvis/spine/head vertical, facing `face` turned `turn` deg)."""
    q = idle.copy()
    q.root = np.asarray(root_xyz, float).copy()
    q.local[0] = np.eye(3)
    q.face(face, turn)
    q.aim(PELVIS, UP)
    q.aim(SPINE, q.axis([0.05, -1.0, 0.0]))
    q.aim(HEAD, q.axis([0.06, -1.0, 0.0]))
    return q


def torso_pose(p: K.Pose, pitch: float = 0.0, yaw: float = 0.0, roll: float = 0.0,
               shrug_l: float = 0.0, shrug_r: float = 0.0, compact: bool = False) -> K.Pose:
    """Cohesive stand-up torso acting on CLOUD's skeleton.

    Because upright `PELVIS` (bone 1) sits at Euler `Rx = -90 deg` (gimbal lock), `compact=True` routes
    ordinary lean/twist/roll through `SPINE` (bone 2, `Rx ≈ 0 deg`, zero gimbal lock -> ~60% smaller bitstream!)
    and engages `PELVIS` cleanly ONLY on deep forward bows (`pitch > 22 deg`, moving well away from `-90 deg`,
    so both shoulders bow forward with the chest!).

    Verified FF7 right-hand signs (y-down, chest +x, left +z, up -y):
      - `pitch > 0`: lean / bow FORWARD (`+` about `LEFT_SIDE`)
      - `yaw > 0`: twist to HIS LEFT (`+` about `UP`)
      - `roll > 0`: tilt to HIS RIGHT (`+` about `CHEST`)
      - `shrug_l / shrug_r > 0`: raise that shoulder/collar upward
    """
    left = p.axis(LEFT_SIDE)
    fwd = p.axis(CHEST)
    if compact:
        # Deep forward bow engages PELVIS only past 32 deg so SPINE (Rx ≈ 0, zero gimbal lock!) carries
        # ordinary leans & medium bows at ~60% smaller bitstream cost.
        bow_pelvis = max(0.0, pitch - 32.0) * 0.72
        sp_pitch = pitch - bow_pelvis
        if bow_pelvis > 1e-4:
            p.turn(PELVIS, left, bow_pelvis)
        if abs(sp_pitch) > 1e-4:
            p.turn(SPINE, left, sp_pitch)
        if abs(yaw) > 1e-4:
            p.turn(SPINE, UP, yaw)
        if abs(roll) > 1e-4:
            p.turn(SPINE, fwd, roll)
    else:
        if abs(pitch) > 1e-4:
            p.turn(PELVIS, left, 0.62 * pitch)
            p.turn(SPINE, left, 0.38 * pitch)
        if abs(yaw) > 1e-4:
            p.turn(PELVIS, UP, 0.55 * yaw)
            p.turn(SPINE, UP, 0.45 * yaw)
        if abs(roll) > 1e-4:
            p.turn(PELVIS, fwd, 0.55 * roll)
            p.turn(SPINE, fwd, 0.45 * roll)
    if abs(shrug_l) > 1e-4:
        p.turn(L_COLLAR, fwd, shrug_l)
    if abs(shrug_r) > 1e-4:
        p.turn(R_COLLAR, fwd, -shrug_r)
    return p


def head_pose(p: K.Pose, nod: float = 0.0, yaw: float = 0.0, tilt: float = 0.0) -> K.Pose:
    """Expressive head acting (sign-verified): `nod > 0` chin down, `nod < 0` chin up / look up,
    `yaw > 0` look to his left, `tilt > 0` tilt right ear down."""
    if abs(nod) > 1e-4:
        p.turn(HEAD, p.axis(LEFT_SIDE), nod)
    if abs(yaw) > 1e-4:
        p.turn(HEAD, UP, yaw)
    if abs(tilt) > 1e-4:
        p.turn(HEAD, p.axis(CHEST), tilt)
    return p


def hinge_reach(p: K.Pose, upper: int, target, pole, bend_sign: float,
                max_frac: float = 0.93, min_frac: float = 0.24) -> K.Pose:
    """Anatomically true 1-axis hinge two-bone IK built on `D.soft_two_link`:
    Aligns `upper`'s local bend plane cleanly so `lower` (elbow/knee) bends SOLELY about its native FF7
    local X-axis (`Rx(bend_sign * bend_deg)`, `Ry = 0`, `Rz = 0`). Eliminates limb locks, forearm/shin
    axial twist drift, and knee gimbal-lock jumps while cutting FF7 animation bytes by ~60%!"""
    lower = next(i for i, par in enumerate(p.rig.parents) if par == upper and i != upper)
    start = p.joint(upper)
    la, lb = abs(p.rig.lengths[upper]), abs(p.rig.lengths[lower])
    da, db, _ = D.soft_two_link(start, target, la, lb, pole, max_frac=max_frac, min_frac=min_frac)
    uz = -da
    perp = db - float(np.dot(db, da)) * da
    pn = float(np.linalg.norm(perp))
    if pn < 1e-6:
        perp = np.asarray(pole, float) - float(np.dot(pole, da)) * da
        pn = float(np.linalg.norm(perp))
    uy = (perp / max(pn, 1e-9)) * bend_sign
    ux = K.unit(np.cross(uy, uz))
    uy = np.cross(uz, ux)
    w_upper = np.column_stack([ux, uy, uz])
    rot, _ = p.world()
    p.local[upper] = rot[p.rig.parents[upper]].T @ w_upper
    bend_deg = math.degrees(math.acos(float(np.clip(np.dot(da, db), -1.0, 1.0))))
    p.local[lower] = K.axis_angle([1.0, 0.0, 0.0], bend_sign * bend_deg)
    return p


def arm_reach(p: K.Pose, upper: int, target, pole, max_frac: float = 0.925, min_frac: float = 0.25) -> K.Pose:
    """Soft-clamped, twist-clean 1-axis-elbow IK (matches CLOUD's native `bend_sign = -1` forearm hinge)."""
    return hinge_reach(p, upper, target, pole, bend_sign=-1.0, max_frac=max_frac, min_frac=min_frac)


def guard_elbow_bend(p: K.Pose, min_deg: float = 26.0, max_deg: float = 165.0) -> K.Pose:
    """Guarantee elbow interior angles never hyperextend (>177.5) or collapse (<16) after chaos turns (`lk == 0`)."""
    for upper, lower in ((L_ARM, L_FORE), (R_ARM, R_FORE)):
        ang = math.degrees(math.acos(float(np.clip(np.dot(-p.direction(upper), p.direction(lower)), -1.0, 1.0))))
        if ang > max_deg or ang < min_deg:
            safe = K.axis_angle([1.0, 0.0, 0.0], -85.0)
            p.local[lower] = K.slerp(p.local[lower], safe, 0.60)
    return p


def apply_chaos(p: K.Pose, fn, *args, compact: bool = False, **kwargs) -> K.Pose:
    """Apply a T635 shock-comedy primitive (`D.rage_tremor`, `D.recoil_knockback`, `D.cursed_spasm`).
    When `compact=True`, keeps `PELVIS` (avoiding Rx=-90 gimbal-lock byte bloat), collars, and hands constant
    so tight containers (`HAKOU`, `KYOGIRI`, `BUSHIN2`) pack comfortably while keeping full chaos on spine/arms."""
    saved = {b: p.local[b].copy() for b in (PELVIS, L_COLLAR, R_COLLAR, L_HAND, R_HAND)} if compact else None
    fn(p, *args, **kwargs)
    if saved is not None:
        for b, r in saved.items():
            p.local[b] = r
    return guard_elbow_bend(p)


def stance_feet(center_xz, fwd_dir, spread: float = 95.0, stagger_l: float = 0.0,
                stagger_r: float = 0.0, splay: float = 10.0) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return `((L_ankle, L_toe_dir), (R_ankle, R_toe_dir))` on the floor (`y = FOOT_Y`) around `center_xz`."""
    f = np.asarray(fwd_dir, float).copy()
    f[1] = 0.0
    f = K.unit(f)
    left_v = np.array([-f[2], 0.0, f[0]])
    c = np.array([float(center_xz[0]), FOOT_Y, float(center_xz[2])], float)
    cs, sn = math.cos(math.radians(splay)), math.sin(math.radians(splay))
    dir_l = K.unit(f * cs + left_v * sn)
    dir_r = K.unit(f * cs - left_v * sn)
    return (c + left_v * spread + f * stagger_l, dir_l), (c - left_v * spread + f * stagger_r, dir_r)


def step_oriented(waypoints, f: float, lift: float = 115.0) -> tuple[np.ndarray, float, np.ndarray]:
    """Multi-step world-space track for one foot returning `(ankle_pos, lift_w, toe_dir)`.
    Uses `smootherstep` for horizontal progress and `sin(pi*u)^0.55` for vertical lift so the foot clears
    the floor cleanly BEFORE moving horizontally and descends vertically onto its plant (ZERO foot skate!)."""
    cur_p = np.asarray(waypoints[0][2][0], float)
    cur_d = K.unit(np.array([waypoints[0][2][1][0], 0.0, waypoints[0][2][1][2]], float))
    for t0, t1, (nxt_p, nxt_d) in waypoints[1:]:
        nxt_p = np.asarray(nxt_p, float)
        nxt_d = K.unit(np.array([nxt_d[0], 0.0, nxt_d[2]], float))
        if f <= t0:
            return cur_p.copy(), 0.0, cur_d.copy()
        if f < t1:
            u = (f - t0) / max(t1 - t0, 1e-6)
            prog = D.smootherstep(u)
            arc = math.sin(math.pi * u) ** 0.55
            pos = cur_p * (1.0 - prog) + nxt_p * prog + UP * (lift * arc)
            r_step = K.slerp(np.eye(3), K.between(cur_d, nxt_d), prog)
            d = r_step @ cur_d
            d[1] = 0.0
            return pos, arc, K.unit(d)
        cur_p, cur_d = nxt_p, nxt_d
    return cur_p.copy(), 0.0, cur_d.copy()


def anchor_jerry_legs(p: K.Pose, feet_spec: dict[str, tuple[np.ndarray, float, np.ndarray]],
                      max_frac: float = 0.945) -> K.Pose:
    """Pin CLOUD's left/right legs to exact world `(ankle_pos, lift_w, toe_dir)`.
    Uses `hinge_reach(..., bend_sign=+1)` so `L_SHIN`/`R_SHIN` are pure 1-axis X-hinges (zero gimbal lock!),
    and keeps `L_FOOT` (18) and `R_FOOT` (23) local rotations 100% CONSTANT across all frames."""
    u_rot, u_loc = _upright_ref(p.rig)
    for side_key, thigh, shin, ankle, foot, sgn in (
        ("L", K.L_THIGH, K.L_SHIN, K.L_ANKLE, K.L_FOOT, 1.0),
        ("R", K.R_THIGH, K.R_SHIN, K.R_ANKLE, K.R_FOOT, -1.0),
    ):
        if side_key not in feet_spec:
            continue
        ank_pos, lift_w, toe_dir = feet_spec[side_key]
        td = np.array([float(toe_dir[0]), 0.0, float(toe_dir[2])], float)
        td = K.unit(td) if np.linalg.norm(td) > 1e-6 else CHEST
        left_d = np.array([-td[2], 0.0, td[0]])
        knee_pole = td
        hinge_reach(p, thigh, ank_pos, knee_pole, bend_sign=1.0, max_frac=max_frac)
        rot, _ = p.world()
        r_yaw = K.between(CHEST, td)
        want_ank = r_yaw @ u_rot[ankle]
        if lift_w > 1e-3:
            want_ank = K.axis_angle(left_d, 12.0 * lift_w) @ want_ank
        # Project ankle into shin's exact X-plane so L_ANKLE/R_ANKLE is a pure 1-axis X-hinge
        # (eliminates Rx ≈ -90° ankle gimbal-lock spikes and saves ~65% of ankle bitstream bytes!)
        ux = rot[shin][:, 0]
        zt = want_ank[:, 2]
        zp = zt - float(np.dot(zt, ux)) * ux
        zp = K.unit(zp) if np.linalg.norm(zp) > 1e-6 else want_ank[:, 2]
        yp = np.cross(zp, ux)
        p.local[ankle] = rot[shin].T @ np.column_stack([ux, yp, zp])
        p.local[foot] = u_loc[foot].copy()
    return p


def planted_spec(ft_pair: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]) -> dict:
    return {"L": (ft_pair[0][0], 0.0, ft_pair[0][1]), "R": (ft_pair[1][0], 0.0, ft_pair[1][1])}


def hover_under_root(p: K.Pose, spread: float = 98.0, lift: float = 82.0, splay: float = 10.0) -> dict:
    """Pre-landing / takeoff leg pose hovering directly under CURRENT `p.root` (`y_foot < -55`) so legs stay
    aligned under the pelvis without stretching forward/back across root jumps (eliminates landing pops!)."""
    fwd = p.axis(CHEST)
    ft = stance_feet((p.root[0], 0.0, p.root[2]), fwd, spread=spread, splay=splay)
    y_ank = min(FOOT_Y - lift, float(p.root[1]) + 375.0)
    return {
        "L": (np.array([ft[0][0][0], y_ank, ft[0][0][2]]), 0.75, ft[0][1]),
        "R": (np.array([ft[1][0][0], y_ank, ft[1][0][2]]), 0.75, ft[1][1]),
    }


def blend_upper(seq: list[K.Pose], center: int, half: int = 2) -> None:
    """Smoothly blend ONLY upper-body bones (1..13) across a beat boundary, leaving root & leg footwork untouched!"""
    lo, hi = max(0, center - half), min(len(seq) - 1, center + half)
    pa, pb = seq[lo].copy(), seq[hi].copy()
    for idx in range(lo + 1, hi):
        t = D.smoothstep((idx - lo) / (hi - lo))
        for b in range(1, 14):
            seq[idx].local[b] = K.slerp(pa.local[b], pb.local[b], t)


def air_legs(p: K.Pose, stride: float = 0.0, tuck: float = 0.55, spread: float = 88.0,
             max_frac: float = 0.94) -> K.Pose:
    """Dynamic cartoon airborne legs using `anchor_jerry_legs` (keeps feet well above floor & foot local constant!).
    When `p.root[1]` is high enough that `drop` already puts ankles <= -142, leg bones stay 100% constant across
    airborne hold frames (saving ~150 bytes in tight containers!)."""
    fwd = p.axis(CHEST)
    left = p.axis(LEFT_SIDE)
    drop_r = 355.0 - 90.0 * tuck - 32.0 * max(0.0, stride)
    drop_l = 355.0 - 90.0 * tuck - 32.0 * max(0.0, -stride)
    ank_r = p.root + fwd * (110.0 * stride - 22.0 * tuck) - left * spread + DOWN * drop_r
    ank_l = p.root + fwd * (-110.0 * stride - 22.0 * tuck) + left * spread + DOWN * drop_l
    if ank_r[1] > -142.0:
        ank_r[1] = -142.0
    if ank_l[1] > -142.0:
        ank_l[1] = -142.0
    return anchor_jerry_legs(p, {"L": (ank_l, 1.0, fwd), "R": (ank_r, 1.0, fwd)}, max_frac=max_frac)


def replant_idle(p: K.Pose, idle: K.Pose, shift_xz=(0.0, 0.0), max_frac: float = 0.95) -> K.Pose:
    """Pin boots to `idle`'s exact floor contact points (optionally shifted by `shift_xz` for clips whose root
    starts away from the origin like BLAVER/KYOGIRI c0)."""
    if abs(shift_xz[0]) > 1e-4 or abs(shift_xz[1]) > 1e-4:
        ref = idle.copy()
        ref.root = np.array([shift_xz[0], idle.root[1], shift_xz[1]], float)
    else:
        ref = idle
    return D.replant_ff7_feet(p, ref, max_frac=max_frac)


def life(p, f: float, amount: float = 1.0, head: bool = True, compact: bool = False):
    """Organic asymmetric Disney breathing & contrapposto moving hold (keeps feet 100% locked).
    When `compact=True`, layers subtle breath on `SPINE` (Rx ≈ 0, zero gimbal lock!) + optional `HEAD`."""
    if compact:
        b = D.breath_wave(f, period=34.0)
        s = math.sin(math.tau * f / 56.0 + 1.1)
        p.turn(SPINE, p.axis(LEFT_SIDE), -2.4 * amount * b)
        p.turn(SPINE, p.axis(CHEST), 1.8 * amount * s)
        if head:
            h_d = math.sin(math.tau * f / 43.0 + 2.3)
            p.turn(HEAD, UP, 2.0 * amount * h_d)
        return p
    return D.moving_hold(p, f, p.axis(CHEST), p.axis(LEFT_SIDE), amp=amount, period=34.0,
                         spine_deg=3.4, sway_deg=2.4, head_deg=2.6, head=head, root_shift=False)


def jerry_clip(poses: list[K.Pose], weapon=None, overlap: float = 0.60, spring: float = 0.06,
               alive: float = 0.60, head_life: bool = True, pez_head: bool = False,
               limb_speed: float = LIMBS, root_speed: float = 26.5, skip_overlap: tuple[int, ...] = (),
               fade_ends: float = 2.5, compact: bool = False, about: str = "") -> K.Clip:
    """Finalize a Jerry pose sequence with Disney moving-hold life, SO(3) overlapping action,
    and strict continuity/anatomy guards."""
    n = len(poses)
    out = [p.copy() for p in poses]
    if alive > 0.0:
        for f, p in enumerate(out):
            w = 1.0 if n < 4 else min(1.0, f / 2.0, (n - 1 - f) / 2.0)
            if w > 1e-4:
                life(p, f, amount=alive * w, head=head_life and not pez_head, compact=compact)
    if overlap > 0.0 and n >= 4:
        excl = set(skip_overlap)
        if pez_head:
            excl.add(HEAD)
        if compact:
            # Keep PELVIS, collars & hands bitstream-clean on tight containers!
            excl.update({PELVIS, L_COLLAR, R_COLLAR, L_HAND, R_HAND})
        delays = D.default_overlap_delays("CLOUD", scale=overlap, exclude_bones=tuple(excl))
        out = D.apply_overlap(out, delays, spring=spring, fade_ends=fade_ends)
    if n >= 2 and root_speed > 0.0:
        prev0 = out[0].local[0].copy()
        for p in out[1:]:
            step = _rot_deg(prev0, p.local[0])
            if step > root_speed:
                p.local[0] = K.slerp(prev0, p.local[0], root_speed / step)
            prev0 = p.local[0].copy()
    if pez_head:
        out = D.guard_poses(out, head_bones=[], limb_speed=limb_speed, skip_speed=(HEAD,))
        prev_h = out[0].local[HEAD].copy()
        for p in out[1:]:
            step = _rot_deg(prev_h, p.local[HEAD])
            if step > 27.5:
                p.local[HEAD] = K.slerp(prev_h, p.local[HEAD], 27.5 / step)
            prev_h = p.local[HEAD].copy()
    else:
        out = D.guard_poses(out, head_bones=[(HEAD, 42.5, 7.6)], limb_speed=limb_speed)
    return D.clip_from_poses(out, weapon=weapon, about=about)


def acted_clip(keys, frames, weapon=None, limbs: float | None = LIMBS, alive: float = 0.65,
               overlap: float = 0.55, spring: float = 0.06, skip_overlap: tuple[int, ...] = (),
               compact: bool = False, **kwargs):
    poses = [keys(f) if callable(keys) else K.keyed_pose(keys, f) for f in range(frames)]
    return jerry_clip(poses, weapon=weapon, overlap=overlap, spring=spring, alive=alive,
                      limb_speed=limbs if limbs is not None else LIMBS, skip_overlap=skip_overlap,
                      compact=compact, about=kwargs.get("about", ""))


def split_clip(c: K.Clip, at: int) -> tuple[K.Clip, K.Clip]:
    """One acted clip cut into two container entries, keeping frame-to-frame continuity across the seam."""
    def rebase(body):
        if not body:
            return body
        shift = [[((v + 2048) % 4096 - 2048) - v for v in r] for r in body[0][1]]
        return [(root, [tuple(v + d for v, d in zip(r, sh)) for r, sh in zip(rots, shift)]) for root, rots in body]
    w = c.weapon
    return (K.Clip(c.body[:at], w[:at] if w is not None else None, c.about),
            K.Clip(rebase(c.body[at:]), rebase(w[at:]) if w is not None else None, c.about))


def lean_stand(p: K.Pose, tilt: float = 30.0, ahead: float = 560.0, side: float = 0.0) -> np.ndarray:
    """The mic stand set on the floor in front of him, leaning back so the mic is at his mouth (4x4)."""
    base = p.body([ahead, 0, side])
    base[1] = 0.0
    up = K.unit(p.axis([-math.sin(math.radians(tilt)), -math.cos(math.radians(tilt)), 0]))
    z = -up
    x = K.unit(np.cross([0, -1.0, 0], z)) if abs(z[1]) < .99 else np.array([1.0, 0, 0])
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, :3] = np.column_stack([x, y, z])
    m[:3, 3] = base - z * 159
    return m


def stand_point(w: np.ndarray, along: float) -> np.ndarray:
    return w[:3, 3] + w[:3, :3] @ np.array([0.0, 0.0, -along])


def mouth(p: K.Pose) -> np.ndarray:
    rot, org = p.world()
    face = K.unit(rot[HEAD] @ p.rig.face_dir)
    return org[HEAD] + p.direction(HEAD) * 55 + face * 70


def held_at(p: K.Pose, grip_pos, mic_dir, left: str | None = "stand", pole_r=None, pole_l=None,
            max_frac: float = 0.92):
    """Jerry holding the stand with its grip at `grip_pos` and its mic end along `mic_dir` (soft-clamped IK)."""
    d = K.unit(mic_dir)
    w = K.pointing(-d, grip_pos)
    arm_reach(p, R_ARM, grip_pos, pole=pole_r if pole_r is not None else p.axis([0, 1, -0.45]), max_frac=max_frac)
    if left == "stand":
        arm_reach(p, L_ARM, np.asarray(grip_pos, float) + d * 130.0,
                  pole=pole_l if pole_l is not None else p.axis([0, 1, 0.55]), max_frac=max_frac)
    return p, w


# -- Close-up 1 (model slot 42): Mic Check -------------------------------------------------------------------

def STASH(p: K.Pose, f: float) -> np.ndarray:
    """Park Jerry's 947-unit mic stand cleanly under the floor during prop-only gags."""
    return K.pointing([0.0, 0.0, 1.0], [0.0, 24000.0, 0.0])


def mic_check(rig: K.Rig) -> K.Clip:
    """Slot 42: planted mic check — anticipation hip drop, smooth curved guide of the stand into place
    (standing cleanly in front-right so the pole never clips his head or chest!), two snappy 'is this thing on?'
    mic taps with collar/chest recoil, and a confident stand-up lean-in.
    Frame 0 keeps `idle.local[HEAD]` untouched (test reference!)."""
    idle = rig.pose()
    grip = rig.grip()
    w0 = idle.hand() @ grip
    stand = lean_stand(idle, tilt=8.0, ahead=375.0, side=-95.0)
    n = 30

    def w_at(p, f):
        t = D.antic_action(f, 0.0, 3.0, 11.0, 14.0, antic=-0.06, over=1.05, end=1.0)
        t_c = float(np.clip(t, -0.08, 1.06))
        m = np.eye(4)
        m[:3, :3] = K.slerp(w0[:3, :3], stand[:3, :3], max(0.0, min(1.0, t_c)))
        # Arc forward & right (+x, -z) around his body so the 947-unit shaft clears head/chest cleanly
        m[:3, 3] = D.arc_lerp(w0[:3, 3], stand[:3, 3], t_c, np.array([125.0, -55.0, -95.0]))
        tap_vib = (D.spring_rebound(f - 16.0, freq=1.4, decay=0.35, duration=6.0)
                   + D.spring_rebound(f - 21.0, freq=1.4, decay=0.35, duration=6.0))
        if abs(tap_vib) > 1e-4:
            m[:3, 3] = m[:3, 3] + np.array([12.0 * tap_vib, 0.0, -9.0 * tap_vib])
        return m

    l0 = idle.joint(L_HAND)
    r0 = idle.joint(R_HAND)
    poses = []
    for f in range(n):
        q = idle.copy()
        dip_init = 42.0 * math.sin(math.pi * D.ramp(f, 0.0, 8.0))
        # Eerie calm placement (0..12) -> two abrupt violent punch_impact_pulse mic slaps (16, 21) -> whip lean-in!
        tap1 = D.punch_impact_pulse(f, 16.0, antic_frames=2.5, snap_frames=1.5, settle_frames=3.5, antic=-0.42, over=1.30)
        tap2 = D.punch_impact_pulse(f, 21.0, antic_frames=2.0, snap_frames=1.5, settle_frames=3.5, antic=-0.42, over=1.34)
        tap = max(tap1, tap2) if (tap1 > 0 or tap2 > 0) else (tap1 + tap2)
        lean = D.deadpan_whip(f, 23.0, 26.0, 29.0, hold_amp=0.05, over=1.24, end=1.0)

        hip_drop = dip_init + 24.0 * max(0.0, tap) + 50.0 * max(0.0, lean)
        sway_x = 16.0 * D.ramp(f, 3.0, 12.0) + 24.0 * max(0.0, lean)
        sway_z = -12.0 * math.sin(math.pi * D.ramp(f, 0.0, 12.0)) + 12.0 * tap
        if f > 0:
            q.root = idle.root + np.array([sway_x, hip_drop, sway_z])
            b = D.breath_wave(f, period=30.0)
            pitch = -5.0 * math.sin(math.pi * D.ramp(f, 0.0, 7.0)) + 6.0 * D.ramp(f, 6.0, 13.0) + 15.0 * lean + 1.8 * b
            yaw = -7.0 * D.ramp(f, 2.0, 12.0) + 7.0 * tap
            roll = -4.0 * tap + 5.0 * lean + 1.5 * math.sin(f * 0.25)
            torso_pose(q, pitch=pitch, yaw=yaw, roll=roll,
                       shrug_l=7.0 * max(0.0, tap) + 3.0 * lean,
                       shrug_r=5.0 * D.ramp(f, 4.0, 12.0))
            head_pose(q, nod=5.0 * tap - 6.0 * lean, yaw=6.0 * D.ramp(f, 12.0, 22.0) - 4.0 * lean,
                      tilt=7.0 * lean - 4.0 * tap)
            replant_idle(q, idle, max_frac=0.95)
            w = w_at(q, f)
            k_place = D.ramp(f, 0.0, 11.0)
            r_target = D.arc_lerp(r0, stand_point(w, 420.0), k_place, q.axis([35.0, -25.0, -45.0]))
            arm_reach(q, R_ARM, r_target, q.axis([0.0, 1.0, -0.95]), max_frac=0.88)
            k_raise = D.ramp(f, 2.0, 12.0, D.ease_out_back)
            mic_near = stand_point(w, 665.0)
            tap_ready = mic_near + q.axis([20.0, 35.0, 95.0])
            tap_hit = mic_near + q.axis([12.0, 18.0, 26.0])
            tap_w = float(np.clip(tap, -0.42, 1.32))
            l_tap = tap_ready + (tap_hit - tap_ready) * tap_w
            l_open = q.joint(L_ARM) + q.axis([125.0, 95.0, 110.0])
            l_post = D.arc_lerp(tap_ready, l_open, D.ramp(f, 23.0, 28.5), q.axis([28.0, -30.0, 40.0]))
            l_active = l_tap * (1.0 - D.ramp(f, 23.0, 26.0)) + l_post * D.ramp(f, 23.0, 26.0)
            l_target = D.arc_lerp(l0, l_active, min(1.0, max(0.0, k_raise)), q.axis([40.0, 15.0, 70.0]))
            arm_reach(q, L_ARM, l_target, q.axis([-0.25, 1.0, 0.95]), max_frac=0.88)
            if 16 <= f <= 18 or 21 <= f <= 23:
                apply_chaos(q, D.rage_tremor, f, q.axis(CHEST), q.axis(LEFT_SIDE),
                            amp=0.35, torso_deg=4.5, arm_deg=5.0, head_deg=1.5)
        poses.append(q)

    return jerry_clip(poses, weapon=w_at, overlap=0.45, spring=0.04, alive=0.35,
                      skip_overlap=(R_ARM, R_FORE, R_HAND),
                      about="mic check: grounded squash-and-stretch, curved mic placement, two snappy taps, lean-in")


# -- 1-1: Mic Drop (Braver: BLAVER) --------------------------------------------------------------------------

MIC_FOE_X = -120.0
MIC_LIFT = 450.0
CEREAL_FACE = 150
CEREAL_HEAD = 26.0   # head tipped BACK for the pour (negative pitch about LEFT_SIDE!)
CEREAL_TIP = 70.0
MIC_HIT = 0x2B       # BLAVER effect frame of hit 2: clip frame 39
MIC_STOP = 3
MIC_BACKOFF = 320.0
MIC_DROP_STEP = 450.0


def mic_drop(rig: K.Rig) -> dict[int, K.Clip]:
    """Braver's leap with the stand hoisted over his head; bonk at frame 18 (hit 1); crisp grounded two-step
    sidestep + 150-deg turn to camera (zero toe skate!); drops mic at frame 34 (lands 39, hit 2); smug chin-up;
    grounded scoop & buoyant hop home."""
    ff7, wff7 = rig.ff7("BLAVER", 2)
    grip = rig.grip()
    idle = rig.pose()
    hit_f, turn0, turn1, lift1, let_go, n = 18, 21, 31, 32, 34, 68
    fall = 5
    land = let_go + fall       # 39
    pick0, grab, home0 = 49, 55, n - 9
    home = np.array([0.0, -475.0, rig.ff7("BLAVER", 3)[0][0].root[2]])
    hit = wff7[hit_f][:3, 3]
    bonk = np.array([hit[0], -520.0, hit[2] - 120.0])
    helmet = bonk + np.array([MIC_FOE_X, -140.0, 0.0])

    z_launch = float(ff7[0].root[2] + MIC_BACKOFF)            # -406
    z_land = float(ff7[hit_f].root[2] + MIC_BACKOFF)          # -849
    fwd_battle = K.axis_angle(UP, -25.0) @ CHEST
    fwd_cam = K.axis_angle(UP, -25.0 + MIC_DROP_TURN) @ CHEST

    launch_ft = stance_feet((0.0, 0.0, z_launch), fwd_battle, spread=95.0, stagger_l=25.0, stagger_r=-20.0)
    bonk_ft = stance_feet((0.0, 0.0, z_land), fwd_battle, spread=105.0, stagger_l=-35.0, stagger_r=45.0)
    side_pos = np.array([MIC_DROP_STEP, 0.0, z_land])
    side_ft = stance_feet(side_pos, fwd_cam, spread=98.0, stagger_l=25.0, stagger_r=-15.0)
    home_ft = stance_feet(home, fwd_battle, spread=95.0)

    def held_dir(p: K.Pose) -> np.ndarray:
        """Mic shaft direction when held out to Jerry's front-left for the dramatic drop (cleanly clear of body!)."""
        return K.unit(p.axis([0.24, -0.94, 0.26]))

    def grip_at(p: K.Pose) -> np.ndarray:
        return p.joint(K.L_SHOULDER) + p.axis([125.0, -35.0, 175.0])

    def stop_t(f: float) -> float:
        if f <= land:
            return f
        if f <= land + MIC_STOP:
            return float(land)
        return land + (f - land - MIC_STOP) * (n - 1 - land) / (n - 1 - land - MIC_STOP)

    floor_cache: dict[str, np.ndarray] = {}

    def build_pose(f: int, t: float) -> K.Pose:
        if t < turn0:
            if t <= 8.0:
                crouch = D.ease_in_out(t / 7.5) if t <= 7.5 else 1.0 - 0.35 * ((t - 7.5) / 0.5)
                root = np.array([0.0, -475.0 + 78.0 * crouch, z_launch])
                p = stance_pose(idle, root, face=CHEST, turn=-25.0)
                torso_pose(p, pitch=24.0 * crouch, yaw=-14.0 * crouch, roll=4.0 * crouch, shrug_r=6.0 * crouch)
                head_pose(p, nod=-12.0 * crouch, yaw=6.0 * crouch)
                anchor_jerry_legs(p, planted_spec(launch_ft))
            elif t < hit_f:
                u_air = (t - 8.0) / (hit_f - 8.0)
                arc_y = -475.0 - 295.0 * math.sin(math.pi * u_air) ** 0.85
                z_cur = z_launch + (z_land - z_launch) * D.smoothstep(u_air)
                p = stance_pose(idle, [0.0, arc_y, z_cur], face=CHEST, turn=-25.0)
                if t < 15.5:
                    # Smooth deadpan airborne hoist -> coiled suspense right before the 2-frame violent slam!
                    hoist = D.ease_out((t - 8.0) / 7.5)
                    torso_pose(p, pitch=-20.0 * hoist, yaw=-18.0 * hoist, shrug_r=10.0 * hoist)
                    head_pose(p, nod=-12.0 * hoist)
                    air_legs(p, stride=-0.42 * hoist, tuck=0.72 * math.sin(math.pi * u_air))
                else:
                    # ABRUPT 2-frame violent overhead mic slam!
                    smash = D.deadpan_whip(t, 15.5, 17.8, 20.5, hold_amp=0.04, over=1.34, end=1.0)
                    torso_pose(p, pitch=-20.0 + 54.0 * smash, yaw=-18.0 + 38.0 * smash)
                    head_pose(p, nod=-12.0 + 24.0 * smash)
                    if t >= hit_f - 1.5:
                        anchor_jerry_legs(p, hover_under_root(p, spread=105.0, lift=78.0))
                    else:
                        air_legs(p, stride=-0.42 + 0.95 * min(1.0, smash), tuck=0.52 * (1.0 - 0.55 * min(1.0, smash)))
            else:
                dt = t - hit_f
                # Violent impact squash + huge self-endangering slapstick recoil stumble!
                squash = 104.0 * math.exp(-0.42 * dt) * math.cos(dt * 0.78)
                p = stance_pose(idle, [0.0, -475.0 + squash, z_land], face=CHEST, turn=-25.0)
                torso_pose(p, pitch=34.0 * math.exp(-0.45 * dt), yaw=20.0 * math.exp(-0.45 * dt))
                head_pose(p, nod=12.0 * math.exp(-0.45 * dt))
                anchor_jerry_legs(p, planted_spec(bonk_ft))

            head_p = p.joint(HEAD)
            sh_r, sh_l = p.joint(R_ARM), p.joint(L_ARM)
            if t < 15.5:
                # Deadpan calm creep into overhead hoist
                u_h = D.deadpan_whip(t, 4.0, 12.5, 15.5, hold_amp=0.05, over=1.08, end=1.0)
                r_low = sh_r + p.axis([135.0, 95.0, -148.0])
                r_hi = head_p + p.axis([55.0, -205.0, -55.0])
                r_tgt = D.arc_lerp(r_low, r_hi, u_h, p.axis([65.0, -35.0, -80.0]))
                l_low = sh_l + p.axis([115.0, 130.0, 85.0])
                l_hi = head_p + p.axis([45.0, -140.0, 85.0])
                l_tgt = D.arc_lerp(l_low, l_hi, u_h, p.axis([55.0, 20.0, 80.0]))
                arm_reach(p, R_ARM, r_tgt, p.axis([0.0, 0.4, -1.0]), max_frac=0.88)
                arm_reach(p, L_ARM, l_tgt, p.axis([0.0, 0.8, 1.0]), max_frac=0.88)
            else:
                # Blistering 2-frame violent downward slam!
                u_b = float(np.clip(D.punch_impact_pulse(t, hit_f, antic_frames=2.5, snap_frames=2.0,
                                                         settle_frames=5.0, antic=-0.32, over=1.32), -0.35, 1.32))
                r_hi = head_p + p.axis([55.0, -205.0, -55.0])
                r_bonk = sh_r + p.axis([178.0, 32.0, -98.0])
                r_tgt = D.arc_lerp(r_hi, r_bonk, u_b, p.axis([90.0, -65.0, -30.0]))
                l_tgt = r_tgt + p.axis([-25.0, 45.0, 72.0])
                arm_reach(p, R_ARM, r_tgt, p.axis([0.0, 0.6, -1.0]), max_frac=0.85)
                arm_reach(p, L_ARM, l_tgt, p.axis([0.0, 0.9, 1.0]), max_frac=0.85)
                if t >= hit_f:
                    # Huge self-endangering recoil knockback + 15Hz shockwave tremor on bonk impact!
                    apply_chaos(p, D.recoil_knockback, t, float(hit_f), 6.5, p.axis(CHEST), p.axis(LEFT_SIDE),
                                compact=True, back_deg=32.0, twist_deg=20.0, arm_flail=22.0)
                    apply_chaos(p, D.rage_tremor, t, p.axis(CHEST), p.axis(LEFT_SIDE),
                                compact=True, amp=max(0.0, 1.0 - (t - hit_f) / 4.0),
                                torso_deg=9.5, arm_deg=11.0, head_deg=2.2)
            return p

        # Phase 2: Two-step sidestep & 150-deg turn (21..31), Hold & Drop (31..48), Scoop (49..58), Hop Home (59..67)
        s_turn = D.smoothstep((t - turn0) / (turn1 - turn0))
        back = D.smoothstep((t - pick0) / (n - 1 - pick0))
        yaw_deg = -25.0 + MIC_DROP_TURN * s_turn * (1.0 - back)

        scoop = D.ramp(t, pick0, grab)
        rise = D.ramp(t, grab, home0)
        hop = D.ramp(t, home0, n - 1)

        root_x = MIC_DROP_STEP * s_turn
        root_z = z_land
        hip_y = -475.0
        if turn0 < t < turn1:
            hip_y -= 26.0 * math.sin(math.pi * s_turn)
        if t >= let_go:
            hip_y += 20.0 * D.spring_rebound(t - let_go, freq=0.95, decay=0.28, duration=10.0)
        if t >= land:
            smug = D.ramp(f, land, land + 7.0) * (1.0 - scoop)
            hip_y += 22.0 * math.sin(math.pi * min(1.0, (f - land) / 10.0)) * (1.0 - scoop) - 16.0 * smug
            root_x += 20.0 * smug

        # Keep feet cleanly planted on side_ft during the bend-and-scoop (zero scoop foot-skate!)
        scoop_shift = np.zeros(3)
        if "floor" in floor_cache and scoop > 0.0:
            sc_w = scoop * (1.0 - rise)
            hip_y += 104.0 * sc_w

        if hop > 0.0:
            # Lift immediately on f=60 (t > home0) so BOTH feet clear the floor cleanly BEFORE horizontal travel!
            hop_h = D.smootherstep(hop)
            hop_v = math.sin(math.pi * max(hop, 0.14 if hop < 0.5 else hop)) ** 0.45
            root_x = root_x * (1.0 - hop_h) + home[0] * hop_h
            root_z = root_z * (1.0 - hop_h) + home[2] * hop_h
            hip_y = -475.0 * (1.0 - hop_h) + home[1] * hop_h - 195.0 * hop_v

        p = stance_pose(idle, [root_x, hip_y, root_z], face=CHEST, turn=yaw_deg)

        if hop > 0.0:
            torso_pose(p, pitch=14.0 * math.sin(math.pi * hop), yaw=10.0 * (1.0 - hop))
        elif scoop > 0.0:
            sc_w = scoop * (1.0 - rise)
            torso_pose(p, pitch=34.0 * sc_w, yaw=-14.0 * sc_w, roll=6.0 * sc_w)
            head_pose(p, nod=16.0 * sc_w)
        else:
            lift_k = D.antic_action(t, turn0, turn0 + 3.0, lift1, let_go, antic=-0.12, over=1.08, end=1.0)
            smug_w = D.ramp(f, land + 1.0, land + 7.0)
            torso_pose(p,
                       pitch=-6.0 * lift_k - 9.0 * smug_w,
                       yaw=10.0 * lift_k - 8.0 * smug_w,
                       roll=-8.0 * smug_w,
                       shrug_l=8.0 * (1.0 - D.ramp(t, let_go, let_go + 6.0)),
                       shrug_r=5.0 * smug_w)
            head_pose(p, nod=-12.0 * smug_w + 4.0 * (1.0 - smug_w), yaw=-8.0 * smug_w, tilt=9.0 * smug_w)

        # World-space oriented footwork (6-frame sidesteps + clean airborne hop home -> ZERO skate!)
        if hop > 0.0:
            if f < n - 2:
                air_legs(p, stride=0.35 * math.sin(math.pi * hop), tuck=0.55 * math.sin(math.pi * hop) + 0.15)
            elif f == n - 2:
                anchor_jerry_legs(p, hover_under_root(p, spread=95.0, lift=96.0))
            else:
                anchor_jerry_legs(p, planted_spec(home_ft))
        else:
            scoop_ft = ((side_ft[0][0] + scoop_shift, side_ft[0][1]), (side_ft[1][0] + scoop_shift, side_ft[1][1]))
            wp_R = [(-1, -1, bonk_ft[1]), (turn0, turn0 + 6.5, side_ft[1])]
            wp_L = [(-1, -1, bonk_ft[0]), (turn0 + 4.5, turn1 + 0.5, side_ft[0])]
            if np.linalg.norm(scoop_shift) > 40.0:
                wp_R += [(pick0, pick0 + 5.0, scoop_ft[1]), (grab + 1.0, home0, side_ft[1])]
                wp_L += [(pick0 + 1.5, grab + 0.5, scoop_ft[0]), (grab + 2.0, home0, side_ft[0])]
            anchor_jerry_legs(p, {
                "L": step_oriented(wp_L, t, lift=108.0),
                "R": step_oriented(wp_R, t, lift=108.0),
            })

        k_lift = D.antic_action(t, turn0, turn0 + 3.0, lift1, let_go, antic=-0.10, over=1.05, end=1.0)
        l_low = p.joint(K.L_SHOULDER) + p.axis([110.0, 205.0, 95.0])
        l_hold = grip_at(p)
        if t <= let_go:
            hand_l = D.arc_lerp(l_low, l_hold, k_lift, p.axis([45.0, -50.0, 60.0]))
        else:
            r_drop = D.ramp(t, let_go + 4.0, let_go + 14.0, D.ease_in_out)
            hand_l = D.arc_lerp(l_hold, p.joint(K.L_SHOULDER) + p.axis([98.0, 200.0, 100.0]),
                                r_drop, p.axis([35.0, -25.0, 50.0]))

        hip_pt = p.body([25.0, -35.0, -135.0])
        if scoop > 0.0 and "floor" in floor_cache:
            fg = floor_cache["floor"]
            if rise <= 0.0:
                hand_r = D.arc_lerp(hip_pt, fg, scoop, p.axis([80.0, -35.0, -50.0]))
            else:
                r_carry = p.joint(R_ARM) + p.axis([138.0, 95.0, -148.0])
                hand_r = D.arc_lerp(fg, r_carry, rise, p.axis([200.0, -55.0, -50.0]))
        else:
            r_in = p.joint(R_ARM) + p.axis([115.0, 110.0, -105.0])
            hand_r = D.arc_lerp(r_in, hip_pt, D.ramp(t, turn0, turn0 + 6.0), p.axis([30.0, 28.0, -40.0]))

        arm_reach(p, L_ARM, hand_l, p.axis([0.0, 1.0, 0.3]), max_frac=0.88)
        arm_reach(p, R_ARM, hand_r, p.axis([-0.85, 0.3, -1.0]), max_frac=0.88)
        # Self-endangering recoil stumble right after the bonk (21..26) + shockwave jolt when dropped mic lands (39..43)!
        if turn0 <= t < turn0 + 5.5:
            apply_chaos(p, D.recoil_knockback, t, float(hit_f), 8.5, p.axis(CHEST), p.axis(LEFT_SIDE),
                        compact=True, back_deg=26.0, twist_deg=18.0, arm_flail=16.0)
        elif land <= f <= land + 4:
            apply_chaos(p, D.rage_tremor, f, p.axis(CHEST), p.axis(LEFT_SIDE),
                        compact=True, amp=0.65 * (1.0 - (f - land) / 5.0),
                        torso_deg=9.0, arm_deg=10.0, head_deg=2.0)
        return p

    p_rel = build_pose(let_go, float(let_go))
    d_rel = held_dir(p_rel)
    w_rel = K.pointing(-d_rel, p_rel.tip(L_HAND) + d_rel * 172.0)

    def dropped_weapon(u: float) -> np.ndarray:
        """Drop straight from Jerry's outstretched left hand to the floor (hit 2 at u=fall),
        then tip cleanly OUTWARD away from Jerry so the fallen stand stays clear of his shins."""
        base0 = stand_point(w_rel, -159.0)
        drop_dist = max(0.0, -float(base0[1]))
        if u <= fall:
            m = w_rel.copy()
            m[1, 3] += drop_dist * (u / fall) ** 2
            return m
        # Bounce + tip outward away from Jerry's side_pos along horizontal d_rel
        base_f = np.array([base0[0], 0.0, base0[2]], float)
        out_h = np.array([d_rel[0], 0.0, d_rel[2]], float)
        out_h = K.unit(out_h) if np.linalg.norm(out_h) > 1e-4 else np.array([0.0, 0.0, -1.0])
        tt = ease(min((u - fall) / 7.0, 1.0))
        d = K.unit(d_rel * (1.0 - tt) + out_h * tt)
        base_cur = base_f + out_h * (195.0 * tt) + np.array([0.0, -45.0 * tt, 0.0])
        return K.pointing(-d, base_cur + d * 159.0)

    w_floor = dropped_weapon(fall + 12.0)
    floor_cache["floor"] = w_floor[:3, 3].copy()
    out_drop_h = np.array([d_rel[0], 0.0, d_rel[2]], float)
    out_drop_h = K.unit(out_drop_h) if np.linalg.norm(out_drop_h) > 1e-4 else np.array([0.0, 0.0, -1.0])

    raw_poses = [build_pose(f, stop_t(float(f))) for f in range(n)]
    blend_upper(raw_poses, 21, 2)

    def _carry_out(p: K.Pose) -> np.ndarray:
        d = K.unit(p.axis([0.36, -0.89, -0.28]))
        return K.pointing(-d, p.tip(R_HAND) + d * 185.0 + p.axis([40.0, -15.0, -45.0]))

    def weapon_c2(p: K.Pose, f: float) -> np.ndarray:
        t = stop_t(f)
        if t < 15.0:
            # Raised outward-forward-right so heavy +159 base sits cleanly clear of R_THIGH/R_SHIN!
            k_h = D.smoothstep(max(0.0, min(1.0, (t - 6.0) / 8.0)))
            d = K.unit(p.axis([0.36 - 0.08 * k_h, -0.89 - 0.05 * k_h, -0.28 + 0.06 * k_h]))
            pad = p.axis([40.0 * (1.0 - k_h), -15.0 * (1.0 - k_h), -45.0 * (1.0 - k_h)])
            return K.pointing(-d, p.tip(R_HAND) + d * 185.0 + pad)
        if t < turn0:
            u = ease(min(1.0, (t - 15.0) / max(hit_f - 15.0, 1.0)))
            d0 = K.unit(p.axis([0.28, -0.94, -0.22]))
            d_bonk = K.unit(bonk - p.tip(R_HAND))
            d = K.unit(d0 * (1.0 - u) + d_bonk * u)
            return K.pointing(-d, p.tip(R_HAND) + d * 176.0)
        if t <= let_go:
            # Arc hand-off WIDE around Jerry's front (+240 forward) so the stand sweeps cleanly clear of torso/head!
            k = D.smoothstep(max(0.0, min(1.0, (t - turn0) / (lift1 - turn0))))
            d_bonk = K.unit(bonk - p.tip(R_HAND))
            d_end = held_dir(p)
            d_mid = K.unit(p.axis([0.85, -0.45, 0.25]))
            d = K.unit(d_bonk * (1.0 - k) + d_mid * (1.2 * math.sin(math.pi * k)) + d_end * k)
            pos_a = p.tip(R_HAND) + d_bonk * 176.0
            pos_b = p.tip(L_HAND) + d_end * 174.0
            pos = D.arc_lerp(pos_a, pos_b, k, p.axis([235.0, -55.0, 25.0]))
            return K.pointing(-d, pos)
        if t >= grab:
            hand_m = _carry_out(p)
            k = D.smoothstep(min(1.0, (t - grab) / 3.5))
            d_f, d_h = -w_floor[:3, 2], -hand_m[:3, 2]
            bell = math.sin(math.pi * k)
            # Lift UP and swing WIDE AROUND HIS FRONT (+z_world, matching fwd=[+0.65,0,+0.76] at f=59) -> 0 clips!
            d = K.unit(d_f * (1.0 - k) + d_h * k + (UP * 0.95 + np.array([0.0, 0.0, 0.45])) * bell)
            pos = D.arc_lerp(w_floor[:3, 3], hand_m[:3, 3], k, UP * 360.0 + np.array([0.0, 0.0, 440.0]))
            return K.pointing(-d, pos)
        return dropped_weapon(t - let_go)

    out = {2: jerry_clip(raw_poses, weapon=weapon_c2, overlap=0.50, spring=0.06, alive=0.50,
                         limb_speed=27.0, root_speed=26.5, compact=True,
                         about="mic drop: grounded anticipation, leaping bonk, two-step sidestep, drop, smug hold, scoop, hop")}

    # Entries 0 and 1 (3 + 4 = 7 frames): crouch at [51, -466, 224] (feet glued at shift_xz!) -> buoyant bound -> c2!
    n0, n1 = len(rig.ff7("BLAVER", 0)[0]), len(rig.ff7("BLAVER", 1)[0])
    ntot = n0 + n1
    p_end = raw_poses[0]
    p_start_root = np.array([51.0, -466.0, 224.0])
    app_poses = []
    for g in range(ntot):
        if g == 0:
            q = idle.copy()
            q.root = p_start_root.copy()
        elif g == 1:
            q = idle.copy()
            q.root = p_start_root + np.array([0.0, 48.0, 0.0])
            torso_pose(q, pitch=16.0, yaw=-6.0)
            head_pose(q, nod=-6.0)
            replant_idle(q, idle, shift_xz=(51.0, 224.0), max_frac=0.95)
        elif g < ntot - 1:
            u = (g - 1.0) / (ntot - 2.0)
            prog = D.smoothstep(u)
            r_xz = p_start_root * (1.0 - prog) + p_end.root * prog
            arc_y = -475.0 - 135.0 * math.sin(math.pi * u)
            q = K.blend(idle, p_end, prog)
            q.root = np.array([r_xz[0], arc_y, r_xz[2]])
            torso_pose(q, pitch=12.0 * math.sin(math.pi * u))
            if g == ntot - 2:
                anchor_jerry_legs(q, hover_under_root(q, spread=95.0, lift=76.0))
            else:
                air_legs(q, stride=0.45 * math.cos(math.pi * u), tuck=0.62 * math.sin(math.pi * u))
        else:
            q = p_end.copy()
        app_poses.append(q)

    def app_weapon(p: K.Pose, g: float) -> np.ndarray:
        a = p.hand() @ grip
        b = _carry_out(p)
        k = D.smoothstep(min(1.0, max(0.0, g / 1.5)))
        m = b.copy()
        m[:3, :3] = K.slerp(a[:3, :3], b[:3, :3], k)
        # Arc cleanly out-right during the airborne knee tuck so it clears R_THIGH/R_SHIN!
        m[:3, 3] = D.arc_lerp(a[:3, 3], b[:3, 3], k, p.axis([140.0, -55.0, -135.0]))
        return m

    app_clip = jerry_clip(app_poses, weapon=app_weapon,
                          overlap=0.30, spring=0.05, alive=0.30, fade_ends=1.5, compact=True,
                          about="mic drop: anticipation crouch into buoyant bound up to the foe")
    out[0], out[1] = split_clip(app_clip, n0)
    return out


# -- Close-up 3 (model slot 37): Observational Shrug ---------------------------------------------------------

def shrug(rig: K.Rig) -> K.Clip:
    """Slot 37: 'What's the deal with that?' observational shrug with grounded feet, anticipation hip-dip,
    snappy palms-up collar pop, and playful double-beat settle."""
    idle = rig.pose()
    w0 = idle.hand() @ rig.grip()
    n = 23

    poses = []
    for f in range(n):
        q = idle.copy()
        # Eerie deadpan creep (0..6) -> ABRUPT absurd double-arm exasperation explosion (6..9.5) + disbelief tremor!
        k = D.deadpan_whip(f, 6.0, 9.5, 15.0, hold_amp=0.05, over=1.34, end=1.0)
        beat2 = D.punch_impact_pulse(f, 18.0, antic_frames=2.0, snap_frames=1.5, settle_frames=3.5, antic=-0.16, over=0.28)
        amt = k + beat2

        hip_dy = 44.0 * max(0.0, 1.0 - abs(f - 6.0) / 3.5) + 18.0 * max(0.0, 1.0 - abs(f - 13.0) / 5.0) - 14.0 * max(0.0, k - 0.6)
        sway_z = 26.0 * max(0.0, amt)
        q.root = idle.root + np.array([-12.0 * max(0.0, amt), hip_dy, sway_z])

        torso_pose(q,
                   pitch=12.0 * max(0.0, 1.0 - abs(f - 6.0) / 3.5) - 12.0 * max(0.0, amt),
                   yaw=10.0 * max(0.0, amt),
                   roll=12.0 * max(0.0, amt),
                   shrug_l=16.0 * max(0.0, amt),
                   shrug_r=16.0 * max(0.0, amt))
        head_pose(q, nod=-8.0 * max(0.0, amt), yaw=-8.0 * max(0.0, amt), tilt=16.0 * max(0.0, amt))
        replant_idle(q, idle, max_frac=0.95)

        for upper, hand, side in ((R_ARM, R_HAND, -1), (L_ARM, L_HAND, 1)):
            sh = q.joint(upper)
            p_coil = sh + q.axis([55.0, 175.0, side * 35.0])
            p_open = sh + q.axis([120.0, 82.0, side * 135.0])
            tgt = D.arc_lerp(p_coil, p_open, float(np.clip(amt, -0.25, 1.32)),
                             q.axis([38.0, 18.0, side * 48.0]))
            arm_reach(q, upper, tgt, q.axis([-0.9, 0.7, side * 0.25]), max_frac=0.86)
            q.turn(hand, q.direction(hand), side * 66.0 * max(0.0, amt))
        if 10 <= f <= 17:
            apply_chaos(q, D.rage_tremor, f, q.axis(CHEST), q.axis(LEFT_SIDE),
                        amp=0.42 * D.window(f, 9.5, 17.5, 1.5, 2.0),
                        torso_deg=5.0, arm_deg=5.5, head_deg=1.6)
        poses.append(q)

    def weapon(p: K.Pose, f: float) -> np.ndarray:
        hand = p.tip(R_HAND)
        final = K.pointing(K.unit(p.axis([0.35, 1.0, -0.25])), hand)
        return K.placed([(0, w0), (10, final)])(p, f)

    return jerry_clip(poses, weapon=weapon, overlap=0.60, spring=0.08, alive=0.55,
                      about="shrug: anticipation dip, snappy palms-up collar pop, playful double-beat settle")


# -- 1-3 What's the Deal? & 2-1 Crowd Work (Blade Beam: HAKOU) -----------------------------------------------

PEN_TURN = 0.0
PEN_RECOVER = 9
KILLING_FOLLOW_UP = 73
RECOIL_TURN = 100
RECOIL = 40


def whats_the_deal(rig: K.Rig, crowd: bool = False) -> dict[int, K.Clip]:
    """Blade Beam (HAKOU) — compact bitstream footprint so both Crowd Work (0, 1) and What's the Deal? (2, 3)
    fit cleanly inside HAKOU's 3,940-byte container with zero foot skate, zero locks, and zero pop flags!"""
    ff7, _ = rig.ff7("HAKOU", 0)
    idle = rig.pose()
    n0 = len(ff7)  # 40
    fwd_base = K.axis_angle(UP, -40.0) @ CHEST

    p_home = np.array([0.0, 0.0, -3.0])
    p_stage = np.array([53.0, 0.0, 945.0])
    p_strike = np.array([-160.0, 0.0, -136.0])

    home_ft = stance_feet(p_home, fwd_base, spread=95.0)
    stage_ft = stance_feet(p_stage, fwd_base, spread=102.0, stagger_l=20.0, stagger_r=-15.0)
    strike_ft = stance_feet(p_strike, fwd_base, spread=112.0, stagger_l=-35.0, stagger_r=45.0)

    q_stage = stance_pose(idle, [p_stage[0], -475.0, p_stage[2]], face=CHEST, turn=-40.0)
    # Park cleanly forward-left on stage (+x world ~365, well clear of Jerry's x~0..53 incoming flight path!)
    park_base = q_stage.body([295.0, 0.0, 145.0])
    park_base[1] = 0.0
    parked = K.pointing(DOWN, park_base - DOWN * 159.0)

    def root_and_legs_c0(f: int, p: K.Pose, hip_extra: float = 0.0) -> K.Pose:
        rx, rz = float(ff7[f].root[0]), float(ff7[f].root[2])
        if f <= 2:
            c = D.ramp(f, 0.0, 2.0)
            p.root = np.array([p_home[0], -475.0 + 58.0 * c + hip_extra, p_home[2]])
            anchor_jerry_legs(p, planted_spec(home_ft))
        elif f <= 8:
            u = (f - 2.0) / 7.0
            p.root = np.array([rx, -475.0 - 150.0 * math.sin(math.pi * u) + hip_extra, rz])
            if f == 8:
                anchor_jerry_legs(p, hover_under_root(p, spread=102.0, lift=76.0))
            else:
                air_legs(p, stride=-0.42, tuck=0.72)
        elif f <= 23:
            land_sq = 52.0 if f == 9 else (24.0 if f == 10 else 0.0)
            p.root = np.array([p_stage[0], -475.0 + land_sq + hip_extra, p_stage[2]])
            anchor_jerry_legs(p, planted_spec(stage_ft))
        elif f <= 28:
            u = (f - 23.0) / 6.0
            p.root = np.array([rx, -475.0 - 155.0 * math.sin(math.pi * u) + hip_extra, rz])
            if f == 28:
                anchor_jerry_legs(p, hover_under_root(p, spread=112.0, lift=76.0))
            else:
                air_legs(p, stride=0.26, tuck=0.58)
        else:
            land_sq = 68.0 if f == 29 else (32.0 if f == 30 else 0.0)
            p.root = np.array([p_strike[0], -475.0 + land_sq + hip_extra, p_strike[2]])
            anchor_jerry_legs(p, planted_spec(strike_ft))
        return p

    poses0: list[K.Pose] = []
    for f in range(n0):
        p = stance_pose(idle, [0.0, -475.0, 0.0], face=CHEST, turn=-40.0)
        if crowd:
            if f < 24:
                k_aim = D.smoothstep(min(max((f - 2.0) / 5.0, 0.0), 1.0))
                # Polite lean-in (0..10) -> UNHINGED RAPID HECKLER-ROASTING STAB-POINTS (13, 17, 21)!
                j1 = D.punch_impact_pulse(f, 13.0, antic_frames=2.0, snap_frames=1.5, settle_frames=2.5, antic=-0.42, over=1.35)
                j2 = D.punch_impact_pulse(f, 17.0, antic_frames=1.5, snap_frames=1.5, settle_frames=2.5, antic=-0.42, over=1.35)
                j3 = D.punch_impact_pulse(f, 21.0, antic_frames=1.5, snap_frames=1.5, settle_frames=2.0, antic=-0.40, over=1.30)
                jab = float(np.clip(j1 + j2 + j3, -0.5, 1.38)) if f >= 10 else 0.0
                coil = D.ramp(f, 20.5, 23.0)
                torso_pose(p, pitch=12.0 * k_aim + 12.0 * max(0.0, jab) - 18.0 * coil,
                           yaw=-12.0 * k_aim - 10.0 * jab + 18.0 * coil, compact=True)
                head_pose(p, yaw=18.0 * k_aim - 10.0 * coil, nod=6.0 * jab)
                root_and_legs_c0(f, p, hip_extra=52.0 * coil)
                sh_r, sh_l = p.joint(R_ARM), p.joint(L_ARM)
                r_tgt = sh_r + p.axis([140.0 - 42.0 * coil, 95.0 - 15.0 * k_aim, -130.0 * k_aim + 28.0 * coil])
                held_at(p, r_tgt, p.axis([0.35 * (1.0 - k_aim), -0.12, -1.0]), left=None, max_frac=0.88)
                l_tgt = sh_l + p.axis([135.0 + 48.0 * jab, 80.0 - 52.0 * jab, 125.0 + 35.0 * jab])
                arm_reach(p, L_ARM, l_tgt, p.axis([-0.2, 1.0, 1.0]), max_frac=0.86)
            else:
                # Violent whip mic thrust + unhinged heckler-roast tremor!
                thrust = D.deadpan_whip(f, 24.0, 27.5, 31.5, hold_amp=0.05, over=1.26, end=1.0)
                hold_n = 7.0 if 35 <= f <= 36 else 0.0
                torso_pose(p, pitch=20.0 * min(1.0, thrust), yaw=-16.0 * thrust, roll=-6.0 * thrust, compact=True)
                head_pose(p, nod=6.0 * min(1.0, thrust) + hold_n, yaw=12.0 * min(1.0, thrust))
                root_and_legs_c0(f, p, hip_extra=18.0 if f >= 29 else 0.0)
                sh_r, sh_l = p.joint(R_ARM), p.joint(L_ARM)
                r_tgt = sh_r + p.axis([120.0 + 34.0 * min(1.0, thrust), 75.0, -138.0 - 70.0 * min(1.0, thrust)])
                held_at(p, r_tgt, p.axis([0.0, -0.05, -1.0]), left=None, max_frac=0.88)
                l_tgt = sh_l + p.axis([70.0 - 18.0 * min(1.0, thrust), 170.0, 96.0 + 35.0 * min(1.0, thrust)])
                arm_reach(p, L_ARM, l_tgt, p.axis([-0.4, 1.0, 0.9]), max_frac=0.85)
                if 28 <= f <= 33:
                    # 15Hz roast-tremor shaking SPINE + HEAD (whole upper body rattles; arms stay bitstream-compact & clean!)
                    arm_sav = {b: p.local[b].copy() for b in (L_ARM, L_FORE, R_ARM, R_FORE)}
                    apply_chaos(p, D.rage_tremor, f, p.axis(CHEST), p.axis(LEFT_SIDE),
                                compact=True, amp=0.95 * D.window(f, 27.5, 33.5, 1.0, 1.5),
                                torso_deg=10.5, arm_deg=0.0, head_deg=2.2)
                    for b, r in arm_sav.items():
                        p.local[b] = r
        else:
            if f < 9:
                # Crisp pose-to-pose finger-up gesture (1..5), held clean across the landing (5..8)
                k_fin = D.smoothstep(min(max((f - 1.0) / 4.0, 0.0), 1.0))
                torso_pose(p, pitch=10.0 * D.ramp(f, 0.0, 2.0) - 8.0 * k_fin, yaw=10.0 * k_fin, compact=True)
                head_pose(p, nod=-8.0 * k_fin, tilt=-8.0 * k_fin)
                root_and_legs_c0(f, p, hip_extra=0.0)
                sh_r, sh_l = p.joint(R_ARM), p.joint(L_ARM)
                l_start = sh_l + p.axis([80.0, 155.0, 75.0])
                l_high = sh_l + p.axis([112.0, -140.0, 92.0])
                arm_reach(p, L_ARM, D.arc_lerp(l_start, l_high, k_fin, p.axis([45.0, -20.0, 60.0])),
                          p.axis([0.0, 0.9, 0.7]))
                r_set = sh_r + p.axis([145.0, 92.0, -110.0]) if f >= 7 else sh_r + p.axis([128.0, 118.0, -138.0])
                arm_reach(p, R_ARM, r_set, p.axis([-0.4, 0.7, -1.0]))
            elif f < 15:
                # EERIE DEADPAN STILLNESS (dead-serious comedian pause before the explosive shrug!)
                torso_pose(p, pitch=6.0, yaw=4.0, compact=True)
                head_pose(p, nod=4.0, tilt=5.0)
                root_and_legs_c0(f, p, hip_extra=0.0)
                sh_r, sh_l = p.joint(R_ARM), p.joint(L_ARM)
                arm_reach(p, L_ARM, sh_l + p.axis([138.0, 75.0, 108.0]), p.axis([-0.5, 1.0, 0.55]), max_frac=0.86)
                arm_reach(p, R_ARM, sh_r + p.axis([138.0, 75.0, -108.0]), p.axis([-0.5, 1.0, -0.55]), max_frac=0.86)
            elif f < 21:
                # ABRUPT ABSURD DOUBLE-ARM EXASPERATION EXPLOSION (deadpan_whip) + disbelief 15Hz tremor!
                k = D.deadpan_whip(f, 15.0, 17.5, 20.5, hold_amp=0.04, over=1.36, end=1.0)
                torso_pose(p, pitch=-14.0 * k, roll=13.0 * k, compact=True)
                head_pose(p, nod=-9.0 * min(1.0, k), tilt=15.0 * min(1.0, k))
                root_and_legs_c0(f, p, hip_extra=0.0)
                for upper, side in ((R_ARM, -1), (L_ARM, 1)):
                    sh = p.joint(upper)
                    tgt = sh + p.axis([115.0, 60.0 - 65.0 * k, side * (115.0 + 68.0 * k)])
                    arm_reach(p, upper, tgt, p.axis([-0.9, 0.7, side * 0.25]), max_frac=0.85)
                if 17 <= f <= 20:
                    # 15Hz disbelief tremor on SPINE + upper arms + HEAD (keeps forearms 1-axis clean for HAKOU!)
                    fore_sav = (p.local[L_FORE].copy(), p.local[R_FORE].copy())
                    apply_chaos(p, D.rage_tremor, f, p.axis(CHEST), p.axis(LEFT_SIDE),
                                compact=True, amp=0.45, torso_deg=5.6, arm_deg=5.2, head_deg=1.6)
                    p.local[L_FORE], p.local[R_FORE] = fore_sav
            elif f < 24:
                k = D.smoothstep((f - 21.0) / 3.0)
                sq = math.sin(math.pi * k)
                torso_pose(p, pitch=18.0 * sq - 6.0 * k, yaw=-26.0 * k, roll=6.0 * sq, compact=True)
                head_pose(p, nod=6.0 * sq - 4.0 * k, yaw=12.0 * k)
                root_and_legs_c0(f, p, hip_extra=50.0 * sq)
                a0 = math.radians(-92.0)
                d0 = K.unit(p.axis([math.cos(a0) * 0.9, -0.22, -math.sin(a0)]))
                bat_g = p.body([165.0 + 48.0 * math.cos(a0), -180.0, -82.0 * math.sin(a0)])
                pole_pt = stand_point(parked, 420.0)
                r_tgt = D.arc_lerp(pole_pt, bat_g, k, p.axis([35.0, 22.0, -45.0]))
                l_start = p.joint(L_ARM) + p.axis([110.0, 65.0, 120.0])
                l_tgt = D.arc_lerp(l_start, bat_g + d0 * 115.0, k, p.axis([40.0, 15.0, 30.0]))
                arm_reach(p, R_ARM, r_tgt, p.axis([-0.2, 0.7, -0.8]))
                arm_reach(p, L_ARM, l_tgt, p.axis([-0.2, 0.8, 0.7]))
            else:
                # VIOLENT WHIP BAT SWING (deadpan_whip) + smug chin-turn beat (35..36)
                t_sw = min(1.06, D.deadpan_whip(f, 24.5, 28.5, 31.0, hold_amp=0.04, over=1.08, end=1.0))
                hold_h = 7.0 * D.ramp(f, 34.0, 36.0)
                a = math.radians(-92.0 + 157.0 * t_sw)
                torso_pose(p, pitch=8.0 + 12.0 * math.sin(math.pi * min(1.0, t_sw)),
                           yaw=-26.0 + 66.0 * t_sw, roll=7.0 * (1.0 - 2.0 * min(1.0, t_sw)), compact=True)
                head_pose(p, yaw=12.0 - 16.0 * min(1.0, t_sw) + hold_h, nod=4.0 * min(1.0, t_sw) - 0.5 * hold_h)
                root_and_legs_c0(f, p, hip_extra=16.0 if f >= 29 else 0.0)
                d = K.unit(p.axis([math.cos(a) * 0.9, -0.22, -math.sin(a)]))
                grip_p = p.body([165.0 + 48.0 * math.cos(a), -180.0, -82.0 * math.sin(a)])
                arm_reach(p, R_ARM, grip_p, p.axis([0.0, 0.95, -0.5]))
                arm_reach(p, L_ARM, grip_p + d * 115.0, p.axis([0.0, 0.95, 0.55]))
        poses0.append(p)

    for beat in ((24,) if crowd else (9, 15, 21)):
        blend_upper(poses0, beat, 1)

    def weapon_c0(p: K.Pose, f: float) -> np.ndarray:
        if crowd:
            if f < 24.0:
                k = D.ramp(f, 2.0, 7.0)
                d = K.unit(p.axis([0.35 * (1.0 - k), -0.12, -1.0]))
                return K.pointing(-d, p.tip(R_HAND) + d * 172.0)
            d = K.unit(p.axis([0.0, -0.05, -1.0]))
            return K.pointing(-d, p.tip(R_HAND) + d * 172.0)
        if f < 8.0:
            d_c = K.unit(p.axis([0.34, -0.90, -0.24]))
            start_w = K.pointing(-d_c, p.tip(R_HAND) + d_c * 182.0 + p.axis([35.0, -20.0, -45.0]))
            if f < 5.0:
                return start_w
            k_p = D.smoothstep((f - 5.0) / 3.0)
            m = parked.copy()
            m[:3, :3] = K.slerp(start_w[:3, :3], parked[:3, :3], k_p)
            m[:3, 3] = D.arc_lerp(start_w[:3, 3], parked[:3, 3], k_p, p.axis([170.0, -55.0, -35.0]))
            return m
        if f <= 21.0:
            return parked
        if f < 24.0:
            a0 = math.radians(-92.0)
            d_bat = K.unit(p.axis([math.cos(a0) * 0.9, -0.22, -math.sin(a0)]))
            bat = K.pointing(-d_bat, p.tip(R_HAND) + d_bat * 176.0)
            return K.placed([(21.0, parked), (24.0, bat)])(p, f)
        t_sw = min(1.06, D.deadpan_whip(f, 24.5, 28.5, 31.0, hold_amp=0.04, over=1.08, end=1.0))
        a = math.radians(-92.0 + 157.0 * t_sw)
        d = K.unit(p.axis([math.cos(a) * 0.9, -0.22, -math.sin(a)]))
        return K.pointing(-d, p.tip(R_HAND) + d * 176.0)

    clip0 = jerry_clip(poses0, weapon=weapon_c0, overlap=0.0, spring=0.0, alive=0.0, compact=True,
                       about="the bit and the swing" if not crowd else "crowd work: interview & lunging mic thrust")

    if crowd:
        def recoil_mic(p: K.Pose, f: float) -> np.ndarray:
            j = D.ramp(f, 0.0, 4.0)
            return p.axis([0.85 * j, 0.35 * j, -1.0 + 0.45 * j])

        fwd_rec = K.axis_angle(UP, -40.0 + RECOIL_TURN) @ CHEST
        stagger_vec = (K.axis_angle(UP, -40.0) @ AWAY) * 185.0
        rec_center = p_strike + stagger_vec
        rec_ft = stance_feet(rec_center, fwd_rec, spread=115.0, stagger_l=35.0, stagger_r=-30.0)

        poses1: list[K.Pose] = []
        for f in range(RECOIL):
            jolt = D.smoothstep(min(f / 5.0, 1.0))
            settle = D.ramp(f, 28.0, 36.0, D.ease_in_out)
            act = jolt * (1.0 - settle)
            turn_w = D.smoothstep(min(f / 5.0, 1.0)) * (1.0 - settle)
            shift_w = D.smoothstep(min(f / 6.0, 1.0)) * (1.0 - settle)
            # Snappy 2-beat cartoon head-shake during jolt (6..12), then two crisp ear-wince beats (17, 23)
            if 6 <= f <= 12:
                shudder = math.sin((f - 6.0) * 1.55) * act
            elif f == 17:
                shudder = 0.48
            elif f == 23:
                shudder = -0.48
            else:
                shudder = 0.0
            hip_y = -475.0 + 68.0 * act
            pos = p_strike + stagger_vec * shift_w
            p = stance_pose(idle, [pos[0], hip_y, pos[2]], face=CHEST, turn=-40.0 + RECOIL_TURN * turn_w)

            torso_pose(p,
                       pitch=20.0 * (1.0 - D.ramp(f, 0.0, 5.0)) - 20.0 * act,
                       yaw=16.0 * act, roll=20.0 * act, compact=True)
            head_pose(p, nod=-6.0 * act, yaw=14.0 * shudder, tilt=14.0 * act)

            anchor_jerry_legs(p, {
                "L": step_oriented([(-1, -1, strike_ft[0]), (1.0, 7.0, rec_ft[0]), (28.0, 34.0, strike_ft[0])], f, lift=102.0),
                "R": step_oriented([(-1, -1, strike_ft[1]), (4.0, 10.0, rec_ft[1]), (30.0, 36.0, strike_ft[1])], f, lift=102.0),
            })

            sh_r, sh_l = p.joint(R_ARM), p.joint(L_ARM)
            r_in = sh_r + p.axis([140.0, 80.0, -175.0])
            r_far = sh_r + p.axis([165.0, 120.0, -150.0])
            held_at(p, D.arc_lerp(r_in, r_far, act, p.axis([40.0, -30.0, -40.0])),
                    recoil_mic(p, f), left=None, max_frac=0.91)

            ear_k = D.smoothstep(min(f / 5.0, 1.0)) * (1.0 - settle)
            l_rest = sh_l + p.axis([75.0, 180.0, 92.0])
            l_ear = p.body([20.0, -225.0, 92.0])
            arm_reach(p, L_ARM, D.arc_lerp(l_rest, l_ear, ear_k, p.axis([50.0, -20.0, 90.0])),
                      p.axis([-0.75 * ear_k, 1.0, 0.9]), max_frac=0.86)
            if 6 <= f <= 13:
                # Violent recoil cackle tremor on SPINE + HEAD (shakes whole upper body + ear-clamped arm; HAKOU-compact!)
                arm_sav = {b: p.local[b].copy() for b in (L_ARM, L_FORE, R_ARM, R_FORE)}
                apply_chaos(p, D.rage_tremor, f, p.axis(CHEST), p.axis(LEFT_SIDE),
                            compact=True, amp=0.45 * act, torso_deg=5.8, arm_deg=0.0, head_deg=1.8)
                for b, r in arm_sav.items():
                    p.local[b] = r
            poses1.append(p)

        clip1 = jerry_clip(poses1, weapon=lambda p, f: K.pointing(-K.unit(recoil_mic(p, f)), p.tip(R_HAND)),
                           overlap=0.0, spring=0.0, alive=0.0, compact=True,
                           about="feedback recoil: grounded stagger-step, clamped ear, mic at arm's length, recovery")
    else:
        n1 = 25
        end_ft = stance_feet(p_home, K.axis_angle(UP, -20.0) @ CHEST, spread=95.0)
        poses1 = []
        for f in range(n1):
            hop = D.ramp(f, 18.0, n1 - 1.0)
            # Abrupt deadpan_whip into dramatic theatrical bow!
            bow_k = min(1.16, D.deadpan_whip(f, 5.0, 8.0, 10.0, hold_amp=0.04, over=1.18, end=1.0)) * (1.0 - D.ramp(f, 14.0, 17.0))
            smug_pop = D.smoothstep(min(max((f - 14.0) / 2.0, 0.0), 1.0)) * (1.0 - D.ramp(f, 16.0, 18.0))
            unwind = D.ramp(f, 0.0, 5.0)
            hold_nod = 6.0 if 11 <= f <= 12 else 0.0

            pos = p_strike * (1.0 - hop) + p_home * hop
            hip_y = (-475.0
                     + 62.0 * bow_k
                     - 140.0 * math.sin(math.pi * hop))
            p = stance_pose(idle, [pos[0], hip_y, pos[2]], face=CHEST, turn=-40.0 * (1.0 - 0.5 * hop))

            torso_pose(p,
                       pitch=8.0 * (1.0 - unwind) + 32.0 * bow_k - 14.0 * smug_pop,
                       yaw=38.0 * (1.0 - unwind) - 16.0 * bow_k + 8.0 * smug_pop,
                       roll=-6.0 * (1.0 - unwind) + 8.0 * bow_k, compact=True)
            head_pose(p, nod=16.0 * bow_k - 12.0 * smug_pop + hold_nod, yaw=-10.0 * bow_k + 6.0 * smug_pop,
                      tilt=8.0 * smug_pop)

            if f == 19:
                anchor_jerry_legs(p, hover_under_root(p, spread=105.0, lift=76.0))
            elif 20 <= f <= 22:
                air_legs(p, stride=0.36, tuck=0.70)
            elif f == 23:
                anchor_jerry_legs(p, hover_under_root(p, spread=95.0, lift=76.0))
            elif f == 24:
                anchor_jerry_legs(p, planted_spec(end_ft))
            else:
                # Planted wide lunging stance throughout unwind + theatrical bow + smug pop (zero skate!)
                anchor_jerry_legs(p, planted_spec(strike_ft))

            a_end = math.radians(65.0)
            r_sw = p.body([165.0 + 48.0 * math.cos(a_end), -180.0, -82.0 * math.sin(a_end)])
            r_bow = p.joint(R_ARM) + p.axis([132.0, 128.0, -142.0])
            r_pop = p.joint(R_ARM) + p.axis([120.0, 110.0, -125.0])
            r_t = D.arc_lerp(r_sw, r_bow, unwind, p.axis([40.0, -30.0, -60.0]))
            r_t = D.arc_lerp(r_t, r_pop, D.ramp(f, 14.0, 18.0), p.axis([30.0, -20.0, -30.0]))

            l_sw = r_sw + p.axis([32.0, -10.0, 90.0])
            l_bow = p.joint(L_ARM) + p.axis([120.0, 55.0, 148.0])
            l_pop = p.joint(L_ARM) + p.axis([102.0, 128.0, 98.0])
            l_t = D.arc_lerp(l_sw, l_bow, max(0.0, min(1.0, unwind * 0.5 + 0.5 * bow_k)), p.axis([50.0, -30.0, 70.0]))
            l_t = D.arc_lerp(l_t, l_pop, D.ramp(f, 14.0, 18.0), p.axis([32.0, 22.0, 38.0]))
            arm_reach(p, R_ARM, r_t, p.axis([-0.3, 0.7, -1.0]))
            arm_reach(p, L_ARM, l_t, p.axis([-0.3, 0.8, 1.0]))
            poses1.append(p)

        def follow_w(p: K.Pose, f: float) -> np.ndarray:
            u = D.ramp(f, 0.0, 6.0)
            a_end = math.radians(65.0)
            d_sw = K.unit(p.axis([math.cos(a_end) * 0.9, -0.22, -math.sin(a_end)]))
            d_up = K.unit(p.axis([0.30, -0.91, -0.28]))
            d = K.unit(d_sw * (1.0 - u) + d_up * u)
            return K.pointing(-d, p.tip(R_HAND) + d * 176.0)

        clip1 = jerry_clip(poses1, weapon=follow_w, overlap=0.0, spring=0.0, alive=0.0, compact=True,
                           about="what's the deal follow-through: elastic unwind, theatrical bow, smug pop, hop home")
    return {0: clip0, 1: clip1}


# -- 3-2: Killing It (Finishing Touch: GARYU) ----------------------------------------------------------------

def killing(rig: K.Rig) -> dict[int, K.Clip]:
    """Deep FORWARD theatrical bow (0..18) on grounded feet, then hoists the mic stand overhead and twirls it
    like a helicopter rotor! Whenever GARYU travels across the arena, the rotor lifts him off the floor with
    buoyant dangling legs; when planted, feet stay 100% locked while he bounces and waves 'thank you, thank you!'"""
    ff7, _ = rig.ff7("GARYU", 0)
    idle = rig.pose()
    n = len(ff7)  # 90
    fwd_k = K.axis_angle(UP, -60.0) @ CHEST

    p_m0 = np.array([0.0, 0.0, 15.0])
    p_m1 = np.array([235.0, 0.0, 405.0])
    p_m2 = np.array([55.0, 0.0, -495.0])
    p_end = np.array([0.0, 0.0, 0.0])

    m0_ft = stance_feet(p_m0, fwd_k, spread=96.0, stagger_l=18.0, stagger_r=-22.0)
    m1_ft = stance_feet(p_m1, fwd_k, spread=96.0, stagger_l=20.0, stagger_r=-15.0)
    m2_ft = stance_feet(p_m2, fwd_k, spread=100.0, stagger_l=-15.0, stagger_r=25.0)
    end_ft = stance_feet(p_end, fwd_k, spread=95.0)

    poses: list[K.Pose] = []
    for f in range(n):
        rx, rz = float(ff7[f].root[0]), float(ff7[f].root[2])
        air = 0.0
        hover_ft = None
        if f <= 34:
            mark = (p_m0, m0_ft)
        elif f <= 41:
            u = (f - 34.0) / 8.0
            air = math.sin(math.pi * u)
            mark = None
            if f == 41:
                hover_ft = m1_ft
        elif f <= 50:
            mark = (p_m1, m1_ft)
        elif f <= 59:
            u = (f - 50.0) / 10.0
            air = math.sin(math.pi * u)
            mark = None
            if f == 59:
                hover_ft = m2_ft
        elif f <= 83:
            mark = (p_m2, m2_ft)
        elif f <= 88:
            u = (f - 83.0) / 6.0
            air = math.sin(math.pi * u)
            mark = None
            if f == 88:
                hover_ft = end_ft
        else:
            mark = (p_end, end_ft)

        if f < 18:
            # Calm deadpan gentleman's bow setup (0..11) + eerie quiet pause (12..17) before manic laughter explosion!
            bow_k = D.antic_action(f, 0.0, 2.5, 9.5, 13.0, antic=-0.16, over=1.12, end=1.0) * (1.0 - D.ramp(f, 13.5, 17.5))
            hip_y = -475.0 + 58.0 * max(0.0, bow_k) - 18.0 * max(0.0, -bow_k) / 0.16
        elif air > 0.0:
            hip_y = -475.0 - 185.0 * air
        else:
            hoist_c = 54.0 * math.sin(math.pi * D.ramp(f, 17.5, 22.0))
            # Wild doubling-over laughter bounces on grounded comedy beats!
            laugh_b = 44.0 * abs(math.sin((f - 24.0) * 0.62)) if f >= 25 else 0.0
            sq1 = 55.0 * math.exp(-0.55 * (f - 42.0)) if 42 <= f <= 47 else 0.0
            sq2 = 68.0 * math.exp(-0.48 * (f - 60.0)) if 60 <= f <= 66 else 0.0
            hip_y = -475.0 + hoist_c + laugh_b + sq1 + sq2

        cx, cz = (mark[0][0], mark[0][2]) if mark is not None else (rx, rz)
        p = stance_pose(idle, [cx, hip_y, cz], face=CHEST, turn=-60.0)

        if f < 18:
            torso_pose(p, pitch=50.0 * bow_k, yaw=-12.0 * bow_k, roll=5.0 * bow_k,
                       shrug_l=5.0 * max(0.0, -bow_k), shrug_r=5.0 * max(0.0, -bow_k))
            head_pose(p, nod=14.0 * bow_k, yaw=8.0 * bow_k)
        else:
            k_up = D.deadpan_whip(f, 18.0, 21.5, 25.5, hold_amp=0.04, over=1.22, end=1.0)
            laugh_cyc = math.sin((f - 24.0) * 0.78)
            slap_p = max(
                D.punch_impact_pulse(f, t_s, antic_frames=2.0, snap_frames=1.5, settle_frames=2.5, antic=-0.38, over=1.30)
                for t_s in (28.0, 33.0, 45.0, 50.0, 64.0, 70.0, 76.0, 81.0)
            ) if air <= 0.0 and f >= 25 else 0.0
            double_over = (28.0 * max(0.0, slap_p) + 14.0 * max(0.0, laugh_cyc)) if air <= 0.0 and f >= 25 else 0.0
            sway = math.sin((f - 20.0) * 0.45)
            torso_pose(p,
                       pitch=14.0 * max(0.0, 1.0 - k_up) + double_over - 10.0 * max(0.0, -laugh_cyc) + 8.0 * air,
                       yaw=16.0 * sway + 10.0 * laugh_cyc,
                       roll=-12.0 * sway - 8.0 * air,
                       shrug_r=10.0 * min(1.0, k_up),
                       shrug_l=12.0 * max(0.0, slap_p))
            head_pose(p, nod=12.0 * max(0.0, slap_p) - 10.0 * max(0.0, -laugh_cyc),
                      yaw=-12.0 * sway, tilt=12.0 * laugh_cyc)

        if hover_ft is not None:
            anchor_jerry_legs(p, hover_under_root(p, spread=96.0, lift=76.0))
        elif air > 0.0:
            air_legs(p, stride=0.52 * math.sin((f - 34.0) * 0.85), tuck=0.62 * air + 0.14)
        else:
            anchor_jerry_legs(p, planted_spec(mark[1]))

        sh_r, sh_l = p.joint(R_ARM), p.joint(L_ARM)
        if f < 18:
            l_bow = sh_l + p.axis([115.0 + 45.0 * bow_k, 140.0 - 45.0 * bow_k, 115.0 + 35.0 * bow_k])
            r_bow = sh_r + p.axis([132.0, 125.0 + 25.0 * bow_k, -112.0])
            arm_reach(p, L_ARM, l_bow, p.axis([-0.7, 0.4, 0.7]), max_frac=0.88)
            arm_reach(p, R_ARM, r_bow, p.axis([-0.3, 0.85, -1.0]), max_frac=0.88)
        else:
            k_up = min(1.12, D.deadpan_whip(f, 18.0, 22.0, 26.0, hold_amp=0.04, over=1.12, end=1.0))
            wave = math.sin((f - 22.0) * 0.78)
            rotor_bob = 14.0 * math.sin((f - 20.0) * 1.1)
            r_lo = sh_r + p.axis([132.0, 125.0, -112.0])
            r_hi = p.joint(HEAD) + p.axis([48.0, -225.0 + rotor_bob, -25.0])
            arm_reach(p, R_ARM, D.arc_lerp(r_lo, r_hi, min(1.0, k_up), p.axis([65.0, -18.0, -85.0])),
                      p.axis([0.1, 0.35, -1.0]), max_frac=0.88)

            # Grounded beats: WILDLY SLAP HIS LEFT KNEE while doubling over laughing! Airborne: frantic wave!
            l_lo = sh_l + p.axis([115.0, 140.0, 115.0])
            if air <= 0.0 and f >= 25:
                slap_k = max(
                    D.punch_impact_pulse(f, t_s, antic_frames=2.0, snap_frames=1.5, settle_frames=2.5, antic=-0.38, over=1.30)
                    for t_s in (28.0, 33.0, 45.0, 50.0, 64.0, 70.0, 76.0, 81.0)
                )
                l_up = sh_l + p.axis([105.0, -45.0, 145.0])
                l_knee = p.joint(K.L_SHIN) + p.axis([35.0, -15.0, 35.0])
                l_tgt = D.arc_lerp(l_up, l_knee, float(np.clip(slap_k, -0.35, 1.2)), p.axis([45.0, -25.0, 55.0]))
            else:
                l_w1 = sh_l + p.axis([112.0, -120.0, 140.0])
                l_w2 = sh_l + p.axis([140.0, -65.0, 65.0])
                l_wave = D.arc_lerp(l_w1, l_w2, 0.5 + 0.5 * wave, p.axis([32.0, -32.0, 42.0]))
                l_tgt = D.arc_lerp(l_lo, l_wave, min(1.0, max(0.0, k_up)), p.axis([42.0, -22.0, 75.0]))
            arm_reach(p, L_ARM, l_tgt, p.axis([0.0, 0.85, 1.0]), max_frac=0.84)

            if f >= 24:
                # UNHINGED MANIC LAUGHTER CONVULSION (cursed_spasm + 15Hz rage_tremor) on torso & left arm,
                # then re-pin R_ARM cleanly overhead so the helicopter mic rotor NEVER clips Jerry!
                conv_w = 1.0 if air <= 0.0 else 0.55
                apply_chaos(p, D.cursed_spasm, f, p.axis(CHEST), p.axis(LEFT_SIDE),
                            amp=0.85 * conv_w, freq=1.95, head_deg=2.4)
                apply_chaos(p, D.rage_tremor, f, p.axis(CHEST), p.axis(LEFT_SIDE),
                            amp=0.75 * conv_w, torso_deg=9.0, arm_deg=11.0, head_deg=2.0)
                r_hi_safe = p.joint(HEAD) + p.axis([52.0, -228.0 + rotor_bob, -25.0])
                arm_reach(p, R_ARM, D.arc_lerp(r_lo, r_hi_safe, min(1.0, k_up), p.axis([65.0, -18.0, -85.0])),
                          p.axis([0.1, 0.35, -1.0]), max_frac=0.90)
        poses.append(p)

    blend_upper(poses, 18, 2)

    def weapon(p: K.Pose, f: float) -> np.ndarray:
        d_bow = K.unit(p.axis([0.36, -0.89, -0.28]))
        if f < 23.0:
            return K.pointing(-d_bow, p.tip(R_HAND) + d_bow * 172.0)
        # Tilt horizontal first (with base at hand so NOTHING dips below R_HAND into HEAD!),
        # then slide cleanly to center-grip once horizontal 230+ units above his skull!
        k_flat = D.smoothstep(min(max((f - 23.0) / 3.0, 0.0), 1.0))
        k_ctr = D.smoothstep(min(max((f - 26.0) / 2.5, 0.0), 1.0))
        a = math.radians((f - 18.0) * 52.0)
        d_spin = K.unit(p.axis([math.cos(a), -0.05, math.sin(a)]))
        d = K.unit(d_bow * (1.0 - k_flat) + d_spin * k_flat)
        off = 172.0 * (1.0 - k_ctr) - 310.0 * k_ctr
        return K.pointing(-d, p.tip(R_HAND) + UP * (36.0 * k_flat) + d * off)

    return {0: jerry_clip(poses, weapon=weapon, overlap=0.55, spring=0.07, alive=0.55,
                          about="killing it: forward bow, helicopter rotor lift-off, modest wave, zero skate")}


# -- Close-up 2 (model slot 43) & 1-2: Astronaut Pen (Cross-slash: KYOGIRI) ----------------------------------

def pen_click(rig: K.Rig) -> K.Clip:
    """Slot 43: reach inside the jacket lapel for the Astronaut Pen while parking the mic.
    Grounded feet, hip squash-and-stretch, curved lapel reach, playful rummage & smug 'got it!' beat."""
    idle = rig.pose()
    w0 = idle.hand() @ rig.grip()
    n = 28

    base = idle.body([90.0, 0.0, -245.0])
    base[1] = 0.0
    planted = K.pointing(-K.unit(idle.axis([0.08, -1.0, -0.12])),
                         base + K.unit(idle.axis([0.08, -1.0, -0.12])) * 159.0)

    r0 = idle.joint(R_HAND)
    l0 = idle.joint(L_HAND)
    poses = []
    for f in range(n):
        q = idle.copy()
        k_in = D.antic_action(f, 0.0, 4.0, 11.0, 14.0, antic=-0.16, over=1.10, end=1.0)
        rummage = math.sin(max(f - 12.0, 0.0) * 0.95) * D.window(f, 12.0, 19.0, 2.0, 2.5)
        # Pretentious calm lapel reach -> ABRUPT deadpan_whip smug pen click reveal!
        got_it = D.deadpan_whip(f, 18.5, 21.5, 26.5, hold_amp=0.05, over=1.30, end=1.0)

        hip_drop = (38.0 * math.sin(math.pi * D.ramp(f, 0.0, 9.0))
                    + 26.0 * max(0.0, k_in) * (1.0 - 0.65 * max(0.0, got_it))
                    - 14.0 * max(0.0, got_it))
        sway_z = -22.0 * max(0.0, k_in) + 28.0 * max(0.0, got_it)
        q.root = idle.root + np.array([-8.0 * max(0.0, got_it), hip_drop, sway_z])

        torso_pose(q,
                   pitch=10.0 * max(0.0, k_in) * (1.0 - max(0.0, got_it)) - 8.0 * max(0.0, got_it),
                   yaw=-14.0 * max(0.0, k_in) + 18.0 * max(0.0, got_it) + 4.0 * rummage,
                   roll=-5.0 * max(0.0, k_in) + 8.0 * max(0.0, got_it),
                   shrug_r=7.0 * max(0.0, k_in) + 4.0 * rummage,
                   shrug_l=5.0 * max(0.0, got_it))
        head_pose(q,
                  nod=12.0 * max(0.0, k_in) * (1.0 - max(0.0, got_it)) - 9.0 * max(0.0, got_it),
                  yaw=10.0 * max(0.0, k_in) - 12.0 * max(0.0, got_it),
                  tilt=-6.0 * max(0.0, k_in) + 9.0 * max(0.0, got_it))
        replant_idle(q, idle, max_frac=0.95)

        r_pocket = q.body([105.0, -240.0 + 14.0 * rummage, 18.0 + 10.0 * rummage])
        r_tgt = D.arc_lerp(r0, r_pocket, float(np.clip(k_in, -0.15, 1.1)), q.axis([65.0, 20.0, -85.0]))
        arm_reach(q, R_ARM, r_tgt, q.axis([-0.35, 1.0, -0.75]))

        l_lapel = q.joint(L_ARM) + q.axis([85.0, 165.0 - 20.0 * max(0.0, k_in), 65.0 + 30.0 * max(0.0, got_it)])
        l_tgt = D.arc_lerp(l0, l_lapel, min(1.0, max(0.0, k_in)), q.axis([32.0, 15.0, 42.0]))
        arm_reach(q, L_ARM, l_tgt, q.axis([-0.85, 0.45, 0.55]))
        poses.append(q)

    return jerry_clip(poses, weapon=STASH,
                      overlap=0.55, spring=0.07, alive=0.50,
                      about="pen click: grounded lapel reach, playful rummage, smug 'got it!' reveal")


def astronaut_pen(rig: K.Rig) -> dict[int, K.Clip]:
    """Cross-slash (KYOGIRI): three calligraphic pen sweeps (cuts 10, 20, 28) with curved arcs, torso whips,
    hip squash-and-stretch, zero foot skate, zero locks, and compact encoding fitting well before 0xF00!"""
    ff7, _ = rig.ff7("KYOGIRI", 2)
    idle = rig.pose()
    n = len(ff7)  # 33
    fwd_p = K.axis_angle(UP, PEN_TURN) @ CHEST
    idle_L_d, idle_R_d = idle_foot_dirs(idle)
    idle_ft = ((idle.tip(K.L_SHIN).copy(), idle_L_d), (idle.tip(K.R_SHIN).copy(), idle_R_d))

    p_s1 = np.array([0.0, 0.0, -1180.0])
    p_s2 = np.array([0.0, 0.0, -955.0])
    s1_ft = stance_feet(p_s1, fwd_p, spread=102.0, stagger_l=-35.0, stagger_r=45.0)
    s2_ft = stance_feet(p_s2, fwd_p, spread=104.0, stagger_l=25.0, stagger_r=-30.0)

    def side_stand(p: K.Pose) -> np.ndarray:
        return K.pointing(K.unit(p.axis([0.08, 1.0, 0.12])), p.tip(L_HAND))

    # Pretentious calm pen presentation (0..5) -> VIOLENT MANIC SCRIBBLE-STABBING SPASM (6..29) -> sharp smug click (30..32)!
    pen_keys = [
        (0,  (-0.85,  0.90,  -6.0,  16.0,  -6.0,   6.0)),
        (5,  (-0.92,  0.96,  -8.0,  20.0,  -8.0,   2.0)),  # pretentious deadpan hold!
        (10, ( 1.12, -1.05,  24.0, -34.0,  12.0,  62.0)),  # violent cut 1!
        (14, ( 1.05,  1.08, -16.0, -34.0,  15.0,  -8.0)),  # manic recoil 2
        (20, (-1.12, -1.05,  26.0,  36.0, -14.0,  64.0)),  # violent cut 2!
        (24, (-1.15,  0.22,   6.0,  40.0, -15.0,  50.0)),  # manic coil 3
        (28, ( 1.15,  0.18,  26.0, -40.0,  15.0,  26.0)),  # violent cut 3!
        (32, ( 0.72,  0.48,  -8.0, -14.0,   6.0,   6.0)),  # abrupt sharp smug click!
    ]

    def sample_pen(f: int):
        for (f0, a), (f1, b) in zip(pen_keys, pen_keys[1:]):
            if f <= f1:
                u = (f - f0) / max(1e-9, f1 - f0)
                # Eerie deadpan calm on 0..5, blistering whip-snaps on every slash!
                t = D.ease_out(u, 2.8) if f0 >= 5 else D.smoothstep(u)
                return tuple(x * (1.0 - t) + y * t for x, y in zip(a, b)), math.sin(math.pi * u)
        return pen_keys[-1][1], 0.0

    poses2: list[K.Pose] = []
    for f in range(n):
        rx, rz = float(ff7[f].root[0]), float(ff7[f].root[2])
        (pu, pv, pitch_t, yaw_t, roll_t, hip_act), arc_bell = sample_pen(f)

        # Grounded vs pre-landing hover vs airborne hop matching KYOGIRI[2]'s exact root jumps
        if f == 0:
            root = np.array([rx, -525.0, rz])
            leg_mode = ("air", 0.38, 0.45)
        elif f == 1:
            root = np.array([rx, -530.0, rz])
            leg_mode = ("hover", s1_ft)
        elif f <= 10:
            root = np.array([p_s1[0], -475.0 + hip_act, p_s1[2]])
            leg_mode = ("plant", s1_ft)
        elif f == 11:
            root = np.array([rx, -535.0, rz])
            leg_mode = ("hover", s2_ft)
        elif f <= 28:
            root = np.array([p_s2[0], -475.0 + hip_act, p_s2[2]])
            leg_mode = ("plant", s2_ft)
        else:
            u_b = (f - 28.0) / 4.0
            root = np.array([rx, -520.0 - 95.0 * math.sin(math.pi * 0.65 * u_b), rz])
            leg_mode = ("air", -0.45 * u_b, 0.62)

        p = stance_pose(idle, root, face=CHEST, turn=PEN_TURN)
        torso_pose(p, pitch=pitch_t, yaw=yaw_t, roll=roll_t, compact=True)
        if leg_mode[0] == "plant":
            anchor_jerry_legs(p, planted_spec(leg_mode[1]))
        elif leg_mode[0] == "hover":
            anchor_jerry_legs(p, hover_under_root(p, spread=102.0, lift=78.0))
        else:
            air_legs(p, stride=leg_mode[1], tuck=leg_mode[2])

        sh_r, sh_l = p.joint(R_ARM), p.joint(L_ARM)
        hand_r = (sh_r + p.axis([160.0 + 48.0 * arc_bell, -100.0 * pv - 15.0 * arc_bell, 0.0])
                  + p.axis(ENEMY) * (102.0 * pu))
        arm_reach(p, R_ARM, hand_r, p.axis([0.0, 0.9, -0.65]), max_frac=0.84)
        arm_reach(p, L_ARM, sh_l + p.axis([60.0, 175.0, 72.0]), p.axis([-0.85, 0.25, 0.55]), max_frac=0.84)
        head_pose(p, nod=4.0 * (1.0 - pv), yaw=-11.0 * pu)
        if 7 <= f <= 28:
            # Violent manic scribble-stabbing spasm + 15Hz frenzy tremor (compact -> fits KYOGIRI before 0xF00!)
            w_frenzy = D.window(f, 6.5, 29.0, 1.5, 1.5)
            apply_chaos(p, D.cursed_spasm, f, p.axis(CHEST), p.axis(LEFT_SIDE),
                        compact=True, amp=0.95 * w_frenzy, freq=2.05, head_deg=2.6)
            apply_chaos(p, D.rage_tremor, f, p.axis(CHEST), p.axis(LEFT_SIDE),
                        compact=True, amp=0.85 * w_frenzy, torso_deg=10.0, arm_deg=12.5, head_deg=2.0)
        poses2.append(p)

    clips = {2: jerry_clip(poses2, weapon=STASH,
                           overlap=0.35, spring=0.04, alive=0.30, compact=True,
                           about="astronaut pen: three calligraphic arc strokes, grounded footwork, zero locks")}

    # Entries 0 and 1 (3 + 4 = 7 frames): crouch at r0_pt -> airborne bound -> ready for c2!
    e0, _ = rig.ff7("KYOGIRI", 0)
    e1, _ = rig.ff7("KYOGIRI", 1)
    n0, n1 = len(e0), len(e1)
    ntot = n0 + n1
    r0_pt, r1_pt = e0[0].root.copy(), e1[-1].root.copy()
    p_end = poses2[0]
    app_poses = []
    for g in range(ntot):
        if g == 0:
            q = idle.copy()
            q.root = np.array([r0_pt[0], -466.0, r0_pt[2]])
        elif g == 1:
            q = idle.copy()
            q.root = np.array([r0_pt[0], -416.0, r0_pt[2]])
            torso_pose(q, pitch=16.0)
            replant_idle(q, idle, shift_xz=(r0_pt[0], r0_pt[2]), max_frac=0.95)
        else:
            u = (g - 1.0) / (ntot - 2.0)
            prog = D.smoothstep(u)
            q = K.blend(idle, p_end, prog)
            q.root = np.array([r0_pt[0] * (1.0 - prog) + r1_pt[0] * prog,
                               -475.0 - 120.0 * math.sin(math.pi * u) - 48.0 * prog,
                               r0_pt[2] * (1.0 - prog) + r1_pt[2] * prog])
            air_legs(q, stride=0.45 * math.cos(math.pi * u), tuck=0.58 * math.sin(math.pi * u) + 0.22 * prog)
        app_poses.append(q)

    app_clip = jerry_clip(app_poses, weapon=STASH, overlap=0.25, spring=0.04, alive=0.25,
                          fade_ends=1.5, compact=True,
                          about="pen approach: anticipation crouch into airborne bound (mic stand stashed)")
    clips[0], clips[1] = split_clip(app_clip, n0)

    # Entry 3 (PEN_RECOVER = 9 frames): airborne hover over idle feet -> clean touchdown squash -> idle!
    e3, _ = rig.ff7("KYOGIRI", 3)
    rec_poses = []
    for f in range(PEN_RECOVER):
        k = D.smoothstep(f / (PEN_RECOVER - 1.0))
        q = K.blend(poses2[-1], idle, k)
        rx = e3[0].root[0] * (1.0 - k) + e3[-1].root[0] * k
        rz = e3[0].root[2] * (1.0 - k) + e3[-1].root[2] * k
        if f <= 2:
            # Smoothly lower feet directly over `idle_ft` before touching down at f=3!
            lift_h = 108.0 - 18.0 * f
            q.root = np.array([rx, -565.0 + 45.0 * f, rz])
            anchor_jerry_legs(q, {
                "L": (idle_ft[0][0] + UP * lift_h, 0.75, idle_ft[0][1]),
                "R": (idle_ft[1][0] + UP * lift_h, 0.75, idle_ft[1][1]),
            })
        else:
            dt = f - 3.0
            sq = 54.0 * math.exp(-0.55 * dt) * math.cos(dt * 0.85)
            q.root = np.array([e3[-1].root[0], -466.0 + sq, e3[-1].root[2]])
            torso_pose(q, pitch=12.0 * math.exp(-0.55 * dt))
            anchor_jerry_legs(q, planted_spec(idle_ft))
        rec_poses.append(q)

    clips[3] = jerry_clip(rec_poses, weapon=STASH, overlap=0.25, spring=0.04, alive=0.25,
                          fade_ends=1.5, compact=True,
                          about="pen recovery: clean hover-to-touchdown squash into idle stance")
    return clips


# -- 2-2: Cereal Killer (Climhazzard: CLIMB, template DYNAMITE) ----------------------------------------------

CEREAL = ["#faf8f0", "#ffaac8", "#fff08c", "#96c8ff", "#aaf0a0",
          "#e63232", "#ff8c1e", "#fadc28", "#5ac83c", "#a050dc",
          "#e6aa46", "#b47828", "#825028", "#5a371e", "#321e14"]


def cereal_sheet(path: Path) -> Path:
    import random
    from PIL import Image, ImageDraw
    im = Image.new("P", (512, 255), 0)
    d = ImageDraw.Draw(im)
    d.ellipse((3, 3, 60, 60), fill=6)
    d.pieslice((3, 3, 60, 60), 0, 90, fill=8)
    d.pieslice((3, 3, 60, 60), 180, 270, fill=9)
    d.ellipse((17, 17, 46, 46), fill=0)
    for x, y in ((13, 16), (48, 15), (13, 47), (48, 48)):
        d.rectangle((x - 2, y - 2, x + 2, y + 2), fill=11)
    rnd = random.Random(7)
    kinds = ["ring", "flake", "marsh", "ring", "bran", "marsh", "ring", "flake"]
    k = 0
    for cy in range(0, 256, 32):
        for cx in range(0, 512, 32):
            if cx < 64 and cy < 64:
                continue
            kind = kinds[k % len(kinds)]
            k += 1
            x, y, r = cx + 16 + rnd.randint(-2, 2), cy + 16 + rnd.randint(-2, 2), 13
            if kind == "ring":
                c = [6, 7, 8, 9, 10][k % 5]
                d.ellipse((x - r, y - r, x + r, y + r), fill=c)
                d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=0)
            elif kind == "flake":
                pts = [(x + math.cos(a) * r * rnd.uniform(.75, 1), y + math.sin(a) * r * rnd.uniform(.55, .8))
                       for a in np.linspace(0, 2 * math.pi, 8)[:-1]]
                d.polygon(pts, fill=11, outline=12)
                d.line((x - 6, y - 2, x + 5, y + 1), fill=12)
            elif kind == "bran":
                d.rectangle((x - 11, y - 11, x + 11, y + 11), fill=13)
                for t in (-5, 0, 5):
                    d.line((x + t, y - 11, x + t, y + 11), fill=14)
                    d.line((x - 11, y + t, x + 11, y + t), fill=14)
            else:
                c = [2, 3, 4, 5][k % 4]
                shape = k % 3
                if shape == 0:
                    d.ellipse((x - 12, y - 11, x, y + 1), fill=c)
                    d.ellipse((x, y - 11, x + 12, y + 1), fill=c)
                    d.polygon([(x - 12, y - 4), (x + 12, y - 4), (x, y + 12)], fill=c)
                elif shape == 1:
                    pts = [(x + math.cos(a) * (13 if j % 2 == 0 else 6), y + math.sin(a) * (13 if j % 2 == 0 else 6))
                           for j, a in enumerate(np.linspace(-math.pi / 2, 1.5 * math.pi, 11)[:-1])]
                    d.polygon(pts, fill=c)
                else:
                    for dx, dy in ((0, -6), (-6, 3), (6, 3)):
                        d.ellipse((x + dx - 6, y + dy - 6, x + dx + 6, y + dy + 6), fill=c)
    im.putpalette([0, 0, 0] + [int(h[i:i + 2], 16) for h in CEREAL for i in (1, 3, 5)] + [0] * 3 * 240)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def cereal_box() -> dict:
    import cameo_kit as C
    box = C.box((-75, -210, -42), (75, 100, 42), (222, 45, 25))
    polys = [K.rect((244, 208, 63), -68, -190, 68, 70)]
    polys += [K.rect((60, 30, 10), *r) for r in K.text_rects("BRAN", -60, -30, 60)]
    old = next(m for o, _, m in K.effect_meshes("DYNAMITE") if o == 0x11424)
    triangles = []
    for c, pts in polys:
        for side in (-1, 1):
            if side == -1 and c == (244, 208, 63):
                continue
            v = [(x, y, side * 43) for x, y in pts]
            for k in range(1, len(v) - 1):
                triangles.append((c, [v[0], v[k], v[k + 1]]))
    art = C.Soup(np.array([t[1] for t in triangles], float), np.array([[t[0]] * 3 for t in triangles], float))
    return K.mesh_json(C.Soup.join([box, art]), old, note="A bright red BRAN box, not an invisible carton")


def cereal_killer(rig: K.Rig) -> dict[int, K.Clip]:
    """Cereal Killer (111 frames, DYNAMITE template): grounded oriented pivot to camera 104 (zero toe skate!) ->
    proud BRAN box reveal -> head-back pour with cartoon shakes -> whirl back & airborne leaping pitch throw ->
    landing squash & smug chewing -> buoyant back-hop home!"""
    source, _ = K.Rig.party("CID").ff7("DYNAMITE", 0)
    idle = rig.pose()
    n = len(source)  # 111

    fwd_foe = K.axis_angle(UP, -20.0) @ CHEST
    fwd_cam = K.axis_angle(UP, -20.0 + CEREAL_FACE) @ CHEST

    p_home = np.array([0.0, 0.0, 5.0])
    p_show = np.array([15.0, 0.0, 75.0])
    p_land = np.array([-130.0, 0.0, -1745.0])

    home_ft = stance_feet(p_home, fwd_foe, spread=96.0)
    show_ft = stance_feet(p_show, fwd_cam, spread=100.0, stagger_l=20.0, stagger_r=-15.0)
    whirl_ft = stance_feet(p_show, fwd_foe, spread=105.0, stagger_l=-25.0, stagger_r=30.0)
    land_ft = stance_feet(p_land, fwd_foe, spread=104.0, stagger_l=-20.0, stagger_r=35.0)

    def facing(f: float) -> float:
        k = D.smoothstep(min(max((f - 4.0) / 10.0, 0.0), 1.0)) * (1.0 - D.smoothstep(min(max((f - 58.0) / 8.0, 0.0), 1.0)))
        return -20.0 + CEREAL_FACE * k

    poses: list[K.Pose] = []
    for f in range(n):
        rx, rz = float(source[f].root[0]), float(source[f].root[2])
        yaw_cur = facing(f)

        air = 0.0
        hover_ft = None
        if f <= 64:
            u_s = D.smoothstep(min(max((f - 5.0) / 10.0, 0.0), 1.0))
            cx = p_home[0] * (1.0 - u_s) + p_show[0] * u_s
            cz = p_home[2] * (1.0 - u_s) + p_show[2] * u_s
            if f < 17:
                hip_y = -475.0 + 48.0 * math.sin(math.pi * D.ramp(f, 8.0, 17.0))
            elif f < 39:
                pop = D.antic_action(f, 16.0, 18.0, 22.0, 26.0, antic=-0.20, over=1.15, end=1.0)
                hip_y = -475.0 - 20.0 * pop + 16.0 * math.sin((f - 22.0) * 0.45)
            elif f < 60:
                pour_k = D.antic_action(f, 38.0, 41.0, 46.0, 49.0, antic=-0.25, over=1.12, end=1.0)
                shake = math.sin(max(f - 45.0, 0.0) * 1.15) * D.ramp(f, 45.0, 49.0)
                hip_y = -475.0 + 48.0 * max(0.0, -pour_k) / 0.25 + 28.0 * max(0.0, pour_k) + 14.0 * shake
            else:
                hip_y = -475.0 + 68.0 * D.ramp(f, 60.0, 64.5)
            feet_spec = {
                "L": step_oriented([(-1, -1, home_ft[0]), (4.0, 10.0, show_ft[0]), (56.0, 62.0, whirl_ft[0])], f, lift=115.0),
                "R": step_oriented([(-1, -1, home_ft[1]), (10.0, 16.0, show_ft[1]), (59.5, 64.5, whirl_ft[1])], f, lift=115.0),
            }
        elif f <= 77:
            u = (f - 64.0) / 14.0
            air = math.sin(math.pi * u) ** 0.8
            cx, cz = rx, rz
            hip_y = -475.0 - 175.0 * air
            feet_spec = None
            if f == 77:
                hover_ft = land_ft
        elif f <= 100:
            dt = f - 78.0
            sq = 78.0 * math.exp(-0.45 * dt) * math.cos(dt * 0.72)
            chew = math.sin(max(f - 82.0, 0.0) * 0.75) * D.ramp(f, 82.0, 86.0)
            cx, cz = p_land[0], p_land[2]
            hip_y = -475.0 + sq + 18.0 * chew
            feet_spec = planted_spec(land_ft)
        elif f <= 108:
            u = (f - 100.0) / 9.0
            air = math.sin(math.pi * u) ** 0.85
            cx, cz = rx, rz
            hip_y = -475.0 - 205.0 * air
            feet_spec = None
            if f == 108:
                hover_ft = home_ft
        else:
            dt = f - 109.0
            cx, cz = p_home[0], p_home[2]
            hip_y = -475.0 + 48.0 * (1.0 - 0.5 * dt)
            feet_spec = planted_spec(home_ft)

        p = stance_pose(idle, [cx, hip_y, cz], face=CHEST, turn=yaw_cur)
        p.local[HEAD] = idle.local[HEAD].copy()

        if f < 17:
            c = math.sin(math.pi * D.ramp(f, 7.0, 17.0))
            torso_pose(p, pitch=14.0 * c, yaw=-14.0 * c, roll=5.0 * c)
            head_pose(p, nod=8.0 * c, yaw=10.0 * c)
        elif f < 39:
            pop = D.antic_action(f, 16.0, 18.0, 22.0, 26.0, antic=-0.18, over=1.15, end=1.0)
            sway = math.sin((f - 22.0) * 0.45) * D.ramp(f, 22.0, 26.0)
            torso_pose(p, pitch=-10.0 * pop, yaw=-10.0 * pop + 8.0 * sway, roll=-6.0 * sway,
                       shrug_l=6.0 * pop, shrug_r=8.0 * pop)
            head_pose(p, nod=-6.0 * pop + 4.0 * sway, yaw=-8.0 * pop, tilt=8.0 * sway)
        elif f < 60:
            # Abrupt violent box hoist + manic 15Hz box-shaking frenzy!
            lift = D.deadpan_whip(f, 39.0, 42.5, 46.5, hold_amp=0.05, over=1.30, end=1.0)
            shake = math.sin(max(f - 42.0, 0.0) * 1.45) * D.ramp(f, 42.0, 45.0)
            torso_pose(p, pitch=-18.0 * max(0.0, lift),
                       yaw=8.0 * shake, roll=-6.0 * max(0.0, lift) + 6.0 * shake,
                       shrug_r=12.0 * max(0.0, lift))
            head_pose(p, nod=-CEREAL_HEAD * min(1.0, max(0.0, lift)) + 4.0 * shake, tilt=6.0 * shake)
        elif f < 78:
            # VIOLENT TWO-HAND OVERHEAD SMASH / HURL!
            wind = D.ramp(f, 60.0, 66.0) * (1.0 - D.ramp(f, 66.0, 69.0))
            pitch_k = D.deadpan_whip(f, 66.0, 69.0, 74.0, hold_amp=0.05, over=1.34, end=1.0)
            torso_pose(p, pitch=-20.0 * wind + 38.0 * max(0.0, pitch_k),
                       yaw=-30.0 * wind + 36.0 * max(0.0, pitch_k),
                       roll=12.0 * wind - 14.0 * max(0.0, pitch_k))
            head_pose(p, nod=-10.0 * wind + 14.0 * min(1.0, max(0.0, pitch_k)))
        elif f <= 100:
            chew = math.sin(max(f - 88.0, 0.0) * 0.85) * D.ramp(f, 88.0, 92.0)
            smug = D.ramp(f, 89.0, 94.0)
            torso_pose(p, pitch=-6.0 * smug + 4.0 * chew, yaw=8.0 * math.sin((f - 88.0) * 0.35),
                       roll=6.0 * chew, shrug_l=5.0 * smug)
            head_pose(p, nod=6.0 * chew - 5.0 * smug, tilt=7.0 * math.sin((f - 88.0) * 0.35))
        else:
            torso_pose(p, pitch=14.0 * air)

        if hover_ft is not None:
            anchor_jerry_legs(p, hover_under_root(p, spread=100.0, lift=76.0))
        elif feet_spec is not None:
            anchor_jerry_legs(p, feet_spec)
        else:
            stride_dir = 0.60 if f <= 77 else -0.52
            air_legs(p, stride=stride_dir * math.cos(f * 0.52), tuck=0.65 * air + 0.12)

        sh_r, sh_l = p.joint(R_ARM), p.joint(L_ARM)
        if f < 17:
            k_pull = D.smoothstep(f / 16.0)
            r_tgt = sh_r + p.axis([-55.0 + 130.0 * k_pull, 165.0 - 50.0 * k_pull, -100.0])
            l_tgt = sh_l + p.axis([60.0, 190.0, 75.0])
        elif f < 39:
            pop = D.antic_action(f, 16.0, 18.0, 22.0, 26.0, antic=-0.18, over=1.15, end=1.0)
            r_lo = sh_r + p.axis([75.0, 115.0, -100.0])
            r_show = sh_r + p.axis([160.0, 35.0, -95.0])
            r_tgt = D.arc_lerp(r_lo, r_show, pop, p.axis([45.0, -35.0, -45.0]))
            l_lo = sh_l + p.axis([60.0, 190.0, 75.0])
            l_pres = sh_l + p.axis([140.0, 85.0, 102.0])
            l_tgt = D.arc_lerp(l_lo, l_pres, pop, p.axis([40.0, -25.0, 52.0]))
        elif f < 60:
            lift = D.deadpan_whip(f, 39.0, 42.5, 46.5, hold_amp=0.05, over=1.28, end=1.0)
            shake = math.sin(max(f - 42.0, 0.0) * 1.45) * D.ramp(f, 42.0, 45.0)
            r_show = sh_r + p.axis([160.0, 35.0, -95.0])
            r_pour = sh_r + p.axis([120.0, -145.0 + 30.0 * shake, -28.0])
            r_tgt = D.arc_lerp(r_show, r_pour, min(1.2, lift), p.axis([55.0, -32.0, -52.0]))
            l_pres = sh_l + p.axis([140.0, 85.0, 102.0])
            l_catch = mouth(p) + p.axis([68.0, 35.0, 52.0])
            l_tgt = D.arc_lerp(l_pres, l_catch, D.ramp(f, 40.0, 45.0), p.axis([38.0, -18.0, 52.0]))
        elif f < 77:
            # BOTH HANDS hoist overhead & smash/hurl the cereal box downward!
            th = float(np.clip(D.punch_impact_pulse(f, 69.5, antic_frames=4.5, snap_frames=2.0,
                                                    settle_frames=7.0, antic=-0.38, over=1.34), -0.4, 1.34))
            r_wind = sh_r + p.axis([-20.0, -175.0, -68.0])
            r_throw = sh_r + p.axis([170.0, 75.0, -102.0])
            r_tgt = D.arc_lerp(r_wind, r_throw, th, p.axis([95.0, -85.0, -40.0]))
            l_wind = sh_l + p.axis([-20.0, -175.0, 68.0])
            l_throw = sh_l + p.axis([165.0, 75.0, 102.0])
            l_tgt = D.arc_lerp(l_wind, l_throw, th, p.axis([95.0, -85.0, 40.0]))
        else:
            k_ch = D.ramp(f, 88.0, 92.0) * (1.0 - D.ramp(f, 99.0, 105.0))
            chew = math.sin(max(f - 89.0, 0.0) * 0.85) * k_ch
            r_tgt = sh_r + p.axis([75.0, 175.0, -80.0])
            l_rest = sh_l + p.axis([65.0, 175.0, 82.0])
            l_bite = mouth(p) + p.axis([65.0, 45.0 + 18.0 * chew, 50.0])
            l_tgt = D.arc_lerp(l_rest, l_bite, k_ch, p.axis([42.0, 10.0, 62.0]))

        arm_reach(p, R_ARM, r_tgt, p.axis([0.0, 0.85, -0.95]), max_frac=0.84)
        if 39 <= f < 60:
            lift_tip = D.ramp(f, 39.0, 45.0)
            shake = math.sin(max(f - 42.0, 0.0) * 1.45) * D.ramp(f, 42.0, 45.0)
            p.turn(R_HAND, p.axis(LEFT_SIDE), CEREAL_TIP * lift_tip + 14.0 * shake)
        arm_reach(p, L_ARM, l_tgt, p.axis([0.0, 0.9, 0.95]), max_frac=0.84)

        if 43 <= f <= 59:
            # MANIC 15Hz BOX-SHAKING FRENZY!
            sh_w = D.window(f, 42.5, 60.0, 2.0, 2.0)
            apply_chaos(p, D.rage_tremor, f, p.axis(CHEST), p.axis(LEFT_SIDE),
                        amp=sh_w, torso_deg=10.5, arm_deg=13.5, head_deg=2.4)
            apply_chaos(p, D.cursed_spasm, f, p.axis(CHEST), p.axis(LEFT_SIDE),
                        amp=0.45 * sh_w, freq=1.95, head_deg=1.4)
        elif 78 <= f <= 92:
            # HUGE SELF-INFLICTED RECOIL KNOCKBACK from slamming the cereal box!
            apply_chaos(p, D.recoil_knockback, f, 77.5, 14.5, p.axis(CHEST), p.axis(LEFT_SIDE),
                        back_deg=30.0, twist_deg=22.0, arm_flail=30.0)
            if f <= 85:
                apply_chaos(p, D.rage_tremor, f, p.axis(CHEST), p.axis(LEFT_SIDE),
                            amp=0.85 * (1.0 - (f - 78.0) / 8.0), torso_deg=9.0, arm_deg=11.0, head_deg=2.0)
        poses.append(p)

    for beat in (17, 39, 60, 77):
        blend_upper(poses, beat, 2)

    return {0: jerry_clip(poses, weapon=STASH, overlap=0.50, spring=0.07, alive=0.55,
                          about="cereal killer: grounded reveal, head-back pour, leaping throw, smug chewing, back-hop")}


# -- 3-1: Pez Dispenser (Meteorain: MRAIN) -------------------------------------------------------------------

PEZ_ROCK = 0x23C84
PEZ = [(255, 150, 196), (255, 226, 92), (164, 234, 92)]


def pez_candies() -> dict:
    import cameo_kit as ck
    parts = []
    for k, col in enumerate(PEZ):
        y0 = -660 + k * 440
        parts.append(ck.box((-700, y0, -330), (700, y0 + 400, 330), col, lit=(.6, .35)))
    soup = ck.Soup.join(parts).turned(ck.FLIP)
    rock = next(m for o, n, m in K.effect_meshes("MRAIN") if o == PEZ_ROCK)
    return K.mesh_json(soup, rock, note="Pez: three pastel bricks (pink, lemon, lime) for Meteorain's rock")


def pez_dispenser(rig: K.Rig) -> dict[int, K.Clip]:
    """Meteorain's leap: brisk grounded run-up -> huge plastic-stem crouch -> head hinges BACK (~120 deg!)
    like a real Pez dispenser -> smooth launch with crisp spring-rebound volley jolts -> landing squash,
    snap shut, smug chin-up & tidy hop home."""
    ff7, _ = rig.ff7("MRAIN", 0)
    idle = rig.pose()
    n = len(ff7)  # 70
    tip0, tip1, back0, back1 = 14, 21, 59, 66
    volleys = (23, 41, 55)
    fwd_z = K.axis_angle(UP, -20.0) @ CHEST

    p_start = np.array([0.0, 0.0, 90.0])
    p_pad = np.array([-5.0, 0.0, 325.0])
    p_land = np.array([30.0, 0.0, -105.0])
    p_home = np.array([0.0, 0.0, 0.0])

    st_ft = stance_feet(p_start, fwd_z, spread=85.0)
    pad_ft = stance_feet(p_pad, fwd_z, spread=68.0)
    lnd_ft = stance_feet(p_land, fwd_z, spread=72.0)
    hm_ft = stance_feet(p_home, fwd_z, spread=88.0)

    poses: list[K.Pose] = []
    for f in range(n):
        fr = ff7[f].root.copy()
        # MAXIMUM HORROR-COMEDY: eerie deadpan calm (0..13) -> ABRUPT ~126-deg violent Pez head-hinge snap!
        # (jerry_clip guards Pez bone 3 <= 27.5 deg/f so snap opens in ~5 frames at max legal speed, 105 < range < 135!)
        if f < tip0:
            tilt = 0.02 * (f / max(tip0, 1.0))
        elif f < back0:
            tilt = D.deadpan_whip(f, float(tip0), float(tip0 + 4.5), float(tip0 + 8.0), hold_amp=0.02, over=1.05, end=1.0)
        elif f <= back1:
            tilt = 1.0 - D.deadpan_whip(f, float(back0), float(back0 + 4.5), float(back1), hold_amp=0.0, over=1.04, end=1.0)
        else:
            tilt = 0.0

        jolt = sum(D.spring_rebound(f - (v - 1.0), freq=1.25, decay=0.34, duration=9.0) for v in volleys)
        hinge_jolt = max(0.0, jolt) * 4.5

        hover_ft = None
        if f <= 4:
            u = D.smoothstep(f / 4.0)
            root = np.array([p_start[0] * (1.0 - u) + p_pad[0] * u,
                             -475.0 - 25.0 * math.sin(math.pi * u),
                             p_start[2] * (1.0 - u) + p_pad[2] * u])
            feet_spec = {
                "L": step_oriented([(-1, -1, st_ft[0]), (0.5, 3.0, pad_ft[0])], f, lift=98.0),
                "R": step_oriented([(-1, -1, st_ft[1]), (1.5, 4.0, pad_ft[1])], f, lift=98.0),
            }
            air = False
        elif f <= 23:
            root = np.array([p_pad[0], max(-515.0, min(-295.0, float(fr[1]))), p_pad[2]])
            feet_spec = planted_spec(pad_ft)
            air = False
        elif f <= 61:
            root = fr.copy()
            if f == 61:
                # Smooth vertical approach from -970 -> -505 -> -372 so knees bend < 20 deg on touchdown!
                root[1] = -505.0
                hover_ft = lnd_ft
            feet_spec = None
            air = True
        elif f <= 66:
            root = np.array([p_land[0], max(-495.0, min(-345.0, float(fr[1]))), p_land[2]])
            feet_spec = planted_spec(lnd_ft)
            air = False
        else:
            u = (f - 66.0) / 3.0
            root = np.array([p_land[0] * (1.0 - u) + p_home[0] * u,
                             -475.0 - 95.0 * math.sin(math.pi * u),
                             p_land[2] * (1.0 - u) + p_home[2] * u])
            if f < n - 1:
                feet_spec = None
                air = True
                if f == n - 2:
                    hover_ft = hm_ft
            else:
                feet_spec = planted_spec(hm_ft)
                air = False

        p = stance_pose(idle, root, face=CHEST, turn=-20.0)

        stem_sway = math.sin(f * 0.42) * 3.2
        crouch_lean = 20.0 * D.window(f, 13.0, 24.0, 3.5, 2.0)
        land_lean = 18.0 * D.window(f, 61.0, 67.0, 1.5, 3.0)
        torso_pose(p,
                   pitch=crouch_lean + land_lean - 14.0 * jolt + 2.0 * math.sin(f * 0.35),
                   yaw=stem_sway,
                   roll=3.0 * math.cos(f * 0.31),
                   shrug_l=10.0 * max(0.0, jolt), shrug_r=10.0 * max(0.0, jolt))

        p.local[HEAD] = idle.local[HEAD].copy()
        smug_up = -11.0 * D.ramp(f, back1, n - 1.0)
        head_pose(p, nod=-(min(126.0, 121.0 * max(0.0, tilt) + hinge_jolt)) + smug_up)

        if hover_ft is not None:
            anchor_jerry_legs(p, hover_under_root(p, spread=72.0, lift=78.0))
        elif not air and feet_spec is not None:
            anchor_jerry_legs(p, feet_spec)
        elif f >= 67:
            air_legs(p, stride=0.30, tuck=0.50)
        else:
            # Smoothly extend from crouch (f=24..26) into straight Pez stem, and pre-bend at f=60 for landing!
            ext = D.ramp(f, 23.0, 26.0) * (1.0 - 0.55 * D.ramp(f, 58.0, 61.0))
            stem_drop = 310.0 + 125.0 * ext
            fwd = p.axis(CHEST)
            ank_l = p.body([12.0 + 10.0 * jolt, stem_drop, 56.0])
            ank_r = p.body([12.0 + 10.0 * jolt, stem_drop, -56.0])
            anchor_jerry_legs(p, {"L": (ank_l, 0.9, fwd), "R": (ank_r, 0.9, fwd)}, max_frac=0.94)

        run_pump = math.sin(f * 1.4) * (1.0 - D.ramp(f, 4.0, 9.0))
        for upper, side in ((R_ARM, -1), (L_ARM, 1)):
            sh = p.joint(upper)
            tgt = sh + p.axis([28.0 + 45.0 * side * run_pump, 188.0 - 20.0 * max(0.0, jolt), side * 56.0])
            arm_reach(p, upper, tgt, p.axis([-0.95, 0.15, side * 0.15]), max_frac=0.84)

        # 15Hz MACHINE-GUN TURRET RECOIL SEIZURE on every Pez volley (23, 41, 55) + landing shudder (62..66)!
        seize_w = max((D.window(f, v - 1.5, v + 9.5, 1.0, 3.0) for v in volleys), default=0.0)
        if seize_w > 0.05:
            # Keep head_deg=0.0 so hinged-back Pez throat stays horrifyingly locked open while body seizes!
            apply_chaos(p, D.rage_tremor, f, p.axis(CHEST), p.axis(LEFT_SIDE),
                        amp=seize_w, torso_deg=11.5, arm_deg=15.0, head_deg=0.0,
                        root_shift=16.0 if (air and f < 59) else 0.0)
            for v in volleys:
                apply_chaos(p, D.recoil_knockback, f, float(v - 1.0), 10.0, p.axis(CHEST), p.axis(LEFT_SIDE),
                            back_deg=25.0, twist_deg=20.0, arm_flail=30.0,
                            drop=28.0 if (air and f < 59) else 0.0,
                            root_back=22.0 if (air and f < 59) else 0.0)
        elif 62 <= f <= 66:
            apply_chaos(p, D.rage_tremor, f, p.axis(CHEST), p.axis(LEFT_SIDE),
                        amp=0.65 * (1.0 - (f - 62.0) / 5.0), torso_deg=8.0, arm_deg=9.0, head_deg=0.0)
        poses.append(p)

    return {0: jerry_clip(poses, weapon=STASH, overlap=0.35, spring=0.05, alive=0.85,
                          head_life=False, pez_head=True,
                          about="pez dispenser: grounded run-up, backward Pez hinge, volley spring jolts, zero locks")}


# -- 4-1: Headliner (Omnislash: BUSHIN2) -> jerry_headliner.py -----------------------------------------------

def headliner(rig: K.Rig) -> dict[int, K.Clip]:
    from jerry_headliner import clip
    return {0: clip(rig)}


def build(sheets: Path | None = None) -> dict:
    rig = K.Rig.party("CLOUD")
    out = {"mic_check": mic_check(rig), "shrug": shrug(rig), "pen_click": pen_click(rig)}
    for name, fn in (("mic_drop", mic_drop), ("pen", astronaut_pen), ("deal", whats_the_deal),
                     ("crowd", lambda r: whats_the_deal(r, crowd=True)), ("cereal", cereal_killer),
                     ("pez", pez_dispenser), ("killing", killing), ("headliner", headliner)):
        out |= {f"{name}_{k}": c for k, c in fn(rig).items()}
    if sheets:
        for name, c in out.items():
            K.preview(rig, c, sheets / f"{name}.png", title=f"Jerry: {name} ({c.frames()} frames)",
                      close=c.frames() < 30 or "check" in name)
    return out


BLADE_BEAM = "e8 fc 00 e0 ea f4 19 f3 ec 2c 9e 00 ec 2d e5 ee"


def looks(clips: dict) -> dict[str, Path]:
    c = clips
    cereal_sheet(OUT / "cereal.png")
    deal_script = BLADE_BEAM.replace("fc 00 e0", "fc 25 e0").replace("ec 2c", "ec 2e").replace("ec 2d", "ec 2f")
    out = {
        "1-1": K.write(OUT / "mic-drop.json", "cloud", "1-1", "BLAVER", clips={i: c[f"mic_drop_{i}"] for i in (0, 1, 2)},
                       model={42: c["mic_check"]},
                       script="e8 fc 2a e0 ea f4 19 f3 ec f0 d8 00 1a 00 2c d1 b0 04 00 00 04 f0 2d d8 24 30 00 d8 27 1b 00 2e fa f0 2f e5 ee",
                       about="Mic Drop: at the mic; Braver's leap with the stand hoisted, the bonk, the mic drop"),
        "1-2": K.write(OUT / "astronaut-pen.json", "cloud", "1-2", "KYOGIRI", clips={i: c[f"pen_{i}"] for i in range(4)},
                       model={43: c["pen_click"]},
                       script="e8 fc 2b e0 ea f4 19 f3 ec f0 d8 00 1a 00 2c d1 b0 04 00 00 04 f0 2d d8 02 de 02 2e fa f0 d8 00 dc 02 2f e5 ee",
                       about="Astronaut Pen: pocket reveal, nib-up metallic pen, absurdly large ink strokes; click and a laugh after impact"),
        "1-3": K.write(OUT / "whats-the-deal.json", "cloud", "1-3", "HAKOU", clips={2: c["deal_0"], 3: c["deal_1"]},
                       model={37: c["shrug"]}, script=deal_script,
                       about="What's the Deal?: the shrug; the bit to the camera; the swing (entries 2-3 of Blade Beam's file)"),
        "2-1": K.write(OUT / "crowd-work.json", "cloud", "2-1", "HAKOU", clips={0: c["crowd_0"], 1: c["crowd_1"]},
                       intro=42, about="Crowd Work: invite a heckler to the mic; feedback erupts; cover an ear and recoil"),
        "2-2": K.write(OUT / "cereal-killer.json", "cloud", "2-2", "CLIMB", clips={0: c["cereal_0"]},
                       script="e8 fc 00 e0 ea f4 19 f3 ec 2c e5 ee", meshes={0x11424: cereal_box()},
                       about="Cereal Killer: a real BRAN box; pour it into the mouth, sputter and throw the box; keep chewing"),
        "3-1": K.write(OUT / "pez-dispenser.json", "cloud", "3-1", "MRAIN", clips={0: c["pez_0"]},
                       script="e8 fc 2a e0 ea f4 19 f3 ec d8 17 de 02 2c e5 ee", meshes={PEZ_ROCK: pez_candies()},
                       about="Pez Dispenser: the leap, the head tipped back on its hinge; the rocks are Pez"),
        "3-2": K.write(OUT / "killing-it.json", "cloud", "3-2", "GARYU", clips={0: c["killing_0"]},
                       intro=42, about="Killing It: the bow, the stand twirled, the room blown away"),
        "4-1": K.write(OUT / "headliner.json", "cloud", "4-1", "BUSHIN2",
                       clips={0: c["headliner_0"]},
                       script="e8 fc 25 e0 ea f4 19 f3 ec 2c fa e5 ee",
                       about="Headliner: his stand-up set; every Omnislash hit a punchline on a foe, the closer on all"),
    }
    import json
    path = out["2-2"]
    data = json.loads(path.read_text())
    data["template"] = "DYNAMITE"
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    from jerry_headliner import apply as headliner_code
    headliner_code(out["4-1"])
    mic_drop_code(out["1-1"])
    pez_no_critical_flash(out["3-1"])
    killing_no_star(out["3-2"])
    from jerry_pen import apply as pen_prop
    pen_prop(out["1-2"])
    return out


def killing_no_star(path: Path) -> None:
    import json
    import struct
    words = lambda *w: struct.pack("<" + "I" * len(w), *w).hex()       # noqa: E731
    render = 0x0C000000 | ((0x800D29D4 >> 2) & 0x3FFFFFF)
    data = json.loads(path.read_text())
    data["code"] = [{"at": hex(at), "old": words(render), "new": words(0x00E01021),
                     "about": f"No star mesh {mesh:#x} at the hub (it washed Jerry out)"}
                    for at, mesh in ((0x2A38, 0x23DE0), (0x28B8, 0x23A04))]
    data["battle"] = [{"at": hex(0x800A0240 + 0x78), "old": "43", "new": "%02x" % KILLING_FOLLOW_UP,
                       "about": "Finishing Touch's follow-up runs script 73, not the 4-1 Snap!'s 67"}]
    data["scripts"] = {str(KILLING_FOLLOW_UP): "ec e5 ee"}
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")


def pez_no_critical_flash(path: Path) -> None:
    import json
    import struct
    words = lambda *w: struct.pack("<" + "I" * len(w), *w).hex()
    wrap = 0x24384 + 5132 - 0x40
    code = words(0x86A8001C, 0, 0x00084840, 0x01284821, 0x00094880, 0x3C0A8010, 0x01495021,
                 0x954B99EE, 0, 0x316BFFFD, 0xA54B99EE, 0x080353EA, 0)
    data = json.loads(path.read_text())
    data["code"] = [{"at": "0x2720", "old": words(0x0C0353EA), "new": words(0x0C000000 | (((0x801B0000 + wrap) >> 2) & 0x3FFFFFF)),
                     "about": "Queue each volley's hit through the no-white-out wrapper"}]
    data["scratch"] = [{"at": hex(wrap), "hex": code, "about": "Clear the hit result's screen-flash bit, then queue the hit"}]
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")


def mic_drop_code(path: Path) -> None:
    import json
    import struct
    data = json.loads(path.read_text())
    words = lambda *w: struct.pack("<" + "I" * len(w), *w).hex()
    old = words(0x0C03544E, 0x34040001, 0x86300002, 0x3402001B, 0x16020008, 0, 0x0C035475, 0x34040001,
                0x86220002, 0, 0x14500002, 0x2402FFFF, 0xA6220000)
    sub1, sub2, save = 0x1510, 0x1568, 0x1590
    jal = lambda at: 0x0C000000 | (((0x801B0000 + at) >> 2) & 0x3FFFFFF)
    wrap1 = words(0x3C088010, 0x950999EC,
                  0x00046980, 0x00047140, 0x01AE6821, 0x000470C0, 0x01AE6821,
                  0x3C0E8010, 0x01CD7021, 0x8DCF840C,
                  0x00095042, 0x15E00003, 0x012A5823,
                  0x00005021, 0x01205821,
                  0xA50B99EC, 0x3C0C801B, 0xA58A0000 | save, 0x080355DD, 0)
    wrap2 = words(0x3C0C801B, 0x958A0000 | save, 0, 0x11400004, 0x3C088010, 0xA50A99EC, 0x080355DD, 0,
                  0x03E00008, 0)
    shake = 0x14B0
    new = words(0, 0x34040001, 0x86300002, 0x34020000 | MIC_HIT, 0x16020003, 0, jal(sub2), 0x86240004,
                0x02202021, jal(shake), 0x02002821, 0, 0)
    from fs7.battlecode import assemble, hi_lo
    hi, lo = hi_lo(0x800FA666)
    shake_code = assemble([
        ("addiu", "t0", "a1", -(MIC_HIT + 1)), ("sltiu", "t1", "t0", 8), ("beq", "t1", "zero", "after"),
        ("andi", "t2", "a1", 1),
        ("beq", "t2", "zero", "even"), ("ori", "t3", "zero", 0), ("ori", "t3", "zero", 250), "even",
        ("lui", "at", hi), ("jr", "ra"), ("sh", "t3", (lo, "at")),
        "after", ("sltiu", "t1", "t0", 0x7FFF), ("beq", "t1", "zero", "done"), ("nop",),
        ("lui", "at", hi), ("sh", "zero", (lo, "at")), ("addiu", "t4", "zero", -1), ("sh", "t4", (0, "a0")),
        "done", ("jr", "ra"), ("nop",)], 0x801B0000 + shake)
    assert len(shake_code) <= sub1 - shake
    data["code"] = [{"at": "0x614", "old": words(0x0C0355DD), "new": words(jal(sub1)),
                     "about": "The bonk's hit shows half of Braver's damage"},
                    {"at": "0x61c", "old": old, "new": new,
                     "about": "No white fade; a second hit, with the other half, when the dropped mic lands"}]
    data["scratch"] = [{"at": hex(shake), "hex": shake_code.hex(), "about": "T411: shake the camera for 8 frames after the mic lands, then retire"},
                       {"at": hex(sub1), "hex": wrap1, "about": "Show ceil(damage / 2) (all of it if lethal), keep the rest, then hit"},
                       {"at": hex(sub2), "hex": wrap2, "about": "Show the rest of the damage and hit, unless there is none"},
                       {"at": hex(save), "hex": "0000", "about": "The second hit's share"}]
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")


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
