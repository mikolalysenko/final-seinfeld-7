"""Disney cartoon animation principles for Final Seinfeld 7 Snap! clips (T617).

Built on `snap_kit` for FF7 battle skeletons (15 fps, y-down model space). Every
helper is designed so character recipes keep their exact hit clocks, camera
beats, props, byte budgets, and test invariants while gaining:

  - Anticipation (build-up), snappy release, overshoot & cushioned settle
    (`antic_action`, `antic_pulse`, `ease_out_back`, `ease_in_back`, `spring_rebound`)
  - Curved 3D arcs instead of straight-line limb slides (`arc_lerp`, `swing_arc`)
  - Soft-clamped, twist-clean two-bone IK that prevents hyperextended locks and
    elbow/knee flips (`soft_two_link`, `safe_reach`)
  - World-space foot anchoring & grounded Disney stepping that eliminates foot
    skate during crouches, leans, weight shifts, and walks
    (`anchor_legs`, `step_foot`, `step_root`, `replant_ff7_feet`)
  - Organic moving holds, asymmetric breathing, and contrapposto (`moving_hold`,
    `breath_wave`)
  - Successive breaking of joints / overlapping action & follow-through in SO(3)
    (`apply_overlap`, `guard_poses`)
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

import snap_kit as K

FPS = K.FPS
UP = np.array([0.0, -1.0, 0.0])
DOWN = np.array([0.0, 1.0, 0.0])

# Verified battle-skeleton bone roles (from base disc 1)
RIG_SPECS: dict[str, dict] = {
    "CLOUD": {
        "head": 3, "spine": (1, 2), "collars": (4, 9),
        "arms": {"L": (6, 7, 8), "R": (11, 12, 13)},
        "legs": {"L": (15, 16, 17, 18), "R": (20, 21, 22, 23)},
        "ankle_h": 70.0, "neck": [(3, 45.0, 8.0)], "limb_speed": 28.0,
    },
    "BARRETT": {
        "head": 3, "spine": (1, 2), "collars": (4, 9),
        "arms": {"L": (6, 7, 8), "R": (11, 12, None)},
        "legs": {"L": (14, 15, 16, 17), "R": (19, 20, 21, 22)},
        "ankle_h": 98.0, "neck": [(3, 48.0, 8.0)], "limb_speed": 40.0,
    },
    "TIFA": {
        "head": 2, "spine": (1,), "pelvis": 9, "collars": (24, 29),
        "arms": {"L": (26, 27, 28), "R": (31, 32, None)},
        "legs": {"L": (12, 13, 14, 15, 16), "R": (19, 20, 21, 22, 23)},
        "ankle_h": 56.0, "neck": [(2, 48.0, 8.0)], "limb_speed": 36.0,
    },
    "EARITH": {
        "head": 3, "spine": (1, 2), "collars": (9, 14),
        "arms": {"L": (11, 12, 13), "R": (16, 17, 18)},
        "legs": {"L": (20, 21, 22, 23), "R": (28, 29, 30, 31)},
        "ankle_h": 57.0, "neck": [(3, 48.0, 8.0)], "limb_speed": 26.0,
    },
    "RED13": {
        "head": 5, "neck_bone": 4, "spine": (1, 2, 3), "jaw": 14,
        "tail": (34, 35, 36, 37, 38, 39, 40),
        "legs": {
            "FA": (17, 18, 19, 20, 21), "FB": (23, 24, 25, 26, 27),
            "HA": (29, 30, 31, 32, 33), "HB": (42, 43, 44, 45, 46),
        },
        "ankle_h": 15.0, "neck": [(4, 78.0, 19.5), (5, 48.0, 11.5)], "limb_speed": 38.0,
    },
    "YUFI": {
        "head": 3, "spine": (1, 2), "collars": (7, 15),
        "arms": {"L": (9, 10, 12), "R": (17, 18, 19)},
        "legs": {"L": (21, 22, 23, 24, 25), "R": (27, 28, 29, 30, 31)},
        "ankle_h": 60.0, "neck": [(3, 48.0, 8.0)], "limb_speed": 38.0,
    },
    "KETCY": {
        "head": 14, "spine": (7, 12, 13),
        "arms": {"L": (18, 19, 20), "R": (23, 24, 25)},
        "tiger_arms": {"L": (8, 10, 11), "R": (43, 45, 46)},
        "legs": {"L": (1, 2, 3), "R": (4, 5, 6)},
        "ankle_h": 68.0, "neck": [(14, 48.0, 8.0)], "limb_speed": 12.0,
    },
    "CID": {
        "head": 3, "spine": (1, 2), "collars": (5, 13),
        "arms": {"L": (7, 8, 9), "R": (15, 16, 17)},
        "legs": {"L": (19, 20, 21, 22, 23), "R": (25, 26, 27, 28, 29)},
        "ankle_h": 80.0, "neck": [(3, 48.0, 8.0)], "limb_speed": 34.0,
    },
    "GALL": {
        "head": 16, "spine": (1, 2), "arms": {"L": (4, 5, 6), "R": (20, 21, 22)},
        "legs": {"L": (32, 33, 34), "R": (46, 47, 48)},
        "tail": (35, 36, 37, 38, 39, 40, 41, 42, 43, 44),
        "ankle_h": 110.0, "neck": [], "limb_speed": 12.0,
    },
    "DEATHGIG": {
        "head": 3, "spine": (1, 2), "arms": {"L": (6, 7, 8), "R": (14, 15, 16)},
        "legs": {"L": (21, 22, 23), "R": (25, 26, 27)},
        "ankle_h": 175.0, "neck": [], "limb_speed": 12.0,
    },
    "HELLMASK": {
        "head": 4, "spine": (1, 2, 3), "arms": {"L": (11, 12, 13), "R": (20, 21, 22)},
        "legs": {"L": (26, 27, 28), "R": (30, 31, 32)},
        "ankle_h": 81.0, "neck": [], "limb_speed": 12.0,
    },
    "CHAOS": {
        "head": 4, "spine": (1, 2, 3), "arms": {"L": (7, 8, 9), "R": (20, 21, 22)},
        "legs": {"L": (25, 26, 27), "R": (29, 30, 31)},
        "ankle_h": 220.0, "neck": [], "limb_speed": 12.0,
    },
}

_REST_CACHE: dict[int, K.Pose] = {}


def rest_pose(rig: K.Rig) -> K.Pose:
    """Cached rest stance pose for `rig` (avoids re-parsing animations per frame)."""
    key = id(rig)
    p = _REST_CACHE.get(key)
    if p is None:
        p = rig.pose()
        _REST_CACHE[key] = p
    return p


def _clamp01(t: float) -> float:
    return 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else float(t))


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip((np.trace(a.T @ b) - 1.0) * 0.5, -1.0, 1.0))))


# -- Disney timing, spacing, anticipation & overshoot curves ------------------------------------------

def smoothstep(t: float) -> float:
    t = _clamp01(t)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(t: float) -> float:
    t = _clamp01(t)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def ease_in(t: float, power: float = 2.4) -> float:
    return _clamp01(t) ** power


def ease_out(t: float, power: float = 2.4) -> float:
    return 1.0 - (1.0 - _clamp01(t)) ** power


def ease_in_out(t: float, power: float = 2.4) -> float:
    t = _clamp01(t)
    if t < 0.5:
        return 0.5 * ((2.0 * t) ** power)
    return 1.0 - 0.5 * ((2.0 * (1.0 - t)) ** power)


def ease_out_back(t: float, s: float = 1.70158) -> float:
    """Fast launch with cartoon overshoot past 1.0, then cushioned settle to 1.0."""
    t = _clamp01(t) - 1.0
    return 1.0 + (s + 1.0) * (t ** 3) + s * (t ** 2)


def ease_in_back(t: float, s: float = 1.70158) -> float:
    """Anticipation dip below 0.0 before accelerating smoothly into 1.0."""
    t = _clamp01(t)
    return (s + 1.0) * (t ** 3) - s * (t ** 2)


def ease_in_out_back(t: float, s: float = 1.5) -> float:
    """Anticipation dip, snappy middle whip, and overshoot settle."""
    t = _clamp01(t)
    c = s * 1.525
    if t < 0.5:
        return 0.5 * ((2.0 * t) ** 2 * ((c + 1.0) * 2.0 * t - c))
    u = 2.0 * t - 2.0
    return 0.5 * (u * u * ((c + 1.0) * u + c) + 2.0)


def ramp(f: float, a: float, b: float, curve: Callable[[float], float] = smoothstep) -> float:
    """0 before `a`, 1 after `b`, shaped by `curve` in between."""
    if b <= a:
        return 1.0 if f >= b else 0.0
    if f <= a:
        return 0.0
    if f >= b:
        return 1.0
    return curve((f - a) / (b - a))


def window(f: float, a: float, b: float, fade_in: float = 4.0, fade_out: float = 4.0,
           curve: Callable[[float], float] = smoothstep) -> float:
    """Smooth 0 -> 1 -> 0 envelope active on `[a, b]`."""
    return ramp(f, a, a + fade_in, curve) * (1.0 - ramp(f, b - fade_out, b, curve))


def antic_action(f: float, t_start: float, t_antic: float, t_peak: float, t_settle: float,
                 antic: float = -0.28, over: float = 1.18, end: float = 1.0) -> float:
    """Classic Disney 3-phase transition from 0 -> `end`:
    1. `[t_start, t_antic]`: coil back to `antic` (slow out into the coil)
    2. `[t_antic, t_peak]`: snappy explosive release past `end` to `over`
    3. `[t_peak, t_settle]`: cushioned overshoot settle with subtle rebound to `end`.
    """
    if f <= t_start:
        return 0.0
    if f <= t_antic:
        u = (f - t_start) / max(t_antic - t_start, 1e-6)
        return antic * ease_out(u, 2.0)
    if f <= t_peak:
        u = (f - t_antic) / max(t_peak - t_antic, 1e-6)
        # Fast acceleration out of the coil, crisp deceleration into overshoot peak
        return antic + (over - antic) * ease_out(u, 2.6)
    if f <= t_settle:
        u = (f - t_peak) / max(t_settle - t_peak, 1e-6)
        # Damped cosine settle from `over` to `end`
        return end + (over - end) * (1.0 - smoothstep(u)) * math.cos(u * math.pi * 0.65)
    return end


def antic_pulse(f: float, t_start: float, t_antic: float, t_peak: float, t_recover: float,
                antic: float = -0.28, over: float = 1.15) -> float:
    """Cartoon accent beat that starts at 0, coils back to `antic` at `t_antic`,
    explodes to `over` at `t_peak`, and settles smoothly back to 0 by `t_recover`."""
    if f <= t_start or f >= t_recover:
        return 0.0
    if f <= t_antic:
        u = (f - t_start) / max(t_antic - t_start, 1e-6)
        return antic * ease_out(u, 1.9)
    if f <= t_peak:
        u = (f - t_antic) / max(t_peak - t_antic, 1e-6)
        return antic + (over - antic) * ease_out(u, 2.5)
    u = (f - t_peak) / max(t_recover - t_peak, 1e-6)
    # Crisp decay with a subtle secondary under-bounce near 75% recovery
    return over * (1.0 - smoothstep(u)) * math.cos(u * math.pi * 0.58)


def spring_rebound(dt: float, freq: float = 0.60, decay: float = 0.24, duration: float = 14.0) -> float:
    """Damped physical recoil impulse starting at `dt = 0` (1.5-frame fast rise, damped oscillation)."""
    if dt <= 0.0 or dt >= duration:
        return 0.0
    rise = min(1.0, dt / 1.5)
    tail = 1.0 - smoothstep((dt - duration * 0.7) / max(duration * 0.3, 1.0))
    return rise * tail * math.exp(-decay * dt) * math.cos(dt * freq)


def breath_wave(f: float, period: float = 42.0, phase: float = 0.0) -> float:
    """Asymmetric organic breath (~[-1, 1]): slightly crisper inhale, cushioned exhale."""
    th = math.tau * f / period + phase
    return 0.82 * math.sin(th) + 0.18 * math.sin(2.0 * th - 0.55)


# -- 3D arcs (no robotic straight-line limb slides) ---------------------------------------------------

def arc_lerp(a, b, t: float, bulge, power: float = 1.0) -> np.ndarray:
    """Interpolate from 3D point `a` to `b` along a curved arc pushed out by `bulge`."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    tc = _clamp01(t)
    bell = math.sin(math.pi * tc) ** power if 0.0 < tc < 1.0 else 0.0
    return a * (1.0 - t) + b * t + np.asarray(bulge, float) * bell


def swing_arc(pivot, offset_a, offset_b, t: float, out_boost: float = 0.15, lift: float = 0.0) -> np.ndarray:
    """Swing a hand/prop around `pivot` along a radial arc from `offset_a` to `offset_b`,
    maintaining/boosting radius through the middle of the swing instead of cutting through the body."""
    pivot = np.asarray(pivot, float)
    va, vb = np.asarray(offset_a, float), np.asarray(offset_b, float)
    ra, rb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if ra < 1e-6 or rb < 1e-6:
        return pivot + va * (1.0 - t) + vb * t
    ua, ub = va / ra, vb / rb
    dot = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
    omega = math.acos(dot)
    tc = _clamp01(t)
    if omega < 1e-4:
        u = K.unit(ua * (1.0 - tc) + ub * tc)
    elif omega > math.pi - 1e-3:
        perp = K.unit(np.cross(ua, UP if abs(ua[1]) < 0.9 else np.array([1.0, 0.0, 0.0])))
        ang = tc * math.pi
        u = math.cos(ang) * ua + math.sin(ang) * perp
    else:
        s = math.sin(omega)
        u = (math.sin((1.0 - tc) * omega) * ua + math.sin(tc * omega) * ub) / s
    bell = math.sin(math.pi * tc)
    r = (ra * (1.0 - tc) + rb * tc) * (1.0 + out_boost * bell)
    return pivot + u * r + UP * (lift * bell)


# -- Soft-clamped, twist-clean two-bone IK ------------------------------------------------------------

def soft_two_link(start, target, la: float, lb: float, pole,
                  max_frac: float = 0.965, min_frac: float = 0.22) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-bone IK with soft extension cushion (prevents locked 180-deg knees/elbows)
    and smooth pole stabilization (prevents 180-deg pole flips when target aligns with pole)."""
    start, target = np.asarray(start, float), np.asarray(target, float)
    d = target - start
    raw = float(np.linalg.norm(d))
    reach_max = la + lb
    d_min = max(abs(la - lb) + 12.0, min_frac * reach_max)
    soft_start = 0.88 * reach_max
    soft_cap = max_frac * reach_max
    if raw <= d_min:
        dist = d_min
    elif raw > soft_start:
        span = max(soft_cap - soft_start, 1e-3)
        dist = soft_start + span * math.tanh((raw - soft_start) / span)
    else:
        dist = raw
    dh = d / raw if raw > 1e-6 else DOWN
    cos_a = float(np.clip((la * la + dist * dist - lb * lb) / (2.0 * la * dist), -1.0, 1.0))
    a = math.acos(cos_a)
    pole_v = np.asarray(pole, float)
    p = pole_v - np.dot(pole_v, dh) * dh
    pn = float(np.linalg.norm(p))
    if pn < 0.08 * max(float(np.linalg.norm(pole_v)), 1.0):
        # Smooth fallback perpendicular so the plane never flips discontinuously
        ref = np.array([1.0, 0.0, 0.0]) if abs(dh[0]) < 0.85 else np.array([0.0, 0.0, -1.0])
        fb = K.unit(ref - np.dot(ref, dh) * dh)
        w = _clamp01(pn / max(0.08 * max(float(np.linalg.norm(pole_v)), 1.0), 1e-6))
        p = K.unit((p / max(pn, 1e-9)) * w + fb * (1.0 - w))
    else:
        p = p / pn
    da = math.cos(a) * dh + math.sin(a) * p
    mid = start + la * da
    db = K.unit(start + dist * dh - mid)
    return da, db, mid


def safe_reach(pose: K.Pose, upper: int, target, pole, ref_pose: K.Pose | None = None,
               max_frac: float = 0.965, min_frac: float = 0.22, reset_from_ref: bool = True) -> K.Pose:
    """Solve two-bone IK for `upper` -> its child `lower` cleanly without hyperextension
    or accumulated axial twist flips.

    When `reset_from_ref=True`, resets `upper` and `lower` to their canonical rest local
    orientations before aiming so consecutive frames never accumulate 180-deg twist drift.
    """
    lower = next(i for i, p in enumerate(pose.rig.parents) if p == upper and i != upper)
    if reset_from_ref:
        ref = rest_pose(pose.rig) if ref_pose is None else ref_pose
        pose.local[upper] = ref.local[upper].copy()
        pose.local[lower] = ref.local[lower].copy()
    start = pose.joint(upper)
    la, lb = abs(pose.rig.lengths[upper]), abs(pose.rig.lengths[lower])
    da, db, _ = soft_two_link(start, target, la, lb, pole, max_frac=max_frac, min_frac=min_frac)
    pose.aim(upper, da)
    pose.aim(lower, db)
    return pose


# -- World-space foot anchoring & grounded stepping (eliminates foot skate!) --------------------------

def step_foot(pos_a, pos_b, f: float, f_start: float, f_end: float, lift: float = 65.0) -> tuple[np.ndarray, float]:
    """One grounded footstep from world point `pos_a` to `pos_b` over `[f_start, f_end]`.
    Returns `(world_ankle_pos, lift_weight)` where the foot stays 100% locked before `f_start`
    and after `f_end`, lifting along a clean parabolic arc in between."""
    pa, pb = np.asarray(pos_a, float), np.asarray(pos_b, float)
    if f <= f_start:
        return pa.copy(), 0.0
    if f >= f_end:
        return pb.copy(), 0.0
    u = (f - f_start) / max(f_end - f_start, 1e-6)
    prog = smoothstep(u)
    arc = math.sin(math.pi * u) ** 0.85
    pos = pa * (1.0 - prog) + pb * prog + UP * (lift * arc)
    return pos, arc


def step_sequence(waypoints: Sequence[tuple[float, float, np.ndarray]], f: float,
                  lift: float = 65.0) -> tuple[np.ndarray, float]:
    """Multi-step world-space track for a single foot.
    `waypoints`: list of `(lift_start_frame, land_frame, target_world_pos)` where the first
    entry's `target_world_pos` is the initial planted position (with `lift_start = land = -1`)."""
    cur = np.asarray(waypoints[0][2], float)
    for t0, t1, nxt in waypoints[1:]:
        nxt = np.asarray(nxt, float)
        if f <= t0:
            return cur.copy(), 0.0
        if f < t1:
            return step_foot(cur, nxt, f, t0, t1, lift=lift)
        cur = nxt
    return cur.copy(), 0.0


def anchor_legs(pose: K.Pose, feet_world: dict[str, tuple[np.ndarray, float]],
                front: np.ndarray, ref_pose: K.Pose | None = None,
                splay: float = 10.0, max_frac: float = 0.97) -> K.Pose:
    """Pin left/right legs to exact world ankle positions `(ankle_pos, lift_w)` with natural
    knee tracking and grounded flat feet (tilting the toe naturally when lifted).
    Works for CLOUD, BARRETT, TIFA, EARITH, YUFI, CID."""
    spec = RIG_SPECS.get(pose.rig.name)
    if not spec or "legs" not in spec:
        return pose
    ref = rest_pose(pose.rig) if ref_pose is None else ref_pose
    ref_rot, _ = ref.world()
    f_flat = np.asarray(front, float).copy()
    f_flat[1] = 0.0
    f_flat = K.unit(f_flat)
    left_v = np.array([-f_flat[2], 0.0, f_flat[0]])
    for side_key, leg_bones in spec["legs"].items():
        if side_key not in feet_world:
            continue
        ankle_pos, lift_w = feet_world[side_key]
        sgn = 1.0 if side_key == "L" else -1.0
        thigh, shin = leg_bones[0], leg_bones[1]
        knee_pole = f_flat + left_v * (sgn * 0.22)
        safe_reach(pose, thigh, ankle_pos, knee_pole, ref_pose=ref, max_frac=max_frac)
        # Keep the foot flat on the ground when planted, tilted gently down on swing lift
        rot, _ = pose.world()
        if len(leg_bones) >= 3:
            ankle = leg_bones[2]
            toe_dir = K.unit(f_flat * math.cos(math.radians(sgn * splay))
                             + left_v * (sgn * math.sin(math.radians(sgn * splay))))
            if len(leg_bones) == 4:
                # CLOUD / BARRETT / EARITH: ankle + foot/toe
                foot = leg_bones[3]
                if pose.rig.name == "BARRETT":
                    # Preserve BARRETT's flat boot geometry aligned with `f_flat`
                    st_front = np.array([ref_rot[1][0, 1], 0.0, ref_rot[1][2, 1]])
                    r_yaw = K.between(K.unit(st_front), f_flat)
                    want_ank = r_yaw @ ref_rot[ankle]
                    if lift_w > 1e-3:
                        want_ank = K.axis_angle(left_v, -18.0 * lift_w) @ want_ank
                    pose.local[ankle] = rot[shin].T @ want_ank
                else:
                    pose.aim(ankle, K.unit(DOWN * (0.92 - 0.2 * lift_w) + toe_dir * (0.35 - 0.15 * lift_w)))
                    pose.aim(foot, K.unit(toe_dir + DOWN * (0.02 + 0.25 * lift_w)))
            elif len(leg_bones) >= 5:
                # TIFA / YUFI / CID: ankle, ball, toe
                ball, toe = leg_bones[3], leg_bones[4]
                pose.aim(ankle, K.unit(DOWN - toe_dir * (0.14 - 0.2 * lift_w)))
                pose.aim(ball, K.unit(toe_dir + DOWN * (0.28 * lift_w)))
                pose.aim(toe, K.unit(toe_dir + DOWN * (0.32 * lift_w)))
    return pose


def replant_ff7_feet(pose: K.Pose, ff7_pose: K.Pose, floor_tol: float = 42.0,
                     knee_front: np.ndarray | None = None, max_frac: float = 0.97) -> K.Pose:
    """For acting layered on top of FF7's clip: keep any foot that FF7 planted on the floor
    glued to FF7's exact world floor contact point even after hip squash/sway moves `pose.root`."""
    spec = RIG_SPECS.get(pose.rig.name)
    if not spec or "legs" not in spec:
        return pose
    f_rot, _ = ff7_pose.world()
    for side_key, leg_bones in spec["legs"].items():
        if len(leg_bones) < 3:
            continue
        thigh, shin, ankle = leg_bones[0], leg_bones[1], leg_bones[2]
        lowest_y = max(float(ff7_pose.tip(b)[1]) for b in leg_bones[2:])
        # FF7 is y-down: y near 0 is on the floor; y < -floor_tol is in the air
        w = _clamp01((lowest_y + floor_tol + 25.0) / 25.0) if lowest_y < -floor_tol else 1.0
        if w <= 1e-4:
            continue
        target_ank = ff7_pose.tip(shin)
        cur_ank = pose.tip(shin)
        blended_ank = cur_ank * (1.0 - w) + target_ank * w
        # Knee pole from FF7's own knee bend direction (never flips!)
        mid = ff7_pose.joint(shin)
        hip = ff7_pose.joint(thigh)
        pole = mid - 0.5 * (hip + target_ank)
        if np.linalg.norm(pole) < 5.0:
            pole = knee_front if knee_front is not None else np.array([0.0, 0.0, -1.0])
        # Only reset if fully anchored, else gently steer from current pose
        if w > 0.99:
            safe_reach(pose, thigh, blended_ank, pole, ref_pose=ff7_pose, max_frac=max_frac, reset_from_ref=True)
        else:
            q = pose.copy()
            safe_reach(q, thigh, blended_ank, pole, ref_pose=ff7_pose, max_frac=max_frac, reset_from_ref=True)
            pose.local[thigh] = K.slerp(pose.local[thigh], q.local[thigh], w)
            pose.local[shin] = K.slerp(pose.local[shin], q.local[shin], w)
        # Keep the ankle/foot world orientation matching FF7's flat floor contact
        p_rot, _ = pose.world()
        want_ank = p_rot[shin].T @ f_rot[ankle]
        pose.local[ankle] = K.slerp(pose.local[ankle], want_ank, w)
        for fb in leg_bones[3:]:
            pose.local[fb] = K.slerp(pose.local[fb], ff7_pose.local[fb], w)
    return pose


# -- Moving holds, breathing & contrapposto (eliminates statues!) -------------------------------------

def moving_hold(pose: K.Pose, f: float, front: np.ndarray, left: np.ndarray,
                amp: float = 1.0, period: float = 36.0, phase: float = 0.0,
                spine_deg: float = 3.5, sway_deg: float = 2.5, head_deg: float = 2.5,
                hip_drop: float = 5.0, sway_shift: float = 7.0,
                head: bool = True, root_shift: bool = False) -> K.Pose:
    """Layer organic Disney moving-hold life (asymmetric breath, contrapposto weight shift,
    subtle shoulder rise, and micro head counter-drift) onto `pose`.
    Set `root_shift=True` ONLY when feet will be re-anchored afterward (so feet don't skate)."""
    spec = RIG_SPECS.get(pose.rig.name)
    if not spec:
        return pose
    front = K.unit(np.asarray(front, float))
    left = K.unit(np.asarray(left, float))
    b = breath_wave(f, period=period, phase=phase)
    b_lag = breath_wave(f - 2.0, period=period, phase=phase)
    s = math.sin(math.tau * f / (period * 1.65) + phase + 1.1)
    h_drift = math.sin(math.tau * f / (period * 1.27) + phase + 2.3)
    if root_shift:
        pose.root = pose.root + left * (sway_shift * amp * s) + DOWN * (hip_drop * amp * (0.5 - 0.5 * b))
    spines = spec.get("spine", ())
    for idx, sb in enumerate(spines):
        share = 0.45 if (len(spines) > 1 and idx == 0) else (0.65 if len(spines) > 1 else 1.0)
        pose.turn(sb, left, -spine_deg * share * amp * b)
        pose.turn(sb, front, sway_deg * share * amp * s)
    for idx, cb in enumerate(spec.get("collars", ())):
        sgn = 1.0 if idx == 0 else -1.0
        pose.turn(cb, front, sgn * 2.2 * amp * b_lag)
    hb = spec.get("head")
    if head and hb is not None:
        # Head softly counter-pitches to keep eye-line grounded, plus subtle alive drift
        pose.turn(hb, left, 0.45 * spine_deg * amp * b_lag)
        pose.turn(hb, UP, head_deg * amp * h_drift)
    return pose


# -- Follow-through & overlapping action (successive breaking of joints) ------------------------------

def apply_overlap(poses: Sequence[K.Pose], delays: dict[int, float], spring: float = 0.08,
                  skip: Sequence[int] = (), fade_ends: float = 2.5) -> list[K.Pose]:
    """Apply Disney follow-through & overlapping action (successive breaking of joints) to a
    clip's `Pose` list in SO(3).

    - `delays`: `{bone_index: lag_frames}` (e.g., spine 0.4, chest 0.8, head 1.4, forearm 1.3, hand 2.0)
    - `spring`: deceleration overshoot gain (0.06–0.14); distal joints subtly whip past sudden stops
      and settle back cleanly.
    - `fade_ends`: fades lag smoothly to 0 near frames 0 and N-1 so clip seams stay exact.
    """
    n = len(poses)
    if n < 3 or not delays:
        return [p.copy() for p in poses]
    skip_set = set(skip) | {0}
    out = [p.copy() for p in poses]

    def sample(b: int, t: float) -> np.ndarray:
        t = min(max(t, 0.0), n - 1.0)
        i0 = int(math.floor(t))
        i1 = min(i0 + 1, n - 1)
        if i0 == i1:
            return poses[i0].local[b]
        return K.slerp(poses[i0].local[b], poses[i1].local[b], t - i0)

    for b, lag in delays.items():
        if b in skip_set or lag <= 0.0 or b >= len(poses[0].local):
            continue
        for f in range(n):
            end_w = 1.0
            if fade_ends > 0.0:
                end_w = min(1.0, f / fade_ends, (n - 1 - f) / fade_ends)
            if end_w <= 1e-4:
                continue
            tf = f - lag * end_w
            r_lag = sample(b, tf)
            if spring > 0.0 and 1.0 <= tf <= n - 1.0:
                r_prev = sample(b, tf - 1.0)
                r_next = sample(b, min(tf + 1.0, n - 1.0))
                v_in = r_lag @ r_prev.T
                v_out = r_next @ r_lag.T
                decel = v_in @ v_out.T
                # Clamp overshoot angle to stay crisp and never cause pops
                ang = _angle_deg(np.eye(3), decel)
                if 0.5 < ang < 45.0:
                    gain = min(spring * end_w, 6.0 / ang)
                    r_lag = K.slerp(np.eye(3), decel, gain) @ r_lag
            out[f].local[b] = r_lag
    return out


def guard_poses(poses: Sequence[K.Pose], head_bones: Sequence[tuple[int, float, float]] | None = None,
                limb_speed: float | None = None, skip_speed: Sequence[int] = (),
                ref_pose: K.Pose | None = None) -> list[K.Pose]:
    """Enforce anatomical neck bounds and per-frame angular speed limits across a `Pose` list
    so every clip passes all motion/continuity tests without pops or unnatural neck twists."""
    if not poses:
        return []
    rig = poses[0].rig
    spec = RIG_SPECS.get(rig.name, {})
    ref = rest_pose(rig) if ref_pose is None else ref_pose
    necks = spec.get("neck", []) if head_bones is None else head_bones
    speed = spec.get("limb_speed", 36.0) if limb_speed is None else limb_speed
    skip_set = set(skip_speed) | {0} | {hb for hb, _, _ in necks}

    out = [p.copy() for p in poses]
    # 1. Neck anatomy + speed guard
    for hb, lim, spd in necks:
        rest_r = ref.local[hb]
        prev_r = None
        for p in out:
            want = p.local[hb]
            ang = _angle_deg(rest_r, want)
            if ang > lim:
                want = K.slerp(rest_r, want, lim / ang)
            if prev_r is not None:
                step = _angle_deg(prev_r, want)
                if step > spd:
                    want = K.slerp(prev_r, want, spd / step)
            p.local[hb] = want
            prev_r = want.copy()
    # 2. Limb angular speed guard
    if speed is not None and speed > 0:
        prev = [r.copy() for r in out[0].local]
        for p in out[1:]:
            for b in range(1, len(p.local)):
                if b in skip_set:
                    prev[b] = p.local[b].copy()
                    continue
                step = _angle_deg(prev[b], p.local[b])
                if step > speed:
                    p.local[b] = K.slerp(prev[b], p.local[b], speed / step)
                prev[b] = p.local[b].copy()
    return out


def clip_from_poses(poses: Sequence[K.Pose], weapon=None, extra=None, about: str = "") -> K.Clip:
    """Encode a precomputed list of `Pose`s (e.g., after `apply_overlap` + `guard_poses`) as a `Clip`."""
    return K.clip(lambda f: poses[int(f)], len(poses), weapon=weapon, extra=extra, about=about)


def default_overlap_delays(rig_name: str, scale: float = 1.0,
                           exclude_bones: Sequence[int] = ()) -> dict[int, float]:
    """Sensible Disney successive-breaking-of-joints lag table (in 15 fps frames) for `rig_name`."""
    spec = RIG_SPECS.get(rig_name)
    if not spec:
        return {}
    delays: dict[int, float] = {}
    spines = spec.get("spine", ())
    for idx, b in enumerate(spines):
        delays[b] = (0.35 + 0.45 * idx) * scale
    if spec.get("head") is not None:
        delays[spec["head"]] = 1.25 * scale
    for b in spec.get("collars", ()):
        delays[b] = 0.6 * scale
    for arm in (spec.get("arms") or {}).values():
        upper, fore, hand = arm
        delays[upper] = 0.75 * scale
        delays[fore] = 1.35 * scale
        if hand is not None:
            delays[hand] = 1.95 * scale
    for idx, b in enumerate(spec.get("tail", ())):
        delays[b] = (0.5 + 0.45 * idx) * scale
    for b in exclude_bones:
        delays.pop(b, None)
    return delays


# -- Chaos / Tex-Avery shock comedy primitives (T635) -------------------------------------------------
# Built to deliver violent, abrupt, terrifying, and self-endangering slapstick motions WHILE staying
# 100% inside every neck-angle and per-frame angular velocity test contract.

def deadpan_whip(f: float, t_hold_end: float, t_snap: float, t_settle: float | None = None,
                 hold_amp: float = 0.04, over: float = 1.28, end: float = 1.0) -> float:
    """Eerie deadpan stillness (`0 -> hold_amp` micro-creep up to `t_hold_end`), followed by an
    ABRUPT 2-3 frame whip-snap exploding to `over` at `t_snap`, then sharp damped settle to `end`.
    Maximum deadpan-setup -> violent-shock-reveal contrast."""
    if t_settle is None:
        t_settle = t_snap + 6.0
    if f <= t_hold_end:
        # Micro-creep keeps the body subtly alive (never a frozen statue) while selling deadpan tension
        return hold_amp * max(0.0, min(1.0, f / max(t_hold_end, 1.0)))
    if f <= t_snap:
        u = (f - t_hold_end) / max(t_snap - t_hold_end, 1e-6)
        return hold_amp + (over - hold_amp) * ease_out(u, 3.2)
    if f <= t_settle:
        u = (f - t_snap) / max(t_settle - t_snap, 1e-6)
        return end + (over - end) * (1.0 - smoothstep(u)) * math.cos(u * math.pi * 1.15)
    return end


def rage_tremor(pose: K.Pose, f: float, front: np.ndarray, left: np.ndarray,
                amp: float = 1.0, torso_deg: float = 10.5, arm_deg: float = 13.0,
                head_deg: float = 2.8, root_shift: float = 0.0, seed: int = 0) -> K.Pose:
    """15 Hz frame-alternating cartoon rage / electrocution / terror tremor.
    Alternates sign EVERY 15fps frame on spine, collars, and arms (explosive silhouette shudder!)
    while keeping the head strictly within neck speed limits (`<= 2.8 deg` -> `< 6 deg/f`).
    Set `root_shift > 0` ONLY when feet will be re-anchored afterward or the actor is airborne."""
    if amp <= 1e-4:
        return pose
    spec = RIG_SPECS.get(pose.rig.name)
    if not spec:
        return pose
    front = K.unit(np.asarray(front, float))
    left = K.unit(np.asarray(left, float))
    fi = int(round(f)) + seed
    sgn = 1.0 if (fi & 1) == 0 else -1.0
    sgn2 = 1.0 if ((fi + 1) & 2) == 0 else -1.0
    if root_shift > 0.0:
        pose.root = pose.root + left * (root_shift * amp * sgn) + UP * (0.4 * root_shift * amp * abs(sgn2))
    spines = spec.get("spine", ())
    for idx, sb in enumerate(spines):
        w = 0.55 if (len(spines) > 1 and idx == 0) else (0.75 if len(spines) > 1 else 1.0)
        pose.turn(sb, front, torso_deg * w * amp * sgn)
        pose.turn(sb, UP, 0.7 * torso_deg * w * amp * sgn2)
    for idx, cb in enumerate(spec.get("collars", ())):
        cs = 1.0 if idx == 0 else -1.0
        pose.turn(cb, front, cs * (0.85 * arm_deg) * amp * sgn)
    for side, arm in (spec.get("arms") or {}).items():
        asgn = 1.0 if side == "L" else -1.0
        upper, fore, hand = arm
        pose.turn(upper, front, asgn * arm_deg * amp * sgn)
        pose.turn(fore, left, 0.75 * arm_deg * amp * sgn2)
        if hand is not None:
            pose.turn(hand, UP, asgn * 0.65 * arm_deg * amp * sgn)
    hb = spec.get("head")
    if hb is not None and head_deg > 0.0:
        pose.turn(hb, UP, head_deg * amp * sgn)
        pose.turn(hb, front, 0.6 * head_deg * amp * sgn2)
    return pose


def recoil_knockback(pose: K.Pose, f: float, t_hit: float, duration: float,
                     front: np.ndarray, left: np.ndarray,
                     back_deg: float = 26.0, twist_deg: float = 16.0,
                     arm_flail: float = 28.0, drop: float = 0.0, root_back: float = 0.0) -> K.Pose:
    """Self-endangering slapstick recoil: violent 2-frame whip backward, off-balance torso twist,
    arms flying outward in panic, and wobbly recovery. Set `drop`/`root_back` only when legs are
    re-anchored afterward (or airborne)."""
    dt = f - t_hit
    if dt <= 0.0 or dt >= duration:
        return pose
    spec = RIG_SPECS.get(pose.rig.name)
    if not spec:
        return pose
    front = K.unit(np.asarray(front, float))
    left = K.unit(np.asarray(left, float))
    # Snappy 2-frame blast into recoil peak, then wobbly cartoon recovery
    u = dt / max(duration, 1.0)
    rise = min(1.0, dt / 2.0) ** 0.7
    decay = (1.0 - smoothstep(max(0.0, (u - 0.22) / 0.78)))
    wob = 1.0 + 0.22 * math.sin(dt * 1.15) * (1.0 - u)
    k = rise * decay * wob
    if drop != 0.0 or root_back != 0.0:
        pose.root = pose.root - front * (root_back * k) + DOWN * (drop * k)
    spines = spec.get("spine", ())
    for idx, sb in enumerate(spines):
        w = 0.50 if (len(spines) > 1 and idx == 0) else (0.75 if len(spines) > 1 else 1.0)
        pose.turn(sb, left, -back_deg * w * k)
        pose.turn(sb, UP, twist_deg * w * k * math.cos(dt * 0.65))
        pose.turn(sb, front, 0.45 * twist_deg * w * k * math.sin(dt * 0.95))
    for side, arm in (spec.get("arms") or {}).items():
        sgn = 1.0 if side == "L" else -1.0
        upper, fore, _ = arm
        pose.turn(upper, front, sgn * arm_flail * k)
        pose.turn(upper, left, -0.55 * arm_flail * k)
        pose.turn(fore, left, 0.45 * arm_flail * k * math.sin(dt * 0.8 + sgn))
    return pose


def cursed_spasm(pose: K.Pose, f: float, front: np.ndarray, left: np.ndarray,
                 amp: float = 1.0, freq: float = 1.85, head_deg: float = 3.2) -> K.Pose:
    """Unhinged off-beat asymmetric chaos: contradictory shoulder hikes, jerky elbow whips,
    and erratic torso counter-twists (for Little Kicks, feral panic, alarm electro-jolts)."""
    if amp <= 1e-4:
        return pose
    spec = RIG_SPECS.get(pose.rig.name)
    if not spec:
        return pose
    front = K.unit(np.asarray(front, float))
    left = K.unit(np.asarray(left, float))
    w1 = math.sin(f * freq)
    w2 = math.sin(f * (freq * 1.63) + 1.4)
    w3 = math.cos(f * (freq * 0.77) + 2.5)
    # Sharp cartoon snap-curve (pushes values toward extremes without exceeding velocity bounds)
    s1 = math.copysign(abs(w1) ** 0.55, w1)
    s2 = math.copysign(abs(w2) ** 0.55, w2)
    s3 = math.copysign(abs(w3) ** 0.65, w3)
    spines = spec.get("spine", ())
    for idx, sb in enumerate(spines):
        w = 0.55 if (len(spines) > 1 and idx == 0) else (0.78 if len(spines) > 1 else 1.0)
        pose.turn(sb, front, 14.0 * w * amp * s1)
        pose.turn(sb, UP, -13.0 * w * amp * s2)
        pose.turn(sb, left, 8.5 * w * amp * s3)
    for idx, cb in enumerate(spec.get("collars", ())):
        sgn = 1.0 if idx == 0 else -1.0
        pose.turn(cb, front, 13.0 * amp * (s2 if idx == 0 else -s1) * sgn)
    for side, arm in (spec.get("arms") or {}).items():
        sgn = 1.0 if side == "L" else -1.0
        upper, fore, hand = arm
        pose.turn(upper, front, sgn * 16.0 * amp * (s1 if side == "L" else s2))
        pose.turn(fore, left, 18.0 * amp * (s2 if side == "L" else s3))
        if hand is not None:
            pose.turn(hand, UP, sgn * 15.0 * amp * s3)
    hb = spec.get("head")
    if hb is not None and head_deg > 0.0:
        pose.turn(hb, front, head_deg * amp * s2)
        pose.turn(hb, UP, 0.8 * head_deg * amp * s3)
    return pose


def punch_impact_pulse(f: float, t_hit: float, antic_frames: float = 4.0,
                       snap_frames: float = 2.0, settle_frames: float = 7.0,
                       antic: float = -0.42, over: float = 1.32) -> float:
    """Violent Tex-Avery impact pulse: deep coil back (`antic`), blistering 2-frame whip past `1.0`
    to `over` right on `t_hit`, and crisp ringing snap-back."""
    return antic_pulse(f, t_hit - antic_frames - snap_frames, t_hit - snap_frames,
                       t_hit, t_hit + settle_frames, antic=antic, over=over)
