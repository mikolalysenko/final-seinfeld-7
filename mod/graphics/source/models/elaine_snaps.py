"""Elaine's Snap!s (FF7: Tifa's limits), choreographed on her own battle model (T326; docs/LIMITS.md "Elaine's Snaps").

    uv run python mod/graphics/source/models/elaine_snaps.py              # the look files in mod/limits/elaine/
    uv run python mod/graphics/source/models/elaine_snaps.py --sheets DIR # and a preview sheet per clip
    uv run fs7 limits --record elaine 3-2                                 # in the engine, next to FF7's

All seven of hers play from one effect file, TIFA.BIN: its container holds one body clip per Snap! (entries 0-6,
body slots 44-50: Beat Rush ... Final Heaven) and her model's scripts 60-66 are one chain (60 opens with the close-up
and Beat Rush; 61-66 point into it, one Snap! each, the slot reel deciding which play). A look here fills its own
entry and leaves the rest of the chain, the close-up and the reel to FF7 (or to the sibling looks).

Jujyfruits (3-2, Meteor Strike, entry 5): she grabs the foe and leaps, stops dead in mid-air with it hanging upside
down from her hand, and goes for the last candy: she peers into the carton, shakes it, upturns it over her mouth and
one Jujyfruit drops in; she chews, delighted, glances down at the foe; then FF7's slam (T393). FF7's effect keeps its own clock (T315), so the pause is also written into
the effect: the thread that moves the two actors, the master thread (spawns, sounds, the hit) and camera 0x44's two
scripts wait HOLD steps longer at the top (fs7.snapcode), and the rise turns the foe over (a few instructions of the
rise step rewritten to add half a turn to its pitch over the five steps).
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
from cameo_kit import ROOT  # noqa: E402
from snap_kit import DOWN, UP  # noqa: E402

OUT = ROOT / "mod" / "limits" / "elaine"

# TIFA's skeleton (Elaine's battle model), bone numbers by role. The arms hang from the root, not the trunk; the
# right arm has no hand bone (the weapon, her purse, sits at the forearm's tip).
TRUNK, HEAD = 1, 2
PELVIS = 9
L_THIGH, L_SHIN, L_ANKLE, L_BALL, L_TOE = 12, 13, 14, 15, 16
R_THIGH, R_SHIN, R_ANKLE, R_BALL, R_TOE = 19, 20, 21, 22, 23
L_COLLAR, L_SHOULDER, L_UPPER, L_FORE, L_HAND = 24, 25, 26, 27, 28
R_COLLAR, R_SHOULDER, R_UPPER, R_FORE = 29, 30, 31, 32

# She stands three-quarters to the foe (the toes and hips): her front, her left and up in the stance's frame
FWD = np.array([0.74, 0.0, -0.67])
LEFT = np.array([0.67, 0.0, 0.74])


def ax(p: K.Pose, f: float = 0.0, l: float = 0.0, u: float = 0.0) -> np.ndarray:
    """A direction in her own frame: `f` ahead, `l` to her left, `u` up (FF7 units), as she faces now."""
    return p.axis(FWD * f + LEFT * l + UP * u)


def turn_upper(p: K.Pose, axis, deg: float) -> K.Pose:
    """Rotate trunk (1) and both collars (24, 29) together around root (0) so Elaine's shoulders follow her torso."""
    if abs(deg) < 1e-6:
        return p
    r = K.axis_angle(axis, deg)
    for b in (TRUNK, L_COLLAR, R_COLLAR):
        p.spin(b, r)
    return p


def shrug(p: K.Pose, left_deg: float = 0.0, right_deg: float = 0.0) -> K.Pose:
    """Subtle individual shoulder lift/drop (positive lifts the shoulder upward)."""
    fwd_ax = ax(p, f=1.0)
    if abs(left_deg) > 1e-6:
        p.turn(L_COLLAR, fwd_ax, left_deg)
    if abs(right_deg) > 1e-6:
        p.turn(R_COLLAR, fwd_ax, -right_deg)
    return p


def safe_l(p: K.Pose, target, pole=None, ref_pose: K.Pose | None = None,
           max_frac: float = 0.94, min_frac: float = 0.26) -> K.Pose:
    if pole is None:
        pole = p.axis(LEFT * 0.85 + DOWN - FWD * 0.25)
    return D.safe_reach(p, L_UPPER, target, pole, ref_pose=ref_pose, max_frac=max_frac, min_frac=min_frac)


def safe_r(p: K.Pose, target, pole=None, ref_pose: K.Pose | None = None,
           max_frac: float = 0.94, min_frac: float = 0.26) -> K.Pose:
    if pole is None:
        pole = p.axis(-LEFT * 0.85 + DOWN - FWD * 0.25)
    return D.safe_reach(p, R_UPPER, target, pole, ref_pose=ref_pose, max_frac=max_frac, min_frac=min_frac)


def ground_feet(p: K.Pose, l_ank, l_lift: float, r_ank, r_lift: float, stance: K.Pose,
                front=None, max_frac: float = 0.96) -> K.Pose:
    """Anchor Elaine's feet to exact world ankle coordinates with zero knee locks and upright flat boots."""
    f_flat = np.asarray(FWD if front is None else front, float).copy()
    f_flat[1] = 0.0
    f_flat = K.unit(f_flat)
    left_v = np.array([-f_flat[2], 0.0, f_flat[0]])
    D.anchor_legs(p, {"L": (l_ank, l_lift), "R": (r_ank, r_lift)}, f_flat,
                  ref_pose=stance, splay=0.0, max_frac=max_frac)
    # Preserve Elaine's exact upright stance boot geometry (zero boot roll, zero planted-toe slip).
    st_rot, _ = stance.world()
    r_yaw = K.between(FWD, f_flat)
    rot, _ = p.world()
    for shin, ankle, ball, toe, lift_w in ((L_SHIN, L_ANKLE, L_BALL, L_TOE, l_lift),
                                           (R_SHIN, R_ANKLE, R_BALL, R_TOE, r_lift)):
        want_ank = r_yaw @ st_rot[ankle]
        if lift_w > 1e-4:
            want_ank = K.axis_angle(left_v, -20.0 * lift_w) @ want_ank
        p.local[ankle] = rot[shin].T @ want_ank
        p.local[ball] = stance.local[ball].copy()
        p.local[toe] = stance.local[toe].copy()
        if lift_w > 1e-4:
            p.turn(ball, left_v, -12.0 * lift_w)
    return p


def uncrimp_limbs(poses: list[K.Pose], include_legs: bool = True) -> list[K.Pose]:
    """Guarantee zero elbow/knee hyperextension (>174 deg) or fold-back (<20 deg) locks after chaos layers."""
    pairs = [(L_UPPER, L_FORE), (R_UPPER, R_FORE)]
    if include_legs:
        pairs += [(L_THIGH, L_SHIN), (R_THIGH, R_SHIN)]
    for p in poses:
        for upper, lower in pairs:
            a = -p.direction(upper)
            b = p.direction(lower)
            ang = math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))
            is_leg = upper in (L_THIGH, R_THIGH)
            if ang > 173.5:
                p.turn(lower, ax(p, l=1.0), (ang - 170.0) * (1.0 if is_leg else -1.0))
            elif ang < 22.0:
                p.turn(lower, ax(p, l=1.0), (26.0 - ang) * (-1.0 if is_leg else 1.0))
    return poses


def elaine_knockback(p: K.Pose, f: float, t_hit: float, duration: float,
                     back_deg: float = 26.0, twist_deg: float = 16.0, arm_flail: float = 26.0) -> K.Pose:
    """Self-endangering Tex-Avery recoil on TIFA: keeps collars (24, 29) cohesively attached to trunk (1)
    while blasting Elaine violently backward with flailing arms and wobbly off-balance recovery."""
    dt = f - t_hit
    if dt <= 0.0 or dt >= duration:
        return p
    u = dt / max(duration, 1.0)
    rise = min(1.0, dt / 2.0) ** 0.7
    decay = 1.0 - D.smoothstep(max(0.0, (u - 0.22) / 0.78))
    wob = 1.0 + 0.22 * math.sin(dt * 1.15) * (1.0 - u)
    k = rise * decay * wob
    # Move collars + trunk cohesively for half the recoil, then let D.recoil_knockback add spine/arm whip!
    turn_upper(p, ax(p, l=1.0), -0.55 * back_deg * k)
    turn_upper(p, UP, 0.45 * twist_deg * k * math.cos(dt * 0.65))
    D.recoil_knockback(p, f, t_hit, duration, ax(p, f=1.0), ax(p, l=1.0),
                       back_deg=0.45 * back_deg, twist_deg=0.55 * twist_deg,
                       arm_flail=arm_flail, drop=0.0, root_back=0.0)
    return p


def stashed_weapon(p: K.Pose, f: float) -> np.ndarray:
    """Park Elaine's purse offscreen during prop/acrobatic Snaps so it never clips her body."""
    return K.pointing([0, 0, 1], [0, 24000, 0])


def hang_purse(rig: K.Rig, poses: list[K.Pose], outward_deg: float = 16.0, yaw_deg: float = -35.0,
               swing_gain: float = 0.22):
    """Natural upright gravity-hanging purse track anchored at Elaine's right hand (`R_FORE` tip),
    with subtle Disney pendulum lag from hand motion and clean outward clearance from her torso/skirt."""
    from fs7 import battlemodel as bm
    wrot0 = bm.rotation(rig.weapon_frame(0, 0)[1][0])
    hands = [p.tip(R_FORE) for p in poses]
    n = len(poses)

    def at(p: K.Pose, f: float) -> np.ndarray:
        i = min(max(int(round(f)), 0), n - 1)
        # Smooth 2-frame hand velocity for subtle physical pendulum lag
        v = np.zeros(3)
        if i > 0:
            v = hands[i] - hands[i - 1]
            if i > 1:
                v = 0.65 * v + 0.35 * (hands[i - 1] - hands[i - 2])
        fwd_ax = ax(p, f=1.0)
        left_ax = ax(p, l=1.0)
        # Hand moving forward (+fwd) swings the hanging bag bottom backward (+deg about left_ax)
        sw_fwd = float(np.clip(np.dot(v, fwd_ax) * swing_gain, -20.0, 20.0))
        # Hand moving outward (-left) swings bag bottom inward; clamp so it stays outward of her body!
        sw_out = float(np.clip(-np.dot(v, left_ax) * (swing_gain * 0.6), -6.0, 18.0))
        r_yaw = K.axis_angle(UP, yaw_deg)
        r_out = K.axis_angle(fwd_ax, -(outward_deg + sw_out))
        r_pend = K.axis_angle(left_ax, sw_fwd)
        r = r_pend @ r_out @ p.local[0] @ r_yaw @ wrot0
        return K.frame(r, p.tip(R_FORE))

    return at


METEOR = 5                        # Meteor Strike's container entry (body slot 49)
HOLD = 60                         # steps (15 a second) she stops at the top: 4 s
TURN, LIFT = 165.0, 380.0        # the hold: she turns to face FF7's sky camera and rises into its frame
AT = 44                           # FF7's step where the hold goes in: the throw (c == 0x2C) and all after it move
BASE = 0x801B0000                 # where TIFA.BIN's code runs


def face_dir(rig: K.Rig) -> np.ndarray:
    rot, _ = rig.pose().world()
    return rot[HEAD].T @ FWD


def mouth(p: K.Pose, face) -> np.ndarray:
    rot, org = p.world()
    return org[HEAD] + p.direction(HEAD) * 30 + K.unit(rot[HEAD] @ face) * 58


def look_at(p: K.Pose, face, target, weight: float = 1.0) -> K.Pose:
    rot, org = p.world()
    f = K.unit(rot[HEAD] @ face)
    r = K.between(f, K.unit(np.asarray(target, float) - org[HEAD]))
    return p.spin(HEAD, K.slerp(np.eye(3), r, weight))


def reach_l(p: K.Pose, target) -> K.Pose:
    return safe_l(p, target)


def reach_r(p: K.Pose, target) -> K.Pose:
    return safe_r(p, target)


# -- Jujyfruits (3-2, Meteor Strike: TIFA.BIN entry 5) -------------------------------------------------------

def jujyfruits(rig: K.Rig) -> K.Clip:
    """FF7's run, grab and lift (0-25); in the crouch the foe comes down off her head to her outstretched right hand,
    the leap (30-43, the effect turning the foe over as they rise); the stop and the snack (HOLD steps at FF7's 40,
    the top); then FF7's turn, slam and landing from its step 44."""
    import elaine_storyboards as SB
    ff7, _ = rig.ff7("TIFA", METEOR)
    stance = rig.pose()
    face = face_dir(rig)
    n = len(ff7) + HOLD

    def out_front(p: K.Pose, heft: float = 0.0) -> np.ndarray:     # right hand out to her side, comfortable reach
        return p.joint(R_UPPER) + ax(p, 48, -182, -98 + heft)

    top = ff7[40].copy()
    top.root = (ff7[40].root + ff7[43].root) / 2

    def snack(h: float) -> K.Pose:
        """The hold, step h (0..HOLD): UNHINGED DEADPAN PSYCHOPATH CONTRAST — after the violent launch, she freezes
        into eerie, completely unbothered casual movie-theater snacking (calm float, polite carton check, effortless
        head-back catch, slow delighted chews), then deadpan glances down before an ABRUPT VIOLENT NUCLEAR DROP-SLAM."""
        p = top.copy()
        p.local = stance.copy().local
        k = D.smootherstep(min(h / 7.5, 1.0))                       # turns calmly to sky camera
        p.local[0] = K.axis_angle(UP, TURN * k) @ p.local[0]

        # Envelope weights: eerie deadpan snacking (h=4..50) -> ABRUPT nuclear slam wind-up (h=51..59)!
        w_peer = D.window(h, 2.0, 12.0, 3.5, 2.5)
        w_shake = D.window(h, 10.0, 26.0, 2.0, 2.0)
        w_catch = D.window(h, 25.5, 37.5, 3.0, 3.0)
        w_chew = D.window(h, 35.5, 47.0, 2.5, 2.5)
        w_glance = D.window(h, 45.5, 52.0, 2.0, 2.0)                # deadpan "oh right, you're still there"
        slam_whip = D.deadpan_whip(h, 51.0, 55.0, 59.5, hold_amp=0.03, over=1.35, end=1.15)
        w_slam = D.ramp(h, 51.0, 54.0)

        # Eerie calm lazy movie-theater float during snacking -> violent nuclear coil on h=52..59!
        shake_wave = math.sin((h - SB.SHAKE[0]) * math.pi / 2.0) if SB.SHAKE[0] <= h < SB.SHAKE[1] else 0.0
        chew_wave = math.sin((h - SB.TIP[1]) * math.pi / 2.6) if SB.TIP[1] <= h < 47.0 else 0.0
        bob = (14.0 * math.sin(h * math.tau / 28.0)
               + 4.0 * math.sin(h * math.tau / 14.0 + 0.6)
               + 5.0 * abs(chew_wave) * w_chew
               + 42.0 * max(0.0, slam_whip - 0.05) * w_slam)        # abrupt violent sky-rise wind-up for drop-slam!
        drift = 8.0 * math.sin(h * math.tau / 38.0) + 12.0 * w_glance
        p.move(ax(p, f=-25.0 * w_slam, l=drift, u=bob + LIFT * k))

        # Eerie calm posture -> abrupt feral nuclear wind-up!
        p.turn(PELVIS, ax(p, f=1), 4.0 * math.sin(h * math.tau / 30.0) - 5.0 * w_catch + 14.0 * w_slam)
        p.turn(PELVIS, ax(p, l=1), -5.0 * w_catch - 14.0 * max(0.0, slam_whip - 0.05) * w_slam)

        pitch_up = (5.0 * w_peer
                    - 15.0 * w_catch                                # effortless head-back catch
                    - 3.0 * w_chew + 2.5 * chew_wave * w_chew       # eerie calm casual chew
                    + 6.0 * w_glance
                    - 22.0 * max(0.0, slam_whip - 0.05) * w_slam)   # abrupt violent arch-back for nuclear drop!
        roll_up = (-3.0 * w_peer + 3.0 * shake_wave * w_shake
                   + 4.0 * math.sin(h * math.tau / 14.0) * w_chew
                   + 10.0 * w_glance - 18.0 * w_slam)
        yaw_up = (4.0 * w_peer - 12.0 * w_glance - 24.0 * max(0.0, slam_whip - 0.05) * w_slam)
        turn_upper(p, ax(p, l=1), pitch_up)
        turn_upper(p, ax(p, f=1), roll_up)
        turn_upper(p, UP, yaw_up)
        shrug(p, left_deg=18.0 * w_catch + 4.0 * shake_wave * w_shake + 14.0 * w_slam,
              right_deg=-4.0 * w_glance + 16.0 * w_slam)

        # Lazy crossed-leg movie-theater dangle -> abrupt violent tuck on slam wind-up!
        kick_freq = 0.24
        for thigh, shin, ankle, ball, side, base_fwd, ph in (
            (L_THIGH, L_SHIN, L_ANKLE, L_BALL, 1, 74.0, 0.0),
            (R_THIGH, R_SHIN, R_ANKLE, R_BALL, -1, -22.0, 1.7),
        ):
            swing = math.sin(h * kick_freq + ph) * 14.0
            lag_shin = math.sin((h - 2.2) * kick_freq + ph) * 10.0
            lag_foot = math.sin((h - 3.6) * kick_freq + ph) * 12.0
            tuck = 22.0 * w_catch + 95.0 * w_slam
            target_ank = p.joint(thigh) + ax(p, base_fwd + swing - tuck * 0.4, -side * 34.0,
                                             -345.0 + 22.0 * w_catch + 90.0 * w_slam)
            D.safe_reach(p, thigh, target_ank, ax(p, 1.0, side * 0.15, 0.0), ref_pose=stance, max_frac=0.90)
            p.turn(shin, ax(p, l=1), lag_shin)
            p.turn(ankle, ax(p, l=1), 14.0 + lag_foot)
            p.turn(ball, ax(p, l=1), 8.0 + 0.6 * lag_foot)

        # Right hand casually holds upside-down foe -> abrupt violent cock-up for nuclear drop-slam!
        heft = 14.0 * math.sin((h - 46.0) * math.pi / 2.5) * w_glance - 5.0 * math.sin(h * math.tau / 28.0)
        r_target = out_front(p, heft) + ax(p, -35.0 * w_slam, -45.0 * w_slam, 165.0 * max(0.0, slam_whip - 0.05) * w_slam)
        safe_r(p, r_target, pole=ax(p, -0.25, -0.9, -0.75), ref_pose=stance, max_frac=0.93)

        # Left hand deadpan snack choreography synced to carton_table (SHAKE 10..26, TIP 26..36, DROP 30..35)
        l_sh = p.joint(L_UPPER)
        m = mouth(p, face)
        hold = l_sh + ax(p, 136, 30, -80)
        peer = l_sh + ax(p, 160, 8, 28)
        above = m + ax(p, 32, 4, 248)                               # right above upturned mouth for candy drop!
        chew_pos = l_sh + ax(p, 130, 40, -64)

        hand, gaze, head_pitch, head_roll = hold, None, 0.0, 0.0
        if h < 3.0:
            hand = hold
        elif h < SB.SHAKE[0]:
            u = D.ramp(h, 3.0, 8.5, D.smoothstep)
            hand = D.arc_lerp(hold, peer, u, ax(p, 20, 25, 12))
            gaze = hand
        elif h < SB.SHAKE[1]:                                       # crisp casual wrist shake (body eerily calm!)
            ramp_in = D.ramp(h, SB.SHAKE[0], SB.SHAKE[0] + 2.0)
            hand = peer + ax(p, -10.0 * abs(shake_wave), 18.0 * shake_wave, 52.0 * shake_wave) * ramp_in
            gaze = peer
            head_roll = -10.0 + 4.0 * shake_wave
            head_pitch = -4.0
        elif h < SB.TIP[1]:                                         # effortless tilt-back catch!
            u = D.ramp(h, SB.SHAKE[1], SB.SHAKE[1] + 3.5, D.ease_out)
            hand = D.arc_lerp(peer, above, u, ax(p, 40, 32, 26))
            head_pitch = -24.0 * u
        elif h < 46.5:                                              # eerily calm, blissful casual chewing!
            u = D.ramp(h, SB.TIP[1], SB.TIP[1] + 4.5, D.ease_out)
            hand = D.arc_lerp(above, chew_pos, u, ax(p, 30, 36, -15))
            hand = hand + ax(p, 0, 6.0 * math.sin(h * math.tau / 12.0), 8.0 * abs(chew_wave)) * u
            head_pitch = -18.0 * (1.0 - u) + 8.0 * chew_wave * u
            head_roll = 6.0 * math.sin((h - SB.TIP[1]) * math.pi / 5.0) * u
        else:                                                       # deadpan glance down -> VIOLENT NUCLEAR SLAM WIND-UP!
            hand = chew_pos + ax(p, -20.0 * w_slam, 65.0 * w_slam, 70.0 * w_slam)
            gaze = out_front(p) + ax(p, 0, -40, -340)
            head_roll = 10.0 * w_glance - 10.0 * w_slam

        safe_l(p, hand, pole=ax(p, -0.15, 0.95, -0.75), ref_pose=stance, max_frac=0.93)
        if w_shake > 0.1:
            p.turn(L_HAND, ax(p, f=1), 22.0 * shake_wave * w_shake)
        if gaze is not None:
            look_at(p, face, gaze, 0.80)
        p.turn(HEAD, ax(p, l=1), head_pitch)
        p.turn(HEAD, ax(p, f=1), head_roll)
        # Abrupt nuclear rage tremor ONLY as she snaps out of deadpan into the drop-slam!
        if w_slam > 0.05:
            D.rage_tremor(p, h, ax(p, f=1.0), ax(p, l=1.0), amp=0.85 * w_slam,
                          torso_deg=9.0, arm_deg=11.0, head_deg=2.0, seed=5)
        return p

    # Build full 120-frame pose sequence: violent launch tremor -> eerie deadpan snack -> abrupt nuclear slam!
    l3, l8 = ff7[3].tip(L_SHIN).copy(), ff7[8].tip(L_SHIN).copy()
    r14, r17 = ff7[14].tip(R_SHIN).copy(), ff7[17].tip(R_SHIN).copy()
    l14, l17 = ff7[14].tip(L_SHIN).copy(), ff7[17].tip(L_SHIN).copy()
    l3[1] = l8[1] = r14[1] = r17[1] = l14[1] = l17[1] = stance.tip(R_SHIN)[1]

    raw: list[K.Pose] = []
    for f in range(n):
        if f < 26:
            p = ff7[f].copy()
            if 3 < f < 8:
                l_ank, l_lw = D.step_foot(l3, l8, f, 3.0, 8.0, lift=72.0)
                r_ank = ff7[f].tip(R_SHIN).copy()
                r_ank[1] = stance.tip(R_SHIN)[1]
                ground_feet(p, l_ank, l_lw, r_ank, 0.0, stance, max_frac=0.96)
            elif 14 < f < 17:
                r_ank, r_lw = D.step_foot(r14, r17, f, 14.0, 17.0, lift=74.0)
                l_ank, l_lw = D.step_foot(l14, l17, f, 14.0, 17.0, lift=62.0)
                ground_feet(p, l_ank, l_lw, r_ank, r_lw, stance, max_frac=0.95)
            # Violent feral strain tremor as she hoists the enemy overhead before the launch!
            if 17 <= f < 26:
                tr_w = D.window(f, 17.0, 26.0, 2.5, 2.0)
                D.rage_tremor(p, f, ax(p, f=1.0), ax(p, l=1.0), amp=0.80 * tr_w,
                              torso_deg=9.0, arm_deg=10.5, head_deg=2.2, seed=3)
                D.replant_ff7_feet(p, ff7[f], knee_front=FWD, max_frac=0.96)
            raw.append(p)
        elif f < AT:
            p = ff7[f].copy()
            k = D.smoothstep((f - 26.0) / 3.0)
            hand = ff7[f].tip(R_FORE) * (1.0 - k) + out_front(p) * k
            safe_r(p, hand, pole=ax(p, -0.2, -0.8, -0.8), ref_pose=stance, max_frac=0.94)
            if f >= 37:
                w = D.smoothstep((f - 37.0) / 4.0)
                l_want = p.joint(L_UPPER) + ax(p, 110, 35, -135)
                safe_l(p, p.tip(L_HAND) * (1.0 - w) + l_want * w, ref_pose=stance, max_frac=0.94)
            # Manic launch shudder on takeoff (26..36), abruptly freezing into deadpan calm!
            if f < 36:
                D.rage_tremor(p, f, ax(p, f=1.0), ax(p, l=1.0), amp=0.70 * (1.0 - D.ramp(f, 30.0, 36.0)),
                              torso_deg=8.0, arm_deg=9.5, head_deg=2.0, seed=11)
            raw.append(p)
        else:
            h = f - AT
            if h < 6:
                raw.append(K.blend(raw[AT - 1], snack(h), D.smoothstep((h + 1.0) / 7.0)))
            elif h < HOLD - 6:                                      # eerie deadpan hold + abrupt nuclear wind-up!
                raw.append(snack(h))
            elif h < HOLD:                                          # blistering 6-frame whip into FF7's drop-slam!
                raw.append(K.blend(snack(h), ff7[AT - 1], D.smoothstep((h - (HOLD - 6) + 1.0) / 6.0)))
            else:
                p = ff7[f - HOLD].copy()
                # Nuclear slam shockwave recoil as she crashes down from the meteor drop!
                if f >= AT + HOLD + 6:
                    elaine_knockback(p, f, float(AT + HOLD + 6), 9.0, back_deg=20.0, twist_deg=14.0, arm_flail=22.0)
                    if max(ff7[f - HOLD].tip(L_TOE)[1], ff7[f - HOLD].tip(R_TOE)[1]) > -25.0:
                        D.replant_ff7_feet(p, ff7[f - HOLD], knee_front=FWD, max_frac=0.96)
                raw.append(p)

    # Apply subtle overlapping action only inside the mid-air hold (keeps FF7's run & slam 100% crisp)
    hold_slice = raw[AT + 5:AT + HOLD - 6]
    hold_over = D.apply_overlap(
        hold_slice,
        {TRUNK: 0.35, L_COLLAR: 0.5, R_COLLAR: 0.5, HEAD: 1.15, L_FORE: 0.75, L_HAND: 1.25},
        spring=0.06, fade_ends=3.0,
    )
    raw[AT + 5:AT + HOLD - 6] = hold_over
    # Enforce neck safety across the whole clip (limb_speed=0 keeps FF7's run & slam undistorted!)
    guarded = D.guard_poses(raw, head_bones=[(HEAD, 45.0, 7.0)], limb_speed=0.0, ref_pose=stance)
    # Soft-unlock any >175.5 deg hyperextension on FF7 edge frames without disturbing grounded feet
    for f in range(n):
        for upper, lower in ((L_UPPER, L_FORE), (R_UPPER, R_FORE), (L_THIGH, L_SHIN), (R_THIGH, R_SHIN)):
            a = -guarded[f].direction(upper)
            b = guarded[f].direction(lower)
            ang = math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))
            if ang > 175.5:
                is_leg = upper in (L_THIGH, R_THIGH)
                guarded[f].turn(lower, ax(guarded[f], l=1), (ang - 172.0) * (1.0 if is_leg else -1.0))
                if is_leg and f < 28:
                    D.replant_ff7_feet(guarded[f], ff7[f], knee_front=FWD, max_frac=0.96)

    return D.clip_from_poses(guarded, weapon=stashed_weapon, about="jujyfruits")


# -- Little Kicks (1-1, Beat Rush: TIFA.BIN entry 0) ----------------------------------------------------------

def little_kicks(rig: K.Rig) -> K.Clip:
    """MAXIMUM HORROR-COMEDY Little Kicks (40f, hits at D+5, D+9, D+12): deceptively innocent confident
    step-in hops (0..9) -> ABRUPT TERRIFYING FULL-BODY DRY-HEAVE ANTI-DANCE (10..33, cursed_spasm + rage_tremor,
    violent contradictory shoulder hikes, stiff snapping elbows/thumbs, erratic kicks) -> abrupt delusional
    smug freeze-frame glamour pose (33..39), purse hanging cleanly clear of torso (0 CLIP)."""
    import elaine_storyboards as SB
    D_delay = SB.KICKS_DELAY
    poses, _ = rig.ff7("TIFA", 0)
    n = len(poses) + D_delay
    stance = rig.pose()
    home = poses[0].root.copy()
    home[1] = stance.root[1]
    aside_vec = LEFT * 260.0 + np.array([0.0, 0.0, 220.0])
    l_off = stance.tip(L_SHIN) - stance.root
    r_off = stance.tip(R_SHIN) - stance.root

    def dance_spot(f: float) -> tuple[np.ndarray, float, float]:
        """Two breezy innocent confident hops from home -> aside_vec over f=0..9."""
        if f < 2.0:
            sq = math.sin(math.pi * f / 2.0) * 22.0
            return np.zeros(3), 0.0, sq
        if f < 5.0:
            u = (f - 2.0) / 3.0
            return aside_vec * (0.52 * D.smoothstep(u)), 60.0 * math.sin(math.pi * u), 0.0
        if f < 6.0:
            return aside_vec * 0.52, 0.0, 26.0
        if f < 9.0:
            u = (f - 6.0) / 3.0
            return aside_vec * (0.52 + 0.48 * D.smoothstep(u)), 60.0 * math.sin(math.pi * u), 0.0
        if f < 10.5:
            u = (f - 9.0) / 1.5
            return aside_vec, 0.0, 28.0 * (1.0 - D.smoothstep(u))
        return aside_vec, 0.0, 0.0

    raw: list[K.Pose] = []
    for f in range(n):
        p = stance.copy()
        spot, hop_lift, entry_sq = dance_spot(f)
        base_root = home + spot

        # Shock transition: innocent confident step-in (0..9) -> ABRUPT HORROR ANTI-DANCE (10..33)!
        chaos_whip = D.deadpan_whip(f, 9.0, 11.2, 14.0, hold_amp=0.0, over=1.25, end=1.0)
        held = f >= D_delay + 12                                    # f >= 32
        w_chaos = max(0.0, chaos_whip) * (1.0 - D.ramp(f, 32.0, 35.5))

        if f < 10:
            # Innocent confident sashay — polite arms, cute hip sway, totally unsuspecting!
            side = 1 if f < 6 else -1
            jerk = 0.15 + 0.20 * (hop_lift / 60.0)
            settle = 0.0
            kick_l = kick_r = 0.0
            kick_signed = 0.0
            beat_sq = entry_sq
            beat_pop = hop_lift
            hip_side = side * 14.0 * (hop_lift / 60.0)
        elif not held:
            k = (f - 10.0) / 4.0
            beat_idx = int(k)
            side = 1 if beat_idx % 2 == 0 else -1
            t = k % 1.0
            # Violent erratic anti-dance beat: harsh off-beat stomp squash -> chaotic snapping kick!
            erratic = 1.0 + 0.18 * math.sin(beat_idx * 2.3)
            beat_sq = 44.0 * math.sin(math.pi * min(1.0, t / 0.36)) if t < 0.36 else 0.0
            bell = math.sin(math.pi * D.smoothstep(min(1.0, max(0.0, (t - 0.10) / 0.88)))) if t > 0.10 else 0.0
            kick_l = min(1.15, bell * erratic) if side == 1 else 0.0
            kick_r = min(1.15, bell * erratic) if side == -1 else 0.0
            kick_signed = side * bell * erratic
            beat_pop = 24.0 * bell
            jerk = 0.25 + 0.85 * bell
            hip_side = -42.0 * kick_signed                          # violent contradictory hip jut!
            settle = 0.0
        else:
            # Abrupt freeze into absurdly smug delusional double-thumbs-up glamour pose!
            side = 1
            dt = f - (D_delay + 12.0)                               # 0..7
            settle = D.smoothstep(min(1.0, dt / 3.0))
            rebound = D.spring_rebound(dt - 1.2, freq=1.05, decay=0.30, duration=6.5)
            kick_l = max(0.0, 1.0 - settle)
            kick_r = 0.0
            kick_signed = kick_l
            beat_sq = 28.0 * math.sin(math.pi * min(1.0, dt / 3.0)) + 12.0 * rebound
            beat_pop = 14.0 * kick_l
            jerk = 0.92 + 0.08 * math.sin(dt * 1.4)
            hip_side = -44.0 * settle - 32.0 * kick_l

        p.root = base_root + LEFT * hip_side + UP * (beat_pop - beat_sq)
        if held:
            D.moving_hold(p, f, FWD, LEFT, amp=1.0 * settle, period=14.0, spine_deg=4.2, sway_deg=3.8,
                          head_deg=2.4, hip_drop=5.0, sway_shift=8.0, head=False, root_shift=True)

        # Innocent poise (0..9) -> HORRIFYING CONTRADICTORY DRY-HEAVE TORSO/PELVIS TWISTS (10..33)!
        if f < 10:
            lean_back = -4.0 + 2.0 * math.sin(f * 0.8)
            trunk_roll = 5.0 * side * (hop_lift / 60.0)
            trunk_yaw = 4.0 * side
            p.turn(PELVIS, FWD, -5.0 * side * (hop_lift / 60.0))
            turn_upper(p, LEFT, lean_back)
            turn_upper(p, FWD, trunk_roll)
            turn_upper(p, UP, trunk_yaw)
        else:
            lean_back = -22.0 - 7.0 * jerk + 4.0 * math.sin(f * 1.35)
            trunk_roll = 22.0 * kick_signed + 14.0 * settle
            trunk_yaw = 22.0 * kick_signed + 12.0 * settle
            p.turn(PELVIS, FWD, -20.0 * kick_signed - 15.0 * settle)
            p.turn(PELVIS, UP, -18.0 * kick_signed - 12.0 * settle)
            turn_upper(p, LEFT, lean_back)
            turn_upper(p, FWD, trunk_roll)
            turn_upper(p, UP, trunk_yaw)
            # Violent contradictory asymmetric shoulder hikes!
            sh_flip = 1.0 if int(f / 2) % 2 == 0 else -1.0
            shrug(p, left_deg=(20.0 * sh_flip + 10.0 * jerk) * w_chaos + 12.0 * settle,
                  right_deg=(-18.0 * sh_flip + 10.0 * jerk) * w_chaos + 12.0 * settle)

        # Grounded feet (ZERO skate!) + erratic high-clearance violent pigeon-toed kicks!
        l_base_ank = base_root + l_off
        r_base_ank = base_root + r_off
        l_base_ank[1] = r_base_ank[1] = stance.tip(L_SHIN)[1]

        if hop_lift > 1.0:
            l_ank = l_base_ank + UP * (hop_lift + 38.0) + FWD * (22.0 * side)
            r_ank = r_base_ank + UP * (hop_lift + 38.0) - FWD * (22.0 * side)
            ground_feet(p, l_ank, min(1.0, hop_lift / 40.0), r_ank, min(1.0, hop_lift / 40.0), stance, max_frac=0.95)
        else:
            l_lift_arc = min(1.0, kick_l ** 0.45) if kick_l > 0.0 else 0.0
            r_lift_arc = min(1.0, kick_r ** 0.45) if kick_r > 0.0 else 0.0
            l_ank = l_base_ank + FWD * (172.0 * kick_l) - LEFT * (52.0 * kick_l) + UP * (142.0 * l_lift_arc)
            r_ank = r_base_ank + FWD * (172.0 * kick_r) + LEFT * (52.0 * kick_r) + UP * (142.0 * r_lift_arc)
            ground_feet(p, l_ank, l_lift_arc, r_ank, r_lift_arc, stance, max_frac=0.94)
            if kick_l > 0.01:
                p.turn(L_ANKLE, UP, -24.0 * min(1.0, kick_l))
            if kick_r > 0.01:
                p.turn(R_ANKLE, UP, 24.0 * min(1.0, kick_r))

        # Innocent poise arms (0..9) -> HORRIFYING STIFF SNAPPING ELBOWS & THUMBS-UP (10..39)!
        for s, arm in ((1, L_UPPER), (-1, R_UPPER)):
            sh_j = p.joint(arm)
            if f < 10:
                side_out = 58.0 if s == 1 else 128.0                # polite poise, purse cleanly outward
                fist = sh_j + ax(p, 72.0 if s == 1 else 96.0, s * side_out, -95.0 + 30.0 * (hop_lift / 60.0))
                pole = ax(p, -0.35, s * 1.4, -0.55)
            else:
                active = jerk if (s == side or held) else (0.20 + 0.30 * (1.0 - jerk))
                side_out = (64.0 + 52.0 * active) if s == 1 else (138.0 + 36.0 * active)
                fwd_out = (84.0 + 98.0 * active) if s == 1 else (118.0 + 76.0 * active)
                fist = sh_j + ax(p, fwd_out, s * side_out, -16.0 + 112.0 * active)
                pole = ax(p, -0.35, s * 2.4, 0.28)                  # wildly flared horror-comedy elbows!
            D.safe_reach(p, arm, fist, pole, ref_pose=stance, max_frac=0.90, min_frac=0.32)
            if arm == L_UPPER and f >= 10:
                p.turn(L_HAND, p.direction(L_FORE), 84.0)           # rigid thumbs-up!

        # Layer UNHINGED HORROR-COMEDY `cursed_spasm` + `rage_tremor` right on the anti-dance!
        if w_chaos > 0.05:
            D.cursed_spasm(p, f, FWD, LEFT, amp=0.78 * w_chaos, freq=2.05, head_deg=2.6)
            D.rage_tremor(p, f, FWD, LEFT, amp=0.48 * w_chaos, torso_deg=7.0, arm_deg=7.5, head_deg=1.6, seed=7)
            # Keep right purse arm nudged slightly outward during spasm so purse NEVER touches torso!
            p.turn(R_UPPER, FWD, -10.0 * w_chaos)
        elif held:
            # Tiny lingering manic shoulder tremor in the smug freeze!
            D.rage_tremor(p, f, FWD, LEFT, amp=0.22 * (1.0 - 0.5 * settle),
                          torso_deg=4.0, arm_deg=4.5, head_deg=1.0, seed=9)

        p.turn(HEAD, LEFT, 14.0 * abs(kick_signed) - 8.0 - 7.0 * settle if f >= 10 else -4.0)
        p.turn(HEAD, FWD, -14.0 * kick_signed - 10.0 * settle if f >= 10 else 6.0 * side)
        raw.append(p)

    over = D.apply_overlap(
        raw,
        {TRUNK: 0.3, L_COLLAR: 0.45, R_COLLAR: 0.45, HEAD: 1.15, L_FORE: 0.75, L_HAND: 1.3, R_FORE: 0.75},
        spring=0.07, fade_ends=2.0,
    )
    guarded = D.guard_poses(over, head_bones=[(HEAD, 46.0, 7.5)], limb_speed=32.0, ref_pose=stance)
    uncrimp_limbs(guarded, include_legs=False)

    return D.clip_from_poses(
        guarded,
        weapon=hang_purse(rig, guarded, outward_deg=26.0, yaw_deg=-42.0, swing_gain=0.18),
        about="little-kicks",
    )


# -- Get Out! (4-1, Final Heaven: TIFA.BIN entry 6) -----------------------------------------------------------

BACK = np.array([0.0, 0.0, 1.0])  # away from the foe (it is toward -z in her frame)
GET_OUT_FRAMES = 112              # FF7's 80 plus the hair fix and the held reaction (the camera waits on its shot)


def get_out(rig: K.Rig) -> K.Clip:
    """NUCLEAR SHOCK-COMEDY 'GET OUT!!' (contact at 49, wall blast at 59, foe lands home at 70, laugh at 74):
    deceptively sweet friendly smile setup (0..38) -> sudden psycho pre-shove rage_tremor & lightning coil (39..46)
    -> ABRUPT 2-FRAME NUCLEAR TWO-HAND SHOVE (deadpan_whip + punch_impact_pulse at 49!) -> MASSIVE self-endangering
    recoil_knockback nearly throwing HERSELF off balance (49..60) -> 4 grounded walk-back steps clearing +760 (54..73)
    -> instant psychopath reset into breezy hair-fix (74..98) & sweet smug finale (98..111), purse 0 CLIP."""
    stance = rig.pose()
    home = stance.root.copy()
    l0 = stance.tip(L_SHIN).copy()
    r0 = stance.tip(R_SHIN).copy()
    l0[1] = r0[1] = stance.tip(L_SHIN)[1]

    # World-space grounded footstep waypoints (zero skate across all 112 frames!)
    l_track = [
        (-1.0, -1.0, l0),
        (24.0, 31.0, l0 + BACK * 95.0),                             # casual little brace-step while smiling!
        (58.0, 63.0, l0 + BACK * 500.0),                            # walk-back step 2
        (68.0, 73.0, l0 + BACK * 760.0),                            # walk-back step 4 (final spot)
    ]
    r_track = [
        (-1.0, -1.0, r0),
        (42.0, 47.0, r0 - BACK * 115.0),                            # explosive forward lunge foot!
        (53.0, 58.0, r0 + BACK * 255.0),                            # walk-back step 1
        (63.0, 68.0, r0 + BACK * 760.0),                            # walk-back step 3 (final spot)
    ]
    mid0 = 0.5 * (l0 + r0)

    raw: list[K.Pose] = []
    for f in range(GET_OUT_FRAMES):
        p = stance.copy()
        l_ank, l_lift = D.step_sequence(l_track, f, lift=68.0)
        r_ank, r_lift = D.step_sequence(r_track, f, lift=68.0)

        # Beat envelopes: sweet calm friendly setup (0..38) -> sudden rage tremor (39..46) -> 2-FRAME NUCLEAR SHOVE!
        w_sweet = 1.0 - D.ramp(f, 36.0, 41.0)
        friendly_nod = math.sin(f * math.pi / 6.0) * w_sweet
        w_tremor = D.window(f, 38.0, 47.5, 2.5, 1.5)                # sudden psycho eye-twitch pre-shove tremor!
        w_coil = D.window(f, 41.0, 47.5, 2.5, 1.5)                  # abrupt lightning coil right before blast!

        # ABRUPT 2-FRAME NUCLEAR TWO-HAND SHOVE peaking right at CONTACT=49!
        whip = D.deadpan_whip(f, 45.5, 48.5, 53.0, hold_amp=0.04, over=1.34, end=1.0)
        imp = D.punch_impact_pulse(f, 49.0, antic_frames=3.5, snap_frames=2.0, settle_frames=6.0,
                                   antic=-0.38, over=1.32)
        recover = D.ramp(f, 51.5, 58.5)
        shove_live = max(0.0, 0.55 * whip + 0.55 * max(0.0, imp)) * (1.0 - recover)
        antic_dip = min(0.0, imp)

        # Massive self-endangering recoil knockback envelope (49..61)
        kb_dt = f - 49.0
        kb_k = 0.0
        if 0.0 < kb_dt < 12.0:
            u = kb_dt / 12.0
            kb_k = (min(1.0, kb_dt / 2.0) ** 0.7) * (1.0 - D.smoothstep(max(0.0, (u - 0.22) / 0.78)))

        w_walk = D.window(f, 52.5, 73.5, 2.0, 2.0)
        w_hair = D.window(f, 73.5, 101.0, 7.5, 8.5)
        w_chin = D.ramp(f, 97.5, 104.5)

        foot_mid = 0.5 * (l_ank + r_ank)
        foot_delta = foot_mid - mid0
        foot_delta[1] = 0.0

        # Grounded root: gentle polite sway -> lightning coil -> NUCLEAR LUNGE -> VIOLENT SELF-KNOCKBACK STUMBLE!
        wt_fwd = (8.0 * math.sin(f * math.tau / 22.0) * w_sweet
                  - 42.0 * w_coil + 35.0 * antic_dip
                  + 118.0 * shove_live
                  - 78.0 * kb_k)                                    # nearly blows HERSELF backward off balance!
        wt_left = (16.0 * w_sweet + 14.0 * w_coil - 14.0 * shove_live
                   + 24.0 * (r_lift - l_lift) * w_walk
                   + 28.0 * w_hair + 32.0 * w_chin)
        hip_drop = (8.0 * w_sweet
                    + 54.0 * w_coil - 28.0 * antic_dip              # sharp last-second power crouch!
                    + 60.0 * shove_live                             # brutal nuclear lunge squash!
                    + 26.0 * kb_k                                   # heavy off-balance stumble drop!
                    - 14.0 * max(l_lift, r_lift) * w_walk
                    + 12.0 * (1.0 - max(l_lift, r_lift)) * w_walk
                    + 10.0 * w_hair)
        p.root = home + foot_delta + FWD * wt_fwd + LEFT * wt_left + DOWN * hip_drop
        D.moving_hold(p, f, FWD, LEFT, amp=1.0, period=19.0, spine_deg=4.0, sway_deg=3.5,
                      head_deg=2.2, hip_drop=5.5, sway_shift=8.5, head=False, root_shift=True)

        p.turn(PELVIS, FWD, -6.0 * w_sweet - 10.0 * w_coil + 10.0 * (l_lift - r_lift) * w_walk
               - 10.0 * w_hair - 12.0 * w_chin)
        p.turn(PELVIS, UP, 12.0 * w_coil - 16.0 * shove_live + 14.0 * kb_k + 12.0 * (r_lift - l_lift) * w_walk)

        ground_feet(p, l_ank, l_lift, r_ank, r_lift, stance, max_frac=0.96)

        # Cohesive full upper body: sweet friendly posture -> lightning coil -> NUCLEAR SHOVE -> violent knockback!
        stroke = math.sin(max(0.0, f - 79.0) * math.pi / 4.2) if 79 <= f < 96 else 0.0
        pitch_up = (4.0 * w_sweet + 3.0 * friendly_nod
                    - 18.0 * w_coil + 14.0 * antic_dip
                    + 32.0 * shove_live                             # violent full-body nuclear lunge!
                    + 5.0 * w_walk
                    - 5.0 * w_hair + 3.5 * abs(stroke) * w_hair
                    - 10.0 * w_chin)
        roll_up = (6.0 * w_sweet - 8.0 * w_coil
                   + 8.0 * (r_lift - l_lift) * w_walk
                   + 9.0 * w_hair + 4.5 * stroke * w_hair
                   + 9.0 * w_chin)
        yaw_up = (5.0 * math.sin(f * math.tau / 24.0) * w_sweet
                  - 18.0 * w_coil
                  + 16.0 * shove_live
                  - 10.0 * (r_lift - l_lift) * w_walk
                  + 10.0 * w_hair + 13.0 * w_chin)
        turn_upper(p, LEFT, pitch_up)
        turn_upper(p, FWD, roll_up)
        turn_upper(p, UP, yaw_up)
        shrug(p, left_deg=18.0 * w_coil - 6.0 * shove_live + 10.0 * w_hair,
              right_deg=18.0 * w_coil - 6.0 * shove_live)

        # Arms: calm friendly poised hands -> abrupt coil -> NUCLEAR TWO-HAND SHOVE -> walk -> hair-fix -> smug!
        alive_b = math.sin(f * math.tau / 16.0)
        for side, arm in ((1, L_UPPER), (-1, R_UPPER)):
            sh_j = p.joint(arm)
            # Right hand keeps purse cleanly outward clear of torso on every frame (0 CLIP!)
            idle_l = 52.0 if side == 1 else 112.0
            sweet_h = sh_j + ax(p, (88.0 if side == 1 else 86.0) + 14 * alive_b,
                                side * idle_l, (-112.0 if side == 1 else -138.0) + 12 * friendly_nod)
            coil_h = sh_j + ax(p, -34.0, side * (102.0 if side == 1 else 132.0), -14.0)
            shove_h = sh_j + ax(p, 218.0, side * (14.0 if side == 1 else 52.0), -26.0)

            h_pos = sweet_h * (1.0 - w_coil) + coil_h * w_coil
            if shove_live > 1e-4:
                h_pos = D.arc_lerp(h_pos, shove_h, min(1.0, shove_live), ax(p, 28, side * 56, 20))

            if side == 1:
                relax = D.ramp(f, 54.5, 64.0)
                walk_sw = sh_j + ax(p, 40.0 + 68.0 * (r_lift - l_lift), 68.0, -152.0)
                hip_h = p.root + ax(p, 22, 132, 24)
                rest_h = walk_sw * w_walk + hip_h * (1.0 - w_walk)
                h_pos = h_pos * (1.0 - relax) + rest_h * relax
                if w_hair > 1e-4:
                    ear = p.joint(HEAD) + p.direction(HEAD) * 75.0 + ax(p, 28.0 - 52.0 * abs(stroke), 82.0, -8.0)
                    h_pos = D.arc_lerp(h_pos, ear, w_hair, ax(p, 118, 68, 22))
            else:
                relax = D.ramp(f, 55.0, 64.0)
                purse_h = sh_j + ax(p, 68.0 + 50.0 * (l_lift - r_lift) * w_walk + 10.0 * alive_b * w_chin,
                                    -118.0, -144.0 + 10.0 * alive_b * w_chin)
                h_pos = h_pos * (1.0 - relax) + purse_h * relax

            pole = ax(p, -0.45 - 0.55 * w_coil, side * 1.15, -0.75 + 0.35 * w_coil)
            if side == 1:
                pole = pole * (1.0 - w_hair) + ax(p, 0.55, 1.15, -0.45) * w_hair
                pole = pole * (1.0 - w_chin) + ax(p, -0.5, 1.1, -0.25) * w_chin
            D.safe_reach(p, arm, h_pos, pole, ref_pose=stance, max_frac=0.92, min_frac=0.30)
            if side == 1 and w_hair > 0.2:
                p.turn(L_HAND, ax(p, f=1), -22.0 * w_hair + 18.0 * stroke * w_hair)

        # Pre-shove psycho `rage_tremor` (39..46) + MASSIVE self-endangering `elaine_knockback` (49..61)!
        if w_tremor > 0.05:
            D.rage_tremor(p, f, FWD, LEFT, amp=0.72 * w_tremor, torso_deg=8.0, arm_deg=8.5, head_deg=2.2, seed=13)
            p.turn(R_UPPER, FWD, -8.0 * w_tremor)                   # keep purse swinging outward!
        if kb_k > 1e-4:
            elaine_knockback(p, f, 49.0, 12.0, back_deg=30.0, twist_deg=20.0, arm_flail=26.0)

        p.turn(HEAD, FWD, 9.0 * w_sweet - 8.0 * w_coil - 12.0 * w_walk
               + 16.0 * w_hair + 6.0 * stroke * w_hair - 9.0 * w_chin)
        p.turn(HEAD, LEFT, 6.0 * friendly_nod - 10.0 * w_coil + 10.0 * shove_live - 12.0 * kb_k
               - 6.0 * w_hair - 12.0 * w_chin)
        p.turn(HEAD, UP, 8.0 * math.sin(f * math.tau / 20.0) * w_sweet + 8.0 * w_hair - 10.0 * w_chin)
        raw.append(p)

    over = D.apply_overlap(
        raw,
        {TRUNK: 0.35, L_COLLAR: 0.5, R_COLLAR: 0.5, HEAD: 1.3, L_FORE: 0.85, L_HAND: 1.55, R_FORE: 0.8},
        spring=0.07, fade_ends=2.5,
    )
    guarded = D.guard_poses(over, head_bones=[(HEAD, 46.0, 7.5)], limb_speed=30.0,
                            skip_speed=(L_THIGH, L_SHIN, R_THIGH, R_SHIN), ref_pose=stance)
    uncrimp_limbs(guarded, include_legs=False)

    return D.clip_from_poses(
        guarded,
        weapon=hang_purse(rig, guarded, outward_deg=22.0, yaw_deg=-40.0, swing_gain=0.20),
        about="get-out",
    )


def K_pulse(f, centre, width):
    return max(0.0, 1.0 - abs(f - centre) / width)


# -- Little Kicks' camera (T421) ------------------------------------------------------------------------------------
# Camera 0x3E (Beat Rush's alone) does place the hit shot (T393 thought not): its position script's last move, E5 to
# (2,500, -100, -1,000) relative to the target, puts the eye about 3,900 to the target's side, level with the foes'
# heads, which in battle 317 is straight through the other Grunt of the front row: for about a second the frame was
# the back of that Grunt. The eye is raised (y -1,000: it lands about 1,500 up, eye and focus read from RAM) so it
# looks down past a neighbour onto the target and her; in battles 300 and 324 the shot is the same, a little higher.
KICKS_CAMERA = [{"id": 0x3E, "script": 0, "offset": 41, "old": "c4099cff18fc", "new": "c40918fc18fc"}]


# -- the hit burst: Beat Rush's purple flash hides the little kicks ----------------------------------------------

RETIRE = 0xD860                   # a 10-instruction thread that ends itself (zeroed tail after the muffin top)
BURST = 0x801B24A8                # the hit-spark burst Beat Rush spawns on steps 5, 9 and 12 (Somersault and
                                  # Waterkick spawn it too, from 0x4830 and 0x5548)


def retire_code() -> bytes:
    """lh v0, 0x8015169C (this thread); v0 = 0x80162978 + 32 v0; sh -1, 0(v0): the thread ends on its first step."""
    words = [_ins(0x0F, 0, V0, 0x8015), _ins(0x21, V0, V0, 0x169C), 0, _r(0x00, 0, V0, V0) | (5 << 6),
             _ins(0x0F, 0, V1, 0x8016), _ins(0x09, V1, V1, 0x2978), _r(0x21, V0, V1, V0),
             _ins(0x09, ZERO, V1, -1), _r(0x08, 31), _ins(0x29, V0, V1, 0)]
    return b"".join(struct.pack("<I", w) for w in words)


def retire_patch() -> dict:
    """The self-ending thread, written by the look that owns the muffin mesh (tops-only): its bytes are zero only
    once that mesh is in, and `make check` validates each look on its own."""
    code = retire_code()
    return {"at": f"{RETIRE:#x}", "old": bytes(len(code)).hex(), "new": code.hex(),
            "about": "a thread that ends itself (the hit-spark burst of Little Kicks, Big Bowl, The Sponge)"}


def burst_off(blob: bytes, site: int) -> list[dict]:
    """Point one spawn of the hit burst at the self-ending thread (its hit sound, timing and damage stay)."""
    lui, addiu = struct.unpack_from("<II", blob, site - 4)
    assert lui == 0x3C04801B and addiu == 0x24840000 | (BURST & 0xFFFF), hex(site)
    target = BASE + RETIRE
    new = struct.pack("<II", 0x3C040000 | ((target + 0x8000) >> 16), 0x24840000 | (target & 0xFFFF))
    return [{"at": f"{site - 4:#x}", "old": blob[site - 4:site + 4].hex(), "new": new.hex(),
             "about": "no hit-spark burst over the performance"}]


# -- the effect's clock: the hold written into TIFA.BIN and camera 0x44 -------------------------------------

# (address, FF7's immediate) of every step count the two Meteor Strike threads compare with from the throw on
STEPS = [
    (0x801B8AF8, 0x30), (0x801B8B78, 0x39),           # the attacker's fall: steps 48-56
    (0x801B8C14, 0x2D), (0x801B8CF4, 0x32),           # the foe held up to 44, thrown 45-49, down 50-59
    (0x801B8DFC, 0x2C), (0x801B8E54, 0x2C),           # step 44: the turn before the throw
    (0x801B923C, 0x3C), (0x801B9388, 0x3C),           # its spin on the ground (60 - step), the end at 60
    (0x801B978C, 0x2D), (0x801B9794, 0x32), (0x801B981C, 0x32),   # master: the trail at 45, the blast at 50
    (0x801B9C40, 0x3A), (0x801B9CA4, 0x37), (0x801B9CC4, 0x3C),   # a camera call at 58, the hit at 55, the end
    (0x801B9A80, -0x32), (0x801B9C74, -0x31),         # master: sparks 50-60, the shake 49-56 (addiu v, v, -n)
]


def _ins(op, rs=0, rt=0, imm=0) -> int:
    return (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)


def _r(fn, rs=0, rt=0, rd=0) -> int:
    return (rs << 21) | (rt << 16) | (rd << 11) | fn


# registers
ZERO, AT_, V0, V1, A0, T2, T3, S2 = 0, 1, 2, 3, 4, 10, 11, 18


def rise_code() -> bytes:
    """The rise step (steps 31-35 at 0x801B8AFC, 30 instructions): FF7 lifts the attacker and the hand point 840 a
    step; this does the same in fewer instructions (a multiply for the actor's record, 0xB9C bytes) and adds
    0x19A to the foe's pitch (+0x1A44 of its record) each step, so it turns over on the way up (0x802 after five;
    the throw sets 0x800, FF7's head-first fall)."""
    lui = lambda rt, i: _ins(0x0F, 0, rt, i)          # noqa: E731
    lw = lambda rt, o, b: _ins(0x23, b, rt, o)          # noqa: E731
    lh = lambda rt, o, b: _ins(0x21, b, rt, o)          # noqa: E731
    lhu = lambda rt, o, b: _ins(0x25, b, rt, o)         # noqa: E731
    sh = lambda rt, o, b: _ins(0x29, b, rt, o)          # noqa: E731
    ori = lambda rt, rs, i: _ins(0x0D, rs, rt, i)       # noqa: E731
    addiu = lambda rt, rs, i: _ins(0x09, rs, rt, i)     # noqa: E731
    addu = lambda rd, rs, rt: _r(0x21, rs, rt, rd)      # noqa: E731
    subu = lambda rd, rs, rt: _r(0x23, rs, rt, rd)      # noqa: E731
    mult = lambda rs, rt: _r(0x18, rs, rt)              # noqa: E731
    mflo = lambda rd: _r(0x12, rd=rd)                   # noqa: E731
    j = lambda a: (0x02 << 26) | ((a >> 2) & 0x3FFFFFF)  # noqa: E731
    words = [
        lui(A0, 0x801F), lw(A0, 0x3D5C, A0), ori(T3, ZERO, 0xB9C), mult(A0, T3),       # the attacker's record
        lhu(T2, 0x10, S2), mflo(V0), lui(AT_, 0x8015), addu(AT_, AT_, V0),
        lhu(V1, 0x1A4E, AT_), 0, subu(V1, V1, T2), sh(V1, 0x1A4E, AT_),                 # its y -= 840
        lui(V0, 0x801F), lhu(V1, 0x5362, V0), lh(A0, 0x14, S2), subu(V1, V1, T2),
        sh(V1, 0x5362, V0),                                                             # the hand point's too
        mult(A0, T3), 0, 0, mflo(V0), lui(AT_, 0x8015), addu(AT_, AT_, V0),              # the foe's record
        lhu(V1, 0x1A44, AT_), 0, addiu(V1, V1, 0x19A), sh(V1, 0x1A44, AT_),              # its pitch += 0x19A
        j(0x801B8BD8), 0, 0]
    return b"".join(struct.pack("<I", w) for w in words)


def code_patches(blob: bytes) -> list[dict]:
    out = []
    for addr, old in STEPS:
        o = addr - BASE
        have = blob[o:o + 2]
        want_old = struct.pack("<H", old & 0xFFFF)
        assert have == want_old, (hex(addr), have.hex())
        new = struct.pack("<H", (old - HOLD if old < 0 else old + HOLD) & 0xFFFF)
        out.append({"at": f"{o:#x}", "old": have.hex(), "new": new.hex(),
                    "about": f"step {abs(old)} -> {abs(old) + HOLD}"})
    o = 0x801B8AFC - BASE
    new = rise_code()
    out.append({"at": f"{o:#x}", "old": blob[o:o + len(new)].hex(), "new": new.hex(),
                "about": "the rise turns the foe over"})
    return out


CAMERA = [{"id": 0x44, "script": 1, "wait": 0, "old": 43, "new": 43 + HOLD},     # position: the sky shot to step 44
          {"id": 0x44, "script": 0, "wait": 2, "old": 7, "new": 7 + HOLD}]       # focus: the top, steps 35-42
# T370: the sky shot (script 0's second move, to (500, -6000, 5000); CAMDAT1 mirrored; CAMDAT2 has a leading DC)
# comes in closer so the carton and the dangling foe read at 320x240.
SKY_Z, SKY_Y = 2100, -4900          # T393: closer and down to her height (FF7: 5000, -6000): reads, less fogged
for _name, _lead, _old, _new in (("STAGE1/CAMDAT0.LZS", 0, 5000, SKY_Z), ("STAGE1/CAMDAT1.LZS", 0, -5000, -SKY_Z),
                                 ("STAGE1/CAMDAT2.LZS", 1, 5000, SKY_Z)):
    CAMERA.append({"file": _name, "id": 0x44, "script": 0, "offset": 15 + _lead,
                   "old": struct.pack("<hh", -6000, _old).hex(), "new": struct.pack("<hh", SKY_Y, _new).hex()})


def look_json(c: K.Clip, key: int = 4) -> dict:
    """The clip at rotation precision `key` (the container is full: FF7's six others stay at key 0)."""
    from fs7 import battlemodel as bm, snapkit
    body = snapkit.requantise(bm.Animation(0, c.body, len(c.body)), key)
    weapon = snapkit.requantise(bm.Animation(0, c.weapon, len(c.weapon)), 2)
    row = lambda pos, rots: list(pos) + [v for r in rots for v in r]     # noqa: E731
    return {"body": {"key": key, "frames": [row(p, r) for p, r in body.frames]},
            "weapon": {"key": 2, "frames": [row(p, r) for p, r in weapon.frames]}}


def looks(clips: dict) -> dict[str, Path]:
    import json
    from fs7 import config
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        blob = d.read("MAGIC/TIFA.BIN")
    finally:
        d.close()
    data = {"version": 1, "who": "tifa", "slot": "3-2", "effect": "TIFA",
            "about": f"Jujyfruits: the leap, the foe upside down, the last candy shaken out of the carton in mid-air, the slam",
            "clips": {str(METEOR): look_json(clips["jujyfruits"])},
            "code": code_patches(blob), "camera": CAMERA}
    out = OUT / "jujyfruits.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, separators=(",", ":")).replace("],[", "],\n[")
    out.write_text(text + "\n")
    return {"3-2": out}


def build(sheets: Path | None = None) -> dict:
    rig = K.Rig.party("TIFA")
    out = {"jujyfruits": jujyfruits(rig)}
    if sheets:
        c = out["jujyfruits"]
        K.preview(rig, c, sheets / "jujyfruits-all.png", frames=[16, 28, 34, 40, 46, 104, 110], yaws=(0, 60, 300),
                  close=True, title=f"Elaine: Jujyfruits ({c.frames()} frames)")
        K.preview(rig, c, sheets / "jujyfruits-snack.png", frames=[54, 60, 72, 78, 90, 97], yaws=(0, 40, 320),
                  size=(300, 360), close=True, title="Elaine: Jujyfruits, the snack")
    return out


def dumpster(rig: K.Rig) -> K.Clip:
    """Dumpster (2-2, Meteodrive: TIFA.BIN entry 3): casual approach (0..9) -> VIOLENT FERAL TWO-HAND LIFT
    (escalating 15 Hz rage_tremor during strain 10..33) -> UNHINGED HEAVE (cursed_spasm 34..37) -> backflip
    suplex into dumpster -> MASSIVE off-balance disgusted recoil_knockback stumble & filth-shake (46),
    purse cleanly stashed (0 CLIP)."""
    poses, _ = rig.ff7("TIFA", 3)
    stance = rig.pose()
    n = len(poses)

    raw: list[K.Pose] = []
    for f in range(n):
        p = poses[f].copy()
        if 10 <= f < 34:
            # Escalating feral 15 Hz strain tremor as she lifts a full-grown foe violently overhead!
            tr_w = D.ramp(f, 10.0, 16.0)
            D.rage_tremor(p, f, ax(p, f=1.0), ax(p, l=1.0), amp=0.95 * tr_w,
                          torso_deg=9.5, arm_deg=11.0, head_deg=2.4, seed=19)
            D.replant_ff7_feet(p, poses[f], knee_front=FWD, max_frac=0.96)
        elif f >= 34:
            k = D.ramp(f, 34.0, 37.0)
            upright = poses[f].direction(TRUNK)[1] < -0.55
            grounded = upright and max(poses[f].tip(L_TOE)[1], poses[f].tip(R_TOE)[1]) > -25.0
            if grounded:
                if f == n - 1:
                    # Standing post-landing: HUGE disgusted off-balance stumble-back knockback recoil!
                    p.root = p.root + BACK * 46.0 + LEFT * 28.0 + DOWN * 28.0
                    p.turn(PELVIS, FWD, -14.0)
                    turn_upper(p, LEFT, -24.0)
                    turn_upper(p, FWD, -14.0)
                    turn_upper(p, UP, 22.0)
                    shrug(p, left_deg=16.0, right_deg=-10.0)
                    D.replant_ff7_feet(p, poses[f], knee_front=FWD, max_frac=0.96)
                    # Right arm flails out for balance on the stumble!
                    safe_r(p, p.joint(R_UPPER) + ax(p, 55.0, -148.0, 42.0), pole=ax(p, -0.2, -1.0, -0.6),
                           ref_pose=stance, max_frac=0.92, min_frac=0.35)
                else:
                    # Unhinged heave launch (34..37) with feral spasm + disgusted recoil!
                    p.root = p.root + BACK * (28.0 * k) + LEFT * (20.0 * k) + DOWN * (22.0 * k)
                    p.turn(PELVIS, FWD, -11.0 * k)
                    turn_upper(p, LEFT, -16.0 * k)
                    turn_upper(p, FWD, -12.0 * k)
                    turn_upper(p, UP, 18.0 * k)
                    D.cursed_spasm(p, f, ax(p, f=1.0), ax(p, l=1.0), amp=0.65 * k, freq=1.9, head_deg=2.2)
                    D.replant_ff7_feet(p, poses[f], knee_front=FWD, max_frac=0.96)

            # Violent left-hand filth-shake whip (zero elbow locks!)
            whip_fore = math.sin((f - 34.0) * math.pi / 2.0)
            whip_hand = math.sin((f - 35.3) * math.pi / 2.0)
            l_sh = p.joint(L_UPPER)
            want_l = l_sh + ax(p, 88.0 + 22.0 * whip_fore, 134.0 + 30.0 * whip_fore, 28.0 + 42.0 * whip_fore)
            cur_l = p.tip(L_HAND)
            safe_l(p, cur_l * (1.0 - k) + want_l * k, pole=ax(p, -0.25, 1.0, -0.85), ref_pose=stance,
                   max_frac=0.92, min_frac=0.38)
            p.turn(L_FORE, ax(p, f=1), 24.0 * whip_fore * k)
            p.turn(L_HAND, ax(p, f=1), 38.0 * whip_hand * k)
            p.turn(L_HAND, ax(p, l=1), 26.0 * whip_hand * k)

            # Disgusted head-turn away from the filthy bin
            p.turn(HEAD, ax(p, f=1), 22.0 * k)
            p.turn(HEAD, UP, 24.0 * k)
            p.turn(HEAD, ax(p, l=1), -10.0 * k)
        raw.append(p)

    # Guard neck ONLY (limb_speed=0 preserves FF7's suplex flip and upright stumble recovery at f=46!)
    guarded = D.guard_poses(raw, head_bones=[(HEAD, 48.0, 7.8)], limb_speed=0.0, ref_pose=stance)
    uncrimp_limbs(guarded, include_legs=False)
    return D.clip_from_poses(
        guarded,
        weapon=stashed_weapon,
        about="dumpster",
    )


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
