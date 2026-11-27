"""T393: Elaine's storyboard rebuilds (Big Bowl, The Sponge) on TIFA.BIN: a beat before FF7's hit, and props that move.

FF7's effect keeps its own clock (docs/LIMITS.md T315): Somersault hits on its step 13 and Waterkick on its own, far
too soon for a gag before the hit. `delay_stub` sits between the dispatcher's thread and FF7's master: for the first
`delay` steps it only counts (honouring the battle's pause flag), then it runs FF7's master with the step it expects
(step - delay) and puts the delay back afterwards, so every spawn, sound, hit and the end come `delay` steps later
and nothing in FF7's code changes. The body clip gets the same number of frames in front of FF7's motion.

Props ride `elaine_props.draw_callback` wrappers (each calls the one before it once); `anim` adds a per-step table
(rotation about x and z, a lift) so a prop can drop, rock or hinge.
"""
from __future__ import annotations

import struct

BASE = 0x801B0000
PAUSE = 0x80062D98                # FF7's masters do nothing while this byte is set (the battle is paused)
THREAD = 0x8015169C               # the running thread's index
RECORDS = 0x80162978              # thread records, 32 bytes each: +0 state (-1 ends), +2 step


BOWL_DELAY = 30                   # Big Bowl: steps before FF7's Somersault starts (the measuring beat)


def _ins(op, rs=0, rt=0, imm=0):
    return (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)


def _reg(fn, rs=0, rt=0, rd=0, sh=0):
    return (rs << 21) | (rt << 16) | (rd << 11) | (sh << 6) | fn


ZERO, AT, V0, V1, A0, SP, RA = 0, 1, 2, 3, 4, 29, 31


def delay_stub(at: int, native: int, delay: int) -> bytes:
    """A thread function at file offset `at` that holds FF7's master (file offset `native`) back `delay` steps."""
    w = []
    w += [_ins(15, 0, V0, PAUSE >> 16 & 0xFFFF), _ins(36, V0, V0, PAUSE & 0xFFFF), 0]
    paused = len(w)
    w += [_ins(5, V0, ZERO, 0), 0]                                       # bne v0, zero, -> native (paused)
    w += [_ins(15, 0, V0, (THREAD + 0x8000) >> 16), _ins(33, V0, V0, THREAD & 0xFFFF), 0,
          _reg(0, rt=V0, rd=V0, sh=5),
          _ins(15, 0, V1, RECORDS >> 16), _ins(9, V1, V1, RECORDS & 0xFFFF), _reg(33, V0, V1, V1),   # v1 = record
          _ins(33, V1, V0, 2), 0,                                        # v0 = step
          _ins(10, V0, AT, delay)]                                       # slti at, v0, delay
    run = len(w)
    w += [_ins(4, AT, ZERO, 0), 0,                                       # beq at, zero, run
          _ins(9, V0, V0, 1), _reg(8, rs=RA), _ins(41, V1, V0, 2)]       # step += 1; jr ra; (sh in the slot)
    w[run] |= (len(w) - run - 1) & 0xFFFF
    w += [_ins(9, V0, V0, -delay), _ins(41, V1, V0, 2),                  # run: step -= delay
          _ins(9, SP, SP, -24), _ins(43, SP, RA, 16), _ins(43, SP, V1, 20),
          (3 << 26) | ((BASE + native) >> 2 & 0x3FFFFFF), 0,               # jal native
          _ins(35, SP, V1, 20), 0, _ins(33, V1, V0, 2), 0,
          _ins(9, V0, V0, delay), _ins(41, V1, V0, 2),                    # step += delay
          _ins(35, SP, RA, 16), 0, _reg(8, rs=RA), _ins(9, SP, SP, 24)]
    w[paused] |= (len(w) - paused - 1) & 0xFFFF
    w += [(2 << 26) | ((BASE + native) >> 2 & 0x3FFFFFF), 0]             # paused: j native
    return struct.pack(f"<{len(w)}I", *w)


# -- performances ---------------------------------------------------------------------------------------------

def _hips(p, E):
    """Both hands on her hips (the elbows out)."""
    for side, arm in ((1, E.L_UPPER), (-1, E.R_UPPER)):
        p.reach(arm, p.root + E.ax(p, 25, side * 135, 25), pole=E.ax(p, -0.5, side, -0.2))


def _step(p, E, phase: float, size: float):
    """A small walking step: `phase` 0-1 swings one leg then the other, `size` in degrees."""
    import math
    import snap_kit as K
    a = math.sin(phase * 2 * math.pi) * size
    p.turn(E.L_THIGH, E.LEFT, a)
    p.turn(E.R_THIGH, E.LEFT, -a)
    p.turn(E.L_SHIN, E.LEFT, max(0.0, -a) * 1.2)
    p.turn(E.R_SHIN, E.LEFT, max(0.0, a) * 1.2)
    return K


def big_bowl(rig):
    """Big Bowl (1-2, Somersault: entry 1, 70f): sweet polite diner presentation (0..28) -> eerie overhead
    two-hand bowl hoist & rage tremor (29..39) -> ABRUPT VIOLENT TWO-HAND OVERHEAD BOWL-SLAM on BOWL_HIT=43
    (deadpan_whip + punch_impact_pulse) -> HUGE recoil_knockback shockwave (43..55) -> abrupt return to
    smug hands-on-hips judgment (55..69), zero skate & zero locks."""
    import math
    import numpy as np
    import snap_disney as D
    import snap_kit as K
    import elaine_snaps as E

    stance = rig.pose()
    n = BOWL_STEPS
    face = rig_face(rig, E)
    home = stance.root.copy()
    back = np.array([0.0, 0.0, 380.0])                             # two real steps away from the foe (-z)
    l0 = stance.tip(E.L_SHIN).copy()
    r0 = stance.tip(E.R_SHIN).copy()
    l0[1] = r0[1] = stance.tip(E.L_SHIN)[1]
    mid0 = 0.5 * (l0 + r0)

    r_track = [(-1.0, -1.0, r0), (1.0, 5.0, r0 + back)]
    l_track = [(-1.0, -1.0, l0), (5.0, 9.0, l0 + back)]

    raw: list[K.Pose] = []
    for f in range(n):
        p = stance.copy()
        l_ank, l_lift = D.step_sequence(l_track, f, lift=74.0)
        r_ank, r_lift = D.step_sequence(r_track, f, lift=74.0)
        foot_mid = 0.5 * (l_ank + r_ank)
        foot_delta = foot_mid - mid0
        foot_delta[1] = 0.0

        # Beat envelopes (preserving exact storyboard timing: BOWL_APPEAR=34, BOWL_HIT=43)
        w_walk = D.window(f, 0.5, 9.5, 1.0, 1.5)
        w_size = D.window(f, 9.0, 19.5, 3.5, 3.0)                  # sweet polite sizing up
        w_circ = D.window(f, 18.0, 29.0, 3.0, 2.5)                 # polite big-salad circle
        w_hoist = D.window(f, 28.0, 40.0, 3.5, 2.0)                # BOTH hands overhead hoisting bowl!
        w_pre_tr = D.window(f, 34.0, 39.0, 2.0, 1.5)               # pre-slam rage tremor!

        # ABRUPT VIOLENT TWO-HAND OVERHEAD BOWL-SLAM right on BOWL_HIT = 43!
        slam_whip = D.deadpan_whip(f, 38.5, float(BOWL_HIT), float(BOWL_HIT) + 4.5,
                                   hold_amp=0.04, over=1.28, end=1.0)
        slam_imp = D.punch_impact_pulse(f, float(BOWL_HIT), antic_frames=3.5, snap_frames=2.5,
                                        settle_frames=6.5, antic=-0.38, over=1.30)
        slam_env = D.window(f, 36.0, float(BOWL_HIT) + 6.0, 2.0, 3.0)
        slam_live = max(0.0, 0.55 * slam_whip + 0.50 * max(0.0, slam_imp)) * slam_env
        antic_up = min(0.0, slam_imp) * slam_env

        # HUGE shockwave knockback recoil (43..55)!
        kb_dt = f - float(BOWL_HIT)
        kb_k = 0.0
        if 0.0 < kb_dt < 12.0:
            u = kb_dt / 12.0
            kb_k = (min(1.0, kb_dt / 2.0) ** 0.7) * (1.0 - D.smoothstep(max(0.0, (u - 0.22) / 0.78)))

        w_judge = D.ramp(f, float(BOWL_HIT) + 10.0, float(BOWL_HIT) + 15.0)
        w_lean_in = D.window(f, float(BOWL_HIT) + 16.0, float(BOWL_HIT) + 25.0, 3.5, 4.0)

        t_c = min(1.0, max(0.0, (f - 19.0) / 8.5))
        c_prog = D.ease_in_out(t_c, 2.0)
        c_bottom = math.sin(math.pi * c_prog) if 18.5 <= f <= 28.5 else 0.0
        c_top_inhale = D.window(f, 17.5, 21.0, 2.0, 2.0)

        # Grounded root: dainty polite setup -> towering overhead hoist -> BRUTAL 72-unit SLAM -> KNOCKBACK!
        walk_bob = -14.0 * max(l_lift, r_lift) * w_walk + 14.0 * (1.0 - max(l_lift, r_lift)) * w_walk
        wt_left = (16.0 * (l_lift - r_lift) * w_walk
                   + 18.0 * w_size
                   + 26.0 * w_judge * (1.0 - 0.5 * w_lean_in))
        wt_fwd = (-8.0 * w_size
                  + 18.0 * c_bottom * w_circ
                  - 24.0 * w_hoist
                  + 56.0 * slam_live                                # violent forward slam drive!
                  - 64.0 * kb_k                                     # huge knockback blast!
                  + 24.0 * w_lean_in * w_judge)
        hip_drop = (walk_bob
                    + 12.0 * w_size
                    - 10.0 * c_top_inhale
                    + 36.0 * c_bottom * w_circ
                    - 20.0 * w_hoist + 26.0 * antic_up              # stretch WAY UP overhead before slamming!
                    + 70.0 * slam_live                              # floor-shaking overhead slam squat!
                    + 28.0 * kb_k                                   # heavy shockwave stumble drop!
                    + 12.0 * w_judge + 18.0 * w_lean_in * w_judge)
        p.root = home + foot_delta + E.FWD * wt_fwd + E.LEFT * wt_left + K.DOWN * hip_drop
        if f >= 9:
            D.moving_hold(p, f, E.FWD, E.LEFT, amp=1.0, period=19.0, spine_deg=3.8, sway_deg=3.4,
                          head_deg=2.2, hip_drop=5.0, sway_shift=8.0, head=False, root_shift=True)

        p.turn(E.PELVIS, E.FWD, -7.0 * w_size - 10.0 * w_judge + 8.0 * (l_lift - r_lift) * w_walk)
        p.turn(E.PELVIS, K.UP, -5.0 * w_size + 12.0 * slam_live - 12.0 * kb_k - 8.0 * w_judge)

        E.ground_feet(p, l_ank, l_lift, r_ank, r_lift, stance, max_frac=0.96)

        # Cohesive upper body: sweet polite -> arched WAY back overhead -> VIOLENT +32° FORWARD SLAM -> KNOCKBACK!
        pitch_up = (4.0 * w_walk
                    - 6.0 * w_size
                    - 8.0 * c_top_inhale + 10.0 * c_bottom * w_circ
                    - 20.0 * w_hoist + 22.0 * antic_up
                    + 34.0 * slam_live                              # brutal two-hand overhead smash!
                    - 6.0 * w_judge + 12.0 * w_lean_in * w_judge)
        roll_up = (6.0 * (r_lift - l_lift) * w_walk
                   + 7.0 * w_size
                   + 8.0 * w_judge * (1.0 - 0.6 * w_lean_in))
        yaw_up = (5.0 * w_size + 8.0 * w_judge)
        E.turn_upper(p, E.LEFT, pitch_up)
        E.turn_upper(p, E.FWD, roll_up)
        E.turn_upper(p, K.UP, yaw_up)
        E.shrug(p, left_deg=18.0 * w_hoist - 14.0 * antic_up + 5.0 * w_judge,
                right_deg=18.0 * w_hoist - 14.0 * antic_up + 5.0 * w_judge)

        # Arms: sweet presentation -> BOTH HANDS HOIST HIGH OVERHEAD -> VIOLENT TWO-HAND SLAM -> smug hips!
        head_j = p.joint(E.HEAD)
        l_sh, r_sh = p.joint(E.L_UPPER), p.joint(E.R_UPPER)
        hip_l = p.root + E.ax(p, 24, 132, 24)
        hip_r = p.root + E.ax(p, 18, -124, -46)
        walk_l = l_sh + E.ax(p, 45 + 45 * (r_lift - l_lift), 62, -150)
        walk_r = r_sh + E.ax(p, 45 + 45 * (l_lift - r_lift), -62, -150)

        pulse_s = 18.0 * math.sin(max(0.0, f - 10.0) * math.pi / 4.0)
        size_l = l_sh + E.ax(p, 145 + pulse_s, 18, -12)
        size_r = r_sh + E.ax(p, 145 + pulse_s, -12, -52)

        ang_l = math.pi / 2.0 + c_prog * math.pi
        ang_r = math.pi / 2.0 - c_prog * math.pi
        circ_l = l_sh + E.ax(p, 142, 25 + abs(math.cos(ang_l)) * 105, -25 + math.sin(ang_l) * 140)
        circ_r = r_sh + E.ax(p, 142, -25 - abs(math.cos(ang_r)) * 105, -25 + math.sin(ang_r) * 140)

        # TWO-HAND OVERHEAD HOIST & VIOLENT SLAM!
        hoist_l = l_sh + E.ax(p, 52, 42, 202)
        hoist_r = r_sh + E.ax(p, 52, -42, 202)
        slam_lo_l = l_sh + E.ax(p, 178, 34, -118)
        slam_lo_r = r_sh + E.ax(p, 178, -34, -118)

        if f < 19:
            u = D.ramp(f, 8.0, 12.5)
            l_pos = D.arc_lerp(walk_l, size_l, u, E.ax(p, 22, 32, 14))
            r_pos = D.arc_lerp(walk_r, size_r, u, E.ax(p, 22, -32, 14))
            l_pole, r_pole = E.ax(p, -0.2, 1.0, -0.8), E.ax(p, -0.2, -1.0, -0.8)
        elif f < 29:
            u = D.ramp(f, 18.0, 21.0)
            l_pos = D.arc_lerp(size_l, circ_l, u, E.ax(p, 18, 28, 32))
            r_pos = D.arc_lerp(size_r, circ_r, u, E.ax(p, 18, -28, 32))
            l_pole, r_pole = E.ax(p, -0.25, 1.0, -0.8), E.ax(p, -0.25, -1.0, -0.8)
        elif f < 38.5:
            u = D.ramp(f, 27.5, 35.5)
            l_pos = D.arc_lerp(circ_l, hoist_l, u, E.ax(p, 28, 42, 32))
            r_pos = D.arc_lerp(circ_r, hoist_r, u, E.ax(p, 28, -42, 32))
            l_pole, r_pole = E.ax(p, 0.1, 1.0, -0.6), E.ax(p, 0.1, -1.0, -0.6)
        elif f < BOWL_HIT + 8:
            t_s = min(1.0, max(0.0, slam_whip))
            l_pos = D.arc_lerp(hoist_l, slam_lo_l, t_s, E.ax(p, 44, 28, 18))
            r_pos = D.arc_lerp(hoist_r, slam_lo_r, t_s, E.ax(p, 44, -28, 18))
            l_pole, r_pole = E.ax(p, -0.1, 1.0, -0.8), E.ax(p, -0.1, -1.0, -0.8)
        else:
            u = D.ramp(f, float(BOWL_HIT) + 8.0, float(BOWL_HIT) + 14.0)
            l_pos = D.arc_lerp(slam_lo_l, hip_l, u, E.ax(p, 15, 55, -20))
            r_pos = D.arc_lerp(slam_lo_r, hip_r, u, E.ax(p, 15, -55, -20))
            l_pole = E.ax(p, -0.5, 1.05, -0.25)
            r_pole = E.ax(p, -0.5, -1.05, -0.25)

        E.safe_l(p, l_pos, pole=l_pole, ref_pose=stance, max_frac=0.91)
        E.safe_r(p, r_pos, pole=r_pole, ref_pose=stance, max_frac=0.91)

        # Pre-slam rage tremor (35..40) + HUGE post-impact shockwave recoil_knockback (43..55)!
        if w_pre_tr > 0.05:
            D.rage_tremor(p, f, E.FWD, E.LEFT, amp=0.75 * w_pre_tr, torso_deg=8.5, arm_deg=9.5, head_deg=2.0, seed=23)
        if kb_k > 1e-4:
            E.elaine_knockback(p, f, float(BOWL_HIT), 12.0, back_deg=28.0, twist_deg=18.0, arm_flail=28.0)
            if f < BOWL_HIT + 5:
                D.rage_tremor(p, f, E.FWD, E.LEFT, amp=0.65 * (1.0 - (f - BOWL_HIT) / 5.0),
                              torso_deg=7.5, arm_deg=8.5, head_deg=1.8, seed=29)

        # Head: sweet tilt -> gazing up at giant bowl -> violent whip into slam -> smug approving nod!
        p.turn(E.HEAD, E.FWD, 15.0 * w_size + 8.0 * w_judge * (1.0 - w_lean_in))
        if w_hoist > 0.01:
            E.look_at(p, face, head_j + E.ax(p, 260, 0, 520), 0.55 * w_hoist)
        if BOWL_HIT + 13 <= f < BOWL_HIT + 21:
            nod = math.sin((f - BOWL_HIT - 13) * math.pi / 4.0)
            p.turn(E.HEAD, E.LEFT, 12.0 * nod)
        else:
            p.turn(E.HEAD, E.LEFT, 12.0 * slam_live - 12.0 * kb_k - 8.0 * w_judge + 10.0 * w_lean_in * w_judge)
        raw.append(p)

    over = D.apply_overlap(
        raw,
        {E.TRUNK: 0.35, E.L_COLLAR: 0.5, E.R_COLLAR: 0.5, E.HEAD: 1.25, E.L_FORE: 0.8, E.L_HAND: 1.35, E.R_FORE: 0.8},
        spring=0.07, fade_ends=2.0,
    )
    guarded = D.guard_poses(over, head_bones=[(E.HEAD, 46.0, 7.5)], limb_speed=24.0, ref_pose=stance)
    E.uncrimp_limbs(guarded, include_legs=False)
    return D.clip_from_poses(guarded, weapon=lambda p, f: K.pointing([0, 0, 1], [0, 24000, 0]), about="big-bowl")


def _hips_one(p, E, side):
    arm = E.L_UPPER if side == 1 else E.R_UPPER
    p.reach(arm, p.root + E.ax(p, 25, side * 135, 25), pole=E.ax(p, -0.5, side, -0.2))


def rig_face(rig, E):
    return E.face_dir(rig)


# -- Big Bowl: a giant salad bowl flips over onto the foe -------------------------------------------------------

BOWL_HIT = BOWL_DELAY + 13        # FF7's Somersault hits on its step 13: the bowl lands then
BOWL_APPEAR = BOWL_HIT - 9        # the bowl comes into view high above the foe, right side up, and flips as it falls
BOWL_LINGER = 12                  # steps the master runs on past FF7's end (28), so the bowl stays to be looked at
BOWL_STEPS = BOWL_DELAY + 28 + BOWL_LINGER
BOWL_H0 = 512                     # the bowl is built for a target whose framing height is up to this (it grows with it)
BOWL_R, BOWL_TALL = 700, 820      # rim radius and height (FF7 units, y down: the rim on the floor, the dome up)


def bowl_mesh() -> dict:
    """An upturned wooden salad bowl (dark lip, light body, foot ring), lettuce leaves sticking out under the rim, and a
    green salad face across the opening (it faces down when the bowl is upturned, so it shows only while it falls
    right side up)."""
    import numpy as np
    import cameo_kit as C
    import snap_kit as K
    n = 8
    wood, stripe, lip, foot = (218, 164, 98), (150, 96, 50), (104, 62, 32), (176, 120, 66)
    rings = [(BOWL_R, 0, lip), (BOWL_R + 25, -80, lip), (BOWL_R - 10, -340, wood), (BOWL_R - 160, -630, stripe),
             (BOWL_R - 380, -BOWL_TALL, wood)]
    tris, cols = [], []
    for (r0, y0, c0), (r1, y1, c1) in zip(rings, rings[1:]):
        for i in range(n):
            a, b = i * 2 * np.pi / n, (i + 1) * 2 * np.pi / n
            p = lambda r, y, t: (r * np.cos(t), y, r * np.sin(t))       # noqa: E731
            tris += C.quad(p(r0, y0, a), p(r0, y0, b), p(r1, y1, b), p(r1, y1, a))
            cols += [c1, c1]
    shell = C.facets(tris, cols, centre=(0, -BOWL_TALL / 2, 0), lit=(.45, .25))
    top = [(rings[-1][0] * np.cos(t), -BOWL_TALL, rings[-1][0] * np.sin(t)) for t in np.arange(n) * 2 * np.pi / n]
    cap = C.facets([(top[0], top[i], top[i + 1]) for i in range(1, n - 1)], foot, centre=(0, 0, 0), lit=(.45, .25))
    leaves = []
    for i in range(6):                                       # lettuce poking out under the rim, flat on the floor
        t = (i + .3) * 2 * np.pi / 6
        d, s = np.array([np.cos(t), 0, np.sin(t)]), np.array([-np.sin(t), 0, np.cos(t)])
        base = d * (BOWL_R - 30) + np.array([0, -6, 0])     # out from under the rim and up against its side
        tip = d * (BOWL_R + 260) + s * 70 * (-1) ** i + np.array([0, -380, 0])
        green = (72, 168, 48) if i % 2 else (150, 214, 84)
        leaves.append(C.facets([(base - s * 190, base + s * 190, tip)], green,
                               centre=base - d * 400 + np.array([0, 300, 0]), lit=(.2, .3)))
    rim = [(BOWL_R * np.cos(t), 4, BOWL_R * np.sin(t)) for t in np.arange(n) * 2 * np.pi / n]
    face = C.facets([(rim[0], rim[i], rim[i + 1]) for i in range(1, n - 1)], (86, 176, 56), centre=(0, -300, 0),
                    lit=(.3, .2))
    tomato = C.tube([(-150, 4, 80), (-150, 110, 80)], [150, 10], (214, 40, 28), sides=3, caps=False, lit=(.3, .2))
    return K.mesh_json(C.Soup.join([shell, cap, *leaves, face, tomato]),
                       note="Giant upturned wooden salad bowl with lettuce under the rim (T393)")


def bowl_table() -> bytes:
    """Per raw step: x turn and z turn (1/256 turn) and the lift (negative up), from BOWL_APPEAR to the end."""
    import math
    out = bytearray()
    for s in range(BOWL_STEPS + 1):
        rx = rz = 0
        lift = 0
        if s < BOWL_HIT:                                     # falling: right side up, flipping over on the way down
            t = max(0.0, min(1.0, (s - BOWL_APPEAR) / (BOWL_HIT - BOWL_APPEAR)))
            lift = int(-2900 * (1 - t * t))
            rx = -int(round(128 * (1 - min(1.0, t * 1.25))))
            rx = max(rx, -128)
        else:                                                # the landing: it rocks on its rim and settles
            k = s - BOWL_HIT
            rz = int(round(14 * math.cos(k * math.pi / 3) * math.exp(-k / 5))) if k < 16 else 0
            lift = (-90, -40, -10)[k] if k < 3 else 0
        out += struct.pack("<bbh", rx, rz, lift)
    return bytes(out)


# -- where things go: the zeroed dolphin tail, written by tops-only.json (the look that owns the muffin mesh) ------

class Alloc:
    """First-fit allocation in TIFA.BIN's zeroed ranges (file offsets), 16-byte aligned."""

    def __init__(self, ranges):
        self.free = [list(r) for r in ranges]

    def take(self, n: int, align: int = 16) -> int:
        for r in self.free:
            at = (r[0] + align - 1) & ~(align - 1)
            if at + n <= r[1]:
                r[0] = at + n
                return at
        raise ValueError(f"no room for {n} bytes in TIFA.BIN's free tail: {self.free}")


# Zero in TIFA.BIN once tops-only's muffin is in (docs/LIMITS.md "Solid props"): after the self-ending thread, the
# Tops Only wrappers (0xFE60 on), the dumpster's callback (0xE400) and its floor cache (0xE700).
FREE = [(0xD888, 0xE400), (0xE710, 0xFE60),
        # and two threads of FF7's whose only spawns Big Bowl and The Sponge turn off (Somersault's 0x416C at 0x4D60,
        # Waterkick's 0x4F70 at 0x5A64; no other spawn or call of them in TIFA.BIN): their code is dead with those looks
        (0x416C, 0x4798), (0x4F70, 0x54E8), (0xE5A0, 0xE700)]


def _old(blob: bytes, at: int, n: int) -> str:
    """What a free range holds when the look's code goes in: zeros in the dolphin tail (the muffin mesh goes in
    first), FF7's bytes in the dead threads."""
    return (bytes(n) if at >= 0xD138 else blob[at:at + n]).hex()


def spawn_off(blob: bytes, site: int, func: int, retire: int) -> dict:
    """Point the spawn at `site` (lui a0 / addiu a0 for FF7's thread `func`) at the self-ending thread."""
    lui, addiu = struct.unpack_from("<II", blob, site)
    assert lui == 0x3C04801B and addiu == 0x24840000 | (func & 0xFFFF), (hex(site), hex(lui), hex(addiu))
    target = BASE + retire
    new = struct.pack("<II", 0x3C040000 | ((target + 0x8000) >> 16), 0x24840000 | (target & 0xFFFF))
    return {"at": f"{site:#x}", "old": blob[site:site + 8].hex(), "new": new.hex(),
            "about": f"no {func:#x} thread (Somersault's flip effects) over the bowl gag"}


def bowl_native(blob: bytes, retire: int) -> list[dict]:
    """big-bowl.json's own edits of FF7's Somersault master: its flip's dust, rays, trail and crescent are not
    spawned (the burst is already off: elaine_snaps.burst_off), and it ends BOWL_LINGER steps later."""
    out = [spawn_off(blob, site, func, retire) for site, func in
           ((0x4AE8, 0x3354), (0x4A10, 0x2F08), (0x4D08, 0x2758), (0x4D60, 0x416C))]
    assert blob[0x4F24:0x4F28] == struct.pack("<I", 0x2842001C)
    out.append({"at": "0x4f24", "old": blob[0x4F24:0x4F28].hex(),
                "new": struct.pack("<I", 0x28420000 | (0x1C + BOWL_LINGER)).hex(),
                "about": "Big Bowl: the bowl stays on the foe a little longer"})
    return out


def bowl_tail(alloc: Alloc, draw_callback, blob: bytes) -> tuple[list[dict], int]:
    """The delay stub, the anchored bowl's draw callback, its mesh and its step table; returns the patches and the
    callback's file offset (the dispatcher's new thread)."""
    out = []
    stub = delay_stub(0, 0x4798, BOWL_DELAY)
    stub_at = alloc.take(len(stub))
    table = bowl_table()
    table_at = alloc.take(len(table), 4)
    mesh = bytes.fromhex(bowl_mesh()["hex"])
    mesh_at = alloc.take(len(mesh))
    anchor = alloc.take(8, 8)
    code = draw_callback(stub_at, mesh_at, None, anchor, after=BOWL_APPEAR - 1, anim=(table_at, len(table) // 4),
                         scale_h=BOWL_H0)
    code_at = alloc.take(len(code))
    for at, raw, about in ((stub_at, stub, "Big Bowl: FF7's Somersault master held back for the measuring beat"),
                           (table_at, table, "Big Bowl: the bowl's fall, flip and rock, a step at a time"),
                           (mesh_at, mesh, "Big Bowl: the giant salad bowl"),
                           (code_at, code, "Big Bowl: draw the bowl over the foe's spot")):
        out.append({"at": hex(at), "old": _old(blob, at, len(raw)), "new": raw.hex(), "about": about})
    return out, code_at


# -- The Sponge: spongeworthy? A velvet case, a magnifying glass, and the case snapped shut on the foe ----------

SPONGE_DELAY = 48                 # Waterkick hits on its step 6: the hit (the case snapping shut) comes on step 54
SPONGE_HIT = SPONGE_DELAY + 6
SPONGE_LINGER = 12                # past FF7's end (16): she clutches the case
SPONGE_STEPS = SPONGE_DELAY + 16 + SPONGE_LINGER
SPONGE_STUB = None                # allocated
GLASS_FROM, GLASS_TO = 20, 44     # the magnifying glass is in her right hand for these steps
CASE_W, CASE_H, CASE_D, LID_T = 330, 140, 250, 60      # the case: width, base height, depth, lid thickness
OPEN, SNAP = (9, 14), (SPONGE_HIT - 1, SPONGE_HIT)      # the lid opens over these steps and snaps shut over these


def case_mesh() -> dict:
    """The case's base, held from below: dark red velvet outside, a red velvet bed on top with the ivory sponge
    (a puck with a dimple) sitting in it. Origin: the middle of its top face's back edge... centred: x and z centred,
    y 0 (top) to CASE_H (bottom)."""
    import cameo_kit as C
    import snap_kit as K
    outside, bed, ivory, dimple = (112, 18, 40), (200, 40, 64), (236, 230, 206), (176, 168, 140)
    w, d = CASE_W / 2, CASE_D / 2
    body = C.box((-w, 0, -d), (w, CASE_H, d), outside, lit=(.5, .3))
    top = C.facets(C.quad((-w + 15, -2, -d + 15), (w - 15, -2, -d + 15), (w - 15, -2, d - 15), (-w + 15, -2, d - 15)),
                   bed, centre=(0, 200, 0), lit=None)
    puck = C.tube([(0, -2, 0), (0, -62, 0)], [78, 70], ivory, sides=6, caps=False, lit=(.6, .3))
    cap = C.facets([((0, -62, 0), (70 * __import__('math').cos(a), -62, 70 * __import__('math').sin(a)),
                     (70 * __import__('math').cos(b), -62, 70 * __import__('math').sin(b)))
                    for a, b in ((i * 1.0472, (i + 1) * 1.0472) for i in range(6))],
                   [ivory, ivory, dimple, ivory, ivory, dimple], centre=(0, 200, 0), lit=None)
    return K.mesh_json(C.Soup.join([body, top, puck, cap]), note="The Sponge: velvet case, ivory sponge inside (T393)")


def lid_mesh() -> dict:
    """The lid, origin on its hinge (the back edge of the case's top); closed it covers z 0..CASE_D: dark red velvet
    outside, cream satin lining underneath (the face seen while it stands open)."""
    import cameo_kit as C
    import snap_kit as K
    outside, satin = (124, 22, 46), (240, 226, 196)
    w = CASE_W / 2
    shell = C.box((-w, -LID_T, 0), (w, 0, CASE_D), outside, lit=(.5, .3))
    # (two lining colours keep its two triangles apart: a mesh of quads only draws nothing, seen in the engine)
    lining = C.facets(C.quad((-w + 12, 3, 12), (w - 12, 3, 12), (w - 12, 3, CASE_D - 12), (-w + 12, 3, CASE_D - 12)),
                      [satin, (226, 208, 176)], centre=(0, -200, CASE_D / 2), lit=None)
    return K.mesh_json(C.Soup.join([shell, lining]), note="The Sponge: the case's lid, on its hinge (T393)")


def glass_mesh() -> dict:
    """An oversized magnifying glass: a dark wooden handle, a brass ring and a pale blue lens, standing upright
    (the ring above the hand)."""
    import math
    import cameo_kit as C
    import snap_kit as K
    handle, brass, lens = (70, 40, 22), (214, 172, 60), (186, 224, 246)
    r, n, y0 = 140, 6, -150                       # the ring's radius, sides and centre height (up)
    parts = [C.box((-20, -20, -20), (20, 110, 20), handle, lit=(.5, .3))]
    pts = [(r * math.sin(i * 2 * math.pi / n), y0 + r * math.cos(i * 2 * math.pi / n)) for i in range(n)]
    for i in range(n):                            # the ring: a band of quads in the x-y plane, 30 deep
        (x0, z0), (x1, z1) = pts[i], pts[(i + 1) % n]
        parts.append(C.facets(C.quad((x0, z0, -15), (x1, z1, -15), (x1, z1, 15), (x0, z0, 15)), brass,
                              centre=(0, y0, 0), lit=(.4, .3)))
    inner = [(x * .9, y0 + (y - y0) * .9, 0) for x, y in pts]   # the lens: one face (drawn both sides, flags 0x20)
    parts.append(C.facets([(inner[0], inner[i], inner[i + 1]) for i in range(1, n - 1)], lens,
                          centre=(0, y0, 200), lit=None))
    return K.mesh_json(C.Soup.join(parts), note="The Sponge: magnifying glass (T393)")


def lid_table() -> bytes:
    """Per raw step: the lid's turn about x (1/256 turn; 72 = open, about 100 degrees), no lift."""
    out = bytearray()
    for s in range(SPONGE_STEPS + 1):
        if s < OPEN[0]:
            a = 0.0
        elif s < OPEN[1]:
            a = (s - OPEN[0]) / (OPEN[1] - OPEN[0])
            a = a * a * (3 - 2 * a)
        elif s < SNAP[0]:
            a = 1.0
        elif s < SNAP[1]:
            a = 0.45
        else:
            a = 0.0
        out += struct.pack("<bbh", int(round(72 * a)), 0, 0)      # (+x turns the far edge up, y being down)
    return bytes(out)


# Camera 0x40 (Waterkick's, its own) is placed relative to the foe (opcodes F7/E5): it ends behind her, and inside
# a big foe (the Guard Scorpion). T393 makes it hers (F0/E4, the attacker-relative pair Beat Rush's 0x3E uses, the
# same in all three CAMDATs): close on the case at her front-left as it opens, then pulled back to a front-side
# shot of her and the foe for the inspection and the snap; the focus between them.
SPONGE_CAM = ((1000, -560, -260), (2100, -620, -700), 0x28)        # start, end (her frame: -z toward the foe), frames
SPONGE_FOCUS = ((0, -420, -100), (0, -420, -330), 0x28)


def sponge_camera() -> list[dict]:
    out = []
    pos = lambda op, xyz: bytes([op, 0]) + struct.pack("<3h", *xyz)       # noqa: E731
    (a, b, n), (fa, fb, fn) = SPONGE_CAM, SPONGE_FOCUS
    for name, lead, old0 in (("STAGE1/CAMDAT0.LZS", 1, "f700dc050cfee803e50030f818fce80328"),
                             ("STAGE1/CAMDAT1.LZS", 1, "f70024fa0cfe18fce500d00718fc18fc28"),
                             ("STAGE1/CAMDAT2.LZS", 2, "f700dc050cfe18fce50030f818fc18fc28")):
        out.append({"file": name, "id": 0x40, "script": 0, "offset": lead, "old": old0,
                    "new": (pos(0xF0, a) + pos(0xE4, b) + bytes([n])).hex()})
        out.append({"file": name, "id": 0x40, "script": 1, "offset": 0,
                    "old": "f900000000000000f503f4e50000000000000003",
                    "new": (pos(0xF9, fa) + bytes.fromhex("f503f4") + pos(0xE4, fb) + bytes([fn])).hex()})
    return out


def sponge_native(blob: bytes, retire: int) -> list[dict]:
    """the-sponge.json's own edits of FF7's Waterkick master: no water (its trail, droplets and rings), and it ends
    SPONGE_LINGER steps later (the burst is already off: elaine_snaps.burst_off)."""
    out = [spawn_off(blob, site, func, retire) for site, func in
           ((0x56BC, 0x258C), (0x58EC, 0x2F08), (0x598C, 0x2980), (0x59F8, 0x2980), (0x5A64, 0x4F70))]
    assert blob[0x5C28:0x5C2C] == struct.pack("<I", 0x28420010)
    out.append({"at": "0x5c28", "old": blob[0x5C28:0x5C2C].hex(),
                "new": struct.pack("<I", 0x28420000 | (0x10 + SPONGE_LINGER)).hex(),
                "about": "The Sponge: she keeps the case a little longer"})
    return out


def sponge_tail(alloc: Alloc, draw_callback, blob: bytes) -> tuple[list[dict], int]:
    """The delay stub, the case, the lid and the glass (three chained draw callbacks) and the lid's step table."""
    out = []
    stub_at = alloc.take(160)
    stub = delay_stub(stub_at, 0x54E8, SPONGE_DELAY)
    table = lid_table()
    table_at = alloc.take(len(table), 4)
    meshes = {k: bytes.fromhex(f()["hex"]) for k, f in (("case", case_mesh), ("lid", lid_mesh), ("glass", glass_mesh))}
    at = {k: alloc.take(len(v)) for k, v in meshes.items()}
    lift = -CASE_H - 40                           # the case sits on her palm
    case = draw_callback(stub_at, at["case"], 28, None, offset_y=lift)
    case_at = alloc.take(len(case))
    lid = draw_callback(case_at, at["lid"], 28, None, flags=0x20, offset_y=lift, offset_z=-CASE_D // 2,
                        anim=(table_at, len(table) // 4))
    lid_at = alloc.take(len(lid))
    glass = draw_callback(lid_at, at["glass"], 32, None, flags=0x20, after=GLASS_FROM - 1, until=GLASS_TO)
    glass_at = alloc.take(len(glass))
    for a, raw, about in ((stub_at, stub, "The Sponge: FF7's Waterkick master held back for the inspection"),
                          (table_at, table, "The Sponge: the lid opens, then snaps shut"),
                          (at["case"], meshes["case"], "The Sponge: velvet case"),
                          (at["lid"], meshes["lid"], "The Sponge: its lid"),
                          (at["glass"], meshes["glass"], "The Sponge: magnifying glass"),
                          (case_at, case, "The Sponge: draw the case in her left hand"),
                          (lid_at, lid, "The Sponge: draw the lid on its hinge"),
                          (glass_at, glass, "The Sponge: draw the glass in her right hand")):
        out.append({"at": hex(a), "old": _old(blob, a, len(raw)), "new": raw.hex(), "about": about})
    return out, glass_at


def the_sponge(rig):
    """The Sponge (2-1, Waterkick: entry 2, 76f): ice-cold clinical deadpan case & magnifying-glass inspection
    (0..40) -> horrified disgust shudder (41..47) -> eerie deadpan pause -> ABRUPT BRUTAL SLAM-SHUT VERDICT
    on SPONGE_HIT=54 (deadpan_whip + punch_impact_pulse) -> violent disgusted recoil_knockback & full-body
    revulsion shudder (54..65) -> haughty cold-shoulder clutch (65..75), zero skate & zero locks."""
    import math
    import numpy as np
    import snap_disney as D
    import snap_kit as K
    import elaine_snaps as E

    stance = rig.pose()
    face = E.face_dir(rig)
    n = SPONGE_STEPS
    home = stance.root.copy()
    l0 = stance.tip(E.L_SHIN).copy()
    r0 = stance.tip(E.R_SHIN).copy()
    l0[1] = r0[1] = stance.tip(E.L_SHIN)[1]
    mid0 = 0.5 * (l0 + r0)

    r_track = [
        (-1.0, -1.0, r0),
        (48.0, 52.0, r0 + E.FWD * 135.0),                           # forward lunge step into the brutal snap
        (57.0, 62.0, r0 + E.LEFT * 18.0),                           # step cleanly back into cold-shoulder stance
    ]
    l_track = [(-1.0, -1.0, l0)]

    raw: list[K.Pose] = []
    for f in range(n):
        p = stance.copy()
        l_ank, l_lift = D.step_sequence(l_track, f, lift=55.0)
        r_ank, r_lift = D.step_sequence(r_track, f, lift=58.0)
        foot_mid = 0.5 * (l_ank + r_ank)
        foot_delta = foot_mid - mid0
        foot_delta[1] = 0.0

        # Beat envelopes (preserving exact prop clocks: OPEN 9..14, GLASS 20..44, SNAP 53..54, SPONGE_HIT 54)
        k_up = D.ramp(f, 0.0, 9.0, D.ease_out)
        w_admire = D.window(f, 5.0, 20.0, 4.0, 3.0)
        w_glass = D.window(f, float(GLASS_FROM) - 2.0, float(GLASS_TO) + 1.0, 4.5, 5.0)
        w_lean = D.window(f, float(GLASS_FROM) + 1.0, float(GLASS_TO) - 3.0, 4.5, 4.0)
        w_recoil = D.window(f, 40.0, 48.5, 3.0, 2.5)               # horrified disgust shudder!
        w_coil = D.window(f, 47.0, 51.5, 2.0, 1.5)                 # cold deadpan aim before verdict

        # ABRUPT BRUTAL SLAM-SHUT VERDICT right on SPONGE_HIT = 54!
        verdict_whip = D.deadpan_whip(f, 50.5, float(SPONGE_HIT) - 0.5, float(SPONGE_HIT) + 4.0,
                                      hold_amp=0.04, over=1.34, end=1.0)
        verdict_imp = D.punch_impact_pulse(f, float(SPONGE_HIT), antic_frames=3.0, snap_frames=2.0,
                                           settle_frames=6.0, antic=-0.36, over=1.32)
        verdict_env = D.window(f, 48.0, float(SPONGE_HIT) + 5.0, 2.0, 2.5)
        thrust = max(0.0, 0.55 * verdict_whip + 0.50 * max(0.0, verdict_imp)) * verdict_env
        antic_c = min(0.0, verdict_imp) * verdict_env

        # Disgusted knockback & post-verdict revulsion shudder!
        kb_dt = f - float(SPONGE_HIT)
        kb_k = 0.0
        if 0.0 < kb_dt < 10.0:
            u = kb_dt / 10.0
            kb_k = (min(1.0, kb_dt / 2.0) ** 0.7) * (1.0 - D.smoothstep(max(0.0, (u - 0.22) / 0.78)))
        w_shudder = D.window(f, float(SPONGE_HIT) + 3.0, float(SPONGE_HIT) + 11.5, 2.0, 3.0)
        k_hug = D.ramp(f, float(SPONGE_HIT) + 3.5, float(SPONGE_HIT) + 9.5)

        scan_u = min(1.0, max(0.0, (f - 25.0) / 14.5))
        scan = math.sin(scan_u * math.tau) if 25.0 <= f < 39.5 else 0.0
        scan_v = math.sin(scan_u * math.pi) if 25.0 <= f < 39.5 else 0.0

        wt_fwd = (8.0 * w_admire
                  + 52.0 * w_lean                                   # surgical clinical detective lean-in
                  - 48.0 * w_recoil                                 # horrified recoil!
                  + 64.0 * thrust                                   # brutal forward slam-shut lunge!
                  - 58.0 * kb_k)                                    # disgusted recoil blast back!
        wt_left = (16.0 * w_admire
                   + 20.0 * scan * w_lean
                   + 28.0 * w_recoil
                   + 28.0 * k_hug)
        hip_drop = (12.0 * w_admire
                    + 34.0 * w_lean
                    + 12.0 * w_recoil
                    + 34.0 * w_coil - 22.0 * antic_c
                    + 60.0 * thrust                                 # brutal guillotine verdict squash!
                    + 22.0 * kb_k
                    + 12.0 * k_hug)
        p.root = home + foot_delta + E.FWD * wt_fwd + E.LEFT * wt_left + K.DOWN * hip_drop
        D.moving_hold(p, f, E.FWD, E.LEFT, amp=1.0, period=17.0, spine_deg=4.2, sway_deg=3.8,
                      head_deg=2.5, hip_drop=5.5, sway_shift=8.5, head=False, root_shift=True)

        admire_sway = math.sin(f * math.tau / 11.0) * w_admire
        hug_sway = math.sin((f - float(SPONGE_HIT)) * math.tau / 14.0) * k_hug
        p.turn(E.PELVIS, E.FWD, -6.0 * w_admire + 3.0 * admire_sway - 7.0 * scan * w_lean - 10.0 * w_recoil
               - (10.0 + 4.0 * hug_sway) * k_hug)
        p.turn(E.PELVIS, K.UP, 8.0 * scan * w_lean + (22.0 + 5.0 * hug_sway) * k_hug)

        E.ground_feet(p, l_ank, l_lift, r_ank, r_lift, stance, max_frac=0.96)

        pitch_up = (6.0 * w_admire + 3.0 * admire_sway
                    + 18.0 * w_lean                                 # icy clinical lean-in
                    - 16.0 * w_recoil                               # horrified recoil back
                    - 10.0 * w_coil + 14.0 * antic_c
                    + 26.0 * thrust                                 # brutal slam-shut drive!
                    - (10.0 + 3.5 * hug_sway) * k_hug)
        roll_up = (5.0 * w_admire + 4.0 * admire_sway
                   - 8.0 * scan * w_lean
                   + 11.0 * w_recoil
                   + (9.0 + 4.0 * hug_sway) * k_hug)
        yaw_up = (4.0 * admire_sway
                  - 15.0 * scan * w_lean
                  + 12.0 * w_recoil
                  - 16.0 * thrust
                  + (30.0 + 5.0 * hug_sway) * k_hug)
        E.turn_upper(p, E.LEFT, pitch_up)
        E.turn_upper(p, E.FWD, roll_up)
        E.turn_upper(p, K.UP, yaw_up)
        E.shrug(p, left_deg=12.0 * w_coil + (6.0 + 3.5 * hug_sway) * k_hug,
                right_deg=10.0 * w_glass + 14.0 * w_coil + (6.0 + 3.5 * hug_sway) * k_hug)

        head_j = p.joint(E.HEAD)
        l_sh, r_sh = p.joint(E.L_UPPER), p.joint(E.R_UPPER)
        foe = head_j + E.ax(p, 900, 0, -140)

        # Left hand holds velvet case (bone 28)
        start_l = l_sh + E.ax(p, 75, 42, -162)
        held_l = l_sh + E.ax(p, 158 + 12 * admire_sway, 18 + 16 * admire_sway, -62 + 12 * admire_sway)
        tuck_l = l_sh + E.ax(p, 128, 36, -92)
        coil_l = l_sh + E.ax(p, 84, 52, -62)
        out_l = l_sh + E.ax(p, 208, 8, -28)
        hug_l = l_sh + E.ax(p, 108, -22, -78 + 12 * hug_sway)

        case_p = D.arc_lerp(start_l, held_l, k_up, E.ax(p, 20, 32, 15))
        case_p = case_p * (1.0 - w_lean) + tuck_l * w_lean
        case_p = case_p * (1.0 - w_coil) + coil_l * w_coil
        if thrust > 1e-4:
            case_p = D.arc_lerp(case_p, out_l, min(1.0, thrust), E.ax(p, 28, 25, 16))
        case_p = D.arc_lerp(case_p, hug_l, k_hug, E.ax(p, 15, 28, -12))
        E.safe_l(p, case_p, pole=E.ax(p, -0.2, 1.0, -0.85), ref_pose=stance, max_frac=0.91)

        # Right hand: clinical glass scan (20..44) -> disgusted hip -> HIGH GUILLOTINE SLAP-SHUT -> clutch!
        rest_r = r_sh + E.ax(p, 65 + 14 * admire_sway, -55, -142 + 12 * admire_sway)
        hip_r = p.root + E.ax(p, 18, -124, -46)
        eye_r = head_j + E.ax(p, 165, -22 + 78 * scan, 8 + 26 * scan_v)
        guillotine_hi = r_sh + E.ax(p, 85, -35, 175)
        slap_r = out_l + E.ax(p, -10, -44, 18 - 30 * min(1.0, thrust))
        hug_r = r_sh + E.ax(p, 108, 22, -72 + 12 * hug_sway)

        if f < GLASS_TO + 1:
            r_pos = D.arc_lerp(rest_r, eye_r, w_glass, E.ax(p, 55, -62, 30))
            r_pole = E.ax(p, -0.15, -1.0, -0.8)
        elif f < SPONGE_HIT - 5:
            u = D.ramp(f, float(GLASS_TO) - 2.0, float(GLASS_TO) + 3.0)
            r_pos = D.arc_lerp(rest_r, hip_r, u * w_recoil, E.ax(p, 15, -40, -15))
            r_pole = E.ax(p, -0.4, -1.0, -0.5)
        elif f < SPONGE_HIT + 3:
            if f < SPONGE_HIT - 2.5:
                u = D.ramp(f, float(SPONGE_HIT) - 5.0, float(SPONGE_HIT) - 2.5)
                r_pos = D.arc_lerp(hip_r, guillotine_hi, u, E.ax(p, 30, -55, 45))
            else:
                r_pos = D.arc_lerp(guillotine_hi, slap_r, min(1.0, thrust), E.ax(p, 55, -40, 25))
            r_pole = E.ax(p, -0.1, -1.0, -0.7)
        else:
            r_pos = D.arc_lerp(slap_r, hug_r, k_hug, E.ax(p, 15, -38, -15))
            r_pole = E.ax(p, -0.25, -1.0, -0.85)
        E.safe_r(p, r_pos, pole=r_pole, ref_pose=stance, max_frac=0.91)

        # Horrified disgust shudder (41..47) + brutal post-snap recoil_knockback + revulsion shudder!
        if w_recoil > 0.15:
            D.rage_tremor(p, f, E.FWD, E.LEFT, amp=0.65 * w_recoil, torso_deg=7.5, arm_deg=8.0, head_deg=2.2, seed=31)
        if kb_k > 1e-4:
            E.elaine_knockback(p, f, float(SPONGE_HIT), 10.0, back_deg=22.0, twist_deg=15.0, arm_flail=20.0)
        if w_shudder > 0.1:
            D.rage_tremor(p, f, E.FWD, E.LEFT, amp=0.72 * w_shudder, torso_deg=8.0, arm_deg=7.5, head_deg=2.2, seed=37)

        if f < GLASS_FROM:
            E.look_at(p, face, case_p, 0.72 * k_up)
        elif w_lean > 0.2:
            E.look_at(p, face, foe + E.ax(p, 0, 175 * scan, 0), 0.80 * w_lean)
            p.turn(E.HEAD, E.FWD, -10.0 * scan * w_lean)
        if w_recoil > 0.01:
            shake = math.sin((f - 40.5) * math.pi / 2.4)
            p.turn(E.HEAD, E.FWD, 15.0 * w_recoil)
            p.turn(E.HEAD, K.UP, 24.0 * shake * w_recoil)
        if k_hug > 0.01:
            p.turn(E.HEAD, E.LEFT, -10.0 * k_hug)
            p.turn(E.HEAD, E.FWD, -8.0 * k_hug)
            p.turn(E.HEAD, K.UP, -12.0 * k_hug)
        raw.append(p)

    over = D.apply_overlap(
        raw,
        {E.TRUNK: 0.35, E.L_COLLAR: 0.5, E.R_COLLAR: 0.5, E.HEAD: 1.2, E.L_FORE: 0.75, E.L_HAND: 1.25, E.R_FORE: 0.8},
        spring=0.07, fade_ends=2.0,
    )
    guarded = D.guard_poses(over, head_bones=[(E.HEAD, 46.0, 7.5)], limb_speed=30.0, ref_pose=stance)
    E.uncrimp_limbs(guarded, include_legs=False)
    return D.clip_from_poses(guarded, weapon=lambda p, f: K.pointing([0, 0, 1], [0, 24000, 0]), about="the-sponge")


# -- Jujyfruits: the last candy ---------------------------------------------------------------------------------

JUJU_AT = 44                      # the master's step where the snack hold starts (elaine_snaps.AT)
JUJU_HOLD = 60                    # its length (elaine_snaps.HOLD)
JUJU_STEPS = 60 + JUJU_HOLD       # Meteor Strike's master end, with the hold
SHAKE = (10, 26)                  # hold steps: she shakes the carton
TIP = (26, 36)                    # the carton upturned over her mouth
DROP = (30, 35)                   # the one candy falls out of it into her mouth
CANDY_FALL = (200, 290)           # the candy's drop below her hand (the carton's mouth to hers)


def carton_table() -> bytes:
    """Per master step from JUJU_AT: the carton shakes (z wiggle), is upturned over her mouth (x half turn) and comes back."""
    import math
    out = bytearray()
    for s in range(JUJU_AT, JUJU_AT + JUJU_HOLD + 1):
        h = s - JUJU_AT
        rx = rz = 0
        if SHAKE[0] <= h < SHAKE[1]:
            rz = int(round(16 * math.sin((h - SHAKE[0]) * math.pi / 2)))
        if TIP[0] <= h < TIP[1]:
            k = min(1.0, (h - TIP[0]) / 3, (TIP[1] - h) / 2)
            rx = -int(round(127 * k))
        out += struct.pack("<bbh", rx, rz, 0)
    return bytes(out)


def candy_table() -> bytes:
    """Per master step from JUJU_AT: the candy's fall from the upturned carton into her mouth (lift, down positive)."""
    out = bytearray()
    for s in range(JUJU_AT, JUJU_AT + JUJU_HOLD + 1):
        h = s - JUJU_AT
        k = min(1.0, max(0.0, (h - DROP[0]) / (DROP[1] - DROP[0] - 1)))
        out += struct.pack("<bbh", 0, 0, int(CANDY_FALL[0] + (CANDY_FALL[1] - CANDY_FALL[0]) * k * k))
    return bytes(out)


def candy_mesh() -> dict:
    """One Jujyfruit, much bigger than life so it reads: a red gummy with a domed top."""
    import cameo_kit as C
    import snap_kit as K
    red, top = (222, 30, 40), (250, 90, 96)
    body = C.tube([(0, 60, 0), (0, -15, 0)], [90, 90], red, sides=6, caps=False, lit=(.5, .3))
    dome = C.tube([(0, -15, 0), (0, -70, 0)], [90, 30], [red, top], sides=6, caps=True, lit=(.5, .3))
    return K.mesh_json(C.Soup.join([body, dome]), note="Jujyfruits: the last one (T393)")


def juju_tail(alloc: Alloc, draw_callback, blob: bytes, carton: dict) -> tuple[list[dict], int]:
    """The carton (now on a step table: shaken, upturned) and the falling candy, chained on Meteor Strike's
    master; returns the patches and the outer callback (the dispatcher's thread)."""
    out = []
    mesh = bytes.fromhex(carton["hex"])
    candy = bytes.fromhex(candy_mesh()["hex"])
    ct, kt = carton_table(), candy_table()
    at = {k: alloc.take(len(v), 16 if k.endswith("mesh") else 4)
          for k, v in (("carton mesh", mesh), ("candy mesh", candy), ("carton table", ct), ("candy table", kt))}
    box = draw_callback(0x96B4, at["carton mesh"], 28, None, flags=0x20, anim=(at["carton table"], len(ct) // 4, JUJU_AT))
    box_at = alloc.take(len(box))
    sweet = draw_callback(box_at, at["candy mesh"], 28, None, flags=0x20, after=JUJU_AT + DROP[0] - 1,
                          until=JUJU_AT + DROP[1] - 1, anim=(at["candy table"], len(kt) // 4, JUJU_AT))
    sweet_at = alloc.take(len(sweet))
    for a, raw, about in ((at["carton mesh"], mesh, "Jujyfruits: the candy carton"),
                          (at["candy mesh"], candy, "Jujyfruits: the last candy"),
                          (at["carton table"], ct, "Jujyfruits: the carton shaken, then upturned"),
                          (at["candy table"], kt, "Jujyfruits: the candy falls into her mouth"),
                          (box_at, box, "Jujyfruits: draw the carton in her left hand"),
                          (sweet_at, sweet, "Jujyfruits: draw the last candy")):
        out.append({"at": hex(a), "old": _old(blob, a, len(raw)), "new": raw.hex(), "about": about})
    return out, sweet_at


# -- Little Kicks: the foe cringes at the dance ---------------------------------------------------------------------

KICKS_DELAY = 20                  # Beat Rush's master starts 20 steps late: the dance plays before its three hits
KICKS_LEAN = 0x1C0                # how far the foe leans away (its x turn, 4096 a turn)


def cringe_table() -> bytes:
    """Per raw step 0..KICKS_DELAY: the foe's lean (int16, added to its saved x turn): it recoils as the dance
    starts, holds there shuddering, and straightens just before the first hit."""
    out = bytearray()
    for s in range(KICKS_DELAY + 1):
        k = min(1.0, max(0.0, (s - 2) / 4), max(0.0, (KICKS_DELAY - s) / 3))
        shudder = (24 if s % 2 else -24) if 6 <= s < KICKS_DELAY - 3 else 0
        out += struct.pack("<h", int(KICKS_LEAN * k) + shudder)
    return bytes(out)


def cringe_code(stub_at: int, table_at: int, save_at: int) -> bytes:
    """The thread function: runs the delay stub (FF7's Beat Rush late), then on raw step 1 saves the foe's x turn
    (+0x1A44 of its record, index at the thread's +0x14), leans it by the table on steps 2..KICKS_DELAY-1 and puts
    the saved turn back on step KICKS_DELAY, before FF7's first frame."""
    from elaine_shove import Asm, V0, V1, A0, T0, T1, T2, T3, AT, ZERO, SP
    RA = 31
    a = Asm(BASE)
    a.addiu(SP, SP, -24)
    a.emit((43 << 26) | (SP << 21) | (RA << 16) | 16)              # sw ra, 16(sp)
    a.jal(BASE + stub_at)
    a.lui(V0, 0x8015)
    a.lh(V0, 0x169C, V0)
    a.emit((V0 << 16) | (V0 << 11) | (5 << 6))                     # sll v0, v0, 5
    a.lui(V1, 0x8016)
    a.addiu(V1, V1, 0x2978)
    a.addu(V1, V1, V0)
    a.lh(T0, 2, V1)                                                # the step (after the stub's count)
    a.lh(A0, 0x14, V1)                                             # the foe
    a.ori(T1, ZERO, 0xB9C)
    a.mul(T1, A0, T1)
    a.lui(AT, 0x8015)
    a.addu(T1, T1, AT)                                             # + 0x1A44: its x turn
    a.lui(T2, (BASE + save_at + 0x8000) >> 16)
    a.addiu(T2, T2, (BASE + save_at) & 0xFFFF)                     # the saved turn
    a.slti(AT, T0, KICKS_DELAY + 1)
    a.beq(AT, ZERO, "out")
    a.ori(AT, ZERO, 1)
    a.bne(T0, AT, "lean")
    a.lh(T3, 0x1A44, T1)                                           # step 1: save it
    a.sh(T3, 0, T2)
    a.beq(ZERO, ZERO, "out")
    a.label("lean")
    a.ori(AT, ZERO, KICKS_DELAY)
    a.lh(T3, 0, T2)                                                # (the saved turn)
    a.beq(T0, AT, "put")
    a.emit((T0 << 16) | (T0 << 11) | (1 << 6))                     # sll t0, t0, 1
    a.lui(AT, (BASE + table_at + 0x8000) >> 16)
    a.addu(AT, AT, T0)
    a.lh(V0, (BASE + table_at) & 0xFFFF, AT)
    a.addu(T3, T3, V0)
    a.label("put")
    a.sh(T3, 0x1A44, T1)
    a.label("out")
    a.emit((35 << 26) | (SP << 21) | (RA << 16) | 16)              # lw ra, 16(sp)
    a.emit(0)
    a.emit((RA << 21) | 8)                                         # jr ra
    a.addiu(SP, SP, 24)
    return a.code()


def kicks_tail(alloc: Alloc, blob: bytes) -> tuple[list[dict], int]:
    stub = delay_stub(0, 0x3B84, KICKS_DELAY)
    stub_at = alloc.take(len(stub))
    table = cringe_table()
    table_at = alloc.take(len(table), 4)
    save_at = alloc.take(4, 4)
    code = cringe_code(stub_at, table_at, save_at)
    code_at = alloc.take(len(code))
    out = [{"at": hex(a), "old": _old(blob, a, len(raw)), "new": raw.hex(), "about": about}
           for a, raw, about in ((stub_at, stub, "Little Kicks: FF7's Beat Rush master held back for the dance"),
                                 (table_at, table, "Little Kicks: the foe's cringe, a step at a time"),
                                 (code_at, code, "Little Kicks: the foe leans away from the dance, then straightens"))]
    return out, code_at


# -- motion guard (Mikola, 2026-11-18: "make sure they are smooth and consistent with the movement") ----------------

def motion_guard(active, speed: float = 24.0, root_speed: float = 70.0, skip=()):
    """A clip `extra`: on frames where `active(f)` is true, no bone turns more than `speed` degrees from its last
    frame and the root moves at most `root_speed` units (an IK elbow flip or a key switch becomes a quick turn, not
    a pop); other frames (FF7's own fast blows) pass and only update the memory. Bones in `skip` are left alone."""
    import math
    import numpy as np
    import snap_kit as K
    prev = {"local": None, "root": None}

    def apply(p, f):
        if prev["local"] is not None and active(f):
            for b in range(len(p.local)):
                if b in skip:
                    continue
                a, w = prev["local"][b], p.local[b]
                step = math.degrees(math.acos(np.clip((np.trace(a.T @ w) - 1) / 2, -1, 1)))
                if step > speed:
                    p.local[b] = K.slerp(a, w, speed / step)
            d = p.root - prev["root"]
            n = float(np.linalg.norm(d))
            if n > root_speed:
                p.root = prev["root"] + d * (root_speed / n)
        prev["local"] = [r.copy() for r in p.local]
        prev["root"] = p.root.copy()
        return p
    return apply


def chain(*extras):
    """Several clip extras in order (each may return None)."""
    def apply(p, f):
        for x in extras:
            p = x(p, f) or p
        return p
    return apply
