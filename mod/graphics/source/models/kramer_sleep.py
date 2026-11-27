"""Kramer's Da Vinci sleep experiment: an alarm he cannot silence.

A continuous 164-frame performance replaces SEIJA's randomized flailing and
teleports. Held clock/pillow geometry and the rendering callbacks fit inside
its rebuilt animation tail. The retired spotlight callback holds the scene
controller; native target selection, fifteen damage jobs and retirement stay.
"""

import json
import math
import struct
import numpy as np
import cameo_kit as C
import snap_disney as D
import snap_kit as K
import kramer_snaps as R
import elaine_props as P

BASE = P.BASE
HITS = tuple(range(30, 115, 6))


def performance(kr):
    """Da Vinci's Sleep (164 frames, SEIJA): grounded high-knee drowsy zombie sleepwalk (zero skate!) ->
    15 escalating alarm-clock smashes with real wind-up, heavy flopping slam & hip squash recoil ->
    blissful smothering of clock under pillow (124..129) -> HUGE spring-loaded cartoon startle leap & double-take
    when clock pops onto his head & rings at 130 -> sleepy shuffle home."""
    F = R.yawed(kr.front0, -15)
    L = R.left_of(F)
    l_base = np.array([0.0, -float(R.ANKLE_H), 0.0]) + L * 102.0
    r_base = np.array([0.0, -float(R.ANKLE_H), 0.0]) - L * 102.0

    def walk_feet(f):
        """Grounded drowsy tiptoe-march during approach (0..18) and shuffle home (140..158):
        the stance foot stays 100% locked while the swinging foot lifts cleanly off the floor (y < -80),
        paired with generous side-to-side hip weight shift so zero toe skate ever occurs."""
        w_in = 1.0 - D.ramp(f, 15.0, 18.0)
        w_out = D.ramp(f, 140.0, 143.0) * (1.0 - D.ramp(f, 156.0, 159.0))
        w = w_in + w_out
        if w <= 1e-4:
            return {"L": (l_base, 0.0), "R": (r_base, 0.0)}, 0.0, 0.0
        # 8-frame cartoon march cycle: foot lifts high FIRST before swinging forward so toes never drag near -25!
        ph = (f / 8.0) * math.tau
        sl = max(0.0, math.sin(ph))
        sr = max(0.0, -math.sin(ph))
        l_lift = (sl ** 0.42) * w if sl > 0.0 else 0.0
        r_lift = (sr ** 0.42) * w if sr > 0.0 else 0.0
        l_fwd = D.smoothstep((sl - 0.35) / 0.65) * 80.0 * w if sl > 0.35 else 0.0
        r_fwd = D.smoothstep((sr - 0.35) / 0.65) * 80.0 * w if sr > 0.35 else 0.0
        l_ank = l_base + F * l_fwd + R.UPV * (115.0 * l_lift)
        r_ank = r_base + F * r_fwd + R.UPV * (115.0 * r_lift)
        sway = -34.0 * math.sin(ph) * w
        bob = 18.0 * abs(math.sin(ph)) * w
        return {"L": (l_ank, l_lift), "R": (r_ank, r_lift)}, sway, bob

    def pose(f):
        feet, walk_sway, walk_bob = walk_feet(f)
        # Sleepy alarm flinch on cue at f=18 (first ring!)
        wake_twitch = D.antic_pulse(f, 17.0, 18.0, 20.5, 25.0, antic=-0.12, over=1.0)
        # Escalating frustration across the 15 smashes (HITS = 30, 36, ..., 114)
        frust = D.ramp(f, 30.0, 108.0)
        smash_env = 0.0
        hit_idx = 0
        for idx, h in enumerate(HITS):
            # Asymmetric Disney timing: groggy wind-up (h-3.6..h-1.6), fast flopping smash (h), rubbery cushion (h+2.4)
            v = D.antic_pulse(f, h - 3.6, h - 1.6, h, h + 2.4, antic=-0.42, over=1.10)
            if abs(v) > abs(smash_env):
                smash_env = v
                hit_idx = idx
        hit_down = max(0.0, smash_env)
        hit_up = max(0.0, -smash_env) / 0.42
        smash_active = D.window(f, 25.0, 117.0, fade_in=3.0, fade_out=3.0)

        # Smothering the clock under the pillow (116..129; clock hidden 124..129)
        smother = D.ramp(f, 115.5, 123.0, D.ease_in_out) * (1.0 - D.ramp(f, 128.8, 130.5, D.ease_out))
        bliss_sigh = D.breath_wave(f - 123.0, period=12.0) * D.window(f, 122.0, 129.5, fade_in=2.0, fade_out=1.5)

        # FRAME-130 HUGE CARTOON STARTLE JUMP & DOUBLE-TAKE (clock pops onto head & rings at 130, laugh at 136!)
        jump_w = D.window(f, 129.5, 133.5, fade_in=1.2, fade_out=1.5)
        startle_up = D.antic_pulse(f, 129.0, 129.6, 131.5, 135.0, antic=-0.10, over=1.25)
        land_sq = D.spring_rebound(f - 133.0, freq=0.85, decay=0.28, duration=7.5)
        daze = D.window(f, 132.5, 141.5, fade_in=2.0, fade_out=3.0)
        # Lift BOTH feet cleanly off the floor during the spring-loaded cartoon jump at 130..132!
        if jump_w > 0.02:
            lift_h = 115.0 * jump_w
            feet = {
                "L": (l_base + R.UPV * lift_h + L * (18.0 * jump_w), jump_w),
                "R": (r_base + R.UPV * lift_h - L * (18.0 * jump_w), jump_w),
            }

        # Expressive vertical squash-and-stretch (hip_span ~155!) & comedic sway
        smash_drop = (46.0 + 40.0 * frust) * hit_down
        smash_stretch = (16.0 + 14.0 * frust) * hit_up
        h = (
            498.0
            + walk_bob
            - 22.0 * max(0.0, wake_twitch)
            + smash_stretch
            - smash_drop
            - 52.0 * smother
            + 10.0 * bliss_sigh
            + 82.0 * max(0.0, startle_up)
            - 64.0 * max(0.0, land_sq)
            + 10.0 * D.breath_wave(f, period=26.0) * (1.0 - smash_active)
        )
        alt = 1.0 if hit_idx % 2 == 0 else -1.0
        sway = walk_sway + (18.0 + 16.0 * frust) * alt * hit_down + 28.0 * math.sin((f - 133.0) * 1.1) * daze
        fwd = (22.0 + 18.0 * frust) * hit_down - 18.0 * hit_up - 22.0 * max(0.0, startle_up)
        bow = (
            15.0
            - 10.0 * max(0.0, wake_twitch)
            - (8.0 + 6.0 * frust) * hit_up
            + (22.0 + 15.0 * frust) * hit_down
            + 18.0 * smother
            - 32.0 * max(0.0, startle_up)
            + 16.0 * max(0.0, land_sq)
        )
        side = (
            8.0
            + 7.0 * alt * hit_down * frust
            + 5.0 * smother
            + 12.0 * math.sin((f - 132.0) * 1.25) * daze
        )
        twist = (
            -12.0 * hit_up * (0.6 + 0.4 * frust)
            + 14.0 * hit_down * (0.7 + 0.5 * frust)
            + 18.0 * math.sin((f - 132.0) * 1.3) * daze
        )
        p = kr.stand(F, height=h, at=(L[0] * sway + F[0] * fwd, L[2] * sway + F[2] * fwd),
                     bow=bow, side=side, twist=twist, feet=feet, splay=12.0)
        D.moving_hold(p, f, F, L, amp=0.5 * (1.0 - smash_active), period=28.0, head=False)

        # Left hand (holding the big octagonal pillow — stays aligned with his cheek/chest!):
        # Cradled lovingly at cheek -> pulled across chest to smother clock (116..129) ->
        # FLUNG WIDE in startle panic (130..135) -> clutched back sleepily for walk home!
        cheek_pillow = kr.face(p) + F * 68.0 + L * 88.0 + R.DOWNV * 112.0 + R.UPV * (18.0 * hit_up - 16.0 * hit_down)
        smother_pillow = kr.chest(p) + F * 118.0 + L * 36.0 + R.DOWNV * 30.0
        panic_pillow = p.joint(R.L_UPPER) + L * (kr.arm * 0.78) + F * 75.0 + R.UPV * 95.0
        l_w = D.arc_lerp(cheek_pillow, smother_pillow, smother, L * 35.0 + F * 30.0)
        l_w = D.arc_lerp(l_w, panic_pillow, min(1.0, max(0.0, startle_up) + 0.55 * daze), L * 55.0 + R.UPV * 55.0)
        kr.hand(p, 1, l_w, R.K.unit(F + L * (0.4 * max(0.0, startle_up))), pole=R.DOWNV + L * 0.9, max_frac=0.95)

        # Right hand (holding the red alarm clock for frames 0..123, hidden 124..129, free on 130..163!):
        sh_r = p.joint(R.R_UPPER)
        sleep_dangle = sh_r - L * 75.0 + F * 135.0 + R.DOWNV * (85.0 - 35.0 * max(0.0, wake_twitch))
        raised = sh_r - L * (85.0 + 25.0 * frust) + F * 115.0 + R.UPV * (95.0 + 48.0 * frust)
        strike = p.root + F * (245.0 + 25.0 * frust) - L * 115.0 + R.DOWNV * (25.0 + 30.0 * frust)
        # During smashing phase: wind up high along an outward arc, then smash heavily down onto the foe!
        smash_t = (1.0 - hit_up) * 0.35 + hit_down * 0.65
        smash_w = D.arc_lerp(raised, strike, min(1.0, max(0.0, smash_t)), -L * 65.0 + F * 45.0)
        r_w = D.arc_lerp(sleep_dangle, smash_w, smash_active, -L * 45.0 + R.UPV * 40.0)
        # Frames 116..129: tuck the clock right UNDER the pillow!
        tuck = smother_pillow - F * 35.0 + R.DOWNV * 24.0
        r_w = D.arc_lerp(r_w, tuck, smother, -L * 45.0 + R.DOWNV * 20.0)
        # Frames 130..141: clock is now ON HIS HEAD — right hand flings wide in frantic startle / "what is that?!"
        panic_r = sh_r - L * (kr.arm * 0.76) + F * 85.0 + R.UPV * 105.0
        daze_r = kr.face(p) + F * 95.0 - L * 115.0 + R.UPV * (35.0 + 35.0 * math.sin((f - 133.0) * 1.4))
        after_startle = D.ramp(f, 129.2, 130.8, D.ease_out) * (1.0 - D.ramp(f, 140.0, 144.0))
        star_target = R.lerp(daze_r, panic_r, min(1.0, max(0.0, startle_up)))
        r_w = D.arc_lerp(r_w, star_target, after_startle, -L * 55.0 + R.UPV * 50.0)
        r_pt = R.K.unit(F + R.UPV * (0.45 * after_startle) - L * (0.35 * after_startle))
        kr.hand(p, -1, r_w, r_pt, pole=-L + F * 0.35 + R.DOWNV * 0.4, max_frac=0.95)

        # Head: drowsy droop onto pillow -> jolts wide-eyed on startle -> bewildered dizzy wobble!
        kr.nod(p, 14.0 + 9.0 * smother + 6.0 * hit_down - 18.0 * max(0.0, startle_up))
        kr.tilt(p, 10.0 + 6.0 * smother - 12.0 * max(0.0, startle_up) + 12.0 * math.sin((f - 132.0) * 1.15) * daze)
        return p

    clips = {
        0: R.disney_clip(
            pose,
            164,
            overlap_scale=0.68,
            spring=0.08,
            exclude_overlap=(R.L_COLLAR, R.R_COLLAR),
            weapon=kr.stash(),
            about="Grounded drowsy sleepwalk; 15 escalating clock smashes; smother; huge cartoon startle jump",
        )
    }
    for e in range(1, 8):
        clips[e] = R.acted_clip(lambda f: pose(139), 1, weapon=kr.stash())
    return clips


def props():
    # Two-sided red clock: black hands laid far enough off the white dial to sort cleanly.
    parts = [C.tube([(0, 0, -45), (0, 0, 45)], [135, 135], (187, 28, 24), sides=10)]
    for s in (-1, 1):
        parts += [
            C.tube([(0, 0, s * 48), (0, 0, s * 54)], [112, 112], (244, 229, 180), sides=10),
            C.box((-10, -82, min(s * 66, s * 72)), (10, 12, max(s * 66, s * 72)), (22, 22, 24)),
            C.box((0, -12, min(s * 66, s * 72)), (65, 10, max(s * 66, s * 72)), (22, 22, 24)),
        ]
    for x in (-85, 85):
        parts += [
            C.tube([(x, -122, 0), (x, -166, 0)], [65, 38], (213, 42, 26), sides=6),
            C.box((x - 15, 110, -25), (x + 15, 165, 25), (70, 60, 49)),
        ]
    clock = bytes.fromhex(K.mesh_json(C.Soup.join(parts))["hex"])
    # Soft octagonal pillow, with pinched corners and a raised centre.
    verts = [(-175, -85), (175, -85), (215, -45), (215, 45), (175, 85), (-175, 85), (-215, 45), (-215, -45)]
    tris = []
    for i, (x, y) in enumerate(verts):
        x2, y2 = verts[(i + 1) % 8]
        tris += [[(x, y, 0), (x2, y2, 0), (0, 0, 85)], [(x2, y2, 0), (x, y, 0), (0, 0, -85)]]
    pillow = bytes.fromhex(
        K.mesh_json(C.facets(tris, (237, 221, 171), centre=(0, 0, 0), lit=(0.22, 0.12)))["hex"]
    )
    return clock, pillow


def clock_draw():
    raw = P.draw_callback(
        0x28, 0x16300, bone=R.R_HAND, actor_ptr=P.BASE + 0x17400, primitive_ptr=0x801D7528, flags=0x20
    )
    w = list(struct.unpack("<" + "I" * (len(raw) // 4), raw))
    # Hide it for six steps while it is under the pillow, then pop it onto his head.
    i = w.index(0x34050013)
    choose = [
        0x3C08801C,
        0x3508741C,
        0x8D030000,
        0,
        0x2862007C,
        0x14400000,
        0,
        0x28620082,
        0x14400000,
        0,
        0x34050003,
        0x10000002,
        0,
        0x34050013,
    ]
    # low-clock branch chooses hand; 124..129 branch goes straight to epilogue.
    choose[5] |= 13 - 5 - 1
    w[i : i + 1] = choose
    hidden = i + 8
    # Head-mounted clock sits above the hair. Bone query writes stack XYZ.
    call = 0x0C000000 | ((0x800D3994 >> 2) & 0x3FFFFFF)
    j = w.index(call) + 2
    off = [
        0x3C08801C,
        0x3508741C,
        0x8D020000,
        0,
        0x28420082,
        0x14400006,
        0,
        0x87A20042,
        0,
        0x2442FF4C,
        0xA7A20042,
        0,
    ]
    w[j:j] = off
    end = len(w) - 4
    w[hidden] |= end - hidden - 1
    return struct.pack("<" + "I" * len(w), *w)


def stage():
    w = []

    def ins(op, rs=0, rt=0, imm=0):
        w.append(op << 26 | rs << 21 | rt << 16 | (imm & 65535))

    def reg(fn, rs=0, rt=0, rd=0, sh=0):
        w.append(rs << 21 | rt << 16 | rd << 11 | sh << 6 | fn)

    def addr(rt, n):
        ins(15, rt=rt, imm=n >> 16)
        ins(13, rt, rt, n & 65535)

    def call(n):
        w.extend([0x0C000000 | ((n >> 2) & 0x3FFFFFF), 0])

    def actor(rt, actor):
        ins(13, 0, 2, 0xB9C)
        reg(24, rs=actor, rt=2)
        w.extend([0, 0])
        reg(18, rd=rt)

    ins(9, 29, 29, -0x70)
    ins(43, 29, 31, 0x68)
    call(BASE + 0x638)
    addr(2, 0x8015169C)
    ins(33, 2, 3)
    w.append(0)
    reg(0, rt=3, rd=3, sh=5)
    addr(2, 0x80162978)
    reg(33, rs=2, rt=3, rd=2)
    ins(33, 2, 3, 2)
    w.append(0)
    ins(43, 29, 3, 0x60)
    addr(8, BASE + 0x1741C)
    ins(43, 8, 3)
    # The first target stays the physical scene partner; native jobs still hit the randomized list.
    addr(8, BASE + 0x17400)
    ins(35, 8, 4)
    w.append(0)
    actor(9, 4)
    addr(10, 0x80151A4C)
    reg(33, rs=10, rt=9, rd=10)
    ins(13, 0, 2, 1)
    capture = len(w)
    ins(5, 3, 2)
    w.append(0)
    for off in (0, 2, 4):
        ins(33, 10, 2, off)
        w.append(0)
        ins(41, 8, 2, 4 + off)
    addr(2, 0x801517F0)
    ins(36, 2, 4)
    w.append(0)
    actor(9, 4)
    addr(11, 0x80151A4C)
    reg(33, rs=11, rt=9, rd=11)
    addr(2, 0x801518F6)
    reg(33, rs=2, rt=9, rd=2)
    ins(33, 2, 2)
    w.append(0)
    ins(43, 8, 2, 32)
    # destination opposite the hand's forward direction
    F = R.yawed(R.Kramer().front0, -15)
    L = R.left_of(F)
    delta = -F * 420 + L * 110
    for off, d in [(0, round(delta[0])), (2, 0), (4, round(delta[2]))]:
        ins(33, 11, 2, off)
        w.append(0)
        ins(9, 2, 2, d)
        ins(41, 8, 2, 12 + off)
    ins(35, 8, 2, 32)
    w.append(0)
    ins(10, 2, 3, 800)
    small_body = len(w)
    ins(5, 3, 0)
    w.append(0)
    ins(33, 8, 3, 16)
    w.append(0)
    reg(33, rs=3, rt=2, rd=3)
    ins(41, 8, 3, 16)
    ins(33, 8, 3, 12)
    w.append(0)
    ins(9, 3, 3, 2600)
    ins(41, 8, 3, 12)
    w[small_body] |= len(w) - small_body - 1
    w[capture] |= len(w) - capture - 1
    # Linear approach, then a short shuffle back. Never random-teleport the actor.
    ins(35, 29, 3, 0x60)
    w.append(0)
    ins(10, 3, 2, 17)
    hold = len(w)
    ins(5, 2, 0)
    w.append(0)
    ins(13, 0, 3, 16)
    w[hold] |= len(w) - hold - 1
    # Return from 142 to 158, before the native retirement at 164.
    ins(35, 29, 2, 0x60)
    w.append(0)
    ins(9, 2, 2, -142)
    ins(10, 2, 4, 1)
    before = len(w)
    ins(5, 4, 0)
    w.append(0)
    ins(13, 0, 3, 16)
    reg(35, rs=3, rt=2, rd=3)
    ins(10, 3, 4, 0)
    ins(4, 4, 0, 2)
    w.append(0)
    reg(33, rd=3)
    w[before] |= len(w) - before - 1
    for off in (0, 2, 4):
        ins(33, 8, 2, 4 + off)
        ins(33, 8, 4, 12 + off)
        w.append(0)
        reg(35, rs=4, rt=2, rd=4)
        reg(24, rs=4, rt=3)
        w.extend([0, 0])
        reg(18, rd=4)
        reg(3, rt=4, rd=4, sh=4)
        reg(33, rs=2, rt=4, rd=2)
        ins(41, 10, 2, off)
    # Held two-shot based on the target, in the game's actor-scaled coordinates.
    addr(9, 0x1F800000)
    for off, val in [(0, 1750), (4, -800), (8, -1900)]:
        ins(9, 0, 2, val)
        ins(43, 9, 2, off)
    addr(8, BASE + 0x17420)
    ins(35, 8, 2)
    w.append(0)
    ins(10, 2, 2, 800)
    small_shot = len(w)
    ins(5, 2, 0)
    w.append(0)
    for off, val in [(0, 3900), (4, -2500), (8, 3968)]:
        ins(9, 0, 2, val)
        ins(43, 9, 2, off)
    w[small_shot] |= len(w) - small_shot - 1
    addr(2, 0x801517F0)
    ins(36, 2, 4)
    ins(13, 0, 5, 0)
    addr(2, 0x800F837C)
    ins(36, 2, 6)
    ins(13, 0, 7, 1)
    call(0x800BFF88)
    # Focus on a point above the same target's origin, without moving its bone.
    addr(2, 0x801517F0)
    ins(36, 2, 4)
    w.append(0)
    ins(13, 0, 5, 0)
    ins(9, 29, 6, 0x40)
    call(0x800D3994)
    addr(2, 0x800F837C)
    ins(36, 2, 8)
    w.append(0)
    reg(0, rt=8, rd=9, sh=4)
    reg(0, rt=8, rd=8, sh=1)
    reg(35, rs=9, rt=8, rd=8)
    addr(10, 0x801518A4)
    reg(33, rs=10, rt=8, rd=10)
    for src, dst, delta in [(0x40, 0, 0), (0x42, 2, -300), (0x44, 4, 0)]:
        ins(33, 29, 2, src)
        w.append(0)
        ins(9, 2, 2, delta)
        ins(41, 10, 2, dst)
    # Giant actors: frame Kramer and the near edge of the foe, keeping the props readable.
    addr(8, BASE + 0x17420)
    ins(35, 8, 2)
    w.append(0)
    ins(10, 2, 2, 800)
    normal_cam = len(w)
    ins(5, 2, 0)
    w.append(0)
    addr(8, BASE + 0x17400)
    ins(35, 8, 4)
    w.append(0)
    actor(9, 4)
    addr(11, 0x80151A4C)
    reg(33, rs=11, rt=9, rd=11)
    addr(2, 0x800F837C)
    ins(36, 2, 8)
    w.append(0)
    reg(0, rt=8, rd=9, sh=4)
    reg(0, rt=8, rd=8, sh=1)
    reg(35, rs=9, rt=8, rd=8)
    addr(10, 0x80151844)
    reg(33, rs=10, rt=8, rd=10)
    for off, cam, focus in [(0, 1700, 0), (2, -1100, -550), (4, 2500, -250)]:
        ins(33, 11, 2, off)
        w.append(0)
        ins(9, 2, 3, cam)
        ins(41, 10, 3, off)
        ins(9, 2, 2, focus)
        ins(41, 10, 2, off + 0x60)
    w[normal_cam] |= len(w) - normal_cam - 1
    # T421: several partners spread wide: one high shot over all of them (spread_camera, in the skipped cone block)
    call(BASE + SPREAD_AT)
    # Clock clicks on every swing; an obnoxious save chime returns through the pillow.
    ins(35, 29, 2, 0x60)
    w.append(0)
    ins(9, 2, 2, -28)
    ins(11, 2, 3, 85)
    no_tick = len(w)
    ins(4, 3, 0)
    w.append(0)
    ins(13, 0, 3, 6)
    reg(26, rs=2, rt=3)
    w.extend([0, 0])
    reg(16, rd=2)
    not_due = len(w)
    ins(5, 2, 0)
    w.append(0)
    ins(13, 0, 4, 0x20)
    ins(13, 0, 5, 0x40)
    ins(13, 0, 6, 734)
    call(0x800D55F4)
    w[no_tick] |= len(w) - no_tick - 1
    w[not_due] |= len(w) - not_due - 1
    for tick, sid in [(18, 359), (130, 359), (136, 732)]:
        ins(35, 29, 2, 0x60)
        w.append(0)
        ins(13, 0, 3, tick)
        skip = len(w)
        ins(5, 2, 3)
        w.append(0)
        ins(13, 0, 4, 0x20)
        ins(13, 0, 5, 0x40)
        ins(13, 0, 6, sid)
        call(0x800D55F4)
        w[skip] |= len(w) - skip - 1
    ins(35, 29, 31, 0x68)
    ins(9, 29, 29, 0x70)
    w.extend([0x03E00008, 0])
    return struct.pack("<" + "I" * len(w), *w)


# T421: Da Vinci's Sleep with several partners spread wide (battle 317: two Grunts in front, three Mono Drives behind).
# The held two-shot is built for one partner: with five foes most of the fifteen numbers popped outside it. After
# the stage has placed its shot, SPREAD_AT takes the box round every hit's target (the action's target list) and
# the spot Kramer walks to; a box wider than SPAN_X or deeper than SPAN_Z gets a high shot from the party's side
# over all of it (eye and focus written into the active camera copy, as the giant shot does). The distance scales
# with the box (s = width + depth / 2, offsets per 4,096 of s): an offline projection (H 512) of battle 317 with
# Kramer at either row keeps every foe, every number and his clock in frame above the battle menu, and the party's
# heads below the menu line. A tighter box (battles 300 and 324) keeps the T355 shots unchanged.
SPREAD_AT = 0xA18                 # in the cone/particle block 0xA14..0xCB4 the branch at 0xA10 skips (nothing else
SPREAD_END = 0xCB4                # jumps or points into it; 0xA14 stays the branch's nop delay slot)
SPAN_X, SPAN_Z = 1800, 1400       # Headliner's thresholds (jerry_headliner.SPAN_X/SPAN_Z)
SPREAD_EYE = (0, -2200, 7250)     # eye offset from the box's centre, per 4,096 of s (y absolute: the floor is 0)
SPREAD_FOCUS_Y, SPREAD_FOCUS_Z = -300, 250
SPREAD_MAX = 7000                 # s is clamped: the eye stays well inside s16
SPREAD_STEPS = (30, 118)          # T422: the wide shot from the first blow (step 30) to just after the last (114)
TARGETS, ACTOR_POS, CAM_INDEX = 0x801517F0, 0x80151A4C, 0x800F837C
CAM_EYE, CAM_FOCUS = 0x80151844, 0x801518A4


def spread_camera() -> bytes:
    from fs7 import battlecode as B

    def la(r, n):
        hi, lo = B.hi_lo(n)
        return [("lui", r, hi), ("addiu", r, r, lo)]
    # T422: the wide shot only from the first blow to the last (SPREAD_STEPS); before and after, the stage's two-shot
    # of Kramer and his partner (the wind-up with the ringing clock; the smother, the clock on his head, the laugh)
    # T422: his spot on his home's side of the partner. The stage puts it 420 to +z of the partner (world axes), the
    # party's side in a normal battle; in a back attack (the party at -z) that is behind the partner, so he swung at it
    # from behind its back. Once (idempotent): if the spot and his home are on opposite sides of the partner (the first
    # target), it is mirrored through the partner's z.
    a = la("t4", BASE + 0x17400) + [("lh", "t5", (8, "t4")), ("lh", "t3", (16, "t4"))]          # home z, spot z
    a += la("t8", TARGETS) + [("lbu", "v0", (0, "t8")), ("addiu", "v1", "zero", 0xFF), ("beq", "v0", "v1", "side"),
                              ("addiu", "v1", "zero", 0xB9C), ("mult", "v0", "v1"), ("mflo", "v0")] + la("v1", ACTOR_POS)
    a += [("addu", "v0", "v0", "v1"), ("lh", "t6", (4, "v0")), ("nop",),
          ("subu", "t7", "t6", "t5"), ("subu", "t1", "t3", "t6"), ("xor", "t7", "t7", "t1"),     # same sign: far side
          ("bltz", "t7", "side"), ("sll", "t6", "t6", 1),
          ("subu", "t3", "t6", "t3"), ("sh", "t3", (16, "t4")), "side"]
    a += [("lw", "v0", (0x60, "sp")), ("nop",), ("slti", "t7", "v0", SPREAD_STEPS[0]), ("bne", "t7", "zero", "done"),
         ("slti", "t7", "v0", SPREAD_STEPS[1]), ("beq", "t7", "zero", "done"), ("nop",)]
    a += [("addiu", "t0", "zero", 0x7FFF), ("addiu", "t1", "zero", -0x8000),     # min x, max x
         ("addiu", "t2", "zero", 0x7FFF), ("addiu", "t3", "zero", -0x8000)]     # min z, max z
    # Kramer's spot (the stage keeps it at state + 12: x, y, z)
    a += [("lh", "t5", (12, "t4")), ("lh", "t6", (16, "t4")), ("nop",)]       # t4: the state (T422, above)
    box = [("slt", "t7", "t5", "t0"), ("beq", "t7", "zero", "{p}1"), ("nop",), ("addu", "t0", "t5", "zero"), "{p}1",
           ("slt", "t7", "t1", "t5"), ("beq", "t7", "zero", "{p}2"), ("nop",), ("addu", "t1", "t5", "zero"), "{p}2",
           ("slt", "t7", "t6", "t2"), ("beq", "t7", "zero", "{p}3"), ("nop",), ("addu", "t2", "t6", "zero"), "{p}3",
           ("slt", "t7", "t3", "t6"), ("beq", "t7", "zero", "{p}4"), ("nop",), ("addu", "t3", "t6", "zero"), "{p}4"]

    def grow(p):
        return [x.format(p=p) if isinstance(x, str) else
                (x[0], x[1], x[2], x[3].format(p=p)) if x[0] == "beq" else x for x in box]
    a += grow("k")
    a += la("t8", TARGETS) + [("addiu", "t9", "zero", 15)]
    a += ["tgt", ("lbu", "v0", (0, "t8")), ("addiu", "v1", "zero", 0xFF), ("beq", "v0", "v1", "tnext"), ("nop",),
          ("addiu", "v1", "zero", 0xB9C), ("mult", "v0", "v1"), ("mflo", "v0")] + la("v1", ACTOR_POS)
    a += [("addu", "v0", "v0", "v1"), ("lh", "t5", (0, "v0")), ("lh", "t6", (4, "v0")), ("nop",)]
    a += grow("t")
    a += ["tnext", ("addiu", "t9", "t9", -1), ("bne", "t9", "zero", "tgt"), ("addiu", "t8", "t8", 1)]
    # spread? (width SPAN_X or more, or depth SPAN_Z or more)
    a += [("subu", "t4", "t1", "t0"), ("subu", "t5", "t3", "t2"), ("slti", "t7", "t4", SPAN_X),
          ("beq", "t7", "zero", "spread"), ("slti", "t7", "t5", SPAN_Z), ("bne", "t7", "zero", "done"), ("nop",)]
    a += ["spread", ("addu", "t0", "t0", "t1"), ("sra", "t0", "t0", 1),           # centre x
          ("addu", "t2", "t2", "t3"), ("sra", "t2", "t2", 1),                     # centre z
          ("sra", "t6", "t5", 1), ("addu", "t6", "t4", "t6"),                     # s = width + depth / 2
          ("slti", "t7", "t6", SPREAD_MAX), ("bne", "t7", "zero", "smax"), ("nop",), ("addiu", "t6", "zero", SPREAD_MAX),
          "smax"]
    # T422: the party's side is where Kramer came from (his saved home, state + 4): +z in a normal battle, -z in a
    # back attack (battle 315: the party at z -2,216, the foes at +1,400..+2,500), where the +z eye looked at him from
    # behind the foes, through them. t1 = 1: the z offsets are negated.
    a += la("t4", BASE + 0x17400 + 8) + [("lh", "t5", (0, "t4")), ("nop",), ("slt", "t1", "t5", "t2")]
    a += la("v0", CAM_INDEX) + [("lh", "v0", (0, "v0")), ("nop",), ("sll", "v1", "v0", 4), ("sll", "v0", "v0", 1),
                                ("subu", "v0", "v1", "v0")]                  # 14 x the active copy
    a += la("t8", CAM_EYE) + [("addu", "t8", "t8", "v0")]
    a += la("t9", CAM_FOCUS) + [("addu", "t9", "t9", "v0")]

    def scaled(dst, k):
        return [("addiu", "v1", "zero", k), ("mult", "v1", "t6"), ("mflo", dst), ("nop",), ("nop",), ("sra", dst, dst, 12)]
    ex, ey, ez = SPREAD_EYE
    a += scaled("t4", ex) + [("addu", "t4", "t4", "t0"), ("sh", "t4", (0, "t8"))]
    a += scaled("t4", ey) + [("sh", "t4", (2, "t8"))]
    flip = [("beq", "t1", "zero", "{p}"), ("nop",), ("subu", "t4", "zero", "t4"), "{p}"]
    a += scaled("t4", ez) + [x.format(p="fe") if isinstance(x, str) else x[:3] + ("fe",) if x[0] == "beq" else x for x in flip]
    a += [("addu", "t4", "t4", "t2"), ("sh", "t4", (4, "t8"))]
    a += [("sh", "t0", (0, "t9")), ("addiu", "t4", "zero", SPREAD_FOCUS_Y), ("sh", "t4", (2, "t9"))]
    a += scaled("t4", SPREAD_FOCUS_Z) + [x.format(p="ff") if isinstance(x, str) else x[:3] + ("ff",) if x[0] == "beq" else x for x in flip]
    a += [("addu", "t4", "t4", "t2"), ("sh", "t4", (4, "t9"))]
    a += ["done", ("jr", "ra"), ("nop",)]
    code = B.assemble(a, BASE + SPREAD_AT)
    assert SPREAD_AT + len(code) <= SPREAD_END, hex(SPREAD_AT + len(code))
    return code


def apply(path):
    """Replace presentation in SEIJA; retain its fifteen damage jobs and cleanup."""
    from fs7 import config
    from fs7.disc import Disc

    disc = Disc.open(config.base_bin(1))
    try:
        blob = disc.read("MAGIC/SEIJA.BIN")
    finally:
        disc.close()
    data = json.loads(path.read_text())
    clock, pillow = props()
    cb0, cb1, init, clock_at, pillow_at, caster = 0x16000, 0x161C0, 0x162D8, 0x16300, 0x17200, 0x17400
    assert clock_at + len(clock) <= pillow_at and pillow_at + len(pillow) <= caster
    raw0 = clock_draw()
    raw1 = P.draw_callback(
        cb0, pillow_at, bone=R.L_HAND, actor_ptr=P.BASE + caster, primitive_ptr=0x801D7528, flags=0x20
    )
    initraw = struct.pack(
        "<10I",
        0x27BDFFE8,
        0xAFBF0010,
        0x3C01801C,
        0xAC257400,
        0x0C06C34B,
        0,
        0x8FBF0010,
        0x27BD0018,
        0x03E00008,
        0,
    )
    assert len(raw0) <= cb1 - cb0 and len(raw1) <= init - cb1
    scratch = [
        (cb0, raw0),
        (cb1, raw1),
        (init, initraw),
        (clock_at, clock),
        (pillow_at, pillow),
        (caster, bytes(40)),
    ]
    data["scratch"] = [dict(at=hex(at), hex=raw.hex()) for at, raw in scratch]
    changes = []

    def patch(at, raw):
        changes.append(dict(at=hex(at), old=blob[at : at + len(raw)].hex(), new=raw.hex()))

    def word(at, value):
        patch(at, struct.pack("<I", value))

    word(8, 0x0C000000 | ((P.BASE + init) >> 2 & 0x3FFFFFF))
    patch(0xD3C, struct.pack("<II", 0x3C04801C, 0x248461C0))
    # Keep native target selection and damage jobs; remove random world jumps and tween.
    word(0x734, 0x10000000 | ((0x908 - 0x734 - 4) // 4))
    word(0x9A8, 0)
    # Skip decorative cone/particle/white flash; never poison shared primitive cursor.
    word(0xA10, 0x10000000 | ((0xCB4 - 0xA10 - 4) // 4))
    word(0xA14, 0)
    word(0xCC0, 0)
    word(0xDC8, 0)
    word(0xCF0, 0)
    word(0xA08, 0)
    patch(0xCD4, struct.pack("<H", 164))
    patch(0x174CC, struct.pack("<16h", *[h - 3 for h in HITS], 135))
    patch(0x174EC, struct.pack("<15h", *HITS))
    raw = stage()
    assert len(raw) <= 0x638 - 0x18C
    patch(0x18C, raw)
    patch(SPREAD_AT, spread_camera())
    patch(0xD84, struct.pack("<II", 0x3C04801B, 0x2484018C))
    data["code"] = changes
    # A held medium shot. Script only plays the authored continuous performance.
    data["camera"] = [
        dict(id=118, script=0, offset=0, old="dcdff000f4010cfe0cfe", new="f000e803a8fd3cf6ffff"),
        dict(id=118, script=1, offset=0, old="dff9000000d4fe0000", new="f9000000c0fe0000ff"),
    ]
    data.pop("intro", None)  # The complete script owns its close-up.
    data["script"] = "e8 fc 25 e0 ec 2c e5 ee"
    data["about"] = (
        "Da Vinci's Sleep: dozy alarm-clock blows; smother it with the pillow; it pops onto his head and rings again"
    )
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
