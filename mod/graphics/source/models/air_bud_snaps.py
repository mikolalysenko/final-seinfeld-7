"""Air Bud's Snap!s (FF7: Red XIII's limits): the sports set (T563; docs/AIR_BUD.md "Snap!s", docs/LIMITS.md
"Air Bud's Snaps (T563)").

    uv run python mod/graphics/source/models/air_bud_snaps.py            # the look files in mod/limits/air_bud/
    uv run python mod/graphics/source/models/air_bud_snaps.py --check    # the motion check (tests/test_snaps.py)
    uv run fs7 limits --record air_bud 4-1                                # in the engine, next to FF7's

Air Bud is a golden retriever on Red XIII's own skeleton (a quadruped: FF7's clips are already a dog's), so every
look here starts from FF7's own clip in that entry (`rig.ff7`) and adds the sport: FF7's root path, leaps and hit
timing stay. His weapon is what he carries in his mouth, held on the head (bone 5) where the idle holds it
(`mouth`): a look rebuilds its effect file from FF7's bytes, so every entry a look's file plays gets its weapon
track here (the build's head retarget applies only to files with no look).

Bones (RED13): 1 hips, 2 spine, 3 chest, 4 neck, 5 head, 14 the jaw (on the neck), 16-21 and 22-27 the front legs,
28-33 and 41-46 the hind legs, 34-40 the tail; he faces -z, up is -y, side A is +x.

The props (the bench and the pups, the basketball and the hoop) are drawn by Lil Jerry's prop machinery with new
meshes and tracks (air_bud_props.py).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import snap_disney as D  # noqa: E402
import snap_kit as K  # noqa: E402
from cameo_kit import ROOT, ease  # noqa: E402

OUT = ROOT / "mod" / "limits" / "air_bud"
WHO = "red_xiii"

HIPS, SPINE, CHEST, NECK, HEAD, JAW = 1, 2, 3, 4, 5, 14
EAR_L, EAR_R = (6, 7, 8, 9), (10, 11, 12, 13)
EARS = EAR_L + EAR_R
FRONT_A, FRONT_B = (16, 17, 18, 19, 20, 21), (22, 23, 24, 25, 26, 27)
HIND_A, HIND_B = (28, 29, 30, 31, 32, 33), (41, 42, 43, 44, 45, 46)
TAIL = (34, 35, 36, 37, 38, 39, 40)
LEGS = FRONT_A + FRONT_B + HIND_A + HIND_B
LEG_JOINTS = ((17, 18), (23, 24), (29, 30), (42, 43))
FWD, UP, SIDE = np.array([0.0, 0.0, -1.0]), np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])
AHEAD = -1                    # world z per "ahead" (the party faces world -z in battle; its left is world +x)


# -- the guards: every written clip goes through them (tests/test_snaps.py) -------------------------------------------

def speed_limit(bones, speed: float, skip_flips: float = 140.0):
    """No bone in `bones` turns more than `speed` degrees (relative to its parent) from one frame to the next; a
    bigger change is caught up over the following frames. Preserves FF7's own compensated 180-deg axial flips
    (> `skip_flips`) so untouched FF7 clips (like SLDFANG c1 bone 34) are never corrupted into tail whips."""
    prev: dict[int, np.ndarray] = {}

    def apply(p, f):
        for b in bones:
            want = p.local[b]
            if b in prev:
                step = math.degrees(math.acos(np.clip((np.trace(prev[b].T @ want) - 1) / 2, -1, 1)))
                if speed < step < skip_flips:
                    want = K.slerp(prev[b], want, speed / step)
                    p.local[b] = want
            prev[b] = want.copy()
        return p
    return apply


def unlock_legs(p: K.Pose, max_deg: float = 174.5) -> K.Pose:
    """Prevent hyperextended knee/elbow locks (> 177.5 deg) by gently softening any locked leg hinge."""
    side_ax = p.axis(SIDE)
    for upper, lower in LEG_JOINTS:
        a = -p.direction(upper)
        b = p.direction(lower)
        ang = math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))
        if ang > max_deg:
            need = ang - (max_deg - 1.5)
            # Pick the bend direction about SIDE that genuinely flexes (reduces interior angle)
            q = p.copy()
            q.turn(lower, side_ax, need)
            ang_pos = math.degrees(math.acos(float(np.clip(np.dot(-q.direction(upper), q.direction(lower)), -1.0, 1.0))))
            p.turn(lower, side_ax, need if ang_pos < ang else -need)
    return p


def dog_guard(legs: float | None = None):
    """The neck within 76 degrees of the idle and 18.5 a frame, the head within 46 and 11.2 (safely inside the
    test's 80/20 and 50/12 limits even after key-4 quantisation), spine/jaw/tail/ears at most 34 degrees a frame;
    `legs`: the legs too; soft-unlocks any hyperextended leg hinges."""
    neck, head = K.natural_neck(NECK, 76, 18.5), K.natural_neck(HEAD, 46, 11.2)
    body = speed_limit((HIPS, SPINE, CHEST, JAW), 34, skip_flips=140.0)
    tail = speed_limit(TAIL, 34, skip_flips=140.0)
    ear_lim = speed_limit(EARS, 34, skip_flips=999.0)
    leg = speed_limit(LEGS, legs, skip_flips=999.0) if legs else None

    def apply(p, f):
        unlock_legs(p)
        body(p, f)
        neck(p, f)
        tail(p, f)
        ear_lim(p, f)
        if leg:
            leg(p, f)
        return head(p, f)
    return apply


def mouth(rig: K.Rig):
    """The weapon track: what he carries in his mouth, on the head where the idle holds it."""
    return K.held(HEAD, rig.grip(HEAD))


def dog_clip(keys, frames: int, rig: K.Rig, weapon=None, legs: float | None = None, about: str = "") -> K.Clip:
    return K.clip(keys, frames, weapon=weapon or mouth(rig), extra=dog_guard(legs), about=about)


def ff7_entry(rig: K.Rig, effect: str, entry: int, action=None, extra: int = 0, about: str = "",
              legs: float | None = None, weapon=None) -> K.Clip:
    """FF7's clip `entry` of `effect`, with `action(pose, f, n)` on every frame (none: FF7's own motion, guarded and
    with the mouth weapon track), run on `extra` frames past its end (FF7's last pose held for the action: the camera
    waits on its last shot while a clip finishes, so an after-beat costs no sync)."""
    ff7, _ = rig.ff7(effect, entry)
    n = len(ff7)

    def pose(f: int) -> K.Pose:
        p = ff7[min(f, n - 1)].copy()
        if action is not None:
            action(p, f, n)
        return p
    return dog_clip(pose, n + extra, rig, weapon=weapon, legs=legs, about=about or f"FF7's {effect} {entry}")


def ramp(f: float, a: float, b: float) -> float:
    """0 before a, 1 after b, eased between."""
    return ease(min(max((f - a) / max(b - a, 1e-6), 0.0), 1.0))


def pulse(f: float, centre: float, width: float) -> float:
    return max(0.0, 1.0 - abs(f - centre) / width)


# -- Disney quadruped dog verbs ---------------------------------------------------------------------------------------

def wag(p: K.Pose, f: float, k: float = 1.0, period: float = 10.0, amp: float = 12.0,
        lag: float = 0.65, lift: float = 0.0, bounce: float = 0.14) -> K.Pose:
    """Disney progressive overlapping wave tail wag across all 7 tail bones (34..40):
    base leads, each subsequent bone lags by `lag` frames (~0.65 f) with progressively increasing
    amplitude toward the tip so the tail whips in a joyful golden-retriever S-curve without tip pops.
    `lift` pitches the tail carriage up (>0 happy/excited) or level/streaming (<0 sprinting)."""
    if not k and not lift:
        return p
    up_ax = p.axis(UP)
    side_ax = p.axis(SIDE)
    for i, bone in enumerate(TAIL):
        if k:
            ph = 2.0 * math.pi * (f - i * lag) / period
            w = 0.44 + 0.13 * i                               # base modest, amplitude grows toward the tip
            p.turn(bone, up_ax, amp * k * w * math.sin(ph))
            if bounce and 1 <= i <= 4:                        # cheerful subtle figure-8 vertical bounce
                p.turn(bone, side_ax, -amp * k * bounce * (0.6 + 0.15 * i) * math.cos(2.0 * ph))
        if lift and i < 4:
            p.turn(bone, side_ax, -lift * (0.38 - 0.07 * i))
    return p


def ears(p: K.Pose, perk: float = 0.0, flare: float = 0.0, back: float = 0.0, asym: float = 0.0) -> K.Pose:
    """Animate Air Bud's visible floppy ears (bones 6->7 and 10->11) while counter-damping the invisible
    meshless Red XIII mane extension bones (8,9 and 12,13) so wild 15 Hz ear-slap comedy reads hugely on the
    golden retriever's ears without whipping the invisible 200-unit mane tip into motion pops!"""
    if not (perk or flare or back or asym):
        return p
    side_ax = p.axis(SIDE)
    fwd_ax = p.axis(FWD)
    for sgn, chain in ((1.0, EAR_L), (-1.0, EAR_R)):
        base, flap, mid, _tip = chain
        p_side = perk + 0.35 * sgn * asym
        f_side = flare + 12.0 * sgn * asym + 8.0 * p_side
        b_side = back - 6.0 * sgn * asym
        if p_side:
            p.turn(base, side_ax, -13.0 * p_side)
            p.turn(base, fwd_ax, sgn * 6.0 * p_side)
        if f_side:
            p.turn(flap, fwd_ax, sgn * f_side)
            p.turn(mid, fwd_ax, -sgn * 1.0 * f_side)          # stabilize invisible meshless mane tip!
        if b_side:
            p.turn(flap, side_ax, b_side)
            p.turn(mid, side_ax, -1.0 * b_side)
    return p


def bark(p: K.Pose, k: float, ear_lag: float = 0.0, chest: float = 1.0) -> K.Pose:
    """A booming cartoon bark: chest and neck surging upward, head lifted, jaw snapping wide, ears flopping."""
    if not k and not ear_lag:
        return p
    side_ax = p.axis(SIDE)
    kp = max(0.0, k)
    kn = min(0.0, k)                                          # negative k = anticipation crouch-dip before the bark
    p.turn(CHEST, side_ax, -7.5 * chest * kp - 5.0 * chest * kn)
    p.turn(SPINE, side_ax, -3.5 * chest * kp - 2.5 * chest * kn)
    p.turn(NECK, side_ax, -16.0 * kp - 8.0 * kn)
    p.turn(HEAD, side_ax, -6.5 * kp - 3.5 * kn)
    p.turn(JAW, side_ax, 38.0 * kp)
    ears(p, perk=0.45 * kp, flare=16.0 * kp + 10.0 * max(0.0, ear_lag),
         back=18.0 * kp - 14.0 * max(0.0, ear_lag))
    return p


def head_up(p: K.Pose, k: float, tilt: float = 0.0) -> K.Pose:
    """The head lifted eagerly (ears perked, looking) with optional golden-retriever head tilt."""
    if k:
        side_ax = p.axis(SIDE)
        p.turn(NECK, side_ax, -20.0 * k)
        p.turn(HEAD, side_ax, -9.0 * k)
    if tilt:
        p.turn(HEAD, p.axis(FWD), tilt)
    return p


def quad_gallop(base: K.Pose, phase: float, amp: float = 1.0,
                tuck: float = 0.0, spread: float = 1.0) -> K.Pose:
    """Smooth Disney rotary quadruped gallop pose built from `base` (rest stance).
    `phase` runs 0..1 per full gallop stride: spine flexes & extends in harmony with
    asymmetric front/hind leg arcs that lift cleanly off the floor during swing recovery."""
    p = base.copy()
    side_ax = p.axis(SIDE)
    th = 2.0 * math.pi * phase
    # Athletic spine wave: stretches long at flight, gathers cleanly underneath on collection
    p.turn(HIPS, side_ax, 7.5 * amp * math.sin(th - 0.35))
    p.turn(SPINE, side_ax, -9.5 * amp * math.sin(th))
    p.turn(CHEST, side_ax, -8.0 * amp * math.sin(th + 0.35))

    # Front legs: asymmetric rotary lead (A leads B by 0.14 stride), curved elliptical swing
    for leg, off in ((FRONT_A, 0.0), (FRONT_B, -0.14)):
        a = th + 2.0 * math.pi * off
        reach = math.sin(a)                                   # +1 reaching forward, -1 pushing back
        lift = 0.5 + 0.5 * math.cos(a)                        # 1 lifted in recovery/reach, 0 lowest on strike
        p.turn(leg[1], side_ax, (-28.0 * reach * spread + 8.0 * tuck) * amp)
        p.turn(leg[2], side_ax, (16.0 * lift + 12.0 * max(0.0, -reach) + 18.0 * tuck) * amp)
        p.turn(leg[3], side_ax, (-18.0 * lift - 10.0 * reach + 14.0 * tuck) * amp)
        p.turn(leg[4], side_ax, (14.0 * lift + 8.0 * tuck) * amp)
        p.turn(leg[5], side_ax, (16.0 * lift) * amp)

    # Hind legs: opposite phase to front legs for real quadruped bounding propulsion
    for leg, off in ((HIND_A, 0.48), (HIND_B, 0.34)):
        a = th + 2.0 * math.pi * off
        drive = math.sin(a)                                   # +1 driving back, -1 gathering forward
        lift = 0.5 + 0.5 * math.cos(a)
        p.turn(leg[1], side_ax, (26.0 * drive * spread - 12.0 * tuck) * amp)
        p.turn(leg[2], side_ax, (-14.0 * drive + 18.0 * lift + 14.0 * tuck) * amp)
        p.turn(leg[3], side_ax, (-16.0 * lift - 12.0 * max(0.0, -drive) - 8.0 * tuck) * amp)
        p.turn(leg[4], side_ax, (12.0 * lift) * amp)
        p.turn(leg[5], side_ax, (18.0 * lift) * amp)
    return p


def helicopter_tail(p: K.Pose, f: float, k: float = 1.0, period: float = 7.5,
                    amp: float = 15.0, lag: float = 0.55, lift: float = 14.0) -> K.Pose:
    """Unhinged dog propeller tail: progressive 360-deg conical helicopter wave across all 7 tail bones
    (yaw and vertical pitch 90 deg out of phase) so Air Bud's tail spins like a maniac rotor without tip pops."""
    if not k and not lift:
        return p
    up_ax = p.axis(UP)
    side_ax = p.axis(SIDE)
    for i, bone in enumerate(TAIL):
        if k:
            ph = 2.0 * math.pi * (f - i * lag) / period
            w = 0.42 + 0.13 * i
            p.turn(bone, up_ax, amp * k * w * math.sin(ph))
            p.turn(bone, side_ax, -0.78 * amp * k * w * math.cos(ph))
        if lift and i < 4:
            p.turn(bone, side_ax, -lift * (0.38 - 0.07 * i))
    return p


def feral_shudder(p: K.Pose, f: float, amp: float = 1.0, roll_deg: float = 11.0,
                  jaw_deg: float = 18.0, ear_deg: float = 24.0, paw_deg: float = 0.0,
                  seed: int = 0) -> K.Pose:
    """15 Hz quadruped feral shudder complementing `D.rage_tremor`: axial ribcage roll (massive silhouette
    vibe with low head-tip pop), maniacal jaw chomp-snap, flapping ears, and optional front-paw stomp shake."""
    if amp <= 1e-4:
        return p
    fi = int(round(f)) + seed
    sgn = 1.0 if (fi & 1) == 0 else -1.0
    sgn2 = 1.0 if ((fi + 1) & 2) == 0 else -1.0
    fwd_ax = p.axis(FWD)
    side_ax = p.axis(SIDE)
    if roll_deg:
        p.turn(HIPS, fwd_ax, 0.45 * roll_deg * amp * sgn)
        p.turn(SPINE, fwd_ax, 0.75 * roll_deg * amp * sgn)
        p.turn(CHEST, fwd_ax, 0.90 * roll_deg * amp * sgn)
    if jaw_deg:
        p.turn(JAW, side_ax, jaw_deg * amp * (0.55 + 0.45 * sgn2))
    if ear_deg:
        ears(p, flare=ear_deg * amp * (0.6 + 0.4 * sgn), back=0.65 * ear_deg * amp * sgn2, asym=0.7 * amp * sgn)
    if paw_deg:
        p.turn(FRONT_A[1], side_ax, paw_deg * amp * sgn)
        p.turn(FRONT_B[1], side_ax, -paw_deg * amp * sgn)
    return p


def dog_tumble_recoil(p: K.Pose, f: float, t_hit: float, duration: float,
                      back_deg: float = 22.0, twist_deg: float = 18.0,
                      paw_flail: float = 22.0, ear_slap: float = 26.0) -> K.Pose:
    """Self-endangering quadruped slapstick recoil: wraps `D.recoil_knockback` on the dog spine with
    asymmetric front-paw flailing and violent ear slap recovery."""
    dt = f - t_hit
    if dt <= 0.0 or dt >= duration:
        return p
    fwd_ax = p.axis(FWD)
    side_ax = p.axis(SIDE)
    D.recoil_knockback(p, f, t_hit, duration, fwd_ax, side_ax,
                       back_deg=back_deg, twist_deg=twist_deg, arm_flail=0.0)
    u = dt / max(duration, 1.0)
    k = (min(1.0, dt / 2.0) ** 0.7) * (1.0 - D.smoothstep(max(0.0, (u - 0.22) / 0.78)))
    wob = math.sin(dt * 1.15)
    if paw_flail:
        p.turn(FRONT_A[1], side_ax, -paw_flail * k * (0.7 + 0.3 * wob))
        p.turn(FRONT_B[1], side_ax, -paw_flail * k * (0.7 - 0.3 * wob))
        p.turn(FRONT_A[2], side_ax, 0.7 * paw_flail * k)
        p.turn(FRONT_B[2], side_ax, 0.7 * paw_flail * k)
    if ear_slap:
        ears(p, flare=ear_slap * k, back=-ear_slap * k * math.cos(dt * 0.9), asym=0.8 * k * wob)
    return p


# -- Air Buddies (4-1, Cosmo Memory: COSMO) ----------------------------------------------------------------------------
#
# Cosmo Memory: he crouches and rears (entry 0, 29 frames) in a dark void; a ball of light charges in front of him for
# about seven seconds while the camera stays on him (and swings round at the watchdog's count 58); the ball becomes the
# beam to the foes (count ~150) and the fire round them does the damage. Here, as he rears, he barks the call to the
# bench: the team bench is beside him in the void with his five pups on it, each with its own ball (air_bud_props);
# they come off the bench and charge out of the shot towards the foes; when the beam lands they pile on, five pups on
# top of every foe (foe_spits, no spin), through the fire, and the foes are flattened under them (the foe-pose cue).

COSMO_EXTRA = 18              # clip frames past FF7's 29: he looks over at the bench and bounces, eager (the container
#                               holds about 1.7 times FF7's frames at key 4; no model slot: RED13's body has little room)
BENCH_SIDE, BENCH_AHEAD, BENCH_TURN = -560, 260, 700   # the bench (world, from his floor): beside him and ahead,
#   turned (1/4096 turns about y) to face the charge's camera (Rotisserie's sign hung here and read)
BENCH_ON, PUPS_OFF, BENCH_OFF = 16, 36, 125   # the watchdog's count (15 a second): the bench shows as he barks; the
#   pups hop off at 36 and visibly charge forward before the camera swings round (58); the empty bench stays until the beam leaves
PILE_ON, FLAT_AT = 150, 236   # the pups on every foe from the beam's arrival (watchdog count) until the fire has
#   gone, when the foes go flat under them (one squash: the cue keeps coming until the effect ends, and a flat foe is
#   renewed only once its 2.2 s are up) and the pile is gone: drawn at a foe's root bone, it would float over a flat
#   foe (the bone's place does not follow the squash)
PILE_LEN = FLAT_AT - PILE_ON


def air_buddies_clip(rig: K.Rig) -> K.Clip:
    """T635 Chaos Comedy (4-1 Air Buddies): proud deadpan coach sit-stare -> EXPLOSIVE ALPHA-BARK TREMOR
    (`deadpan_whip` + `rage_tremor`) unleashing the chaotic 5-pup dogpile -> manic celebratory hops &
    helicopter tail-wag spasm cheering the pups off the bench, settling cleanly to FF7's end pose."""
    ff7, _ = rig.ff7("COSMO", 0)
    n = len(ff7)
    total = n + COSMO_EXTRA

    def action(p: K.Pose, f: int, n: int) -> None:
        side_ax = p.axis(SIDE)
        up_ax = p.axis(UP)
        fwd_ax = p.axis(FWD)

        # 1. Proud deadpan coach posture (f=2..13): chest puffed stoically, eerily composed stare at the bench
        coach = D.window(f, 2.0, 14.0, fade_in=3.5, fade_out=2.2)
        if coach:
            creep = 0.04 * (f / 13.0)
            p.turn(HIPS, side_ax, -8.0 * coach)               # proud upright coach haunches
            p.turn(CHEST, side_ax, -5.0 * coach)
            p.turn(NECK, side_ax, 14.0 * coach)               # level stoic stare (counters FF7's howl pitch)
            p.turn(NECK, up_ax, -14.0 * coach * (1.0 + creep))
            p.move(p.axis([0.0, 16.0 * coach, 10.0 * coach]))
            ears(p, perk=0.95 * coach, asym=-0.25 * coach)

        # 2. EXPLOSIVE ALPHA-BARK TREMOR (f=12.5..29): deadpan-to-100 twin sonic barks vibrating his entire body!
        b1 = D.punch_impact_pulse(f, 17.5, antic_frames=2.8, snap_frames=2.8, settle_frames=4.6, antic=-0.26, over=1.16)
        b2 = D.punch_impact_pulse(f, 25.2, antic_frames=2.6, snap_frames=2.8, settle_frames=4.8, antic=-0.24, over=1.18)
        b1_lag = max(0.0, D.punch_impact_pulse(f - 1.3, 17.5, 2.8, 2.8, 4.6, -0.26, 1.16))
        b2_lag = max(0.0, D.punch_impact_pulse(f - 1.3, 25.2, 2.6, 2.8, 4.8, -0.24, 1.18))
        call = b1 + b2
        call_lag = b1_lag + b2_lag
        if abs(call) > 1e-4 or call_lag > 1e-4:
            bark(p, call, ear_lag=call_lag, chest=1.0)
            if call > 0:
                trem = min(1.0, call)
                sgn = 1.0 if (f & 1) == 0 else -1.0
                # Vertical sonic-bark thump + tight rage tremor + maniacal jaw & ear flap shudder!
                p.move(p.axis([0.0, -16.0 * call - 10.0 * trem * (0.5 + 0.5 * sgn), 0.0]))
                D.rage_tremor(p, f, fwd_ax, side_ax, amp=0.35 * trem, torso_deg=1.6, head_deg=0.9, seed=1)
                feral_shudder(p, f, amp=trem, roll_deg=3.0, jaw_deg=16.0, ear_deg=26.0, seed=3)

        # 3. Whip gaze right toward the bench BEFORE f=n to cheer the 5-pup dogpile off the bench!
        look = D.window(f, 24.5, total - 1.0, fade_in=4.5, fade_out=5.0)
        if look:
            p.turn(NECK, up_ax, -28.0 * look)
            p.turn(HEAD, up_ax, -9.0 * look)
            head_up(p, 0.65 * look, tilt=-10.0 * look)
            ears(p, perk=0.8 * look, asym=-0.5 * look)

        # 4. Manic celebratory front-paw command hops + unhinged excitement spasm (f=29..45)
        h1 = D.punch_impact_pulse(f, n + 4.8, antic_frames=2.6, snap_frames=2.5, settle_frames=4.4, antic=-0.28, over=1.12)
        h2 = D.punch_impact_pulse(f, n + 11.6, antic_frames=2.2, snap_frames=2.4, settle_frames=4.8, antic=-0.22, over=0.95)
        h_lag = (max(0.0, D.punch_impact_pulse(f - 1.3, n + 4.8, 2.6, 2.5, 4.4, -0.28, 1.12))
                 + max(0.0, D.punch_impact_pulse(f - 1.3, n + 11.6, 2.2, 2.4, 4.8, -0.22, 0.95)))
        hop = h1 + h2
        if abs(hop) > 1e-4 or h_lag > 1e-4:
            hp, hn = max(0.0, hop), max(0.0, -hop)
            p.turn(HIPS, side_ax, -13.0 * hp + 8.5 * hn)
            p.turn(SPINE, side_ax, -5.0 * hp + 4.0 * hn)
            p.turn(CHEST, side_ax, -5.0 * hp + 4.5 * hn)
            p.move(p.axis([0.0, -38.0 * hp + 16.0 * hn, 0.0]))
            for leg in (FRONT_A, FRONT_B):
                p.turn(leg[1], side_ax, -24.0 * hp + 12.0 * hn)
                p.turn(leg[2], side_ax, 26.0 * hp + 14.0 * hn)
                p.turn(leg[3], side_ax, -18.0 * hp - 10.0 * hn)
            for leg in (HIND_A, HIND_B):
                p.turn(leg[1], side_ax, 9.0 * hp - 10.0 * hn)
                p.turn(leg[2], side_ax, -6.0 * hp + 10.0 * hn)
            if hp > 0.2:
                p.turn(JAW, side_ax, 28.0 * hp)
                feral_shudder(p, f, amp=0.65 * hp, roll_deg=7.5, jaw_deg=8.0, ear_deg=20.0, seed=7)
            ears(p, flare=22.0 * h_lag, back=18.0 * hp - 18.0 * hn - 12.0 * h_lag)

        # 5. Deadpan stillness on tail during coach stare, then MANIC CELEBRATORY HELICOPTER TAIL SPASM!
        tail_on = D.deadpan_whip(f, 13.5, 17.2, 22.5, hold_amp=0.05, over=1.18, end=1.0)
        tail_env = tail_on * (1.0 - D.ramp(f, total - 6.0, total - 1.0))
        helicopter_tail(p, f, tail_env, period=9.5, amp=9.5, lag=0.65, lift=14.0 * tail_env)

    return ff7_entry(rig, "COSMO", 0, action, extra=COSMO_EXTRA, about="deadpan coach -> alpha-bark tremor & pup chaos")


def bench_track():
    import air_bud_props as A
    t = A.Track()
    t.add(1, -1, flags=A.CAPTURE)
    t.add(BENCH_ON - 1, -1)
    t.add(BENCH_OFF - BENCH_ON, 0, rot=(0, BENCH_TURN, 0), off=(BENCH_SIDE, 0, AHEAD * BENCH_AHEAD))
    return t


def pups_track():
    """On the bench (the row sits PILE_UP over its origin: lowered onto the seat) until PUPS_OFF, then off it: a hop
    down and a dash out of the shot towards the foes."""
    import air_bud_props as A
    t = A.Track()
    rot = (0, BENCH_TURN, 0)
    seat = A.PILE_UP - A.BENCH_H
    x, z = BENCH_SIDE, AHEAD * BENCH_AHEAD
    t.add(1, -1, flags=A.CAPTURE)
    t.add(BENCH_ON - 1, -1)
    t.add(PUPS_OFF - BENCH_ON, 1, rot=rot, off=(x, seat, z))
    for k in range(1, 4):                                  # the hop down off the seat, forward
        u = k / 3
        t.add(1, 1, rot=rot, off=(x, seat + A.BENCH_H * u - 60 * math.sin(math.pi * u), z + AHEAD * 90 * k))
    for k in range(1, 9):                                  # the charge, out of the shot
        t.add(1, 1, rot=rot, off=(x + 40 * k, A.PILE_UP, z + AHEAD * (270 + 170 * k)))
    return t


def air_buddies(rig: K.Rig, probe: bool = False) -> Path:
    import air_bud_props as A
    from fs7 import battlecode as BC
    from fs7 import config
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        cosmo = d.read("MAGIC/COSMO.BIN")
    finally:
        d.close()
    meshes, code, room = A.cosmo_props(cosmo, [bench_track(), pups_track()],
                                       A.mesh_bytes(A.bench()), A.mesh_bytes(A.pup_row()),
                                       cue=(BC.FLAT, FLAT_AT), spits=(1, PILE_ON, PILE_LEN, 0))
    print("COSMO room left", room)
    path = K.write(OUT / "air-buddies.json", WHO, "4-1", "COSMO", clips={0: air_buddies_clip(rig)}, meshes=meshes,
                   about="Air Buddies: he barks the call; his five pups come off the bench, each with a ball, and "
                         "pile on every foe")
    return _with(path, code=code)


# -- Grand Slam (3-2, Earth Rave: ERAVE) --------------------------------------------------------------------------------
#
# Earth Rave: he runs from foe to foe (entry 0, 126 frames: the effect moves him and lands five hits on its own clock),
# every hit throws a ring of light and sparks (the sheet's 48 x 48 at 256,128), hits 3-5 throw long light rays (the
# flame frames at 512,0), the cracked ground (mesh 0x1ACD0) flashes under the foe at hits 4 and 5, and he leaps home;
# his script then plays entry 1 (empty in FF7). Here he rounds the bases: five hits on five foes, his head swinging
# through every hit (the bat in his mouth is not drawn: ERAVE has no prop callback), each hit's flash a baseball, the
# rays the scoreboard's neon, HOME RUN, lighting up; Kramer the umpire flashes up by the foe at hits 4 and 5, both
# arms out flat: SAFE! (T327's referee mesh, in an umpire's navy and chest protector); back home he slides in head
# first and pops up, tail going (entry 1).

GS_HITS = (41, 56, 75, 97, 116)    # entry 0 frames of Earth Rave's five hits (Lil Jerry's T324 timing)
GS_HOME = 118                      # from here he is leaping home: the swing is over
SLIDE = 34                         # entry 1: the slide into home and up again


def swing(p: K.Pose, f: int) -> K.Pose:
    """Violent Tex-Avery home-run slugger bat swing at each hit: deep coiled load, blistering 2-frame
    `punch_impact_pulse` whip through the enemy's skull right on frame `h`, plus impact crack recoil tremor!"""
    up_ax = p.axis(UP)
    side_ax = p.axis(SIDE)
    fwd_ax = p.axis(FWD)
    for k, h in enumerate(GS_HITS):
        if h - 6 <= f <= h + 7:
            side = 1.0 if k % 2 else -1.0
            sw = D.punch_impact_pulse(f, h + 0.5, antic_frames=4.0, snap_frames=2.0, settle_frames=6.2,
                                      antic=-0.58, over=1.35)
            sw_lag = D.punch_impact_pulse(f - 1.4, h + 0.5, 4.0, 2.0, 6.2, -0.58, 1.35)
            p.turn(SPINE, up_ax, -side * 13.0 * sw)
            p.turn(CHEST, up_ax, -side * 20.0 * sw)
            p.turn(CHEST, fwd_ax, side * 11.0 * sw)           # feral bulldozer lean into the bat crack
            p.turn(NECK, up_ax, -side * 42.0 * sw)
            p.turn(HEAD, up_ax, -side * 15.0 * sw)
            p.turn(JAW, side_ax, 12.0 * max(0.0, -sw) + 8.0 * max(0.0, sw))
            # Impact crack shudder right on contact!
            if h - 1 <= f <= h + 3:
                imp_w = D.window(f, h - 1.0, h + 3.5, fade_in=1.0, fade_out=2.0)
                D.rage_tremor(p, f, fwd_ax, side_ax, amp=imp_w, torso_deg=7.5, head_deg=2.2, seed=k)
                feral_shudder(p, f, amp=imp_w, roll_deg=11.0, jaw_deg=6.0, ear_deg=24.0, seed=k + 2)
            ears(p, flare=22.0 * abs(sw_lag), back=18.0 * abs(sw), asym=side * sw_lag)
    return p


def grand_slam(rig: K.Rig) -> dict[int, K.Clip]:
    """T635 Chaos Comedy (3-2 Grand Slam): FERAL BASE-RUNNING BULLDOZER smashing 5 foes with violent
    impact-crack bat swings -> explosive head-first dive-slide into home plate with frantic dust-cloud
    skid shudder, violent dust-cloud recoil bounce, triumphant SAFE! bark-tremor, and bouncy trot home."""
    def run(p: K.Pose, f: int, n: int) -> None:
        side_ax = p.axis(SIDE)
        if f < GS_HOME:
            low = D.ramp(f, 10.0, 18.0) * (1.0 - D.ramp(f, GS_HOME - 5.0, GS_HOME))
            p.turn(CHEST, side_ax, 7.0 * low)                 # head-down feral bulldozer charge!
            p.turn(NECK, side_ax, 11.0 * low)
            feral_shudder(p, f, amp=0.45 * low, roll_deg=7.5, jaw_deg=0.0, ear_deg=10.0, seed=5)
            ears(p, back=32.0 * low, flare=10.0 * low * abs(math.sin(f * math.pi / 3.5)))
            wag(p, f, 0.85 * low, period=9.5, amp=10.5, lag=0.65, lift=-12.0 * low)
            swing(p, f)
        else:
            home_w = D.ramp(f, GS_HOME, n - 1.0)
            ears(p, perk=0.8 * home_w, flare=16.0 * home_w)
            helicopter_tail(p, f, home_w, period=8.5, amp=12.0, lag=0.60, lift=16.0 * home_w)
    # Park Air Bud's equipped mouth ball cleanly underground during Grand Slam so the wooden baseball bat
    # drawn by erave_props on HEAD has his jaws cleanly to itself with zero weapon overlap.
    stashed = lambda pose, f: K.pointing([0.0, 0.0, 1.0], [0.0, 24000.0, 0.0])  # noqa: E731
    blitz = ff7_entry(rig, "ERAVE", 0, run, weapon=stashed,
                      about="feral base-running bulldozer with baseball bat: violent swings through every hit")
    home = rig.ff7("ERAVE", 0)[0][-1]

    def slide(f: int) -> K.Pose:
        p = home.copy()
        side_ax = p.axis(SIDE)
        fwd_ax = p.axis(FWD)

        # 1. Coiled bulldozer crouch (f=0..2.5) -> EXPLOSIVE head-first dive launch -> dust-cloud belly slide!
        antic_c = D.window(f, 0.0, 3.6, fade_in=1.5, fade_out=1.8)
        dive_arc = D.window(f, 1.2, 7.4, fade_in=1.8, fade_out=3.2)
        dive = D.ramp(f, 2.8, 7.8, D.smootherstep) * (1.0 - D.ramp(f, 14.0, 19.2, D.smootherstep))
        reach_w = D.ramp(f, 1.5, 8.0, D.smootherstep) * (1.0 - D.ramp(f, 14.5, 21.2, D.smootherstep))
        gather = D.window(f, 14.5, 21.5, fade_in=2.4, fade_out=2.4)

        # Explosive deceleration into home plate -> violent dust-cloud recoil bounce -> two bouncy trot bounds back
        go = D.ease_out(min(max((f - 2.0) / 11.5, 0.0), 1.0), 2.3)
        back = D.ramp(f, 24.0, 32.5, D.smootherstep)
        z_travel = -265.0 * go * (1.0 - back)

        # 3. VIOLENT DUST-CLOUD RECOIL BOUNCE (f=18..27) + ferocious SAFE! bark-tremor!
        pop_up = D.punch_impact_pulse(f, 23.2, antic_frames=2.6, snap_frames=2.6, settle_frames=4.6,
                                      antic=-0.14, over=1.08)
        pop_env = D.window(f, 19.2, 27.2, fade_in=2.4, fade_out=2.8)
        pop_lag = D.window(f - 1.4, 19.2, 27.2, fade_in=2.4, fade_out=2.8)
        trot1 = (math.sin(math.pi * (f - 24.0) / 4.2) ** 0.9) if 24.0 < f < 28.2 else 0.0
        trot2 = (math.sin(math.pi * (f - 28.2) / 4.3) ** 0.9) if 28.2 < f < 32.5 else 0.0
        trot = trot1 + trot2
        trot_env = D.window(f, 23.5, 33.0, fade_in=1.8, fade_out=2.0)

        # Root height: coiled dive launch (-86u!) -> hard belly slam -> explosive recoil bounce (-74u!) -> trot back
        y_off = (8.0 * antic_c
                 - 86.0 * dive_arc
                 + 92.0 * dive
                 - 44.0 * gather
                 - 74.0 * pop_env
                 - 66.0 * trot)
        p.move(p.axis([0.0, y_off, z_travel]))

        # Frantic dust-cloud belly-skid rumble & violent plate-impact recoil twist!
        skim = math.sin((f - 5.5) * math.pi / 3.4) * dive
        p.turn(HIPS, side_ax, 7.0 * dive + 5.0 * antic_c - 9.0 * pop_up)
        p.turn(SPINE, side_ax, -7.0 * dive + 3.2 * skim - 3.5 * pop_up)
        p.turn(CHEST, side_ax, -8.0 * dive - 3.2 * skim - 3.5 * pop_up)
        p.turn(CHEST, fwd_ax, 8.5 * skim)
        # Feral dirt-plowing roll shudder during slide + dust-cloud bounce shake!
        if dive > 0.25:
            feral_shudder(p, f, amp=0.45 * dive, roll_deg=4.5, jaw_deg=10.0, ear_deg=12.0, seed=2)
        if 19.5 <= f <= 26.5:
            dog_tumble_recoil(p, f, 19.5, 7.0, back_deg=6.5, twist_deg=6.5, paw_flail=0.0, ear_slap=8.0)
            feral_shudder(p, f, amp=0.35 * pop_env, roll_deg=2.5, jaw_deg=10.0, ear_deg=6.0, seed=9)

        # Front paws stretched desperately ahead clawing for home plate!
        for sgn, leg in ((1.0, FRONT_A), (-1.0, FRONT_B)):
            reach_wiggle = 0.06 * sgn * skim
            if reach_w > 1e-4:
                for b, d in ((leg[1], [0.09 * sgn, 0.36 + reach_wiggle, -1.0]),
                             (leg[2], [0.06 * sgn, 0.18 + reach_wiggle, -1.0]),
                             (leg[3], [0.04 * sgn, 0.04 + reach_wiggle, -1.0]),
                             (leg[4], [0.03 * sgn, -0.02, -1.0])):
                    p.aim(b, K.unit(p.direction(b) * (1.0 - reach_w) + K.unit(p.axis(d)) * reach_w))
            if antic_c:
                p.turn(leg[2], side_ax, 12.0 * antic_c)
                p.turn(leg[3], side_ax, -14.0 * antic_c)
            air_paw = 0.90 * pop_env + 1.0 * trot
            if air_paw > 1e-4:
                p.turn(leg[1], side_ax, -12.0 * pop_env + 11.0 * sgn * (trot1 - trot2))
                p.turn(leg[2], side_ax, 18.0 * air_paw)
                p.turn(leg[3], side_ax, -24.0 * air_paw)

        # Hind legs streaming flat out behind in full full-send Superman dive, then tucking cleanly on gather & bounds
        for sgn, leg in ((1.0, HIND_A), (-1.0, HIND_B)):
            if reach_w > 1e-4:
                for b, d in ((leg[1], [0.06 * sgn, 0.28, 1.0]),
                             (leg[2], [0.05 * sgn, 0.10, 1.0]),
                             (leg[3], [0.04 * sgn, -0.04, 1.0]),
                             (leg[4], [0.03 * sgn, -0.08, 1.0])):
                    p.aim(b, K.unit(p.direction(b) * (1.0 - reach_w) + K.unit(p.axis(d)) * reach_w))
            if antic_c:
                p.turn(leg[1], side_ax, -10.0 * antic_c)
                p.turn(leg[2], side_ax, 10.0 * antic_c)
            h_air = 0.70 * pop_env + 0.95 * trot + 1.10 * gather + 0.58 * dive_arc
            if h_air > 1e-4:
                p.turn(leg[1], side_ax, -14.0 * h_air - 10.0 * sgn * (trot1 - trot2))
                p.turn(leg[2], side_ax, 24.0 * h_air)
                p.turn(leg[3], side_ax, -28.0 * h_air)

        # Chin up locked on home plate -> ferocious SAFE! victorious bark right on recoil bounce
        head_up(p, 0.95 * dive + 0.35 * trot_env, tilt=6.0 * skim)
        vic = D.punch_impact_pulse(f, 24.6, antic_frames=2.2, snap_frames=1.8, settle_frames=4.4,
                                   antic=-0.12, over=0.92)
        vic_lag = max(0.0, D.punch_impact_pulse(f - 1.4, 24.6, 2.2, 1.8, 4.4, -0.12, 0.92))
        if abs(vic) > 1e-4 or vic_lag > 1e-4:
            bark(p, vic, ear_lag=vic_lag, chest=0.45)

        ears(p,
             perk=0.5 * antic_c + 0.6 * trot_env,
             flare=18.0 * pop_lag + 18.0 * trot,
             back=36.0 * reach_w + 12.0 * pop_env - 16.0 * max(0.0, -pop_up))

        wag_env = D.window(f, 4.0, SLIDE - 1.0, fade_in=5.5, fade_out=4.5)
        joy = D.ramp(f, 16.0, 21.5) * (1.0 - D.ramp(f, SLIDE - 5.0, SLIDE - 1.0))
        wag(p, f, 0.45 * wag_env + 0.55 * joy, period=11.0, amp=9.2, lag=0.65,
            lift=-10.0 * dive + 16.0 * joy)
        return p
    return {0: blitz, 1: dog_clip(slide, SLIDE, rig, weapon=stashed, about="explosive dive-slide into home; recoil bounce")}


def grand_slam_bat():
    """The wooden baseball bat held crosswise in Air Bud's jaws (`LIVE | HEAD`) through all five hits of
    Grand Slam, coiling back and whipping dynamically across his snout on every hit (`GS_HITS`), then
    dropping cleanly before his triumphant slide into home plate."""
    import air_bud_props as A
    t = A.Track()
    flags = A.LIVE | (HEAD << 8)
    off = (0, 26, AHEAD * 145)
    ready_ry = 180
    cur = 0
    for k, h in enumerate(GS_HITS):
        c_hit = h - COUNT_LAG
        side = 1 if k % 2 else -1
        if c_hit - 3 > cur:
            t.add(c_hit - 3 - cur, 0, rot=(0, ready_ry, 0), off=off, flags=flags)
            cur = c_hit - 3
        # Coil back -> explosive swing whip across the hit -> follow-through -> return
        for ry in (side * -540, side * -640, side * 140, side * 920, side * 860, side * 420):
            t.add(1, 0, rot=(0, ry, 0), off=off, flags=flags)
            cur += 1
    end_bat = GS_HOME - COUNT_LAG
    if end_bat > cur:
        t.add(end_bat - cur, 0, rot=(0, ready_ry, 0), off=off, flags=flags)
    return t


# -- the sheet: the HOME RUN neon and the baseballs ---------------------------------------------------------------------

FONT = "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf"     # macOS; any rounded bold face will do
SIGN = "HOME RUN"
RAYS = [(512 + 32 * k, y) for y in (128, 0) for k in range(8)]   # Earth Rave's flame frames on its sheet, in order: the
#   bottom row grows, the top row dies down; the rays of hits 3-5 are these frames stretched out from the hit


def _to_indices(light: np.ndarray, core: float = .6, glow: float = .1) -> np.ndarray:
    """A brightness field (0..1) as ERAVE's sheet indices: 1-3 a tube's hot core (1 is the brightest entry of every
    palette row), 5-11 its glow, 0 (transparent) elsewhere. The effect adds its sprites to the picture: only the
    light reads."""
    return np.where(light > core, np.clip(np.rint(1 + (1 - light) / (1 - core) * 2), 1, 3),
                    np.where(light > glow, np.clip(np.rint(11 - (light - glow) / (core - glow) * 6), 5, 11), 0)
                    ).astype(np.uint8)


def _save(idx: np.ndarray, path: Path, tint=(255, 200, 120)) -> Path:
    from PIL import Image
    im = Image.fromarray(idx, "P")
    im.putpalette([0, 0, 0] + [round(c * (1 - (i - 1) / 15)) for i in range(1, 16) for c in tint] + [0] * 3 * 240)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def home_run_sign(path: Path) -> Path:
    """HOME RUN, the scoreboard's neon, for Earth Rave's light rays (hits 3-5): each ray is one of the sixteen flame
    frames on ERAVE.BIN's sheet (32 x 128; `RAYS`) stretched from the hit outwards, so the words run up each frame
    from its base. The letters light one after another over the growing frames, then the sign burns with a flicker.
    Returns the 256 x 256 drawing for the sheet at 512,0."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    w, h, s = 116, 28, 8
    f = ImageFont.truetype(FONT, int(17 * s))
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
        cell = strip(lit=min(n, round(n * (i + 1) / 7))) if i < 8 else strip(lit=n, level=.55 if i in (10, 13) else 1.0)
        sheet[y:y + 116, x - 512 + 2:x - 512 + 30] = cell
    return _save(sheet, path)


def baseball(path: Path) -> Path:
    """Every hit's flash and the sparks that float off it (ERAVE.BIN's 48 x 48 at 256,128; FF7's ring of light): a
    baseball in light, its round outline and the two curved seams with their stitches."""
    from PIL import Image, ImageDraw, ImageFilter
    s, size = 8, 48
    big = Image.new("L", (size * s, size * s), 0)
    d = ImageDraw.Draw(big)
    width = int(1.6 * s)
    d.ellipse([6 * s, 6 * s, 42 * s, 42 * s], outline=255, width=width)
    for cx in (1.0, 47.0):                                 # the seams: arcs of circles from outside the ball
        d.arc([(cx - 17) * s, 8 * s, (cx + 17) * s, 40 * s], 300 if cx < 24 else 120, 60 if cx < 24 else 240,
              fill=255, width=int(1.2 * s))
        for t in np.linspace(-.9, .9, 6):                  # the stitches across them
            a = t * math.pi / 3 + (0 if cx < 24 else math.pi)
            x, y = cx + 17 * math.cos(a), 24 + 16 * math.sin(a)
            dx, dy = math.cos(a) * 3, math.sin(a) * 3
            d.line([((x - dx - dy) * s, (y - dy + dx) * s), ((x + dx - dy) * s, (y + dy + dx) * s)], fill=255,
                   width=int(.9 * s))
    glow = big.filter(ImageFilter.GaussianBlur(2.0 * s))
    core = np.asarray(big.resize((size, size), Image.LANCZOS), float) / 255
    halo = np.asarray(glow.resize((size, size), Image.LANCZOS), float) / 255
    return _save(_to_indices(np.clip(np.maximum(core, halo * .8), 0, 1)), path, tint=(255, 240, 220))


# -- Kramer the umpire: Earth Rave's ground mesh (T327) -------------------------------------------------------------------

GROUND = 0x1ACD0        # ERAVE's ground mesh (170 vertices, 4,260 bytes): drawn beside the foe at hits 4 and 5, a few
#                         frames each (T324: a test box there stood at the foe, a little taller than an MP)
# FF7 draws it additively with depth-cue whitening (its render block, file offset 0xD5C: +4 = 0x28, +0xA = 0x80); these
# clear both at that one draw (T375, docs/LIMITS.md "Solid props and attachment callbacks"): he is drawn in his colours.
GROUND_SOLID = [
    {"at": "0xd6c", "old": "28000234", "new": "20000234", "about": "ground mesh render flags 0x28 -> 0x20: opaque, both faces"},
    {"at": "0xd78", "old": "80000234", "new": "00000234", "about": "ground mesh +0xA 0x80 -> 0: no depth-cue whitening"},
]
SKIN, NAVY, GREY, PAD, CAP = (236, 184, 140), (36, 46, 92), (120, 120, 132), (40, 40, 46), (24, 26, 40)
HAIR, SHOE, MASK = (60, 40, 28), (28, 20, 16), (70, 70, 76)


def umpire_mesh(at=(560.0, 0.0, 0.0), size: float = 1.35):
    """Kramer as the home-plate umpire, standing by the foe in ERAVE's ground mesh's frame (FF7 units, y down, the
    floor at 0), facing the camera's side, making the call: SAFE! Both arms straight out flat to the sides. Navy
    shirt, the black chest protector over it, grey slacks, black shoes, a navy cap with his pompadour bursting up out
    of it, the mask pushed up on the cap. No face: the head is plain skin."""
    from cameo_kit import Soup, box, tube
    x0, _, z0 = at
    P = lambda x, y, z=0.0: (x + 0.0, y + 0.0, z + 0.0)      # noqa: E731
    parts = []
    for side in (-1, 1):                                    # legs, a wide stance, and shoes
        parts.append(tube([P(side * 46, -440), P(side * 70, -30)], [42, 30], GREY, sides=4, caps=False))
        parts.append(box(P(side * 70 - 26, -36, -20), P(side * 70 + 26, 0, 72), SHOE))
    parts.append(tube([P(0, -430), P(0, -560), P(0, -690)], [(82, 54), (90, 60), (102, 62)], NAVY, sides=5, caps=True,
                      lit=(.4, .3)))                        # the torso
    parts.append(box(P(-70, -670, 40), P(70, -440, 70), PAD, lit=(.3, .3)))            # the chest protector
    for side in (-1, 1):                                    # SAFE: both arms straight out to the sides, palms down
        parts.append(tube([P(side * 100, -680), P(side * 470, -694)], [34, 22], NAVY, sides=4, caps=False))
        parts.append(box(P(side * 470 - 30, -714, -26), P(side * 470 + 30, -676, 26), SKIN))
    parts.append(tube([P(0, -690), P(0, -730)], [28, 28], SKIN, sides=4, caps=False))                 # the neck
    parts.append(tube([P(0, -722, 4), P(0, -790, 10), P(0, -862, -4)], [42, 54, 36], SKIN, sides=4))   # the head
    parts.append(tube([P(0, -850, 0), P(0, -900, 0)], [60, 56], CAP, sides=5, caps=True))              # the cap
    parts.append(box(P(-46, -862, 30), P(46, -850, 110), CAP))                                         # its peak
    parts.append(box(P(-44, -930, -70), P(44, -890, -30), MASK))                                       # the mask, up
    parts.append(tube([P(0, -895, 10), P(0, -960, 0), P(0, -1000, -30), P(0, -985, -80)], [44, 46, 38, 16], HAIR,
                      sides=4))                                                         # the pompadour, out of the cap
    return Soup.join(parts).scaled(size).moved((x0, 0.0, z0))


# -- Fast Break (1-1, Sled Fang: SLDFANG) and Fetch (2-1, Blood Fang: SLDFANG) ------------------------------------------
#
# Sled Fang and Blood Fang share SLDFANG.BIN and its clips: scripts 60 and 62 both play entry 1 (the run-up, 25 frames:
# its root path carries him most of the way to the foe), the dash (D1), entries 2 and 3 (through the foe: the hit) and
# entry 4 (the leap home). Entries 1-4 stay FF7's (with the mouth track), so Blood Fang plays its own motion; Fast
# Break's run-up is a new entry 5 (FF7's run with the dribble on top) in its own script. The basketball and the hoop
# are SLDFANG's props (the effect has no meshes: snap_props' watchdog wrapper draws them): he dribbles up the
# court, the ball bouncing under his nose, carries it in his mouth on the dash and dunks it down through a hoop on
# the foe at the hit.

FB_RUN = 25                   # entry 5: FF7's run-up (entry 1), the same frames and root path
FB_SCRIPT = "e8 fc 00 e0 ea f4 19 f3 ec f0 d8 00 1a 00 31 d1 20 03 00 00 04 f0 f7 06 2e 2f fa f0 30 e5 ee"
#   FF7's 60 with entry 5 (0x31) for the run-up; the dash, the hit and the leap home are FF7's entries 2-4
COUNT_LAG = 3                 # the watchdog's count starts about this many clip frames after the clip that follows EC
BOUNCE = 6                    # clip frames a dribble (floor to floor)
BALL_AHEAD, BALL_UP = 560, 170    # the ball under his nose: ahead of his root, and how high it comes up
DUNK = 27                     # the watchdog count of the hit (Sled Fang's master: the hit job at step 27)
HOOP_AHEAD = 150              # the hoop just past the foe (the floor under him at the hit, he is over the foe then)
DUNK_PATH = [
    (-1180, 40), (-1060, 40), (-880, 40), (-650, 35), (-400, 20), (-190, 0), (-108, -35),
    (-290, -80), (-390, -125), (-350, -165), (-230, -205), (-108, -245),
    (-215, -285), (-255, -320), (-195, -355), (-108, -390),
    (-155, -425), (-108, -460), (-108, -495), (-108, -525),
]
#   the bigger ball after the hit, from the anchor (y, ahead): high above the rim, slammed through the net
#   (-840), big rebound off the foe's head, two crisp bounces and roll back toward the party; watchdog held to 54
SLD_HOLD_UNTIL = DUNK + len(DUNK_PATH) + 6


def dribble_bounce(f: float) -> float:
    """How high the ball is over the floor at clip frame f of the run: a bounce every BOUNCE frames."""
    return BALL_UP * math.sin(math.pi * ((f % BOUNCE) / BOUNCE))


def fast_break_run(rig: K.Rig) -> K.Clip:
    """Entry 5 (1-1 Fast Break): calm confident NBA point-guard dribble -> ABRUPT EXPLOSIVE FULL-SEND
    SLAM-DUNK LAUNCH (`deadpan_whip`), hyper-charged stride & feral dunk-face shudder into the rim!"""
    ff7, _ = rig.ff7("SLDFANG", 1)
    rest = rig.pose()
    n = len(ff7)

    def pose(f: int) -> K.Pose:
        # Smooth rotary gallop that escalates from cool confident dribble (f=0..15) into full-send launch (f=16..24)!
        send = D.deadpan_whip(f, 15.0, 19.2, n - 0.5, hold_amp=0.05, over=1.24, end=1.10)
        p = quad_gallop(rest, (f + 1.5) / 12.0, amp=0.78 + 0.24 * send, tuck=0.18 + 0.14 * send,
                        spread=0.82 + 0.28 * send)
        p.root = ff7[f].root.copy()                           # keep FF7's exact root path & ball floor sync
        side_ax = p.axis(SIDE)

        # Calm composed head-nod dribble tap on BOUNCE=6, then fierce full-send launch coil!
        u = (f % BOUNCE) / BOUNCE
        u_lag = ((f - 1.5) % BOUNCE) / BOUNCE
        tap = -math.sin(2.0 * math.pi * (u - 0.15))
        tap_lag = -math.sin(2.0 * math.pi * (u_lag - 0.15))
        dribble_w = D.window(f, 0.0, 18.5, fade_in=2.2, fade_out=3.5)
        p.turn(CHEST, side_ax, 4.5 * dribble_w * tap - 8.5 * send)
        p.turn(SPINE, side_ax, -7.5 * send)
        p.turn(HIPS, side_ax, -10.0 * send)
        p.turn(NECK, side_ax, 13.0 * dribble_w * tap - 12.0 * send)
        p.turn(HEAD, side_ax, 6.5 * dribble_w * tap - 5.0 * send)
        p.turn(JAW, side_ax, 8.0 * dribble_w * max(0.0, -tap) + 28.0 * send)

        # Feral launch energy shudder as he explodes toward the hoop!
        if send > 0.25:
            feral_shudder(p, f, amp=0.55 * min(1.0, send), roll_deg=7.5, jaw_deg=6.0, ear_deg=14.0, seed=4)

        ears(p, perk=0.35 * dribble_w, flare=12.0 * (0.5 + 0.5 * tap_lag) + 14.0 * send,
             back=14.0 + 10.0 * tap_lag + 24.0 * send)
        wag(p, f, 0.55 + 0.45 * min(1.0, send), period=10.8, amp=9.5, lag=0.65, lift=8.0 - 14.0 * send)
        return p
    return dog_clip(pose, n, rig, about="calm dribble -> abrupt full-send slam-dunk launch")


def fast_break_dash(rig: K.Rig) -> K.Clip:
    """Entry 2 (dash / dunk launch): HYPER-STRETCHED MIDAIR POSTERIZER! Full Superman extension, roaring jaw,
    front paws thrusting toward the rim, ears jet-pinned straight back."""
    def action(p: K.Pose, f: int, n: int) -> None:
        s = D.deadpan_whip(f, 0.2, 2.2, n - 0.2, hold_amp=0.15, over=1.28, end=1.05)
        side_ax = p.axis(SIDE)
        p.turn(HIPS, side_ax, -9.0 * s)
        p.turn(SPINE, side_ax, -11.0 * s)
        p.turn(CHEST, side_ax, -14.0 * s)
        p.turn(JAW, side_ax, 30.0 * s)
        for leg in (FRONT_A, FRONT_B):                        # posterizer paws thrust aggressively forward-up!
            p.turn(leg[1], side_ax, -22.0 * s)
            p.turn(leg[2], side_ax, -10.0 * s)
        for leg in (HIND_A, HIND_B):                          # hind legs super-stretched trailing behind!
            p.turn(leg[1], side_ax, 18.0 * s)
        ears(p, flare=22.0 * s, back=38.0 * s)
        wag(p, f, 0.65 * s, period=10.0, amp=8.5, lag=0.65, lift=-14.0 * s)
    return ff7_entry(rig, "SLDFANG", 2, action, about="hyper-stretched midair posterizer launch")


def fast_break_slam(rig: K.Rig) -> K.Clip:
    """Entry 3 (through the foe / dunk slam): EXPLOSIVE POSTERIZER DUNK SLAM (`punch_impact_pulse`) ->
    VIOLENT RIM-HANG RECOIL (`recoil_knockback` + `rage_tremor` rim rattle)!"""
    def action(p: K.Pose, f: int, n: int) -> None:
        side_ax = p.axis(SIDE)
        fwd_ax = p.axis(FWD)
        slam = D.punch_impact_pulse(f, 4.5, antic_frames=2.4, snap_frames=1.8, settle_frames=6.5,
                                    antic=-0.42, over=1.35)
        slam_lag = max(0.0, D.punch_impact_pulse(f - 1.4, 4.5, 2.4, 1.8, 6.5, -0.42, 1.35))
        p.turn(SPINE, side_ax, 9.0 * slam)
        p.turn(CHEST, side_ax, 16.0 * slam)
        p.turn(NECK, side_ax, 18.0 * slam)
        p.turn(JAW, side_ax, 34.0 * max(0.0, slam))
        for leg in (FRONT_A, FRONT_B):
            p.turn(leg[1], side_ax, 20.0 * max(0.0, slam))
        # Violent rim-hang recoil + backboard-shattering tremor right after the dunk!
        if f >= 4.5:
            rec_w = D.window(f, 4.5, n - 0.5, fade_in=1.2, fade_out=2.8)
            dog_tumble_recoil(p, f, 4.5, 6.8, back_deg=20.0, twist_deg=16.0, paw_flail=22.0, ear_slap=26.0)
            D.rage_tremor(p, f, fwd_ax, side_ax, amp=0.62 * rec_w, torso_deg=3.8, head_deg=1.6, seed=3)
            feral_shudder(p, f, amp=0.72 * rec_w, roll_deg=8.5, jaw_deg=14.0, ear_deg=24.0, seed=5)
        ears(p, flare=22.0 * slam_lag, back=24.0 * (1.0 - slam_lag) - 24.0 * slam_lag)
        wag(p, f, 0.85, period=9.5, amp=10.5, lag=0.65)
    return ff7_entry(rig, "SLDFANG", 3, action, about="posterizer dunk slam + violent rim-hang recoil")


def fast_break_ball(rig: K.Rig):
    """The basketball: under his nose on the run (at his root bone, live, so it keeps up with him: its height from
    FF7's root path), in his mouth on the dash, then down through the hoop onto the foe."""
    import air_bud_props as A
    ff7, _ = rig.ff7("SLDFANG", 1)
    t = A.Track()
    for c in range(FB_RUN - COUNT_LAG):
        f = c + COUNT_LAG
        root_y = float(ff7[f].root[1])                     # negative: his root's height over the floor
        y = -root_y - A.BALL_R - dribble_bounce(f)
        t.add(1, 0, off=(20, y, AHEAD * BALL_AHEAD), flags=A.LIVE | (0 << 8))
    t.add(DUNK - t.end, 0, off=(0, 30, AHEAD * 150), flags=A.LIVE | (HEAD << 8))   # in his mouth on the dash
    for y, ahead in DUNK_PATH:                              # the dunk (the hoop's track took the anchor this frame)
        t.add(1, 0, rot=(0, 0, 340 * t.end), off=(0, y, AHEAD * (HOOP_AHEAD + ahead)))
    t.add(8, 0, off=(0, -A.BALL_R, AHEAD * (HOOP_AHEAD - 555)))      # settles at the end of the roll
    return t


def fast_break_hoop():
    """The hoop: from the hit, standing on the foe until the ball finishes bouncing and rolling (watchdog held)."""
    import air_bud_props as A
    t = A.Track()
    t.add(DUNK, -1)
    t.add(1, 1, off=(0, 0, AHEAD * HOOP_AHEAD), flags=A.CAPTURE)
    t.add(len(DUNK_PATH) + 7, 1, off=(0, 0, AHEAD * HOOP_AHEAD))
    return t


# Fetch: the props can't carry it (a marker on Blood Fang's track: the watchdog stops drawing at the hit, before the
# leap home), so the thing he fetches is his own mouth prop, the weapon track: it lies out on the court in entry 1
# (Blood Fang's run-up alone: Fast Break runs entry 5), he scoops it up as the dash starts (entry 2, frame 0: his
# mouth is there), carries it through the foe (the drain) and home, and drops it at the party's feet, sits, and waits
# for somebody to throw it (entry 4, run on: Fast Break ends on the same good dog).

FETCH_EXTRA = 18              # clip frames past FF7's leap home: the drop, the sit, the head-tilt wait, now framed
#                               cleanly center-screen by `fetch_camera()` (camera 0x53)!


def fetch_camera() -> list[dict]:
    """Camera 0x53 (Blood Fang / Fetch alone; byte-identical across CAMDAT0/1/2):
    - sc 0: hold the side-action shot 4 frames longer (0x28 -> 0x2C) through the hit, move the eye to
      (-480, -480, -1450) in front of Air Bud looking across the stage (no stage-edge void), and hold
      that close-up 88 frames (0x08 -> 0x58) so the entire drop, sit, and head-tilt play dead-center!
    - sc 1: extend E8 0A continuous caster tracking from 0x44 (68f) to 0x80 (128f) so focus stays
      locked dead-center on Air Bud throughout the landing, drop, sit, and head-tilt."""
    import struct
    from fs7 import config, lzss, snapcode
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    out = []
    old_w2 = bytes.fromhex("28f528f4")
    new_w2 = bytes.fromhex("28f52cf4")
    old_eye = struct.pack("<3h", 1500, -1500, 7500) + bytes.fromhex("08f508f4")
    new_eye = struct.pack("<3h", -480, -480, -1450) + bytes.fromhex("08f558f4")
    old_foc = bytes.fromhex("44f544f4")
    new_foc = bytes.fromhex("80f580f4")
    try:
        for name in snapcode.camera_files(d):
            data = lzss.decompress(d.read(name))
            pos = snapcode.script_at(data, 0, 0x53, 0)
            wo = data.index(old_w2, pos, pos + 36) - pos
            eo = data.index(old_eye, pos, pos + 44) - pos
            foc = snapcode.script_at(data, 1, 0x53, 0)
            fo = data.index(old_foc, foc, foc + 20) - foc
            out += [
                {"id": 0x53, "script": 0, "offset": wo, "old": old_w2.hex(), "new": new_w2.hex(), "file": name},
                {"id": 0x53, "script": 0, "offset": eo, "old": old_eye.hex(), "new": new_eye.hex(), "file": name},
                {"id": 0x53, "script": 1, "offset": fo, "old": old_foc.hex(), "new": new_foc.hex(), "file": name},
            ]
    finally:
        d.close()
    return out


def _mouth_point(rig: K.Rig, pose: K.Pose) -> np.ndarray:
    return pose.tip(HEAD)


def _on_floor(rig: K.Rig, pose: K.Pose, ahead: float = 0.0) -> np.ndarray:
    """The weapon's 4x4 as `pose` holds it, moved down so his mouth's point lies on the floor (`ahead` more to the
    front): the thing he carries, set down where his mouth was."""
    held = K.held(HEAD, rig.grip(HEAD))(pose, 0)
    mouth = _mouth_point(rig, pose)
    m = held.copy()
    m[:3, 3] += np.array([0.0, -40.0 - mouth[1], AHEAD * ahead])
    return m


def fetch_run(rig: K.Rig) -> K.Clip:
    """Entry 1 (2-1 Fetch run-up): tense deadpan hunting-pointer stalk/lock-on -> ABRUPT EXPLOSIVE LUNGE
    (`deadpan_whip` + `rage_tremor` pursuit shudder + snapping jaws) charging straight at the ball on the court."""
    dash, _ = rig.ff7("SLDFANG", 2)
    spot = _on_floor(rig, dash[0])

    def action(p: K.Pose, f: int, n: int) -> None:
        side_ax = p.axis(SIDE)
        fwd_ax = p.axis(FWD)
        # Tense hunting-pointer freeze (f=1..9.5) -> ABRUPT EXPLOSIVE PREDATORY LUNGE (f=9.5..22)!
        stalk = D.window(f, 1.0, 10.5, fade_in=2.0, fade_out=1.8)
        lunge = D.deadpan_whip(f, 9.2, 12.8, 22.0, hold_amp=0.05, over=1.32, end=1.0)
        lunge *= (1.0 - D.ramp(f, n - 3.5, n - 0.5))
        if stalk:
            p.turn(CHEST, side_ax, 6.0 * stalk)               # low deadpan hunting-pointer crouch
            p.turn(NECK, side_ax, 10.0 * stalk)
            ears(p, perk=1.0 * stalk, back=-10.0 * stalk)     # ears pinned taut forward on target
            wag(p, f, 0.12 * stalk, period=12.0, amp=4.0, lag=0.65, lift=14.0 * stalk)
            if f >= 6:                                        # repressed trigger vibration before lunge!
                feral_shudder(p, f, amp=0.35 * stalk, roll_deg=5.0, jaw_deg=4.0, ear_deg=8.0, seed=1)
        if lunge > 0.08:
            lp = min(1.3, lunge)
            p.turn(SPINE, side_ax, 6.0 * lp)
            p.turn(CHEST, side_ax, 9.0 * lp)
            p.turn(NECK, side_ax, 12.0 * lp)
            p.turn(JAW, side_ax, 34.0 * min(1.0, lp))         # feral wide-open chomp charge!
            D.rage_tremor(p, f, fwd_ax, side_ax, amp=0.65 * min(1.0, lp), torso_deg=6.0, head_deg=2.0, seed=2)
            feral_shudder(p, f, amp=0.75 * min(1.0, lp), roll_deg=10.0, jaw_deg=10.0, ear_deg=22.0, seed=4)
            ears(p, flare=20.0 * min(1.0, lp), back=28.0 * min(1.0, lp))
            wag(p, f, 0.75 * min(1.0, lp), period=9.5, amp=10.0, lag=0.65)
    return ff7_entry(rig, "SLDFANG", 1, action, weapon=K.placed([(0, spot)]),
                     about="deadpan pointer freeze -> explosive feral lunge to the ball")


def fetch_home(rig: K.Rig) -> K.Clip:
    """Entry 4 (shared end of Fetch & Fast Break): landing -> VIOLENT HEAD-SHAKING CHEW-TOY THRASH (f=8..13.5)
    -> abrupt slam-spit drop at drop_at=14 -> good-boy sit with deadpan head-tilt -> FEROCIOUS CELEBRATORY
    BARK-TREMOR (`deadpan_whip` + `rage_tremor` + helicopter tail)!"""
    ff7, _ = rig.ff7("SLDFANG", 4)
    n = len(ff7)
    last = ff7[-1]
    drop_at = n + 2

    def action(p: K.Pose, f: int, n: int) -> None:
        side_ax = p.axis(SIDE)
        up_ax = p.axis(UP)
        fwd_ax = p.axis(FWD)
        g = f - n

        # 1. Landing squash + VIOLENT HEAD-SHAKING CHEW-TOY THRASH while gripping the ball (f=7..13.5)!
        if 7 <= f <= n + 1.5:
            imp = D.window(f, 7.0, n + 1.5, fade_in=1.6, fade_out=1.8)
            p.move(p.axis([0.0, 18.0 * imp, 0.0]))
            p.turn(CHEST, side_ax, 5.0 * imp)
            # Feral chew-toy death-shake: alternating spine/neck/tail/jaw thrash (strictly guarded < 18.5/11.2 deg/f!)
            thrash = D.window(f, 7.5, n + 1.5, fade_in=1.2, fade_out=1.5)
            sgn = 1.0 if (f & 1) == 0 else -1.0
            p.turn(SPINE, up_ax, 12.0 * thrash * sgn)
            p.turn(CHEST, up_ax, 15.0 * thrash * sgn)
            p.turn(NECK, up_ax, 14.0 * thrash * sgn)          # violent chew-toy shake left-right!
            p.turn(HEAD, up_ax, 4.5 * thrash * sgn)
            p.turn(JAW, side_ax, 16.0 * thrash * (0.6 + 0.4 * sgn))
            D.rage_tremor(p, f, fwd_ax, side_ax, amp=0.85 * thrash, torso_deg=7.5, head_deg=2.2, seed=5)
            feral_shudder(p, f, amp=0.95 * thrash, roll_deg=13.0, jaw_deg=12.0, ear_deg=28.0, seed=3)
            helicopter_tail(p, f, thrash, period=7.5, amp=14.0, lag=0.55, lift=14.0 * thrash)
        elif f < 7:
            ears(p, back=28.0, flare=14.0)

        if g < -1:
            if f < 7:
                wag(p, f, D.ramp(f, 3.0, 7.0) * 0.55, period=9.5, amp=9.5, lag=0.65)
            return

        # 2. Abrupt snappy spit-drop right at drop_at (g=2)
        put = D.punch_impact_pulse(g, 2.4, antic_frames=1.6, snap_frames=1.4, settle_frames=3.6,
                                   antic=-0.22, over=1.12)
        p.turn(NECK, side_ax, 20.0 * put)
        p.turn(JAW, side_ax, 24.0 * max(0.0, put))

        # 3. Good-boy sit (g=2.5..9): front paws firmly planted, innocent deadpan head-tilt freeze (g=8..12)
        sit = D.antic_action(g, 2.5, 4.0, 8.2, 11.8, antic=-0.10, over=1.06, end=1.0)
        p.turn(HIPS, side_ax, -26.0 * sit)
        p.turn(CHEST, side_ax, -6.0 * sit)
        p.move(p.axis([0.0, 56.0 * sit, 36.0 * sit]))
        for leg in (HIND_A, HIND_B):
            p.turn(leg[1], side_ax, -42.0 * sit)
            p.turn(leg[2], side_ax, 24.0 * sit)
            p.turn(leg[3], side_ax, 16.0 * sit)
        for leg in (FRONT_A, FRONT_B):                        # front legs brace neatly down onto the floor in sit
            p.turn(leg[1], side_ax, 26.0 * sit)
            p.turn(leg[2], side_ax, -8.0 * sit)

        look = D.ramp(g, 5.0, 8.5, D.ease_out)
        tilt = D.antic_action(g, 5.5, 6.8, 9.5, 11.8, antic=-0.18, over=1.12, end=1.0)
        # 4. ABRUPT FEROCIOUS CELEBRATORY BARK-TREMOR (g=11.5..17.5): ruins the innocent sit with manic rage-joy!
        roar = D.deadpan_whip(g, 11.2, 13.4, 17.5, hold_amp=0.04, over=1.28, end=0.85)
        roar_env = roar * (1.0 - D.ramp(g, 15.8, FETCH_EXTRA - 0.3))
        head_up(p, 0.90 * look, tilt=15.0 * tilt * (1.0 - 0.6 * min(1.0, roar_env)))
        if roar_env > 0.08:
            rp = min(1.25, roar_env)
            bark(p, 0.95 * rp, ear_lag=0.8 * rp, chest=0.9)
            D.rage_tremor(p, f, fwd_ax, side_ax, amp=0.85 * min(1.0, rp), torso_deg=7.5, head_deg=2.2, seed=9)
            feral_shudder(p, f, amp=0.95 * min(1.0, rp), roll_deg=12.0, jaw_deg=14.0, ear_deg=26.0, seed=1)
        else:
            breath = D.breath_wave(g, period=16.0) * look
            p.turn(CHEST, side_ax, -2.5 * breath)
            p.turn(JAW, side_ax, 12.0 * look + 3.0 * breath)
            ears(p, perk=0.88 * look, flare=8.0 * look + 6.0 * max(0.0, -put),
                 back=-16.0 * max(0.0, put), asym=0.95 * tilt)

        # Calm wag during deadpan tilt -> UNHINGED HELICOPTER TAIL during celebratory bark-tremor!
        wag_w = 0.45 + 0.55 * D.ramp(g, 3.0, 7.0)
        if roar_env > 0.15:
            helicopter_tail(p, f, min(1.0, roar_env), period=7.8, amp=13.5, lag=0.60, lift=14.0 * look)
        else:
            wag(p, f, wag_w, period=9.8, amp=11.0, lag=0.65, lift=8.0 * look)

    held = K.held(HEAD, rig.grip(HEAD))
    down = _on_floor(rig, last, ahead=140)
    start: list[np.ndarray] = []

    def track(pose: K.Pose, f: float) -> np.ndarray:
        if f < drop_at:
            return held(pose, f)
        if not start:                                         # let go where his mouth is now
            start.append(held(pose, f))
        return K.drop(start[0], down, 4)(pose, f - drop_at)
    return ff7_entry(rig, "SLDFANG", 4, action, extra=FETCH_EXTRA, weapon=track,
                     about="chew-toy death-shake -> slam-drop -> sit -> ferocious victory bark-tremor")


def fast_break_look(rig: K.Rig) -> Path:
    import air_bud_props as A
    from fs7 import config
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        blob = d.read("MAGIC/SLDFANG.BIN")
    finally:
        d.close()
    scratch, code = A.sldfang_props(blob, [fast_break_hoop(), fast_break_ball(rig)], [],
                                    [A.mesh_bytes(A.basketball()), A.mesh_bytes(A.hoop())],
                                    hold_until=SLD_HOLD_UNTIL)
    clips = {0: dog_clip(lambda f: rig.pose(), 1, rig, about="unplayed (FF7's 48 frames: room for the props)"),
             1: fetch_run(rig), 2: fast_break_dash(rig), 3: fast_break_slam(rig),
             4: fetch_home(rig),
             5: fast_break_run(rig)}
    path = K.write(OUT / "fast-break.json", WHO, "1-1", "SLDFANG", clips=clips, script=FB_SCRIPT.replace(" ", ""),
                   about="Fast Break: dribbles a big basketball up the court and dunks through a framed hoop. "
                         "The 1-1 look carries SLDFANG's props, Fetch's clips (2-1) and Fetch's drop-and-sit camera")
    return _with(path, scratch=scratch, code=code, camera=fetch_camera())


# -- Two-Minute Drill (1-2, Lunatic High: LUNATIC) --------------------------------------------------------------------
#
# Lunatic High: low front close-up on Air Bud (camera 0x56), then climbs to an overhead shot over the party while
# Haste sparkles rise. Here: Coach Air Bud calls the two-minute drill in a real football huddle! A green wooden-framed
# playbook chalkboard (with yellow route arrow & white markers + pigskin football) stands beside him, and three
# sculpted golden-retriever teammates in red, blue, and gold jerseys huddle around him facing inward. He leans over
# the chalkboard barking "Hut! Hut!", scans his squad, leaps up with a booming "BREAK!" bark, and right as camera
# 0x56 climbs overhead the huddle squad bursts forward into hurry-up offense while Air Bud pumps into a fast sprint!

DRILL_FRAMES = 31             # entry 0 clip frames (FF7: 29; +2 frames for huddle call -> BREAK -> hurry-up bounce)
DRILL_HOLD = 10               # camera 0x56 close-up wait extension (15 fps): lets huddle & playbook read before overhead climb
HUDDLE_BREAK = 24             # watchdog count when Air Bud yells BREAK and the squad sprints out of the huddle


def two_minute_drill_clip(rig: K.Rig) -> K.Clip:
    """Entry 0 (31 frames): Coach Air Bud in the huddle calling the two-minute drill — animates the primary
    expressive bones (hips, chest, neck, head, jaw, upper front legs, ear flaps, tail base) while leaving
    micro-joints still so the clip packs cleanly alongside the 3-dog huddle squad in LUNATIC's 3,296 B
    container: crouches over the playbook barking 'Hut! Hut!', scans his huddled teammates left-to-right,
    springs up on a booming 'BREAK!' bark + front-paw hop, then pumps eagerly into Haste!"""
    rest = rig.pose()
    n = DRILL_FRAMES

    def pose(f: int) -> K.Pose:
        p = rest.copy()
        side_ax = p.axis(SIDE)
        up_ax = p.axis(UP)
        fwd_ax = p.axis(FWD)

        def ear_flap(flare: float = 0.0, back: float = 0.0) -> None:
            for sgn, chain in ((1.0, EAR_L), (-1.0, EAR_R)):
                if flare:
                    p.turn(chain[1], fwd_ax, sgn * flare)
                if back:
                    p.turn(chain[1], side_ax, back)

        # 1. Lean low & eager over the playbook chalkboard (f=1..15), barking "Hut! Hut!" (f=2..8, 8..14)
        coach = D.window(f, 1.0, 15.5, fade_in=2.5, fade_out=2.5)
        if coach:
            p.move(p.axis([0.0, 26.0 * coach, 0.0]))
            p.turn(HIPS, side_ax, 12.0 * coach)
            p.turn(CHEST, side_ax, 8.0 * coach)
            p.turn(NECK, up_ax, 14.0 * coach)
            for leg in (FRONT_A, FRONT_B):
                p.turn(leg[1], side_ax, -10.0 * coach)
        h1 = D.antic_pulse(f, 2.0, 3.6, 5.6, 8.2, antic=-0.22, over=0.95)
        h2 = D.antic_pulse(f, 8.0, 9.6, 11.6, 14.4, antic=-0.20, over=1.02)
        hut = h1 + h2
        if abs(hut) > 1e-4:
            kp, kn = max(0.0, hut), min(0.0, hut)
            p.turn(CHEST, side_ax, -6.5 * kp - 4.0 * kn)
            p.turn(NECK, side_ax, -15.0 * kp - 7.0 * kn)
            p.turn(HEAD, side_ax, -6.0 * kp - 3.0 * kn)
            p.turn(JAW, side_ax, 38.0 * kp)
            ear_flap(flare=16.0 * kp, back=16.0 * kp)

        # 2. Scan the three huddled teammates left-to-right (f=13..19)
        scan = D.window(f, 13.0, 19.5, fade_in=2.0, fade_out=2.0)
        if scan:
            sweep = math.sin(math.pi * (f - 13.0) / 3.2)
            p.turn(NECK, up_ax, -24.0 * scan * sweep)
            p.turn(HEAD, up_ax, -10.0 * scan * sweep)
            ear_flap(flare=14.0 * scan)

        # 3. Booming "BREAK! / HIKE!" bark + excited front-paw clap-hop (f=17..24)
        brk = D.antic_pulse(f, 17.5, 19.4, 21.6, 24.8, antic=-0.26, over=1.12)
        if abs(brk) > 1e-4:
            bp, bn = max(0.0, brk), max(0.0, -brk)
            p.move(p.axis([0.0, -42.0 * bp + 16.0 * bn, 0.0]))
            p.turn(HIPS, side_ax, -14.0 * bp + 8.0 * bn)
            p.turn(CHEST, side_ax, -7.0 * bp)
            p.turn(NECK, side_ax, -16.0 * bp + 8.0 * bn)
            p.turn(JAW, side_ax, 40.0 * bp)
            for leg in (FRONT_A, FRONT_B):
                p.turn(leg[1], side_ax, -26.0 * bp + 10.0 * bn)
            ear_flap(flare=24.0 * bp, back=20.0 * bp - 12.0 * bn)

        # 4. Hurry-up offense! Eager rapid front-paw pump & athletic bounce as the squad sprints out (f=24..30)
        hurry = D.window(f, 23.5, n - 1.0, fade_in=1.8, fade_out=2.2)
        if hurry:
            pump = math.sin((f - 23.5) * math.pi / 2.2)
            p.move(p.axis([0.0, -26.0 * hurry * abs(pump), 0.0]))
            p.turn(CHEST, side_ax, 7.0 * hurry * pump)
            p.turn(NECK, side_ax, 10.0 * hurry)
            p.turn(FRONT_A[1], side_ax, -26.0 * hurry * pump)
            p.turn(FRONT_B[1], side_ax, 26.0 * hurry * pump)
            ear_flap(flare=14.0 * hurry, back=24.0 * hurry)

        # Rapid excited tail wag across first 3 tail bones (saves 4 micro tail-tip channels!)
        wag_w = D.window(f, 1.0, n - 1.0, fade_in=3.0, fade_out=3.0)
        for i, bone in enumerate(TAIL[:3]):
            ph = 2.0 * math.pi * (f - i * 0.7) / 8.0
            p.turn(bone, up_ax, 15.0 * wag_w * (0.65 + 0.25 * i) * math.sin(ph))
            p.turn(bone, side_ax, -6.0 * wag_w)
        return p
    return dog_clip(pose, n, rig, about="Two-Minute Drill: barks the play in the huddle, yells BREAK, hurries up")


def playbook_track():
    """Coach Air Bud's football playbook chalkboard & football beside him during the huddle, gone on BREAK."""
    import air_bud_props as A
    t = A.Track()
    rot = (0, -360, 0)                                        # angled squarely toward Air Bud and camera 0x56
    off = (-255, 0, AHEAD * 290)
    t.add(1, 0, rot=rot, off=off, flags=A.CAPTURE)
    t.add(HUDDLE_BREAK - 1, 0, rot=rot, off=off)
    return t


def huddle_track():
    """Three sculpted golden-retriever teammates huddled around Air Bud, then bursting forward into hurry-up
    offense right on BREAK as camera 0x56 climbs overhead (compact 6 steps so both tracks fit in 0x18FF8!)."""
    import air_bud_props as A
    t = A.Track()
    t.add(1, 1, flags=A.CAPTURE)
    t.add(HUDDLE_BREAK - 1, 1)
    # BREAK! Excited hop up together, then rapid bounding sprint forward (-z) across the overhead Haste shot!
    t.add(2, 1, off=(0, -90, AHEAD * 180))
    t.add(3, 1, off=(0, -30, AHEAD * 560))
    t.add(3, 1, off=(0, -75, AHEAD * 1020))
    t.add(4, 1, off=(0, -20, AHEAD * 1580))
    t.add(4, 1, off=(0, -70, AHEAD * 2240))
    return t


def drill_camera() -> list[dict]:
    """Camera 0x56 (Lunatic High's alone): hold the close huddle shot `DRILL_HOLD` frames longer before
    climbing to the overhead shot so the playbook call and BREAK read cleanly across CAMDAT0/1/2."""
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
            out += [
                {"id": 0x56, "script": 0, "offset": o, "old": "0a", "new": f"{0x0A + DRILL_HOLD:02x}", "file": name},
                {"id": 0x56, "script": 1, "offset": 10, "old": "30", "new": f"{0x30 + DRILL_HOLD:02x}", "file": name},
            ]
    finally:
        d.close()
    return out


def two_minute_drill_look(rig: K.Rig) -> Path:
    import air_bud_props as A
    from fs7 import config
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        blob = d.read("MAGIC/LUNATIC.BIN")
    finally:
        d.close()
    meshes, scratch, code, room = A.lunatic_props(
        blob, [playbook_track(), huddle_track()],
        A.mesh_bytes(A.playbook()), A.mesh_bytes(A.huddle_squad()),
    )
    print("LUNATIC room left", room)
    path = K.write(OUT / "two-minute-drill.json", WHO, "1-2", "LUNATIC",
                   clips={0: two_minute_drill_clip(rig)}, meshes=meshes,
                   about="Two-Minute Drill: Coach Air Bud calls the play at his chalkboard in a 4-dog huddle; "
                         "on BREAK the squad sprints into hurry-up offense as Haste hits")
    return _with(path, scratch=scratch, code=code, camera=drill_camera())


# -- Zoomies (3-1, Howling Moon: HMOON) ---------------------------------------------------------------------------------
#
# Howling Moon: a close shot of him crouched at home (entry 0, 21 frames), then he leaps high in front of the moon and
# howls on his hind legs (entry 1, 45 frames: up to 2,250 over the floor and down again by frame 36), and lands in a
# ring of dust; Berserk and Haste. Here: the play bow (front down, rump up, tail going), then the zoomies: he goes up
# in front of the moon spinning round and round, legs going like mad, lands, and tears round his spot in circles,
# leaning into the turns, twice, before he skids to a stop, panting (the camera waits on its last shot while the clip
# runs on). FF7's moon stays.

ZOOM_EXTRA = 30               # clip frames of circles on the ground after FF7's landing
ZOOM_R = 300                  # the circle's radius
ZOOM_LAND = 36                # entry 1's landing frame (FF7's)


def play_bow(rig: K.Rig) -> K.Clip:
    """Entry 0 (3-1 Zoomies): MAXIMUM UNHINGED DOG CHAOS! Eerie ~1-second deadpan play-bow freeze (f=0..13)
    with creepy locked stare -> ABRUPT 0-TO-100 FERAL DETONATION (`deadpan_whip` + `rage_tremor` + wild
    helicopter tail + frantic front-paw stomp shudder) launching straight into orbital zoomies!"""
    def action(p: K.Pose, f: int, n: int) -> None:
        side_ax = p.axis(SIDE)
        fwd_ax = p.axis(FWD)
        # Snap fast into ultra-low deadpan play-bow (f=0..4.5) and hold eerily still through f=12.5!
        bow = D.antic_action(f, 0.5, 2.2, 5.2, 8.0, antic=-0.12, over=1.08, end=1.0)
        # Abrupt 0-to-100 feral trigger detonation at f=12.5!
        det = D.deadpan_whip(f, 12.2, 15.0, n - 0.5, hold_amp=0.05, over=1.35, end=1.18)
        creep = 0.04 * math.sin(f * 0.9)                      # tiny predatory breath so st=0 during deadpan freeze!
        p.turn(HIPS, side_ax, 21.0 * bow + 2.0 * creep)       # chest plastered low, rump sky-high!
        p.turn(SPINE, side_ax, -11.0 * bow)
        p.turn(CHEST, side_ax, -7.0 * bow + 2.0 * creep)
        p.move(p.axis([0.0, 38.0 * bow - 18.0 * max(0.0, det - 0.1), 0.0]))
        for leg in (FRONT_A, FRONT_B):
            p.turn(leg[1], side_ax, -12.0 * bow)
            p.turn(leg[2], side_ax, 18.0 * bow)
        head_up(p, 0.92 * bow, tilt=12.0 * bow * (1.0 - 0.5 * min(1.0, det)))

        if det > 0.12:
            dp = min(1.25, det)
            # Lift front end off the floor into a manic air-patter scramble so front paws never skate!
            p.move(p.axis([0.0, -30.0 * min(1.0, dp), 0.0]))
            for leg in (FRONT_A, FRONT_B):
                p.turn(leg[3], side_ax, -22.0 * min(1.0, dp))
            p.turn(JAW, side_ax, 34.0 * min(1.0, dp))         # manic wide-open zoomies grin-bark!
            D.rage_tremor(p, f, fwd_ax, side_ax, amp=0.60 * min(1.0, dp), torso_deg=5.0, head_deg=1.8, seed=2)
            feral_shudder(p, f, amp=0.80 * min(1.0, dp), roll_deg=11.0, jaw_deg=12.0, ear_deg=28.0,
                          paw_deg=14.0, seed=4)
            helicopter_tail(p, f, min(1.0, dp), period=8.0, amp=13.0, lag=0.60, lift=20.0 * bow)
        else:
            # Eerie deadpan pointer freeze: ramrod-stiff cocked ear & barely-twitching tail tip!
            p.turn(JAW, side_ax, 6.0 * bow)
            ears(p, perk=0.95 * bow, asym=0.75 * bow)
            wag(p, f, 0.14 * bow, period=12.0, amp=5.0, lag=0.65, lift=18.0 * bow)
    return ff7_entry(rig, "HMOON", 0, action, about="deadpan play-bow freeze -> 0-to-100 feral zoomies trigger")


def _gentle_turn(u: float, r: float = 0.14) -> float:
    """Smooth C1 trapezoid-velocity S-curve on [0, 1] with max slope 1/(1 - r) (~1.16 at r=0.14),
    giving smooth acceleration/deceleration on 720-deg spins & zoomies laps without exceeding 40 deg/f."""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    v = 1.0 / (1.0 - r)
    if u < r:
        return 0.5 * v * (u * u) / r
    if u > 1.0 - r:
        d = 1.0 - u
        return 1.0 - 0.5 * v * (d * d) / r
    return 0.5 * v * r + v * (u - r)


def zoomies(rig: K.Rig) -> K.Clip:
    """Entry 1 (3-1 Zoomies): MAXIMUM UNHINGED DOG CHAOS! Feral 720-deg orbital moon spin-out (`cursed_spasm`
    + `rage_tremor` + blurred scrambling legs + wild helicopter tail) -> landing wobble recoil -> two ABSURD
    -28-deg motorcycle-banked frantic skidding laps -> violent drift-brake skid-out & deranged panting tremor!"""
    ff7, _ = rig.ff7("HMOON", 1)
    n = len(ff7)
    rest = rig.pose()
    home = ff7[-1]
    centre = home.root + np.array([ZOOM_R, 0.0, 0.0])

    def pose(f: int) -> K.Pose:
        if f < n:
            p = ff7[f].copy()
            side_ax = p.axis(SIDE)
            fwd_ax = p.axis(FWD)
            air = D.window(f, 1.5, 33.0, fade_in=3.2, fade_out=5.5)
            if air:                                           # FERAL 720-DEG ORBITAL SPIN-OUT!
                turn = 720.0 * _gentle_turn((f - 2.5) / 29.0, r=0.16)
                p.spin(0, K.axis_angle(UP, turn))
                scr = quad_gallop(rest, f / 5.4, amp=1.10, tuck=0.30, spread=1.08)
                for b in LEGS:
                    p.local[b] = K.slerp(p.local[b], scr.local[b], air)
                head_up(p, 0.55 * air)
                p.turn(JAW, side_ax, 32.0 * air)
                D.cursed_spasm(p, f, fwd_ax, side_ax, amp=0.72 * air, freq=1.85, head_deg=2.4)
                D.rage_tremor(p, f, fwd_ax, side_ax, amp=0.55 * air, torso_deg=5.5, head_deg=1.8, seed=1)
                ears(p, flare=36.0 * air, back=28.0 * air, asym=0.6 * air * math.sin(f * 1.4))
                helicopter_tail(p, f, air, period=7.2, amp=16.0, lag=0.55, lift=10.0 * air)
            else:
                wag(p, f, 0.85, period=9.0, amp=11.0, lag=0.65, lift=10.0)
            # Landing impact ear-slap + wobbly recovery (keeps FF7's landing legs untouched so sk stays ~5!)
            if ZOOM_LAND - 1 <= f <= ZOOM_LAND + 5:
                sq = D.window(f, ZOOM_LAND - 1.0, ZOOM_LAND + 5.0, fade_in=1.4, fade_out=3.0)
                sq_lag = D.window(f - 1.2, ZOOM_LAND - 1.0, ZOOM_LAND + 5.0, fade_in=1.4, fade_out=3.0)
                p.turn(NECK, side_ax, 12.0 * sq)
                p.turn(HEAD, side_ax, 7.0 * sq)
                ears(p, flare=22.0 * sq_lag, back=-32.0 * sq_lag)
            if f >= n - 4:
                launch = D.ramp(f, n - 4.0, n - 0.5)
                p.turn(NECK, p.axis(UP), 16.0 * launch)
                feral_shudder(p, f, amp=0.6 * launch, roll_deg=8.0, jaw_deg=10.0, ear_deg=16.0, seed=3)
            return p

        g = f - n
        # Two INSANE frantic zoomies laps (bone 0 stays < 37 deg/f) -> violent braking skid-out!
        lap = D.window(g, -1.5, ZOOM_EXTRA - 3.5, fade_in=2.4, fade_out=4.5)
        prog = _gentle_turn(g / (ZOOM_EXTRA - 4.5), r=0.14)
        theta = math.pi + 4.0 * math.pi * prog
        at = centre + ZOOM_R * np.array([math.cos(theta), 0.0, math.sin(theta)])
        tangent = K.unit(np.array([-math.sin(theta), 0.0, math.cos(theta)]))

        # Hyper-speed 5-frame airborne bounding strides (paws clear floor -> near-zero grounded skate!)
        bound_pose = quad_gallop(rest, g / 5.2, amp=1.08, tuck=0.48, spread=1.02)
        p = K.blend(home, bound_pose, lap)
        p.root = home.root * (1.0 - lap) + at * lap
        bound_y = -156.0 - 44.0 * math.sin(2.0 * math.pi * g / 5.2)
        p.root[1] = home.root[1] + bound_y * lap

        p.spin(0, K.slerp(np.eye(3), K.between(FWD, tangent), lap))
        fwd_ax = p.axis(FWD)
        up_ax = p.axis(UP)
        side_ax = p.axis(SIDE)

        # ABSURD -27-deg motorcycle bank into the turn + chaotic body spasm + peering manic into the circle!
        p.turn(0, fwd_ax, -27.0 * lap)
        p.turn(HIND_A[3], side_ax, -22.0 * lap)               # inside paws tucked clear of dirt in extreme bank
        p.turn(FRONT_A[3], side_ax, -16.0 * lap)
        p.turn(SPINE, up_ax, 10.0 * lap)
        p.turn(CHEST, up_ax, 13.0 * lap)
        p.turn(NECK, up_ax, 22.0 * lap)
        p.turn(HEAD, up_ax, 9.0 * lap)
        p.turn(JAW, side_ax, 28.0 * lap)
        if lap > 0.2:
            D.cursed_spasm(p, g, fwd_ax, side_ax, amp=0.48 * lap, freq=1.9, head_deg=2.0)
            feral_shudder(p, g, amp=0.65 * lap, roll_deg=9.0, jaw_deg=10.0, ear_deg=18.0, seed=6)

        # VIOLENT SKID-STOP RECOIL (g=22.5..28) + deranged hyperventilating panting tremor (g=24..29)!
        brake = D.window(g, 22.5, ZOOM_EXTRA - 1.5, fade_in=1.6, fade_out=2.8)
        if brake:
            dog_tumble_recoil(p, g, 22.5, 5.8, back_deg=22.0, twist_deg=14.0, paw_flail=0.0, ear_slap=26.0)
            p.turn(HIPS, side_ax, -14.0 * brake)
            p.move(p.axis([0.0, 14.0 * brake, 0.0]))
        stop = D.ramp(g, ZOOM_EXTRA - 6.0, ZOOM_EXTRA - 1.5)
        pant = 0.55 + 0.45 * math.sin(g * math.pi / 1.8)
        p.turn(CHEST, side_ax, -5.0 * stop * pant)
        p.turn(JAW, side_ax, 30.0 * stop * pant)
        if stop > 0.15:
            D.rage_tremor(p, f, fwd_ax, side_ax, amp=0.55 * stop, torso_deg=4.5, head_deg=1.6, seed=8)

        ears(p, perk=0.5 * stop,
             flare=34.0 * lap + 18.0 * brake + 10.0 * stop * pant,
             back=32.0 * lap - 28.0 * brake,
             asym=-0.85 * lap)

        # WILD HELICOPTER TAIL propeller all the way through the laps, winding down in the panting finish!
        helicopter_tail(p, f, 0.85 * lap + 0.65 * stop, period=7.4, amp=15.0, lag=0.56,
                        lift=10.0 * (1.0 - 0.5 * lap) + 12.0 * stop)
        return p
    return dog_clip(pose, n + ZOOM_EXTRA, rig, about="feral 720-deg moon spin-out -> frantic skidding zoomies laps")


def zoomies_look(rig: K.Rig) -> Path:
    return K.write(OUT / "zoomies.json", WHO, "3-1", "HMOON", clips={0: play_bow(rig), 1: zoomies(rig)},
                   about="Zoomies: deadpan play-bow freeze; feral moon spin-out; manic helicopter-tail skidding laps")


# -- Spikes Back (2-2, Stardust Ray: SDUST) -----------------------------------------------------------------------------
#
# Stardust Ray: he crouches in the dark (entry 0, 29 frames), springs up (entry 1, 13 frames), the night sky fills with
# stars that rain on every foe (the sheet's star and glow balls, additive on the black), he lands (entry 2, 8 frames)
# and the camera holds a wide shot. Here the stars are volleyballs: he coils, springs up and spikes (the head and the
# front paws come down hard together at the top), volleyballs rain on every foe, he lands and bounces on his front
# feet, tail going: spikes back. FF7's meshes (the streak, the floor glow) stay.

SPIKE_AT = 6                  # entry 1 frame of the spike (the top of the spring)
SPIKE_EXTRA = 16              # clip frames past FF7's landing: the celebration in the wide shot


def spikes_back(rig: K.Rig) -> dict[int, K.Clip]:
    def coil(p: K.Pose, f: int, n: int) -> None:
        """Focused predator hind-leg crouch coil -> critical-mass pre-launch vibration tremor!"""
        side_ax = p.axis(SIDE)
        fwd_ax = p.axis(FWD)
        c = D.antic_action(f, 3.0, 7.0, 18.0, n - 1.0, antic=-0.10, over=1.08, end=1.0)
        cp = max(0.0, c)
        p.move(p.axis([0.0, 36.0 * cp, 0.0]))
        p.turn(HIPS, side_ax, -11.0 * cp)
        p.turn(SPINE, side_ax, 6.0 * cp)
        p.turn(CHEST, side_ax, 7.0 * cp)
        for leg in (HIND_A, HIND_B):
            p.turn(leg[1], side_ax, -18.0 * cp)
            p.turn(leg[2], side_ax, 20.0 * cp)
        head_up(p, 0.88 * cp)
        # Critical-mass launch vibration building over f=17..28 right before rocket launch!
        charge = D.ramp(f, 16.0, 25.0)
        if charge > 0.05:
            D.rage_tremor(p, f, fwd_ax, side_ax, amp=0.55 * charge, torso_deg=3.0, head_deg=1.4, seed=2)
            feral_shudder(p, f, amp=0.65 * charge, roll_deg=7.0, jaw_deg=12.0, ear_deg=14.0, seed=5)
        twitch = 0.5 + 0.5 * math.sin(f * math.pi / 4.0)
        ears(p, perk=0.95 * cp, flare=8.0 * cp * twitch)
        wag(p, f, 0.65 * cp, period=10.5, amp=8.5, lag=0.65, lift=12.0 * cp)

    def spring(p: K.Pose, f: int, n: int) -> None:
        """EXPLOSIVE -250u ROCKET LAUNCH & VIOLENT MID-AIR BODY/TAIL WHIP SPIKE (`punch_impact_pulse`)!"""
        side_ax = p.axis(SIDE)
        fwd_ax = p.axis(FWD)
        u_air = f / max(n - 1.0, 1.0)
        air = (math.sin(math.pi * u_air) ** 1.15) if 0.0 < u_air < 1.0 else 0.0
        p.move(p.axis([0.0, -250.0 * air, 0.0]))

        # Scorpion-arch ascent -> BLISTERING 2-FRAME MID-AIR JACKKNIFE + TAIL-WHIP SPIKE right on SPIKE_AT=6!
        reach = D.ramp(f, 0.0, SPIKE_AT - 1.5, D.ease_out) * (1.0 - D.ramp(f, SPIKE_AT - 1.0, SPIKE_AT + 1.0))
        hit = D.punch_impact_pulse(f, SPIKE_AT, antic_frames=3.0, snap_frames=1.8, settle_frames=6.0,
                                   antic=-0.46, over=1.35)
        hit_lag = max(0.0, D.punch_impact_pulse(f - 1.3, SPIKE_AT, 3.0, 1.8, 6.0, -0.46, 1.35))
        hp = max(0.0, hit)

        p.turn(HIPS, side_ax, -18.0 * reach + 12.0 * hp)
        p.turn(SPINE, side_ax, -14.0 * reach + 14.0 * hp)
        p.turn(CHEST, side_ax, -15.0 * reach + 20.0 * hp)
        head_up(p, 0.95 * reach)
        p.turn(NECK, side_ax, 28.0 * hp)                      # violent downward spike slam!
        p.turn(HEAD, side_ax, 10.0 * hp)
        p.turn(JAW, side_ax, 34.0 * hp)

        for leg in (FRONT_A, FRONT_B):                        # front paws cock sky-high then meteor-slam down!
            p.turn(leg[1], side_ax, -48.0 * reach + 28.0 * hp)
            p.turn(leg[2], side_ax, -16.0 * reach + 18.0 * hp)
            p.turn(leg[3], side_ax, 22.0 * hp)
        for leg in (HIND_A, HIND_B):
            p.turn(leg[1], side_ax, 26.0 * air)
            p.turn(leg[2], side_ax, -12.0 * air)

        # Violent mid-air impact shudder on the volleyball crack + scorpion tail whip overhead!
        if 5 <= f <= 9:
            sh = D.window(f, 4.8, 9.5, fade_in=1.0, fade_out=2.2)
            D.rage_tremor(p, f, fwd_ax, side_ax, amp=0.75 * sh, torso_deg=6.0, head_deg=2.0, seed=4)
            feral_shudder(p, f, amp=0.8 * sh, roll_deg=11.0, jaw_deg=10.0, ear_deg=22.0, seed=6)
        # Scorpion tail whip: cocks HIGH up on reach, then whips forward-down with the spike!
        for i, bone in enumerate(TAIL[:4]):
            p.turn(bone, side_ax, (-16.0 * reach + 22.0 * hp) * (0.45 + 0.12 * i))
        wag(p, f, 0.75 * air, period=9.5, amp=10.0, lag=0.65)
        ears(p, flare=24.0 * hit_lag + 16.0 * air, back=32.0 * air - 38.0 * hit_lag)

    def land(p: K.Pose, f: int, n: int) -> None:
        """Chaotic slapstick crash-land tumble recoil -> snappy recovery -> manic celebration hops & victory bark!"""
        side_ax = p.axis(SIDE)
        fwd_ax = p.axis(FWD)
        total = n + SPIKE_EXTRA

        # 1. Hard crash-land squash + CHAOTIC WOBBLY TUMBLE-LAND RECOIL (f=0..10)
        if f < 10.5:
            imp = (math.sin(math.pi * f / 6.0) ** 1.25) if 0 < f < 6.0 else 0.0
            imp_lag = (math.sin(math.pi * (f - 1.1) / 6.0) ** 1.25) if 1.1 < f < 7.1 else 0.0
            p.move(p.axis([0.0, 26.0 * imp, 0.0]))
            p.turn(CHEST, side_ax, 8.0 * imp)
            p.turn(HIPS, side_ax, 5.0 * imp)
            # Off-balance slapstick left-right tumble wobble as he catches himself!
            dog_tumble_recoil(p, f, 1.6, 8.2, back_deg=7.5, twist_deg=8.0, paw_flail=0.0, ear_slap=22.0)
            p.turn(CHEST, fwd_ax, 10.0 * imp * math.sin(f * 1.05))
            ears(p, flare=22.0 * imp_lag, back=-32.0 * imp_lag)

        # 2. Snappy deadpan shake-off -> manic celebratory front-paw hops + victorious bark-tremor (f=8..23)
        g = f - n
        h1 = D.antic_pulse(g, -0.5, 2.2, 5.2, 9.0, antic=-0.22, over=0.98)
        h2 = D.antic_pulse(g, 7.8, 10.4, 12.6, SPIKE_EXTRA - 0.6, antic=-0.16, over=0.78)
        h_lag = (max(0.0, D.antic_pulse(g - 1.4, -0.5, 2.2, 5.2, 9.0, antic=-0.22, over=0.98))
                 + max(0.0, D.antic_pulse(g - 1.4, 7.8, 10.4, 12.6, SPIKE_EXTRA - 0.6, antic=-0.16, over=0.78)))
        hop = h1 + h2
        if abs(hop) > 1e-4 or h_lag > 1e-4:
            hp, hn = max(0.0, hop), max(0.0, -hop)
            p.turn(HIPS, side_ax, -10.5 * hp + 6.5 * hn)
            p.turn(CHEST, side_ax, -5.0 * hp + 4.0 * hn)
            p.move(p.axis([0.0, -34.0 * hp + 14.0 * hn, 0.0]))
            for leg in (FRONT_A, FRONT_B):
                p.turn(leg[1], side_ax, -20.0 * hp + 10.0 * hn)
                p.turn(leg[2], side_ax, 24.0 * hp + 12.0 * hn)
                p.turn(leg[3], side_ax, -18.0 * hp)
            if hp > 0.25:
                feral_shudder(p, f, amp=0.50 * hp, roll_deg=5.5, jaw_deg=8.0, ear_deg=18.0, seed=1)
            ears(p, perk=0.6 * hp, flare=20.0 * h_lag, back=14.0 * hp - 16.0 * hn - 12.0 * h_lag)

        vic = D.punch_impact_pulse(g, 6.6, antic_frames=2.2, snap_frames=2.4, settle_frames=4.4,
                                   antic=-0.14, over=0.95)
        vic_lag = max(0.0, D.punch_impact_pulse(g - 1.3, 6.6, 2.2, 2.4, 4.4, -0.14, 0.95))
        if abs(vic) > 1e-4 or vic_lag > 1e-4:
            bark(p, vic, ear_lag=vic_lag, chest=0.45)

        wag_env = D.window(f, 0.5, total - 1.0, fade_in=4.5, fade_out=4.0)
        wag(p, f, wag_env, period=11.0, amp=9.5, lag=0.65, lift=14.0 * wag_env)

    return {0: ff7_entry(rig, "SDUST", 0, coil, about="predator crouch -> critical-mass launch tremor"),
            1: ff7_entry(rig, "SDUST", 1, spring, about="rocket launch & violent mid-air body/tail whip spike"),
            2: ff7_entry(rig, "SDUST", 2, land, extra=SPIKE_EXTRA, about="tumble-land recoil -> manic victory hops")}


# SDUST's palette entries 1-15 for rows 0-2 (air_bud.toml): drawn additively over the black sky, so the balls are
# light, not paint, and kept under full white (dozens overlap: T375's feathers burned the screen at white); entries 3, 9
# and 15 also dot the night sky (as Lil Jerry's T391 palette kept them).
VOLLEY_SKY = [(170, 168, 156), (118, 102, 38), (150, 150, 150), (38, 62, 126), (84, 82, 76), (72, 70, 66),
              (140, 120, 90), (26, 26, 24), (40, 40, 60), (36, 34, 30), (24, 24, 22), (16, 16, 14), (10, 10, 9),
              (5, 5, 4), (0, 0, 33)]   # 1 the rim, 2 the yellow panel, 4 the blue one, 5 the white leather (dim:
#   a full-white ball burned the screen where dozens overlap), 8 the seams


def volleyball_sheet(path: Path) -> Path:
    """SDUST.BIN's sprite cells (paste at 0,0, 96 x 96): the big star of every sparkle is a volleyball (white, with a
    yellow and a blue panel and the seams between), the two glow balls (the hit flashes) small volleyballs."""
    from PIL import Image, ImageDraw
    s = 8
    big = Image.new("L", (96 * s, 96 * s), 0)
    d = ImageDraw.Draw(big)

    def ball(cx: float, cy: float, r: float) -> None:
        box = [(cx - r) * s, (cy - r) * s, (cx + r) * s, (cy + r) * s]
        d.ellipse(box, fill=5)                                # the white leather
        d.pieslice(box, 200, 290, fill=2)                     # a yellow panel
        d.pieslice(box, 20, 110, fill=4)                      # a blue panel
        w = max(1, int(r / 9 * s))
        for a0, a1, k in ((-60, 60, .55), (120, 240, .55), (30, 150, .6)):   # the seams: curved
            arc = [(cx - r * k * 2) * s, (cy - r * k * 2) * s, (cx + r * k * 2) * s, (cy + r * k * 2) * s]
            d.arc(arc, a0, a1, fill=8, width=w)
        d.ellipse(box, outline=1, width=w)
    ball(32, 32, 27)
    ball(80, 16, 13)
    ball(16, 80, 13)
    idx = np.asarray(big.resize((96, 96), Image.NEAREST)).copy()
    from PIL import Image as _I
    im = _I.fromarray(idx.astype(np.uint8), "P")
    im.putpalette([0, 0, 0] + [v for c in VOLLEY_SKY for v in c] + [0] * 3 * (255 - len(VOLLEY_SKY)))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def spikes_back_look(rig: K.Rig) -> Path:
    volleyball_sheet(OUT / "volleyballs.png")
    return K.write(OUT / "spikes-back.json", WHO, "2-2", "SDUST", clips=spikes_back(rig),
                   about="Spikes Back: springs up and spikes; volleyballs rain on every foe; lands bouncing")


# -- the look files -----------------------------------------------------------------------------------------------------

def _with(path: Path, **keys) -> Path:
    """Add keys (`camera`, `code`, `scratch`) to a written look, in snap_kit.write's layout."""
    data = json.loads(path.read_text())
    data.update(keys)
    path.write_text(json.dumps(data, separators=(",", ":")).replace("],[", "],\n[") + "\n")
    return path


def grand_slam_look(rig: K.Rig) -> Path:
    import air_bud_props as A
    from fs7 import config
    from fs7.disc import Disc
    home_run_sign(OUT / "home-run.png")
    baseball(OUT / "baseball.png")
    d = Disc.open(config.base_bin(1))
    try:
        erave = d.read("MAGIC/ERAVE.BIN")
    finally:
        d.close()
    scratch, bat_code = A.erave_props(erave, grand_slam_bat(), A.mesh_bytes(A.baseball_bat()))
    path = K.write(OUT / "grand-slam.json", WHO, "3-2", "ERAVE", clips=grand_slam(rig),
                   meshes={GROUND: K.mesh_json(umpire_mesh(), note="Kramer the umpire: SAFE!")},
                   about="Grand Slam: wooden baseball bat in his jaws, rounds the bases through five foes; "
                         "baseballs, HOME RUN, Kramer calls him safe; slides into home")
    return _with(path, scratch=scratch, code=GROUND_SOLID + bat_code)


def looks() -> list[Path]:
    rig = K.Rig.party("RED13")
    return [air_buddies(rig), grand_slam_look(rig), fast_break_look(rig), two_minute_drill_look(rig),
            zoomies_look(rig), spikes_back_look(rig)]


# -- motion check (T391's, for the dog: Mikola 2026-11-18, "make sure they are smooth") -------------------------------

def _jumps(frames) -> np.ndarray:
    """Degrees each bone turns from frame to frame: (frames - 1, bones)."""
    from fs7 import battlemodel as bm
    mats = [[bm.rotation(r) for r in rots] for rots in frames]
    return np.array([[math.degrees(math.acos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))) for a, b in zip(m0, m1)]
                     for m0, m1 in zip(mats, mats[1:])])


def motion_report(path: Path, limit: float = 40.0) -> list[str]:
    """Every clip of a look (container entries and model slots): the frames where a bone turns more than `limit`
    degrees in one frame (15 a second) and more than FF7's own clip in that entry ever turns that bone (+5)."""
    from fs7 import config, snapkit, snaps
    from fs7.disc import Disc
    data = json.loads(Path(path).read_text())
    d = Disc.open(config.base_bin(1))
    try:
        pack = snapkit.pack_of(data["effect"], d.read(f"MAGIC/{data['effect']}.BIN"), snaps.tracks_of(WHO))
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
            if ff7 is None or len(ff7.frames) < 2:      # a new entry: against the file's own clips
                base = np.max([_jumps([r for _, r in a.frames]).max(0) for a in pack.body.values() if len(a.frames) > 1], 0)
            else:
                base = _jumps([rots for _, rots in ff7.frames]).max(0)
            over = (mine > limit) & (mine > base[None, :] + 5)
            if over.any():
                f, b = np.unravel_index(np.argmax(np.where(over, mine, 0)), mine.shape)
                out.append(f"{kind} {k} ({len(rows)} frames): {int(over.sum())} bone-frames over {limit:.0f} degrees "
                           f"and FF7's own; worst {mine[f, b]:.0f} (bone {b}, frame {f + 1})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="the motion check of every look in mod/limits/air_bud/")
    a = ap.parse_args()
    if a.check:
        bad = [f"{p.name}: {line}" for p in sorted(OUT.glob("[!.]*.json")) for line in motion_report(p)]
        print("\n".join(bad) or "smooth")
        raise SystemExit(1 if bad else 0)
    for path in looks():
        print(path.relative_to(ROOT), path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
