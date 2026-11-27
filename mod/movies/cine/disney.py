"""Disney animation principles for Cine cuts (`import disney`).

Every helper builds on `tools/cine/stage.py`'s opt-in layering (`Actor.layer`, `Actor.root_layer`,
`Actor.overlap`, `Actor.squash`) and evaluates BEFORE IK (`reach`/`aim`), so hand grips, foot
contacts, and held props keep their exact world alignment while bodies gain:

  - Moving holds, multi-harmonic breathing, and contrapposto weight shift (`alive`)
  - Follow-through & overlapping action / successive breaking of joints (`overlap`)
  - Speech-synced anticipation inhales and upper-body phrase accents (`speak_act`)
  - Four-phase bipedal walks and grounded stepping (`walk_cycle`, `walk_layer`, `step_back`)
  - Reactive vehicle / wheelchair inertia (`ride_physics`)
  - Staggered limb flail, zero-G drift, comic double-takes, and damped impact recoils
    (`flail`, `weightless_drift`, `double_take`, `impulse`)

Pure Python (no `bpy` dependency at import time) so fast unit tests can verify every curve outside
Blender. All frame timings assume Cine's 15 fps movie clock.
"""
import math
import random

# ---- overlap presets (lag in frames at 15 fps) ------------------------------------------------

OVERLAP_PRESETS = {
    "natural": (
        {"spine": 0.4, "chest": 0.85, "neck": 1.4, "head": 2.0,
         "shoulder": 0.9, "upper_arm": 1.4, "forearm": 2.1, "hand": 2.8, "fingers": 3.2,
         "thigh": 0.4, "shin": 1.0, "foot": 1.6},
        0.08,
    ),
    "snappy": (
        {"spine": 0.3, "chest": 0.65, "neck": 1.1, "head": 1.6,
         "shoulder": 0.7, "upper_arm": 1.2, "forearm": 1.8, "hand": 2.4, "fingers": 2.9,
         "thigh": 0.35, "shin": 0.9, "foot": 1.4},
        0.12,
    ),
    "heavy": (
        {"spine": 0.55, "chest": 1.2, "neck": 1.9, "head": 2.6,
         "shoulder": 1.2, "upper_arm": 1.8, "forearm": 2.6, "hand": 3.3, "fingers": 3.8,
         "thigh": 0.55, "shin": 1.3, "foot": 2.0},
        0.06,
    ),
    "solemn": (
        {"spine": 0.5, "chest": 1.0, "neck": 1.7, "head": 2.4,
         "shoulder": 1.0, "upper_arm": 1.6, "forearm": 2.4, "hand": 3.1, "fingers": 3.6},
        0.04,
    ),
    "limp": (
        {"spine": 0.65, "chest": 1.4, "neck": 2.2, "head": 3.1,
         "shoulder": 1.3, "upper_arm": 2.1, "forearm": 3.1, "hand": 4.0, "fingers": 4.6,
         "thigh": 0.75, "shin": 1.8, "foot": 2.8},
        0.03,
    ),
}

_GROUPS = {
    "arms": ("shoulder", "upper_arm", "forearm", "hand", "fingers"),
    "arm.L": ("shoulder.L", "upper_arm.L", "forearm.L", "hand.L", "fingers.L"),
    "arm.R": ("shoulder.R", "upper_arm.R", "forearm.R", "hand.R", "fingers.R"),
    "legs": ("thigh", "shin", "foot"),
    "leg.L": ("thigh.L", "shin.L", "foot.L"),
    "leg.R": ("thigh.R", "shin.R", "foot.R"),
    "head": ("neck", "head"),
    "torso": ("spine", "chest"),
}


def overlap_delays(preset="natural", scale=1.0, exclude=()):
    """Resolve a preset into `{bone_or_family: float_frames}` with exclusions applied."""
    base, default_spring = OVERLAP_PRESETS[preset]
    skip = set()
    for item in exclude:
        if item in _GROUPS:
            skip.update(_GROUPS[item])
        else:
            skip.add(item)
    out = {}
    for k, d in base.items():
        if k in skip:
            continue
        # If one side of a mirrored family is excluded, expand the other side explicitly
        if f"{k}.L" in skip and f"{k}.R" not in skip:
            out[f"{k}.R"] = d * scale
        elif f"{k}.R" in skip and f"{k}.L" not in skip:
            out[f"{k}.L"] = d * scale
        elif f"{k}.L" in skip and f"{k}.R" in skip:
            continue
        else:
            out[k] = d * scale
    return out, default_spring


def overlap(actor, preset="natural", scale=1.0, spring=None, exclude=(), first=None, last=None, fade=0.0):
    """Apply successive-breaking-of-joints follow-through & overlapping action to `actor`."""
    delays, default_spring = overlap_delays(preset, scale=scale, exclude=exclude)
    actor.overlap(delays, spring=default_spring if spring is None else spring, first=first, last=last, fade=fade)
    return actor


# ---- organic breathing, moving holds, contrapposto --------------------------------------------

# period (frames at 15 fps), chest pitch amp, shoulder lift, sway period, sway amp, head micro-nod/yaw
STYLES = {
    "natural":   dict(b_per=54.0, chest=1.35, sh_z=1.1, sh_y=0.75, s_per=98.0, sway=1.15, head=1.1, shift=0.003, arm=1.0),
    "jerry":     dict(b_per=50.0, chest=1.50, sh_z=1.3, sh_y=0.90, s_per=86.0, sway=1.45, head=1.5, shift=0.004, arm=1.3),
    "elaine":    dict(b_per=46.0, chest=1.55, sh_z=1.35, sh_y=0.95, s_per=80.0, sway=1.65, head=1.6, shift=0.0045, arm=1.4),
    "george":    dict(b_per=36.0, chest=1.80, sh_z=1.8, sh_y=1.10, s_per=66.0, sway=1.55, head=1.8, shift=0.004, arm=1.6),
    "kramer":    dict(b_per=48.0, chest=1.95, sh_z=1.7, sh_y=1.25, s_per=74.0, sway=2.20, head=2.0, shift=0.006, arm=2.1),
    "newman":    dict(b_per=64.0, chest=2.10, sh_z=1.7, sh_y=1.15, s_per=112.0, sway=1.25, head=1.3, shift=0.0035, arm=1.2),
    "susan":     dict(b_per=70.0, chest=1.10, sh_z=0.75, sh_y=0.55, s_per=132.0, sway=0.65, head=0.8, shift=0.0015, arm=0.75),
    "solemn":    dict(b_per=74.0, chest=1.00, sh_z=0.70, sh_y=0.50, s_per=138.0, sway=0.60, head=0.75, shift=0.0015, arm=0.65),
    "frank":     dict(b_per=56.0, chest=1.85, sh_z=1.5, sh_y=1.00, s_per=96.0, sway=1.35, head=1.35, shift=0.0035, arm=1.25),
    "peterman":  dict(b_per=66.0, chest=1.20, sh_z=0.85, sh_y=0.60, s_per=122.0, sway=0.80, head=0.95, shift=0.002, arm=0.8),
    "anxious":   dict(b_per=28.0, chest=2.10, sh_z=2.0, sh_y=1.15, s_per=58.0, sway=1.75, head=2.1, shift=0.0045, arm=1.75),
    "sleeping":  dict(b_per=84.0, chest=1.90, sh_z=1.05, sh_y=0.75, s_per=160.0, sway=0.75, head=1.0, shift=0.002, arm=1.4),
}


def _breath_wave(phase):
    """Asymmetric organic breath: slightly crisper inhale, softer cushioned exhale (~[-1, 1])."""
    return 0.82 * math.sin(phase) + 0.18 * math.sin(2.0 * phase - 0.55)


def alive_pose(frame, style="natural", amp=1.0, seed=0, sway=1.0, arms=1.0, head=1.0, hips=1.0):
    """Evaluate a moving-hold breathing + contrapposto pose delta at `frame`."""
    st = STYLES[style]
    p0 = (seed * 1.6180339) % (2.0 * math.pi)
    p1 = (seed * 2.7182818 + 1.1) % (2.0 * math.pi)
    p2 = (seed * 3.1415926 + 2.3) % (2.0 * math.pi)
    tau = 2.0 * math.pi
    b = _breath_wave(tau * frame / st["b_per"] + p0)
    b_lag = _breath_wave(tau * (frame - 2.5) / st["b_per"] + p0)
    s = math.sin(tau * frame / st["s_per"] + p1)
    s2 = math.sin(tau * frame / (st["s_per"] * 1.618) + p2)
    h_micro = math.sin(tau * frame / (st["b_per"] * 1.37) + p2)
    a = float(amp)
    delta = {
        "spine": [("x", -0.45 * st["chest"] * a * b), ("y", 0.55 * st["sway"] * a * sway * s),
                  ("z", 0.35 * st["sway"] * a * sway * s2)],
        "chest": [("x", -st["chest"] * a * b), ("y", 0.45 * st["sway"] * a * sway * s),
                  ("z", -0.30 * st["sway"] * a * sway * s2)],
        "shoulder.L": [("y", -st["sh_y"] * a * b), ("z", st["sh_z"] * a * b_lag)],
        "shoulder.R": [("y", st["sh_y"] * a * b), ("z", -st["sh_z"] * a * b_lag)],
    }
    if hips:
        delta["hips"] = [("y", -0.65 * st["sway"] * a * sway * hips * s),
                         ("z", 0.35 * st["sway"] * a * sway * hips * s2)]
        delta["_shift"] = (st["shift"] * a * sway * hips * s, 0.0, 0.45 * st["shift"] * a * hips * b)
    if head:
        # Head counter-pitches slightly to keep eye-line steady, with subtle alive micro-turns
        delta["neck"] = [("x", 0.55 * st["chest"] * a * head * b_lag),
                         ("y", -0.35 * st["sway"] * a * sway * head * s)]
        delta["head"] = [("x", 0.65 * st["chest"] * a * head * b_lag + 0.45 * st["head"] * a * head * h_micro),
                         ("y", -0.40 * st["sway"] * a * sway * head * s + 0.50 * st["head"] * a * head * s2),
                         ("z", 0.70 * st["head"] * a * head * h_micro)]
    if arms:
        # Asymmetric breathing float on arms (slightly out of phase L vs R so never robotic)
        b_arm = _breath_wave(tau * (frame - 3.5) / st["b_per"] + p0)
        delta["upper_arm.L"] = [("y", -st["arm"] * a * arms * b_arm), ("x", 0.5 * st["arm"] * a * arms * s2)]
        delta["upper_arm.R"] = [("y", st["arm"] * a * arms * b_arm), ("x", -0.45 * st["arm"] * a * arms * s)]
        delta["forearm.L"] = [("x", -0.7 * st["arm"] * a * arms * b_arm)]
        delta["forearm.R"] = [("x", -0.6 * st["arm"] * a * arms * b_arm)]
        delta["hand.L"] = [("x", -0.5 * st["arm"] * a * arms * b_lag)]
        delta["hand.R"] = [("x", -0.5 * st["arm"] * a * arms * b_lag)]
    return delta


def alive(actor, first=None, last=None, style="natural", amp=1.0, seed=0, fade=0.0,
          sway=1.0, arms=1.0, head=1.0, hips=1.0):
    """Attach organic breathing, moving holds, and subtle contrapposto weight shift to `actor`."""
    actor.layer(
        lambda f: alive_pose(f, style=style, amp=amp, seed=seed, sway=sway, arms=arms, head=head, hips=hips),
        first=first, last=last, fade=fade,
    )
    return actor


# ---- speech-synced body acting ----------------------------------------------------------------

def _smoothstep(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _build_speech_beats(lines, cps=17.0, seed=0):
    beats = []
    for idx, entry in enumerate(lines):
        start, chars = entry[0], entry[1]
        intensity = entry[2] if len(entry) > 2 else 1.0
        dur = max(8, int(round(chars * 15.0 / cps)))
        end = start + dur
        rnd = random.Random(seed * 97 + start * 13 + idx)
        # Phrase emphasis pulses inside the line
        pulses = []
        t = start + 2.0
        side = 1.0 if idx % 2 == 0 else -1.0
        while t < end - 2.0:
            span = rnd.uniform(5.0, 9.0)
            pulses.append((t, min(t + span, end), rnd.uniform(0.55, 1.0) * intensity, side, rnd.uniform(-1.0, 1.0)))
            t += span * rnd.uniform(0.75, 1.05)
            side = -side if rnd.random() < 0.7 else side
        beats.append((start, end, intensity, pulses))
    return beats


def speak_pose(frame, beats, amp=1.0, arms=1.0):
    """Upper-body anticipation inhale, phrase nods/leans, and exhale settle synced to dialogue."""
    chest_x = chest_z = head_x = head_y = head_z = sh_z = arm_x = arm_z = 0.0
    for start, end, intensity, pulses in beats:
        # 1. Anticipation inhale 5 frames before speaking
        if start - 5.0 <= frame < start + 2.0:
            u = (frame - (start - 5.0)) / 7.0
            bell = math.sin(math.pi * max(0.0, min(1.0, u)))
            chest_x -= 3.2 * intensity * bell
            sh_z += 3.0 * intensity * bell
            head_x -= 2.2 * intensity * bell
        # 2. Active speaking envelope (lean slightly forward into the words, ease out after)
        if start - 1.0 <= frame <= end + 8.0:
            if frame < start + 4.0:
                env = _smoothstep((frame - (start - 1.0)) / 5.0)
            elif frame <= end:
                env = 1.0
            else:
                env = 1.0 - _smoothstep((frame - end) / 8.0)
            chest_x += 2.6 * intensity * env
            for t0, t1, mag, side, tilt in pulses:
                if t0 <= frame <= t1:
                    u = (frame - t0) / max(t1 - t0, 1.0)
                    # Natural speaking emphasis nod & subtle shoulder punctuation
                    acc = math.sin(math.pi * u) ** 1.3
                    head_x += 3.1 * mag * acc
                    head_z += 2.8 * mag * side * acc
                    head_y += 1.7 * mag * tilt * acc
                    chest_z += 1.4 * mag * side * acc
                    sh_z += 1.5 * mag * acc
                    arm_x -= 3.2 * mag * acc * arms
                    arm_z += 2.2 * mag * side * acc * arms
    a = float(amp)
    if abs(chest_x) + abs(head_x) + abs(head_z) + abs(sh_z) < 1e-4:
        return {}
    out = {
        "spine": [("x", 0.4 * chest_x * a), ("z", 0.35 * chest_z * a)],
        "chest": [("x", chest_x * a), ("z", chest_z * a)],
        "neck": [("x", 0.35 * head_x * a), ("z", 0.35 * head_z * a)],
        "head": [("x", head_x * a), ("y", head_y * a), ("z", head_z * a)],
        "shoulder.L": [("z", sh_z * a)],
        "shoulder.R": [("z", -sh_z * a)],
    }
    if arms and abs(arm_x) + abs(arm_z) > 1e-4:
        out["upper_arm.L"] = [("x", arm_x * a), ("z", arm_z * a)]
        out["upper_arm.R"] = [("x", 0.75 * arm_x * a), ("z", -0.75 * arm_z * a)]
        out["forearm.L"] = [("x", 1.2 * arm_x * a)]
        out["forearm.R"] = [("x", 0.9 * arm_x * a)]
    return out


def speak_act(actor, lines, amp=1.0, cps=17.0, arms=1.0, seed=0, first=None, last=None, fade=0.0):
    """Attach dialogue body-acting layer (`lines`: sequence of `(first_frame, chars)` or
    `(first_frame, chars, intensity)`)."""
    beats = _build_speech_beats(lines, cps=cps, seed=seed)
    actor.layer(lambda f: speak_pose(f, beats, amp=amp, arms=arms), first=first, last=last, fade=fade)
    return actor


# ---- 4-phase Disney bipedal walk & grounded stepping ------------------------------------------

WALK_STYLES = {
    "natural": dict(stride=25.0, knee=32.0, bob=0.013, sway_x=0.011, hip_roll=3.6, hip_z=5.8,
                    chest_z=7.0, lean=3.5, arm=21.0, elbow=14.0, foot=13.0),
    "elaine":  dict(stride=27.0, knee=35.0, bob=0.015, sway_x=0.014, hip_roll=4.8, hip_z=7.2,
                    chest_z=8.4, lean=3.0, arm=24.0, elbow=16.0, foot=14.0),
    "newman":  dict(stride=22.0, knee=27.0, bob=0.016, sway_x=0.017, hip_roll=4.4, hip_z=5.4,
                    chest_z=6.2, lean=-1.5, arm=18.0, elbow=12.0, foot=11.0),
    "george":  dict(stride=24.0, knee=34.0, bob=0.014, sway_x=0.013, hip_roll=4.0, hip_z=6.2,
                    chest_z=7.8, lean=9.0, arm=25.0, elbow=22.0, foot=14.0),
    "kramer":  dict(stride=33.0, knee=43.0, bob=0.020, sway_x=0.018, hip_roll=5.8, hip_z=8.8,
                    chest_z=10.2, lean=6.0, arm=34.0, elbow=20.0, foot=17.0),
    "jerry":   dict(stride=26.0, knee=33.0, bob=0.014, sway_x=0.011, hip_roll=3.8, hip_z=6.2,
                    chest_z=7.4, lean=4.5, arm=22.0, elbow=15.0, foot=13.0),
    "push":    dict(stride=26.0, knee=36.0, bob=0.014, sway_x=0.013, hip_roll=4.4, hip_z=6.6,
                    chest_z=7.4, lean=5.5, arm=0.0, elbow=0.0, foot=14.0),
}


def walk_cycle(phase, style="natural", amp=1.0, arms=1.0, legs=1.0, torso=1.0):
    """One 2*pi stride cycle of a 4-phase Disney walk (Contact -> Down -> Passing -> Up).
    `phase = 0` is left heel contact; `pi` is right heel contact."""
    st = WALK_STYLES[style]
    a = float(amp)
    c1 = math.cos(phase)
    s1 = math.sin(phase)
    # Double-frequency vertical bob: lowest at Down (phase ~ pi/4, 5*pi/4), highest at Up (~3*pi/4)
    bob = -math.sin(2.0 * phase) * st["bob"] * a
    # Lateral weight transfer toward planted foot (L planted near pi/2, R near 3*pi/2)
    sway_x = math.sin(phase) * st["sway_x"] * a
    out = {}
    if torso:
        out["_shift"] = (sway_x * torso, 0.0, bob * torso)
        out["hips"] = [("y", -st["hip_roll"] * a * torso * s1), ("z", st["hip_z"] * a * torso * c1)]
        out["spine"] = [("x", (st["lean"] * 0.4 - 1.4 * math.sin(2.0 * phase)) * a * torso),
                        ("y", 0.55 * st["hip_roll"] * a * torso * s1),
                        ("z", -0.45 * st["chest_z"] * a * torso * c1)]
        out["chest"] = [("x", st["lean"] * 0.6 * a * torso),
                        ("y", 0.45 * st["hip_roll"] * a * torso * s1),
                        ("z", -0.75 * st["chest_z"] * a * torso * c1)]
        out["neck"] = [("z", 0.35 * st["chest_z"] * a * torso * c1)]
        out["head"] = [("x", -1.6 * math.sin(2.0 * phase - 0.5) * a * torso),
                       ("z", 0.45 * st["chest_z"] * a * torso * c1)]
    if legs:
        # Left leg forward at phase=0, passing back at pi/2, push-off at pi, swing knee-lift at 3*pi/2
        for side, ph in (("L", phase), ("R", phase + math.pi)):
            swing_lift = max(0.0, -math.sin(ph)) ** 1.2     # knee lifts cleanly on forward swing
            down_bend = max(0.0, math.sin(ph)) * 0.35        # subtle knee cushion on weight-bearing Down
            thigh_x = -st["stride"] * math.cos(ph) - 10.0 * swing_lift
            shin_x = st["knee"] * swing_lift + 12.0 * down_bend
            foot_x = -st["foot"] * math.cos(ph - 0.35) + 8.0 * swing_lift
            out[f"thigh.{side}"] = [("x", thigh_x * a * legs)]
            out[f"shin.{side}"] = [("x", shin_x * a * legs)]
            out[f"foot.{side}"] = [("x", foot_x * a * legs)]
    if arms and st["arm"] > 0.0:
        # Arms swing opposite legs; forearm & hand lag by 0.65 rad for crisp pendulum follow-through
        for side, ph in (("L", phase + math.pi), ("R", phase)):
            u_x = -st["arm"] * math.cos(ph)
            f_x = -st["elbow"] * (0.55 + 0.45 * math.cos(ph - 0.65))
            h_x = -6.0 * math.sin(ph - 1.1)
            out[f"shoulder.{side}"] = [("z", -2.5 * math.cos(ph) * a * arms * (1 if side == "L" else -1))]
            out[f"upper_arm.{side}"] = [("x", u_x * a * arms)]
            out[f"forearm.{side}"] = [("x", f_x * a * arms)]
            out[f"hand.{side}"] = [("x", h_x * a * arms)]
    return out


def walk_layer(actor, first, last, speed=0.14, style="natural", amp=1.0, arms=1.0, legs=1.0,
               torso=1.0, fade=3.0, phase0=0.0):
    """Attach a windowed 4-phase Disney walk cycle layer to `actor` (`speed` in cycles per frame,
    e.g. `0.075` = 1 full left+right stride every ~13 frames, ~2 steps/sec at 15 fps)."""
    tau = 2.0 * math.pi
    actor.layer(
        lambda f: walk_cycle(phase0 + tau * speed * (f - first), style=style, amp=amp,
                             arms=arms, legs=legs, torso=torso),
        first=first, last=last, fade=fade,
    )
    return actor


def step_back(actor, first, last, start_pos, end_pos, yaw=None, steps=2, style="newman",
              amp=1.0, arms=0.0, fade=2.5, start_side="R"):
    """Grounded backward stepping from `start_pos` to `end_pos` over `[first, last]` (replaces
    ice-skating root glides). Keys `actor.place` with step-weighted progress and layers realistic
    reach-back -> heel-plant -> down-squash -> trailing-foot-pull leg & hip motion."""
    sx, sy, sz = start_pos
    ex, ey, ez = end_pos
    span = max(last - first, 1)
    n_steps = max(int(steps), 1)
    # Key root motion with step-by-step weight transfer (slow during lift, moves during transfer, cushions on plant)
    for f in range(first, last + 1):
        u = (f - first) / span
        s_pos = u * n_steps
        k = min(int(s_pos), n_steps - 1)
        local = s_pos - k
        # Within each step, torso travels mostly during the middle 70% as weight shifts onto the back foot
        step_u = _smoothstep((local - 0.12) / 0.76)
        prog = (k + step_u) / n_steps
        px = sx + (ex - sx) * prog
        py = sy + (ey - sy) * prog
        pz = sz + (ez - sz) * prog
        actor.place(f, pos=(px, py, pz), yaw=yaw, ease="linear")

    sign0 = -1.0 if start_side == "R" else 1.0

    def _step_delta(f):
        u = max(0.0, min(1.0, (f - first) / span))
        s_pos = u * n_steps
        k = min(int(s_pos), n_steps - 1)
        loc = s_pos - k
        # Which foot is stepping backward on step k
        back_side = "R" if ((k % 2 == 0) == (start_side == "R")) else "L"
        front_side = "L" if back_side == "R" else "R"
        side_sign = 1.0 if back_side == "L" else -1.0
        # Lift arc (0..0.55) -> plant & down squash (0.55..0.9) -> gather (0.9..1.0)
        lift = math.sin(math.pi * max(0.0, min(1.0, loc / 0.60))) if loc < 0.60 else 0.0
        reach = math.sin(math.pi * loc)
        squash = math.sin(math.pi * max(0.0, min(1.0, (loc - 0.45) / 0.50))) if loc > 0.45 else 0.0
        a = float(amp)
        out = {
            "_shift": (side_sign * 0.018 * a * reach, 0.0, -0.016 * a * squash + 0.006 * a * lift),
            "hips": [("y", -4.5 * side_sign * a * reach), ("z", -8.0 * side_sign * a * reach)],
            "spine": [("x", -4.0 * a * reach + 2.5 * a * squash), ("z", 4.5 * side_sign * a * reach)],
            "chest": [("x", -3.0 * a * reach + 2.0 * a * squash), ("z", 4.5 * side_sign * a * reach)],
            "head": [("x", 3.5 * a * reach), ("z", -3.5 * side_sign * a * reach)],
            f"thigh.{back_side}": [("x", 22.0 * a * reach - 8.0 * a * lift)],
            f"shin.{back_side}": [("x", 34.0 * a * lift + 10.0 * a * squash)],
            f"foot.{back_side}": [("x", -14.0 * a * lift + 8.0 * a * squash)],
            f"thigh.{front_side}": [("x", -14.0 * a * reach)],
            f"shin.{front_side}": [("x", 16.0 * a * squash + 6.0 * a * reach)],
            f"foot.{front_side}": [("x", -6.0 * a * squash)],
        }
        if arms:
            out[f"upper_arm.{back_side}"] = [("x", -14.0 * a * arms * reach)]
            out[f"upper_arm.{front_side}"] = [("x", 10.0 * a * arms * reach)]
            out[f"forearm.{back_side}"] = [("x", -10.0 * a * arms * lift)]
        return out

    actor.layer(_step_delta, first=first, last=last, fade=fade)
    return actor


# ---- vehicle / wheelchair reactive inertial physics -------------------------------------------

def _sample_vehicle(vehicle_fn, f):
    """Accept either a Blender Matrix or a `(pos, yaw, pitch, roll)` tuple."""
    val = vehicle_fn(f)
    if hasattr(val, "to_translation"):
        pos = val.to_translation()
        fwd = val.to_3x3() @ (val.to_translation() * 0 + type(pos)((0, -1, 0)))
        yaw = math.degrees(math.atan2(fwd.x, -fwd.y))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, fwd.z))))
        return (float(pos.x), float(pos.y), float(pos.z)), yaw, pitch
    pos = val[0]
    yaw = float(val[1]) if len(val) > 1 else 0.0
    pitch = float(val[2]) if len(val) > 2 else 0.0
    return (float(pos[0]), float(pos[1]), float(pos[2])), yaw, pitch


def _angle_diff(b, a):
    d = (b - a + 180.0) % 360.0 - 180.0
    return d


def ride_physics(actor, vehicle_fn, first, last, amp=1.0, fade=2.0, head=1.0, arms=0.0,
                 max_pitch=16.0, max_roll=18.0, max_bob=0.022):
    """Derive acceleration, braking, centrifugal cornering lean, and vertical bump squash/rebound
    from `vehicle_fn(frame)` and apply them as a pre-IK layer (preserving handlebar/footpeg IK)."""
    samples = {}

    def _kin(f):
        fi = int(round(f))
        if fi in samples:
            return samples[fi]
        p0, y0, pt0 = _sample_vehicle(vehicle_fn, max(first, fi - 1))
        p1, y1, pt1 = _sample_vehicle(vehicle_fn, fi)
        p2, y2, pt2 = _sample_vehicle(vehicle_fn, min(last, fi + 1))
        vx0, vy0, vz0 = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx1, vy1, vz1 = p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]
        ax, ay, az = vx1 - vx0, vy1 - vy0, vz1 - vz0
        # Vehicle forward unit vector in xy (-y at yaw=0, +x at yaw=90)
        rad = math.radians(y1)
        fx, fy = math.sin(rad), -math.cos(rad)
        lx, ly = math.cos(rad), math.sin(rad)      # character's left (+x at yaw=0)
        a_fwd = ax * fx + ay * fy
        a_lat = ax * lx + ay * ly
        speed = math.hypot(0.5 * (vx0 + vx1), 0.5 * (vy0 + vy1))
        dyaw = _angle_diff(y2, y0) * 0.5
        dpitch = (pt2 - pt0) * 0.5
        # Centrifugal lean + lateral acceleration
        lat_force = a_lat * 18.0 + dyaw * speed * 1.6
        # Forward accel pushes body back (negative pitch); braking pitches forward (positive pitch)
        fwd_pitch = -a_fwd * 32.0 - dpitch * 0.55
        # Vertical jolt: upward impulse compresses body down; drop lifts slightly
        jolt = -az * 0.9
        samples[fi] = (
            max(-max_pitch, min(max_pitch, fwd_pitch)),
            max(-max_roll, min(max_roll, lat_force)),
            max(-max_bob, min(max_bob, jolt)),
        )
        return samples[fi]

    def _layer(f):
        # Smoothly blend 3-frame window + delayed head rebound for juicy follow-through
        p_now, r_now, b_now = _kin(f)
        p_lag, r_lag, b_lag = _kin(max(first, f - 2))
        p_reb, r_reb, b_reb = _kin(max(first, f - 4))
        a = float(amp)
        spine_x = (0.45 * p_now + 0.35 * p_lag) * a
        chest_x = (0.55 * p_now + 0.25 * p_lag - 0.15 * p_reb) * a
        roll_y = (0.55 * r_now + 0.35 * r_lag) * a
        bob_z = (0.75 * b_now - 0.30 * b_lag) * a
        out = {
            "_shift": (0.0, 0.0, bob_z),
            "spine": [("x", spine_x), ("y", 0.5 * roll_y)],
            "chest": [("x", chest_x), ("y", 0.5 * roll_y)],
            "shoulder.L": [("z", -bob_z * 280.0)],
            "shoulder.R": [("z", bob_z * 280.0)],
        }
        if head:
            # Head lags behind body pitch/roll and rebounds slightly after bumps
            out["neck"] = [("x", (0.45 * p_lag - 0.15 * p_reb) * a * head),
                           ("y", -0.25 * r_lag * a * head)]
            out["head"] = [("x", (0.75 * p_lag - 0.25 * p_reb - bob_z * 240.0) * a * head),
                           ("y", (-0.45 * r_now + 0.25 * r_lag) * a * head),
                           ("z", -0.20 * r_now * a * head)]
        if arms:
            out["upper_arm.L"] = [("x", -0.6 * p_lag * a * arms)]
            out["upper_arm.R"] = [("x", -0.6 * p_lag * a * arms)]
        return out

    actor.layer(_layer, first=first, last=last, fade=fade)
    return actor


# ---- falling flail, zero-G drift, double-takes, impact recoils --------------------------------

def flail_pose(frame, intensity=1.0, seed=0, legs=1.0, arms=1.0, torso=1.0):
    """Asymmetric staggered limb flail with distal joint drag for falls, tumbles, and panic."""
    s = seed * 1.91
    a = float(intensity)
    w1, w2, w3 = 0.52, 0.67, 0.39
    out = {}
    if torso:
        out["spine"] = [("x", 8.0 * a * math.sin(frame * w3 + s)),
                        ("y", 9.0 * a * math.cos(frame * w3 * 0.8 + s)),
                        ("z", 10.0 * a * math.sin(frame * w3 * 1.1 + s + 0.7))]
        out["chest"] = [("x", 9.0 * a * math.sin(frame * w3 - 0.4 + s)),
                        ("z", 12.0 * a * math.cos(frame * w3 * 0.9 + s))]
        out["neck"] = [("x", 7.0 * a * math.sin(frame * w3 - 0.9 + s))]
        out["head"] = [("x", 12.0 * a * math.sin(frame * w3 - 1.3 + s)),
                       ("y", 10.0 * a * math.cos(frame * w3 * 0.9 - 1.0 + s)),
                       ("z", 14.0 * a * math.sin(frame * w1 * 0.7 - 0.8 + s))]
    if arms:
        # L and R run at slightly different frequencies + forearm/hand trail by 0.8 / 1.5 rad
        for side, w, ph in (("L", w1, s), ("R", w2, s + 2.1)):
            sgn = 1.0 if side == "L" else -1.0
            out[f"shoulder.{side}"] = [("z", 10.0 * sgn * a * math.sin(frame * w + ph))]
            out[f"upper_arm.{side}"] = [("x", 24.0 * a * math.sin(frame * w + ph)),
                                        ("y", 18.0 * sgn * a * math.cos(frame * w * 0.85 + ph))]
            out[f"forearm.{side}"] = [("x", -22.0 * a * math.sin(frame * w - 0.85 + ph)),
                                      ("z", 16.0 * sgn * a * math.cos(frame * w - 0.85 + ph))]
            out[f"hand.{side}"] = [("x", 18.0 * a * math.sin(frame * w - 1.55 + ph))]
    if legs:
        for side, w, ph in (("L", w2 * 0.95, s + 1.0), ("R", w1 * 1.05, s + 3.8)):
            out[f"thigh.{side}"] = [("x", 24.0 * a * math.sin(frame * w + ph))]
            out[f"shin.{side}"] = [("x", 26.0 * a * (0.5 + 0.5 * math.sin(frame * w - 0.9 + ph)))]
            out[f"foot.{side}"] = [("x", 16.0 * a * math.sin(frame * w - 1.6 + ph))]
    return out


def flail(actor, first, last, intensity=1.0, seed=0, fade=3.0, legs=1.0, arms=1.0, torso=1.0):
    """Attach asymmetric staggered flailing layer for falls, tumbles, and slapstick panic."""
    actor.layer(
        lambda f: flail_pose(f, intensity=intensity, seed=seed, legs=legs, arms=arms, torso=torso),
        first=first, last=last, fade=fade,
    )
    return actor


def weightless_pose(frame, amp=1.0, seed=0, legs=1.0, arms=1.0, head=1.0):
    """Slow, fluid zero-G drift with successive joint lag (sinking, floating, Lifestream)."""
    s = seed * 2.37
    a = float(amp)
    w = 0.13
    out = {
        "spine": [("x", 4.5 * a * math.sin(frame * w + s)), ("y", 4.0 * a * math.cos(frame * w * 0.77 + s))],
        "chest": [("x", 5.5 * a * math.sin(frame * w - 0.55 + s)),
                  ("z", 4.5 * a * math.sin(frame * w * 0.65 - 0.4 + s))],
    }
    if head:
        out["neck"] = [("x", 4.0 * a * head * math.sin(frame * w - 1.0 + s))]
        out["head"] = [("x", 6.5 * a * head * math.sin(frame * w - 1.4 + s)),
                       ("y", 5.5 * a * head * math.cos(frame * w * 0.77 - 1.2 + s)),
                       ("z", 5.0 * a * head * math.sin(frame * w * 0.65 - 1.1 + s))]
    if arms:
        for side, ph, mult in (("L", s, 1.0), ("R", s + 2.4, 0.88)):
            sgn = 1.0 if side == "L" else -1.0
            out[f"upper_arm.{side}"] = [("x", 11.0 * a * arms * math.sin(frame * w * mult - 0.5 + ph)),
                                        ("y", 9.0 * sgn * a * arms * math.cos(frame * w * mult * 0.8 + ph))]
            out[f"forearm.{side}"] = [("x", -13.0 * a * arms * math.sin(frame * w * mult - 1.25 + ph))]
            out[f"hand.{side}"] = [("x", 14.0 * a * arms * math.sin(frame * w * mult - 1.95 + ph))]
            out[f"fingers.{side}"] = [("x", 10.0 * a * arms * math.sin(frame * w * mult - 2.4 + ph))]
    if legs:
        for side, ph, mult in (("L", s + 1.2, 0.92), ("R", s + 3.9, 1.06)):
            out[f"thigh.{side}"] = [("x", 10.0 * a * legs * math.sin(frame * w * mult - 0.6 + ph))]
            out[f"shin.{side}"] = [("x", 14.0 * a * legs * math.sin(frame * w * mult - 1.35 + ph))]
            out[f"foot.{side}"] = [("x", 12.0 * a * legs * math.sin(frame * w * mult - 2.0 + ph))]
    return out


def weightless_drift(actor, first=None, last=None, amp=1.0, seed=0, fade=3.0, legs=1.0, arms=1.0, head=1.0):
    """Attach fluid zero-G / underwater limb-drag drift to `actor`."""
    actor.layer(
        lambda f: weightless_pose(f, amp=amp, seed=seed, legs=legs, arms=arms, head=head),
        first=first, last=last, fade=fade,
    )
    return actor


def double_take(actor, f_start, f_peak, f_settle, yaw=0.0, pitch=0.0, roll=0.0, recoil=1.0,
                shoulders=1.0, arms=0.0):
    """Classic Disney comic double-take: brief anticipation pullback -> whip snap -> overshoot ->
    cushioned settle, with chest & shoulders trailing the head by ~1.5 frames."""
    def _curve(f, lag=0.0):
        ff = f - lag
        if ff <= f_start or ff >= f_settle:
            return 0.0
        if ff < f_peak:
            u = (ff - f_start) / max(f_peak - f_start, 1.0)
            # First 25%: crisp pullback anticipation (-0.22); then whip up past 1.0 to 1.18 overshoot
            if u < 0.28:
                return -0.22 * math.sin(math.pi * u / 0.28)
            v = (u - 0.28) / 0.72
            return (1.0 - (1.0 - v) ** 3) * 1.18
        u = (ff - f_peak) / max(f_settle - f_peak, 1.0)
        # Settle from 1.18 back to 0 with gentle damped rebound
        return 1.18 * (1.0 - _smoothstep(u)) * math.cos(u * math.pi * 0.5)

    def _layer(f):
        h = _curve(f, lag=0.0)
        b = _curve(f, lag=1.5)
        if abs(h) + abs(b) < 1e-4:
            return {}
        out = {
            "spine": [("x", -3.0 * recoil * b), ("z", 0.22 * yaw * b)],
            "chest": [("x", -4.5 * recoil * b), ("z", 0.30 * yaw * b)],
            "neck": [("x", 0.30 * pitch * h), ("z", 0.32 * yaw * h)],
            "head": [("x", 0.70 * pitch * h), ("y", roll * h), ("z", 0.68 * yaw * h)],
            "_shift": (0.0, 0.0, -0.012 * recoil * max(0.0, b)),
        }
        if shoulders:
            out["shoulder.L"] = [("z", 7.5 * shoulders * recoil * max(0.0, b))]
            out["shoulder.R"] = [("z", -7.5 * shoulders * recoil * max(0.0, b))]
        if arms:
            out["upper_arm.L"] = [("x", -14.0 * arms * recoil * max(0.0, b)), ("y", -10.0 * arms * max(0.0, b))]
            out["upper_arm.R"] = [("x", -14.0 * arms * recoil * max(0.0, b)), ("y", 10.0 * arms * max(0.0, b))]
            out["forearm.L"] = [("x", -18.0 * arms * max(0.0, b))]
            out["forearm.R"] = [("x", -18.0 * arms * max(0.0, b))]
        return out

    actor.layer(_layer, first=f_start, last=f_settle + 2)
    return actor


def impulse(actor, f_hit, duration=14, forward=0.0, side=0.0, squash=0.0, head_whip=1.0, arms=1.0):
    """Damped physical impact / jolt / whiplash recoil at `f_hit`.
    `forward`: degrees torso pitches forward (+ = bend forward, - = jolt backward).
    `side`: degrees torso rolls/turns laterally (+ = to character's left).
    `squash`: hips vertical compression (fraction of height, e.g. 0.025 drops hips 2.5%)."""
    def _damped(dt, freq=0.55, decay=0.22):
        if dt < 0.0 or dt > duration:
            return 0.0
        # Fast rise over 1.5 frames, then damped sinusoidal rebound settling smoothly to 0
        attack = min(1.0, dt / 1.5)
        env = math.exp(-decay * dt) * (1.0 - _smoothstep((dt - duration * 0.72) / max(duration * 0.28, 1.0)))
        return attack * env * math.cos(dt * freq)

    def _layer(f):
        dt = f - f_hit
        if dt < 0.0 or dt > duration + 3.0:
            return {}
        body = _damped(dt)
        lag = _damped(dt - 2.0, freq=0.52, decay=0.20)
        arm_lag = _damped(dt - 1.5, freq=0.48, decay=0.18)
        if abs(body) + abs(lag) < 1e-4:
            return {}
        out = {
            "spine": [("x", 0.55 * forward * body), ("y", 0.50 * side * body)],
            "chest": [("x", 0.75 * forward * body), ("y", 0.65 * side * body), ("z", 0.45 * side * body)],
            "shoulder.L": [("z", 6.0 * abs(squash / 0.025 if squash else 0.0) * max(0.0, body))],
            "shoulder.R": [("z", -6.0 * abs(squash / 0.025 if squash else 0.0) * max(0.0, body))],
        }
        if squash:
            out["_shift"] = (0.0, 0.0, -squash * body)
        if head_whip:
            # Classic whiplash: head snaps opposite body first, then whips forward 2 frames later
            whip_x = (-0.55 * forward * body + 0.95 * forward * lag) * head_whip
            whip_y = (-0.45 * side * body + 0.85 * side * lag) * head_whip
            out["neck"] = [("x", 0.35 * whip_x), ("y", 0.35 * whip_y)]
            out["head"] = [("x", 0.75 * whip_x), ("y", 0.75 * whip_y), ("z", 0.4 * side * lag * head_whip)]
        if arms:
            mag = (abs(forward) + abs(side)) * 0.8 * arms
            out["upper_arm.L"] = [("x", -0.6 * forward * arm_lag * arms), ("y", -0.5 * mag * arm_lag)]
            out["upper_arm.R"] = [("x", -0.6 * forward * arm_lag * arms), ("y", 0.5 * mag * arm_lag)]
            out["forearm.L"] = [("x", -0.5 * mag * lag)]
            out["forearm.R"] = [("x", -0.5 * mag * lag)]
        return out

    actor.layer(_layer, first=f_hit, last=f_hit + duration + 3)
    return actor
