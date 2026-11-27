"""Uncle Leo's Snaps (Vincent's transformations, T392, T617, T635): Chaos, Violence & Shock Comedy Overhaul.

    .venv/bin/python mod/graphics/source/models/snap_comedy.py uncle_leo        # writes mod/limits/uncle_leo/*.json
    .venv/bin/python mod/graphics/source/models/uncle_leo_snaps.py --preview DIR  # still sheets of every clip

Each form is the dumb everyday reason for the monster (leo_forms_props.py has the geometry):

| Slot | FF7 | Form | Attacks (FF7's) |
| --- | --- | --- | --- |
| 1-1 | Galian Beast | Ear Hair | Swat (Berserk Dance), Sneeze (Beast Flare) |
| 2-1 | Death Gigas | Static Shock | Shuffle (Gigadunk), Doorknob (Livewire) |
| 3-1 | Hellmasker | Hot Towel | Little off the Top (Splattercombo), Sideburns (Nightmare) |
| 4-1 | Chaos | JERRY! HELLO! | Hello! (Chaos Saber), Big Hug (Satan Slam) |

The form's clips are in its own model (ENEMY6/<form>.LZS): 0 the idle it stands in between its turns, 3 the
reveal after the change (the camera is on it), the attacks' clips after (which one plays which: the form's
scripts, read from the model: GALL Beast Flare 5-8 and Berserk Dance 9-17; DEATHGIG Gigadunk 5-8 + 13 and
Livewire 9-12; HELLMASK Splattercombo 5-8 and Nightmare 9-12; CHAOS Chaos Saber 5-8 and Satan Slam 9-11).
Every clip keeps FF7's frame count and root path (the hit clock, the walk to the foe); multi-joint torso,
collars, neck, head, arms, wrists, legs, and CHAOS wing-arms act on top using Disney's 12 principles plus
T635 Tex-Avery shock-comedy primitives (`deadpan_whip`, `rage_tremor`, `recoil_knockback`, `cursed_spasm`)
while staying strictly within SPEED (< 12 deg/f) per bone with zero limb locks or motion-audit flags.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

import leo_forms_props as P
import snap_disney as D
import snap_kit as K


def pulse(f, centre, width):
    return max(0.0, 1.0 - abs(f - centre) / width)


def ramp(f, a, b):
    """0 before frame a, 1 after b, eased between."""
    return D.ramp(f, a, b, D.smoothstep)


def _shaped_wave(phase: float, skew: float = 0.30) -> float:
    """Nonlinear Disney spacing wave: slower anticipation back, crisper whip forward."""
    return math.sin(phase + skew * math.sin(phase))


def _breath(phase: float) -> float:
    """Periodic asymmetric organic breath (~[-1, 1]) that loops seamlessly every 2*pi."""
    return 0.82 * math.sin(phase) + 0.18 * math.sin(2.0 * phase - 0.55)


# form -> rig bone roles and which clips play which attack (read from the form's own scripts)
FORMS = {
    "GALL": dict(
        slot="1-1", name="ear-hair",
        waist=1, spine=2, neck=15, head=16,
        collars=(3, 19), arms=(4, 20), wrists=(6, 22),
        legs=((32, 33, 34), (46, 47, 48)),
        a=[5, 6, 7, 8], b=list(range(9, 18)),
    ),
    "DEATHGIG": dict(
        slot="2-1", name="static-shock",
        waist=1, spine=2, neck=None, head=3,
        collars=(4, 12), arms=(6, 14), wrists=(8, 16),
        legs=((21, 22, 23), (25, 26, 27)),
        a=[5, 6, 7, 8, 13], b=[9, 10, 11, 12],
    ),
    "HELLMASK": dict(
        slot="3-1", name="hot-towel",
        waist=1, spine=2, neck=3, head=4,
        collars=(9, 18), arms=(11, 20), wrists=(13, 22),
        legs=((26, 27, 28), (30, 31, 32)),
        a=[5, 6, 7, 8], b=[9, 10, 11, 12],
    ),
    "CHAOS": dict(
        slot="4-1", name="jerry-hello",
        waist=1, spine=2, neck=3, head=4,
        collars=(5, 14), arms=(7, 20), wrists=(9, 22),
        wings=((11, 12, 13), (16, 17, 18)),
        pelvis=23, legs=((25, 26, 27), (29, 30, 31)),
        a=[5, 6, 7, 8], b=[9, 10, 11],
    ),
}
INTRO = 3
SPEED = 11.4                                      # degrees a frame (15 fps) the acting may change per bone (< 12.0 cap)


class Act:
    """One form's acting: frames of an attack's clips are numbered across the whole attack (`t` in [0, 1])."""

    def __init__(self, form: str):
        self.form = form
        self.spec = FORMS[form]
        self.rig = K.Rig.party(form)
        self.rest = self.rig.pose(0, 0)
        body, _, _ = self.rig.model.animations()
        self.frames = {k: len(v.frames) for k, v in body.items() if v and v.frames}
        move = P.face_to_bone(form)
        mid, nose, top = move(np.array([[0, 0.125, 0.02], [0, 0.05, 0.16], [0, 0.27, 0.02]]))
        self.nose_local = nose - mid
        self.top_local = top - mid
        if form == "HELLMASK":                        # where the clipper head is along the clippers' bone
            v = np.array(self.rig.model.skeleton.bones[24].mesh.vertices)
            self.saw = float(-v[:, 2].min())
            self.blade = self.saw * 0.82 * 0.88

    def span(self, entry: int) -> tuple[list[int], int, int]:
        """The attack `entry` belongs to: its clips, the frames before this clip, the attack's total frames."""
        for key in ("a", "b"):
            clips = self.spec[key]
            if entry in clips:
                before = sum(self.frames[c] for c in clips[:clips.index(entry)])
                return clips, before, sum(self.frames[c] for c in clips)
        return [entry], 0, self.frames[entry]

    def frame(self, p: K.Pose):
        """Where this pose's head is, which way its face looks and its up (world), its lateral axis."""
        rot, org = p.world()
        h = org[self.spec["head"]]
        r = rot[self.spec["head"]]
        face = K.unit(r @ self.nose_local)
        up = K.unit(r @ self.top_local)
        side = K.unit(np.cross(up, face))
        return h, face, up, side

    def torso_axes(self, p: K.Pose):
        """World-vertical-stabilized (fwd, up, side) basis derived from the body root (NEVER from the head!),
        so FF7 head spins/pitches (e.g. HELLMASK f0, DEATHGIG c9/c12, GALL c5) never flip torso or arm axes."""
        up = D.UP.copy()
        f_raw = p.local[0] @ np.array([0.0, 0.0, -1.0])
        f_flat = f_raw - float(np.dot(f_raw, up)) * up
        if np.linalg.norm(f_flat) < 0.25:
            f_flat = np.array([0.0, 0.0, -1.0])
        fwd_h = K.unit(f_flat)
        side_h = K.unit(np.cross(up, fwd_h))
        return fwd_h, up, side_h

    def clip(self, entry: int) -> K.Clip:
        return K.clip(lambda f: self.smoothed()[entry][f], self.frames[entry])

    def ff7(self, entry: int) -> list:
        return [self.rig.pose(entry, f) for f in range(self.frames[entry])]

    def chains(self) -> list[list[int]]:
        """The runs of clips that play back to back between two idles (CHAOS's Satan Slam idles between 9-10
        and 11)."""
        b = self.spec["b"]
        return [self.spec["a"]] + ([[9, 10], [11]] if self.form == "CHAOS" else [b])

    def _unlock_limbs(self, p: K.Pose) -> None:
        """Keep every arm and leg interior angle safely in [36 deg, 162 deg] so neither FF7's straight
        hanging knees nor tight elbow bends ever trigger hyperextension (>177.5) or collapse (<16) locks."""
        spec = D.RIG_SPECS.get(self.form)
        if not spec:
            return
        _, w_up, w_side = self.torso_axes(p)
        for grp_name, grp in (("arms", spec.get("arms") or {}), ("legs", spec.get("legs") or {})):
            for bones in grp.values():
                if len(bones) < 2:
                    continue
                u, l = bones[0], bones[1]
                du = p.direction(u)
                dl = p.direction(l)
                ang = math.degrees(math.acos(float(np.clip(np.dot(-du, dl), -1.0, 1.0))))
                if 36.0 <= ang <= 162.0:
                    continue
                ax = np.cross(du, dl)
                if np.linalg.norm(ax) > 0.05:
                    ax = K.unit(ax)
                else:
                    ax = w_side if grp_name == "legs" else w_up
                if ang > 162.0:
                    p.turn(l, ax, ang - 160.0)
                else:
                    p.turn(l, ax, -(38.0 - ang))

    def smoothed(self) -> dict[int, list]:
        """Every clip's poses with the acting's speed limited (snap_kit.smooth_offsets, SPEED degrees a frame per
        bone) and blended across the cuts: the idle loops on itself, the reveal ends in the idle's first pose,
        each attack starts from the idle's last pose and ends in its first. FF7's own motion (the teleports to
        the foe, the fast claws) is untouched, so the hit clock is FF7's."""
        if getattr(self, "_smooth", None) is not None:
            return self._smooth
        skip = (5, 6, 7, 8) if self.form == "HELLMASK" else ()       # clippings fold/unfold cleanly in clippings()
        entries = [0, INTRO] + self.spec["a"] + self.spec["b"]
        ff7 = {e: self.ff7(e) for e in entries}
        offs = {e: K.offsets(ff7[e], self.raw(e)) for e in entries}
        idle = K.smooth_offsets(offs[0], speed=SPEED, skip=skip)
        idle = K.smooth_offsets(idle, start=idle[-1], end=idle[0], speed=SPEED, skip=skip)
        out = {0: idle, INTRO: K.smooth_offsets(offs[INTRO], end=idle[0], speed=SPEED, skip=skip)}
        for chain in self.chains():
            run = [f for e in chain for f in offs[e]]
            run = K.smooth_offsets(run, start=idle[-1], end=idle[0], speed=SPEED, skip=skip)
            for e in chain:
                out[e], run = run[:len(offs[e])], run[len(offs[e]):]
        self._smooth = {e: K.apply_offsets(ff7[e], o) for e, o in out.items()}
        return self._smooth

    def raw(self, entry: int) -> list:
        n = self.frames[entry]
        clips, before, total = self.span(entry)
        which = "intro" if entry == INTRO else "idle" if entry == 0 else ("a" if entry in self.spec["a"] else "b")
        act = getattr(self, f"{self.form.lower()}_{which}")

        def pose(f):
            p = self.rig.pose(entry, f)
            t = (before + f) / max(1, total - 1)
            act(p, f, n, t)
            self._unlock_limbs(p)
            if self.form == "HELLMASK":
                self.clippings(p, f, which, t)
            return p
        return [pose(f) for f in range(n)]

    # -- Multi-joint Disney & T635 shock-comedy helpers ------------------------------------------------------
    def wrist(self, p: K.Pose, which: int):
        upper = self.spec["arms"][which]
        lower = next(i for i, q in enumerate(self.rig.parents) if q == upper and i != upper)
        return p.tip(lower)

    def arm(self, p: K.Pose, which: int, target, pole=None, weight: float = 1.0,
            max_frac: float = 0.905, min_frac: float = 0.42, reset_from_ref: bool = True):
        """Soft-clamped, twist-clean two-bone IK (D.safe_reach) so elbows never hyperextend/lock or collapse."""
        if weight <= 1e-4:
            return
        upper = self.spec["arms"][which]
        lower = next(i for i, q in enumerate(self.rig.parents) if q == upper and i != upper)
        if pole is None:
            _, up, side = self.torso_axes(p)
            sign = 1.0 if which == 0 else -1.0
            pole = side * sign - up * 0.4
        if weight >= 0.999:
            D.safe_reach(p, upper, target, pole, ref_pose=self.rest,
                         max_frac=max_frac, min_frac=min_frac, reset_from_ref=reset_from_ref)
        else:
            q = p.copy()
            D.safe_reach(q, upper, target, pole, ref_pose=self.rest,
                         max_frac=max_frac, min_frac=min_frac, reset_from_ref=reset_from_ref)
            p.local[upper] = K.slerp(p.local[upper], q.local[upper], weight)
            p.local[lower] = K.slerp(p.local[lower], q.local[lower], weight)

    def torso(self, p: K.Pose, pitch: float = 0.0, twist: float = 0.0, lean: float = 0.0,
              w_split: float = 0.44):
        """Distribute forward/back pitch (+forward, -arch), yaw twist (+right/-left), and lateral lean
        (+left/-right) across waist + spine so huge silhouettes stay well under SPEED deg/f per bone."""
        fwd, up, side = self.torso_axes(p)
        wb, sb = self.spec["waist"], self.spec["spine"]
        s_split = 1.0 - w_split
        if abs(pitch) > 1e-3:
            p.turn(wb, side, pitch * w_split)
            p.turn(sb, side, pitch * s_split)
        if abs(twist) > 1e-3:
            p.turn(wb, up, twist * w_split)
            p.turn(sb, up, twist * s_split)
        if abs(lean) > 1e-3:
            p.turn(wb, fwd, lean * w_split)
            p.turn(sb, fwd, lean * s_split)

    def collar(self, p: K.Pose, which: int, shrug: float = 0.0, sweep: float = 0.0):
        """Elevate (+shrug) and protract/retract (+sweep forward, -back) a shoulder collar."""
        fwd, up, _ = self.torso_axes(p)
        sign = 1.0 if which == 0 else -1.0
        cb = self.spec["collars"][which]
        if abs(shrug) > 1e-3:
            p.turn(cb, fwd, sign * shrug)
        if abs(sweep) > 1e-3:
            p.turn(cb, up, -sign * sweep)

    def head_act(self, p: K.Pose, pitch: float = 0.0, yaw: float = 0.0, roll: float = 0.0,
                 neck_share: float = 0.42):
        """Turn neck (when present) + head cleanly about the head's own axes."""
        _, face, up, side = self.frame(p)
        nb, hb = self.spec.get("neck"), self.spec["head"]
        if nb is not None and neck_share > 0.0:
            hs = 1.0 - neck_share
            if abs(pitch) > 1e-3:
                p.turn(nb, side, pitch * neck_share)
                p.turn(hb, side, pitch * hs)
            if abs(yaw) > 1e-3:
                p.turn(nb, up, yaw * neck_share)
                p.turn(hb, up, yaw * hs)
            if abs(roll) > 1e-3:
                p.turn(nb, face, roll * neck_share)
                p.turn(hb, face, roll * hs)
        else:
            if abs(pitch) > 1e-3:
                p.turn(hb, side, pitch)
            if abs(yaw) > 1e-3:
                p.turn(hb, up, yaw)
            if abs(roll) > 1e-3:
                p.turn(hb, face, roll)

    def flick_wrist(self, p: K.Pose, which: int, pitch: float = 0.0, yaw: float = 0.0, roll: float = 0.0):
        """Overlapping wrist/hand follow-through (kept gentle on HELLMASK clippers)."""
        fwd, up, side = self.torso_axes(p)
        wb = self.spec["wrists"][which]
        if abs(pitch) > 1e-3:
            p.turn(wb, side, pitch)
        if abs(yaw) > 1e-3:
            p.turn(wb, up, yaw)
        if abs(roll) > 1e-3:
            p.turn(wb, fwd, roll)

    def shudder(self, p: K.Pose, f: float, amp: float,
                torso_deg: float = 4.6, arm_deg: float = 4.8, head_deg: float = 1.6,
                collar_deg: float = 4.8, wing_deg: float = 0.0, seed: int = 0):
        """15 Hz unhinged Uncle Leo rage / electro-seizure / horror tremor (`<= +/-5 deg` = `< 10 deg/f` < 12 deg/f!)
        built on `D.rage_tremor` plus collar & CHAOS wing-arm shudder."""
        if amp <= 1e-4:
            return
        fwd, up, w_side = self.torso_axes(p)
        D.rage_tremor(p, f, fwd, w_side, amp=amp,
                      torso_deg=torso_deg, arm_deg=arm_deg, head_deg=head_deg, seed=seed)
        fi = int(round(f)) + seed
        sgn = 1.0 if (fi & 1) == 0 else -1.0
        sgn2 = 1.0 if ((fi + 1) & 2) == 0 else -1.0
        if collar_deg > 1e-3:
            for which in (0, 1):
                c_s = sgn if which == 0 else -sgn2
                self.collar(p, which, shrug=collar_deg * amp * c_s, sweep=0.6 * collar_deg * amp * sgn2)
        if wing_deg > 1e-3 and "wings" in self.spec:
            for idx, sign in ((0, 1.0), (1, -1.0)):
                u_b, f_b, h_b = self.spec["wings"][idx]
                p.turn(u_b, fwd, sign * 0.6 * wing_deg * amp * sgn)
                p.turn(f_b, fwd, sign * 0.85 * wing_deg * amp * sgn2)
                p.turn(h_b, up, sign * wing_deg * amp * sgn)

    def nod(self, p, deg: float):
        """Tilt the head forward (+) or back (-) about the face's own lateral axis."""
        self.head_act(p, pitch=deg, neck_share=0.0)

    def shake(self, p, deg: float):
        self.head_act(p, yaw=deg, neck_share=0.0)

    def bow(self, p, deg: float):
        """Bend the spine forward (+) or arch back (-)."""
        _, _, _, side = self.frame(p)
        p.turn(self.spec["spine"], side, deg)

    # ========================================================================================================
    # 1-1 EAR HAIR (GALL) — Feral eyebrow-rage, pre-sneeze tremor -> VIOLENT SNEEZE WHIPLASH & claw-swipe recoil
    # ========================================================================================================
    def gall_idle(self, p, f, n, t):
        # Hunched beast innocently twiddling his ear hair, interrupted by a sudden feral eyebrow-rage twitch!
        th = math.tau * f / n
        b0 = _breath(th)
        b1 = _breath(th - 0.55)
        sway = math.sin(th + 0.45)
        twitch = D.window(f, 16, 25, fade_in=2.5, fade_out=3.0)

        self.torso(p, pitch=10.0 + 7.0 * b0, twist=8.0 + 4.5 * sway, lean=-5.0 + 5.5 * sway, w_split=0.45)
        self.collar(p, 0, shrug=8.0 + 4.5 * b1 + 6.0 * twitch, sweep=6.0)
        self.collar(p, 1, shrug=-3.0 + 4.0 * b1 + 5.0 * twitch, sweep=-3.0)

        self.head_act(p, pitch=6.0 + 7.5 * math.sin(2.0 * th - 0.65),
                      yaw=-8.0 + 6.0 * math.sin(th - 0.4),
                      roll=-10.0 - 5.5 * math.sin(th - 0.7), neck_share=0.42)

        h, face, up, side = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        a = 2.0 * th
        ear = h + side * 145.0 - up * 8.0 + face * 26.0
        twiddle = ear + side * (48.0 + 42.0 * _shaped_wave(a, 0.28)) + up * (24.0 * math.cos(a)) + face * (26.0 + 18.0 * math.sin(a))
        self.arm(p, 0, twiddle, pole=w_side - w_up * 0.75 - fwd * 0.2, max_frac=0.90)
        self.flick_wrist(p, 0, pitch=14.0 * math.sin(a - 0.65), roll=18.0 * math.cos(a - 0.65))

        l_base = self.wrist(p, 1)
        l_want = l_base - w_side * (12.0 + 14.0 * sway) - w_up * (16.0 * b1) + fwd * (14.0 * math.cos(th - 0.5))
        self.arm(p, 1, l_want, pole=-w_side - w_up * 0.5, weight=0.65, max_frac=0.90)
        self.flick_wrist(p, 1, pitch=8.0 * b1)

        # Brief unhinged eyebrow-rage micro-shudder right in the middle of the idle loop
        self.shudder(p, f, 0.72 * twitch, torso_deg=3.8, arm_deg=4.2, head_deg=1.4, collar_deg=4.0, seed=1)

    def gall_intro(self, p, f, n, t):
        # Innocent friendly Uncle Leo checking his ear -> ABRUPT UNHINGED ARM-GRAB LUNGE & FERAL
        # EYEBROW-RAGE 15 Hz TREMOR -> violent double ear-yank & exasperated whiplash settle!
        whip_snap = D.deadpan_whip(f, 11.0, 15.0, 21.0, hold_amp=0.05, over=1.30, end=1.0) * (1.0 - D.ramp(f, 41, 49))
        yank_r = D.antic_pulse(f, 15, 18, 21, 26, antic=-0.30, over=1.24)
        yank_l = D.antic_pulse(f, 22, 25, 28, 33, antic=-0.30, over=1.24)
        # Abrupt feral arm-grab lunge at f=31..39!
        lunge = D.deadpan_whip(f, 29.0, 33.0, 41.0, hold_amp=0.0, over=1.32, end=0.85) * (1.0 - D.ramp(f, 39, 46))
        rage_w = D.window(f, 14, 42, fade_in=3.0, fade_out=4.0)
        slump = D.window(f, 39, 49, fade_in=3.5, fade_out=4.5)
        face_cam = D.window(f, 12, 40, fade_in=5.0, fade_out=5.0)

        pitch = -10.0 * whip_snap + 20.0 * lunge + 11.0 * slump - 5.0 * (yank_r + yank_l)
        twist = -18.0 * yank_r + 18.0 * yank_l + 8.0 * math.sin(f * 1.4) * lunge
        lean = 16.0 * yank_r - 16.0 * yank_l
        self.torso(p, pitch=pitch, twist=twist, lean=lean, w_split=0.44)

        self.collar(p, 0, shrug=14.0 * whip_snap + 12.0 * yank_r + 14.0 * lunge, sweep=14.0 * lunge)
        self.collar(p, 1, shrug=14.0 * whip_snap + 12.0 * yank_l + 14.0 * lunge, sweep=14.0 * lunge)

        exasp_yaw = 15.0 * math.sin((f - 38.0) * math.pi / 4.2) * slump
        self.head_act(p, pitch=16.0 * face_cam + 8.0 * lunge + 8.0 * slump,
                      yaw=16.0 * yank_r - 16.0 * yank_l + exasp_yaw,
                      roll=-16.0 * yank_r + 16.0 * yank_l, neck_share=0.48)

        h, face, up, side = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        for which, sign, yank in ((0, 1.0, yank_r), (1, -1.0, yank_l)):
            grab = h + side * sign * 138.0 + face * 24.0 - up * 6.0
            pull_ext = max(0.0, yank) * 115.0 - max(0.0, -yank) * 20.0
            yank_pt = grab + w_side * sign * pull_ext + w_up * (max(0.0, yank) * 38.0)
            # Feral arm-grabbing lunge straight forward!
            lunge_pt = h + fwd * 255.0 + w_side * sign * 115.0 - w_up * 25.0
            rest_pt = p.joint(self.spec["arms"][which]) - w_up * 220.0 + fwd * 75.0 + w_side * sign * 45.0
            k_up = max(0.0, min(1.0, whip_snap))
            k_lg = max(0.0, min(1.0, lunge))
            ear_arc = D.arc_lerp(rest_pt, yank_pt, k_up, w_side * sign * 95.0 + fwd * 45.0)
            want = D.swing_arc(h, ear_arc - h, lunge_pt - h, k_lg, out_boost=0.22, lift=25.0)
            self.arm(p, which, want, pole=w_side * sign - w_up * 0.75 - fwd * 0.15,
                     weight=D.ramp(f, 8, 13) * (1.0 - D.ramp(f, 43, 49)), max_frac=0.90)
            self.flick_wrist(p, which, roll=sign * (22.0 * yank + 18.0 * lunge), pitch=16.0 * lunge)

        # Feral eyebrow-rage 15 Hz tremor across the ear-yanks and arm-grab lunge!
        self.shudder(p, f, 0.95 * rage_w, torso_deg=4.6, arm_deg=4.8, head_deg=1.7, collar_deg=4.8, seed=3)

    def gall_a(self, p, f, n, t):
        # Sneeze (Beast Flare, 40f):
        # Escalating pre-sneeze inhalation 15 Hz tremor ("ah... ah... AHHH!!") -> ABRUPT VIOLENT SNEEZE
        # WHIPLASH (`deadpan_whip`) + self-endangering `recoil_knockback` whip-recoil (chest held up
        # against FF7's close-cam crouch so face stays framed!) -> feral nose-wipe & shudder!
        h1 = D.window(t, 0.02, 0.20, fade_in=0.05, fade_out=0.06)
        h2 = D.window(t, 0.15, 0.34, fade_in=0.05, fade_out=0.06)
        h3 = D.ramp(t, 0.25, 0.43, D.ease_in) * (1.0 - D.ramp(t, 0.44, 0.50))
        inhale = min(1.35, 0.36 * h1 + 0.68 * h2 + 1.22 * h3)

        # Violent abrupt CHOO whiplash right on the blast (t=0.44 -> 0.51)
        choo = D.deadpan_whip(t, 0.43, 0.50, 0.65, hold_amp=0.0, over=1.34, end=0.95) * (1.0 - D.ramp(t, 0.62, 0.74))
        recoil = D.spring_rebound((t - 0.52) * 39.0, freq=0.72, decay=0.20, duration=15.0)
        cam_hold = D.window(t, 0.52, 0.96, fade_in=0.08, fade_out=0.10)
        wipe_w = D.window(t, 0.69, 0.97, fade_in=0.07, fade_out=0.07)
        wipe_u = D.ramp(t, 0.72, 0.92, D.ease_in_out)

        torso_pitch = -28.0 * inhale + 38.0 * choo - 22.0 * cam_hold - 7.0 * recoil
        torso_lean = 7.0 * (h1 - h2) - 9.0 * wipe_w * math.sin(wipe_u * math.pi)
        torso_twist = 6.0 * (h2 - h1) - 11.0 * wipe_w * math.sin(wipe_u * math.pi)
        self.torso(p, pitch=torso_pitch, twist=torso_twist, lean=torso_lean, w_split=0.45)

        for which in (0, 1):
            shrug = 20.0 * inhale - 12.0 * choo + 5.0 * cam_hold
            sweep = 14.0 * inhale - 20.0 * choo
            self.collar(p, which, shrug=shrug, sweep=sweep)

        h_pitch = 6.0 * h3 + 14.0 * choo + 8.0 * cam_hold - 4.0 * recoil + 6.0 * wipe_w
        h_yaw = 4.0 * (h1 - h2) + 11.0 * wipe_w * (1.0 - 2.0 * wipe_u)
        h_roll = 5.0 * (h2 - h1) - 7.0 * wipe_w
        self.head_act(p, pitch=h_pitch, yaw=h_yaw, roll=h_roll, neck_share=0.58)

        h, face, up, side = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        blast_w = D.ramp(t, 0.43, 0.50, D.ease_out) * (1.0 - D.ramp(t, 0.68, 0.79))
        inh_w = D.ramp(t, 0.02, 0.14) * (1.0 - D.ramp(t, 0.43, 0.50))
        for which, sign in ((0, 1.0), (1, -1.0)):
            gather = h + w_side * sign * (126.0 - 20.0 * h3) + w_up * (25.0 + 38.0 * inhale) + fwd * 90.0
            flung = h + w_side * sign * 265.0 - fwd * 175.0 - w_up * (55.0 - 28.0 * recoil)
            if blast_w > 0.01 and inh_w > 0.01:
                u_arc = D.ramp(t, 0.43, 0.50, D.ease_out)
                want = D.swing_arc(h, gather - h, flung - h, u_arc, out_boost=0.24, lift=30.0)
                w = max(inh_w, blast_w)
            elif inh_w >= blast_w:
                want = gather
                w = inh_w
            else:
                want = flung
                w = blast_w
            if which == 0 and wipe_w > 0.01:
                nose_a = h + face * 118.0 - up * 52.0 + side * 82.0
                nose_b = h + face * 118.0 - up * 48.0 - side * 78.0
                wipe_pt = D.arc_lerp(nose_a, nose_b, wipe_u, face * 26.0 - up * 16.0)
                if w > 0.01:
                    want = want * (1.0 - wipe_w) + wipe_pt * wipe_w
                    w = max(w, wipe_w)
                else:
                    want = wipe_pt
                    w = wipe_w
            if w > 0.01:
                pole = w_side * sign - w_up * (0.65 if which == 0 and wipe_w > 0.3 else 0.35)
                self.arm(p, which, want, pole=pole, weight=min(1.0, w), max_frac=0.905)
                wp = -20.0 * inhale + 24.0 * blast_w
                wr = sign * (14.0 * inhale - 24.0 * blast_w) + (22.0 * wipe_w if which == 0 else 0.0)
                self.flick_wrist(p, which, pitch=wp, roll=wr)

        # Escalating pre-sneeze inhalation 15 Hz tremor + post-blast sneeze-whiplash knockback recoil!
        t_f = t * 39.0
        pre_trem = D.ramp(t, 0.14, 0.42, D.ease_in) * (1.0 - D.ramp(t, 0.44, 0.50))
        post_trem = D.window(t, 0.50, 0.72, fade_in=0.04, fade_out=0.08)
        self.shudder(p, t_f, 0.90 * pre_trem + 0.70 * post_trem,
                     torso_deg=4.4, arm_deg=4.6, head_deg=1.5, collar_deg=4.6, seed=5)
        D.recoil_knockback(p, t_f, 20.5, 11.0, fwd, w_side, back_deg=14.0, twist_deg=12.0, arm_flail=16.0)

    def gall_b(self, p, f, n, t):
        # Swat (Berserk Dance, 57f):
        # Feral cursed-spasm windmilling claw-swats with violent claw-swipe recoils & 15 Hz panic tremor!
        env = D.window(t, 0.0, 1.0, fade_in=0.09, fade_out=0.14)
        a0 = t * math.tau * 3.8
        a1 = a0 + 2.65
        s0 = _shaped_wave(a0, 0.36)
        c0 = math.cos(a0 + 0.36 * math.sin(a0))
        s1 = _shaped_wave(a1, 0.36)
        c1 = math.cos(a1 + 0.36 * math.sin(a1))

        self.torso(p, pitch=(9.0 + 11.0 * math.sin(2.0 * a0)) * env,
                   twist=26.0 * s0 * env,
                   lean=17.0 * c0 * env, w_split=0.45)

        self.collar(p, 0, shrug=(9.0 + 15.0 * s0) * env, sweep=15.0 * c0 * env)
        self.collar(p, 1, shrug=(9.0 + 15.0 * s1) * env, sweep=15.0 * c1 * env)

        self.head_act(p, pitch=7.0 * math.sin(2.0 * a0 - 0.5) * env,
                      yaw=12.0 * math.sin(a0 - 0.55) * env,
                      roll=11.0 * math.cos(a0 - 0.55) * env, neck_share=0.60)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        for which, sign, sw, cw, rad_scale in ((0, 1.0, s0, c0, 1.0), (1, -1.0, s1, c1, 1.12)):
            target = (h + w_side * sign * (128.0 + 36.0 * rad_scale * sw)
                      + fwd * (118.0 + 96.0 * rad_scale * cw)
                      + w_up * (55.0 + 112.0 * rad_scale * sw))
            self.arm(p, which, target, pole=w_side * sign - fwd * 0.35 - w_up * 0.25,
                     weight=env, max_frac=0.90)
            self.flick_wrist(p, which, pitch=24.0 * cw * env, roll=sign * 22.0 * sw * env)

        # Unhinged cursed spasm + violent claw-swipe recoil kicks + 15 Hz feral tremor!
        t_f = t * 56.0
        D.cursed_spasm(p, t_f, fwd, w_side, amp=0.32 * env, freq=1.7, head_deg=0.7)
        D.recoil_knockback(p, t_f, 16.0, 9.0, fwd, w_side, back_deg=14.0, twist_deg=14.0, arm_flail=16.0)
        D.recoil_knockback(p, t_f, 34.0, 10.0, fwd, w_side, back_deg=16.0, twist_deg=-14.0, arm_flail=18.0)
        self.shudder(p, t_f, 0.85 * env, torso_deg=4.5, arm_deg=4.6, head_deg=0.9, collar_deg=4.6, seed=7)

    # ========================================================================================================
    # 2-1 STATIC SHOCK (DEATHGIG) — VIOLENT HIGH-VOLTAGE ELECTRO-SEIZURE & heavy-slam recoil!
    # ========================================================================================================
    def _scuff_legs(self, p: K.Pose, phase: float, amp: float):
        """Comedic heavy slipper-shuffle stride: shaped thigh drag, natural knee bend on recovery,
        and big blue slippers scraping flat on the carpet instead of stiff straight pendulum legs."""
        if amp <= 1e-4:
            return
        _, _, side = self.torso_axes(p)
        s = _shaped_wave(phase, 0.22)
        for idx, sign in ((0, 1.0), (1, -1.0)):
            thigh, shin, ankle = self.spec["legs"][idx]
            stride = s * sign
            p.turn(thigh, side, 11.0 * amp * stride)
            knee_bend = 11.0 * amp * (0.35 + 0.65 * max(0.0, -stride))
            p.turn(shin, side, -knee_bend)
            p.turn(ankle, side, -9.0 * amp * stride + 5.0 * amp * max(0.0, -stride))

    def deathgig_idle(self, p, f, n, t):
        # Heavy bathrobe slipper-shuffle building static charge, spiked by sudden mini static-zap jolts!
        th = 3.0 * math.tau * f / n
        s = _shaped_wave(th, 0.22)
        c = math.cos(th)
        b = _breath(math.tau * f / n)
        # Periodic static-spark twitch right on the peak of scuff cycle 2 (stays cleanly < 90 pop!)
        zap_tick = D.window(f, 36, 46, fade_in=2.5, fade_out=3.0)

        self._scuff_legs(p, th, 1.0)

        self.torso(p, pitch=7.0 + 4.5 * math.sin(2.0 * th - 0.4) + 3.0 * b - 5.0 * zap_tick,
                   twist=-13.0 * s,
                   lean=10.0 * c, w_split=0.46)

        self.collar(p, 0, shrug=8.0 + 5.0 * math.sin(th - 0.5) + 9.0 * zap_tick, sweep=6.0 * s)
        self.collar(p, 1, shrug=8.0 - 5.0 * math.sin(th - 0.5) + 9.0 * zap_tick, sweep=-6.0 * s)

        self.head_act(p, pitch=9.0 + 4.5 * math.sin(2.0 * th - 0.8) - 4.0 * zap_tick,
                      yaw=11.0 * math.sin(math.tau * f / n - 0.4),
                      roll=-6.0 * math.cos(th - 0.6))

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        for which, sign in ((0, 1.0), (1, -1.0)):
            target = (h + w_side * sign * (245.0 + 18.0 * c)
                      - w_up * (295.0 + 22.0 * math.sin(2.0 * th - 0.6))
                      + fwd * (115.0 + 38.0 * s * sign))
            self.arm(p, which, target, pole=w_side * sign - w_up * 0.25, max_frac=0.90)
            self.flick_wrist(p, which, pitch=-12.0 + 10.0 * s * sign, roll=sign * 10.0 * c)

        self.shudder(p, f, 0.52 * zap_tick, torso_deg=3.2, arm_deg=3.2, head_deg=1.2, collar_deg=3.8, seed=2)

    def deathgig_intro(self, p, f, n, t):
        # Innocent bathrobe slipper-shuffle looking down -> ABRUPT HIGH-VOLTAGE ELECTRO-SEIZURE
        # (`deadpan_whip` + 15 Hz shudder!) -> UNHINGED CHARGED ARM-GRAB LUNGE at the camera!
        shuf_w = 1.0 - D.ramp(f, 36, 44)
        shuf_ph = f * math.tau / 18.0
        self._scuff_legs(p, shuf_ph, 1.15 * shuf_w)

        # Abrupt deadpan-whip static seizure at f=39..55, then unhinged charged grab lunge f=54..69
        shock = D.deadpan_whip(f, 38.0, 44.0, 54.0, hold_amp=0.04, over=1.30, end=1.0) * (1.0 - D.ramp(f, 67, 76))
        seize_w = D.window(f, 41, 66, fade_in=3.5, fade_out=5.0)
        lunge = D.deadpan_whip(f, 52.0, 57.0, 66.0, hold_amp=0.0, over=1.26, end=0.95) * (1.0 - D.ramp(f, 67, 75))
        look_down = D.window(f, 2, 43, fade_in=7.0, fade_out=6.0)

        s = _shaped_wave(shuf_ph, 0.20)
        c = math.cos(shuf_ph)
        pitch = 6.0 * look_down - 14.0 * shock + 14.0 * lunge
        twist = -15.0 * s * shuf_w + 14.0 * lunge
        lean = 11.0 * c * shuf_w - 7.0 * lunge
        self.torso(p, pitch=pitch, twist=twist, lean=lean, w_split=0.45)

        self.collar(p, 0, shrug=8.0 * shuf_w + 17.0 * shock, sweep=14.0 * lunge)
        self.collar(p, 1, shrug=8.0 * shuf_w + 16.0 * shock, sweep=-10.0 * shock)

        self.head_act(p, pitch=18.0 * look_down - 8.0 * shock + 6.0 * lunge,
                      yaw=7.0 * math.sin(f * math.pi / 12.0) * look_down - 8.0 * lunge,
                      roll=-7.0 * c * shuf_w + 8.0 * shock)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        bal_r = h + w_side * 240.0 - w_up * 260.0 + fwd * (115.0 + 35.0 * s)
        # Unhinged charged finger/hand lunge straight out (smootherstep arm launch prevents f=53 corner pop!)
        lunge_r = h + w_side * 125.0 + w_up * 70.0 + fwd * 330.0
        k_l = D.ramp(f, 50, 61, D.smootherstep) * (1.0 - D.ramp(f, 67, 75))
        r_want = D.swing_arc(h, bal_r - h, lunge_r - h, k_l, out_boost=0.16, lift=26.0)
        self.arm(p, 0, r_want, pole=w_side - w_up * 0.45, weight=D.ramp(f, 4, 10) * (1.0 - D.ramp(f, 69, 76)), max_frac=0.90)
        self.flick_wrist(p, 0, pitch=-18.0 * lunge, roll=16.0 * shock)

        bal_l = h - w_side * 240.0 - w_up * 260.0 + fwd * (115.0 - 20.0 * s)
        pop_l = h - w_side * 290.0 - w_up * 60.0 + fwd * 60.0
        l_want = D.arc_lerp(bal_l, pop_l, max(0.0, min(1.0, shock)), -w_side * 45.0 + w_up * 30.0)
        self.arm(p, 1, l_want, pole=-w_side - w_up * 0.3, weight=D.ramp(f, 4, 10) * (1.0 - D.ramp(f, 69, 76)), max_frac=0.90)
        self.flick_wrist(p, 1, roll=-16.0 * shock)

        # High-voltage 15 Hz electro-seizure shudder on reveal!
        self.shudder(p, f, 0.72 * seize_w, torso_deg=3.6, arm_deg=3.2, head_deg=1.4, collar_deg=4.2, seed=4)

    def deathgig_a(self, p, f, n, t):
        # Shuffle (Gigadunk, 72f):
        # Manic charged carpet-scuff march with escalating 15 Hz static buzz -> crackling sky leap ->
        # MASSIVE HEAVY-SLAM RECOIL (`deadpan_whip` + `recoil_knockback` + electro-seizure convulsion)!
        march = 1.0 - D.ramp(t, 0.42, 0.50)
        leap = D.window(t, 0.44, 0.63, fade_in=0.05, fade_out=0.04)
        slam = D.deadpan_whip(t, 0.60, 0.65, 0.76, hold_amp=0.0, over=1.32, end=1.0) * (1.0 - D.ramp(t, 0.85, 0.93))
        recoil = D.spring_rebound((t - 0.64) * 71.0, freq=0.68, decay=0.20, duration=17.0)

        scuff_ph = t * math.tau * 8.5
        self._scuff_legs(p, scuff_ph, 1.15 * march)

        s = _shaped_wave(scuff_ph, 0.24)
        c = math.cos(scuff_ph)
        pitch = 16.0 * march - 14.0 * leap + 26.0 * slam - 7.0 * recoil
        twist = -18.0 * s * march
        lean = 12.0 * c * march
        self.torso(p, pitch=pitch, twist=twist, lean=lean, w_split=0.45)

        for which, sign in ((0, 1.0), (1, -1.0)):
            shrug = (12.0 + 6.0 * s * sign) * march + 16.0 * leap - 8.0 * slam
            sweep = 8.0 * s * sign * march - 16.0 * leap + 16.0 * slam
            self.collar(p, which, shrug=shrug, sweep=sweep)

        self.head_act(p, pitch=12.0 * march - 3.0 * leap + 6.0 * slam - 2.5 * recoil,
                      yaw=6.0 * c * march)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        arm_w = D.ramp(t, 0.02, 0.08) * (1.0 - D.ramp(t, 0.84, 0.94))
        for which, sign in ((0, 1.0), (1, -1.0)):
            m_pt = h + w_side * sign * (245.0 + 20.0 * c) - w_up * 260.0 + fwd * (105.0 + 55.0 * s * sign)
            l_pt = h + w_side * sign * 245.0 + w_up * 165.0 + fwd * 25.0
            s_pt = h + w_side * sign * 255.0 - w_up * (195.0 - 30.0 * recoil) + fwd * (245.0 + 20.0 * math.sin(t * math.tau * 6.0))
            w_m, w_l, w_s = max(0.0, march), max(0.0, leap), max(0.0, slam)
            tot = max(w_m + w_l + w_s, 1e-6)
            want = (m_pt * w_m + l_pt * w_l + s_pt * w_s) / tot + w_side * sign * (40.0 * leap)
            self.arm(p, which, want, pole=w_side * sign - w_up * 0.2, weight=arm_w * min(1.0, tot), max_frac=0.90)
            self.flick_wrist(p, which, pitch=-16.0 * leap + 16.0 * slam, roll=sign * 14.0 * leap)

        # Escalating march charge buzz -> max-voltage leap shudder -> heavy slam impact knockback & convulsion!
        t_f = t * 71.0
        in_f7 = D.ramp(t, 0.65, 0.70)
        charge_buzz = 0.60 * D.ramp(t, 0.15, 0.45) * march + 0.90 * leap + 0.35 * D.window(t, 0.66, 0.88, fade_in=0.05, fade_out=0.07)
        self.shudder(p, t_f, charge_buzz, torso_deg=4.2 * (1.0 - 0.35 * in_f7),
                     arm_deg=4.0 * (1.0 - 0.55 * in_f7), head_deg=0.9, collar_deg=4.5, seed=6)
        D.recoil_knockback(p, t_f, 45.0, 14.0, fwd, w_side, back_deg=14.0, twist_deg=12.0, arm_flail=6.0)

    def deathgig_b(self, p, f, n, t):
        # Doorknob (Livewire, 69f):
        # Eerie deadpan agonizing slow reach with one trembling finger -> EXPLOSIVE 50,000-VOLT
        # ELECTRO-SEIZURE SHUDDER (`deadpan_whip` + full 15 Hz `±5 deg` shudder + `recoil_knockback`!)
        # while keeping Leo's shocked face clearly visible against FF7's c12 back-arch!
        reach = D.ramp(t, 0.04, 0.46, D.ease_in_out) * (1.0 - D.ramp(t, 0.49, 0.56))
        zap = D.deadpan_whip(t, 0.51, 0.57, 0.66, hold_amp=0.0, over=1.30, end=1.0) * (1.0 - D.ramp(t, 0.86, 0.98))
        seize_w = D.window(t, 0.53, 0.92, fade_in=0.05, fade_out=0.09)
        recoil = D.spring_rebound((t - 0.54) * 68.0, freq=0.66, decay=0.18, duration=18.0)

        # Counter-pitch cleanly during c12 so his face stays 100% visible during the electro-seizure!
        c12_cam = D.window(t, 0.56, 0.95, fade_in=0.07, fade_out=0.10)
        torso_pitch = 6.0 * reach - 12.0 * zap + 26.0 * c12_cam - 6.0 * recoil
        torso_twist = 18.0 * reach - 14.0 * zap + 10.0 * seize_w * math.sin(t * math.tau * 7.0)
        torso_lean = -8.0 * reach + 10.0 * zap + 9.0 * seize_w * math.cos(t * math.tau * 7.0)
        self.torso(p, pitch=torso_pitch, twist=torso_twist, lean=torso_lean, w_split=0.45)

        self.collar(p, 0, shrug=4.0 * reach + 19.0 * zap, sweep=15.0 * reach - 14.0 * zap)
        self.collar(p, 1, shrug=6.0 * reach + 19.0 * zap, sweep=-14.0 * reach - 14.0 * zap)

        self.head_act(p, pitch=-4.0 * reach + 12.0 * c12_cam - 6.0 * zap,
                      yaw=-8.0 * reach + 10.0 * seize_w * math.sin(t * math.tau * 4.5),
                      roll=-6.0 * reach + 8.0 * zap)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        near_r = h + fwd * 145.0 - w_up * 195.0 + w_side * 165.0
        # Escalating pre-contact fingertip tremor!
        trem = 16.0 * math.sin(t * math.tau * 13.0) * D.ramp(t, 0.28, 0.47) * (1.0 - D.ramp(t, 0.48, 0.52))
        far_r = h + fwd * 415.0 - w_up * 135.0 + w_side * (85.0 + trem) + w_up * (0.65 * trem)
        sh_a = t * math.tau * 11.0
        zap_r = (h + w_side * (185.0 + 48.0 * seize_w * math.sin(sh_a))
                 - w_up * (55.0 - 60.0 * seize_w * math.cos(sh_a))
                 + fwd * (185.0 + 30.0 * seize_w * math.sin(sh_a)))
        u_reach = D.ramp(t, 0.04, 0.46, D.ease_in_out)
        r_pre = D.arc_lerp(near_r, far_r, u_reach, w_side * 35.0 - w_up * 20.0)
        u_zap = D.ramp(t, 0.51, 0.59, D.ease_out)
        r_want = D.swing_arc(h, r_pre - h, zap_r - h, u_zap, out_boost=0.14, lift=45.0)
        r_w = D.ramp(t, 0.02, 0.08) * (1.0 - D.ramp(t, 0.88, 0.98))
        self.arm(p, 0, r_want, pole=w_side - w_up * 0.35, weight=r_w, max_frac=0.90)
        self.flick_wrist(p, 0, pitch=30.0 * seize_w * math.cos(sh_a - 0.5) - 12.0 * reach,
                         roll=32.0 * seize_w * math.sin(sh_a - 0.5))

        l_reach = h - w_side * 265.0 - w_up * 165.0 + fwd * 25.0
        l_zap = h - w_side * 305.0 + w_up * (55.0 + 25.0 * recoil) + fwd * 55.0
        l_want = D.arc_lerp(l_reach, l_zap, u_zap, -w_side * 45.0 + w_up * 35.0)
        self.arm(p, 1, l_want, pole=-w_side - w_up * 0.25, weight=r_w, max_frac=0.90)
        self.flick_wrist(p, 1, roll=-18.0 * zap)

        # FULL VIOLENT HIGH-VOLTAGE 15 Hz ELECTRO-SEIZURE SHUDDER + knockback (starts cleanly in f11 -> c12!)
        t_f = t * 68.0
        pre_zap_t = 0.42 * D.ramp(t, 0.34, 0.46) * (1.0 - D.ramp(t, 0.47, 0.50))
        c12_cap = 0.62 if t > 0.58 else 0.95
        self.shudder(p, t_f, pre_zap_t + c12_cap * seize_w,
                     torso_deg=4.6, arm_deg=4.4, head_deg=1.6, collar_deg=4.8, seed=9)
        D.recoil_knockback(p, t_f, 37.5, 13.0, fwd, w_side, back_deg=14.0, twist_deg=14.0, arm_flail=8.0)

    # ========================================================================================================
    # 3-1 HOT TOWEL (HELLMASK) — Eerie steaming-towel stillness -> ABRUPT SLASHER-HORROR WHIP-LUNGES!
    # ========================================================================================================
    def hellmask_idle(self, p, f, n, t):
        # Eerie steaming-towel stillness (slow hypnotic barber breathing, clippers poised ominously on left)
        # pierced by a creepy sudden slasher shoulder/free-hand shudder!
        th = math.tau * f / n
        b0 = _breath(th)
        b1 = _breath(th - 0.55)
        sw = math.sin(th)
        cw = math.cos(th)
        twitch = D.window(f, 12, 20, fade_in=2.5, fade_out=2.5)

        self.torso(p, pitch=4.0 + 4.5 * b0, twist=7.0 * cw, lean=5.5 * sw, w_split=0.45)
        self.collar(p, 1, shrug=6.0 + 3.5 * b1, sweep=4.0 * cw)
        self.collar(p, 0, shrug=3.0 + 3.0 * b1 + 6.0 * twitch, sweep=4.0)

        self.head_act(p, pitch=4.0 + 4.5 * math.sin(2.0 * th - 0.6),
                      yaw=-5.5 * cw, roll=5.0 * math.sin(th - 0.7), neck_share=0.42)

        h, face, up, side = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        # Clippers held ominously poised with clean reset_from_ref=True + stabilized wrist so blade never pops!
        clip_pt = (h - w_side * (190.0 + 16.0 * cw)
                   - w_up * (45.0 - 16.0 * sw)
                   + fwd * (135.0 + 14.0 * math.sin(2.0 * th)))
        self.arm(p, 1, clip_pt, pole=-w_side - w_up * 0.55, max_frac=0.89, reset_from_ref=True)
        self.flick_wrist(p, 1, pitch=4.0 * sw, roll=-4.0 * cw)

        pat = abs(math.sin(2.0 * th))
        towel_pt = h + face * 108.0 + side * (56.0 + 14.0 * math.sin(2.0 * th)) - up * (16.0 + 22.0 * pat)
        self.arm(p, 0, towel_pt, pole=w_side - w_up * 0.75, max_frac=0.89, reset_from_ref=True)
        self.flick_wrist(p, 0, pitch=12.0 * math.sin(2.0 * th - 0.5))

        # Creepy slasher-horror micro-shudder on torso & free hand (kept gentle on long blade so f0 pop < 110!)
        self.shudder(p, f, 0.45 * twitch, torso_deg=2.6, arm_deg=1.6, head_deg=1.4, collar_deg=3.5, seed=11)

    def hellmask_intro(self, p, f, n, t):
        # Eerie steaming-towel stillness after rising off the floor (f=20..44) -> ABRUPT SLASHER-HORROR
        # WHIP-LUNGE (`deadpan_whip` at f=44..52!) brandishing the giant clippers + manic horror tremor!
        up_w = D.ramp(f, 20, 30)
        lean_in = up_w * (1.0 - 0.48 * D.ramp(f, 46, 64))
        # Eerie deadpan spa stillness while pressing the towel -> abrupt Psycho-slasher whip lunge!
        press = D.window(f, 20, 48, fade_in=7.0, fade_out=5.0)
        slash = D.deadpan_whip(f, 44.0, 50.0, 60.0, hold_amp=0.04, over=1.30, end=1.0) * (1.0 - D.ramp(f, 70, 78))
        trem_w = D.window(f, 47, 68, fade_in=3.0, fade_out=5.0)
        sway = math.sin(f * math.tau / 28.0)

        self.torso(p, pitch=17.0 * lean_in + 8.0 * slash,
                   twist=5.0 * sway * press - 18.0 * slash,
                   lean=5.0 * sway * press + 8.0 * slash, w_split=0.45)

        self.collar(p, 1, shrug=4.0 * press + 15.0 * slash, sweep=14.0 * slash)
        self.collar(p, 0, shrug=4.0 * press + 8.0 * slash, sweep=10.0 * press + 8.0 * slash)

        self.head_act(p, pitch=8.0 * lean_in - 6.0 * slash,
                      yaw=5.0 * sway * press + 13.0 * slash,
                      roll=5.0 * sway * press - 10.0 * slash, neck_share=0.45)

        h, face, up, side = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        towel_l = h + face * 108.0 - side * 72.0 - up * 16.0
        # Smooth-onset slasher lunge on clippers arm (starts gliding cleanly once Hellmasker is upright at f=25!)
        up_w_clip = D.ramp(f, 25, 41, D.smootherstep)
        u_sl = D.ramp(f, 43, 55, D.smootherstep)
        slash_l = h - w_side * 165.0 + w_up * (20.0 + 22.0 * u_sl) + fwd * (115.0 + 95.0 * u_sl)
        c_want = D.swing_arc(h, towel_l - h, slash_l - h, u_sl, out_boost=0.14, lift=20.0)
        self.arm(p, 1, c_want, pole=-w_side - w_up * 0.60, weight=up_w_clip, max_frac=0.89, reset_from_ref=True)
        self.flick_wrist(p, 1, pitch=5.0 * u_sl, roll=-4.0 * u_sl)

        towel_r = h + face * 108.0 + side * 62.0 - up * (14.0 + 10.0 * math.sin(f * math.pi / 6.0))
        grab_r = h + fwd * 210.0 + w_side * 135.0 - w_up * 35.0
        r_want = D.arc_lerp(towel_r, grab_r, max(0.0, min(1.0, slash)), w_side * 40.0 + w_up * 20.0)
        self.arm(p, 0, r_want, pole=w_side - w_up * 0.70, weight=up_w, max_frac=0.89, reset_from_ref=True)
        self.flick_wrist(p, 0, pitch=14.0 * max(0.0, min(1.0, slash)))

        # Manic slasher-horror shudder kept tight on blade arm so f3 pop < 90!
        self.shudder(p, f, 0.36 * trem_w, torso_deg=2.2, arm_deg=1.1, head_deg=1.4, collar_deg=3.6, seed=13)

    def hellmask_a(self, p, f, n, t):
        # Little off the Top (Splattercombo, 125f):
        # Eerie deadpan barber stare on approach (t=0.04..0.22) -> ABRUPT SLASHER-HORROR WHIP-LUNGES
        # (`deadpan_whip`) mowing across the victim's scalp + manic horror tremor!
        env = D.window(t, 0.04, 0.96, fade_in=0.07, fade_out=0.07)
        stare = D.window(t, 0.05, 0.24, fade_in=0.05, fade_out=0.04)
        erupt = D.deadpan_whip(t, 0.20, 0.25, 0.34, hold_amp=0.04, over=1.30, end=1.0) * (1.0 - D.ramp(t, 0.87, 0.94))
        mow_w = max(0.0, min(1.0, erupt))
        fin = D.window(t, 0.85, 0.96, fade_in=0.04, fade_out=0.05)

        a = max(0.0, (t - 0.21) / 0.67) * math.tau * 4.8
        sw = _shaped_wave(a, 0.34)
        cw = math.cos(a + 0.34 * math.sin(a))

        self.torso(p, pitch=(9.0 + 7.0 * sw * mow_w) * env - 10.0 * fin,
                   twist=(18.0 * cw * mow_w - 10.0 * stare),
                   lean=(9.0 * sw * mow_w + 5.0 * stare), w_split=0.45)

        self.collar(p, 1, shrug=6.0 * stare + (7.0 + 11.0 * sw) * mow_w,
                    sweep=-6.0 * stare + 14.0 * cw * mow_w)
        self.collar(p, 0, shrug=5.0 * env, sweep=12.0 * env)

        self.head_act(p, pitch=7.0 * env - 7.0 * fin,
                      yaw=8.0 * stare - 12.0 * cw * mow_w,
                      roll=9.0 * sw * mow_w + 7.0 * stare, neck_share=0.44)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        stare_pt = h - w_side * 195.0 + w_up * 45.0 + fwd * 125.0
        mow_pt = (h + fwd * (240.0 + 62.0 * sw)
                  - w_side * (45.0 + 108.0 * cw)
                  - w_up * (10.0 - 38.0 * math.sin(2.0 * a)))
        fin_pt = h - w_side * 185.0 + w_up * 55.0 + fwd * 125.0
        tot = max(stare + mow_w + fin, 1e-6)
        c_want = (stare_pt * stare + mow_pt * mow_w + fin_pt * fin) / tot
        self.arm(p, 1, c_want, pole=-w_side - w_up * 0.55, weight=env, max_frac=0.89, reset_from_ref=True)
        self.flick_wrist(p, 1, pitch=7.0 * sw * mow_w, yaw=-6.0 * cw * mow_w)

        steady_pt = h + fwd * (248.0 - 16.0 * sw * mow_w) + w_side * 95.0 - w_up * (100.0 + 16.0 * cw * mow_w)
        self.arm(p, 0, steady_pt, pole=w_side - w_up * 0.35, weight=env, max_frac=0.89, reset_from_ref=True)
        self.flick_wrist(p, 0, pitch=-10.0 * env)

        # Manic horror tremor during the mowing frenzy (kept controlled on blade so f7 pop < 290!)
        t_f = t * 124.0
        self.shudder(p, t_f, 0.72 * mow_w, torso_deg=3.4, arm_deg=2.6, head_deg=1.5, collar_deg=4.2, seed=15)

    def hellmask_b(self, p, f, n, t):
        # Sideburns (Nightmare, 129f):
        # Eerie steaming-towel stillness -> ABRUPT SLASHER WHIP-LUNGE trim burst -> uncanny deadpan
        # step-back symmetry appraisal -> ABRUPT SECOND SLASHER WHIP-LUNGE & PSYCHO SNIP + horror tremor!
        env = D.window(t, 0.04, 0.97, fade_in=0.07, fade_out=0.07)
        # Deadpan stare (0.04..0.21) -> Whip burst 1 (0.21..0.44) -> Eerie calm appraisal (0.44..0.58)
        # -> Whip burst 2 + final Psycho snip (0.58..0.88)!
        burst1 = D.deadpan_whip(t, 0.20, 0.25, 0.33, hold_amp=0.03, over=1.28, end=1.0) * (1.0 - D.ramp(t, 0.42, 0.47))
        judge = D.window(t, 0.43, 0.59, fade_in=0.04, fade_out=0.04)
        burst2 = D.deadpan_whip(t, 0.57, 0.62, 0.70, hold_amp=0.03, over=1.30, end=1.0) * (1.0 - D.ramp(t, 0.86, 0.93))
        snip = D.deadpan_whip(t, 0.75, 0.79, 0.86, hold_amp=0.0, over=1.32, end=0.0)
        work = max(0.0, min(1.0, burst1 + burst2))

        st_a = max(0.0, (t - 0.18) / 0.68) * math.tau * 5.2
        stroke = _shaped_wave(st_a, 0.34)

        self.torso(p, pitch=10.0 * work - 16.0 * judge + 8.0 * snip,
                   twist=14.0 * work - 15.0 * judge + 8.0 * stroke * work,
                   lean=-8.0 * work + 11.0 * judge, w_split=0.45)

        self.collar(p, 1, shrug=6.0 * work + 12.0 * judge + 11.0 * snip,
                    sweep=12.0 * work - 11.0 * judge)
        self.collar(p, 0, shrug=5.0 * env, sweep=9.0 * work)

        self.head_act(p, pitch=7.0 * work - 8.0 * judge + 10.0 * snip,
                      yaw=15.0 * work - 15.0 * judge,
                      roll=14.0 * work - 16.0 * judge, neck_share=0.44)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        trim_pt = (h + fwd * (242.0 + 22.0 * math.cos(st_a))
                   - w_side * (55.0 + 18.0 * math.sin(st_a))
                   - w_up * (52.0 + 42.0 * stroke + 34.0 * snip))
        judge_pt = h + fwd * 145.0 - w_side * 185.0 + w_up * 20.0
        stare_pt = h + fwd * 155.0 - w_side * 175.0 - w_up * 20.0
        pre_pt = D.arc_lerp(stare_pt, trim_pt, work, -w_side * 30.0 + w_up * 18.0)
        c_want = D.arc_lerp(pre_pt, judge_pt, judge, -w_side * 35.0 + w_up * 22.0)
        self.arm(p, 1, c_want, pole=-w_side - w_up * 0.5, weight=env, max_frac=0.89, reset_from_ref=True)
        self.flick_wrist(p, 1, pitch=7.0 * stroke * work + 8.0 * snip)

        frame_pt = h + fwd * (232.0 - 65.0 * judge) + w_side * (120.0 + 35.0 * judge) - w_up * (55.0 - 25.0 * judge)
        self.arm(p, 0, frame_pt, pole=w_side - w_up * 0.35, weight=env, max_frac=0.89, reset_from_ref=True)
        self.flick_wrist(p, 0, roll=12.0 * judge)

        # Manic slasher tremor during active bursts (silence during eerie deadpan stare & appraisal!)
        t_f = t * 128.0
        self.shudder(p, t_f, 0.58 * work * (1.0 - judge),
                     torso_deg=3.0, arm_deg=2.2, head_deg=1.4, collar_deg=4.0, seed=17)

    def clippings(self, p, f, which, t):
        """Hair clippings off the clippers (T392, T635 smooth unfold): two fans of chips on the mask-strap
        bones 6 and 8 (children of the head through 5 and 7). Folded cleanly inside the chest between cuts
        (tilted slightly off-axis so `aim()` never hits the 180-deg antipodal flip); smoothly unfolds out
        past the clipper blade and flutters while cutting with zero pop flags."""
        rot, org = p.world()
        if which == "a":
            spray = D.window(t, 0.07, 0.93, fade_in=0.075, fade_out=0.075, curve=D.smootherstep)
        elif which == "b":
            spray = D.window(t, 0.18, 0.81, fade_in=0.075, fade_out=0.075, curve=D.smootherstep)
        else:
            spray = 0.0
        spine = K.unit(org[1] - org[5])
        fwd, _, _ = self.torso_axes(p)
        d_up = K.unit(-spine + 0.12 * fwd)
        d_dn = K.unit(spine + 0.12 * fwd)
        # Reset clipping bones from rest before aiming so no FF7 twist or antipodal flip occurs
        for b in (5, 6, 7, 8):
            p.local[b] = self.rest.local[b].copy()
        if spray <= 1e-4:
            for b, d in ((5, d_up), (6, d_dn), (7, d_up), (8, d_dn)):
                p.aim(b, d)
            return
        h, face, up, side = self.frame(p)
        blade = org[24] + rot[24] @ np.array([0.0, 0.0, -self.blade])
        fl_a = 125.0 + 48.0 * (0.5 + 0.5 * math.sin(f * 0.85))
        fl_b = 195.0 + 48.0 * (0.5 + 0.5 * math.cos(f * 0.95))
        q_fold = p.copy()
        for b, d in ((5, d_up), (6, d_dn), (7, d_up), (8, d_dn)):
            q_fold.aim(b, d)
        q_spray = p.copy()
        q_spray.aim(5, blade - q_spray.joint(5))
        q_spray.aim(6, blade + up * fl_a + face * 28.0 * math.sin(f * 0.75) - q_spray.joint(6))
        q_spray.aim(7, blade - q_spray.joint(7))
        q_spray.aim(8, blade + up * fl_b + face * 50.0 - side * 32.0 * math.cos(f * 0.75) - q_spray.joint(8))
        for b in (5, 6, 7, 8):
            p.local[b] = K.slerp(q_fold.local[b], q_spray.local[b], spray)
        spin_w = spray * spray
        if spin_w > 0.05:
            p.spin(6, K.axis_angle(p.direction(6), 20.0 * math.sin(f * 0.8) * spin_w))
            p.spin(8, K.axis_angle(p.direction(8), -20.0 * math.cos(f * 0.8) * spin_w))

    # ========================================================================================================
    # 4-1 JERRY! HELLO! (CHAOS) — APOCALYPTIC UNHINGED UNCLE LEO! Deadpan hover -> manic 4-arm convulsions!
    # ========================================================================================================
    def _chaos_wings(self, p: K.Pose, open_deg: float, wave_phase: float, wave_amp: float,
                     wrap_deg: float = 0.0):
        """Animate CHAOS's giant coat-sleeved wing-arms (11-13 and 16-18) with Disney successive breaking
        of joints so ALL FOUR of Uncle Leo's arms wave 'HELLO!!' and wrap in Big Hug!"""
        fwd, up, _ = self.torso_axes(p)
        for idx, sign in ((0, 1.0), (1, -1.0)):
            u_b, f_b, h_b = self.spec["wings"][idx]
            ph = wave_phase + (0.0 if idx == 0 else 1.25)
            p.turn(u_b, fwd, sign * (open_deg + 0.35 * wave_amp * math.sin(ph)))
            if abs(wrap_deg) > 1e-3:
                p.turn(u_b, up, -sign * wrap_deg)
            p.turn(f_b, fwd, sign * (0.4 * open_deg + 0.65 * wave_amp * math.sin(ph - 0.65)))
            if abs(wrap_deg) > 1e-3:
                p.turn(f_b, up, -sign * (0.75 * wrap_deg))
            p.turn(h_b, fwd, sign * (wave_amp * math.sin(ph - 1.2)))
            p.turn(h_b, up, sign * (0.55 * wave_amp * math.cos(ph - 1.2)))

    def _chaos_float_legs(self, p: K.Pose, phase: float, amp: float = 1.0, knee_relax: float = 12.0):
        """Weightless buoyant counter-sway on CHAOS's floating pelvis & dangling legs; `_unlock_limbs`
        guarantees zero straight-knee locks on every frame."""
        fwd, _, side = self.torso_axes(p)
        p.turn(self.spec["pelvis"], fwd, 6.5 * amp * math.sin(phase - 0.8))
        p.turn(self.spec["pelvis"], side, 5.0 * amp * math.cos(phase - 0.6))
        for idx, sign in ((0, 1.0), (1, -1.0)):
            thigh, shin, _ = self.spec["legs"][idx]
            p.turn(thigh, side, 6.0 * amp * math.sin(phase - 1.0 + sign * 0.5))
            p.turn(shin, side, -knee_relax + 4.5 * amp * math.sin(phase - 1.5 + sign * 0.5))

    def chaos_idle(self, p, f, n, t):
        # Terrifyingly polite deadpan hovering Uncle Leo, interrupted by a sudden manic beckoning twitch!
        th = math.tau * f / n
        b0 = _breath(th)
        sw = math.sin(th)
        cw = math.cos(th)
        twitch = D.window(f, 16, 26, fade_in=2.5, fade_out=3.0)

        self.torso(p, pitch=-7.0 + 5.5 * b0, twist=9.0 * cw, lean=9.0 * sw, w_split=0.45)
        self.collar(p, 0, shrug=9.0 + 5.0 * sw + 6.0 * twitch, sweep=-5.0)
        self.collar(p, 1, shrug=7.0 - 5.0 * sw + 6.0 * twitch, sweep=-5.0)

        self.head_act(p, pitch=-6.0 + 5.5 * math.sin(th - 0.65),
                      yaw=11.0 * math.sin(th - 0.4),
                      roll=7.5 * math.cos(th - 0.6), neck_share=0.42)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        a0 = 2.0 * th
        a1 = 2.0 * th + 1.35
        r_wave = h + w_side * (170.0 + 68.0 * _shaped_wave(a0, 0.24)) + w_up * (185.0 + 32.0 * math.cos(a0)) + fwd * (55.0 + 20.0 * math.sin(a0))
        l_wave = h - w_side * (182.0 + 58.0 * _shaped_wave(a1, 0.24)) + w_up * (135.0 + 28.0 * math.cos(a1)) + fwd * (65.0 + 20.0 * math.cos(a1))
        self.arm(p, 0, r_wave, pole=w_side - w_up * 0.3, max_frac=0.90)
        self.arm(p, 1, l_wave, pole=-w_side - w_up * 0.3, max_frac=0.90)
        self.flick_wrist(p, 0, roll=24.0 * math.sin(a0 - 0.7), pitch=-10.0)
        self.flick_wrist(p, 1, roll=-22.0 * math.sin(a1 - 0.7), pitch=-8.0)

        self._chaos_wings(p, open_deg=8.0, wave_phase=2.0 * th, wave_amp=20.0)
        self._chaos_float_legs(p, th, amp=1.0, knee_relax=8.0)
        # Subtle unhinged beckoning micro-shudder (wing_deg kept low so idle pop stays < 80!)
        self.shudder(p, f, 0.42 * twitch, torso_deg=2.2, arm_deg=2.4, head_deg=1.1, collar_deg=3.2, wing_deg=1.2, seed=19)

    def chaos_intro(self, p, f, n, t):
        # APOCALYPTIC UNHINGED UNCLE LEO REVEAL:
        # Eerie deadpan polite hover spotting Jerry (f=0..24) -> ABRUPT WHIP-ERUPTION (`deadpan_whip`)
        # -> VIOLENT MANIC FOUR-ARM GRABBING CONVULSIONS & 15 Hz SHUDDERING FURY!
        spot = D.antic_pulse(f, 4, 8, 13, 22, antic=-0.10, over=1.05)
        coil = D.window(f, 16, 28, fade_in=4.0, fade_out=4.0)
        erupt = D.deadpan_whip(f, 24.0, 30.0, 39.0, hold_amp=0.04, over=1.34, end=1.0) * (1.0 - D.ramp(f, 74, 81))
        fury_w = D.window(f, 28, 74, fade_in=4.0, fade_out=6.0)
        grab_lunge = D.window(f, 44, 66, fade_in=5.0, fade_out=6.0)

        self.torso(p, pitch=14.0 * coil - 16.0 * erupt + 26.0 * grab_lunge + 6.0 * math.sin(f * math.tau / 16.0) * fury_w,
                   twist=14.0 * spot + 14.0 * math.cos(f * math.tau / 15.0) * fury_w,
                   lean=12.0 * math.sin(f * math.tau / 15.0) * fury_w, w_split=0.45)

        for which in (0, 1):
            self.collar(p, which, shrug=15.0 * erupt - 6.0 * coil, sweep=12.0 * coil - 15.0 * erupt + 24.0 * grab_lunge)

        self.head_act(p, pitch=10.0 * coil - 5.0 * erupt + 8.0 * grab_lunge,
                      yaw=24.0 * spot + 10.0 * math.sin(f * math.tau / 20.0) * fury_w,
                      roll=-10.0 * spot + 9.0 * math.cos(f * math.tau / 18.0) * fury_w, neck_share=0.45)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        a0 = f * math.tau / 9.5
        a1 = a0 + 1.5
        u_shoot = D.ramp(f, 24, 33, D.ease_out)
        for which, sign, ang, h_off in ((0, 1.0, a0, 190.0), (1, -1.0, a1, 160.0)):
            coil_pt = h + w_side * sign * 125.0 - w_up * 125.0 + fwd * 95.0
            wave_pt = h + w_side * sign * (175.0 + 78.0 * _shaped_wave(ang, 0.28)) + w_up * (h_off + 34.0 * math.cos(ang)) + fwd * 60.0
            # Violent manic arm-grabbing lunges right toward the camera!
            grab_pt = h + fwd * (245.0 + 30.0 * math.sin(ang)) + w_side * sign * (105.0 + 35.0 * math.cos(ang)) - w_up * (10.0 - 35.0 * math.sin(ang))
            act_pt = D.arc_lerp(wave_pt, grab_pt, grab_lunge, w_side * sign * 45.0 + w_up * 20.0)
            want = D.swing_arc(h, coil_pt - h, act_pt - h, u_shoot, out_boost=0.24, lift=35.0)
            self.arm(p, which, want, pole=w_side * sign - w_up * 0.25,
                     weight=D.ramp(f, 15, 22) * (1.0 - D.ramp(f, 75, 81)), max_frac=0.90)
            self.flick_wrist(p, which, roll=sign * 28.0 * math.sin(ang - 0.6) * fury_w, pitch=16.0 * grab_lunge)

        self._chaos_wings(p, open_deg=18.0 * erupt - 10.0 * coil - 8.0 * grab_lunge,
                          wave_phase=a0, wave_amp=28.0 * fury_w, wrap_deg=26.0 * grab_lunge)
        self._chaos_float_legs(p, f * math.tau / 26.0, amp=0.9 * fury_w, knee_relax=10.0 * fury_w)

        # UNHINGED 15 Hz SHUDDERING FURY + cursed-spasm convulsions across all 4 arms!
        D.cursed_spasm(p, f, fwd, w_side, amp=0.32 * fury_w, freq=1.65, head_deg=1.3)
        self.shudder(p, f, 0.92 * fury_w, torso_deg=4.6, arm_deg=4.6, head_deg=1.5, collar_deg=4.8, wing_deg=4.4, seed=21)

    def chaos_a(self, p, f, n, t):
        # Hello! (Chaos Saber, 60f):
        # Terrifying deadpan hovering ascent -> ABRUPT VIOLENT ARM-GRAB LUNGE (`deadpan_whip`) &
        # 15 Hz MANIC SHUDDERING FURY CONVULSION + whip-recoil!
        open_w = D.window(t, 0.02, 0.50, fade_in=0.09, fade_out=0.07)
        swoop = D.deadpan_whip(t, 0.44, 0.52, 0.64, hold_amp=0.0, over=1.34, end=1.0) * (1.0 - D.ramp(t, 0.72, 0.84))
        follow = D.window(t, 0.70, 0.98, fade_in=0.08, fade_out=0.08)

        a0 = t * math.tau * 5.2
        a1 = a0 + 1.35

        self.torso(p, pitch=-16.0 * open_w + 36.0 * swoop - 10.0 * follow,
                   twist=12.0 * math.sin(a0 * 0.5) * (open_w + follow),
                   lean=11.0 * math.cos(a0 * 0.5) * (open_w + follow), w_split=0.45)

        for which in (0, 1):
            self.collar(p, which, shrug=14.0 * open_w + 8.0 * follow,
                        sweep=-14.0 * open_w + 22.0 * swoop)

        self.head_act(p, pitch=-6.0 * open_w + 11.0 * swoop - 6.0 * follow,
                      yaw=10.0 * math.sin(a0 * 0.5) * (open_w + follow),
                      roll=7.0 * math.cos(a0 * 0.5) * open_w, neck_share=0.45)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        env = D.ramp(t, 0.02, 0.08) * (1.0 - D.ramp(t, 0.90, 0.98))
        u_swoop = max(0.0, min(1.0, swoop))
        for which, sign, ang in ((0, 1.0, a0), (1, -1.0, a1)):
            wave_pt = h + w_side * sign * (185.0 + 70.0 * _shaped_wave(ang, 0.26)) + w_up * (175.0 + 30.0 * math.cos(ang)) + fwd * 55.0
            grab_pt = h + fwd * (255.0 + 25.0 * math.sin(ang)) + w_side * sign * (105.0 + 28.0 * math.cos(ang)) - w_up * (20.0 - 32.0 * math.cos(ang))
            want = D.swing_arc(h, wave_pt - h, grab_pt - h, u_swoop, out_boost=0.24, lift=25.0)
            self.arm(p, which, want, pole=w_side * sign - w_up * 0.25, weight=env, max_frac=0.90)
            self.flick_wrist(p, which, roll=sign * 26.0 * math.sin(ang - 0.6) * env, pitch=18.0 * u_swoop)

        # Keep wing wave disciplined across FF7's fast c6/c7/c8 transitions so wing hands stay flag-free!
        calm_c6 = 1.0 - 0.85 * D.window(t, 0.30, 0.68, fade_in=0.07, fade_out=0.08)
        u_wrap_w = D.window(t, 0.50, 0.78, fade_in=0.05, fade_out=0.08)
        self._chaos_wings(p, open_deg=14.0 * open_w * calm_c6 - 6.0 * u_wrap_w, wave_phase=a0,
                          wave_amp=20.0 * (open_w + follow) * calm_c6, wrap_deg=20.0 * u_wrap_w)
        self._chaos_float_legs(p, t * math.tau * 2.5, amp=env, knee_relax=14.0 * env)

        # Escalating rage tremor on ascent + VIOLENT convulsion on the grab swoop (wings tamed across c6/c8!)
        t_f = t * 59.0
        fury_a = 0.65 * D.window(t, 0.08, 0.32, fade_in=0.06, fade_out=0.06) + 0.90 * D.window(t, 0.50, 0.59, fade_in=0.02, fade_out=0.03)
        self.shudder(p, t_f, fury_a, torso_deg=4.2, arm_deg=4.4, head_deg=1.4, collar_deg=4.6, wing_deg=2.2 * calm_c6, seed=23)
        D.recoil_knockback(p, t_f, 36.0, 10.0, fwd, w_side, back_deg=12.0, twist_deg=10.0, arm_flail=10.0)

    def chaos_b(self, p, f, n, t):
        # Big Hug (Satan Slam, 110f — TWO chains: [9,10] t=0.00..0.40 and [11] t=0.41..1.00):
        # Chain 1 (c9+c10): TERRIFYING DEADPAN HOVER! Face pitched squarely into camera with all 4 arms
        # creeping wider and wider open ("Come give Uncle Leo a hug...") + subtle unhinged vibration!
        # Chain 2 (c11): Eerie deadpan freeze -> ABRUPT APOCALYPTIC CRUSHING FOUR-ARM BEAR-HUG
        # CONVULSION (`deadpan_whip` + full 15 Hz shuddering fury + cursed spasm!) -> slapstick recoil!
        if t <= 0.405:
            invite = D.window(t, 0.03, 0.40, fade_in=0.09, fade_out=0.06)
            beck = math.sin(t * math.tau * 6.0)

            self.torso(p, pitch=16.0 * invite + 3.0 * beck * invite,
                       twist=6.0 * beck * invite,
                       lean=6.0 * math.cos(t * math.tau * 6.0) * invite, w_split=0.45)
            for which in (0, 1):
                self.collar(p, which, shrug=10.0 * invite, sweep=-18.0 * invite)

            self.head_act(p, pitch=18.0 * invite + 4.0 * beck * invite,
                          yaw=6.0 * beck * invite, neck_share=0.44)

            h, _, _, _ = self.frame(p)
            fwd, w_up, w_side = self.torso_axes(p)
            for which, sign in ((0, 1.0), (1, -1.0)):
                open_pt = h + w_side * sign * (270.0 + 22.0 * beck) + w_up * (25.0 + 22.0 * beck) + fwd * (115.0 + 22.0 * beck)
                self.arm(p, which, open_pt, pole=w_side * sign - w_up * 0.25, weight=invite, max_frac=0.90)
                self.flick_wrist(p, which, yaw=sign * (18.0 + 16.0 * beck) * invite, roll=sign * 14.0 * invite)

            self._chaos_wings(p, open_deg=20.0 * invite, wave_phase=t * math.tau * 5.0, wave_amp=16.0 * invite)
            self._chaos_float_legs(p, t * math.tau * 2.5, amp=invite, knee_relax=16.0)
            # Creepy deadpan building vibration (kept tight in c10 so pop < 85!)
            self.shudder(p, t * 109.0, 0.34 * D.window(t, 0.16, 0.38, fade_in=0.06, fade_out=0.05),
                         torso_deg=2.2, arm_deg=2.0, head_deg=1.0, collar_deg=2.8, wing_deg=1.0, seed=25)
            return

        # Chain 2: c11 (t in (0.405, 1.00], 65 frames) -> local u in [0, 1]
        u = (t - 0.405) / 0.595
        wide = D.window(u, 0.02, 0.30, fade_in=0.08, fade_out=0.06)
        # Eerie deadpan hold (u=0.05..0.24) -> ABRUPT APOCALYPTIC BEAR-HUG SLAM!
        hug = D.deadpan_whip(u, 0.23, 0.31, 0.42, hold_amp=0.03, over=1.34, end=1.0) * (1.0 - D.ramp(u, 0.66, 0.77))
        hug_pos = max(0.0, hug)
        recoil = D.window(u, 0.66, 0.96, fade_in=0.07, fade_out=0.10)
        sq_pulse = math.sin(u * math.tau * 6.5)
        rock = math.sin(u * math.tau * 4.0)

        self.torso(p, pitch=-12.0 * wide + 38.0 * hug_pos - 14.0 * recoil + 5.0 * sq_pulse * hug_pos,
                   twist=16.0 * rock * hug_pos,
                   lean=15.0 * rock * hug_pos, w_split=0.45)

        for which in (0, 1):
            self.collar(p, which, shrug=12.0 * wide + 14.0 * hug_pos + 10.0 * recoil,
                        sweep=-18.0 * wide + 22.0 * hug_pos - 14.0 * recoil)

        self.head_act(p, pitch=-5.0 * wide + 16.0 * hug_pos - 7.0 * recoil,
                      yaw=-11.0 * rock * hug_pos,
                      roll=13.0 * rock * hug_pos, neck_share=0.44)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        env = D.ramp(u, 0.03, 0.10) * (1.0 - D.ramp(u, 0.88, 0.97))
        for which, sign in ((0, 1.0), (1, -1.0)):
            open_pt = h + w_side * sign * 270.0 + w_up * 20.0 + fwd * 105.0
            close_pt = (h + fwd * (265.0 + 30.0 * sq_pulse * hug_pos)
                        - w_side * sign * (55.0 + 25.0 * sq_pulse * hug_pos)
                        - w_up * (95.0 - 22.0 * rock * sign * hug_pos))
            rec_pt = h + w_side * sign * 245.0 + w_up * 90.0 + fwd * 85.0
            if u < 0.64:
                u_wrap = D.ramp(u, 0.24, 0.34, D.ease_out)
                want = D.swing_arc(h, open_pt - h, close_pt - h, u_wrap, out_boost=0.24, lift=-18.0)
            else:
                u_rel = D.ramp(u, 0.64, 0.77, D.ease_out)
                want = D.swing_arc(h, close_pt - h, rec_pt - h, u_rel, out_boost=0.18, lift=34.0)
            self.arm(p, which, want, pole=w_side * sign - w_up * 0.25, weight=env, max_frac=0.90)
            self.flick_wrist(p, which, yaw=-sign * 22.0 * hug_pos + sign * 18.0 * recoil,
                             pitch=14.0 * sq_pulse * hug_pos)

        self._chaos_wings(p, open_deg=20.0 * wide - 8.0 * hug_pos + 16.0 * recoil,
                          wave_phase=u * math.tau * 5.0,
                          wave_amp=16.0 * wide + 12.0 * hug_pos + 20.0 * recoil,
                          wrap_deg=34.0 * hug_pos)
        self._chaos_float_legs(p, u * math.tau * 3.0, amp=env, knee_relax=20.0)

        # APOCALYPTIC 15 Hz SHUDDERING FURY & CURSED CONVULSION during the crushing four-arm bear hug!
        u_f = u * 64.0
        D.cursed_spasm(p, u_f, fwd, w_side, amp=0.35 * hug_pos, freq=1.75, head_deg=1.3)
        self.shudder(p, u_f, 0.95 * hug_pos,
                     torso_deg=4.6, arm_deg=4.6, head_deg=1.5, collar_deg=4.8, wing_deg=4.5, seed=29)
        D.recoil_knockback(p, u_f, 43.0, 12.0, fwd, w_side, back_deg=14.0, twist_deg=14.0, arm_flail=16.0)


def form_edits(form: str) -> dict:
    """The form's `add`, `meshes` and `recolour` (fs7.snaps.edit_form) for its look."""
    act = Act(form)
    head = act.spec["head"]
    move = P.face_to_bone(form)
    if form == "GALL":
        hair = P.ear_hair(move)
        return {"add": {str(head): K.mesh_json(hair, note="Ear and nose hair grown out into bushes")},
                "recolour": {str(b): {"rgb": list(P.FUR), "keep": 0.7} for b in (1, 2, 4, 5, 20, 21, 32, 33, 46, 47)
                             if act.rig.model.skeleton.bones[b].mesh is not None}}
    if form == "DEATHGIG":
        hair = P.static_hair(move)
        return {"add": {str(head): K.mesh_json(hair, note="Grey hair standing straight out with static")},
                "recolour": {**{str(b): {"rgb": list(P.ROBE), "keep": 0.6} for b in (1, 2, 6, 7, 14, 15)},
                             **{str(b): {"rgb": list(P.SLIPPER), "keep": 0.5} for b in (23, 27)}}}
    if form == "HELLMASK":
        saw = act.rig.model.skeleton.bones[24].mesh
        v = np.array(saw.vertices)
        length = float(-v[:, 2].min())
        towel = P.towel_head(move)
        clip = P.clippers(length * 0.82, 110)
        return {"meshes": {str(head): K.mesh_json(towel, note="Hot towel over the face, bald dome and grey hair above", combat_body=True),
                           "24": K.mesh_json(clip, note="Giant electric hair clippers where the chainsaw was", combat_body=True),
                           "6": K.mesh_json(P.clippings(180, 380, 392), note="Hair clippings (fan A), folded inside the chest between cuts"),
                           "8": K.mesh_json(P.clippings(230, 430, 393), note="Hair clippings (fan B), folded inside the chest between cuts")},
                "recolour": {str(b): {"rgb": list(P.CAPE), "keep": 0.5} for b in (1, 2)}}
    if form == "CHAOS":
        out = {}
        for sign, (upper, fore, hand) in ((1, (11, 12, 13)), (-1, (16, 17, 18))):
            out[str(upper)] = K.mesh_json(P.sleeve(353, 52, 44), note="Wing as a long coat-sleeved arm")
            out[str(fore)] = K.mesh_json(P.sleeve(152, 44, 40), note="Wing as a long coat-sleeved arm")
            out[str(hand)] = K.mesh_json(P.waving_hand(270, sign), note="Big open waving hand at the wing's tip")
        return {"meshes": out}
    raise ValueError(form)


def _requantise_clip_dict(clip_body: dict, key: int) -> dict:
    """Round a clip's stored Euler rotations to multiples of `1 << key` (same encoding FF7 uses) so tight
    party-RAM forms (HELLMASK, GALL) always stay comfortably inside their 61,440-byte heap slot."""
    if key <= 0:
        return clip_body
    step = 1 << key
    out = []
    for row in clip_body["frames"]:
        root = row[:3]
        rots = [int(round(v / step)) * step for v in row[3:]]
        out.append(root + rots)
    return {"key": key, "frames": out}


def look(form: str) -> tuple[str, str, dict]:
    """(slot, name, the form dict of the look)."""
    from fs7 import battlemodel as bm, config, snaps
    from fs7.disc import Disc
    act = Act(form)
    entries = [0, INTRO] + act.spec["a"] + act.spec["b"]
    clips = {str(e): act.clip(e).as_json()["body"] for e in entries}
    edits = form_edits(form)
    data = {"model": form, "clips": clips, **edits}
    # Check RAM budget against installed form with a 256-byte safety cushion; if tight at key=0
    # (e.g. HELLMASK, GALL), step up to key=1 on the longest clips first (0.176 deg/step, invisible
    # and well inside motion_issues slack=1.5 deg).
    d = Disc.open(config.base_bin(1))
    try:
        m = snaps.installed_form(d, form)
        before = bm.BattleModel.parse(m.encode(), form)

        def fits(buf: int = 256) -> bool:
            probe = bm.BattleModel.parse(m.encode(), form)
            try:
                snaps.edit_form(probe, data)
            except ValueError:
                return False
            return not bm.budget_problems(before, probe.encode(), extra_body_bytes=buf)

        if not fits(256):
            by_len = sorted(entries, key=lambda e: -len(clips[str(e)]["frames"]))
            for key in (1, 2):
                for e in by_len:
                    clips[str(e)] = _requantise_clip_dict(clips[str(e)], key)
                    if fits(256):
                        return act.spec["slot"], act.spec["name"], data
            snaps.edit_form(before, data)
    finally:
        d.close()
    return act.spec["slot"], act.spec["name"], data


SKULL_SCALE = 0.35
SKULLS = (0xF980, 0x12510, 0x158C4)               # SATAN.BIN: Satan Slam's giant skull, its three meshes


def satan_outcome() -> dict:
    """Big Hug (Satan Slam): the giant skull that rises under the foes shrunk to SKULL_SCALE, the same bytes, so
    Leo's hug is not hidden behind it (`outcomes.SATAN` of the 4-1 look: fs7.snaps.SIDE_FILES)."""
    from fs7 import battlemodel as bm, config, snapkit
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        found = {o: m for o, _, m in snapkit.meshes(d.read("MAGIC/SATAN.BIN"))}
    finally:
        d.close()
    out = {}
    for at in SKULLS:
        m = found[at]
        small = bm.Mesh([tuple(int(round(c * SKULL_SCALE)) for c in v) for v in m.vertices], m.polys, m.pages)
        out[hex(at)] = {"hex": small.encode().hex(), "about": f"Satan Slam's skull at {SKULL_SCALE:.0%} (Big Hug stays visible)"}
    return {"SATAN": {"meshes": out}}


def preview(out: Path) -> list[Path]:
    """Still sheets of every clip on the dressed form, for a look before the engine."""
    from fs7 import snaps
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for form in FORMS:
        act = Act(form)
        _, name, data = look(form)
        snaps.edit_form(act.rig.model, {k: v for k, v in data.items() if k != "clips"})
        for e in [0, INTRO] + act.spec["a"][:1] + act.spec["b"][:1]:
            c = act.clip(e)
            paths.append(K.preview(act.rig, c, out / f"{name}-{e:02d}.png", title=f"{form} clip {e}"))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preview", type=Path)
    a = ap.parse_args()
    if a.preview:
        for p in preview(a.preview):
            print(p)
