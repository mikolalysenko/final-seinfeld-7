"""Uncle Leo's Snaps (Vincent's transformations, T392, T617): the form's Disney acting and what it wears.

    uv run python mod/graphics/source/models/snap_comedy.py uncle_leo        # writes mod/limits/uncle_leo/*.json
    uv run python mod/graphics/source/models/uncle_leo_snaps.py --preview DIR  # still sheets of every clip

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
collars, neck, head, arms, wrists, legs, and CHAOS wing-arms act on top using Disney's 12 principles
(snap_disney.py) while staying strictly within SPEED deg/frame per bone so no pops or elbow locks occur.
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


def _shaped_wave(phase: float, skew: float = 0.28) -> float:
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
SPEED = 11.6                                      # degrees a frame (15 fps) the acting may change per bone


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
        """World-vertical-stabilized (fwd, up, side) basis for torso turns and world-space arm reaches,
        so pitching the head up/down never sends hands into the floor or behind the back."""
        _, face, _, side = self.frame(p)
        up = D.UP.copy()
        s_flat = side - float(np.dot(side, up)) * up
        if np.linalg.norm(s_flat) < 1e-4:
            s_flat = np.array([1.0, 0.0, 0.0])
        side_h = K.unit(s_flat)
        fwd_h = K.unit(np.cross(side_h, up))
        if np.dot(fwd_h, face) < -0.5:
            fwd_h = -fwd_h
            side_h = -side_h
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

    def smoothed(self) -> dict[int, list]:
        """Every clip's poses with the acting's speed limited (snap_kit.smooth_offsets, SPEED degrees a frame per
        bone) and blended across the cuts: the idle loops on itself, the reveal ends in the idle's first pose,
        each attack starts from the idle's last pose and ends in its first. FF7's own motion (the teleports to
        the foe, the fast claws) is untouched, so the hit clock is FF7's."""
        if getattr(self, "_smooth", None) is not None:
            return self._smooth
        skip = (5, 6, 7, 8) if self.form == "HELLMASK" else ()       # the clippings appear on cue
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
            if self.form == "HELLMASK":
                self.clippings(p, f, which, t)
            return p
        return [pose(f) for f in range(n)]

    # -- Multi-joint Disney posing helpers -------------------------------------------------------------------
    def wrist(self, p: K.Pose, which: int):
        upper = self.spec["arms"][which]
        lower = next(i for i, q in enumerate(self.rig.parents) if q == upper and i != upper)
        return p.tip(lower)

    def arm(self, p: K.Pose, which: int, target, pole=None, weight: float = 1.0,
            max_frac: float = 0.915, min_frac: float = 0.28, reset_from_ref: bool = True):
        """Soft-clamped, twist-clean two-bone IK (D.safe_reach) so elbows never hyperextend/lock or flip."""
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
        (+left/-right) across waist + spine so big Disney silhouettes stay well under SPEED deg/f per bone."""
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
                 neck_share: float = 0.40):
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
    # 1-1 EAR HAIR (GALL)
    # ========================================================================================================
    def gall_idle(self, p, f, n, t):
        # Breathing beastly hunch, right paw playfully twiddling & curling the giant ear-hair bush
        # with overlapping elbow/wrist lag, head cocked fondly toward the ear, free arm counter-breathing.
        th = math.tau * f / n
        b0 = _breath(th)
        b1 = _breath(th - 0.55)
        sway = math.sin(th + 0.45)

        self.torso(p, pitch=10.0 + 7.0 * b0, twist=8.0 + 4.5 * sway, lean=-5.0 + 5.5 * sway, w_split=0.45)
        self.collar(p, 0, shrug=8.0 + 4.5 * b1, sweep=6.0)
        self.collar(p, 1, shrug=-3.0 + 4.0 * b1, sweep=-3.0)

        self.head_act(p, pitch=6.0 + 7.5 * math.sin(2.0 * th - 0.65),
                      yaw=-8.0 + 6.0 * math.sin(th - 0.4),
                      roll=-10.0 - 5.5 * math.sin(th - 0.7), neck_share=0.40)

        h, face, up, side = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        a = 2.0 * th
        ear = h + side * 145.0 - up * 8.0 + face * 26.0
        twiddle = ear + side * (46.0 + 38.0 * _shaped_wave(a, 0.25)) + up * (22.0 * math.cos(a)) + face * (26.0 + 18.0 * math.sin(a))
        self.arm(p, 0, twiddle, pole=w_side - w_up * 0.75 - fwd * 0.2, max_frac=0.91)
        self.flick_wrist(p, 0, pitch=14.0 * math.sin(a - 0.65), roll=18.0 * math.cos(a - 0.65))

        l_base = self.wrist(p, 1)
        l_want = l_base - w_side * (12.0 + 14.0 * sway) - w_up * (16.0 * b1) + fwd * (14.0 * math.cos(th - 0.5))
        self.arm(p, 1, l_want, pole=-w_side - w_up * 0.5, weight=0.65, max_frac=0.91)
        self.flick_wrist(p, 1, pitch=8.0 * b1)

    def gall_intro(self, p, f, n, t):
        # Startled double-take discovery of the sprouting ear hair -> 3 alternating vigorous tug-and-recoil
        # pulls with full torso lean/twist -> exasperated head shake settling into idle!
        dt_r = D.antic_pulse(f, 1, 4, 8, 13, antic=-0.15, over=1.05)
        dt_l = D.antic_pulse(f, 9, 11, 14, 19, antic=-0.12, over=1.05)
        yank_r = D.antic_pulse(f, 14, 17, 20, 25, antic=-0.28, over=1.18)
        yank_l = D.antic_pulse(f, 22, 25, 28, 33, antic=-0.28, over=1.18)
        yank_both = D.antic_pulse(f, 30, 33, 36, 42, antic=-0.30, over=1.24)
        slump = D.window(f, 38, 49, fade_in=4.0, fade_out=5.0)
        hands_up = D.antic_action(f, 4, 8, 15, 20, antic=-0.18, over=1.12) * (1.0 - D.ramp(f, 41, 49))
        # Counter FF7's mid-clip roar tilt-back so Leo's face looks squarely at the camera while tugging!
        face_cam = D.window(f, 12, 39, fade_in=6.0, fade_out=6.0)

        pitch = -8.0 * (dt_r + dt_l) + 12.0 * yank_both + 11.0 * slump - 5.0 * (yank_r + yank_l)
        twist = 14.0 * dt_r - 14.0 * dt_l - 16.0 * yank_r + 16.0 * yank_l
        lean = 12.0 * dt_r - 12.0 * dt_l + 15.0 * yank_r - 15.0 * yank_l
        self.torso(p, pitch=pitch, twist=twist, lean=lean, w_split=0.44)

        self.collar(p, 0, shrug=12.0 * hands_up + 12.0 * yank_r + 14.0 * yank_both, sweep=8.0 * hands_up)
        self.collar(p, 1, shrug=12.0 * hands_up + 12.0 * yank_l + 14.0 * yank_both, sweep=8.0 * hands_up)

        exasp_yaw = 16.0 * math.sin((f - 37.0) * math.pi / 4.2) * slump
        h_yaw = 18.0 * dt_r - 18.0 * dt_l + 15.0 * yank_r - 15.0 * yank_l + exasp_yaw
        h_roll = -14.0 * dt_r + 14.0 * dt_l - 16.0 * yank_r + 16.0 * yank_l
        h_pitch = 16.0 * face_cam - 6.0 * yank_both + 8.0 * slump
        self.head_act(p, pitch=h_pitch, yaw=h_yaw, roll=h_roll, neck_share=0.45)

        h, face, up, side = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        for which, sign, yank in ((0, 1.0, yank_r), (1, -1.0, yank_l)):
            grab = h + side * sign * 138.0 + face * 22.0 - up * 8.0
            pull_ext = max(0.0, yank) * 105.0 + max(0.0, yank_both) * 115.0 - max(0.0, -yank) * 20.0
            pull_up = max(0.0, yank) * 32.0 + max(0.0, yank_both) * 55.0
            target = grab + w_side * sign * pull_ext + w_up * pull_up + fwd * (18.0 * yank_both)
            rest_pt = p.joint(self.spec["arms"][which]) - w_up * 230.0 + fwd * 70.0 + w_side * sign * 40.0
            k = max(0.0, min(1.0, hands_up))
            want = D.arc_lerp(rest_pt, target, k, w_side * sign * 95.0 + fwd * 45.0)
            self.arm(p, which, want, pole=w_side * sign - w_up * 0.85 - fwd * 0.15,
                     weight=D.ramp(f, 3, 9) * (1.0 - D.ramp(f, 43, 49)), max_frac=0.91)
            self.flick_wrist(p, which, roll=sign * (20.0 * yank + 24.0 * yank_both), pitch=-12.0 * yank_both)

    def gall_a(self, p, f, n, t):
        # Sneeze (Beast Flare, 40f):
        # HUGE 3-stage escalating Disney inhale ("ah... ah... AHHH!!") -> EXPLOSIVE "CHOO!!" forward snap
        # with arms flung wide back + spring recoil (chest lifted against FF7's crouch so face stays framed!)
        # -> generous sheepish nose-wipe follow-through!
        h1 = D.window(t, 0.02, 0.20, fade_in=0.06, fade_out=0.06)
        h2 = D.window(t, 0.15, 0.34, fade_in=0.06, fade_out=0.06)
        h3 = D.ramp(t, 0.26, 0.43, D.ease_in) * (1.0 - D.ramp(t, 0.44, 0.51))
        inhale = min(1.30, 0.34 * h1 + 0.62 * h2 + 1.12 * h3)

        choo = D.antic_pulse(t, 0.42, 0.45, 0.53, 0.69, antic=-0.12, over=1.22)
        recoil = D.spring_rebound((t - 0.53) * 39.0, freq=0.68, decay=0.22, duration=14.0)
        cam_hold = D.window(t, 0.53, 0.96, fade_in=0.09, fade_out=0.10)
        wipe_w = D.window(t, 0.68, 0.97, fade_in=0.07, fade_out=0.07)
        wipe_u = D.ramp(t, 0.72, 0.92, D.ease_in_out)

        # Multi-joint inhale arch -> explosive CHOO forward whip -> close-camera framing lift!
        torso_pitch = -26.0 * inhale + 32.0 * choo - 22.0 * cam_hold - 6.0 * recoil
        torso_lean = 6.0 * (h1 - h2) - 8.0 * wipe_w * math.sin(wipe_u * math.pi)
        torso_twist = 5.0 * (h2 - h1) - 10.0 * wipe_w * math.sin(wipe_u * math.pi)
        self.torso(p, pitch=torso_pitch, twist=torso_twist, lean=torso_lean, w_split=0.45)

        for which in (0, 1):
            shrug = 18.0 * inhale - 10.0 * choo + 5.0 * cam_hold
            sweep = 12.0 * inhale - 18.0 * choo
            self.collar(p, which, shrug=shrug, sweep=sweep)

        # FF7 already tilts head way up on c5; neck_share=0.55 keeps head delta smooth (<10 deg/f)
        # while keeping Leo's scrunched sneezing face visible in FF7's close-up camera!
        h_pitch = 6.0 * h3 + 12.0 * choo + 8.0 * cam_hold - 4.0 * recoil + 6.0 * wipe_w
        h_yaw = 4.0 * (h1 - h2) + 11.0 * wipe_w * (1.0 - 2.0 * wipe_u)
        h_roll = 5.0 * (h2 - h1) - 7.0 * wipe_w
        self.head_act(p, pitch=h_pitch, yaw=h_yaw, roll=h_roll, neck_share=0.55)

        h, face, up, side = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        blast_w = D.ramp(t, 0.43, 0.51, D.ease_out) * (1.0 - D.ramp(t, 0.68, 0.80))
        inh_w = D.ramp(t, 0.02, 0.14) * (1.0 - D.ramp(t, 0.43, 0.50))
        trem = 10.0 * math.sin(t * math.tau * 11.0) * h3
        for which, sign in ((0, 1.0), (1, -1.0)):
            gather = h + w_side * sign * (128.0 - 20.0 * h3) + w_up * (25.0 + 35.0 * inhale) + fwd * (85.0 + trem)
            flung = h + w_side * sign * 265.0 - fwd * 170.0 - w_up * (55.0 - 25.0 * recoil)
            if blast_w > 0.01 and inh_w > 0.01:
                u_arc = D.ramp(t, 0.43, 0.51, D.ease_out)
                want = D.swing_arc(h, gather - h, flung - h, u_arc, out_boost=0.22, lift=28.0)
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
                self.arm(p, which, want, pole=pole, weight=min(1.0, w), max_frac=0.915)
                wp = -18.0 * inhale + 22.0 * blast_w
                wr = sign * (14.0 * inhale - 24.0 * blast_w) + (22.0 * wipe_w if which == 0 else 0.0)
                self.flick_wrist(p, which, pitch=wp, roll=wr)

    def gall_b(self, p, f, n, t):
        # Swat (Berserk Dance, 57f):
        # Frantic asymmetric windmilling swats around his buzzing ear-hair with full torso twist & lean
        # driving each slap, alternating shoulder pumps, ducking/dodging head, and slapping wrist lag!
        env = D.window(t, 0.0, 1.0, fade_in=0.10, fade_out=0.14)
        a0 = t * math.tau * 3.5
        a1 = a0 + 2.65
        s0 = _shaped_wave(a0, 0.34)
        c0 = math.cos(a0 + 0.34 * math.sin(a0))
        s1 = _shaped_wave(a1, 0.34)
        c1 = math.cos(a1 + 0.34 * math.sin(a1))

        self.torso(p, pitch=(8.0 + 10.0 * math.sin(2.0 * a0)) * env,
                   twist=25.0 * s0 * env,
                   lean=16.0 * c0 * env, w_split=0.45)

        self.collar(p, 0, shrug=(8.0 + 14.0 * s0) * env, sweep=14.0 * c0 * env)
        self.collar(p, 1, shrug=(8.0 + 14.0 * s1) * env, sweep=14.0 * c1 * env)

        # Neck carries 58% of the dodge so head bone stays smooth on top of FF7's fast f12/f13 turns
        self.head_act(p, pitch=7.0 * math.sin(2.0 * a0 - 0.5) * env,
                      yaw=13.0 * math.sin(a0 - 0.55) * env,
                      roll=11.0 * math.cos(a0 - 0.55) * env, neck_share=0.58)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        for which, sign, sw, cw, rad_scale in ((0, 1.0, s0, c0, 1.0), (1, -1.0, s1, c1, 1.12)):
            target = (h + w_side * sign * (125.0 + 35.0 * rad_scale * sw)
                      + fwd * (115.0 + 95.0 * rad_scale * cw)
                      + w_up * (55.0 + 110.0 * rad_scale * sw))
            self.arm(p, which, target, pole=w_side * sign - fwd * 0.35 - w_up * 0.25,
                     weight=env, max_frac=0.90)
            self.flick_wrist(p, which, pitch=22.0 * cw * env, roll=sign * 20.0 * sw * env)

    # ========================================================================================================
    # 2-1 STATIC SHOCK (DEATHGIG)
    # ========================================================================================================
    def _scuff_legs(self, p: K.Pose, phase: float, amp: float):
        """Comedic heavy slipper-shuffle stride: shaped thigh drag, natural knee bend on recovery,
        and big blue slippers scraping flat on the carpet instead of stiff straight pendulum legs."""
        if amp <= 1e-4:
            return
        _, _, side = self.torso_axes(p)
        s = _shaped_wave(phase, 0.20)
        for idx, sign in ((0, 1.0), (1, -1.0)):
            thigh, shin, ankle = self.spec["legs"][idx]
            stride = s * sign
            p.turn(thigh, side, 11.0 * amp * stride)
            knee_bend = 11.0 * amp * (0.35 + 0.65 * max(0.0, -stride))
            p.turn(shin, side, -knee_bend)
            p.turn(ankle, side, -9.0 * amp * stride + 5.0 * amp * max(0.0, -stride))

    def deathgig_idle(self, p, f, n, t):
        # Heavy bathrobe slipper-shuffle building static charge: counter-rotating hips/shoulders,
        # bent-knee carpet scuffs, arms held stiffly out for balance, nervous glance at sparking feet!
        th = 3.0 * math.tau * f / n
        s = _shaped_wave(th, 0.20)
        c = math.cos(th)
        b = _breath(math.tau * f / n)

        self._scuff_legs(p, th, 1.0)

        self.torso(p, pitch=7.0 + 4.5 * math.sin(2.0 * th - 0.4) + 3.0 * b,
                   twist=-13.0 * s,
                   lean=10.0 * c, w_split=0.46)

        self.collar(p, 0, shrug=8.0 + 5.0 * math.sin(th - 0.5), sweep=6.0 * s)
        self.collar(p, 1, shrug=8.0 - 5.0 * math.sin(th - 0.5), sweep=-6.0 * s)

        self.head_act(p, pitch=9.0 + 4.5 * math.sin(2.0 * th - 0.8),
                      yaw=11.0 * math.sin(math.tau * f / n - 0.4),
                      roll=-6.0 * math.cos(th - 0.6))

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        for which, sign in ((0, 1.0), (1, -1.0)):
            target = (h + w_side * sign * (245.0 + 18.0 * c)
                      - w_up * (295.0 + 22.0 * math.sin(2.0 * th - 0.6))
                      + fwd * (115.0 + 38.0 * s * sign))
            self.arm(p, which, target, pole=w_side * sign - w_up * 0.25, max_frac=0.91)
            self.flick_wrist(p, which, pitch=-12.0 + 10.0 * s * sign, roll=sign * 10.0 * c)

    def deathgig_intro(self, p, f, n, t):
        # Reveal: heavy slipper-shuffle staring down at his sparking slippers -> sudden startled
        # crackle shock snap-up with shoulders spiking -> raising one charged eureka finger!
        shuf_w = 1.0 - D.ramp(f, 38, 48)
        shuf_ph = f * math.tau / 18.0
        self._scuff_legs(p, shuf_ph, 1.15 * shuf_w)

        shock = D.antic_action(f, 38, 43, 51, 59, antic=-0.22, over=1.22) * (1.0 - D.ramp(f, 67, 76))
        finger = D.antic_action(f, 46, 50, 58, 66, antic=-0.18, over=1.14) * (1.0 - D.ramp(f, 68, 76))
        look_down = D.window(f, 2, 46, fade_in=8.0, fade_out=8.0)

        s = _shaped_wave(shuf_ph, 0.20)
        c = math.cos(shuf_ph)
        # Moderate hunch on top of FF7's low start -> snaps upright cleanly on static crackle!
        pitch = 6.0 * look_down - 14.0 * shock
        twist = -15.0 * s * shuf_w - 10.0 * finger
        lean = 11.0 * c * shuf_w - 6.0 * finger
        self.torso(p, pitch=pitch, twist=twist, lean=lean, w_split=0.45)

        self.collar(p, 0, shrug=8.0 * shuf_w + 15.0 * shock, sweep=8.0 * finger)
        self.collar(p, 1, shrug=8.0 * shuf_w + 14.0 * shock, sweep=-8.0 * shock)

        self.head_act(p, pitch=20.0 * look_down - 8.0 * shock,
                      yaw=8.0 * math.sin(f * math.pi / 12.0) * look_down + 10.0 * finger,
                      roll=-7.0 * c * shuf_w + 6.0 * finger)

        # World-stabilized arm targets so balance arms stay cleanly in front of his bathrobe!
        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        bal_r = h + w_side * 240.0 - w_up * 265.0 + fwd * (115.0 + 35.0 * s)
        eur_r = h + w_side * 145.0 + w_up * 110.0 + fwd * 185.0
        k_f = max(0.0, min(1.0, finger))
        r_want = D.swing_arc(h, bal_r - h, eur_r - h, k_f, out_boost=0.20, lift=30.0)
        self.arm(p, 0, r_want, pole=w_side - w_up * 0.45, weight=D.ramp(f, 4, 10) * (1.0 - D.ramp(f, 69, 76)), max_frac=0.915)
        self.flick_wrist(p, 0, pitch=-18.0 * finger, roll=14.0 * shock)

        bal_l = h - w_side * 240.0 - w_up * 265.0 + fwd * (115.0 - 35.0 * s)
        pop_l = h - w_side * 290.0 - w_up * 70.0 + fwd * 30.0
        l_want = D.arc_lerp(bal_l, pop_l, max(0.0, min(1.0, shock)), -w_side * 55.0 + w_up * 35.0)
        self.arm(p, 1, l_want, pole=-w_side - w_up * 0.3, weight=D.ramp(f, 4, 10) * (1.0 - D.ramp(f, 69, 76)), max_frac=0.915)
        self.flick_wrist(p, 1, roll=-16.0 * shock)

    def deathgig_a(self, p, f, n, t):
        # Shuffle (Gigadunk, 72f):
        # Exaggerated heavy carpet-scuff march building massive charge -> wide open mid-air wind-up ->
        # crushing slam impact & bounce!
        march = 1.0 - D.ramp(t, 0.42, 0.50)
        leap = D.window(t, 0.44, 0.64, fade_in=0.06, fade_out=0.05)
        slam = D.window(t, 0.61, 0.90, fade_in=0.04, fade_out=0.08)
        recoil = D.spring_rebound((t - 0.64) * 71.0, freq=0.65, decay=0.22, duration=16.0)

        scuff_ph = t * math.tau * 8.5
        self._scuff_legs(p, scuff_ph, 1.15 * march)

        s = _shaped_wave(scuff_ph, 0.22)
        c = math.cos(scuff_ph)
        pitch = 16.0 * march - 14.0 * leap + 24.0 * slam - 7.0 * recoil + 4.0 * math.sin(t * math.tau * 6.0) * slam
        twist = -18.0 * s * march
        lean = 12.0 * c * march
        self.torso(p, pitch=pitch, twist=twist, lean=lean, w_split=0.45)

        for which, sign in ((0, 1.0), (1, -1.0)):
            shrug = (12.0 + 6.0 * s * sign) * march + 14.0 * leap - 8.0 * slam
            sweep = 8.0 * s * sign * march - 14.0 * leap + 14.0 * slam
            self.collar(p, which, shrug=shrug, sweep=sweep)

        self.head_act(p, pitch=14.0 * march - 4.0 * leap + 10.0 * slam - 4.0 * recoil,
                      yaw=6.0 * c * march)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        arm_w = D.ramp(t, 0.02, 0.08) * (1.0 - D.ramp(t, 0.84, 0.94))
        for which, sign in ((0, 1.0), (1, -1.0)):
            m_pt = h + w_side * sign * (245.0 + 20.0 * c) - w_up * 260.0 + fwd * (105.0 + 55.0 * s * sign)
            l_pt = h + w_side * sign * 245.0 + w_up * 165.0 + fwd * 25.0
            s_pt = h + w_side * sign * 255.0 - w_up * (195.0 - 35.0 * recoil) + fwd * (245.0 + 25.0 * math.sin(t * math.tau * 6.0))
            w_m, w_l, w_s = max(0.0, march), max(0.0, leap), max(0.0, slam)
            tot = max(w_m + w_l + w_s, 1e-6)
            want = (m_pt * w_m + l_pt * w_l + s_pt * w_s) / tot + w_side * sign * (40.0 * leap)
            self.arm(p, which, want, pole=w_side * sign - w_up * 0.2, weight=arm_w * min(1.0, tot), max_frac=0.915)
            self.flick_wrist(p, which, pitch=-16.0 * leap + 18.0 * slam, roll=sign * 14.0 * leap)

    def deathgig_b(self, p, f, n, t):
        # Doorknob (Livewire, 69f):
        # Agonizingly slow cautious reach straight forward with one trembling finger -> EXPLOSIVE ZAP
        # recoil (keeping Leo's shocked face clearly visible against FF7's c12 back-arch!) -> frantic
        # cartoon "OW! OW! OW!" right-hand shake right in front of his chest!
        reach = D.ramp(t, 0.04, 0.46, D.ease_in_out) * (1.0 - D.ramp(t, 0.48, 0.56))
        zap = D.antic_action(t, 0.47, 0.50, 0.59, 0.68, antic=-0.10, over=1.22) * (1.0 - D.ramp(t, 0.86, 0.98))
        shake_w = D.window(t, 0.58, 0.93, fade_in=0.06, fade_out=0.09)
        recoil = D.spring_rebound((t - 0.54) * 68.0, freq=0.62, decay=0.18, duration=18.0)

        # FF7's c9 already leans forward and c12 already arches WAY back (-50 deg)! Counter-pitching slightly
        # forward (+16 deg) during c12 keeps Uncle Leo's grimacing face 100% visible instead of bent upside-down!
        c12_cam = D.window(t, 0.56, 0.95, fade_in=0.08, fade_out=0.10)
        torso_pitch = 6.0 * reach - 10.0 * zap + 26.0 * c12_cam - 6.0 * recoil
        torso_twist = 18.0 * reach - 14.0 * zap + 9.0 * shake_w * math.sin(t * math.tau * 7.0)
        torso_lean = -8.0 * reach + 10.0 * zap + 8.0 * shake_w * math.cos(t * math.tau * 7.0)
        self.torso(p, pitch=torso_pitch, twist=torso_twist, lean=torso_lean, w_split=0.45)

        # Right collar extends cautiously toward knob; BOTH spike straight to his ears on ZAP!
        self.collar(p, 0, shrug=4.0 * reach + 18.0 * zap + 6.0 * shake_w * math.sin(t * math.tau * 7.0),
                    sweep=15.0 * reach - 12.0 * zap)
        self.collar(p, 1, shrug=6.0 * reach + 18.0 * zap, sweep=-14.0 * reach - 12.0 * zap)

        # Head: squinting cautiously forward -> counter-tilted cleanly into camera during c12 hand-shake!
        self.head_act(p, pitch=-4.0 * reach + 12.0 * c12_cam - 6.0 * zap,
                      yaw=-8.0 * reach + 10.0 * shake_w * math.sin(t * math.tau * 4.5),
                      roll=-6.0 * reach + 8.0 * zap)

        # World-stabilized targets so the trembling finger reaches HORIZONTALLY straight at the doorknob!
        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        near_r = h + fwd * 145.0 - w_up * 195.0 + w_side * 165.0
        trem = 16.0 * math.sin(t * math.tau * 13.0) * D.ramp(t, 0.28, 0.47) * (1.0 - D.ramp(t, 0.48, 0.54))
        far_r = h + fwd * 415.0 - w_up * 135.0 + w_side * (85.0 + trem) + w_up * (0.65 * trem)
        sh_a = t * math.tau * 11.0
        zap_r = (h + w_side * (185.0 + 52.0 * shake_w * math.sin(sh_a))
                 - w_up * (55.0 - 65.0 * shake_w * math.cos(sh_a))
                 + fwd * (185.0 + 35.0 * shake_w * math.sin(sh_a)))
        u_reach = D.ramp(t, 0.04, 0.46, D.ease_in_out)
        r_pre = D.arc_lerp(near_r, far_r, u_reach, w_side * 35.0 - w_up * 20.0)
        u_zap = D.ramp(t, 0.48, 0.58, D.ease_out)
        r_want = D.swing_arc(h, r_pre - h, zap_r - h, u_zap, out_boost=0.14, lift=45.0)
        r_w = D.ramp(t, 0.02, 0.08) * (1.0 - D.ramp(t, 0.88, 0.98))
        self.arm(p, 0, r_want, pole=w_side - w_up * 0.35, weight=r_w, max_frac=0.92)
        self.flick_wrist(p, 0, pitch=30.0 * shake_w * math.cos(sh_a - 0.5) - 12.0 * reach,
                         roll=32.0 * shake_w * math.sin(sh_a - 0.5))

        l_reach = h - w_side * 265.0 - w_up * 165.0 - fwd * 55.0
        l_zap = h - w_side * 305.0 + w_up * (55.0 + 25.0 * recoil) + fwd * 45.0
        l_want = D.arc_lerp(l_reach, l_zap, u_zap, -w_side * 45.0 + w_up * 35.0)
        self.arm(p, 1, l_want, pole=-w_side - w_up * 0.25, weight=r_w, max_frac=0.915)
        self.flick_wrist(p, 1, roll=-18.0 * zap)

    # ========================================================================================================
    # 3-1 HOT TOWEL (HELLMASK)
    # ========================================================================================================
    def hellmask_idle(self, p, f, n, t):
        # Swaggering barber in a hot towel: confident figure-8 clipper flourish on his left side (keeping
        # FF7's forward-pointing clipper orientation clean!) while his free hand pats the hot towel!
        th = math.tau * f / n
        b0 = _breath(th)
        b1 = _breath(th - 0.55)
        sw = math.sin(th)
        cw = math.cos(th)

        self.torso(p, pitch=4.0 + 5.0 * b0, twist=8.0 * cw, lean=6.0 * sw, w_split=0.45)
        self.collar(p, 1, shrug=7.0 + 4.0 * b1, sweep=5.0 * cw)
        self.collar(p, 0, shrug=3.0 + 3.0 * b1, sweep=4.0)

        self.head_act(p, pitch=4.0 + 5.0 * math.sin(2.0 * th - 0.6),
                      yaw=-6.0 * cw, roll=5.5 * math.sin(th - 0.7), neck_share=0.40)

        h, face, up, side = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        # Clippers arm (which=1): reset_from_ref=False preserves FF7's forward-pointing clipper blade
        # roll cleanly with zero blade-flip pop while flourishing in a barber figure-8!
        clip_pt = (h - w_side * (185.0 + 22.0 * cw)
                   - w_up * (25.0 - 24.0 * sw)
                   + fwd * (125.0 + 22.0 * math.sin(2.0 * th)))
        self.arm(p, 1, clip_pt, pole=-w_side - w_up * 0.55, max_frac=0.90, reset_from_ref=False)
        self.flick_wrist(p, 1, pitch=7.0 * math.sin(2.0 * th - 0.5), roll=-6.0 * sw)

        # Free hand (which=0): 2 blissful pats on the hot towel over his face
        pat = abs(math.sin(2.0 * th))
        towel_pt = h + face * 108.0 + side * (56.0 + 14.0 * math.sin(2.0 * th)) - up * (16.0 + 22.0 * pat)
        self.arm(p, 0, towel_pt, pole=w_side - w_up * 0.75, max_frac=0.90, reset_from_ref=False)
        self.flick_wrist(p, 0, pitch=12.0 * math.sin(2.0 * th - 0.5))

    def hellmask_intro(self, p, f, n, t):
        # Reveal: waits until Hellmasker rises off the floor (f>12), leans cleanly into FF7's chest-high
        # camera -> blissful "Ahhh..." pressing the hot towel with both hands -> bold barber clipper flourish!
        up_w = D.ramp(f, 12, 22)
        # Moderate lean-in easing off during f=48..70 where FF7 crouches so he never folds horizontal!
        lean_in = up_w * (1.0 - 0.50 * D.ramp(f, 44, 62))
        press = D.window(f, 14, 48, fade_in=8.0, fade_out=9.0)
        flourish = D.antic_action(f, 40, 46, 56, 67, antic=-0.18, over=1.18) * (1.0 - D.ramp(f, 70, 78))
        sway = math.sin(f * math.tau / 24.0)

        self.torso(p, pitch=18.0 * lean_in - 6.0 * flourish,
                   twist=8.0 * sway * press - 14.0 * flourish,
                   lean=8.0 * sway * press + 6.0 * flourish, w_split=0.45)

        self.collar(p, 1, shrug=6.0 * press + 12.0 * flourish, sweep=-10.0 * flourish)
        self.collar(p, 0, shrug=6.0 * press + 4.0 * flourish, sweep=8.0 * press)

        self.head_act(p, pitch=9.0 * lean_in + 5.0 * math.sin(f * math.pi / 10.0) * press - 4.0 * flourish,
                      yaw=8.0 * sway * press + 10.0 * flourish,
                      roll=7.0 * sway * press - 6.0 * flourish, neck_share=0.40)

        h, face, up, side = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        towel_l = h + face * 108.0 - side * 68.0 - up * 12.0
        brandish_l = h - w_side * 195.0 + w_up * (25.0 + 24.0 * flourish) + fwd * 125.0
        u_brand = D.ramp(f, 42, 56, D.ease_out)
        c_want = D.swing_arc(h, towel_l - h, brandish_l - h, u_brand, out_boost=0.20, lift=32.0)
        self.arm(p, 1, c_want, pole=-w_side - w_up * 0.65, weight=up_w, max_frac=0.90, reset_from_ref=False)
        self.flick_wrist(p, 1, pitch=8.0 * math.sin((f - 48.0) * math.pi / 6.0) * flourish, roll=-7.0 * flourish)

        towel_r = h + face * 108.0 + side * 62.0 - up * (14.0 + 14.0 * math.sin(f * math.pi / 5.5))
        welcome_r = h + fwd * 155.0 + w_side * 130.0 - w_up * 45.0
        r_want = D.arc_lerp(towel_r, welcome_r, D.window(f, 48, 74, fade_in=8.0, fade_out=8.0), w_side * 38.0 + w_up * 20.0)
        self.arm(p, 0, r_want, pole=w_side - w_up * 0.75, weight=up_w, max_frac=0.90, reset_from_ref=False)
        self.flick_wrist(p, 0, pitch=12.0 * math.sin(f * math.pi / 5.5) * press)

    def hellmask_a(self, p, f, n, t):
        # Little off the Top (Splattercombo, 125f):
        # Deliberate barber lean-in & wind-up -> bold sweeping horizontal mowing arcs across the foe's
        # crown with full torso follow-through (free hand steadying foe's head!) -> proud finish!
        env = D.window(t, 0.04, 0.96, fade_in=0.08, fade_out=0.07)
        wind = D.window(t, 0.06, 0.25, fade_in=0.06, fade_out=0.06)
        mow_w = D.window(t, 0.18, 0.90, fade_in=0.08, fade_out=0.07)
        fin = D.window(t, 0.84, 0.96, fade_in=0.04, fade_out=0.05)

        a = max(0.0, (t - 0.20) / 0.68) * math.tau * 4.5
        sw = _shaped_wave(a, 0.28)
        cw = math.cos(a + 0.28 * math.sin(a))

        self.torso(p, pitch=(9.0 + 5.0 * sw * mow_w) * env - 10.0 * fin,
                   twist=(15.0 * cw * mow_w - 13.0 * wind),
                   lean=(7.0 * sw * mow_w + 6.0 * wind), w_split=0.45)

        self.collar(p, 1, shrug=9.0 * wind + (5.0 + 9.0 * sw) * mow_w,
                    sweep=-9.0 * wind + 11.0 * cw * mow_w)
        self.collar(p, 0, shrug=4.0 * env, sweep=9.0 * env)

        self.head_act(p, pitch=7.0 * env - 7.0 * fin,
                      yaw=9.0 * wind - 11.0 * cw * mow_w,
                      roll=7.0 * sw * mow_w + 6.0 * wind, neck_share=0.40)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        wind_pt = h - w_side * 195.0 + w_up * 65.0 + fwd * 135.0
        mow_pt = (h + fwd * (235.0 + 58.0 * sw)
                  - w_side * (45.0 + 100.0 * cw)
                  - w_up * (10.0 - 34.0 * math.sin(2.0 * a)))
        fin_pt = h - w_side * 185.0 + w_up * 55.0 + fwd * 125.0
        tot = max(wind + mow_w + fin, 1e-6)
        c_want = (wind_pt * wind + mow_pt * mow_w + fin_pt * fin) / tot
        self.arm(p, 1, c_want, pole=-w_side - w_up * 0.55, weight=env, max_frac=0.90, reset_from_ref=False)
        self.flick_wrist(p, 1, pitch=8.0 * sw * mow_w, yaw=-7.0 * cw * mow_w)

        steady_pt = h + fwd * (245.0 - 14.0 * sw * mow_w) + w_side * 95.0 - w_up * (105.0 + 14.0 * cw * mow_w)
        self.arm(p, 0, steady_pt, pole=w_side - w_up * 0.35, weight=env, max_frac=0.90, reset_from_ref=False)
        self.flick_wrist(p, 0, pitch=-8.0 * env)

    def hellmask_b(self, p, f, n, t):
        # Sideburns (Nightmare, 129f):
        # Meticulous barber-artist sideburn sculpting! Head-cocked inspection lean-in -> deliberate
        # downward sculpting strokes -> comedic step-back symmetry appraisal -> evening-up pass & flourish!
        env = D.window(t, 0.04, 0.97, fade_in=0.08, fade_out=0.08)
        judge = D.window(t, 0.43, 0.59, fade_in=0.05, fade_out=0.05)
        work = env * (1.0 - 0.85 * judge)
        snip = D.antic_pulse(t, 0.72, 0.76, 0.81, 0.88, antic=-0.22, over=1.18)

        st_a = max(0.0, (t - 0.16) / 0.66) * math.tau * 5.0
        stroke = _shaped_wave(st_a, 0.30)

        # Balanced lean-in (no tabletop over-bend!) -> unmistakable lean BACK to judge symmetry!
        self.torso(p, pitch=8.0 * work - 15.0 * judge + 6.0 * snip,
                   twist=12.0 * work - 13.0 * judge + 7.0 * stroke * work,
                   lean=-7.0 * work + 10.0 * judge, w_split=0.45)

        self.collar(p, 1, shrug=5.0 * work + 11.0 * judge + 9.0 * snip,
                    sweep=9.0 * work - 10.0 * judge)
        self.collar(p, 0, shrug=4.0 * env, sweep=7.0 * work)

        self.head_act(p, pitch=7.0 * work - 8.0 * judge + 10.0 * snip,
                      yaw=15.0 * work - 14.0 * judge,
                      roll=14.0 * work - 15.0 * judge, neck_share=0.40)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        trim_pt = (h + fwd * (240.0 + 18.0 * math.cos(st_a))
                   - w_side * (55.0 + 16.0 * math.sin(st_a))
                   - w_up * (55.0 + 38.0 * stroke + 30.0 * snip))
        judge_pt = h + fwd * 145.0 - w_side * 185.0 + w_up * 20.0
        c_want = D.arc_lerp(trim_pt, judge_pt, judge, -w_side * 35.0 + w_up * 22.0)
        self.arm(p, 1, c_want, pole=-w_side - w_up * 0.5, weight=env, max_frac=0.90, reset_from_ref=False)
        self.flick_wrist(p, 1, pitch=8.0 * stroke * work + 9.0 * snip)

        frame_pt = h + fwd * (230.0 - 65.0 * judge) + w_side * (120.0 + 35.0 * judge) - w_up * (55.0 - 25.0 * judge)
        self.arm(p, 0, frame_pt, pole=w_side - w_up * 0.35, weight=env, max_frac=0.90, reset_from_ref=False)
        self.flick_wrist(p, 0, roll=10.0 * judge)

    def clippings(self, p, f, which, t):
        """Hair clippings off the clippers (T392 second pass): two fans of chips on the mask-strap bones 6 and 8
        (empty on Leo; children of the head through 5 and 7). Hidden, the chain folds the fans down inside the
        chest; while the clippers cut (Little off the Top, Sideburns) it points the fans past the clipper
        head and flutters them, so the chips spray off the blade."""
        rot, org = p.world()
        on = (which == "a" and 0.1 < t < 0.9) or (which == "b" and 0.22 < t < 0.84)
        if not on:                                    # folded inside the chest along the spine: 5 up, 6 down, ...
            spine = K.unit(org[1] - org[5])
            for b, d in ((5, -spine), (6, spine), (7, -spine), (8, spine)):
                p.aim(b, d)
            return
        h, face, up, side = self.frame(p)
        blade = org[24] + rot[24] @ np.array([0.0, 0.0, -self.blade])
        k = f % 6
        p.aim(5, blade - p.joint(5))
        p.aim(6, blade + up * (120 + 30 * k) + face * 40 * math.sin(f) - p.joint(6))
        p.spin(6, K.axis_angle(p.direction(6), 55 * f))
        p.aim(7, blade - p.joint(7))                  # joint 8 now 269 towards the blade: fan B sprays past it
        p.aim(8, blade + up * (230 + 30 * k) + face * 80 - side * 60 * math.cos(f) - p.joint(8))
        p.spin(8, K.axis_angle(p.direction(8), -70 * f))

    # ========================================================================================================
    # 4-1 JERRY! HELLO! (CHAOS)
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

    def _chaos_float_legs(self, p: K.Pose, phase: float, amp: float = 1.0, knee_relax: float = 0.0):
        """Weightless buoyant counter-sway on CHAOS's floating pelvis & dangling legs; `knee_relax` gently
        bends FF7's nearly-straight hanging knees (e.g. c10) so they float organically without hyperextending."""
        fwd, _, side = self.torso_axes(p)
        p.turn(self.spec["pelvis"], fwd, 6.5 * amp * math.sin(phase - 0.8))
        p.turn(self.spec["pelvis"], side, 5.0 * amp * math.cos(phase - 0.6))
        for idx, sign in ((0, 1.0), (1, -1.0)):
            thigh, shin, _ = self.spec["legs"][idx]
            p.turn(thigh, side, 6.0 * amp * math.sin(phase - 1.0 + sign * 0.5))
            p.turn(shin, side, -knee_relax + 5.0 * amp * math.sin(phase - 1.5 + sign * 0.5))

    def chaos_idle(self, p, f, n, t):
        # Classic Uncle Leo "JERRY! HELLO!!" buoyant floating theatrical welcome!
        th = math.tau * f / n
        b0 = _breath(th)
        sw = math.sin(th)
        cw = math.cos(th)

        self.torso(p, pitch=-7.0 + 5.5 * b0, twist=9.0 * cw, lean=9.0 * sw, w_split=0.45)
        self.collar(p, 0, shrug=9.0 + 5.0 * sw, sweep=-5.0)
        self.collar(p, 1, shrug=7.0 - 5.0 * sw, sweep=-5.0)

        self.head_act(p, pitch=-6.0 + 5.5 * math.sin(th - 0.65),
                      yaw=11.0 * math.sin(th - 0.4),
                      roll=7.5 * math.cos(th - 0.6), neck_share=0.40)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        a0 = 2.0 * th
        a1 = 2.0 * th + 1.35
        r_wave = h + w_side * (170.0 + 68.0 * _shaped_wave(a0, 0.22)) + w_up * (185.0 + 32.0 * math.cos(a0)) + fwd * (55.0 + 20.0 * math.sin(a0))
        l_wave = h - w_side * (182.0 + 58.0 * _shaped_wave(a1, 0.22)) + w_up * (135.0 + 28.0 * math.cos(a1)) + fwd * (65.0 + 20.0 * math.cos(a1))
        self.arm(p, 0, r_wave, pole=w_side - w_up * 0.3, max_frac=0.90)
        self.arm(p, 1, l_wave, pole=-w_side - w_up * 0.3, max_frac=0.90)
        self.flick_wrist(p, 0, roll=24.0 * math.sin(a0 - 0.7), pitch=-10.0)
        self.flick_wrist(p, 1, roll=-22.0 * math.sin(a1 - 0.7), pitch=-8.0)

        self._chaos_wings(p, open_deg=8.0, wave_phase=2.0 * th, wave_amp=22.0)
        self._chaos_float_legs(p, th, amp=1.0, knee_relax=4.0)

    def chaos_intro(self, p, f, n, t):
        # Reveal: double-take spotting Jerry -> anticipation coil -> EXPLOSIVE "JERRY!! HELLO!!"
        # booming chest-open burst with ALL FOUR ARMS waving like mad (face framed squarely to camera!).
        spot = D.antic_pulse(f, 3, 7, 13, 23, antic=-0.12, over=1.08)
        coil = D.window(f, 15, 30, fade_in=5.0, fade_out=5.0)
        burst = D.antic_action(f, 22, 27, 36, 46, antic=-0.24, over=1.22) * (1.0 - D.ramp(f, 74, 81))
        wave_w = D.ramp(f, 26, 36, D.ease_out) * (1.0 - D.ramp(f, 75, 81))

        self.torso(p, pitch=14.0 * coil - 15.0 * burst + 5.0 * math.sin(f * math.tau / 20.0) * wave_w,
                   twist=14.0 * spot + 10.0 * math.cos(f * math.tau / 20.0) * wave_w,
                   lean=10.0 * math.sin(f * math.tau / 20.0) * wave_w, w_split=0.45)

        for which in (0, 1):
            self.collar(p, which, shrug=14.0 * burst - 6.0 * coil, sweep=10.0 * coil - 14.0 * burst)

        self.head_act(p, pitch=10.0 * coil - 5.0 * burst,
                      yaw=26.0 * spot + 10.0 * math.sin(f * math.tau / 22.0) * wave_w,
                      roll=-10.0 * spot + 8.0 * math.cos(f * math.tau / 20.0) * wave_w, neck_share=0.42)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        a0 = f * math.tau / 11.0
        a1 = a0 + 1.4
        u_shoot = D.ramp(f, 24, 36, D.ease_out)
        for which, sign, ang, h_off in ((0, 1.0, a0, 190.0), (1, -1.0, a1, 160.0)):
            coil_pt = h + w_side * sign * 125.0 - w_up * 125.0 + fwd * 95.0
            wave_pt = h + w_side * sign * (175.0 + 75.0 * _shaped_wave(ang, 0.24)) + w_up * (h_off + 30.0 * math.cos(ang)) + fwd * 55.0
            want = D.swing_arc(h, coil_pt - h, wave_pt - h, u_shoot, out_boost=0.22, lift=35.0)
            self.arm(p, which, want, pole=w_side * sign - w_up * 0.25,
                     weight=D.ramp(f, 15, 22) * (1.0 - D.ramp(f, 75, 81)), max_frac=0.90)
            self.flick_wrist(p, which, roll=sign * 26.0 * math.sin(ang - 0.7) * wave_w)

        self._chaos_wings(p, open_deg=16.0 * burst - 10.0 * coil, wave_phase=a0, wave_amp=26.0 * wave_w)
        self._chaos_float_legs(p, f * math.tau / 28.0, amp=0.9 * wave_w, knee_relax=6.0 * wave_w)

    def chaos_a(self, p, f, n, t):
        # Hello! (Chaos Saber, 60f):
        # Huge welcoming chest-open wind-up soaring high -> sweeping Uncle Leo double-arm enthusiastic
        # grab/handshake swoop -> proud beaming wave follow-through!
        open_w = D.window(t, 0.02, 0.54, fade_in=0.10, fade_out=0.08)
        swoop = D.antic_pulse(t, 0.42, 0.49, 0.58, 0.78, antic=-0.26, over=1.22)
        follow = D.window(t, 0.68, 0.98, fade_in=0.08, fade_out=0.08)

        a0 = t * math.tau * 5.0
        a1 = a0 + 1.3

        self.torso(p, pitch=-16.0 * open_w + 30.0 * swoop - 10.0 * follow,
                   twist=10.0 * math.sin(a0 * 0.5) * (open_w + follow),
                   lean=10.0 * math.cos(a0 * 0.5) * (open_w + follow), w_split=0.45)

        for which in (0, 1):
            self.collar(p, which, shrug=14.0 * open_w + 8.0 * follow,
                        sweep=-14.0 * open_w + 18.0 * swoop)

        self.head_act(p, pitch=-6.0 * open_w + 10.0 * swoop - 6.0 * follow,
                      yaw=10.0 * math.sin(a0 * 0.5) * (open_w + follow),
                      roll=7.0 * math.cos(a0 * 0.5) * open_w, neck_share=0.42)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        env = D.ramp(t, 0.02, 0.08) * (1.0 - D.ramp(t, 0.90, 0.98))
        u_swoop = max(0.0, min(1.0, swoop))
        for which, sign, ang in ((0, 1.0, a0), (1, -1.0, a1)):
            wave_pt = h + w_side * sign * (185.0 + 68.0 * _shaped_wave(ang, 0.22)) + w_up * (175.0 + 28.0 * math.cos(ang)) + fwd * 55.0
            grab_pt = h + fwd * 245.0 + w_side * sign * (115.0 + 25.0 * math.sin(ang)) - w_up * (20.0 - 30.0 * math.cos(ang))
            want = D.swing_arc(h, wave_pt - h, grab_pt - h, u_swoop, out_boost=0.22, lift=25.0)
            self.arm(p, which, want, pole=w_side * sign - w_up * 0.25, weight=env, max_frac=0.90)
            self.flick_wrist(p, which, roll=sign * 24.0 * math.sin(ang - 0.6) * env, pitch=14.0 * u_swoop)

        # Keep wing wave tame through FF7's fast c6/c7 whip (t=0.35..0.60) so wing hand never pops!
        calm_c6 = 1.0 - 0.72 * D.window(t, 0.34, 0.60, fade_in=0.06, fade_out=0.06)
        self._chaos_wings(p, open_deg=14.0 * open_w * calm_c6 - 6.0 * u_swoop, wave_phase=a0,
                          wave_amp=22.0 * (open_w + follow) * calm_c6, wrap_deg=18.0 * u_swoop)
        self._chaos_float_legs(p, t * math.tau * 2.5, amp=env, knee_relax=8.0 * env)

    def chaos_b(self, p, f, n, t):
        # Big Hug (Satan Slam, 110f — TWO chains: [9,10] t=0.00..0.40 and [11] t=0.41..1.00):
        # Chain 1 (c9+c10): HUGE arms-flung-wide "COME GIVE UNCLE LEO A HUG!!" invitation with face
        # pitched forward into camera against FF7's c10 back-arch, and relaxed floating knees!
        # Chain 2 (c11): Massive arms-wide anticipation -> CRUSHING four-arm bear-hug squeeze-in squash
        # with happy hugging rock -> proud beaming recoil!
        if t <= 0.405:
            invite = D.window(t, 0.03, 0.40, fade_in=0.10, fade_out=0.06)
            beck = math.sin(t * math.tau * 7.5)

            # FF7's c10 already arches Chaos way back! Counter-pitching forward (+16 deg torso, +18 deg head)
            # brings Uncle Leo's beaming welcoming face straight into view while his arms fling wide open!
            self.torso(p, pitch=16.0 * invite + 4.0 * beck * invite,
                       twist=8.0 * beck * invite,
                       lean=8.0 * math.cos(t * math.tau * 7.5) * invite, w_split=0.45)
            for which in (0, 1):
                self.collar(p, which, shrug=10.0 * invite, sweep=-18.0 * invite)

            self.head_act(p, pitch=18.0 * invite + 5.0 * beck * invite,
                          yaw=8.0 * beck * invite, neck_share=0.42)

            h, _, _, _ = self.frame(p)
            fwd, w_up, w_side = self.torso_axes(p)
            for which, sign in ((0, 1.0), (1, -1.0)):
                open_pt = h + w_side * sign * (270.0 + 25.0 * beck) + w_up * (25.0 + 28.0 * beck) + fwd * (115.0 + 25.0 * beck)
                self.arm(p, which, open_pt, pole=w_side * sign - w_up * 0.25, weight=invite, max_frac=0.90)
                self.flick_wrist(p, which, yaw=sign * (18.0 + 16.0 * beck) * invite, roll=sign * 14.0 * invite)

            self._chaos_wings(p, open_deg=20.0 * invite, wave_phase=t * math.tau * 6.0, wave_amp=20.0 * invite)
            # Gently relax FF7's straight 178.5-deg hanging knees on c10 -> ZERO leg locks!
            self._chaos_float_legs(p, t * math.tau * 3.0, amp=invite, knee_relax=16.0)
            return

        # Chain 2: c11 (t in (0.405, 1.00], 65 frames) -> local u in [0, 1]
        u = (t - 0.405) / 0.595
        wide = D.window(u, 0.02, 0.35, fade_in=0.09, fade_out=0.08)
        hug = D.antic_action(u, 0.22, 0.29, 0.40, 0.49, antic=-0.22, over=1.20) * (1.0 - D.ramp(u, 0.66, 0.77))
        hug_pos = max(0.0, hug)
        recoil = D.window(u, 0.66, 0.96, fade_in=0.08, fade_out=0.10)
        sq_pulse = math.sin(u * math.tau * 6.0)
        rock = math.sin(u * math.tau * 3.5)

        self.torso(p, pitch=-12.0 * wide + 34.0 * hug_pos - 14.0 * recoil + 4.0 * sq_pulse * hug_pos,
                   twist=12.0 * rock * hug_pos,
                   lean=12.0 * rock * hug_pos, w_split=0.45)

        for which in (0, 1):
            self.collar(p, which, shrug=12.0 * wide + 10.0 * hug_pos + 10.0 * recoil,
                        sweep=-18.0 * wide + 18.0 * hug_pos - 14.0 * recoil)

        self.head_act(p, pitch=-5.0 * wide + 15.0 * hug_pos - 7.0 * recoil,
                      yaw=-10.0 * rock * hug_pos,
                      roll=12.0 * rock * hug_pos, neck_share=0.40)

        h, _, _, _ = self.frame(p)
        fwd, w_up, w_side = self.torso_axes(p)
        env = D.ramp(u, 0.03, 0.11) * (1.0 - D.ramp(u, 0.88, 0.97))
        for which, sign in ((0, 1.0), (1, -1.0)):
            open_pt = h + w_side * sign * 270.0 + w_up * 20.0 + fwd * 105.0
            close_pt = (h + fwd * (260.0 + 28.0 * sq_pulse * hug_pos)
                        - w_side * sign * (55.0 + 22.0 * sq_pulse * hug_pos)
                        - w_up * (95.0 - 20.0 * rock * sign * hug_pos))
            rec_pt = h + w_side * sign * 245.0 + w_up * 90.0 + fwd * 85.0
            if u < 0.64:
                u_wrap = D.ramp(u, 0.26, 0.41, D.ease_out)
                want = D.swing_arc(h, open_pt - h, close_pt - h, u_wrap, out_boost=0.22, lift=-18.0)
            else:
                u_rel = D.ramp(u, 0.64, 0.78, D.ease_out)
                want = D.swing_arc(h, close_pt - h, rec_pt - h, u_rel, out_boost=0.18, lift=32.0)
            self.arm(p, which, want, pole=w_side * sign - w_up * 0.25, weight=env, max_frac=0.90)
            self.flick_wrist(p, which, yaw=-sign * 20.0 * hug_pos + sign * 18.0 * recoil,
                             pitch=12.0 * sq_pulse * hug_pos)

        self._chaos_wings(p, open_deg=20.0 * wide - 6.0 * hug_pos + 16.0 * recoil,
                          wave_phase=u * math.tau * 5.0,
                          wave_amp=16.0 * wide + 10.0 * hug_pos + 20.0 * recoil,
                          wrap_deg=30.0 * hug_pos)
        self._chaos_float_legs(p, u * math.tau * 3.0, amp=env, knee_relax=12.0 * env)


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
    # (e.g. HELLMASK), step up to key=1 on the longest clips first (0.176 deg/step, invisible and
    # well inside motion_issues slack=1.5 deg).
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
