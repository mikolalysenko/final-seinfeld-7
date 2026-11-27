"""Peterman's Snap!s (FF7: Cait Sith's limits — Lucky Roll & Catalogue).

    uv run python mod/graphics/source/models/peterman_snaps.py          # writes mod/limits/peterman/*.json
    uv run python mod/graphics/source/models/snap_comedy.py peterman    # delegates here

Skeleton (KETCY, 47 bones; verified against KETCY.glb meshes):
  - Tiger legs: R (-x: 1, 2, 3), L (+x: 4, 5, 6); tiger torso/belly 7;
    tiger head 40, jaw 41->42; tiger arms R (-x: 8..11), L (+x: 43..46).
  - Peterman rider: seat chain 12->13, upper torso 14 (neck-guarded by tests:
    <= 50 deg from rest, <= 8 deg/frame), head 15;
    L arm (+x: 16..17 collar, 18 upper, 19 fore, 20 hand; reach 153);
    R arm (-x: 21..22 collar, 23 upper, 24 fore, 25 hand — weapon grip!; reach 153);
    rider legs 28..31 / 36..39.
  - Test invariants:
    * `test_leo_and_peterman_acting_has_no_pops`: `snap_kit.motion_issues`
      (<= 12 deg/frame per bone delta on top of FF7's clip, blending in/out at clip ends)
      on `lucky-roll`.
    * `test_authored_necks_keep_anatomy_and_continuity`: bone 14 (<= 50 deg, <= 8 deg/frame).
    * `test_peterman_geometry_leaves_room_for_finished_slots`: KETCY RAM budget.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import snap_disney as D  # noqa: E402
import snap_kit as K  # noqa: E402
from cameo_kit import ROOT  # noqa: E402

OUT = ROOT / "mod" / "limits"


def catalogue_reels(path: Path) -> None:
    from PIL import Image, ImageDraw
    im = Image.new("P", (128, 160), 0)
    d = ImageDraw.Draw(im)
    colours = [
        (0, 0, 0), (245, 230, 190), (35, 29, 27), (232, 139, 40), (170, 51, 43), (67, 116, 84),
        (208, 161, 112), (128, 79, 39), (245, 245, 230),
    ] + [(110, 100, 85)] * 7
    im.putpalette([v for c in colours for v in c] + [0] * (768 - 48))
    im.info["transparency"] = 0
    # The three matching face tiles assemble an absurdly broad explorer.
    d.rectangle((0, 0, 95, 47), fill=1)
    d.polygon([(14, 45), (28, 25), (68, 25), (82, 45)], fill=5)
    d.ellipse((29, 6, 67, 37), fill=6)
    d.rectangle((12, 5, 83, 14), fill=7)
    d.rectangle((28, 0, 68, 7), fill=7)
    d.rectangle((37, 18, 41, 21), fill=2)
    d.rectangle((56, 18, 60, 21), fill=2)
    d.line((43, 29, 54, 29), fill=2, width=2)
    for x, y in [(0, 56), (32, 56), (64, 56), (0, 104), (32, 104)]:
        d.rectangle((x + 1, y + 1, x + 30, y + 30), fill=1, outline=7, width=2)
    # Catalogue, safari helmet, Urban Sombrero, passport, stuffed tiger.
    d.rectangle((5, 61, 26, 81), fill=4)
    d.rectangle((8, 65, 22, 67), fill=1)
    d.rectangle((8, 72, 20, 78), fill=6)
    d.ellipse((36, 61, 59, 79), fill=7)
    d.rectangle((35, 74, 61, 79), fill=6)
    d.polygon([(67, 76), (74, 73), (78, 62), (84, 62), (88, 73), (93, 76), (93, 80), (67, 80)], fill=2)
    d.rectangle((5, 109, 25, 129), fill=5)
    d.ellipse((10, 113, 20, 123), outline=1, width=2)
    d.ellipse((36, 108, 42, 114), fill=3)
    d.ellipse((54, 108, 60, 114), fill=3)
    d.ellipse((36, 110, 60, 130), fill=3)
    for x in (40, 48, 56):
        d.line((x, 110, x - 2, 116), fill=2, width=2)
    d.rectangle((41, 118, 43, 120), fill=2)
    d.rectangle((53, 118, 55, 120), fill=2)
    d.ellipse((44, 122, 52, 129), fill=1)
    d.rectangle((47, 122, 49, 124), fill=2)
    im.save(path)


def _rider_frame(p: K.Pose) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal chest frame `(sh_mid, left_v, up_v, fwd_v)` riding on Peterman's torso (bone 14).
    - `sh_mid`: midpoint between shoulders 18 (+x, left) and 23 (-x, right)
    - `left_v`: from right shoulder to left shoulder (+x in rest)
    - `up_v`: along Peterman's torso axis (-y in rest)
    - `fwd_v`: out of Peterman's chest toward the enemy (-z in rest)
    """
    sh_l = p.joint(18)
    sh_r = p.joint(23)
    sh_mid = 0.5 * (sh_l + sh_r)
    left_v = K.unit(sh_l - sh_r)
    up_raw = p.direction(14)
    fwd_v = K.unit(np.cross(left_v, up_raw))
    up_v = K.unit(np.cross(fwd_v, left_v))
    return sh_mid, left_v, up_v, fwd_v


def _lucky_roll_poses(rig: K.Rig) -> list[K.Pose]:
    """Lucky Roll (DISE c0, 15 frames): Disney cartoon contrast between the straining stuffed tiger
    heaving furniture-sized dice and J. Peterman casually admiring his safari cuff, then riding the
    throw with a sweeping aristocratic brush-off flourish and cushioned follow-through."""
    ff7, _ = rig.ff7("DISE", 0)
    n = len(ff7)
    acted: list[K.Pose] = []

    for f in range(n):
        base = ff7[f]
        p = base.copy()

        # Disney timing beats synchronized to FF7's 15-frame dice throw:
        #   f=0..7  : tiger shifts back & lifts R foot into heavy wind-up
        #   f=8..11 : tiger lunges forward & heaves the giant dice
        #   f=12..14: tiger bounces back upright into idle
        wind = D.antic_pulse(f, 0.0, 1.5, 5.2, 10.5, antic=-0.16, over=1.08)
        heave = D.antic_pulse(f, 5.5, 7.2, 9.6, 14.0, antic=-0.20, over=1.12)
        recoil = D.spring_rebound(f - 8.8, freq=0.95, decay=0.32, duration=5.8)
        act_w = D.window(f, 0.0, n - 1.0, fade_in=2.5, fade_out=2.8)

        # 1. Stuffed tiger torso (bone 7), head (40), and jaw (42):
        #    Heavy squash/coil back in wind-up, whip forward on heave, spring bounce settle.
        pitch_ax = p.axis([1, 0, 0])
        yaw_ax = p.axis(K.UP)
        roll_ax = p.axis([0, 0, 1])

        p.turn(7, pitch_ax, -11.0 * wind + 11.0 * heave - 4.0 * recoil)
        p.turn(7, yaw_ax, 10.0 * wind - 9.0 * heave)
        p.turn(7, roll_ax, 7.0 * wind - 6.0 * heave + 3.5 * recoil)

        # Tiger head strains back during haul, whips forward on release, bobs on recoil;
        # jaw opens wide in cartoon exertion!
        p.turn(40, pitch_ax, -15.0 * wind + 16.0 * heave - 6.0 * recoil)
        p.turn(40, yaw_ax, 8.0 * wind - 7.0 * heave)
        jaw_open = 20.0 * max(0.0, wind) + 28.0 * max(0.0, heave) + 6.0 * max(0.0, recoil)
        p.turn(42, pitch_ax, jaw_open)

        # Open tiger's right arm/paw cleanly outward/forward during entry frames 0..2 so the raised
        # paw clears Peterman's megaphone completely with a broader wind-up silhouette.
        paw_clear = D.window(f, -1.0, 4.4, fade_in=1.2, fade_out=2.4)
        p.turn(10, roll_ax, -23.0 * paw_clear)
        p.turn(10, pitch_ax, 10.0 * paw_clear)
        p.turn(11, roll_ax, -22.0 * paw_clear)

        # 2. Peterman's aristocratic counter-acting (seat 13, torso 14, head 15):
        #    While the tiger strains below, Peterman leans casually back, checks his cuff,
        #    rides the lunge with subtle inertial recoil, and watches proudly.
        p.turn(13, pitch_ax, -8.0 * wind + 5.0 * recoil)
        p.turn(14, yaw_ax, -16.0 * act_w + 10.0 * heave)
        p.turn(14, pitch_ax, -10.0 * wind + 7.0 * heave - 4.0 * recoil)

        cuff_w = D.window(f, 1.0, 9.0, fade_in=2.5, fade_out=2.2)
        p.turn(15, yaw_ax, 18.0 * cuff_w - 10.0 * heave)
        p.turn(15, pitch_ax, 16.0 * cuff_w - 20.0 * heave - 5.0 * recoil)

        # 3. Peterman's arms in torso-local shoulder space (reach = 153 units; soft-clamped so lk=0!):
        #    L arm (18,19,20): raises cuff gracefully before chest -> sweeps out in aristocratic
        #                      "voila / flick speck off sleeve" arc!
        #    R arm (23,24,25, megaphone): lifted cleanly above tiger head/paw -> celebratory raise!
        _, left_v, up_v, fwd_v = _rider_frame(p)
        sh_l = p.joint(18)
        sh_r = p.joint(23)

        l_cuff = sh_l - left_v * 18.0 + up_v * 10.0 + fwd_v * 110.0
        l_flourish = sh_l + left_v * 88.0 + up_v * 62.0 + fwd_v * 60.0
        l_t = D.ramp(f, 5.5, 10.2, D.ease_in_out_back)
        l_target = D.arc_lerp(l_cuff, l_flourish, l_t, left_v * 30.0 + up_v * 26.0 + fwd_v * 18.0)
        l_pole = left_v * 0.85 - up_v * 0.45 - fwd_v * 0.35

        r_poise = sh_r - left_v * 80.0 + up_v * 44.0 + fwd_v * 70.0
        r_raise = sh_r - left_v * 86.0 + up_v * 92.0 + fwd_v * 48.0
        r_t = D.ramp(f, 5.8, 10.2, D.ease_out_back)
        r_target = D.arc_lerp(r_poise, r_raise, r_t, -left_v * 28.0 + up_v * 26.0 + fwd_v * 14.0)
        r_pole = -left_v * 0.85 - up_v * 0.45 - fwd_v * 0.35

        # Blend L arm smoothly from FF7; engage R megaphone lift from f=0 (SC.native's
        # smooth=11.8 guarantees <=11.8 deg/f entry/exit blend) so f=0 clears TIGER_HEAD cleanly.
        l_base_wr = base.tip(19)
        r_base_wr = base.tip(24)
        arm_w = D.window(f, 0.0, n - 1.0, fade_in=1.6, fade_out=2.0)
        r_arm_w = 1.0 - D.ramp(f, n - 3.0, n - 1.0, D.smoothstep)
        l_goal = D.arc_lerp(l_base_wr, l_target, arm_w, up_v * 16.0 * math.sin(math.pi * arm_w))
        r_goal = D.arc_lerp(r_base_wr, r_target, r_arm_w, up_v * 14.0 * math.sin(math.pi * r_arm_w))

        D.safe_reach(p, 18, l_goal, l_pole, ref_pose=base, max_frac=0.92, min_frac=0.35, reset_from_ref=True)
        D.safe_reach(p, 23, r_goal, r_pole, ref_pose=base, max_frac=0.92, min_frac=0.35, reset_from_ref=True)

        # Overlapping theatrical wrist flourishes (bones 20 & 25); angle megaphone slightly up/out
        # at entry (f=0..2) and peak lunge (f=10) so the bell never grazes tiger head or Peterman's head.
        l_flick = D.antic_pulse(f, 4.5, 6.5, 9.8, 13.8, antic=-0.30, over=1.15)
        p.turn(20, left_v, 20.0 * cuff_w - 28.0 * l_flick)
        p.turn(20, fwd_v, -18.0 * l_flick)
        p.turn(25, left_v, -18.0 * (cuff_w + 0.7 * paw_clear) + 18.0 * heave)
        p.turn(25, up_v, 14.0 * act_w - 18.0 * paw_clear - 16.0 * heave)

        acted.append(p)

    # Successive breaking of joints (follow-through & overlapping action on distal joints)
    delays = {15: 0.9, 19: 0.7, 20: 1.3, 24: 0.7, 25: 1.3, 40: 0.6, 42: 1.1}
    return D.apply_overlap(acted, delays, spring=0.07, fade_ends=2.2)


def _catalogue_root_dy(gf: float) -> float:
    """Smooth cartoon squash (+y down) & celebratory stretch (-y up) for Catalogue's 43-frame
    three-part sequence (`s12`: 0..28, `s13`: 29..32, `s14`: 33..42). Exact 0 at ends."""
    # Phase 1 (s12 start): inhale squash (+22 at gf=4) -> lift (-11 at gf=8) as Peterman hops up
    inhale = 22.0 * D.antic_pulse(gf, 0.0, 4.0, 8.0, 12.0, antic=1.0, over=-0.52)
    # Phase 2 (s12 pitch, gf=12..23): tiger plants its weighty paws firmly while Peterman's
    # arms, chest, head, and the tiger's roaring head carry the grand "Urban Sombrero" reveal.
    # Phase 3 (s12 tail -> s13 climax -> s14 explosive spring release):
    #   Smoothly hunkers down into deep +34 squash across s13 (gf=29..32, hip_span ~ 12),
    #   then explodes upward to -24 stretch on s14 (gf=35..36) with cushioned landing bounce!
    if gf < 23.0:
        climax = 0.0
    elif gf <= 30.5:
        u = (gf - 23.0) / 7.5
        climax = 34.0 * D.smoothstep(u)
    elif gf <= 35.8:
        u = (gf - 30.5) / 5.3
        # Smooth upward launch out of the deep crouch into celebratory stretch
        climax = 34.0 - 58.0 * D.smootherstep(u)
    elif gf <= 41.2:
        u = (gf - 35.8) / 5.4
        # Cushioned landing squash rebound (+7 around gf=38.6) settling smoothly to 0
        climax = -24.0 * (1.0 - D.smoothstep(u)) * math.cos(u * math.pi * 1.12)
    else:
        climax = 0.0
    return inhale + climax


def _catalogue_poses(rig: K.Rig) -> tuple[list[K.Pose], list[int]]:
    """Catalogue (KETCY stored slots 12 [29f], 13 [4f], 14 [10f] = 43 frames total):
    Grand three-act J. Peterman sales pitch!
      - s12 (gf=0..28) : Tiger inhales/squashes as Peterman gathers arms inward, then sweeps BOTH
                         arms wide open in a grand "Behold the Urban Sombrero!" presentation arc
                         with puffed chest, pompous head sweep, and lively moving hold, before
                         coiling down into peak anticipation.
      - s13 (gf=29..32): Peak anticipation compression — tiger hunkering deep & straining cleanly
                         (low curvature on bone 7 so huge paw 46 never pops!), Peterman coiled
                         forward intently.
      - s14 (gf=33..42): Explosive triumphant release — tiger springs upward with celebratory roar
                         and cushioned rebound while Peterman throws his megaphone arm sky-high in
                         a sweeping curtain-call flourish and settles smoothly into FF7's end pose.
    """
    import snap_comedy as SC

    slots = (12, 13, 14)
    counts = [len(rig.model.animations()[0][s].frames) for s in slots]
    ff7_run = [rig.pose(s, f) for s, n in zip(slots, counts) for f in range(n)]
    total = len(ff7_run)  # 43 frames
    acted: list[K.Pose] = []

    for gf in range(total):
        base = ff7_run[gf]
        p = base.copy()
        pitch_ax = p.axis([1, 0, 0])
        yaw_ax = p.axis(K.UP)
        roll_ax = p.axis([0, 0, 1])

        # -- Beat envelopes across the continuous 43-frame performance --
        gather_w = D.window(gf, 0.0, 10.5, fade_in=3.0, fade_out=3.2)
        # Grand wide-open reveal ("Behold the Urban Sombrero!"): coils at gf=8.5, sweeps open by gf=14,
        # holds with organic moving-hold life through gf=23, then folds smoothly into climax coil.
        reveal_in = D.antic_action(gf, 5.5, 8.5, 14.0, 18.5, antic=-0.16, over=1.14, end=1.0)
        reveal_out = 1.0 - D.ramp(gf, 23.0, 29.0, D.smoothstep)
        reveal_w = reveal_in * reveal_out
        hold_life = D.window(gf, 11.5, 24.5, fade_in=3.0, fade_out=3.0)
        breath = D.breath_wave(gf, period=12.0, phase=0.3)

        # Climax tension crouch (peaks smoothly across s13: gf=29..32, low curvature!)
        climax_w = D.window(gf, 23.5, 35.5, fade_in=6.0, fade_out=3.0)
        # Explosive triumphant release (s14: gf=33..42)
        triumph_w = D.antic_pulse(gf, 30.8, 32.4, 36.2, 42.0, antic=-0.14, over=1.12)
        settle_b = D.spring_rebound(gf - 35.8, freq=0.90, decay=0.36, duration=6.2)

        # 1. Stuffed tiger torso (bone 7), head (40), jaw (42):
        #    Keep bone 7 smooth across s13 (gf=28..33) so huge paw 46 (len -453) never spikes `pop`!
        tiger_pitch = (
            -7.5 * gather_w
            - 5.0 * reveal_w
            + 3.0 * hold_life * breath
            + 11.5 * climax_w
            - 11.0 * max(0.0, triumph_w)
            - 3.5 * settle_b
        )
        tiger_roll = (
            6.0 * hold_life * math.sin((gf - 12.0) * math.pi / 5.5)
            - 3.0 * climax_w
            + 5.5 * max(0.0, triumph_w)
        )
        p.turn(7, pitch_ax, tiger_pitch)
        p.turn(7, roll_ax, tiger_roll)

        # Tiger head & jaw join the show: eager gasp on build-up, grin during sales pitch,
        # tucked straining grunt on s13 climax, triumphant upward roar on s14!
        p.turn(40, pitch_ax, -12.0 * gather_w - 8.0 * reveal_w + 10.0 * climax_w - 18.0 * max(0.0, triumph_w))
        p.turn(40, yaw_ax, 10.0 * hold_life * math.sin((gf - 13.0) * math.pi / 6.0))
        jaw_deg = (
            18.0 * gather_w
            + 14.0 * max(0.0, reveal_w) * (0.65 + 0.35 * breath)
            + 6.0 * climax_w
            + 32.0 * max(0.0, triumph_w)
        )
        p.turn(42, pitch_ax, jaw_deg)

        # Open tiger's raised right arm/paw (bones 10 & 11) cleanly outward during the two
        # raised-paw cheer beats (s12 gf=0..8 and s14 gf=36..41) so the chubby tiger paw frames
        # Peterman joyfully instead of clipping through his megaphone!
        paw_clear_12 = D.window(gf, -1.0, 9.5, fade_in=1.5, fade_out=3.0)
        paw_clear_14 = D.window(gf, 34.5, 42.5, fade_in=2.5, fade_out=2.2)
        paw_open = paw_clear_12 + paw_clear_14
        if paw_open > 1e-4:
            p.turn(10, roll_ax, -24.0 * paw_open)
            p.turn(11, roll_ax, -18.0 * paw_open)

        # 2. Peterman torso (bone 14 — neck-guarded!) & silver-haired head (bone 15):
        #    Puffed chest & pompous sweep during reveal; dramatic forward pitch on climax;
        #    proud chin-up flourish on triumphant reveal!
        p.turn(14, pitch_ax, 5.0 * gather_w - 10.0 * reveal_w + 10.0 * climax_w - 11.0 * max(0.0, triumph_w))
        p.turn(14, yaw_ax, 14.0 * hold_life * math.sin((gf - 12.0) * math.pi / 6.5) - 8.0 * max(0.0, triumph_w))

        head_yaw = (
            -10.0 * gather_w
            + 26.0 * hold_life * math.sin((gf - 12.5) * math.pi / 5.5)
            - 8.0 * max(0.0, triumph_w)
        )
        head_pitch = (
            8.0 * gather_w
            - 14.0 * max(0.0, reveal_w)
            - 4.0 * hold_life * breath
            + 16.0 * climax_w
            - 22.0 * max(0.0, triumph_w)
        )
        p.turn(15, yaw_ax, head_yaw)
        p.turn(15, pitch_ax, head_pitch)

        # 3. Peterman's sweeping theatrical arms in torso-local frame (reach = 153; max_frac=0.93 -> lk=0!):
        _, left_v, up_v, fwd_v = _rider_frame(p)
        sh_l = p.joint(18)
        sh_r = p.joint(23)

        # Key 3D offsets from each shoulder (all ~95..134 units: lush curved elbows, zero hyperextension!)
        l_off_gather = -left_v * 14.0 - up_v * 12.0 + fwd_v * 96.0
        l_off_wide = left_v * 94.0 + up_v * (56.0 + 14.0 * breath * hold_life) + fwd_v * 56.0
        l_off_climax = left_v * 68.0 + up_v * 8.0 + fwd_v * 82.0
        l_off_triumph = left_v * 92.0 + up_v * 74.0 + fwd_v * 48.0

        r_off_gather = -left_v * 16.0 + up_v * 42.0 + fwd_v * 94.0
        r_off_wide = -left_v * 88.0 + up_v * (74.0 + 16.0 * breath * hold_life) + fwd_v * 54.0
        r_off_climax = -left_v * 46.0 + up_v * 20.0 + fwd_v * 96.0
        r_off_triumph = -left_v * 66.0 + up_v * 106.0 + fwd_v * 42.0

        # Curved 3D radial arcs (`D.swing_arc` & `D.arc_lerp`) connecting the 4 dramatic poses:
        if gf < 8.5:
            # Entry blend into gathered anticipation coil
            l_tgt = sh_l + l_off_gather
            r_tgt = sh_r + r_off_gather
        elif gf < 23.5:
            # Grand "Behold the Urban Sombrero!" radial swing wide open with upward lift
            t_open = D.antic_action(gf, 8.0, 9.5, 14.5, 19.0, antic=-0.10, over=1.10, end=1.0)
            l_tgt = D.swing_arc(sh_l, l_off_gather, l_off_wide, max(0.0, min(1.0, t_open)), out_boost=0.14, lift=24.0)
            r_tgt = D.swing_arc(sh_r, r_off_gather, r_off_wide, max(0.0, min(1.0, t_open)), out_boost=0.14, lift=26.0)
            if t_open > 1.0:
                # Subtle overshoot push past wide pose at peak flourish
                l_tgt = l_tgt + (left_v * 10.0 + up_v * 12.0) * (t_open - 1.0)
                r_tgt = r_tgt + (-left_v * 10.0 + up_v * 14.0) * (t_open - 1.0)
        elif gf < 32.5:
            # Fold smoothly from wide presentation into tense climax anticipation (across s12->s13!)
            t_coil = D.ramp(gf, 23.0, 30.0, D.smoothstep)
            l_tgt = D.arc_lerp(sh_l + l_off_wide, sh_l + l_off_climax, t_coil, up_v * 16.0 + fwd_v * 22.0)
            r_tgt = D.arc_lerp(sh_r + r_off_wide, sh_r + r_off_climax, t_coil, up_v * 18.0 + fwd_v * 24.0)
        else:
            # Explosive triumphant swing sky-high on s14!
            t_up = D.ramp(gf, 32.0, 36.2, D.ease_out_back)
            l_tgt = D.swing_arc(sh_l, l_off_climax, l_off_triumph, max(0.0, min(1.0, t_up)), out_boost=0.16, lift=24.0)
            r_tgt = D.swing_arc(sh_r, r_off_climax, r_off_triumph, max(0.0, min(1.0, t_up)), out_boost=0.16, lift=28.0)

        # Blend smoothly from FF7's starting wrist (gf=0..3) and back to FF7's ending wrist (gf=38..42);
        # lift the right megaphone arm right from gf=0 (smoothed_run handles the <=11.5 deg/f entry)
        # so it clears TIGER_HEAD & TIGER_R_PAW cleanly on s12 frames 0..3.
        arm_env = D.window(gf, 0.0, total - 1.0, fade_in=3.5, fade_out=4.2)
        r_arm_env = 1.0 - D.ramp(gf, total - 3.5, total - 1.0, D.smoothstep)
        l_goal = D.arc_lerp(base.tip(19), l_tgt, arm_env, up_v * 14.0 * math.sin(math.pi * arm_env))
        r_goal = D.arc_lerp(base.tip(24), r_tgt, r_arm_env, up_v * 14.0 * math.sin(math.pi * r_arm_env))

        l_pole = left_v * 0.90 - up_v * 0.42 - fwd_v * 0.35
        r_pole = -left_v * 0.90 - up_v * 0.42 - fwd_v * 0.35

        D.safe_reach(p, 18, l_goal, l_pole, ref_pose=base, max_frac=0.93, min_frac=0.35, reset_from_ref=True)
        D.safe_reach(p, 23, r_goal, r_pole, ref_pose=base, max_frac=0.93, min_frac=0.35, reset_from_ref=True)

        # Clean wrist flourishes (bones 20 & 25) along the primary flexion axis
        p.turn(20, left_v, 18.0 * gather_w - 24.0 * max(0.0, reveal_w) - 16.0 * max(0.0, triumph_w))
        p.turn(25, left_v, 14.0 * gather_w - 20.0 * max(0.0, reveal_w) + 18.0 * climax_w - 24.0 * max(0.0, triumph_w))

        acted.append(p)

    # Apply Disney follow-through & overlapping action on expressive silhouette joints
    delays = {15: 1.0, 19: 0.8, 24: 0.8, 40: 0.6, 42: 1.1}
    overlapped = D.apply_overlap(acted, delays, spring=0.07, fade_ends=3.0)

    # Limit per-bone acting delta on top of FF7 to <= 11.5 deg/frame, blending cleanly at start & end
    run = SC.smoothed_run(ff7_run, overlapped, speed=11.5)

    # Layer continuous cartoon hip squash-and-stretch with grounded tiger feet (zero foot skate!)
    # and enforce ONE continuous natural_neck(14) guard across all 43 frames (seamless s12->s13->s14).
    neck14 = K.natural_neck(14, limit=47.0, speed=7.2)
    for gf, p in enumerate(run):
        dy = _catalogue_root_dy(gf)
        if abs(dy) > 1.5:
            p.root = p.root + np.array([0.0, dy, 0.0])
            D.replant_ff7_feet(p, ff7_run[gf], max_frac=0.955)
        neck14(p, gf)

    return run, counts


def comedy() -> list[Path]:
    from fs7 import battlemodel as bm, snapkit
    import snap_comedy as SC
    import peterman_outcomes

    rig = K.Rig.party("KETCY")

    # -- 1-1 Lucky Roll (DISE c0, 15 frames) ---------------------------------------------------
    lucky_acted = _lucky_roll_poses(rig)

    def pose(p, f, n):
        p.local = [r.copy() for r in lucky_acted[f].local]

    at, _, old = K.effect_meshes("DISE")[0]
    old.vertices = [tuple(int(x * 3) for x in v) for v in old.vertices]
    dice = {"hex": old.encode().hex(), "about": "Comically oversized dice, original legible pips and tumble retained"}
    results = [
        SC.install(
            "cait_sith", "peterman", "1-1", "lucky-roll", "DISE",
            {0: SC.native(rig, "DISE", 0, pose, smooth=11.8)},
            "Lucky Roll: Peterman casually inspects his cuff and flourishes while the stuffed tiger heaves furniture-sized dice",
            meshes={at: dice},
        )
    ]

    # -- 2-1 Catalogue (KETCY stored slots 12, 13, 14 = 43 frames) -----------------------------
    run, counts = _catalogue_poses(rig)
    # Consistent megaphone grip in bone 25 across all three slots (no seam pop between s12/s13/s14)
    grip = rig.grip(25, 12, 0)
    model_clips = {}
    offset = 0
    for (source, dest), n in zip(((12, 42), (13, 43), (14, 37)), counts):
        mine = run[offset:offset + n]
        offset += n
        model_clips[dest] = K.clip(lambda f, mine=mine: mine[f], n, weapon=K.held(25, grip))

    def _compact_key4(frames: list[list[int]], tol: int, skip_bones: tuple[int, ...] = (14,)) -> list[list[int]]:
        """Hold sub-threshold key=4 deltas (16 = 1.41 deg, 32 = 2.81 deg) on interior frames
        so KETCY's custom tiger-rider body stays under its 61,440-byte RAM cap with zero mesh
        compaction, preserving exact clip endpoints and bone 14's neck-continuity track."""
        out = [list(f) for f in frames]
        n = len(out)
        nb = (len(out[0]) - 3) // 3
        for b in range(nb):
            if b in skip_bones:
                continue
            for axis in range(3):
                col = 3 + 3 * b + axis
                cur = out[0][col]
                for i in range(1, n - 1):
                    v = out[i][col]
                    diff = ((v - cur + 2048) % 4096) - 2048
                    if abs(diff) <= tol:
                        out[i][col] = cur
                    else:
                        cur = v
        return out

    stored = {}
    for source, dest in [(12, 42), (13, 43), (14, 37)]:
        c = model_clips[dest]
        a = snapkit.requantise(bm.Animation(0, c.body, len(c.body)), 4)
        w = snapkit.requantise(bm.Animation(0, c.weapon, len(c.weapon)), 4)
        b_frames = [list(p) + [v for r in rs for v in r] for p, rs in a.frames]
        b_frames = _compact_key4(b_frames, tol=32 if source == 12 else 16)
        stored[str(source)] = {
            "body": {"key": 4, "frames": b_frames},
            "weapon": {"key": 4, "frames": [list(p) + [v for r in rs for v in r] for p, rs in w.frames]},
        }
    path = SC.install(
        "cait_sith", "peterman", "2-1", "catalogue", "FIRE", {},
        "Catalogue: J. Peterman's grand theatrical sales pitch atop his squashing, roaring stuffed tiger",
    )
    data = json.loads(path.read_text())
    data["stored"] = stored
    data["reels"] = "catalogue-reels.png"
    data["outcomes"] = peterman_outcomes.outcomes()
    peterman_outcomes.urban_sombrero_sheet(path.parent / "urban-sombrero.png")
    peterman_outcomes.discontinued_imprint(path.parent / "discontinued-imprint.png")
    peterman_outcomes.walkout_doors(path.parent / "walkout-doors.png")
    config = OUT / "peterman.toml"
    text = config.read_text()
    if "textures.paste" in text:
        text = text[:text.index('\n[[snap."2-1".textures.paste]]')]
    text = text.rstrip() + "\n"
    config.write_text(text + peterman_outcomes.texture_toml())
    path.write_text(json.dumps(data, separators=(",", ":")).replace("],[", "],\n[") + "\n")
    catalogue_reels(path.parent / "catalogue-reels.png")
    results.append(path)
    return results


if __name__ == "__main__":
    for p in comedy():
        print(p.relative_to(ROOT))
