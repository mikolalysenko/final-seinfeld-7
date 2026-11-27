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
    """Lucky Roll (DISE c0, 15 frames — T635 shock-comedy overhaul):
    Pompous deadpan aristocrat buildup (`deadpan_whip`) -> ABRUPT VIOLENT HIGH-STAKES
    CRAPS-TABLE THROW -> rodeo whiplash knockback, contrasted against the FERAL BUCKING,
    15 Hz TREMORING, JAW-CHOMPING STUFFED TIGER rearing and thrashing underneath!"""
    ff7, _ = rig.ff7("DISE", 0)
    n = len(ff7)
    acted: list[K.Pose] = []

    for f in range(n):
        base = ff7[f]
        p = base.copy()

        # Shock-comedy timing synchronized to FF7's 15-frame giant-dice throw:
        #   f=0..5  : eerie deadpan narrator composure on top; feral seething tiger coil below
        #   f=6..9  : ABRUPT 3-frame `deadpan_whip` craps-table throw + explosive tiger buck
        #   f=10..14: violent recoil knockback & frantic bucking bounce -> snap back to dignity
        whip = D.deadpan_whip(f, 5.2, 8.6, 13.8, hold_amp=0.05, over=1.30, end=1.0)
        wind = D.antic_pulse(f, 0.0, 1.5, 5.0, 9.5, antic=-0.18, over=1.18)
        heave = D.punch_impact_pulse(f, 9.2, antic_frames=2.5, snap_frames=1.8, settle_frames=4.8,
                                     antic=-0.32, over=1.28)
        recoil = D.spring_rebound(f - 8.8, freq=1.10, decay=0.30, duration=5.6)
        act_w = D.window(f, 0.0, n - 1.0, fade_in=2.0, fade_out=2.4)

        # 15 Hz feral tiger shudder (+/-5.2 deg -> 10.4 deg/f, stays cleanly inside <12 deg/f!)
        sgn = 1.0 if (f & 1) == 0 else -1.0
        sgn2 = 1.0 if ((f + 1) & 2) == 0 else -1.0
        trem_w = D.window(f, 1.0, 13.0, fade_in=1.5, fade_out=2.0)

        pitch_ax = p.axis([1, 0, 0])
        yaw_ax = p.axis(K.UP)
        roll_ax = p.axis([0, 0, 1])

        # 1. FERAL BUCKING STUFFED TIGER (torso 7, head 40, snapping jaw 42, thrashing paws):
        #    Deep violent rear-back + 15 Hz rage tremor -> explosive forward heave + bucking recoil!
        p.turn(7, pitch_ax, -16.0 * wind + 18.0 * max(0.0, heave) - 9.0 * recoil + 3.2 * trem_w * sgn)
        p.turn(7, yaw_ax, 13.0 * wind - 13.0 * max(0.0, heave) + 4.8 * trem_w * sgn2)
        p.turn(7, roll_ax, 9.0 * wind - 8.0 * max(0.0, heave) + 5.0 * trem_w * sgn)

        # Tiger head bucks & trembles menacingly; jaw snaps wildly in 15 Hz feral chomp -> giant roar!
        p.turn(40, pitch_ax, -20.0 * wind + 22.0 * max(0.0, heave) - 10.0 * recoil + 5.0 * trem_w * sgn)
        p.turn(40, yaw_ax, 11.0 * wind - 10.0 * max(0.0, heave) + 5.2 * trem_w * sgn2)
        jaw_open = (
            26.0 * max(0.0, wind)
            + 42.0 * max(0.0, heave)
            + 10.0 * max(0.0, recoil)
            + 5.4 * trem_w * sgn
        )
        p.turn(42, pitch_ax, max(0.0, jaw_open))

        # Open tiger's right arm/paw cleanly outward/forward on f=0..2 so the megaphone NEVER clips b11,
        # then add crisp feral claw twitching on both tiger paws during wind-up & heave!
        paw_clear = D.window(f, -1.0, 4.4, fade_in=1.2, fade_out=2.4)
        claw_w = D.window(f, 2.5, 12.5, fade_in=1.5, fade_out=2.0)
        p.turn(10, roll_ax, -23.0 * paw_clear - 4.8 * claw_w * sgn)
        p.turn(10, pitch_ax, 10.0 * paw_clear + 9.0 * max(0.0, heave))
        p.turn(11, roll_ax, -22.0 * paw_clear + 5.0 * claw_w * sgn2)
        p.turn(45, roll_ax, 4.8 * claw_w * sgn)
        p.turn(45, pitch_ax, -10.0 * wind + 11.0 * max(0.0, heave))
        p.turn(46, roll_ax, -5.0 * claw_w * sgn2)

        # 2. PETERMAN: POMPOUS DEADPAN SETUP -> ABRUPT CRAPS-TABLE SNAP -> VIOLENT RECOIL KNOCKBACK!
        #    Apply subtle knockback to rider seat (13) & torso (14) on tiger's explosive launch (f=9..13).
        cuff_w = D.window(f, 0.5, 6.2, fade_in=1.5, fade_out=1.5)
        kick_w = D.window(f, 8.8, 13.8, fade_in=1.2, fade_out=2.2)

        p.turn(13, pitch_ax, -5.0 * cuff_w + 10.0 * max(0.0, heave) - 14.0 * kick_w + 6.0 * recoil)
        p.turn(13, roll_ax, 5.5 * kick_w * sgn2)

        # Torso (14 — neck-guarded): eerie deadpan twist -> sharp craps-throw snap -> knockback lean!
        p.turn(14, yaw_ax, -14.0 * cuff_w + 18.0 * (whip - 0.05) * act_w - 10.0 * kick_w)
        p.turn(14, pitch_ax, -6.0 * cuff_w + 12.0 * max(0.0, heave) - 11.0 * kick_w)

        # Silver-haired head (15): pompous chin-up deadpan -> sharp craps-table glare -> whiplash snap back!
        p.turn(15, yaw_ax, 16.0 * cuff_w - 18.0 * max(0.0, heave) + 12.0 * kick_w)
        p.turn(15, pitch_ax, 12.0 * cuff_w + 18.0 * max(0.0, heave) - 24.0 * kick_w - 6.0 * recoil)

        # 3. Peterman's arms in torso-local shoulder space (reach = 153; safe_reach guarantees lk=0!):
        #    L arm (18..20): eerie still cuff-poise -> ABRUPT `deadpan_whip` high-stakes craps snap!
        #    R arm (23..25, megaphone): high deadpan poise (clearing b40/b11!) -> triumphant throw & recoil flail!
        _, left_v, up_v, fwd_v = _rider_frame(p)
        sh_l = p.joint(18)
        sh_r = p.joint(23)

        l_cuff = sh_l - left_v * 18.0 + up_v * 12.0 + fwd_v * 108.0
        l_throw = sh_l + left_v * 94.0 + up_v * 42.0 + fwd_v * 76.0
        l_t = max(0.0, min(1.22, whip))
        l_target = D.arc_lerp(l_cuff, l_throw, min(1.0, l_t), left_v * 34.0 + up_v * 24.0 + fwd_v * 24.0)
        if l_t > 1.0:
            l_target = l_target + (left_v * 14.0 + fwd_v * 12.0) * (l_t - 1.0)
        l_pole = left_v * 0.85 - up_v * 0.45 - fwd_v * 0.35

        # Keep megaphone cleanly clear of TIGER_HEAD (f=0), TIGER_R_PAW (f=1), and HEAD (f=10)!
        r_poise = sh_r - left_v * 82.0 + up_v * 48.0 + fwd_v * 68.0
        r_throw = sh_r - left_v * 92.0 + up_v * 96.0 + fwd_v * 42.0
        r_t = max(0.0, min(1.18, whip))
        r_target = D.arc_lerp(r_poise, r_throw, min(1.0, r_t), -left_v * 30.0 + up_v * 26.0 + fwd_v * 12.0)
        r_pole = -left_v * 0.85 - up_v * 0.45 - fwd_v * 0.35

        l_base_wr = base.tip(19)
        r_base_wr = base.tip(24)
        arm_w = D.window(f, 0.0, n - 1.0, fade_in=1.5, fade_out=2.0)
        r_arm_w = 1.0 - D.ramp(f, n - 3.0, n - 1.0, D.smoothstep)
        l_goal = D.arc_lerp(l_base_wr, l_target, arm_w, up_v * 16.0 * math.sin(math.pi * arm_w))
        r_goal = D.arc_lerp(r_base_wr, r_target, r_arm_w, up_v * 14.0 * math.sin(math.pi * r_arm_w))

        D.safe_reach(p, 18, l_goal, l_pole, ref_pose=base, max_frac=0.92, min_frac=0.35, reset_from_ref=True)
        D.safe_reach(p, 23, r_goal, r_pole, ref_pose=base, max_frac=0.92, min_frac=0.35, reset_from_ref=True)

        # Sharp craps-dice wrist snap (bone 20) & clear outward megaphone flourish (bone 25)
        l_snap = D.punch_impact_pulse(f, 8.8, antic_frames=2.2, snap_frames=1.6, settle_frames=4.5,
                                      antic=-0.35, over=1.25)
        p.turn(20, left_v, 18.0 * cuff_w - 34.0 * l_snap)
        p.turn(20, fwd_v, -22.0 * l_snap)
        p.turn(25, left_v, -18.0 * (cuff_w + 0.7 * paw_clear) + 18.0 * max(0.0, heave))
        p.turn(25, up_v, 12.0 * act_w - 18.0 * paw_clear - 20.0 * max(0.0, heave) - 10.0 * kick_w)

        acted.append(p)

    # Crisp overlapping action on distal joints (tightened fade so whip stays punchy!)
    delays = {15: 0.7, 19: 0.5, 20: 1.0, 24: 0.5, 25: 1.0, 40: 0.5, 42: 0.8}
    return D.apply_overlap(acted, delays, spring=0.09, fade_ends=2.0)


def _catalogue_root_dy(gf: float) -> float:
    """Feral cartoon squash (+y down) and explosive rodeo launch (-y up) for Catalogue's 43-frame
    three-part sequence (`s12`: 0..28, `s13`: 29..32, `s14`: 33..42).
    Exact 0 at ends; plants paws during gf=12..23 so the feral tiger's torso/head/clawing carries
    the mid-clip chaos while keeping KETCY RAM <= 61,440 (`compact=False`)."""
    # Phase 1 (s12 start): deep tiger inhale squash (+24 at gf=4) -> pop (-12 at gf=8)
    inhale = 24.0 * D.antic_pulse(gf, 0.0, 4.0, 8.0, 12.0, antic=1.0, over=-0.50)
    # Phase 2 (s12 gf=12..23): paws planted while tiger torso/head/jaws/claws erupt in feral tremor
    # Phase 3 (s12 tail gf=23..28 -> s13 deep +38 crouch gf=29..32 -> s14 explosive -28 launch):
    if gf < 23.0:
        climax = 0.0
    elif gf <= 30.5:
        u = (gf - 23.0) / 7.5
        climax = 38.0 * D.smoothstep(u)
    elif gf <= 35.6:
        u = (gf - 30.5) / 5.1
        # Explosive feral upward launch from +38 crouch to -28 peak stretch!
        climax = 38.0 - 66.0 * D.smootherstep(u)
    elif gf <= 41.2:
        u = (gf - 35.6) / 5.6
        # Heavy cushioned landing squash rebound (+9 around gf=38.5) settling cleanly to 0
        climax = -28.0 * (1.0 - D.smoothstep(u)) * math.cos(u * math.pi * 1.12)
    else:
        climax = 0.0
    return inhale + climax


def _catalogue_poses(rig: K.Rig) -> tuple[list[K.Pose], list[int]]:
    """Catalogue (KETCY stored slots 12 [29f], 13 [4f], 14 [10f] = 43 frames — T635 overhaul):
    Maximum comedy contrast: aristocratic deadpan pitch atop a FERAL BUCKING, CLAWING, TREMORING TIGER!
      - s12 (gf=0..10) : Eerie deadpan aristocratic gather while tiger inhales & bares jaws.
      - s12 (gf=11..28): Abrupt `deadpan_whip` wide-open "Urban Sombrero" flourish, hijacked by the
                         tiger erupting into feral clawing, 15 Hz rage tremor, and a violent rodeo buck
                         that forces Peterman to clutch for dear life on top!
      - s13 (gf=29..32): Peak bucking compression (+38 crouch) with rabid tiger head/jaw tremor
                         (low curvature on bone 7 so huge paw 46 never pops!) while Peterman clings
                         for dear life in classic bull-rider silhouette (left hand gripping down,
                         megaphone arm thrown sky-high!).
      - s14 (gf=33..42): Explosive feral launch (-28 stretch) & roaring tiger cheer that whiplashes
                         Peterman backward (`recoil_knockback`-style shock) before he abruptly regains
                         aristocratic composure into FF7's exact idle pose!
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

        # 15 Hz frame-alternating tremor polarity (amplitude kept <=5.2 deg so deltas stay clean!)
        sgn = 1.0 if (gf & 1) == 0 else -1.0
        sgn2 = 1.0 if ((gf + 1) & 2) == 0 else -1.0

        # -- Beat envelopes across the continuous 43-frame comedy rollercoaster --
        gather_w = D.window(gf, 0.0, 10.5, fade_in=2.8, fade_out=2.2)
        # ABRUPT 3-frame `deadpan_whip` reveal at gf=10.5 -> 13.5!
        reveal_in = D.deadpan_whip(gf, 10.2, 13.5, 17.5, hold_amp=0.03, over=1.28, end=1.0)
        reveal_out = 1.0 - D.ramp(gf, 21.0, 26.5, D.smoothstep)
        reveal_w = reveal_in * reveal_out
        hold_life = D.window(gf, 12.5, 22.5, fade_in=2.0, fade_out=2.5)
        breath = D.breath_wave(gf, period=11.0, phase=0.2)

        # Feral tiger eruption window: sharp deadpan-to-chaos contrast!
        # Calm pompous reveal (gf=11..18) -> SUDDEN FERAL RODEO ERUPTION (gf=19..28 -> s13 -> s14)!
        feral_s12 = D.window(gf, 18.5, 28.0, fade_in=2.0, fade_out=2.2)
        buck_spike = D.punch_impact_pulse(gf, 22.5, antic_frames=2.5, snap_frames=2.0, settle_frames=4.5,
                                          antic=-0.25, over=1.22)
        climax_w = D.window(gf, 23.5, 35.5, fade_in=5.5, fade_out=3.0)
        # Explosive triumphant feral launch (s14: gf=33..42)
        triumph_w = D.punch_impact_pulse(gf, 36.0, antic_frames=2.5, snap_frames=2.2, settle_frames=5.8,
                                         antic=-0.18, over=1.22)
        settle_b = D.spring_rebound(gf - 35.8, freq=1.00, decay=0.34, duration=6.2)

        # 1. FERAL BUCKING STUFFED TIGER (torso 7, head 40, snapping jaw 42, clawing paws):
        #    Keep bone 7 smooth across s13 (gf=28..33) so huge paw 46 never spikes `pop`!
        tiger_trem_7 = D.window(gf, 19.5, 27.5, fade_in=1.5, fade_out=2.0)
        tiger_pitch = (
            -8.0 * gather_w
            - 5.5 * max(0.0, reveal_w)
            - 12.0 * max(0.0, buck_spike)
            + 13.5 * climax_w
            - 14.0 * max(0.0, triumph_w)
            - 4.5 * settle_b
        )
        tiger_roll = (
            6.5 * hold_life * math.sin((gf - 12.0) * math.pi / 4.5)
            + 3.4 * tiger_trem_7 * sgn
            - 3.5 * climax_w
            + 7.0 * max(0.0, triumph_w)
        )
        p.turn(7, pitch_ax, tiger_pitch)
        p.turn(7, roll_ax, tiger_roll)

        # Tiger head & jaw go FULL FERAL during the rodeo eruption & s13 crouch (gf=19..33),
        # then unleash a giant celebratory roar on s14 launch (gf=34..38)!
        head_trem = D.window(gf, 19.0, 33.5, fade_in=1.5, fade_out=1.5)
        p.turn(40, pitch_ax, (
            -13.0 * gather_w
            - 10.0 * max(0.0, reveal_w)
            - 16.0 * max(0.0, buck_spike)
            + 12.0 * climax_w
            - 22.0 * max(0.0, triumph_w)
            + 6.2 * head_trem * sgn
        ))
        jaw_deg = (
            20.0 * gather_w
            + 18.0 * max(0.0, reveal_w) * (0.65 + 0.35 * breath)
            + 28.0 * max(0.0, buck_spike)
            + 24.0 * climax_w
            + 42.0 * max(0.0, triumph_w)
            + 8.0 * head_trem * sgn
        )
        p.turn(42, pitch_ax, max(0.0, jaw_deg))

        # Tiger paws:
        #   - Open right arm/paw (10, 11) cleanly outward on s12 gf=0..8 & s14 gf=35..41 so the
        #     megaphone NEVER clips b11!
        #   - Unleash feral alternating clawing swipes on upper tiger arms (10 & 45, swinging the
        #     full 684-unit paw!) during the rodeo eruption (gf=19..27), keeping byte cost ultra-lean.
        paw_clear_12 = D.window(gf, -1.0, 9.5, fade_in=1.5, fade_out=3.0)
        paw_clear_14 = D.window(gf, 34.5, 42.5, fade_in=2.5, fade_out=2.2)
        paw_open = paw_clear_12 + paw_clear_14
        claw_swipe = math.sin((gf - 18.5) * math.pi / 3.0)
        if paw_open > 1e-4:
            p.turn(10, roll_ax, -24.0 * paw_open)
            p.turn(11, roll_ax, -18.0 * paw_open)
        if feral_s12 > 1e-4:
            p.turn(10, pitch_ax, 11.0 * feral_s12 * claw_swipe)
            p.turn(45, pitch_ax, -11.0 * feral_s12 * claw_swipe)

        # 2. PETERMAN: ARISTOCRATIC DEADPAN -> RODEO CLINGING FOR DEAR LIFE -> WHIPLASH SHOCK!
        #    (Seat bone 13 kept native to stay comfortably inside KETCY's 61,440-byte RAM cap;
        #     torso 14 & silver-haired head 15 carry the full deadpan-to-whiplash contrast!)
        p.turn(14, pitch_ax, (
            4.0 * gather_w
            - 11.0 * max(0.0, reveal_w)
            - 9.0 * max(0.0, buck_spike)
            + 13.0 * climax_w
            - 14.0 * max(0.0, triumph_w)
        ))
        p.turn(14, yaw_ax, 14.0 * hold_life * math.sin((gf - 12.0) * math.pi / 5.5) - 9.0 * max(0.0, triumph_w))

        head_yaw = (
            -8.0 * gather_w
            + 26.0 * hold_life * math.sin((gf - 12.5) * math.pi / 5.0)
            + 12.0 * max(0.0, buck_spike)
            - 10.0 * max(0.0, triumph_w)
        )
        head_pitch = (
            6.0 * gather_w
            - 16.0 * max(0.0, reveal_w)
            - 20.0 * max(0.0, buck_spike)
            + 22.0 * climax_w
            - 28.0 * max(0.0, triumph_w)
            - 5.0 * settle_b
        )
        p.turn(15, yaw_ax, head_yaw)
        p.turn(15, pitch_ax, head_pitch)

        # 3. Peterman's arms in torso-local shoulder space (reach = 153; max_frac=0.93 -> lk=0!):
        #    - gather : eerie deadpan poise (megaphone lifted cleanly clear of b40 & b11!)
        #    - wide   : ABRUPT `deadpan_whip` rock-steady grand "Urban Sombrero!" presentation
        #    - cling  : BULL-RIDER PANIC! Left hand grips DOWN toward the tiger's ears holding on for
        #               dear life while right megaphone arm flails SKY-HIGH for rodeo balance!
        #    - triumph: Whiplashed sky-high shock-triumph flourish -> snap cleanly back to idle!
        _, left_v, up_v, fwd_v = _rider_frame(p)
        sh_l = p.joint(18)
        sh_r = p.joint(23)

        l_off_gather = -left_v * 14.0 - up_v * 10.0 + fwd_v * 96.0
        l_off_wide = left_v * 96.0 + up_v * 64.0 + fwd_v * 52.0
        # Clinging for dear life on the peak buck & s13 crouch!
        l_off_cling = left_v * 22.0 - up_v * 34.0 + fwd_v * 102.0
        l_off_triumph = left_v * 96.0 + up_v * 82.0 + fwd_v * 42.0

        r_off_gather = -left_v * 18.0 + up_v * 44.0 + fwd_v * 92.0
        r_off_wide = -left_v * 90.0 + up_v * 82.0 + fwd_v * 50.0
        # Rodeo balance: megaphone arm thrown HIGH & WIDE while left hand clings!
        r_off_rodeo = -left_v * 88.0 + up_v * 92.0 + fwd_v * 44.0
        r_off_triumph = -left_v * 70.0 + up_v * 110.0 + fwd_v * 38.0

        if gf < 10.2:
            # Eerie deadpan hold before the abrupt whip-snap
            l_tgt = sh_l + l_off_gather
            r_tgt = sh_r + r_off_gather
        elif gf < 21.5:
            # ABRUPT 3-frame `deadpan_whip` wide-open sales flourish!
            t_open = D.deadpan_whip(gf, 10.2, 13.6, 17.8, hold_amp=0.02, over=1.18, end=1.0)
            l_tgt = D.swing_arc(sh_l, l_off_gather, l_off_wide, max(0.0, min(1.0, t_open)), out_boost=0.16, lift=26.0)
            r_tgt = D.swing_arc(sh_r, r_off_gather, r_off_wide, max(0.0, min(1.0, t_open)), out_boost=0.16, lift=28.0)
            if t_open > 1.0:
                l_tgt = l_tgt + (left_v * 12.0 + up_v * 14.0) * (t_open - 1.0)
                r_tgt = r_tgt + (-left_v * 12.0 + up_v * 14.0) * (t_open - 1.0)
        elif gf < 32.5:
            # Tiger bucks violently -> Peterman whips left hand DOWN to cling & right megaphone SKY-HIGH!
            t_cling = D.deadpan_whip(gf, 21.2, 24.8, 29.0, hold_amp=0.05, over=1.12, end=1.0)
            l_tgt = D.arc_lerp(sh_l + l_off_wide, sh_l + l_off_cling, max(0.0, min(1.0, t_cling)),
                               left_v * 16.0 + fwd_v * 26.0)
            r_tgt = D.arc_lerp(sh_r + r_off_wide, sh_r + r_off_rodeo, max(0.0, min(1.0, t_cling)),
                               -left_v * 18.0 + up_v * 22.0)
        else:
            # Explosive s14 feral launch -> both arms flung sky-high in whiplashed shock-triumph!
            t_up = D.ramp(gf, 32.2, 35.8, D.ease_out_back)
            l_tgt = D.swing_arc(sh_l, l_off_cling, l_off_triumph, max(0.0, min(1.0, t_up)), out_boost=0.18, lift=28.0)
            r_tgt = D.swing_arc(sh_r, r_off_rodeo, r_off_triumph, max(0.0, min(1.0, t_up)), out_boost=0.16, lift=26.0)

        # Blend smoothly from FF7's starting wrist (gf=0..3) and back to FF7's ending wrist (gf=38..42);
        # engage right megaphone arm right from gf=0 so s12 frames 0..3 clear TIGER_HEAD & TIGER_R_PAW!
        arm_env = D.window(gf, 0.0, total - 1.0, fade_in=3.5, fade_out=4.2)
        r_arm_env = 1.0 - D.ramp(gf, total - 3.5, total - 1.0, D.smoothstep)
        l_goal = D.arc_lerp(base.tip(19), l_tgt, arm_env, up_v * 14.0 * math.sin(math.pi * arm_env))
        r_goal = D.arc_lerp(base.tip(24), r_tgt, r_arm_env, up_v * 14.0 * math.sin(math.pi * r_arm_env))

        l_pole = left_v * 0.90 - up_v * 0.42 - fwd_v * 0.35
        r_pole = -left_v * 0.90 - up_v * 0.42 - fwd_v * 0.35

        D.safe_reach(p, 18, l_goal, l_pole, ref_pose=base, max_frac=0.93, min_frac=0.35, reset_from_ref=True)
        D.safe_reach(p, 23, r_goal, r_pole, ref_pose=base, max_frac=0.93, min_frac=0.35, reset_from_ref=True)

        # Single-axis megaphone wrist flick (bone 25); leave tiny hand 20 native for lean KETCY RAM
        p.bend(25, (1, 0, 0), 14.0 * gather_w - 22.0 * max(0.0, reveal_w) + 16.0 * climax_w - 26.0 * max(0.0, triumph_w))

        acted.append(p)

    # Apply crisp follow-through & overlapping action on head/tiger-head/jaw (keeping arms sharp & compact!)
    delays = {15: 0.9, 40: 0.5, 42: 0.9}
    overlapped = D.apply_overlap(acted, delays, spring=0.09, fade_ends=2.8)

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
        b_frames = _compact_key4(b_frames, tol=32 if source in (12, 14) else 16)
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
