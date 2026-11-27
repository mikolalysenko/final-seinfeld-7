"""Tops Only: keep the top, reject the stump, eat while the victim wears it.

The target's native hit and cleanup remain. A short rigid throw leads into a
bone-attached stump hat; a longer acting beat makes Elaine's choice legible.
Large targets get a wider reaction shot through FF7's own scaled camera helper.
"""
from __future__ import annotations
import struct


def patches(blob):
    w=[]
    def ins(op,rs=0,rt=0,imm=0):w.append((op<<26)|(rs<<21)|(rt<<16)|(imm&65535))
    def addr(rt,value):ins(15,0,rt,value>>16);ins(13,rt,rt,value&65535)
    def call(value):w.extend([(3<<26)|((value>>2)&0x3ffffff),0])
    addr(4,0x1f800000);addr(2,0x801c0400);ins(43,4,2,0)
    ins(13,0,2,0x20);ins(43,4,2,4)
    for o in (8,10,14):ins(41,4,0,o)
    ins(13,0,2,32);ins(41,4,2,12)
    addr(2,0x801517c0);ins(35,2,5,0);ins(13,0,6,12);ins(9,5,5,0x70)
    addr(2,0x801f3d50);ins(35,2,7,0);w.append(0);call(0x800d29d4)
    raw=struct.pack('<'+'I'*len(w),*w)
    # Only the first two projectile steps draw: then the same stump is on
    # the victim. Its native update/lifetime still run to completion.
    guard=struct.pack('<5I',0x86230002,0,0x28620002,
                      0x10400000|((0x7468-(0x73a4+12)-4)//4),0)
    raw=guard+raw
    assert len(raw)<=0x7468-0x73a4
    raw+=bytes(0x7468-0x73a4-len(raw))
    patches=[dict(at='0x73a4',old=blob[0x73a4:0x7468].hex(),new=raw.hex(),about='Rigid muffin draw in the native projectile matrix')]
    # Hide the ring sprites and droplets; preserve native timers and lifecycle.
    for at in (0x6e00,0x700c,0x7200):
        # Native a3 is the append cursor. Preserve the delay slot and return it.
        raw=blob[at+4:at+8]+struct.pack('<I',(7<<21)|(2<<11)|33)
        patches.append(dict(at=hex(at),old=blob[at:at+8].hex(),new=raw.hex()))

    # Keep the muffin's short throw at hand height instead of the dolphin's leap.
    for at in (0x7708,0x7754,0x7798):
        word=struct.unpack_from('<I',blob,at)[0];assert (word>>6)&31==8
        raw=struct.pack('<I',(word&~(31<<6))|(10<<6))
        patches.append(dict(at=hex(at),old=blob[at:at+4].hex(),new=raw.hex()))
    from elaine_props import draw_callback
    top=draw_callback(0x7574,0xd138,bone=28,flags=0x20)
    held=draw_callback(0xfe60,0x10400,bone=32,flags=0x20,until=20)
    hat=draw_callback(0xff80,0x10400,bone=None,flags=0x20,after=21,
                      target=True,wobble=True,stump_hat=True)
    stump=stump_mesh()
    assert 0xfe60+len(top)<=0xff80 and 0xff80+len(held)<=0x100d0
    assert 0x100d0+len(hat)<=0x10400 and 0x10400+len(stump)<=0x1084c
    for at,new in [(0xfe60,top),(0xff80,held),(0x100d0,hat),(0x10400,stump)]:
        patches.append(dict(at=hex(at),old=bytes(len(new)).hex(),new=new.hex()))
    patches += [dict(at='0xcedc',old=blob[0xcedc:0xcee4].hex(),new=struct.pack('<II',0x3c04801c,0x248400d0).hex()),
                dict(at='0x75ac',old=blob[0x75ac:0x75b0].hex(),new=struct.pack('<I',0x34050020).hex()),
                dict(at='0x76a0',old=blob[0x76a0:0x76a4].hex(),new=struct.pack('<I',0x0000a021).hex())]
    for at,value in [(0x75e4,20),(0x7950,(-20)&65535),(0x7eb4,21),(0x7ed4,70)]:
        patches.append(dict(at=hex(at),old=blob[at:at+2].hex(),new=struct.pack('<H',value).hex(),
                           about='Hold, tear, reject, then eat; one native hit'))

    # The kick's flash and six bright puffs hide the food. Retain hit/return.
    for at in (0x7ea0,0x7ea8):
        patches.append(dict(at=hex(at),old=blob[at:at+4].hex(),new=bytes(4).hex(),about='No kick afterimage or flash'))
    at=0x7ce8;raw=struct.pack('<I',0x10000000|((0x7e88-at-4)//4))
    patches.append(dict(at=hex(at),old=blob[at:at+4].hex(),new=raw.hex(),about='Keep the food clear of repeated white puffs'))
    patches.append(dict(at='0x7944',old=blob[0x7944:0x7946].hex(),new=struct.pack('<H',733).hex(),about='Rubbery food impact'))
    return patches


def stump_mesh():
    import cameo_kit as C
    import snap_kit as K
    # An open, tapered paper wrapper with a brown torn surface. Its hollow
    # underside lets the victim wear it instead of hiding the whole head.
    stump=C.Soup.join([
        C.tube([(0,40,0),(0,230,0)],[180,125],(192,149,88),sides=10,caps=False),
        C.tube([(0,32,0),(0,50,0)],[180,180],(147,81,28),sides=10,caps=True),
    ])
    stump.pos*=.9
    return bytes.fromhex(K.mesh_json(stump)['hex'])


def performance(rig):
    """Tops Only (3-1, Dolphin Blow: entry 4, 70 frames): delighted adoring muffin inspection (0..10) ->
    ABRUPT VIOLENT SAVAGE RIP-APART SPASM (cursed_spasm + rage_tremor 11..17) -> BRUTAL FULL-BODY UPPERCUT
    STUMP LAUNCH (17..22, held until=20, hat after=21) -> HUGE off-balance follow-through recoil_knockback
    (21..31) -> abrupt return to blissful smug eating & maniacal cackle tremor at laugh step 45 (31..69)!"""
    import math
    import numpy as np
    import snap_disney as D
    import snap_kit as K
    import elaine_snaps as E

    stance = rig.pose()
    ff7, _ = rig.ff7("TIFA", 4)
    face = E.face_dir(rig)
    home = np.array([ff7[0].root[0], stance.root[1], ff7[0].root[2]], float)
    feet_off = home - stance.root
    feet_off[1] = 0.0
    l_ank = stance.tip(E.L_SHIN) + feet_off
    r_ank = stance.tip(E.R_SHIN) + feet_off
    l_ank[1] = r_ank[1] = stance.tip(E.L_SHIN)[1]

    raw: list[K.Pose] = []
    for f in range(70):
        p = stance.copy()

        # Beat envelopes synced to elaine_muffin.patches (bone 28 top, bone 32 stump until=20, hat after=21, laugh 45!)
        w_insp = D.window(f, 0.0, 11.5, 3.0, 2.5)
        insp_lift = D.ramp(f, 0.0, 8.0, D.ease_out) * (1.0 - D.ramp(f, 10.0, 13.0))
        w_coil = D.window(f, 9.5, 14.0, 2.0, 1.8)
        # ABRUPT SAVAGE RIP-APART SPASM!
        rip = D.deadpan_whip(f, 10.5, 13.8, 17.5, hold_amp=0.04, over=1.30, end=1.0)
        w_spasm = D.window(f, 11.0, 17.5, 1.5, 2.0)

        # BRUTAL FULL-BODY UPPERCUT STUMP LAUNCH peaking right at release f=20..21!
        w_dip = D.window(f, 15.5, 19.2, 1.8, 1.4)                   # deep low uppercut dip!
        upcut = D.punch_impact_pulse(f, 20.8, antic_frames=2.6, snap_frames=2.6, settle_frames=5.5,
                                     antic=-0.34, over=1.28)
        w_upcut = D.window(f, 16.5, 25.5, 1.5, 3.5)
        upcut_pos = max(0.0, upcut) * w_upcut

        # HUGE off-balance follow-through knockback recoil (21..31)!
        kb_dt = f - 21.0
        kb_k = 0.0
        if 0.0 < kb_dt < 10.5:
            u = kb_dt / 10.5
            kb_k = (min(1.0, kb_dt / 2.0) ** 0.7) * (1.0 - D.smoothstep(max(0.0, (u - 0.22) / 0.78)))

        eat = D.ramp(f, 26.5, 32.0)
        w_laugh = D.window(f, 43.0, 55.0, 3.0, 4.0)                # maniacal glee at audience laugh step 45!

        bite_wave = (math.sin((f - 31.0) * math.pi / 4.2) if 31 <= f < 44
                     else (math.sin((f - 54.0) * math.pi / 4.2) if f >= 54 else 0.0))
        bite_in = max(0.0, bite_wave) * eat * (1.0 - w_laugh)
        chew_bob = abs(math.sin((f - 31.0) * math.pi / 3.2)) * eat * (1.0 - 0.6 * w_laugh)

        sway = math.sin((f - 28.0) * math.tau / 20.0) * eat
        wt_fwd = (20.0 * insp_lift
                  - 22.0 * w_spasm
                  - 18.0 * w_dip
                  + 54.0 * upcut_pos                                # savage forward-upward uppercut drive!
                  - 52.0 * kb_k                                     # huge off-balance follow-through knockback!
                  - 14.0 * w_laugh + 14.0 * bite_in)
        wt_left = (-14.0 * insp_lift
                   + 28.0 * w_spasm
                   - 28.0 * w_dip
                   + 28.0 * upcut_pos
                   + (30.0 + 22.0 * sway) * eat)
        hip_drop = (14.0 * insp_lift
                    + 44.0 * w_coil                                 # feral grip squat
                    - 16.0 * w_spasm                                # violent upward rip pop
                    + 48.0 * w_dip                                  # deep uppercut load crouch!
                    - 24.0 * upcut_pos                              # explosive upward uppercut stretch!
                    + 34.0 * kb_k                                   # heavy off-balance stumble drop!
                    + (12.0 - 12.0 * chew_bob + 10.0 * w_laugh) * eat)
        p.root = home + E.FWD * wt_fwd + E.LEFT * wt_left + K.DOWN * hip_drop
        D.moving_hold(p, f, E.FWD, E.LEFT, amp=1.0, period=18.0, spine_deg=3.8, sway_deg=3.4,
                      head_deg=2.2, hip_drop=5.0, sway_shift=8.0, head=False, root_shift=True)

        p.turn(E.PELVIS, E.FWD, 6.0 * insp_lift - 12.0 * w_spasm + 12.0 * w_dip - 10.0 * upcut_pos
               - (12.0 + 6.0 * sway) * eat)
        p.turn(E.PELVIS, K.UP, -6.0 * insp_lift + 14.0 * w_spasm - 18.0 * w_dip
               + 22.0 * upcut_pos - 12.0 * kb_k - 8.0 * eat)

        E.ground_feet(p, l_ank, 0.0, r_ank, 0.0, stance, max_frac=0.96)

        laugh_shimmy = math.sin((f - 43.0) * math.pi / 2.4) * w_laugh
        pitch_up = (10.0 * insp_lift
                    + 14.0 * w_coil
                    - 14.0 * w_spasm
                    + 18.0 * w_dip                                  # leaning low into uppercut coil
                    - 18.0 * upcut_pos                              # wrenching violently UPWARD on uppercut!
                    + (-6.0 + 8.0 * bite_in - 12.0 * w_laugh) * eat)
        roll_up = (-7.0 * insp_lift
                   - 14.0 * w_spasm
                   + 14.0 * w_dip
                   - 16.0 * upcut_pos
                   + (10.0 + 6.0 * sway + 8.0 * laugh_shimmy) * eat)
        yaw_up = (-7.0 * insp_lift
                  + 16.0 * w_spasm
                  - 24.0 * w_dip
                  + 26.0 * upcut_pos                                # brutal uppercut torso whip!
                  + (8.0 + 8.0 * laugh_shimmy) * eat)
        E.turn_upper(p, E.LEFT, pitch_up)
        E.turn_upper(p, E.FWD, roll_up)
        E.turn_upper(p, K.UP, yaw_up)
        E.shrug(p, left_deg=18.0 * w_spasm + 6.0 * bite_in + 8.0 * abs(laugh_shimmy),
                right_deg=18.0 * w_spasm + 16.0 * upcut_pos + 5.0 * eat)

        # Left hand (bone 28 = muffin top): tender inspect -> SAVAGE RIP UP-LEFT -> blissful bites & cackle!
        l_sh, r_sh = p.joint(E.L_UPPER), p.joint(E.R_UPPER)
        start_l = l_sh + E.ax(p, 118, 12, -135)
        cup_l = l_sh + E.ax(p, 152, -16, -62)
        insp_l = start_l * (1.0 - insp_lift) + cup_l * insp_lift
        ripped_l = l_sh + E.ax(p, 116, 86, 26)                      # ripped savagely wide-up!
        eat_near = p.joint(E.HEAD) + E.ax(p, 128, 36, -34)
        eat_rest = l_sh + E.ax(p, 128, 68, -68)

        l_pos = D.arc_lerp(insp_l, ripped_l, min(1.0, max(0.0, rip)), E.ax(p, 26, 44, 38))
        if eat > 1e-4:
            snack_p = eat_rest * (1.0 - bite_in) + eat_near * bite_in
            snack_p = snack_p + E.ax(p, -10.0 * w_laugh, 26.0 * w_laugh, 18.0 * chew_bob + 32.0 * w_laugh)
            l_pos = D.arc_lerp(l_pos, snack_p, eat, E.ax(p, 18, 30, 22))
        E.safe_l(p, l_pos, pole=E.ax(p, -0.2, 1.0, -0.82), ref_pose=stance, max_frac=0.90)
        if eat > 0.2:
            p.turn(E.L_HAND, E.ax(p, l=1), -16.0 * bite_in + 14.0 * w_laugh)

        # Right hand (bone 32 = stump until=20): tender grip -> SAVAGE RIP -> LOW DIP -> BRUTAL UPPERCUT -> hip!
        start_r = r_sh + E.ax(p, 118, -12, -138)
        whole_r = r_sh + E.ax(p, 152, 22, -68)
        insp_r = start_r * (1.0 - insp_lift) + whole_r * insp_lift
        ripped_r = r_sh + E.ax(p, 108, -92, -96)                    # torn violently down-right!
        dip_r = r_sh + E.ax(p, 62, -92, -138)                       # deep low uppercut load!
        uppercut_r = r_sh + E.ax(p, 148, -12, 178)                  # BRUTAL SKYWARD UPPERCUT LAUNCH!
        hip_r = p.root + E.ax(p, 18, -124, -46)

        r_pos = D.arc_lerp(insp_r, ripped_r, min(1.0, max(0.0, rip)), E.ax(p, 16, -42, -26))
        if f >= 15:
            if upcut <= 0.0:
                u_d = D.ramp(f, 15.5, 18.2)
                r_pos = D.arc_lerp(r_pos, dip_r, u_d, E.ax(p, -10, -28, -18))
            else:
                r_pos = D.arc_lerp(dip_r, uppercut_r, min(1.0, upcut), E.ax(p, 52, -32, 18))
        relax = D.ramp(f, 25.5, 33.5)
        if relax > 1e-4:
            r_pos = D.arc_lerp(r_pos, hip_r, relax, E.ax(p, 22, -52, -20))
        r_pole = E.ax(p, -0.25 - 0.35 * relax, -1.05, -0.78 + 0.42 * relax)
        E.safe_r(p, r_pos, pole=r_pole, ref_pose=stance, max_frac=0.91)

        # SAVAGE RIP-APART `cursed_spasm` + `rage_tremor` (11..17) + HUGE uppercut `recoil_knockback` (21..31)!
        if w_spasm > 0.1:
            D.cursed_spasm(p, f, E.FWD, E.LEFT, amp=0.68 * w_spasm, freq=2.0, head_deg=2.2)
            D.rage_tremor(p, f, E.FWD, E.LEFT, amp=0.55 * w_spasm, torso_deg=7.5, arm_deg=8.0, head_deg=1.8, seed=41)
        if kb_k > 1e-4:
            E.elaine_knockback(p, f, 21.0, 10.5, back_deg=25.0, twist_deg=18.0, arm_flail=22.0)
        if w_laugh > 0.15:
            # Maniacal cackling glee shudder during the audience laugh at step 45!
            D.rage_tremor(p, f, E.FWD, E.LEFT, amp=0.45 * w_laugh, torso_deg=5.5, arm_deg=5.0, head_deg=1.6, seed=47)

        if f < 12:
            E.look_at(p, face, 0.5 * (l_pos + r_pos), 0.78 * w_insp)
        p.turn(E.HEAD, E.LEFT, -12.0 * w_spasm - 10.0 * upcut_pos - 10.0 * kb_k
               + (-6.0 + 11.0 * bite_in - 14.0 * w_laugh + 5.0 * math.sin(f * math.pi / 3.2) * (1.0 - w_laugh)) * eat)
        p.turn(E.HEAD, E.FWD, 12.0 * insp_lift - 12.0 * w_spasm + (9.0 * sway + 14.0 * laugh_shimmy) * eat)
        p.turn(E.HEAD, K.UP, -10.0 * w_dip + 14.0 * upcut_pos + 10.0 * laugh_shimmy * eat)
        raw.append(p)

    over = D.apply_overlap(
        raw,
        {E.TRUNK: 0.3, E.L_COLLAR: 0.45, E.R_COLLAR: 0.45, E.HEAD: 1.2, E.L_FORE: 0.75, E.L_HAND: 1.3, E.R_FORE: 0.55},
        spring=0.06, fade_ends=2.0,
    )
    guarded = D.guard_poses(over, head_bones=[(E.HEAD, 46.0, 7.5)], limb_speed=28.0,
                            skip_speed=(E.L_THIGH, E.L_SHIN, E.R_THIGH, E.R_SHIN), ref_pose=stance)
    E.uncrimp_limbs(guarded, include_legs=False)
    return D.clip_from_poses(guarded, weapon=lambda p, f: K.pointing([0, 0, 1], [0, 24000, 0]), about="tops-only")


def camera():
    edits=[]
    for name,offset,old,new in [
        ('STAGE1/CAMDAT0.LZS',0,'f00018fc30f8e803','f000d007e0fc9808'),
        ('STAGE1/CAMDAT1.LZS',0,'f000e80330f818fc','f00030f8e0fc68f7'),
        ('STAGE1/CAMDAT2.LZS',1,'f00018fc30f8e803','f000d007e0fc9808')]:
        edits += [dict(file=name,id=67,script=0,offset=offset,old=old,new=new),
                  dict(file=name,id=67,script=0,offset=8+offset,old='e4',new='ff')]
    edits += [dict(id=67,script=1,offset=4,old='0000',new='38ff'),
              dict(id=67,script=1,offset=8,old='f5',new='ff')]
    return edits
