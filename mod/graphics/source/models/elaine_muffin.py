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
    """Tops Only (3-1, Dolphin Blow: entry 4, 70 frames): eager muffin inspection (0-10), two-handed coil & juicy
    RIP pop with full-body recoil (10-17), full-body twist wind-up & follow-through whip-throw rejecting the stump
    onto the foe (17-23, held until=20, hat after=21), and sassy hip-cocked satisfied eating with laugh reaction
    (45) & moving hold through 69 — zero foot skate, zero elbow/knee locks!"""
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

        # Beat envelopes synced to elaine_muffin.patches (held stump bone 32 until=20, hit/hat at 21, laugh at 45!)
        w_insp = D.window(f, 0.0, 12.0, 3.0, 3.0)                  # eager inspection
        insp_lift = D.ramp(f, 0.0, 8.5, D.ease_out) * (1.0 - D.ramp(f, 10.0, 14.0))
        w_coil = D.window(f, 9.5, 14.5, 2.5, 2.0)                  # two-handed grip & squash coil
        rip = D.antic_action(f, 10.0, 13.0, 16.5, 19.5, antic=-0.22, over=1.18, end=1.0)
        w_rip_pop = D.window(f, 13.0, 18.0, 2.0, 2.5)
        w_wind = D.window(f, 15.0, 19.5, 2.0, 1.8)                 # full-body right twist wind-up
        # Smooth, punchy throw sweep from 17.5 -> 21.8 (releases stump at f=20, stays well under 170 units/f!)
        throw_act = D.antic_action(f, 15.5, 17.8, 21.6, 25.0, antic=-0.22, over=1.12, end=1.0)
        w_throw = D.window(f, 16.5, 26.0, 2.0, 4.0)
        rebound = D.spring_rebound(f - 21.0, freq=0.75, decay=0.28, duration=8.0)
        eat = D.ramp(f, 23.5, 29.0)
        w_laugh = D.window(f, 43.0, 55.0, 3.5, 4.0)                # enjoying the audience laugh at step 45!

        # Rhythmic eating bites: Bite 1 (29..42), laugh beat (44..54), Bite 2 (55..69)
        bite_wave = (math.sin((f - 28.0) * math.pi / 4.2) if 28 <= f < 44
                     else (math.sin((f - 54.0) * math.pi / 4.2) if f >= 54 else 0.0))
        bite_in = max(0.0, bite_wave) * eat * (1.0 - w_laugh)
        chew_bob = abs(math.sin((f - 29.0) * math.pi / 3.2)) * eat * (1.0 - 0.6 * w_laugh)

        # Expressive root motion: inspection lean -> deep rip coil -> upward rip recoil -> throw lunge -> sassy sway!
        sway = math.sin((f - 25.0) * math.tau / 20.0) * eat
        wt_fwd = (24.0 * insp_lift
                  - 20.0 * w_rip_pop
                  - 24.0 * w_wind
                  + 48.0 * max(0.0, throw_act) * w_throw - 14.0 * rebound
                  - 14.0 * w_laugh + 14.0 * bite_in)
        wt_left = (-16.0 * insp_lift
                   + 26.0 * w_rip_pop
                   - 28.0 * w_wind
                   + 26.0 * max(0.0, throw_act) * w_throw
                   + (30.0 + 22.0 * sway) * eat)
        hip_drop = (18.0 * insp_lift
                    + 38.0 * w_coil                                 # squash down to rip!
                    - 18.0 * w_rip_pop                              # upward pop stretch on the RIP!
                    + 26.0 * w_wind                                 # load hips for throw
                    + 38.0 * max(0.0, throw_act) * w_throw - 14.0 * rebound
                    + (12.0 - 12.0 * chew_bob + 10.0 * w_laugh) * eat)
        p.root = home + E.FWD * wt_fwd + E.LEFT * wt_left + K.DOWN * hip_drop
        D.moving_hold(p, f, E.FWD, E.LEFT, amp=1.0, period=18.0, spine_deg=3.8, sway_deg=3.4,
                      head_deg=2.2, hip_drop=5.0, sway_shift=8.0, head=False, root_shift=True)

        # Sassy contrapposto pelvis + full-body throw torque
        p.turn(E.PELVIS, E.FWD, 7.0 * insp_lift - 10.0 * w_rip_pop + 9.0 * w_wind
               - (12.0 + 6.0 * sway) * eat)
        p.turn(E.PELVIS, K.UP, -7.0 * insp_lift + 12.0 * w_rip_pop - 16.0 * w_wind
               + 18.0 * max(0.0, throw_act) * w_throw - 8.0 * eat)

        # Anchor both feet solidly on the floor (zero foot skate, zero knee locks, flat upright boots!)
        E.ground_feet(p, l_ank, 0.0, r_ank, 0.0, stance, max_frac=0.96)

        # Cohesive full upper body (TRUNK + L_COLLAR + R_COLLAR)
        laugh_shimmy = math.sin((f - 43.0) * math.pi / 2.6) * w_laugh
        pitch_up = (12.0 * insp_lift
                    + 13.0 * w_coil
                    - 13.0 * w_rip_pop                              # proud chest pop recoil on the rip!
                    - 6.0 * w_wind
                    + 17.0 * max(0.0, throw_act) * w_throw - 6.0 * rebound
                    + (-6.0 + 8.0 * bite_in - 10.0 * w_laugh) * eat)
        roll_up = (-8.0 * insp_lift
                   - 11.0 * w_rip_pop
                   + 11.0 * w_wind
                   - 9.0 * max(0.0, throw_act) * w_throw
                   + (10.0 + 6.0 * sway + 7.0 * laugh_shimmy) * eat)
        yaw_up = (-8.0 * insp_lift
                  + 15.0 * w_rip_pop
                  - 22.0 * w_wind                                   # big coil twist right!
                  + 22.0 * max(0.0, throw_act) * w_throw            # whip uncoil left!
                  + (8.0 + 7.0 * laugh_shimmy) * eat)
        E.turn_upper(p, E.LEFT, pitch_up)
        E.turn_upper(p, E.FWD, roll_up)
        E.turn_upper(p, K.UP, yaw_up)
        E.shrug(p, left_deg=14.0 * w_rip_pop + 6.0 * bite_in + 6.0 * abs(laugh_shimmy),
                right_deg=14.0 * w_rip_pop + 10.0 * w_wind + 5.0 * eat)

        # Left hand (bone 28 = muffin top): lift to inspect -> RIP up-left -> joyful bites & savoring!
        l_sh, r_sh = p.joint(E.L_UPPER), p.joint(E.R_UPPER)
        start_l = l_sh + E.ax(p, 118, 12, -135)
        cup_l = l_sh + E.ax(p, 152, -16, -62)                       # center chest holding whole muffin
        insp_l = start_l * (1.0 - insp_lift) + cup_l * insp_lift
        ripped_l = l_sh + E.ax(p, 122, 74, 8)                       # pulled boldly up-left on the RIP!
        eat_near = p.joint(E.HEAD) + E.ax(p, 128, 36, -34)          # right up to mouth for bites!
        eat_rest = l_sh + E.ax(p, 128, 68, -68)                     # relaxed proud hold while chewing / laughing

        l_pos = D.arc_lerp(insp_l, ripped_l, max(0.0, rip), E.ax(p, 24, 40, 34))
        if eat > 1e-4:
            snack_p = eat_rest * (1.0 - bite_in) + eat_near * bite_in
            snack_p = snack_p + E.ax(p, -10.0 * w_laugh, 24.0 * w_laugh, 18.0 * chew_bob + 28.0 * w_laugh)
            l_pos = D.arc_lerp(l_pos, snack_p, eat, E.ax(p, 18, 30, 22))
        E.safe_l(p, l_pos, pole=E.ax(p, -0.2, 1.0, -0.82), ref_pose=stance, max_frac=0.92)
        if eat > 0.2:
            p.turn(E.L_HAND, E.ax(p, l=1), -16.0 * bite_in + 12.0 * w_laugh)

        # Right hand (bone 32 = stump until=20): lift -> RIP down-right -> wind-up -> smooth whip-throw -> right hip!
        start_r = r_sh + E.ax(p, 118, -12, -138)
        whole_r = r_sh + E.ax(p, 152, 22, -68)
        insp_r = start_r * (1.0 - insp_lift) + whole_r * insp_lift
        ripped_r = r_sh + E.ax(p, 112, -82, -88)                    # ripped sharply away!
        wind_r = r_sh + E.ax(p, 48, -112, -6)                       # cocked wide-back for throw
        throw_r = r_sh + E.ax(p, 184, -22, -26 + 18 * rebound)      # punchy follow-through whip (smooth < 140/f!)
        hip_r = p.root + E.ax(p, 18, -124, -46)                     # right hand squarely on her right hip!

        r_pos = D.arc_lerp(insp_r, ripped_r, max(0.0, rip), E.ax(p, 15, -40, -24))
        if f >= 15:
            if throw_act < 0.0:
                u_w = min(1.0, -throw_act / 0.22)
                r_pos = D.arc_lerp(r_pos, wind_r, u_w, E.ax(p, -8, -36, 18))
            else:
                r_pos = D.arc_lerp(wind_r, throw_r, min(1.0, throw_act), E.ax(p, 30, -38, 28))
        relax = D.ramp(f, 23.0, 31.5)
        if relax > 1e-4:
            r_pos = D.arc_lerp(r_pos, hip_r, relax, E.ax(p, 16, -48, -22))
        r_pole = E.ax(p, -0.25 - 0.35 * relax, -1.05, -0.78 + 0.42 * relax)
        E.safe_r(p, r_pos, pole=r_pole, ref_pose=stance, max_frac=0.93)

        # Expressive head: inspecting muffin -> pop back on rip -> tracking stump throw -> delighted eating & laugh!
        if f < 13:
            E.look_at(p, face, 0.5 * (l_pos + r_pos), 0.78 * w_insp)
        p.turn(E.HEAD, E.LEFT, -10.0 * w_rip_pop + 6.0 * max(0.0, throw_act) * w_throw
               + (-6.0 + 11.0 * bite_in - 13.0 * w_laugh + 5.0 * math.sin(f * math.pi / 3.2) * (1.0 - w_laugh)) * eat)
        p.turn(E.HEAD, E.FWD, 12.0 * insp_lift - 10.0 * w_rip_pop + (9.0 * sway + 12.0 * laugh_shimmy) * eat)
        p.turn(E.HEAD, K.UP, -10.0 * w_wind + 12.0 * max(0.0, throw_act) * w_throw + 9.0 * laugh_shimmy * eat)
        raw.append(p)

    # Disney overlapping action (keep throw arm lag gentle so release aligns sharply with step 20!)
    over = D.apply_overlap(
        raw,
        {E.TRUNK: 0.35, E.L_COLLAR: 0.5, E.R_COLLAR: 0.5, E.HEAD: 1.25, E.L_FORE: 0.85, E.L_HAND: 1.4, E.R_FORE: 0.6},
        spring=0.06, fade_ends=2.0,
    )
    guarded = D.guard_poses(over, head_bones=[(E.HEAD, 46.0, 7.5)], limb_speed=28.0, ref_pose=stance)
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
