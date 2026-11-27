"""Cuban Rollers: an overconfident sales demonstration turns into a coughing fit."""
import math
import numpy as np
import cameo_kit as C
import snap_disney as D
import snap_kit as K
import kramer_snaps as R

def cigar_mesh():
    kr=R.Kramer();F=R.yawed(kr.front0,-15)
    def tube(a,b,r0,r1,c):
        return C.tube([F*a,F*b],[r0,r1],c,sides=6,caps=True)
    return bytes.fromhex(K.mesh_json(C.Soup.join([
        tube(-65,0,34,39,(77,34,15)),
        tube(55,250,42,48,(77,34,15)),
        tube(0,55,39,42,(224,177,56)),
        tube(250,280,48,43,(52,43,37)),
        tube(280,292,43,32,(238,86,24)),
    ]))['hex'])

def performance(kr):
    """Cuban Rollers (83 frames, MEIKYO): suave cigar puff setup -> ABRUPT violent coughing-fit / smoke-choke
    15Hz tremor (`rage_tremor` + `punch_impact_pulse` + `recoil_knockback` synced to puffs 38, 49, 60) ->
    absurd triumphant Broadway grand-sweep exhale (`deadpan_whip`)!"""
    F = R.yawed(kr.front0, -15)
    L = R.left_of(F)
    # World-space grounded foot anchors (zero skate!): suave stance -> stagger step on cough 2 -> smooth step back
    l_base = np.array([0.0, -float(R.ANKLE_H), 0.0]) + L * 102.0 + F * 18.0
    r_base = np.array([0.0, -float(R.ANKLE_H), 0.0]) - L * 102.0 - F * 18.0
    l_stag = l_base + F * 115.0 + L * 30.0
    r_brace = r_base - F * 60.0 - L * 24.0
    l_track = [(-1, -1, l_base), (45.0, 49.0, l_stag), (68.0, 73.0, l_base)]
    r_track = [(-1, -1, r_base), (55.0, 59.0, r_brace), (70.0, 75.0, r_base)]

    def pose(f):
        feet = {
            "L": R.kramer_step_seq(l_track, f, lift=95.0),
            "R": R.kramer_step_seq(r_track, f, lift=95.0),
        }
        mid = 0.5 * (feet["L"][0] + feet["R"][0])
        # Phase 1 (0..11): Suave Kramer cigar pitch!
        pitch = 1.0 - D.ramp(f, 10.0, 15.0)
        # Phase 2 (12..33): Deep deadpan-smug chest-puffing cigar drag!
        to_mouth = D.ramp(f, 11.0, 21.0, D.ease_in_out) * (1.0 - D.ramp(f, 31.0, 35.5, D.ease_out))
        inhale = D.antic_pulse(f, 18.0, 21.0, 28.5, 35.0, antic=-0.12, over=1.22)
        inh = max(0.0, inhale)
        # Phase 3 (35..67): THREE VIOLENT ESCALATING SMOKE-CHOKE HACKS (punch_impact_pulse at 38, 49, 60!)
        c1 = D.punch_impact_pulse(f, 38.2, antic_frames=2.5, snap_frames=1.8, settle_frames=6.0, antic=-0.28, over=0.92)
        c2 = D.punch_impact_pulse(f, 49.2, antic_frames=2.8, snap_frames=1.8, settle_frames=6.2, antic=-0.34, over=1.24)
        c3 = D.punch_impact_pulse(f, 60.2, antic_frames=3.0, snap_frames=1.8, settle_frames=7.8, antic=-0.40, over=1.54)
        cough = c1 + c2 + c3
        cough_pos = max(0.0, cough)
        cough_gasp = max(0.0, -cough)
        fit_w = D.window(f, 34.0, 68.5, fade_in=2.5, fade_out=4.0)
        escalate = D.ramp(f, 36.0, 62.0)
        # Phase 4 (68..82): ABRUPT deadpan_whip -> absurd triumphant Broadway grand-sweep exhale!
        recover = D.deadpan_whip(f, 67.5, 71.5, 78.0, hold_amp=0.03, over=1.30, end=1.0)
        rec = max(0.0, recover)

        sway = (22.0 * math.sin(f * 0.45) * pitch - 24.0 * inh + 28.0 * math.sin(f * 0.78) * fit_w + 18.0 * math.sin((f - 70.0) * 0.4) * rec)
        h = (
            508.0
            + 12.0 * math.sin(f * 0.5) * pitch
            + 30.0 * inh
            + 24.0 * cough_gasp
            - 96.0 * min(1.5, cough_pos)
            + 26.0 * min(1.2, rec)
        )
        fwd_shift = -36.0 * inh + 34.0 * min(1.3, cough_pos) - 18.0 * min(1.0, rec)
        root_xz = (mid[0] + L[0] * sway + F[0] * fwd_shift, mid[2] + L[2] * sway + F[2] * fwd_shift)
        bow = -5.0 * pitch - 18.0 * inh - 12.0 * cough_gasp + 36.0 * min(1.4, cough_pos) - 17.0 * min(1.2, rec)
        side = 5.0 * math.sin(f * 0.45) * (pitch + min(1.0, rec)) + 12.0 * min(1.2, cough_pos) * math.sin(f * 0.65)
        twist = 8.0 * math.sin(f * 0.45) * pitch + 18.0 * min(1.2, cough_pos) - 12.0 * min(1.0, rec)
        p = kr.stand(F, height=h, at=root_xz, bow=bow, side=side, twist=twist, feet=feet, splay=13.0)
        D.moving_hold(p, f, F, L, amp=0.6 * (pitch + min(1.0, rec) + 0.2), period=24.0, head=False)

        # Right hand (holding the oversized glowing Cuban cigar — NEVER clips face!):
        sh_r = p.joint(R.R_UPPER)
        offer = sh_r + F * 160.0 - L * 85.0 + R.UPV * (45.0 + 22.0 * math.sin(f * 0.55) * pitch)
        mouth = kr.face(p) + R.DOWNV * 78.0 + F * 62.0 - L * 12.0
        far_out = sh_r - L * 178.0 + F * 68.0 + R.UPV * (15.0 + 44.0 * cough_gasp - 42.0 * min(1.2, cough_pos))
        # Absurd triumphant Broadway grand-sweep exhale pose!
        grand_r = sh_r - L * 165.0 + F * 95.0 + R.UPV * (108.0 + 18.0 * math.sin((f - 70.0) * 0.5))
        right = D.arc_lerp(offer, mouth, to_mouth, -L * 55.0 + R.UPV * 35.0)
        right = D.arc_lerp(right, far_out, fit_w, -L * 45.0 + R.DOWNV * 25.0)
        right = D.arc_lerp(right, grand_r, min(1.0, rec), -L * 55.0 + R.UPV * 60.0)
        kr.hand(p, -1, right, R.K.unit(F - L * (0.45 * fit_w) + R.UPV * (0.35 * min(1.0, rec))),
                pole=R.DOWNV - L * 0.85, max_frac=0.88)

        # Left hand: open salesman palm -> smug hip -> frantic smoke-choke windmill -> triumphant Broadway grand sweep!
        sh_l = p.joint(R.L_UPPER)
        palm = sh_l + F * 125.0 + L * 135.0 + R.DOWNV * (55.0 - 25.0 * math.sin(f * 0.55) * pitch)
        smug_hip = sh_l + R.DOWNV * 175.0 + L * 95.0 + F * 25.0
        w_ang = (f - 34.0) * 1.1
        clear_smoke = (
            kr.chest(p) + F * (112.0 + 26.0 * math.cos(w_ang)) + L * (36.0 + 78.0 * math.sin(w_ang))
            + R.UPV * (52.0 + 34.0 * math.cos(w_ang * 1.4))
        )
        grand_l = sh_l + L * 172.0 + F * 85.0 + R.UPV * (105.0 + 20.0 * math.cos((f - 70.0) * 0.5))
        left = D.arc_lerp(palm, smug_hip, to_mouth * 0.85, L * 45.0)
        left = D.arc_lerp(left, clear_smoke, fit_w, L * 55.0 + R.UPV * 40.0)
        left = D.arc_lerp(left, grand_l, min(1.0, rec), L * 60.0 + R.UPV * 55.0)
        l_dir = R.K.unit(F - L * (0.35 + 0.35 * math.sin(w_ang) * fit_w) + R.UPV * (0.35 * fit_w + 0.45 * min(1.0, rec)))
        kr.hand(p, 1, left, l_dir, pole=R.DOWNV + L * 0.85, max_frac=0.88)

        kr.look(p, F + R.UPV * (0.24 * inh + 0.26 * min(1.0, rec) - 0.20 * min(1.2, cough_pos)))
        kr.nod(p, -10.0 * inh + 15.0 * min(1.2, cough_pos) - 9.0 * min(1.0, rec))
        kr.tilt(p, 8.0 * math.sin(f * 0.4) * pitch + 13.0 * math.sin(f * 0.55) * fit_w + 11.0 * min(1.0, rec))

        # Escalating 15Hz smoke-choke coughing tremor + monster 3rd-cough recoil knockback!
        choke_amp = fit_w * (0.35 + 0.48 * escalate) * (0.55 + 0.45 * min(1.0, cough_pos))
        if choke_amp > 0.02:
            D.rage_tremor(p, f, F, L, amp=choke_amp, torso_deg=7.5, arm_deg=8.0, head_deg=2.2)
        D.recoil_knockback(p, f, 60.2, 7.2, F, L, back_deg=22.0, twist_deg=16.0, arm_flail=16.0)
        return p

    return {
        0: R.disney_clip(
            pose,
            83,
            overlap_scale=0.72,
            spring=0.09,
            weapon=kr.stash(),
            about="Suave cigar puff -> violent smoke-choke tremor cough fit -> absurd triumphant grand-sweep exhale",
        )
    }


def smoke_callback(caster):
    """Use MEIKYO's own particle renderer and descriptor, with a mouth anchor.

    Generic rigid-mesh rendering is unsuitable for this sprite format. The
    native 0x94 particle callback supplies the projection/draw calling sequence.
    """
    import struct
    words = []
    def ins(op, rs=0, rt=0, imm=0):
        words.append((op << 26) | (rs << 21) | (rt << 16) | (imm & 65535))
    def addr(rt, value):
        ins(15, rt=rt, imm=value >> 16); ins(13, rt, rt, value & 65535)
    def call(address):
        words.extend([0x0C000000 | ((address >> 2) & 0x3FFFFFF), 0])
    def move(rd, rs):
        words.append((rs << 21) | (rd << 11) | 33)
    ins(9, 29, 29, -0x70); ins(43, 29, 31, 0x68)
    call(0x801B089C)
    addr(2, 0x8015169C); ins(33, 2, 3); words.append(0)
    words.append((3 << 16) | (3 << 11) | (5 << 6))
    addr(2, 0x80162978); words.append((2 << 21) | (3 << 16) | (2 << 11) | 33)
    ins(33, 2, 3, 2); words.append(0)
    ins(9, 3, 3, -37); ins(11, 3, 2, 32)
    stops = [len(words)]; ins(4, 2, 0); words.append(0)
    # Three separate expanding puffs, on the three body coughs. Leave a
    # clean gap between them so the smoke does not become a held icon.
    for _ in range(2):
        ins(11, 3, 2, 11); ins(5, 2, 0, 2); words.append(0); ins(9, 3, 3, -11)
    ins(11, 3, 2, 7)
    stops.append(len(words)); ins(4, 2, 0); words.append(0)
    ins(43, 29, 3, 0x5C)
    addr(2, caster); ins(35, 2, 4); ins(13, 0, 5, R.HEAD); ins(9, 29, 6, 0x40)
    call(0x800D3994)
    front = R.yawed(R.Kramer().front0, -15)
    for offset, delta in [(0x40, round(front[0] * 140)), (0x42, -70), (0x44, round(front[2] * 140))]:
        ins(33, 29, 2, offset); words.append(0); ins(9, 2, 2, delta); ins(41, 29, 2, offset)
    # Shared descriptor is restored by every native particle draw. Tint its
    # recoloured texture a soft grey, preserving its native semitransparency.
    ins(35, 29, 3, 0x5C); words.append(0)
    words.append((3 << 16) | (4 << 11) | (3 << 6))
    words.append((3 << 16) | (3 << 11) | (2 << 6))
    words.append((3 << 21) | (4 << 16) | (3 << 11) | 33)
    ins(13, 0, 4, 128); words.append((4 << 21) | (3 << 16) | (3 << 11) | 35)
    addr(2, 0x801C39B4)
    for offset in (4, 5, 6): ins(40, 2, 3, offset)
    ins(35, 29, 3, 0x5C); words.append(0)
    words.append((3 << 16) | (5 << 11) | (9 << 6)); ins(9, 5, 5, 0x700)
    ins(9, 29, 4, 0x40); move(6, 0); call(0x800D4368)
    addr(4, 0x801C39B4); addr(2, 0x801517C0); ins(35, 2, 5); ins(13, 0, 6, 12)
    ins(9, 5, 5, 0x70); addr(2, 0x801DB9D8); ins(35, 2, 7); words.append(0)
    call(0x800D4D90); addr(3, 0x801DB9D8); ins(43, 3, 2)
    for stop in stops:
        words[stop] |= len(words) - stop - 1
    ins(35, 29, 31, 0x68); ins(9, 29, 29, 0x70); words.extend([0x03E00008, 0])
    return struct.pack('<' + 'I' * len(words), *words)

def apply(path):
    """Reserve the rebuilt clip tail; preserve healing targets, power and native cleanup."""
    import json
    import struct
    from fs7 import config
    from fs7.disc import Disc
    from elaine_props import BASE, draw_callback

    disc = Disc.open(config.base_bin(1))
    try:
        blob = disc.read("MAGIC/MEIKYO.BIN")
    finally:
        disc.close()
    puff_at, callback, init, mesh_at, caster = 0x12E00, 0x13000, 0x13120, 0x13160, 0x139A0
    cigar = cigar_mesh()
    draw = draw_callback(0x28, mesh_at, bone=R.R_HAND, actor_ptr=BASE + caster,
                         primitive_ptr=0x801DB9D8, flags=0x20)
    # The master owns a monotonic clock; the buffer-reset callback only toggles
    # between two buffers. Call the original master once, then draw the smoke.
    puff = smoke_callback(BASE + caster)
    # MEIKYO init receives target mask in a0 and caster index in a1, verified
    # in party positions 0 and 1. Preserve the native call's arguments/return.
    init_code = struct.pack("<10I", 0x27BDFFE8, 0xAFBF0010, 0x3C01801C, 0xAC2539A0,
                            0x0C06C2A0, 0, 0x8FBF0010, 0x27BD0018, 0x03E00008, 0)
    assert puff_at + len(puff) <= callback and callback + len(draw) <= init
    assert init + len(init_code) <= mesh_at and mesh_at + len(cigar) <= caster
    assert caster + 4 <= 0x139B4
    data = json.loads(path.read_text())
    data["scratch"] = [{"at": hex(at), "hex": raw.hex(), "about": about} for at, raw, about in [
        (puff_at, puff, "Timed smoke after the original effect master"),
        (callback, draw, "Cigar after the original primitive-buffer reset"),
        (init, init_code, "Capture actual caster; preserve native init ABI"),
        (mesh_at, cigar, "Dark tobacco roll, gold band and orange ember"),
        (caster, bytes(4), "Caster index, independent of party order"),
    ]]
    changes = [(8, struct.pack("<I", 0x0C000000 | (((BASE + init) >> 2) & 0x3FFFFFF))),
               (0xA8C, struct.pack("<II", 0x3C04801C, 0x24843000)),
               (0xAC0, struct.pack("<II", 0x3C04801C, 0x24842E00))]
    # Compact the presentation: smoke starts at 38, healing at 72, master
    # ends at 82. The 40-step cloud callback ends before the master; no orphan.
    changes += [(at, struct.pack("<H", value)) for at, value in
                [(0x8E0, 38), (0x8F0, 72), (0x9DC, 72), (0xA40, 82)]]
    # The old turquoise rays are line particles, separate from the dome.
    # Skip their GPU submission, but retain their ten-step retirement.
    changes.append((0x2B4, struct.pack("<I", 0x10000017)))
    for at in (0x5BC, 0x65C):
        # Remove the water dome and energy lines. Keep both original delay
        # slots and return the unchanged primitive cursor; particles still run.
        changes.append((at, blob[at + 4:at + 8] + struct.pack("<I", 0x00E01021)))
    data["code"] = [{"at": hex(at), "old": blob[at:at + len(raw)].hex(), "new": raw.hex()}
                    for at, raw in changes]
    camera = []
    for name, offset, old, x, z in [
        ("STAGE1/CAMDAT0.LZS", 0, "f00000000cfe3cf6", 1250, -1650),
        ("STAGE1/CAMDAT1.LZS", 0, "f00000000cfec409", -1250, 1650),
        ("STAGE1/CAMDAT2.LZS", 1, "f00000000cfe3cf6", 1250, -1650),
    ]:
        camera += [dict(file=name, id=115, script=0, offset=offset, old=old,
                        new=(bytes.fromhex("f000") + struct.pack("<3h", x, -550, z)).hex()),
                   dict(file=name, id=115, script=0, offset=8 + offset, old="f5", new="ff")]
    camera += [dict(id=115, script=1, offset=4, old="0000", new=struct.pack("<h", -320).hex()),
               dict(id=115, script=1, offset=8, old="f5", new="ff")]
    data["camera"] = camera
    data.pop("intro", None)
    data["script"] = "e8 fc 2a e0 ea f4 19 f3 ec d8 0c de 02 d8 44 dc 02 2c e5 ee"
    data["about"] = "Cuban Rollers: present a real oversized cigar; one drag, three escalating coughs, then resume the sales pitch"
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
