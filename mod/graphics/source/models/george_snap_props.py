"""George's solid props: donation card and holiday furniture."""
import math
import struct
import cameo_kit as C
import snap_kit as K
from elaine_props import BASE, draw_callback


def donation_card():
    """Inlaid lettering, so no paper polygon can sort over the punchline.

    Merge background cells into rectangles to fit the native 2,076-byte mesh
    allocation. Both windings use the same vertices and colours: a thin paper
    surface, with no competing depth layers. Orient and offset it so the roll
    on George's arm cannot cover the lettering in the writing shot.
    """
    h=180
    rects=[(x0*3,-y1*3,x1*3,-y0*3)
           for x0,y0,x1,y1 in K.text_rects('$0',-K.text_width('$0',h)/2,-h/2,h)]
    xs=sorted({-660,660,*[x for r in rects for x in (r[0],r[2])]})
    ys=sorted({-450,450,*[y for r in rects for y in (r[1],r[3])]})
    cells=[]
    for y0,y1 in zip(ys,ys[1:]):
        runs=[]
        for x0,x1 in zip(xs,xs[1:]):
            x,y=(x0+x1)/2,(y0+y1)/2
            if not (-660<x<660 and -450<y<450):
                continue
            dark=any(a<=x<=c and b<=y<=d for a,b,c,d in rects)
            if runs and runs[-1][2]==x0 and runs[-1][4]==dark:
                runs[-1][2]=x1
            else:
                runs.append([x0,y0,x1,y1,dark])
        for r in runs:
            same=next((a for a in cells if a[0]==r[0] and a[2]==r[2] and a[3]==y0 and a[4]==r[4]),None)
            if same is not None:
                same[3]=y1
            else:
                cells.append(r)
    parts=[]
    for x0,y0,x1,y1,dark in cells:
        col=(22,45,20) if dark else (210,200,140)
        points=[(x0,y0,0),(x1,y0,0),(x1,y1,0),(x0,y1,0)]
        for vs in (points,points[::-1]):
            parts.append(C.facets(C.quad(*vs),col,lit=(0,0)))
    soup=C.Soup.join(parts).moved((-700,0,0)).turned(C.ry(250))
    soup.pos*=.55
    return soup


def holiday():
    parts=[]
    def quad(points,col):parts.append(C.facets(C.quad(*points),col))
    quad([(-220,0,-250),(220,0,-250),(220,0,220),(-220,0,220)],(223,207,157))
    quad([(-220,0,220),(220,0,220),(220,-470,390),(-220,-470,390)],(193,42,33))
    quad([(-65,-2,220),(65,-2,220),(65,-472,390),(-65,-472,390)],(229,222,197))
    for x in (-220,220):
        for a,b in [((-250,0),(250,250)),((220,0),(-250,250))]:
            quad([(x-13,a[1],a[0]),(x+13,a[1],a[0]),(x+13,b[1],b[0]),(x-13,b[1],b[0])],(150,155,157))
    # Oversized striped parasol: still reads in the wide satellite shot.
    quad([(530,250,0),(555,250,0),(555,-1100,0),(530,-1100,0)],(175,165,136))
    for i in range(6):
        a,b=i*math.pi/3,(i+1)*math.pi/3
        parts.append(C.facets([[(540,-1250,0),(540+650*math.cos(a),-1040,650*math.sin(a)),
                               (540+650*math.cos(b),-1040,650*math.sin(b))]],
                             (225,211,175) if i%2 else (180,35,28)))
    raw=bytes.fromhex(K.mesh_json(C.Soup.join(parts))['hex'])
    assert len(raw)<=0x394, len(raw)
    return raw


SUN_LINGER = 0x130CC              # T419: the linger stub, in the emptied cone's allocation
SUN_COUNTERS = 0x135A0            # its two counter words, after the deckchair and parasol
SUN_LINGER_N = 0                  # no extra calls: the effect ends with his clip (after it the model sat back down, seen)
SUN_FROM = 104                    # calls (15 a second, = clip frames) from the effect start: red as the beams end, then the leap (110)
SUNBURN = (255, 34, 0)            # the far colour he is tinted while it lingers (blend 0x800: half way to it)
SUN_SHOT = ((700, -700, -1900), (150, -520, 0))   # and the camera on him for the leap (FF7 holds its wide shot: he was a speck)


def changes(blob):
    from fs7 import battlemodel as bm
    hidden={}
    for at in (0x12f1c,0x13288):
        old=bm.Mesh.parse(blob,at)[0]
        raw=bm.Mesh([],[],old.pages).encode()
        hidden[at]={'hex':raw.hex(),'bytes':len(raw),'about':'One redundant beam cone removed to house holiday props'}
    # T419: the buffer reset runs through a linger stub, so the deckchair stays and George burns red through his leap
    code=draw_callback(SUN_LINGER,0x13300,bone=0,actor_ptr=BASE+0x12f70,
                       primitive_ptr=0x801e5640,flags=0x20)
    assert len(code)<0x120
    linger=linger_stub(0x21c0,SUN_LINGER,SUN_COUNTERS,SUN_LINGER_N,SUNBURN,SUN_SHOT,SUN_FROM,SUN_COUNTERS+4)
    assert SUN_LINGER+len(linger)<=0x13288
    # Called in place of count-targets at 0x223c. Its delay slot already saves
    # the actual party actor in s1, so this works for any party position.
    init=struct.pack('<11I',0x27bdffe8,0xafbf0010,
        (3<<26)|((0x800d54bc>>2)&0x3ffffff),0,
        0x3c01801c,0xac312f70,0x8fbf0010,0x27bd0018,0x03e00008,0,0)
    patches=[]
    for at,new in [(0x12f80,code),(0x130a0,init),(0x13300,holiday()),(SUN_LINGER,linger)]:
        patches.append({'at':hex(at),'old':bytes(len(new)).hex(),'new':new.hex(),
                        'about':'Deckchair and parasol in unused cone allocation'})
    for at,new in [(0x223c,struct.pack('<I',(3<<26)|(((BASE+0x130a0)>>2)&0x3ffffff))),
                   (0x2284,struct.pack('<II',0x3c04801c,0x24842f80))]:
        patches.append({'at':hex(at),'old':blob[at:at+len(new)].hex(),'new':new.hex(),
                        'about':'Preserve effect clock; draw holiday furniture after the primitive-buffer reset'})
    return hidden,patches


def sunshine(blob):
    """Satellite Beam's targeting wash is two full-screen TILE prims (0x62) drawn subtractively at 0x15568 and
    0x15578: subtracting (0, 128, 255) leaves only red. Subtract a little blue and green instead: warm sunlight."""
    out=[]
    for at in (0x1556c,0x1557c):
        old=blob[at:at+4]
        assert old==bytes.fromhex('0080ff62'),old.hex()
        out.append({'at':hex(at),'old':old.hex(),'new':'00184862',
                    'about':'Targeting wash: warm sunshine instead of the red screen'})
    return out


def sunbeam(blob):
    """Satellite Beam's gouraud beam (0x12448): its blues as sunshine, its geometry and greys kept."""
    from fs7 import battlemodel as bm
    old=bm.Mesh.parse(blob,0x12448)[0]
    warm={(0,0,255):(255,150,20),(0,128,255):(255,215,70)}
    from dataclasses import replace
    polys=[replace(q,rgb=tuple(warm.get(tuple(c),tuple(c)) for c in q.rgb)) for q in old.polys]
    raw=bm.Mesh(old.vertices,polys,old.pages).encode()
    assert len(raw)==len(old.encode())
    return {'hex':raw.hex(),'bytes':len(raw),'about':'The beam: sunshine yellow instead of blue'}


# -- rigid props drawn at George's bones during an effect (T369) -------------------------------------------------
#
# A small MIPS wrapper in place of one of the effect's per-frame threads: it calls the native thread first (its
# clock, hits and spawns stay FF7's), then draws each prop mesh at one of George's bones while the thread's step
# is in the prop's range. The caster is the executing action's actor (0x800F692C + 2, docs/FORMATS.md), so it works
# from any party slot. World-aligned: the prop does not turn with the bone. The calls are the ones TIFA's and
# S_BEAM's prop wrappers use (bone position 0x800D3994, RotMatrix 0x8003BF8C, CompMatrix 0x8003A63C, the mesh
# draw 0x800D29D4).

def bone_props(original, props, primitive_ptr, at):
    """Code at file offset `at` (overlay 0x801B0000 + at): call BASE+`original`, then for each
    (mesh_offset, bone, first_step, last_step, flags) draw that mesh at the caster's bone (bone 'target': at the
    action's first target's focus bone; bone -1: at the caster's floor point, which stays put while the clip's root
    moves) while the thread's step is in [first, last] (last below 0x7FFF)."""
    w=[]
    def emit(x): w.append(x & 0xffffffff)
    def ins(op,rs=0,rt=0,imm=0): emit((op<<26)|(rs<<21)|(rt<<16)|(imm&65535))
    def reg(fn,rs=0,rt=0,rd=0,shift=0): emit((rs<<21)|(rt<<16)|(rd<<11)|(shift<<6)|fn)
    def nop(): emit(0)
    def add(rt,rs,n): ins(9,rs,rt,n)
    def lui(rt,n): ins(15,0,rt,n)
    def ori(rt,rs,n): ins(13,rs,rt,n)
    def lw(rt,n,rs): ins(35,rs,rt,n)
    def lh(rt,n,rs): ins(33,rs,rt,n)
    def lbu(rt,n,rs): ins(36,rs,rt,n)
    def sw(rt,n,rs): ins(43,rs,rt,n)
    def sh(rt,n,rs): ins(41,rs,rt,n)
    def address(rt,n): lui(rt,(n>>16)&0xffff); ori(rt,rt,n&0xffff)
    def call(n): emit((3<<26)|((n>>2)&0x3ffffff)); nop()
    sp,ra=29,31
    add(sp,sp,-0x70); sw(ra,0x68,sp)
    call(BASE+original)
    for prop in props:
        mesh_at,bone,first,last,flags=prop[:5]
        turn=len(prop)>5 and prop[5]       # T422: turn the mesh with the caster's facing (draw record +0x166)
        # slti's immediate is signed: last+1 must stay under 0x8000 (0x7FFF made it -32768, so nothing ever drew)
        assert 0 <= first <= last < 0x7FFF, (first, last)
        # the step of the thread just run (it has already counted this frame)
        address(2,0x8015169c); lh(3,0,2); nop(); reg(0,rt=3,rd=3,shift=5)
        address(2,0x80162978); reg(33,rs=2,rt=3,rd=2); lh(3,2,2); nop()
        ins(10,3,2,first); skip1=len(w); ins(5,2,0,0); nop()            # step < first: skip
        ins(10,3,2,last+1); skip2=len(w); ins(4,2,0,0); nop()           # step > last: skip
        if bone == 'target':
            # the action's first target (lowest bit of its target mask, 0x800F6932) at its focus bone (the
            # attachment table's slot 0, 0x8015190F + 0xB9C k: the bone the camera and the hit point use)
            address(2,0x800f6932); ins(37,2,3,0); ori(4,0,0)                  # lhu v1; a0 = 0
            loop=len(w); ins(12,3,2,1); stop=len(w); ins(5,2,0,0); nop()      # andi v0,v1,1; bnez v0 -> found
            reg(2,rt=3,rd=3,shift=1); add(4,4,1); ins(5,3,0,(loop-len(w)-1)&0xffff); nop()   # srl; a0++; bnez v1
            w[stop]=(w[stop]&0xffff0000)|((len(w)-stop-1)&0xffff)
            ori(2,0,0xb9c); reg(24,rs=4,rt=2); nop(); nop(); reg(18,rd=3)
            address(2,0x8015190f); reg(33,rs=2,rt=3,rd=2); lbu(5,0,2); add(6,sp,0x40)
        elif bone == -1:
            # T430: the caster's floor point (the actor position, 0x80151A4C + 0xB9C k). Bone 0 is the clip's root,
            # height and all: Frogger's cabinet drawn there stood ~400 up (his hips) and bobbed with him, so the
            # knob his palm reaches for (placed from the floor point) was a cabinet-height above his hand
            address(2,0x800f692e); lbu(3,0,2); ori(2,0,0xb9c); reg(24,rs=3,rt=2); nop(); nop(); reg(18,rd=3)
            address(2,0x80151a4c); reg(33,rs=2,rt=3,rd=2)
            for k in range(3):
                lh(3,2*k,2); nop(); sh(3,0x40+2*k,sp)
        else:
            address(2,0x800f692e); lbu(4,0,2); ori(5,0,bone); add(6,sp,0x40)
        if bone != -1:
            call(0x800d3994)
        sh(0,0x10,sp); sh(0,0x12,sp); sh(0,0x14,sp)
        if turn:
            # the caster's facing: FF7 turns the attacker to its target (in a back or pincer attack that is +z),
            # and a world-aligned mesh made for the -z facing then sits back to front (T422: the toupee behind his head)
            address(2,0x800f692e); lbu(3,0,2); ori(2,0,0xb9c); reg(24,rs=3,rt=2); nop(); nop(); reg(18,rd=3)
            address(2,0x80151a46); reg(33,rs=2,rt=3,rd=2); lh(2,0,2); nop(); sh(2,0x12,sp)
        add(4,sp,0x10); add(5,sp,0x20); call(0x8003bf8c)
        for src,dst in [(0x40,0x34),(0x42,0x38),(0x44,0x3c)]:
            lh(2,src,sp); nop(); sw(2,dst,sp)
        address(4,0x800fa63c); add(5,sp,0x20); reg(33,rs=5,rd=6); call(0x8003a63c)
        add(4,sp,0x20); call(0x8003b48c)
        add(4,sp,0x20); call(0x8003b51c)
        address(4,0x1f800000); address(2,BASE+mesh_at); sw(2,0,4)
        ori(2,0,flags); sw(2,4,4); sh(0,8,4); sh(0,10,4); ori(2,0,32); sh(2,12,4); sh(0,14,4)
        address(2,0x801517c0); lw(5,0,2); ori(6,0,12); add(5,5,0x70)
        address(2,primitive_ptr); lw(7,0,2); nop(); call(0x800d29d4)
        address(3,primitive_ptr); sw(2,0,3)
        for s in (skip1,skip2):
            w[s]=(w[s]&0xffff0000)|((len(w)-s-1)&0xffff)
    lw(ra,0x68,sp); add(sp,sp,0x70); reg(8,rs=ra); nop()
    return struct.pack('<'+'I'*len(w),*w)


CAN_AT = (-650, 100)              # T419: the can's centre (x, z) from George's floor point: on his right, a walk away
SIDES = 8                         # the can and its lid: eight-sided (bytes)


def _dent(soup, at, radius, depth):
    """Push the surface in towards the can's axis round `at` (a dent in the metal)."""
    import numpy as np
    pos = soup.pos.reshape(-1, 3)
    d = np.linalg.norm(pos - np.asarray(at, float), axis=1)
    k = np.clip(1 - d / radius, 0, 1) ** 2
    axis = np.array([CAN_AT[0], 0.0, CAN_AT[1]])
    r = pos - axis
    r[:, 1] = 0
    n = r / np.linalg.norm(r, axis=1, keepdims=True).clip(1e-6)
    pos -= n * (depth * k)[:, None]
    soup.pos = pos.reshape(soup.pos.shape)
    return soup


def trash_can():
    """T419: a galvanised steel garbage can, the city kind (Mikola: it must read as a trash can: lid, ribs, dented
    metal): eight-sided, flared to a fat rolled rim, two raised ribs, two dents. Only the body (the garbage, the lid
    and the handles are `can_top`/`can_lid`). Mesh origin at the caster's bone 0, on the floor (y down),
    world-aligned; the can stands at CAN_AT."""
    cx, cz = CAN_AT
    steel, rib, rim = (122, 128, 125), (200, 204, 196), (215, 216, 210)
    ys = [0, -104, -116, -212, -224, -304, -312, -324]
    rs = [138, 154, 144, 158, 148, 152, 164, 160]
    cols = [steel, rib, steel, rib, steel, steel, rim, rim]
    body = C.tube([(cx, y, cz) for y in ys], rs, cols, sides=SIDES, caps=False, lit=(.6, .5))
    body = _dent(body, (cx - 60, -160, cz - 140), 100, 40)       # a big dent where someone kicked it
    return _dent(body, (cx + 120, -60, cz - 80), 70, 26)


def _octagon(r, y, col, at=(0.0, 0.0), lit=None, up=False):
    import math
    pts = [(at[0] + r * math.cos(math.tau * k / SIDES), y, at[1] + r * math.sin(math.tau * k / SIDES)) for k in range(SIDES)]
    tris = [(pts[0], pts[k], pts[k + 1]) for k in range(1, SIDES - 1)]
    return C.facets(tris, col, (at[0], y + (40 if up else -40), at[1]), lit)


def can_lid(on=True):
    """The can's lid: a shallow steel cone with a handle bar on top. `on`: on the can; else lying upside down on
    the floor beside it (George tossed it), rim up."""
    import math
    rim = [(168 * math.cos(math.tau * k / SIDES), 0.0, 168 * math.sin(math.tau * k / SIDES)) for k in range(SIDES)]
    top = (0.0, -46.0, 0.0)
    cone = C.facets([(rim[k], rim[(k + 1) % SIDES], top) for k in range(SIDES)], (200, 204, 198), (0, 200, 0), (.6, .5))
    handle = C.box((-55, -64, -12), (55, -48, 12), (110, 112, 108))
    s = C.Soup.join([cone, handle])
    if on:
        return s.moved((CAN_AT[0], -324, CAN_AT[1]))
    s = s.turned(C.rx(180))
    s.pos[..., 1] -= s.pos[..., 1].max()                         # rim up, its handle on the floor
    return s.moved((CAN_AT[0] - 340, 0, CAN_AT[1] - 120))


def can_top():
    """With the lid off: the garbage in the can (a dark octagon under the rim, a white bag, a banana skin), the
    handles, and the lid on the floor beside it."""
    cx, cz = CAN_AT
    return C.Soup.join([_octagon(150, -296, (45, 38, 28), (cx, cz), up=True),
                        C.box((cx - 70, -352, cz - 50), (cx + 40, -296, cz + 60), (232, 230, 220)),
                        C.box((cx + 30, -318, cz - 95), (cx + 110, -296, cz - 55), (250, 214, 40)),
                        can_lid(False)])


def hand_eclair():
    """The eclair in George's left hand: a long golden choux finger, a thick chocolate stripe on top, cream at the
    bitten end; about 300 long, laid diagonally so no camera sees it end-on (T419: four-sided, half the bytes)."""
    pastry,choc,cream=(220,165,80),(60,30,12),(250,242,220)
    body=C.tube([(-150,0,0),(-110,0,0),(110,0,0),(150,0,0)],[14,34,34,24],[pastry,pastry,pastry,cream],sides=4,caps=False)
    top=C.facets(C.quad((-118,-38,-14),(118,-38,-14),(118,-38,14),(-118,-38,14)),choc,(0,200,0))
    return C.Soup.join([body,top]).turned(C.ry(40)).moved((40,-10,30))


def gift_box():
    """The Human Fund's enormous gift box: red, a gold ribbon cross and a bow. Mesh origin at George's chest bone,
    world-aligned: the box sits under his left arm (world -x, seen in the engine), clear of the gun arm the card leaves from."""
    red,gold=(200,30,35),(250,205,60)
    c=(-260,-40,-60); h=160
    x,y,z=c
    parts=[C.box((x-h,y-h,z-h),(x+h,y+h,z+h),red),
           C.box((x-h-6,y-h-6,z-35),(x+h+6,y+h+6,z+35),gold),
           C.box((x-35,y-h-6,z-h-6),(x+35,y+h+6,z+h+6),gold),
           C.box((x-90,y-h-60,z-25),(x-10,y-h,z+25),gold),
           C.box((x+10,y-h-60,z-25),(x+90,y-h,z+25),gold)]
    return C.Soup.join(parts)


# -- It's Not You (2-2, H_BLOW): the foe leaves after the talk, on foot (T389) -------------------------------------
#
# Hammerblow's hit thread (0x801B0BAC) runs on the effect's clock: at its step 15 it spawns two purple ring/streak
# threads (0x640, 0x3C0), then, only if the removal landed (bit `target` of the u16 mask 0x80161DE8; else it queues
# the hurt event: "Miss"), the launch thread 0x801B078C (the foe thrown up, spun, shrunk to nothing in 20 steps), and
# sets the target's +0x1909 flag 0x10 (without it the engine's own kill fade plays). The talk needs the foe there
# for about two more seconds, so the launch moves LAUNCH steps later; the flag is still set at step 15 (the engine
# would fade the foe otherwise), by a small routine living in the 0x3C0 thread's body, which is no longer spawned.

def breakup(blob, launch):
    """(at, new) code patches for H_BLOW: the launch at hit step `launch`, the flag at step 15, no purple rings."""
    w = []

    def emit(x): w.append(x & 0xffffffff)
    def i(op, rs, rt, imm): emit((op << 26) | (rs << 21) | (rt << 16) | (imm & 0xffff))
    def r(fn, rs=0, rt=0, rd=0, sa=0): emit((rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | fn)
    s2, s3, t0, t1, t2, t3, t4, t5, at, ra, zero, v0 = 18, 19, 8, 9, 10, 11, 12, 13, 1, 31, 0, 2
    lh, lw, lbu, sb, ori, lui, andi, addu = 33, 35, 36, 40, 13, 15, 12, 0x21
    i(lh, s2, s3, 2)                                 # s3 = the hit thread's step (what 0xC1C loaded)
    i(ori, zero, t0, 15)
    skip1 = len(w); i(5, s3, t0, 0); emit(0)         # bne s3, t0, done
    i(lui, zero, t1, 0x8016); i(lh, t1, t1, 0x1de8)  # the removal mask
    i(lui, zero, t2, 0x801e); i(lw, t2, t2, 0x34bc)  # the target
    emit(0)
    r(7, rs=t2, rt=t1, rd=t1)                        # srav t1, t1, t2
    i(andi, t1, t1, 1)
    skip2 = len(w); i(4, t1, zero, 0); emit(0)       # beqz t1, done (a miss: leave the foe alone)
    i(ori, zero, t4, 0xb9c)
    r(0x18, rs=t2, rt=t4)                            # mult t2, 0xB9C
    r(0x12, rd=t3)                                   # mflo t3
    i(lui, zero, t4, 0x8015); r(addu, rs=t4, rt=t3, rd=t4)
    i(lbu, t4, t5, 0x1909); emit(0)
    i(lui, zero, at, 0x801e); i(sb, at, t5, 0x350c)  # the original, for the launch thread to restore
    i(ori, t5, t5, 0x10); i(sb, t4, t5, 0x1909)      # the flag at the old time
    done = len(w)
    r(8, rs=ra)                                      # jr ra
    i(ori, zero, v0, launch)                         # delay slot: v0 = the launch step, for 0xC24's compare
    for s in (skip1, skip2):
        w[s] = (w[s] & 0xffff0000) | ((done - s - 1) & 0xffff)
    code = struct.pack('<' + 'I' * len(w), *w)
    assert len(code) <= 0x640 - 0x3c0
    jal = lambda a: struct.pack('<I', (3 << 26) | ((a >> 2) & 0x3ffffff))   # noqa: E731
    return [(0x3c0, code, 'the flag at step 15 and the launch step (in the unused ring thread 0x3C0)'),
            (0xc1c, jal(BASE + 0x3c0) + bytes(4), 'each step: the routine above loads the step (and sets the flag)'),
            (0x1090, bytes(4), "the launch keeps the routine's saved original flag byte"),
            (0x10d0, struct.pack('<I', 0x34020000 | (launch + 45)), 'the hit thread ends 45 steps after the launch, as before'),
            (0xd38, bytes(4), 'no purple ring thread (0x640)'),
            (0xd58, bytes(4), 'no purple streak thread (0x3C0)'),
            (0xd68, bytes(4), "(its slot is not cleared either)")]


def teacup():
    """Do the Opposite's cup of tea: a white cup with a gold rim on a saucer, tea in it; big enough to read in the
    wide shots. Mesh origin at George's left wrist (bone 8), world-aligned: it sits above the palm."""
    white, rim, tea = (240, 240, 235), (220, 180, 60), (120, 70, 30)
    parts = [C.tube([(0, -40, 0), (0, -45, 0)], [130, 130], white, sides=8),                 # the saucer
             C.tube([(0, -45, 0), (0, -150, 0)], [60, 85], white, sides=8, caps=False),      # the cup
             C.tube([(0, -150, 0), (0, -158, 0)], [88, 88], rim, sides=8, caps=False),       # its gold rim
             C.tube([(0, -140, 0), (0, -142, 0)], [80, 80], tea, sides=8),                   # the tea
             C.box((85, -130, -12), (125, -70, 12), white)]                                 # the handle
    return C.Soup.join(parts).moved((40, -20, 0))


# -- T419: props from a table, and camera shots on the effect's step ----------------------------------------------
#
# bone_props repeats ~300 bytes of code per prop; Trash Eclair's restage needs four props and its own camera shots in
# GRENADE's spare bytes, so this wrapper loops over a table instead (12 bytes a prop) and, before the props, can hold
# the battle camera on shots of its own: while the thread's step is in a shot's range, the eye and the focus are the
# caster's actor position (0x80151A4C + 0xB9C k, the floor point; world axes) plus the shot's offsets, written to
# the camera's current position (T415's CAM_EYE / CAM_FOCUS, the three 14-byte copies). The camera script must be in
# a wait meanwhile (it writes only on a move); its next move starts from its own last position, so the last shot
# should be the script's own framing.

CAM_EYE = ((0x80151844, 0xE),)    # T415's three 14-byte copies only: writing its interpreter slots (0x800F7F06 /
CAM_FOCUS = ((0x801518A4, 0xE),)  # 0x800F7EDE + 0x50 k) too sent camera 0x48's next move to the focus (seen)
ACTOR_POS = 0x80151A4C
CASTER = 0x800F692E               # the executing action's actor (u8)


def prop_table(props) -> bytes:
    """(mesh file offset, bone, first step, last step, flags) per prop -> the table `table_props` reads (bone -1: the
    caster's floor point, which stays put while the clip's root walks)."""
    out = b""
    for mesh_at, bone, first, last, flags in props:
        assert 0 <= first <= last < 0x7FFF, (first, last)
        out += struct.pack("<IhhhH", BASE + mesh_at, first, last, bone, flags)
    return out + bytes(12)


def shot_table(shots) -> bytes:
    """(first step, last step, (eye dx, dy, dz), (focus dx, dy, dz)) per shot -> the table `table_props` reads."""
    out = b""
    for first, last, eye, focus in shots:
        assert 0 <= first <= last < 0x7FFF
        out += struct.pack("<hh3h3h", first, last, *eye, *focus)
    return out + struct.pack("<hh", -1, -1) + bytes(12)


FACING = 0x80151A46               # the caster's facing (draw record +0x166, + 0xB9C k): FF7 turns an attacker to its target


def table_props(original, primitive_ptr, at, table_at, shots_at=None, turn=False) -> bytes:
    """Code at file offset `at`: call BASE+`original`, then (with `shots_at`) put the camera on the shot whose step
    range holds the thread's step, then draw every prop of the table at `table_at` (prop_table) whose range holds
    it, at the caster's bone (world-aligned, as bone_props). `turn` (T432): the props and the shots' offsets turn
    with the caster's facing, so a set laid out for the -z facing (FF7's 0) follows him when FF7 turns him round to a
    target behind the party (a back attack, a pincer: facing 0x800)."""
    from fs7.battlecode import assemble, hi_lo

    def la(r, a):
        hi, lo = hi_lo(a)
        return [("lui", r, hi), ("addiu", r, r, lo)]

    a = [("addiu", "sp", "sp", -0x78), ("sw", "ra", (0x68, "sp")), ("sw", "s0", (0x6C, "sp")),
         ("sw", "s1", (0x70, "sp")), ("jal", BASE + original), ("nop",)]
    # sp+0x74: the facing the props turn by (0: world-aligned); sp+0x48: its rotation matrix (for the shots)
    a += [("sh", "zero", (0x74, "sp"))]
    if turn:
        a += la("v0", CASTER) + [("lbu", "t0", (0, "v0")), ("addiu", "t1", "zero", 0xB9C), ("mult", "t0", "t1"),
                                 ("mflo", "t0")] + la("t1", FACING)
        a += [("addu", "t0", "t0", "t1"), ("lh", "t2", (0, "t0")), ("sh", "zero", (0x10, "sp")), ("sh", "t2", (0x74, "sp")),
              ("sh", "t2", (0x12, "sp")), ("sh", "zero", (0x14, "sp")), ("addiu", "a0", "sp", 0x10),
              ("jal", 0x8003BF8C), ("addiu", "a1", "sp", 0x48)]
    a += la("v0", 0x8015169C) + [("lh", "v1", (0, "v0")), ("nop",), ("sll", "v1", "v1", 5)]
    a += la("v0", 0x80162978) + [("addu", "v0", "v0", "v1"), ("lh", "s1", (2, "v0"))]        # s1 = the step
    if shots_at is not None:
        a += la("s0", BASE + shots_at)
        a += ["shot", ("lh", "t0", (0, "s0")), ("lh", "t1", (2, "s0")), ("bltz", "t0", "props"), ("nop",),
              ("slt", "t2", "s1", "t0"), ("bne", "t2", "zero", "shot_next"), ("slt", "t2", "t1", "s1"),
              ("bne", "t2", "zero", "shot_next"), ("nop",)]
        a += la("v0", CASTER) + [("lbu", "t0", (0, "v0")), ("addiu", "t1", "zero", 0xB9C), ("mult", "t0", "t1"),
                                 ("mflo", "t0")] + la("t1", ACTOR_POS) + [("addu", "t0", "t0", "t1")]
        a += [("lh", "t2", (0, "t0")), ("lh", "t3", (2, "t0")), ("lh", "t4", (4, "t0"))]       # the caster's floor point
        for places, off in ((CAM_EYE, 4), (CAM_FOCUS, 10)):
            a += [("lh", "t5", (off, "s0")), ("lh", "t6", (off + 2, "s0")), ("lh", "t7", (off + 4, "s0")), ("nop",)]
            if turn:     # (x, z) by the facing's matrix: x' = m00 x + m02 z, z' = m20 x + m22 z (4096 = 1)
                a += [("lh", "t8", (0x48, "sp")), ("lh", "t9", (0x4C, "sp")), ("nop",),
                      ("mult", "t8", "t5"), ("mflo", "a2"), ("nop",), ("nop",),
                      ("mult", "t9", "t7"), ("mflo", "a3"), ("lh", "t8", (0x54, "sp")), ("lh", "t9", (0x58, "sp")),
                      ("addu", "a2", "a2", "a3"),
                      ("mult", "t8", "t5"), ("mflo", "a3"), ("nop",), ("nop",),
                      ("mult", "t9", "t7"), ("mflo", "t7"), ("sra", "t5", "a2", 12), ("nop",),
                      ("addu", "t7", "t7", "a3"), ("sra", "t7", "t7", 12)]
            a += [("addu", "t5", "t5", "t2"), ("addu", "t6", "t6", "t3"), ("addu", "t7", "t7", "t4")]
            for base, stride in places:
                a += la("t8", base)
                for k in range(3):
                    a += [("sh", "t5", (k * stride, "t8")), ("sh", "t6", (k * stride + 2, "t8")),
                          ("sh", "t7", (k * stride + 4, "t8"))]
        a += [("beq", "zero", "zero", "props"), ("nop",),
              "shot_next", ("beq", "zero", "zero", "shot"), ("addiu", "s0", "s0", 16)]
    a += ["props"] + la("s0", BASE + table_at)
    a += ["prop", ("lw", "t0", (0, "s0")), ("lh", "t1", (4, "s0")), ("beq", "t0", "zero", "done"), ("lh", "t2", (6, "s0")),
          ("slt", "t3", "s1", "t1"), ("bne", "t3", "zero", "next"), ("slt", "t3", "t2", "s1"), ("bne", "t3", "zero", "next"),
          ("nop",)]
    # bone -1: the caster's actor position (the floor point the battle keeps; bone 0 follows the clip's root, height
    # and all: a can drawn there floated at his hips and walked with him, seen in the engine)
    a += la("v0", CASTER) + [("lbu", "a0", (0, "v0")), ("lh", "a1", (8, "s0")), ("nop",), ("bgez", "a1", "bone"), ("nop",),
                             ("addiu", "t1", "zero", 0xB9C), ("mult", "a0", "t1"), ("mflo", "t0")]
    a += la("t1", ACTOR_POS) + [("addu", "t0", "t0", "t1"), ("lh", "t1", (0, "t0")), ("lh", "t2", (2, "t0")),
                                ("lh", "t3", (4, "t0")), ("sh", "t1", (0x40, "sp")), ("sh", "t2", (0x42, "sp")),
                                ("beq", "zero", "zero", "placed"), ("sh", "t3", (0x44, "sp")),
                                "bone", ("jal", 0x800D3994), ("addiu", "a2", "sp", 0x40), "placed"]
    a += [("lh", "v0", (0x74, "sp")), ("sh", "zero", (0x10, "sp")), ("sh", "v0", (0x12, "sp")), ("sh", "zero", (0x14, "sp")),
          ("addiu", "a0", "sp", 0x10), ("jal", 0x8003BF8C), ("addiu", "a1", "sp", 0x20)]
    for src, dst in ((0x40, 0x34), (0x42, 0x38), (0x44, 0x3C)):
        a += [("lh", "v0", (src, "sp")), ("nop",), ("sw", "v0", (dst, "sp"))]
    a += la("a0", 0x800FA63C) + [("addiu", "a1", "sp", 0x20), ("jal", 0x8003A63C), ("addu", "a2", "a1", "zero"),
                                ("jal", 0x8003B48C), ("addiu", "a0", "sp", 0x20),
                                ("jal", 0x8003B51C), ("addiu", "a0", "sp", 0x20)]
    a += la("a0", 0x1F800000) + [("lw", "v0", (0, "s0")), ("lhu", "v1", (10, "s0")), ("sw", "v0", (0, "a0")),
                                 ("sw", "v1", (4, "a0")), ("sh", "zero", (8, "a0")), ("sh", "zero", (10, "a0")),
                                 ("addiu", "v0", "zero", 32), ("sh", "v0", (12, "a0")), ("sh", "zero", (14, "a0"))]
    a += la("v0", 0x801517C0) + [("lw", "a1", (0, "v0")), ("addiu", "a2", "zero", 12), ("addiu", "a1", "a1", 0x70)]
    a += la("v0", primitive_ptr) + [("lw", "a3", (0, "v0")), ("jal", 0x800D29D4), ("nop",)]
    a += la("v1", primitive_ptr) + [("sw", "v0", (0, "v1"))]
    a += ["next", ("beq", "zero", "zero", "prop"), ("addiu", "s0", "s0", 12)]
    a += ["done", ("lw", "ra", (0x68, "sp")), ("lw", "s0", (0x6C, "sp")), ("lw", "s1", (0x70, "sp")),
          ("jr", "ra"), ("addiu", "sp", "sp", 0x78)]
    return assemble(a, BASE + at)


# -- T419: an effect that outlives its own end (the cabinet through the hug, the sunburn through the leap) -----------
#
# The primitive-buffer reset thread FF7's effects spawn first ends itself once it is the last thread left
# (0x80162080 < 2), which ends the effect; a body clip that runs on after it (Frogger's hug, Summer of George's leap)
# then plays with the effect's props gone. This stub runs that thread and, when it has just ended itself, revives it
# (its state word back to what it was) for `n` more calls, so the props drawn after it stay; the battle waits for it.
# `tint` (r, g, b): while it lingers the caster is tinted that colour through the battle's own condition tint (the
# draw record's far colour, 0x8015190C + 0xB9C k, blend 0x801518F8 = 0x800 and flag 0x08 at 0x80151909; BATTLE.X
# 0x800C17A0 sets the same for Poison or Berserk), cleared when it finally ends. The counter is a word in the file
# (zero every cast: the effect file is loaded afresh).

def linger_stub(original, at, counter_at, n, tint=None, shot=None, from_call=None, calls_at=None) -> bytes:
    """(`shot` = (eye, focus) offsets from the caster's floor point: the camera held there while the tint is on, as
    table_props' shots. `from_call` (with `calls_at`, a word counting the thread's calls): the tint and the shot start
    that many calls after the effect's start, while it still runs, not only once it lingers.)"""
    from fs7.battlecode import assemble, hi_lo

    def la(r, a):
        hi, lo = hi_lo(a)
        return [("lui", r, hi), ("addiu", r, r, lo)]

    a = [("addiu", "sp", "sp", -32), ("sw", "ra", (16, "sp")), ("sw", "s0", (20, "sp")), ("sw", "s1", (24, "sp"))]
    a += la("v0", 0x8015169C) + [("lh", "v1", (0, "v0")), ("nop",), ("sll", "v1", "v1", 5)]
    a += la("s0", 0x80162978) + [("addu", "s0", "s0", "v1"), ("lh", "s1", (0, "s0")),
                                 ("jal", BASE + original), ("nop",)]
    a += la("t0", CASTER) + [("lbu", "t0", (0, "t0")), ("addiu", "t1", "zero", 0xB9C), ("mult", "t0", "t1"),
                             ("mflo", "t5")]                                   # t5 = the caster's record offset
    a += [("lh", "t0", (0, "s0")), ("addiu", "t1", "zero", -1), ("beq", "t0", "t1", "ended"), ("nop",)]
    if from_call is None:
        a += [("beq", "zero", "zero", "done"), ("nop",)]
    else:
        a += la("t2", BASE + calls_at) + [("lw", "t3", (0, "t2")), ("nop",), ("addiu", "t3", "t3", 1),
                                          ("sw", "t3", (0, "t2")), ("slti", "t4", "t3", from_call),
                                          ("bne", "t4", "zero", "done"), ("nop",), ("beq", "zero", "zero", "on"), ("nop",)]
    a += ["ended"] + la("t2", BASE + counter_at) + [("lw", "t3", (0, "t2")), ("nop",), ("slti", "t4", "t3", n),
                                                    ("beq", "t4", "zero", "over"), ("addiu", "t3", "t3", 1),
                                                    ("sw", "t3", (0, "t2")), ("sh", "s1", (0, "s0")), "on"]
    if tint:
        a += la("t6", 0x80151909) + [("addu", "t6", "t6", "t5"), ("lbu", "t7", (0, "t6")), ("nop",),
                                     ("ori", "t7", "t7", 8), ("sb", "t7", (0, "t6"))]
        for i, c in enumerate(tint):
            a += [("sb", "zero", (3 + i, "t6"))] if c == 0 else [("addiu", "t7", "zero", c), ("sb", "t7", (3 + i, "t6"))]
        a += la("t6", 0x801518F8) + [("addu", "t6", "t6", "t5"), ("addiu", "t7", "zero", 0x800), ("sh", "t7", (0, "t6"))]
    if shot:
        a += la("t1", ACTOR_POS) + [("addu", "t0", "t5", "t1"), ("lh", "t2", (0, "t0")),
                                    ("lh", "t3", (2, "t0")), ("lh", "t4", (4, "t0")), ("nop",)]
        for i, (places, (dx, dy, dz)) in enumerate(((CAM_EYE, shot[0]), (CAM_FOCUS, shot[1]))):
            (base, stride), = places
            a += [("addiu", "t6", "t2", dx), ("addiu", "t7", "t3", dy), ("addiu", "t9", "t4", dz),
                  ("addiu", "t1", "zero", 3)] + la("t8", base)
            a += [f"cam{i}", ("sh", "t6", (0, "t8")), ("sh", "t7", (2, "t8")), ("sh", "t9", (4, "t8")),
                  ("addiu", "t1", "t1", -1), ("bne", "t1", "zero", f"cam{i}"), ("addiu", "t8", "t8", stride)]
    a += [("beq", "zero", "zero", "done"), ("nop",), "over"]
    if tint:
        a += la("t6", 0x80151909) + [("addu", "t6", "t6", "t5"), ("lbu", "t7", (0, "t6")), ("nop",),
                                     ("andi", "t7", "t7", 0xF7), ("sb", "t7", (0, "t6"))]
        a += la("t6", 0x801518F8) + [("addu", "t6", "t6", "t5"), ("sh", "zero", (0, "t6"))]
    a += ["done", ("lw", "ra", (16, "sp")), ("lw", "s0", (20, "sp")), ("lw", "s1", (24, "sp")),
          ("jr", "ra"), ("addiu", "sp", "sp", 32)]
    return assemble(a, BASE + at)


# -- T445: props on a path (the toupee's flight, Frogger's hopping frogs) ---------------------------------------------
#
# The effect's primitive-buffer reset thread lives from the effect's start to its end (it ends itself when it is the
# last thread), so a wrapper round it, counting its own calls in a word of the file (zero every cast), can draw a prop
# on its own clock for the whole effect, after the master has ended. A position on the path is lerp(A, B, t / n) plus
# a parabolic lift, A and B live points (the caster's bone or floor point, the target's focus bone), so the flight
# follows whoever is where in any formation; the camera shots it holds are built from the caster's and the target's
# floor points (their midpoint, the line between them and its perpendicular), so they follow a back attack or a pincer
# too. The camera script must be waiting meanwhile (CAM_EYE / CAM_FOCUS, as table_props).

TARGETS = 0x800F6932              # the executing action's target mask (u16: bit k = actor k)
ATTACH = 0x8015190F               # actor k's attachment table (+ 0xB9C k): slot 0 is its focus bone
BONE_POS = 0x800D3994             # (actor, bone, out s16[3]): a bone's world position


def _la(r, a):
    from fs7.battlecode import hi_lo
    if isinstance(a, str):                  # a placeholder _with_table fills in
        return [("lui", r, a), ("addiu", r, r, a)]
    hi, lo = hi_lo(a)
    return [("lui", r, hi), ("addiu", r, r, lo)]


def _record(dst, actor, base):
    """dst = base + actor * 0xB9C (actor: a register)."""
    return [("addiu", "at", "zero", 0xB9C), ("mult", actor, "at"), ("mflo", dst), ("nop",), ("nop",)] + _la("at", base) + \
        [("addu", dst, dst, "at")]


_LABELS = iter(range(1 << 30))


def _first_target(dst, n=0):
    """dst = the actor index of the action's target number n (its n-th set bit, counting from 0, wrapping round the
    targets there are; n a register or a constant): the frogs cycle through the targets. Uses t0-t3."""
    u = next(_LABELS)
    count, cl, mod, find, nxt, done = (f"tg{w}{u}" for w in ("count", "cl", "mod", "find", "next", "done"))
    a = _la("t0", TARGETS) + [("lhu", "t1", (0, "t0")), ("addiu", dst, "zero", 0), ("addiu", "t2", "zero", 0)]
    a += [("bne", "t1", "zero", count), ("nop",), ("beq", "zero", "zero", done), ("addiu", dst, "zero", 4)]
    a += [count, ("addu", "t3", "t1", "zero"), cl, ("andi", "t0", "t3", 1), ("addu", "t2", "t2", "t0"),
          ("srl", "t3", "t3", 1), ("bne", "t3", "zero", cl), ("nop",)]                     # t2 = how many targets
    if isinstance(n, str):
        a += [("addu", "t3", n, "zero"), mod, ("slt", "t0", "t3", "t2"), ("bne", "t0", "zero", find),
              ("nop",), ("beq", "zero", "zero", mod), ("subu", "t3", "t3", "t2")]          # t3 = n mod t2
    else:
        a += [("addiu", "t3", "zero", n)]
    a += [find, ("andi", "t0", "t1", 1), ("beq", "t0", "zero", nxt), ("nop",),
          ("beq", "t3", "zero", done), ("nop",), ("addiu", "t3", "t3", -1),
          nxt, ("srl", "t1", "t1", 1), ("bne", "t1", "zero", find), ("addiu", dst, dst, 1), done]
    return a


def _draw(mesh_reg, flags, primitive_ptr, scale_reg=None):
    """Draw the mesh whose address is in `mesh_reg` (an s register) at sp+0x40 (s16 x, y, z, world), turned by
    sp+0x10 (s16 rx, ry, rz, 1/4096 turns), scaled by `scale_reg` / 4096 (an s register; None: 1)."""
    a = [("addiu", "a0", "sp", 0x10), ("jal", 0x8003BF8C), ("addiu", "a1", "sp", 0x20)]
    if scale_reg:
        loop = f"scale{next(_LABELS)}"
        a += [("addiu", "t0", "sp", 0x20), ("addiu", "t1", "sp", 0x32), loop, ("lh", "t2", (0, "t0")), ("nop",),
              ("mult", "t2", scale_reg), ("mflo", "t2"), ("addiu", "t0", "t0", 2), ("sra", "t2", "t2", 12),
              ("bne", "t0", "t1", loop), ("sh", "t2", (-2, "t0"))]
    for src, dst in ((0x40, 0x34), (0x42, 0x38), (0x44, 0x3C)):
        a += [("lh", "v0", (src, "sp")), ("nop",), ("sw", "v0", (dst, "sp"))]
    a += _la("a0", 0x800FA63C) + [("addiu", "a1", "sp", 0x20), ("jal", 0x8003A63C), ("addu", "a2", "a1", "zero"),
                                 ("jal", 0x8003B48C), ("addiu", "a0", "sp", 0x20),
                                 ("jal", 0x8003B51C), ("addiu", "a0", "sp", 0x20)]
    a += _la("a0", 0x1F800000) + [("sw", mesh_reg, (0, "a0")), ("addiu", "v1", "zero", flags), ("sw", "v1", (4, "a0")),
                                  ("sh", "zero", (8, "a0")), ("sh", "zero", (10, "a0")), ("addiu", "v0", "zero", 32),
                                  ("sh", "v0", (12, "a0")), ("sh", "zero", (14, "a0"))]
    a += _la("v0", 0x801517C0) + [("lw", "a1", (0, "v0")), ("addiu", "a2", "zero", 12), ("addiu", "a1", "a1", 0x70)]
    a += _la("v0", primitive_ptr) + [("lw", "a3", (0, "v0")), ("jal", 0x800D29D4), ("nop",)]
    a += _la("v1", primitive_ptr) + [("sw", "v0", (0, "v1"))]
    return a


def _lerp_arc(t_reg, k, lift4, a_off, b_off, out_off, lift_reg=None):
    """sp+out = lerp(sp+a, sp+b, u) with u = t * k (Q12), y lifted by 4 u (1 - u) * lift4 / 4 (y down: up is -;
    `lift_reg`: a register holding lift4 instead). Uses t0-t4, a0, a1; t4 is u after it."""
    u = next(_LABELS)
    loop = f"lerp{u}"
    lift = [("addu", "t3", lift_reg, "zero")] if lift_reg else [("addiu", "t3", "zero", lift4)]
    a = [("addiu", "t4", "zero", k), ("mult", t_reg, "t4"), ("mflo", "t4"), ("nop",), ("nop",),        # t4 = u (Q12)
         ("addiu", "t2", "zero", 4096), ("subu", "t2", "t2", "t4"), ("mult", "t2", "t4"), ("mflo", "t2")] + lift + [
         ("sra", "t2", "t2", 12), ("mult", "t2", "t3"), ("mflo", "a1"), ("nop",), ("nop",),
         ("sra", "a1", "a1", 12), ("subu", "a1", "zero", "a1"),                                     # a1 = -lift now
         ("addiu", "a0", "sp", 0), ("addiu", "t3", "zero", 3)]
    a += [loop, ("lh", "t0", (a_off, "a0")), ("lh", "t1", (b_off, "a0")), ("nop",), ("subu", "t1", "t1", "t0"),
          ("mult", "t1", "t4"), ("mflo", "t1"), ("addiu", "t3", "t3", -1), ("nop",), ("sra", "t1", "t1", 12),
          ("addu", "t0", "t0", "t1"), ("addiu", "t2", "zero", 1), ("bne", "t3", "t2", f"{loop}y"), ("nop",),   # y: the 2nd
          ("addu", "t0", "t0", "a1"), f"{loop}y", ("sh", "t0", (out_off, "a0")),
          ("bne", "t3", "zero", loop), ("addiu", "a0", "a0", 2)]
    return a


def shot_rows(shots) -> bytes:
    """[(first c, last c, eye, focus[, size[, track]])] -> the table _shots reads (20 bytes a shot; a negative first
    ends it). size: 0 any target, 1 only a small one, 2 only a big one (its focus bone higher than the routine's `big`).
    track (T446): 1 = the points are offsets from the prop's own position (sp+0x40: the camera pans with it), not from
    the caster's floor point."""
    out = b""
    for first, last, eye, focus, *more in shots:
        size, track = (list(more) + [0, 0])[:2]
        out += struct.pack("<hhhh3h3h", first, last, size, track, *eye, *focus)
    return out + struct.pack("<hh", -1, -1)


def _shots(count, caster_rec, target_rec, table, size=None):
    """While the count (a register) is in a shot's range [first, last] of the table at `table` (an address; shot_rows),
    the camera is on that shot, built from the caster's and the target's floor points (registers: their actor records,
    0x80151A4C + 0xB9C k): with d = target - caster (x, z) and p = d turned a quarter (-dz, dx), each point = caster +
    d fd + p fp + (0, y, 0) for its (fd, fp in 1/4096, y). Uses t0-t9, a0-a3, v0, v1."""
    u = next(_LABELS)
    loop, nxt, pt, cp, end = (f"sh{w}{u}" for w in ("loop", "next", "pt", "cp", "end"))
    a = _la("a0", table) + [loop, ("lh", "t0", (0, "a0")), ("lh", "t1", (2, "a0")), ("nop",), ("bltz", "t0", end),
                            ("slt", "t2", count, "t0"), ("bne", "t2", "zero", nxt), ("slt", "t2", "t1", count),
                            ("bne", "t2", "zero", nxt), ("nop",)]
    if size:     # the row's size class (0 any) must be the target's (a register: 1 small, 2 big)
        a += [("lh", "t0", (4, "a0")), ("nop",), ("beq", "t0", "zero", f"sz{u}"), ("nop",), ("bne", "t0", size, nxt), ("nop",), f"sz{u}"]
    a += [("lh", "t0", (0, caster_rec)), ("lh", "t1", (4, caster_rec)), ("lh", "t2", (0, target_rec)), ("lh", "t3", (4, target_rec)),
          ("lh", "t9", (2, caster_rec)), ("subu", "t2", "t2", "t0"), ("subu", "t3", "t3", "t1")]       # t2, t3 = dx, dz
    # a tracking row: from the prop's position (sp+0x40), the camera pans with it (d and p still caster -> target)
    a += [("lh", "t4", (6, "a0")), ("nop",), ("beq", "t4", "zero", f"base{u}"), ("nop",),
          ("lh", "t0", (0x40, "sp")), ("lh", "t1", (0x44, "sp")), ("lh", "t9", (0x42, "sp")), f"base{u}"]
    a += _la("a3", CAM_EYE[0][0]) + [("addiu", "a2", "a0", 8), ("addiu", "v1", "zero", 2)]
    a += [pt, ("lh", "t4", (0, "a2")), ("lh", "t5", (2, "a2")), ("lh", "v0", (4, "a2")),
          ("mult", "t2", "t4"), ("mflo", "t6"), ("nop",), ("nop",), ("mult", "t3", "t5"), ("mflo", "t7"), ("nop",), ("nop",),
          ("subu", "t6", "t6", "t7"), ("sra", "t6", "t6", 12), ("addu", "t6", "t6", "t0"),            # x
          ("mult", "t3", "t4"), ("mflo", "t7"), ("nop",), ("nop",), ("mult", "t2", "t5"), ("mflo", "t8"), ("nop",), ("nop",),
          ("addu", "t7", "t7", "t8"), ("sra", "t7", "t7", 12), ("addu", "t7", "t7", "t1"),            # z
          ("addu", "t8", "t9", "v0"), ("addiu", "a1", "zero", 3)]                                   # y
    stride = CAM_EYE[0][1]
    assert CAM_FOCUS[0] == (CAM_EYE[0][0] + 0x60, stride)
    a += [cp, ("sh", "t6", (0, "a3")), ("sh", "t8", (2, "a3")), ("sh", "t7", (4, "a3")), ("addiu", "a1", "a1", -1),
          ("bne", "a1", "zero", cp), ("addiu", "a3", "a3", stride),
          ("addiu", "a3", "a3", 0x60 - 3 * stride), ("addiu", "v1", "v1", -1), ("bne", "v1", "zero", pt), ("addiu", "a2", "a2", 6),
          ("beq", "zero", "zero", end), ("nop",),
          nxt, ("beq", "zero", "zero", loop), ("addiu", "a0", "a0", 20), end]
    return a


PAUSED = 0x80062D98                # u8: the battle is paused (the effects' masters do not step)


def _count(counter_at):
    """s0 = the call count (the word at `counter_at`), counted only while the battle is not paused, as the effect's
    master steps (0x9F0's 0xA18 skips its step while 0x80062D98 is set): the props stay in step with it."""
    u = next(_LABELS)
    return _la("t0", BASE + counter_at) + [("lw", "s0", (0, "t0"))] + _la("t1", PAUSED) + [
        ("lbu", "t1", (0, "t1")), ("nop",), ("bne", "t1", "zero", f"paused{u}"), ("nop",), ("addiu", "s0", "s0", 1),
        ("sw", "s0", (0, "t0")), f"paused{u}"]


def toupee_flight(original, primitive_ptr, at, counter_at, mesh_at, *, head, launch, frames, lift, spin, tilt,
                  land_dy, scales, shots, big=900, land_dy_big=0, land_pull_big=0, land_s_big=0, table_at=None,
                  sub_at=None, flags=0x20) -> bytes:
    """Code at file offset `at`: call BASE+`original` (the reset thread), count its calls in the word at `counter_at`
    (c; the 6 bytes after it keep where it landed), and draw the mesh at `mesh_at` (made for the caster's -z facing, origin at his head bone's point):
    c <= launch: on the caster's `head` bone, turned with his facing; launch < c <= launch + frames: on the path from
    there to the target's focus bone (+ land_dy), lifted `lift` at the top, spinning `spin` a call about the vertical,
    tilted `tilt`; after it, on the target, turned to face the caster. `scales` (head, flight, landed) in 1/4096.
    `shots`: [(first c, last c, eye, focus)] as _shot."""
    a = [("addiu", "sp", "sp", -0x90), ("sw", "ra", (0x80, "sp")), ("sw", "s0", (0x60, "sp")), ("sw", "s1", (0x64, "sp")),
         ("sw", "s2", (0x68, "sp")), ("sw", "s3", (0x6C, "sp")), ("sw", "s4", (0x70, "sp")), ("sw", "s5", (0x74, "sp")),
         ("jal", BASE + original), ("nop",)]
    a += _count(counter_at)
    a += _la("t0", CASTER) + [("lbu", "s1", (0, "t0"))]
    a += _first_target("s2")
    a += _record("s3", "s1", ACTOR_POS) + _record("s4", "s2", ACTOR_POS)
    # A: the caster's head; B: the target's focus bone
    a += [("addu", "a0", "s1", "zero"), ("addiu", "a1", "zero", head), ("jal", BONE_POS), ("addiu", "a2", "sp", 0x50)]
    a += _record("t5", "s2", ATTACH) + [("lbu", "a1", (0, "t5")), ("addu", "a0", "s2", "zero"), ("jal", BONE_POS),
                                         ("addiu", "a2", "sp", 0x48)]
    # the camera (the shot table follows the code): a big target (its focus bone more than `big` over the caster's
    # floor: the Guard Scorpion) has shots of its own
    a += [("lh", "t0", (0x4A, "sp")), ("lh", "t1", (2, "s3")), ("addiu", "s5", "zero", 1), ("subu", "t0", "t1", "t0"),
          ("slti", "t0", "t0", big), ("bne", "t0", "zero", "small"), ("nop",), ("addiu", "s5", "zero", 2), "small"]
    a += [("sw", "s4", (0x78, "sp")), ("sw", "s5", (0x7C, "sp"))]      # for the shots, after the position (T446)
    a += [("lh", "t0", (0x4A, "sp")), ("addiu", "t1", "zero", 2), ("bne", "s5", "t1", "landy"), ("addiu", "t0", "t0", land_dy),
          ("addiu", "t0", "t0", land_dy_big - land_dy)]
    if land_pull_big:
        # T446: a big foe: B moved land_pull_big / 4096 of the way from its focus bone to its floor point's (x, z) (the
        # Scorpion's focus bone is at the front of its turret; its dome is over the floor point)
        for c in (0, 4):
            a += [("lh", "t2", (0x48 + c, "sp")), ("lh", "t3", (c, "s4")), ("addiu", "t4", "zero", land_pull_big),
                  ("subu", "t3", "t3", "t2"), ("mult", "t3", "t4"), ("mflo", "t3"), ("nop",), ("nop",), ("sra", "t3", "t3", 12),
                  ("addu", "t2", "t2", "t3"), ("sh", "t2", (0x48 + c, "sp"))]
    a += ["landy", ("sh", "t0", (0x4A, "sp"))]
    a += _record("t5", "s1", FACING) + [("lh", "s5", (0, "t5")), ("sh", "zero", (0x10, "sp")), ("sh", "zero", (0x14, "sp"))]
    head_s, fly_s, land_s = scales
    a += [("slti", "t0", "s0", launch + 1), ("beq", "t0", "zero", "flying"), ("nop",)]
    for c in range(3):
        a += [("lh", "t0", (0x50 + 2 * c, "sp")), ("nop",), ("sh", "t0", (0x40 + 2 * c, "sp"))]
    a += [("sh", "s5", (0x12, "sp")), ("beq", "zero", "zero", "draw"), ("addiu", "s4", "zero", head_s),
          "flying", ("slti", "t0", "s0", launch + frames + 1), ("beq", "t0", "zero", "landed"), ("addiu", "t5", "s0", -launch)]
    # where it lands is kept (counter_at + 4): the foe's focus bone moves with its hurt pose and the hit, and the
    # toupee stays where it landed on the head
    a += [("addiu", "t0", "zero", frames), ("bne", "t5", "t0", "aloft"), ("nop",)]
    a += _la("t1", BASE + counter_at) + sum(([("lh", "t0", (0x48 + 2 * c, "sp")), ("nop",), ("sh", "t0", (4 + 2 * c, "t1"))]
                                             for c in range(3)), []) + ["aloft"]
    # T446: eased in, u = t (t + n) / 2n^2 (half linear, half quadratic): it lifts off his head slowly enough to see in
    # the close launch shot, then speeds across to the foe
    a += [("addiu", "t0", "t5", frames), ("mult", "t5", "t0"), ("mflo", "t6"), ("nop",), ("nop",)]
    a += _lerp_arc("t6", round(4096 / (2 * frames * frames)), lift * 4, 0x50, 0x48, 0x40)
    # T446: the scale grows from its size on his head to fly_s over the flight (no jump in a close shot)
    a += [("addiu", "t0", "zero", fly_s - head_s), ("mult", "t4", "t0"), ("mflo", "s4"), ("nop",), ("nop",),
          ("sra", "s4", "s4", 12), ("addiu", "s4", "s4", head_s)]
    a += [("addiu", "t0", "zero", spin), ("mult", "t5", "t0"), ("mflo", "t0"), ("addiu", "t1", "zero", tilt),
          ("sh", "t1", (0x10, "sp")), ("addu", "t0", "t0", "s5"), ("sh", "t0", (0x12, "sp")),
          ("beq", "zero", "zero", "draw"), ("nop",), "landed"]
    a += _la("t1", BASE + counter_at)
    for c in range(3):
        a += [("lh", "t0", (4 + 2 * c, "t1")), ("nop",), ("sh", "t0", (0x40 + 2 * c, "sp"))]
    a += [("addiu", "t0", "s5", 0x800), ("sh", "t0", (0x12, "sp")), ("addiu", "s4", "zero", land_s)]
    if land_s_big:      # T446: on a big foe, bigger (it reads on the Scorpion's dome)
        a += [("lw", "t0", (0x7C, "sp")), ("addiu", "t1", "zero", 2), ("bne", "t0", "t1", "draw"), ("nop",),
              ("addiu", "s4", "zero", land_s_big)]
    a += ["draw"]
    # the camera (the shot table follows the code), now that the toupee's position (sp+0x40) is known: tracking rows
    # pan with it (T446)
    a += [("sw", "s4", (0x84, "sp")), ("lw", "s4", (0x78, "sp")), ("lw", "s5", (0x7C, "sp"))]
    a += [("jal", BASE + sub_at), ("nop",)] if sub_at is not None else _shots("s0", "s3", "s4", "SHOTS", "s5")
    a += [("lw", "s4", (0x84, "sp"))]
    a += _la("s3", BASE + mesh_at)
    a += _draw("s3", flags, primitive_ptr, "s4")
    a += [("lw", "ra", (0x80, "sp")), ("lw", "s0", (0x60, "sp")), ("lw", "s1", (0x64, "sp")), ("lw", "s2", (0x68, "sp")),
          ("lw", "s3", (0x6C, "sp")), ("lw", "s4", (0x70, "sp")), ("lw", "s5", (0x74, "sp")), ("jr", "ra"),
          ("addiu", "sp", "sp", 0x90)]
    return _with_table(a, at, shot_rows(shots), table_at)


def toupee_shots_sub(at, table_at) -> bytes:
    """T446: toupee_flight's camera (_shots) as a subroutine at file offset `at` (its `sub_at`), with the shot table at
    `table_at`: the routine and the toupee fill M_BREAK's ball allocation, so this lives in the old ball thread's bytes.
    It runs on the routine's frame (sp+0x40: the toupee's position) and registers (s0 the count, s3 / s4 the caster's
    and the target's actor records, s5 the size class)."""
    return _with_table(_shots("s0", "s3", "s4", "SHOTS", "s5") + [("jr", "ra"), ("nop",)], at, b"", table_at)


def _with_table(a, at, table: bytes, table_at=None) -> bytes:
    """Assemble `a` at file offset `at` with the data `table` right after it ("SHOTS" in `a` is its address; with
    `table_at`, the table is at that file offset instead, written by the caller, and not appended)."""
    from fs7.battlecode import assemble
    where = BASE + at + 4 * sum(1 for x in a if not isinstance(x, str)) if table_at is None else BASE + table_at
    if table_at is not None:
        table = b""
    hi, lo = __import__("fs7.battlecode", fromlist=["hi_lo"]).hi_lo(where)
    out = []
    for x in a:
        if isinstance(x, tuple) and x[0] == "lui" and x[2] == "SHOTS":
            x = ("lui", x[1], hi)
        elif isinstance(x, tuple) and x[0] == "addiu" and x[3:] == ("SHOTS",):
            x = ("addiu", x[1], x[2], lo)
        out.append(x)
    return assemble(out, BASE + at) + table


HIT_TARGETS = 0x801517F0          # the action's target per hit (u8, 0xFF: no more hits), chosen as the action starts
RESULT_FLAGS = 0x800F99EE         # + 12 x hit: the hit result's flags (bit 1: the hurt display's white critical frame)


def frogger_props(original, primitive_ptr, at, counter_at, cab_at, frog_at, *, hand, rise, hits_at, nhits, hit_call,
                  hop, stay, lift, frog_scale=4096, frog_scale0=4096, big=900, big_pull=0, big_lift=0, big_rise=0, no_crit_flash=False,
                  flags=0x20) -> bytes:
    """T445, Frogger (ANGERMAX): code at file offset `at` round the buffer reset (through the linger stub at
    `original`): the cabinet (meshes `cab_at`, a list) on the caster's floor point, turned with his facing; then hopping
    frogs (mesh `frog_at`, a card in xy always facing the camera). T446: one frog per hit, on the hit: Ungarmax's master
    lands hit k when its step equals the u16 at `hits_at` + 2k (its own table, 19 hits) on the actor in HIT_TARGETS[k]
    (the battle's per-hit target, picked as the action starts); frog k leaves the cabinet (his hand on its stick, raised
    `rise`) `hop` calls before call table[k] + `hit_call` (the call of the hit, counted in the word at `counter_at`),
    lands on that foe's focus bone on the hit and sits there `stay` calls (FF7's green burst comes up round it). A big
    foe (its focus bone more than `big` over the caster's floor: the Guard Scorpion) is landed on `big_pull`/4096 of the
    way back towards him (its front, not inside its body) and `big_rise` higher, and the arc is `big_lift` higher.
    `no_crit_flash`: on the first call every hit result's flag bit 1 is cleared (the hurt display's white frame)."""
    a = [("addiu", "sp", "sp", -0xA0), ("sw", "ra", (0x80, "sp")), ("sw", "s0", (0x60, "sp")), ("sw", "s1", (0x64, "sp")),
         ("sw", "s2", (0x68, "sp")), ("sw", "s3", (0x6C, "sp")), ("sw", "s4", (0x70, "sp")), ("sw", "s5", (0x74, "sp")),
         ("sw", "s6", (0x78, "sp")), ("sw", "s7", (0x7C, "sp")),
         ("jal", BASE + original), ("nop",)]
    a += _count(counter_at)
    if no_crit_flash:
        a += [("addiu", "t0", "zero", 1), ("bne", "s0", "t0", "crit_done"), ("nop",)] + _la("t1", RESULT_FLAGS)
        # every hit's result (HIT_TARGETS[k] not 0xFF: Ungarmax's 18; its table's 19th step only meets the 0xFF)
        a += _la("t2", HIT_TARGETS) + [("addiu", "t4", "zero", 0xFF), "crit", ("lbu", "t5", (0, "t2")), ("lhu", "t3", (0, "t1")),
              ("beq", "t5", "t4", "crit_done"), ("andi", "t3", "t3", 0xFFFD), ("sh", "t3", (0, "t1")),
              ("addiu", "t2", "t2", 1), ("beq", "zero", "zero", "crit"), ("addiu", "t1", "t1", 12), "crit_done"]
    a += _la("t0", CASTER) + [("lbu", "s1", (0, "t0"))]
    a += _record("s3", "s1", ACTOR_POS) + _record("t5", "s1", FACING)
    a += [("lh", "s6", (0, "t5")), ("sh", "zero", (0x10, "sp")), ("sh", "zero", (0x14, "sp")), ("sh", "s6", (0x12, "sp"))]
    # the cabinet on his floor point (two meshes: no one allocation holds it)
    for c in range(3):
        a += [("lh", "t0", (2 * c, "s3")), ("nop",), ("sh", "t0", (0x40 + 2 * c, "sp"))]
    for m in cab_at:
        a += _la("s7", BASE + m) + [("jal", "draw"), ("addiu", "s5", "zero", 4096)]
    # where the frogs leave: his left hand on the stick (bone `hand`), raised `rise` to the screen (sp+0x50)
    a += [("addu", "a0", "s1", "zero"), ("addiu", "a1", "zero", hand), ("jal", BONE_POS), ("addiu", "a2", "sp", 0x50),
          ("lh", "t0", (0x52, "sp")), ("nop",), ("addiu", "t0", "t0", rise), ("sh", "t0", (0x52, "sp"))]
    # the frogs: frog k for hit k, from `hop` calls before the hit to `stay` calls after it
    a += [("addiu", "s4", "zero", 0)]                                   # k
    a += ["frog"] + _la("t0", BASE + hits_at) + [("sll", "t1", "s4", 1), ("addu", "t0", "t0", "t1"), ("lh", "t0", (0, "t0")),
                                                ("nop",), ("subu", "s5", "s0", "t0"),
                                                ("addiu", "s5", "s5", hop - hit_call),       # s5 = t, calls since frog k left
                                                ("bltz", "s5", "frog_next"), ("slti", "t1", "s5", hop + stay + 1),
                                                ("beq", "t1", "zero", "frog_next"), ("nop",)]
    a += _la("t0", HIT_TARGETS) + [("addu", "t0", "t0", "s4"), ("lbu", "s2", (0, "t0")), ("addiu", "t1", "zero", 0xFF),
                                   ("beq", "s2", "t1", "frog_next"), ("slti", "t1", "s5", hop + 1),
                                   ("bne", "t1", "zero", "frog_t"), ("nop",), ("addiu", "s5", "zero", hop), "frog_t"]
    a += _record("t5", "s2", ATTACH) + [("lbu", "a1", (0, "t5")), ("addu", "a0", "s2", "zero"), ("jal", BONE_POS),
                                         ("addiu", "a2", "sp", 0x48)]
    a += [("addiu", "s7", "zero", lift * 4)]                            # the arc's lift (x4)
    if big_pull or big_lift or big_rise:
        # a big foe: land on its front (big_pull of the way back to him) and higher; a higher arc
        a += [("lh", "t0", (0x4A, "sp")), ("lh", "t1", (2, "s3")), ("nop",), ("subu", "t1", "t1", "t0"),
              ("slti", "t1", "t1", big), ("bne", "t1", "zero", "frog_small"), ("nop",),
              ("addiu", "s7", "zero", (lift + big_lift) * 4)]
        for c in (0, 2, 4):
            a += [("lh", "t0", (0x48 + c, "sp")), ("lh", "t1", (0x50 + c, "sp")), ("addiu", "t2", "zero", big_pull),
                  ("subu", "t1", "t1", "t0"), ("mult", "t1", "t2"), ("mflo", "t1"), ("nop",), ("nop",), ("sra", "t1", "t1", 12),
                  ("addu", "t0", "t0", "t1")] + ([("addiu", "t0", "t0", big_rise)] if c == 2 else []) + \
                 [("sh", "t0", (0x48 + c, "sp"))]
        a += ["frog_small"]
    a += _lerp_arc("s5", round(4096 / hop), None, 0x50, 0x48, 0x40, lift_reg="s7")
    # T446: it grows from frog_scale0 as it leaves the screen to frog_scale as it lands (u: t4 after the lerp), so the
    # frogs passing the camera behind him are not giant
    a += [("addiu", "t0", "zero", frog_scale - frog_scale0), ("mult", "t4", "t0"), ("mflo", "s5"), ("nop",), ("nop",),
          ("sra", "s5", "s5", 12), ("addiu", "s5", "s5", frog_scale0)]
    a += [("sh", "zero", (0x10, "sp")), ("sh", "s6", (0x12, "sp")), ("sh", "zero", (0x14, "sp"))]
    a += _la("s7", BASE + frog_at) + [("jal", "drawb"), ("nop",)]
    a += ["frog_next", ("addiu", "s4", "s4", 1), ("slti", "t0", "s4", nhits), ("bne", "t0", "zero", "frog"), ("nop",)]
    a += [("lw", "ra", (0x80, "sp")), ("lw", "s0", (0x60, "sp")), ("lw", "s1", (0x64, "sp")), ("lw", "s2", (0x68, "sp")),
          ("lw", "s3", (0x6C, "sp")), ("lw", "s4", (0x70, "sp")), ("lw", "s5", (0x74, "sp")), ("lw", "s6", (0x78, "sp")),
          ("lw", "s7", (0x7C, "sp")), ("jr", "ra"), ("addiu", "sp", "sp", 0xA0)]
    # draw: mesh s7 at sp+0x40, turned by sp+0x10, scaled s5 (the caller's frame; ra kept at sp+0x84); drawb: the same
    # facing the camera (a billboard: the camera's rotation transposed, so camera x composed with it is 1)
    body = _draw("s7", flags, primitive_ptr, "s5")
    assert body[1] == ("jal", 0x8003BF8C)
    a += ["draw", ("sw", "ra", (0x84, "sp"))] + body[:3] + [("beq", "zero", "zero", "drawn"), ("nop",),
                                                            "drawb", ("sw", "ra", (0x84, "sp"))] + _la("t0", 0x800FA63C)
    a += [("addiu", "t2", "sp", 0x20), ("addiu", "t5", "t0", 6),
          "transpose", ("lh", "t1", (0, "t0")), ("lh", "t3", (6, "t0")), ("lh", "t4", (12, "t0")), ("sh", "t1", (0, "t2")),
          ("sh", "t3", (2, "t2")), ("sh", "t4", (4, "t2")), ("addiu", "t0", "t0", 2), ("bne", "t0", "t5", "transpose"),
          ("addiu", "t2", "t2", 6)]
    a += ["drawn"] + body[3:] + [("lw", "ra", (0x84, "sp")), ("nop",), ("jr", "ra"), ("nop",)]
    from fs7.battlecode import assemble
    return assemble(a, BASE + at)
