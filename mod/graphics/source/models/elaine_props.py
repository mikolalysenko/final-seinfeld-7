"""T344: real props during Elaine's otherwise meshless chained attacks.

The small muffin leaves room inside the original dolphin mesh allocation.
Use that zeroed tail for a bounded draw callback and prop; the overlay never
gets larger. Each wrapper calls the original effect callback first, preserving
its hit clock, then draws at Elaine's actual arm bone via the game's bone-to-
world helper. Byte patches assert the original dispatcher instructions.
"""
from __future__ import annotations
import struct
import numpy as np
import cameo_kit as C
import snap_kit as K

BASE = 0x801B0000


def SCALE_SHIFT(h0):
    """h0 must be a power of two: the scale is (x * h) >> log2(h0)."""
    assert h0 & (h0 - 1) == 0
    return h0.bit_length() - 1


def draw_callback(original, mesh_at, bone=32, anchor=None,
                  actor_ptr=0x801f3d5c, primitive_ptr=0x801f3d50, flags=0,
                  until=None, after=None, target=False, offset_y=0, wobble=False, stump_hat=False,
                  anim=None, scale_h=None, offset_z=0):
    """(T393) `anim` = (file offset of a table, entries): per step (clamped) one 4-byte entry, int8 x and z
    rotation in 1/256 turns and an int16 lift (an optional third item: the step the table starts at) (world units, negative up); `scale_h` = h0: the prop (and the lift)
    scale with the target's framing height h (h/h0, at least 1)."""
    """Attach a rigid prop; stump_hat adds the muffin gag's size, shot and laugh."""
    if stump_hat and (bone is not None or not target or anchor is not None):
        raise ValueError("stump_hat requires the target focus bone")
    # MIPS I, with explicit load/branch delay slots. The called functions are
    # the same SDK matrix and mesh functions used by TIFA's native effects.
    w=[]
    def emit(x): w.append(x)
    def ins(op,rs=0,rt=0,imm=0): emit((op<<26)|(rs<<21)|(rt<<16)|(imm&65535))
    def reg(fn,rs=0,rt=0,rd=0,shift=0): emit((rs<<21)|(rt<<16)|(rd<<11)|(shift<<6)|fn)
    def nop():emit(0)
    def add(rt,rs,n):ins(9,rs,rt,n)
    def lui(rt,n):ins(15,0,rt,n)
    def ori(rt,rs,n):ins(13,rs,rt,n)
    def lw(rt,n,rs):ins(35,rs,rt,n)
    def lh(rt,n,rs):ins(33,rs,rt,n)
    def sw(rt,n,rs):ins(43,rs,rt,n)
    def sh(rt,n,rs):ins(41,rs,rt,n)
    def move(rd,rs):reg(33,rs,0,rd)
    def address(rt,n):lui(rt,n>>16);ori(rt,rt,n&65535)
    def call(n):emit((3<<26)|((n>>2)&0x3ffffff));nop()
    sp,ra=29,31
    add(sp,sp,-0x70);sw(ra,0x68,sp)
    call(BASE+original)
    stops = []
    if until is not None or after is not None or wobble or stump_hat or anim:
        address(2,0x8015169c);lh(3,0,2);nop();reg(0,rt=3,rd=3,shift=5)
        address(2,0x80162978);reg(33,rs=2,rt=3,rd=2)
        lh(3,2,2);nop()
        if wobble or stump_hat or anim: sw(3,0x60,sp)
        if until is not None:
            ins(10,3,2,until+1);stops.append(len(w));ins(4,2,0,0);nop()
        if after is not None:
            ins(10,3,2,after+1);stops.append(len(w));ins(5,2,0,0);nop()
    if stump_hat:
        # Let the audience see the rejected stump before the laugh.
        lw(2,0x60,sp);nop();ori(3,0,45)
        silent=len(w);ins(5,2,3,0);nop()
        ori(4,0,0x20);ori(5,0,0x40);ori(6,0,732);call(0x800d55f4)
        w[silent]=(w[silent]&0xffff0000)|(len(w)-silent-1)
    # Locate the arm after the native actor update. This is the same bone
    # query Somersault uses for the enemy's hit point (0x801B4824).
    if anchor is None:
        if target:
            address(2,0x8015169c);lh(3,0,2);nop();reg(0,rt=3,rd=3,shift=5)
            address(2,0x80162978);reg(33,rs=2,rt=3,rd=2)
            lh(4,0x14,2);nop()
        else:
            address(2,actor_ptr);lw(4,0,2)
        if bone is None:
            ori(2,0,0xb9c);reg(24,rs=4,rt=2);nop();nop();reg(18,rd=3)
            address(2,0x8015190f);reg(33,rs=2,rt=3,rd=2);ins(36,2,5,0)
            if stump_hat:
                address(2,0x801518f6);reg(33,rs=2,rt=3,rd=2);lh(2,0,2);nop()
                reg(3,rt=2,rd=3,shift=2);reg(33,rs=2,rt=3,rd=2);ins(10,2,3,800);ins(5,3,0,2);nop();add(2,2,-200)
                reg(35,rs=0,rt=2,rd=2);sw(2,0x5c,sp)
        else:
            ori(5,0,bone)
        if stump_hat: sw(4,0x50,sp);sw(5,0x54,sp)
        add(6,sp,0x40)
        call(0x800d3994)
    else:
        # Suplex's target returns to its original floor position. Keep the
        # dumpster there instead of letting it follow the airborne victim.
        address(2,0x8015169c);lh(3,0,2);nop();reg(0,rt=3,rd=3,shift=5)
        address(2,0x80162978);reg(33,rs=2,rt=3,rd=2)
        lh(3,2,2);address(8,BASE+anchor);add(3,3,-(after+1 if after is not None else 1))
        branch=len(w);ins(5,3,0,0);nop()
        lh(3,0x14,2);ori(9,0,0xb9c);reg(24,rs=3,rt=9);nop();nop();reg(18,rd=3)
        address(2,0x80151a4c);reg(33,rs=2,rt=3,rd=2)
        lh(3,0,2);nop();sh(3,0,8);sh(0,2,8);lh(3,4,2);nop();sh(3,4,8)
        w[branch]=(w[branch]&0xffff0000)|(len(w)-branch-1)
        for offset in (0,2,4):
            lh(3,offset,8);nop();sh(3,0x40+offset,sp)
    if stump_hat:
        # Use the same actor-size/rotation transform as camera opcode F7.
        # Writing raw world offsets alone zooms into large models.
        lw(2,0x5c,sp);nop();ins(10,2,2,-800)
        small=len(w);ins(4,2,0,0);nop()
        address(8,0x1f800000)
        for offset,value in [(0,3900),(4,-2500),(8,3968)]:
            add(2,0,value);sw(2,offset,8)
        lw(4,0x50,sp);lw(5,0x54,sp)
        address(2,0x800f837c);ins(36,2,6,0);ori(7,0,1)
        call(0x800bff88)
        address(2,0x800f837c);ins(36,2,8,0);nop()
        reg(0,rt=8,rd=9,shift=4);reg(0,rt=8,rd=8,shift=1);reg(35,rs=9,rt=8,rd=8)
        address(10,0x801518a4);reg(33,rs=10,rt=8,rd=10)
        for src,dst in [(0x40,0),(0x44,4)]:
            lh(2,src,sp);nop();sh(2,dst,10)
        lh(2,0x42,sp);nop();add(2,2,500);sh(2,2,10)
        w[small]=(w[small]&0xffff0000)|(len(w)-small-1)
    if stump_hat:
        lw(3,0x5c,sp);lh(2,0x42,sp);nop();reg(33,rs=2,rt=3,rd=2);sh(2,0x42,sp)
    if offset_y:
        lh(2,0x42,sp);nop();add(2,2,offset_y);sh(2,0x42,sp)
    if offset_z:
        lh(2,0x44,sp);nop();add(2,2,offset_z);sh(2,0x44,sp)
    if scale_h:
        # h: the target's framing height (the stump hat's), at least h0; kept at 0x58
        address(2,0x8015169c);lh(3,0,2);nop();reg(0,rt=3,rd=3,shift=5)
        address(2,0x80162978);reg(33,rs=2,rt=3,rd=2)
        lh(4,0x14,2);ori(2,0,0xb9c);reg(24,rs=4,rt=2);nop();nop();reg(18,rd=3)
        address(2,0x801518f6);reg(33,rs=2,rt=3,rd=2);lh(2,0,2);nop()
        ins(10,2,3,scale_h);big=len(w);ins(4,3,0,0);nop();ori(2,0,scale_h)
        w[big]=(w[big]&0xffff0000)|(len(w)-big-1)
        sw(2,0x58,sp)
    sh(0,0x10,sp);sh(0,0x12,sp);sh(0,0x14,sp)
    if anim:
        table,entries,base=(*anim,0)[:3]
        lw(2,0x60,sp);nop()
        if base:                                   # the table starts at step `base` (earlier steps: its first entry)
            add(2,2,-base);pos=len(w);ins(1,2,1,0);nop();ori(2,0,0)
            w[pos]=(w[pos]&0xffff0000)|(len(w)-pos-1)
        ins(10,2,3,entries);inside=len(w);ins(5,3,0,0);nop();ori(2,0,entries-1)
        w[inside]=(w[inside]&0xffff0000)|(len(w)-inside-1)
        reg(0,rt=2,rd=2,shift=2)
        address(8,BASE+table);reg(33,rs=8,rt=2,rd=8)
        ins(32,8,3,0);nop();reg(0,rt=3,rd=3,shift=4);sh(3,0x10,sp)       # lb: x rotation
        ins(32,8,3,1);nop();reg(0,rt=3,rd=3,shift=4);sh(3,0x14,sp)       # lb: z rotation
        lh(3,2,8);nop()
        if scale_h:
            lw(2,0x58,sp);nop();reg(24,rs=3,rt=2);nop();nop();reg(18,rd=3)
            reg(3,rt=3,rd=3,shift=SCALE_SHIFT(scale_h))
        lh(2,0x42,sp);nop();reg(33,rs=2,rt=3,rd=2);sh(2,0x42,sp)
    if wobble:
        lw(2,0x60,sp);nop();ins(12,2,2,15);ins(10,2,3,8)
        fold=len(w);ins(5,3,0,0);nop()
        ori(3,0,15);reg(35,rs=3,rt=2,rd=2)
        w[fold]=(w[fold]&0xffff0000)|(len(w)-fold-1)
        add(2,2,-4);reg(0,rt=2,rd=2,shift=5);sh(2,0x14,sp)
    add(4,sp,0x10);add(5,sp,0x20);call(0x8003bf8c)
    if scale_h:
        lw(9,0x58,sp);add(2,sp,0x20);add(3,sp,0x32)
        loop=len(w);lh(8,0,2);nop();reg(24,rs=8,rt=9);nop();nop();reg(18,rd=8)
        reg(3,rt=8,rd=8,shift=SCALE_SHIFT(scale_h));sh(8,0,2)
        add(2,2,2);ins(5,2,3,loop-len(w)-1);nop()
    if stump_hat:
        lw(2,0x5c,sp);nop();ins(10,2,2,-800)
        normal=len(w);ins(4,2,0,0);nop()
        add(2,sp,0x20);add(3,sp,0x32)
        loop=len(w);lh(8,0,2);nop();reg(0,rt=8,rd=8,shift=1);sh(8,0,2)
        add(2,2,2);ins(5,2,3,loop-len(w)-1);nop()
        w[normal]=(w[normal]&0xffff0000)|(len(w)-normal-1)
    for src,dst in [(0x40,0x34),(0x42,0x38),(0x44,0x3c)]:
        lh(2,src,sp);nop();sw(2,dst,sp)
    address(4,0x800fa63c);add(5,sp,0x20);move(6,5);call(0x8003a63c)
    add(4,sp,0x20);call(0x8003b48c)
    add(4,sp,0x20);call(0x8003b51c)
    address(4,0x1f800000);address(2,BASE+mesh_at);sw(2,0,4)
    ori(2,0,flags);sw(2,4,4);sh(0,8,4)
    sh(0,10,4);ori(2,0,32);sh(2,12,4);sh(0,14,4)
    address(2,0x801517c0);lw(5,0,2);ori(6,0,12);add(5,5,0x70)
    address(2,primitive_ptr);lw(7,0,2);nop();call(0x800d29d4)
    address(3,primitive_ptr);sw(2,0,3)
    for stop in stops:
        w[stop]=(w[stop]&0xffff0000)|(len(w)-stop-1)
    lw(ra,0x68,sp);add(sp,sp,0x70);reg(8,rs=ra);nop()
    return struct.pack('<'+'I'*len(w),*w)


def salad():
    # Open cream bowl, green leaf silhouettes, three big red tomatoes.
    tris=[]
    n=8
    for i in range(n):
        a,b=i*np.pi*2/n,(i+1)*np.pi*2/n
        lo=lambda t:(110*np.cos(t),100,110*np.sin(t))
        hi=lambda t:(250*np.cos(t),-70,250*np.sin(t))
        tris+=C.quad(lo(a),lo(b),hi(b),hi(a))
    shell=C.facets(tris,(225,211,165),centre=(0,0,0),lit=(.35,.2))
    leaves=C.tube([(0,-60,0),(0,-135,0)],[235,170],(48,150,35),sides=8)
    tomatoes=[C.tube([(x,-130,z),(x,-185,z)],[45,30],(210,35,20),sides=5) for x,z in [(-110,0),(90,70),(30,-100)]]
    return K.mesh_json(C.Soup.join([shell,leaves,*tomatoes]),note='Actual salad bowl at Elaine right forearm')


def sponge():
    # The contraceptive sponge: a soft ivory puck and a pull loop, not a
    # yellow kitchen sponge. Oversized enough for PS1 battle framing.
    puck=C.tube([(0,65,0),(0,-65,0)],[125,145],(225,223,207),sides=10)
    dimple=C.tube([(0,-66,0),(0,-70,0)],[40,35],(154,152,136),sides=8)
    loop=[]
    for i in range(8):
        a,b=i*np.pi/4,(i+1)*np.pi/4
        loop.append(C.tube([(110+60*np.cos(a),0,60*np.sin(a)),
                            (110+60*np.cos(b),0,60*np.sin(b))],[9,9],(230,230,214),sides=3,caps=False))
    return K.mesh_json(C.Soup.join([puck,dimple,*loop]),note='Ivory contraceptive sponge with a pull loop')


def dumpster():
    green=(35,85,44);dark=(15,31,20)
    # Open, hollow silhouette: the falling victim is visible inside it.
    parts=[C.box((-440,-560,-300),(-370,0,300),green),
           C.box((370,-560,-300),(440,0,300),green),
           C.box((-370,-560,-300),(370,0,-240),green),
           C.box((-370,-560,240),(370,0,300),green),
           C.box((-370,-20,-240),(370,0,240),dark),
           C.box((-450,-45,-320),(450,0,320),dark).turned(C.rx(-65)).moved((0,-560,-300)),
           *[C.box((x-55,-35,z-45),(x+55,55,z+45),(18,18,18)) for x in (-330,330) for z in (-220,220)]]
    return K.mesh_json(C.Soup.join(parts),note='Open green dumpster beneath the suplex landing')


def candy_box():
    # Broad colored sections read at battle resolution. Separate sections
    # avoid coplanar label sorting; the open flap makes it a snack container.
    yellow,red = (226,188,54),(187,36,38)
    parts = [C.box((-65,-240,-45),(65,-210,45),yellow),
             C.box((-65,-210,-45),(65,-150,45),red),
             C.box((-65,-150,-45),(65,40,45),yellow),
             C.facets(C.quad((-65,-240,-45),(65,-240,-45),
                              (65,-280,-80),(-65,-280,-80)),(240,214,102))]
    return K.mesh_json(C.Soup.join(parts),note='Open yellow and red candy carton in the left hand')


def patches(blob):
    import elaine_storyboards as SB
    result=[]
    alloc=SB.Alloc(SB.FREE)
    dump=bytes.fromhex(dumpster()['hex'])
    dump_at=alloc.take(len(dump))           # the largest piece first
    # T393: Big Bowl drops a giant bowl over the foe after a measuring beat (elaine_storyboards)
    bowl,bowl_at=SB.bowl_tail(alloc,draw_callback,blob)
    result+=bowl
    # T393: The Sponge: the velvet case, its lid and the magnifying glass, after an inspection beat
    sponge_parts,sponge_at=SB.sponge_tail(alloc,draw_callback,blob)
    result+=sponge_parts
    for original,dispatch,callback,prop,bone,anchor in [
        (None,0xceac,bowl_at,None,None,None),
        (None,0xcebc,sponge_at,None,None,None),
        (0x6938,0xcecc,0xe400,dumpster(),32,0xe700),
    ]:
        if prop is not None:
            raw=bytes.fromhex(prop['hex'])
            mesh_at=dump_at
            code=draw_callback(original,mesh_at,bone,anchor)
            assert len(code)<0x200
            for at,new in [(callback,code),(mesh_at,raw)]:
                result.append({'at':hex(at),'old':bytes(len(new)).hex(),'new':new.hex(),
                               'about':'Elaine prop in the replaced dolphin mesh tail'})
        address=BASE+callback
        new=struct.pack('<II',0x3c040000|((address+0x8000)>>16),0x24840000|(address&65535))
        result.append({'at':hex(dispatch),'old':blob[dispatch:dispatch+8].hex(),'new':new.hex(),
                       'about':'Native effect callback wrapped with a solid prop draw'})
    # T393: Little Kicks: Beat Rush starts late, the foe cringes at the dance
    kicks,kicks_at=SB.kicks_tail(alloc,blob)
    result+=kicks
    address=BASE+kicks_at
    assert blob[0xce9c:0xcea4]==struct.pack('<II',0x3c04801b,0x24843b84)
    result.append({'at':'0xce9c','old':blob[0xce9c:0xcea4].hex(),
                   'new':struct.pack('<II',0x3c040000|((address+0x8000)>>16),0x24840000|(address&65535)).hex(),
                   'about':'Little Kicks: Beat Rush through the delay and the cringe'})
    # T393: Jujyfruits' carton is shaken and upturned (a step table), one last candy falls into her mouth
    juju,juju_at=SB.juju_tail(alloc,draw_callback,blob,candy_box())
    result+=juju
    address=BASE+juju_at
    result.append({'at':'0xceec','old':blob[0xceec:0xcef4].hex(),
                   'new':struct.pack('<II',0x3c040000|((address+0x8000)>>16),0x24840000|(address&65535)).hex(),
                   'about':'Wrap Jujyfruits master with the candy carton and candy draws'})
    return result
