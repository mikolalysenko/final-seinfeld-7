"""T344: visual-comedy additions to the character Snap recipes.

Run after the original recipes. Every action retains the original hit clock and
root travel; holds and reactions use the time the camera already gives us.
No combat records are changed. Generated looks are reviewed in the emulator.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import snap_kit as K
import cameo_kit as C
from cameo_kit import ROOT, ease

OUT = ROOT / 'mod' / 'limits'


def pulse(f, centre, width):
    return max(0., 1. - abs(f - centre) / width)


def native(rig, effect, entry, action, weapon=None, smooth=None):
    """`smooth` (degrees a frame): limit how fast the acting on top of FF7's clip changes, starting and ending
    on FF7's own pose so the clip blends in and out of the idle (snap_kit.smooth_offsets; T392)."""
    poses, weapons = rig.ff7(effect, entry)
    head = {'TIFA': 2, 'BARRETT': 3, 'CID': 3, 'EARITH': 3, 'KETCY': 14}.get(rig.name)
    guards = [K.natural_neck(head)] if head is not None else []
    if rig.name == 'RED13':
        # A bird can peck briskly, but the beak must not teleport through its neck.
        guards = [K.natural_neck(4,80,20), K.natural_neck(5,50,12)]
    def pose(f):
        p = poses[f].copy()
        action(p, f, len(poses))
        for guard in guards:
            guard(p,f)
        return p
    # Preserve the original per-frame grip relative to the actual hand. Keeping
    # the original world-space weapon after changing the arm leaves purses,
    # rods and gun-arms floating through the character.
    hand_bone = {'TIFA':32, 'EARITH':18, 'BARRETT':12, 'KETCY':25}.get(rig.name, K.R_HAND)
    grips = [np.linalg.inv(p.hand(hand_bone)) @ w for p,w in zip(poses,weapons)]
    track = (lambda p,f: p.hand(hand_bone) @ grips[int(f)]) if grips else None
    if smooth:
        acted = smoothed_run(poses, [pose(f) for f in range(len(poses))], smooth)
        guards = [K.natural_neck(head)] if head is not None else []     # fresh state: the neck's own limits last
        def guarded(f):
            q = acted[f].copy()
            for guard in guards:
                guard(q, f)
            return q
        return K.clip(guarded, len(poses), weapon=weapon or track)
    return K.clip(pose, len(poses), weapon=weapon or track)


def smoothed_run(ff7, acted, speed=12.0):
    """FF7's poses with the acting on top limited to `speed` degrees a frame per bone, from and back to FF7's
    own pose at the run's ends (T392: no pops in or out of the idle)."""
    rest = [np.eye(3)] * len(ff7[0].local)
    offs = K.smooth_offsets(K.offsets(ff7, acted), start=rest, end=rest, speed=speed)
    return K.apply_offsets(ff7, offs)


def install(who, stem, slot, name, effect, clips, about, **kwargs):
    path = OUT / stem / (name + '.json')
    K.write(path, who, slot, effect, clips=clips, about=about, **kwargs)
    config = OUT / (stem + '.toml')
    text = config.read_text() if config.exists() else '# Custom visual Snap choreography (T344).\n'
    if f'[snap."{slot}"]' not in text:
        text += f'\n[snap."{slot}"]\nlook = "{stem}/{name}.json"\n'
        config.write_text(text)
    return path


def mesh(effect, at, soup, about):
    old = next(m for o, _, m in K.effect_meshes(effect) if o == at)
    data = K.mesh_json(soup, old, note=about)
    capacity = next(n for o, n, _ in K.effect_meshes(effect) if o == at)
    if data['bytes'] > capacity:
        raise ValueError(f'{effect} {at:x}: {data["bytes"]} > {capacity}')
    return data


def hide_gospel_angel(old):
    """Keep GOSPEL's fixed work buffers; collapse its faces, not its tables.

    The effect rewrites the angel's skinned vertex positions. A new flat
    prop tears apart there, so the calendar lives on the backdrop sprite.
    """
    from fs7 import battlemodel as bm
    vertices=[(0,0,0)]*len(old.vertices)
    polys=[bm.Poly(p.kind,(0,)*len(p.v),rgb=((0,0,0),)*len(p.v),code=p.code) for p in old.polys]
    raw=bm.Mesh(vertices,polys,old.pages).encode()
    assert len(raw)==len(old.encode())
    return {'hex':raw.hex(),'bytes':len(raw),'about':'Angel faces hidden; fixed work-buffer layout retained'}


def muffin():
    # A broad chocolate-chip top with a brown cut underside, without a stump.
    parts=[C.tube([(0,-55,0),(0,-20,0)],[295,305],(130,73,30),sides=8),
           C.tube([(0,-20,0),(0,90,0),(0,205,0)],[305,320,160],(230,159,63),sides=8),
           *[C.box((x-24,205,z-24),(x+24,222,z+24),(54,26,15))
             for x,z in [(-70,-50),(70,-40),(0,70)]]]
    soup=C.Soup.join(parts).turned(C.FLIP)
    soup.pos*=.55
    return mesh('TIFA',0xd138,soup,'Broad chocolate-chip muffin top without a stump')


def elaine():
    import elaine_snaps as E
    import elaine_storyboards as SB
    rig = K.Rig.party('TIFA')
    results = []
    results.append(install('tifa','elaine','1-1','little-kicks','TIFA',
        {0:E.little_kicks(rig)},'Little Kicks: stiff elbows, thumbs up, pigeon-toed kicks and absolute confidence'))

    def bowl(p,f,n):
        # She winds up with the whole upper body, as though the salad is
        # ludicrously heavy, then applauds her own kick on the landing.
        if f<8:
            p.turn(E.TRUNK,E.LEFT,22*pulse(f,5,5))
            for side,arm in [(1,E.L_UPPER),(-1,E.R_UPPER)]:
                p.reach(arm,p.root+E.ax(p,200,side*180,60),pole=E.ax(p,0,side,-1))
        if f>20:
            clap=45+80*abs(math.sin((f-20)*math.pi/3))
            for side,arm in [(1,E.L_UPPER),(-1,E.R_UPPER)]:
                p.reach(arm,p.joint(E.HEAD)+E.ax(p,90,side*clap,-130),pole=E.ax(p,0,side,-1))
    results.append(install('tifa','elaine','1-2','big-bowl','TIFA',
        {1:SB.big_bowl(rig)},'Big Bowl: she sizes the foe up, then drops a giant salad bowl over it (T393)'))

    def sponge(p,f,n):
        p.local = rig.pose().local.copy()
        p.root[1] = rig.pose().root[1]
        squeeze=pulse(f,7,6)
        for side,arm in [(1,E.L_UPPER),(-1,E.R_UPPER)]:
            p.reach(arm,p.root+E.ax(p,180,side*(130-95*squeeze),100),pole=E.ax(p,0,side,-1))
        p.turn(E.TRUNK,E.LEFT,25*squeeze)
        p.turn(E.HEAD,E.LEFT,-22*squeeze)
    results.append(install('tifa','elaine','2-1','the-sponge','TIFA',
        {2:SB.the_sponge(rig)},'The Sponge: inspects the foe through a magnifying glass, not spongeworthy, snaps the velvet case shut on it (T393)'))

    results.append(install('tifa','elaine','2-2','dumpster','TIFA',
        {3:E.dumpster(rig)},'Dumpster: suplex the foe into a real open dumpster; disgustedly shake the filth off her hand'))

    import elaine_muffin
    results.append(install('tifa','elaine','3-1','tops-only','TIFA',
        {4:elaine_muffin.performance(rig)},
        'Tops Only: keep and eat the top; reject the stump onto the victim as a stupid hat',
        meshes={0xd138:muffin()}))

    results.append(install('tifa','elaine','4-1','get-out','TIFA',
        {6:E.get_out(rig)},'Get Out!: a two-handed shove sends the foe across the arena into the blast; she fixes her hair'))
    # The prop data lives in the tail freed by this same set's muffin mesh.
    import elaine_props, elaine_muffin
    from fs7 import config
    from fs7.disc import Disc
    disc=Disc.open(config.base_bin(1))
    try:
        path=OUT/'elaine'/'tops-only.json'
        data=json.loads(path.read_text())
        data['camera']=elaine_muffin.camera()
        data['code']=(elaine_props.patches(disc.read('MAGIC/TIFA.BIN')) +
                      elaine_muffin.patches(disc.read('MAGIC/TIFA.BIN')) + [E.retire_patch()])
        path.write_text(json.dumps(data,separators=(',',':')).replace('],[','],\n[')+'\n')
        path=OUT/'elaine'/'little-kicks.json'
        data=json.loads(path.read_text())
        data['code']=E.burst_off(disc.read('MAGIC/TIFA.BIN'),0x3bec)
        data['camera']=E.KICKS_CAMERA              # T421: the eye over the foe beside the target
        path.write_text(json.dumps(data,separators=(',',':')).replace('],[','],\n[')+'\n')
        for stem,site in (('big-bowl',0x4830),('the-sponge',0x5548)):   # T370: no flash over the props either
            path=OUT/'elaine'/(stem+'.json')
            data=json.loads(path.read_text())
            data['code']=E.burst_off(disc.read('MAGIC/TIFA.BIN'),site)
            if stem=='big-bowl':                   # T393: no flip effects, a longer end
                data['code']+=SB.bowl_native(disc.read('MAGIC/TIFA.BIN'),E.RETIRE)
            if stem=='the-sponge':                 # T393: no water, a longer end, her own camera
                data['code']+=SB.sponge_native(disc.read('MAGIC/TIFA.BIN'),E.RETIRE)
                data['camera']=SB.sponge_camera()
            path.write_text(json.dumps(data,separators=(',',':')).replace('],[','],\n[')+'\n')
        import elaine_shove
        path=OUT/'elaine'/'get-out.json'
        data=json.loads(path.read_text())
        data['code'],data['camera']=elaine_shove.changes(disc.read('MAGIC/TIFA.BIN'))
        path.write_text(json.dumps(data,separators=(',',':')).replace('],[','],\n[')+'\n')
    finally:
        disc.close()
    return results


def george():
    # George's set lives with his recipe (T369).
    import george_snaps
    return george_snaps.comedy()


def frank():
    # Frank's set lives with his recipe (T617).
    import frank_snaps
    return frank_snaps.comedy()


def air_bud():
    # Air Bud's sports set (T563) lives with its recipe; Lil Jerry's rooster set (lil_jerry_snaps.comedy) no longer
    # ships (docs/AIR_BUD.md: none of the wing looks may play on the dog).
    import air_bud_snaps
    return air_bud_snaps.looks()


def susan():
    # Susan's set lives with her recipe (T617).
    import susan_snaps
    return susan_snaps.comedy()


def uncle_leo():
    # T392: each form is the dumb everyday reason for the monster (Ear Hair, Static Shock, Hot Towel,
    # JERRY! HELLO!): the acting and the props are uncle_leo_snaps.py / leo_forms_props.py.
    import uncle_leo_snaps as U
    results=[]
    for form in U.FORMS:
        slot,name,data=U.look(form)
        path=install('vincent','uncle_leo',slot,name,'FIRE',{},
                     'Leo '+name+': the form as the everyday reason for the monster (T392)')
        d=json.loads(path.read_text());d['form']=data
        if form=='CHAOS':d['outcomes']=U.satan_outcome()   # Big Hug: Satan Slam's skull shrunk
        path.write_text(json.dumps(d,separators=(',',':')).replace('],[','],\n[')+'\n');results.append(path)
    return results


def peterman():
    # Peterman's set lives with his recipe (T617).
    import peterman_snaps
    return peterman_snaps.comedy()


def catalogue_reels(path):
    import peterman_snaps
    return peterman_snaps.catalogue_reels(path)


def accent_textures():
    """Small authored prop sprites, sized to the effect's native texture page."""
    from PIL import Image,ImageDraw
    def sheet(stem,slot,effect,ref,name,size,draw,colours):
        path=OUT/stem/(name+'.png');path.parent.mkdir(exist_ok=True,parents=True)
        im=Image.new('P',size,0)
        palette=[0,0,0]+[v for c in colours for v in c]+[0]*(768-3-3*len(colours))
        im.putpalette(palette);draw(ImageDraw.Draw(im));im.save(path)
        config=OUT/(stem+'.toml');text=config.read_text()
        if f'image = "{stem}/{name}.png"' not in text:
            text+=f'\n[[snap."{slot}".textures.paste]]\ntim = "{effect}.BIN/{ref}"\nat = [0, 0]\nimage = "{stem}/{name}.png"\n'
            hexes=['#'+''.join(f'{v:02x}' for v in c) for c in colours]
            text+=f'\n[[snap."{slot}".textures.recolour]]\ntim = "{effect}.BIN/{ref}"\ncolours = {json.dumps(hexes)}\nopaque = true\n'
            config.write_text(text)
    # T394: S_GUARD's star cell is Prenup's contract page now (susan_snaps.contract_page).
    def envelopes(d):
        for x,y,w,h in [(0,0,16,64),(16,0,16,48),(32,0,16,32),(48,0,16,24),(64,0,24,32),(64,32,24,32)]:
            y+=h//4;h//=2
            d.rectangle((x+1,y,x+w-2,y+h),fill=1)
            d.line([(x+1,y),(x+w//2,y+h//2),(x+w-2,y)],fill=2,width=2)
            d.rectangle((x+w//2-1,y+h//2-1,x+w//2+1,y+h//2+1),fill=3)
    sheet('susan','1-2','JAKI','000c30-88x64-4bpp.png','sticky-envelopes',(88,64),envelopes,
          [(240,220,180),(130,100,80),(190,40,50)]+[(200,170,140)]*12)
    # T394: DAICHI's sheet is Seating Chart's now (susan_snaps.seating_sheet).
    # T408: GOSPEL's sky is FF7's again (The Foundation); Set the Date's calendar sheet is parked.
    # T563: Lil Jerry's alarm clock (HMOON, 3-1) is gone with the rooster; Zoomies keeps FF7's moon.


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('who',choices=['elaine','george','frank','air_bud','susan','uncle_leo','peterman'])
    args=ap.parse_args()
    for p in globals()[args.who](): print(p.relative_to(ROOT))
    if args.who == 'susan': accent_textures()


if __name__=='__main__': main()
