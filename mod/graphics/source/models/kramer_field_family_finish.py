"""Transfer Kramer's adult wardrobe to his close-up and travel disguise.

Start with the unoccluded field wardrobe and a frozen unoccluded travel head.
Each variant retains native eyes, its own rig and its own animation template.
"""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'mod/graphics/source/models'))
from fs7 import intake
from fs7.fieldmodel.gltf import Gltf
from jerry_field_finish import scene_parts
from george_field_family import transfer
from surface_finish import finish
from vertex_ambient import build as ambient


def build(master,name,out,*,travel_head=None):
    if name not in ('FSHIP_12-05','JUNONE2-05'):
        raise ValueError('Only the two adult Kramer variants are supported')
    master,out=Path(master),Path(out)
    sources=[master]
    if name=='JUNONE2-05':
        if travel_head is None:raise ValueError('A frozen travel head is required')
        travel_head=Path(travel_head);sources.append(travel_head)
    for source in sources:
        if 'fs7_vertex_ambient' in Gltf(source).doc.get('extras',{}):
            raise ValueError('Use unoccluded sources to avoid double AO')
    donor=intake.read_scene(master)
    ref=intake.load_reference(intake.resolve('field-YUFI'))
    lengths,_,_=intake.input_lengths(donor,ref);intake.reproportion(ref,lengths)
    target=intake.load_reference(intake.resolve('field-'+name));intake.reproportion(target,lengths)
    parts=[]
    for part in scene_parts(master):
        if name=='JUNONE2-05' and part.bone==3:continue
        part.pos=transfer(part.pos,ref,target,part.bone);parts.append(part)
    if name=='JUNONE2-05':
        old=intake.read_scene(travel_head)
        M0=old.skeleton.world[old.skeleton.bone_numbers()[3]];M1=target.bones[3]
        for part in scene_parts(travel_head):
            if part.bone!=3:continue
            part.pos=((part.pos-M0[:3,3])@M0[:3,:3]*.90)@M1[:3,:3].T+M1[:3,3]
            parts.append(part)
        # The travel disguise keeps its red jacket and navy patterned shirt.
        for part in parts:
            if part.bone not in (1,2,9,10,14,15):continue
            colour=part.col;ratio=colour[:,:,2]/np.maximum(colour[:,:,0],1)
            coat=(ratio>.365)&(ratio<.44)&(colour[:,:,0]>colour[:,:,1]*1.38)
            shirt=(ratio<.365)&(colour[:,:,0]>colour[:,:,1]*1.38)
            colour[coat]*=[1.10,.64,.68];colour[shirt]*=[.22,.35,1.]
    out.parent.mkdir(parents=True,exist_ok=True)
    raw,lit=out.with_suffix('.raw.glb'),out.with_suffix('.normals.glb')
    intake.write_gltf(target,parts,raw,None,{
        'author':'codex-models','status':'WIP',
        'recipe':'mod/graphics/source/models/kramer_field_family_finish.py',
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}})
    finish(raw,lit);info=ambient(lit,out,strength=.5,radius=.12)
    raw.unlink();lit.unlink()
    return info


if __name__=='__main__':
    from fs7.preview.sources import _DISCS
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('master',type=Path);ap.add_argument('name');ap.add_argument('out',type=Path)
    ap.add_argument('--travel-head',type=Path);args=ap.parse_args()
    try:print(json.dumps(build(args.master,args.name,args.out,travel_head=args.travel_head),indent=2))
    finally:_DISCS.close()
