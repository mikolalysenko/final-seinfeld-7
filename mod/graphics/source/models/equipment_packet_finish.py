"""Conserve equipped prop packets, retaining every slot and native motion.

George's paper-roll end uses coloured annuli rather than hidden cylinders;
Elaine's open purse handles use four segments. Their original colour recipes
supply one lighting bake. Other geometry and all native texture data survive.
"""
from pathlib import Path
import argparse,copy,hashlib,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'mod/graphics/source/models'))
from fs7 import intake
from fs7.fieldmodel.gltf import Gltf,Writer
from player_battle_finish import primitive
from surface_finish import corner_normals


def build(source,out):
    source,out=Path(source),Path(out);g=Gltf(source);doc=copy.deepcopy(g.doc)
    name=doc.get('extras',{}).get('fs7',{}).get('model')
    if name not in ('TIFA','BARRETT','BARRETT2','BARRETT3','BARRETT4'):raise ValueError('Expected Elaine or George')
    if 'fs7_equipment_packet_finish' in doc.get('extras',{}):raise ValueError('Start with the pre-equipment source')
    if name=='TIFA':
        from elaine_purses import design,SLOTS
        node=next(n for n in doc['nodes']if n.get('name')=='weapon00')
        x,y,z,w=node['rotation']
        rotation=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                           [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                           [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    else:
        from george_props import design,SLOTS
        rotation=np.eye(3)
    writer=Writer();intake._compact(doc,g.buffer(0),writer);changed=[];done=set()
    for slot,(kind,tier)in enumerate(SLOTS):
        if name!='TIFA'and kind!='tube':continue
        node=next(n for n in doc['nodes']if n.get('name')==f'weapon{slot:02}_mesh')
        mi=node['mesh'];changed.append(slot)
        if mi in done:continue
        done.add(mi);tri,col=design(kind,tier,compact=True);pos=(tri@rotation).reshape(-1,3)
        rgb=intake.srgb_to_linear(col.reshape(-1,3)/255)
        attrs={'POSITION':pos,'NORMAL':corner_normals(pos),'COLOR_0':np.c_[rgb,np.ones(len(rgb))]}
        material=doc['meshes'][mi]['primitives'][0]['material']
        doc['meshes'][mi]['primitives']=[primitive(writer,attrs,material)]
    doc.setdefault('extras',{})['fs7_equipment_packet_finish']={
        'recipe':'mod/graphics/source/models/equipment_packet_finish.py',
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'slots':changed,
        'directional_bakes':1,'body_unchanged':True,'slot_transforms_and_animations_unchanged':True,'status':'WIP'}
    for k,v in doc.items():
        if k not in ('buffers','bufferViews','accessors'):writer.doc[k]=v
    compact=Writer();intake._compact(writer.doc,bytes(writer.bin),compact)
    for k,v in writer.doc.items():
        if k not in ('buffers','bufferViews','accessors'):compact.doc[k]=v
    compact.save(out)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('source',type=Path);ap.add_argument('out',type=Path)
    args=ap.parse_args();build(args.source,args.out)
