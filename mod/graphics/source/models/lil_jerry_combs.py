"""Original equipped comb family; run after intake on the Lil Jerry battle GLB.

Four designs follow CA-15-lil-jerry-combs. T157's explicit bone05 attachment
keeps the stored battle clips on the head; external limit clips need review.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT/'src'))
from fs7 import intake,templates
from fs7.preview.sources import load_battle
from fs7.preview import rigs
from fs7.fieldmodel.gltf import Writer,UINT,ELEMENT_ARRAY_BUFFER
from geometry import crest,feather,oval,taper

# KERNEL weapon48..61 uses model indices0..13; slots14/15 are retained fallbacks.
# Names here identify existing equipment, not a rename of the game's item text.
SLOTS=[('Mythril Clip','bone'),('Diamond Pin','bone'),('Silver Barrette','lacquer'),
       ('Gold Barrette','lacquer'),('Adaman Clip','feather'),('Crystal Comb','champion'),
       ('Magic Comb','bone'),('Plus Barrette','lacquer'),('Centclip','feather'),
       ('Hairpin','bone'),('Seraph Comb','feather'),('Behemoth Horn','champion'),
       ('Spring Gun Clip','champion'),('Limited Moon','champion'),
       ('unused14','bone'),('unused15','champion')]
IVORY=(230,213,164);RED=(186,27,29);GOLD=(226,168,49);CREAM=(241,227,188);BLACK=(32,39,37)
PROFILE=[[0,-296,-446],[0,-305,-503],[0,-352,-495],[0,-330,-476],
         [0,-373,-456],[0,-337,-439],[0,-367,-417],[0,-315,-392]]

def design(tier):
    parts=[]
    def emit(tri,col):
        t=np.asarray(tri,float)
        t=t[np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)>1e-7]
        n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.linalg.norm(n,axis=1)[:,None]
        light=np.array([.4,-.8,-.45]);light/=np.linalg.norm(light)
        c=np.repeat(((.8+.2*np.maximum(0,n@light))[:,None]*col)[:,None,:],3,axis=1)
        parts.append((t,c))
    if tier in ('bone','lacquer','champion'):
        emit(crest(PROFILE,28 if tier=='champion' else 24),
             IVORY if tier=='bone' else RED if tier=='lacquer' else GOLD)
    if tier=='feather':
        emit(crest([[0,-297,-450],[0,-311,-503],[0,-332,-487],
                    [0,-341,-449],[0,-320,-410],[0,-306,-397]],26),RED)
        band=[[-43,-304,-420],[-40,-313,-465],[0,-322,-488],[40,-313,-465],[43,-304,-420]]
        for a,b in zip(band,band[1:]):emit(taper(a,b,[6,6],3),RED)
        for k in range(-3,4):
            a=np.array([k*3,-317,-478+k*4]);b=np.array([k*17,-392+abs(k)*6,-397+k*9])
            t=np.asarray(feather(a,b,14,normal=(k*.25,0,-1)))
            progress=(t.mean(1)-a)@(b-a)/np.dot(b-a,b-a)
            emit(t[progress<.5],CREAM);emit(t[progress>=.5],BLACK)
        for s in (-1,1):
            emit(oval([s*43,-297,-420],[9,25,25],n=5,rings=3),GOLD)
    if tier=='champion':
        for s in (-1,1):
            for z,y in [(-490,-348),(-456,-366),(-420,-360)]:
                emit(feather([s*15,-316,z+3],[s*15,y,z],7,normal=(s,0,0)),RED)
            emit(oval([s*43,-297,-420],[10,29,29],n=6,rings=3),GOLD)
            emit(oval([s*49,-297,-420],[5,17,17],n=5,rings=3),RED)
            emit(feather([s*43,-292,-415],[s*60,-260,-409],9,normal=(s,0,0)),RED)
    return np.concatenate([p[0] for p in parts]),np.concatenate([p[1] for p in parts])

def attach(path,out):
    doc,blob=templates._read_glb(Path(path))
    if any(n.get('name')=='weapon01' for n in doc['nodes']):
        raise ValueError('Use a freshly intaken Lil Jerry GLB; weapon01 already exists')
    source=next(n for n in doc['nodes'] if n.get('name')=='weapon00')
    meshnode=next(n for n in doc['nodes'] if n.get('name')=='weapon00_mesh')
    inv=np.linalg.inv(load_battle('RED13').model.poses(0)[0][-1])
    w=Writer();intake._compact(doc,blob,w)
    material=len(doc['materials'])
    doc['materials'].append({'name':'ff7_color','pbrMetallicRoughness':{'baseColorFactor':[1,1,1,1]}})
    meshes={}
    for tier in ('bone','lacquer','feather','champion'):
        t,c=design(tier)
        local=(t@inv[:3,:3].T+inv[:3,3])@rigs.C.T/512
        flat=local.reshape(-1,3)
        pos=w.accessor(flat.astype(np.float32),'VEC3',minmax=True)
        col=w.accessor(intake.srgb_to_linear(c.reshape(-1,3)/255).astype(np.float32),'VEC3')
        idx=w.accessor(np.arange(len(flat),dtype=np.uint32),'SCALAR',UINT,ELEMENT_ARRAY_BUFFER)
        mid=meshnode['mesh'] if tier=='bone' else len(doc['meshes'])
        mesh={'name':f'lil_jerry_{tier}_comb','primitives':[{'attributes':{'POSITION':pos,'COLOR_0':col},'indices':idx,'material':material}]}
        if tier=='bone':doc['meshes'][mid]=mesh
        else:doc['meshes'].append(mesh)
        meshes[tier]=mid;print(tier,len(t),'triangles')
    roots=doc['scenes'][doc.get('scene',0)]['nodes']
    for slot,(_,tier) in enumerate(SLOTS[1:],1):
        node={k:v for k,v in source.items() if k not in ('children','name')}
        node.update(name=f'weapon{slot:02}',children=[len(doc['nodes'])+1])
        roots.append(len(doc['nodes']))
        doc['nodes'].extend([node,{'name':f'weapon{slot:02}_mesh','mesh':meshes[tier]}])
    doc.setdefault('extras',{}).setdefault('fs7',{})['weapon_attachment']='bone05'
    for k in ('nodes','scenes','scene','skins','animations','meshes','materials','textures','samplers','images','extras'):
        if k in doc:w.doc[k]=doc[k]
    w.doc['asset']={'version':'2.0','generator':'FS7 original Lil Jerry equipped comb family'}
    w.save(Path(out));print('16 equipped slots ->',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('input');parser.add_argument('output');args=parser.parse_args()
    attach(args.input,args.output)
