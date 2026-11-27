"""Conserve Kramer's battle jacket packets without touching his rig or motion.

Apply once to the installed r05 source. The jacket and trousers are rebuilt: the face,
books, articulated hem, other vertex shading and animation buffers survive.
The new closed jacket has planned colour columns and one directional/AO bake.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'mod/graphics/source/models'))
from fs7 import intake
from fs7.fieldmodel.gltf import Gltf, Writer
from elaine_combat import mesh, paint, conform_edges, loft
from george_combat import facial_wedge
from player_battle_finish import primitive
from surface_finish import corner_normals
from vertex_ambient import obscurance


def jacket():
    specs = [(-.15,.172,.120,-.014,.020),(.02,.157,.110,0,.005),
             (.19,.200,.120,0,0),(.28,.222,.105,0,0),(.35,.105,.078,0,0)]
    vertices, triangles, colours = [], [], []
    coat, shirt, lapel = np.array([130.,82.,51.]), np.array([218.,139.,74.]), np.array([130.,82.,51.])*.78
    fronts, backs = [], []
    for y,rx,rz,cx,cz in specs:
        opening = .035+(y+.15)/.5*.035
        edge = rx*np.sqrt(.5)
        outer = min(edge*.95, opening+.035)
        front = [[cx+x,y,cz+z] for x,z in [(-edge,rz*np.sqrt(.5)),(-outer,rz),
                 (-opening,rz),(opening,rz),(outer,rz),(edge,rz*np.sqrt(.5))]]
        back = [[cx+x,y,cz+z] for x,z in [(rx,0),(edge,-rz*np.sqrt(.5)),(0,-rz),
                 (-edge,-rz*np.sqrt(.5)),(-rx,0)]]
        fronts.append(front);backs.append(back)
        vertices.extend(front+back)
    def quad(a,b,c,d,col):
        triangles.extend([(a,b,c),(a,c,d)]);colours.extend([col,col])
    for row in range(4):
        for j in range(11):
            a=row*11+j;b=row*11+(j+1)%11
            col = shirt if j==2 else lapel if j in (1,3) else coat
            quad(a,b,b+11,a+11,col)
    for row in (0,4):
        centre = len(vertices);vertices.append(np.mean(np.asarray(fronts[row]+backs[row]),axis=0))
        for j in range(11):
            triangles.append((centre,row*11+j,row*11+(j+1)%11));colours.append(shirt if row else coat)
    parts=[];p=mesh(2,vertices,triangles,coat,parts);p.col=np.repeat(np.asarray(colours)[:,None],3,axis=1)
    # Correct every face against its local ring centre, including closed caps.
    for i,t in enumerate(p.pos):
        direction=t.mean(0)-np.array([0,.1,0]);direction[1]=0
        if np.ptp(t[:,1])<1e-8:direction=np.array([0,1 if t[0,1]>.1 else -1,0])
        if np.cross(t[1]-t[0],t[2]-t[0])@direction<0:p.pos[i]=t[[0,2,1]]
    # Stencil only the shirt cells; no cuts propagate across the jacket body.
    choose=np.all(p.col==shirt,axis=(1,2)) & (p.pos[:,:,2].mean(1)>.04)
    panel=intake.Part(2,p.pos[choose].copy(),p.col[choose].copy(),None,'ff7_color')
    for x,y in [(-.025,.15),(.027,.095),(-.018,.025),(.019,-.05)]:
        paint(panel,[(x-.012,y),(x,y+.016),(x+.012,y),(x,y-.016)],[104,100,53])
    p.pos=np.concatenate([p.pos[~choose],panel.pos]);p.col=np.concatenate([p.col[~choose],panel.col])
    conform_edges(p)
    y=p.pos[:,:,1];x=p.pos[:,:,0]
    fold=.18*np.exp(-((y+.14)/.045)**2)+.14*np.exp(-((y-.18)/.055)**2)*(np.abs(x)>.09)
    flank=.15*np.clip((np.abs(x)-.09)/.08,0,1)
    p.col*=np.clip(1-fold-flank,.52,1)[:,:,None]
    return p


def build(source, out):
    source,out=Path(source),Path(out);g=Gltf(source);doc=copy.deepcopy(g.doc)
    if doc.get('extras',{}).get('fs7',{}).get('model')!='YUFI':raise ValueError('Expected Kramer YUFI')
    if 'fs7_packet_finish' in doc.get('extras',{}):raise ValueError('Use the frozen r05 source')
    ref=intake.load_reference(intake.resolve('battle-YUFI'))
    lengths,_,_=intake.input_lengths(intake.read_scene(source),ref);intake.reproportion(ref,lengths)
    worlds,_=intake.node_worlds(doc)
    M=ref.bones[2];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
    p=jacket();p.pos=p.pos*.84@axes.T+ref.joint(2);parts=[p]
    pants=np.array([223.,209.,177.])
    for thigh,shin,foot in [(21,22,23),(27,28,29)]:
        for bone,start,end,r0,r1 in [(thigh,ref.joint(thigh),ref.joint(shin),.098,.081),
                                    (shin,ref.joint(shin),ref.joint(foot),.082,.078)]:
            d=end-start;upper=bone==thigh
            q=loft(bone,[start+d*(.08 if upper else -.04),start+d*.89,end+d*.04],
                   [(r0*.84*(.75 if upper else 1),r0*.84*(.70 if upper else .93)),
                    (r1*.84*.94,r1*.84*.87),(r1*.84,r1*.84*.92)],pants,parts,6)
            t=((q.pos-start)@d)/np.dot(d,d)
            q.col*=(1-.23*np.exp(-((t-.89)/.09)**2)-.14*np.exp(-((t-.36)/.13)**2))[:,:,None]
        facial_wedge(thigh,ref.joint(shin),np.array([.073,.073,.073])*.84,pants*.88,parts)
    w=Writer();intake._compact(doc,g.buffer(0),w)
    bones=sorted({p.bone for p in parts})
    for bone in bones:
        ni,node=next((i,n)for i,n in enumerate(doc['nodes'])if n.get('name')==f'bone{bone:02}_mesh')
        selected=[p for p in parts if p.bone==bone]
        world=np.concatenate([p.pos for p in selected]);col=np.concatenate([p.col for p in selected])
        normals=corner_normals(world.reshape(-1,3)).reshape(-1,3,3)
        light=intake.LIGHT/np.linalg.norm(intake.LIGHT);key=np.maximum(0,normals@light)
        rim=np.maximum(0,normals@np.array([-.65,.30,-.70]))
        col*=(.46+.48*key+.06*rim)[:,:,None]
        inv=np.linalg.inv(worlds[ni]);pos=(world@inv[:3,:3].T+inv[:3,3]).reshape(-1,3)
        normals=corner_normals(pos,crease=65)
        ao=obscurance(pos,normals,pos.reshape(-1,3,3),radius=.08,samples=32)
        factors=1-.5*np.clip(ao,0,.75)
        rgb=intake.srgb_to_linear(np.clip(col.reshape(-1,3)/255*factors[:,None],0,1))
        attrs={'POSITION':pos,'NORMAL':normals,'COLOR_0':np.c_[rgb,np.ones(len(rgb))]}
        old=doc['meshes'][node['mesh']]['primitives']
        assert len(old)==1 and 'TEXCOORD_0' not in old[0]['attributes']
        doc['meshes'][node['mesh']]['primitives']=[primitive(w,attrs,old[0]['material'])]
    doc.setdefault('extras',{})['fs7_packet_finish']={'recipe':'mod/graphics/source/models/party_packet_finish.py',
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'bones':bones,
        'directional_bakes':1,'ambient':{'strength':.5,'radius':.08,'samples':32},
        'retained_shading':'all other bones unchanged','status':'WIP'}
    for k,v in doc.items():
        if k not in ('buffers','bufferViews','accessors'):w.doc[k]=v
    compact=Writer();intake._compact(w.doc,bytes(w.bin),compact)
    for k,v in w.doc.items():
        if k not in ('buffers','bufferViews','accessors'):compact.doc[k]=v
    compact.save(out)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('source',type=Path);ap.add_argument('out',type=Path)
    args=ap.parse_args();build(args.source,args.out)
