"""Kramer's original combat tailoring and native-textured head on the tall YUFI rig.

The source supplies bone lengths, animations, original TIM and equipment tracks.
Matching surface corners are welded; body colour carries a single lighting bake.
"""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'mod/graphics/source/models'))
from fs7 import intake,templates
from elaine_combat import loft,ball,mesh,ring_mesh,transform,paint,conform_edges,corner_normals,finish
from native_face_panels import eye_panel

COAT=np.array([115,71,45.]); SHIRT=np.array([211,127,65.]); PANTS=np.array([215,201,166.])
SHOES=np.array([86,53,32.]); SKIN=np.array([237,183,143.]); HAIR=np.array([83,47,27.])


def head(ref,parts):
    bone=3;M=ref.bones[bone];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
    local=[]
    loft(bone,[[0,-.05,-.01],[0,.085,0]],[(.054,.051),(.058,.054)],SKIN,local,8,([1,0,0],[0,0,1]))
    rings=[(.025,.080,.070),(.065,.092,.085),(.13,.105,.105),(.205,.120,.108),(.275,.112,.101),(.32,.075,.071)]
    skull=loft(bone,[[0,y,.014]for y,x,z in rings],[(x,z)for y,x,z in rings],SKIN,local,10,([1,0,0],[0,0,1]))
    paint(skull,[(-.044,.098),(.043,.102),(.028,.087),(-.029,.082)],[125,65,45])
    paint(skull,[(-.029,.097),(.032,.1),(.024,.093),(-.023,.088)],[234,217,185])
    eyes=[]
    for sign in [-1,1]:
        x0,x1=sorted([sign*.017,sign*.099])
        e=eye_panel(skull,np.zeros(3),np.eye(3),1,(x0,.162,x1,.253),uv_rect=(8/176,12/64,58/176,57/64),mirror=sign>0,offset=.006,front_z=.04)
        e.material='ff7_tex_pal0';eyes.append(e)
        ball(bone,[sign*.119,.164,-.001],[.022,.037,.027],SKIN,local,6)
    # A long bridge and pointed tip, with two small underside planes.
    mesh(bone,[[-.014,.225,.121],[.014,.225,.121],[0,.146,.177],[-.026,.142,.116],[.026,.142,.116],[0,.129,.128]],
         [(0,2,1),(0,3,2),(1,2,4),(2,3,5),(2,5,4)],SKIN,local)
    conform_edges(skull)
    # A broad pompadour cap with a lifted front hairline and lower rear edge.
    rings=[]
    for y,rx,rz,cz in [(.242,.123,.108,-.012),(.335,.145,.135,-.016),(.402,.125,.122,-.025),(.443,.074,.075,-.036)]:
        a=np.arange(10)*2*np.pi/10
        yy=np.full(10,y)
        if y<.25: yy+=np.sin(a)*.087
        rings.append(np.column_stack([np.cos(a)*rx,yy,np.sin(a)*rz+cz]))
    ring_mesh(bone,rings,HAIR,local)
    # Swept locks use a few deliberate rings, not dense tessellated spheres.
    for i,(x,y,z,rx,rz) in enumerate([(-.09,.384,.025,.056,.060),(-.025,.427,.042,.056,.061),(.046,.411,.051,.057,.064),(.105,.366,.001,.053,.060),(-.075,.35,-.105,.059,.055),(.052,.373,-.111,.06,.055)]):
        loft(bone,[[x,y-.035,z],[x,y+.018,z+.005],[x-.018,y+.064,z-.028]],[(rx*.93,rz*.9),(rx,rz),(.012,.015)],HAIR*(.94+.035*(i%3)),local,6,([1,0,0],[0,0,1]))
    for p in local+eyes:parts.append(transform(p,ref.joint(bone),axes))


def build(source,out):
    source=Path(source);out=Path(out)
    doc,_=templates._read_glb(source)
    if doc.get('extras',{}).get('fs7',{}).get('model')!='YUFI':raise ValueError('Expected a YUFI source')
    ref=intake.load_reference(intake.resolve('battle-YUFI'));scene=intake.read_scene(source)
    lengths,_,_=intake.input_lengths(scene,ref);intake.reproportion(ref,lengths);J=ref.joint;parts=[]
    # Original hands and articulated feet remain on their true animation pivots.
    for bone in [12,19,23,25,29,31]:
        joint=scene.skeleton.bone_numbers()[bone];take=scene.tris.joint[:,0]==joint
        pos=scene.tris.pos[take].copy();col=np.broadcast_to(SHOES if bone in [23,25,29,31]else SKIN,pos.shape).copy()
        if bone in [23,25,29,31]:
            # Broaden the narrow original shoes, preserving their contact height.
            M=ref.bones[bone];loc=(pos-J(bone))@M[:3,:3];loc[:,:,0]*=1.25;pos=loc@M[:3,:3].T+J(bone)
        parts.append(intake.Part(bone,pos,col,None,'ff7_color'))
    local=[];M=ref.bones[2];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
    p=loft(2,[[-.047,-.29,.088],[-.025,-.06,.035],[0,.17,0],[0,.245,0]],[(.186,.137),(.158,.120),(.179,.112),(.097,.073)],COAT,local,8,([1,0,0],[0,0,1]))
    paint(p,[(-.067,.27),(.067,.27),(.034,-.16),(-.034,-.16)],SHIRT)
    for sign in [-1,1]:
        paint(p,[(sign*.065,.25),(sign*.116,.16),(sign*.048,.018),(sign*.035,.05)],COAT*.78)
    # Sparse woven geometric motifs keep the shirt readable at native resolution.
    for x,y in [(-.025,.15),(.027,.095),(-.018,.025),(.019,-.05)]:
        paint(p,[(x-.012,y),(x,y+.016),(x+.012,y),(x,y-.016)],[104,100,53])
    conform_edges(p);parts.extend(transform(p,J(2),axes)for p in local)
    local=[];M=ref.bones[1];ax=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
    loft(1,[[0,-.08,0],[0,.12,0]],[(.146,.100),(.134,.096)],PANTS,local,8,([1,0,0],[0,0,1]));parts.extend(transform(p,J(1),ax)for p in local)
    for a,b,h in [(9,10,12),(17,18,19)]:
        for bone,start,end,r0,r1 in [(a,J(a),J(b),.075,.061),(b,J(b),J(h),.063,.05)]:
            d=end-start;loft(bone,[start-d*.05,start+d*.50,end+d*.015],[(r0,r0*.9),(r0*.98,r0*.9),(r1,r1*.9)],COAT,parts,6)
    for a,b,f in [(21,22,23),(27,28,29)]:
        for bone,start,end,r0,r1 in [(a,J(a),J(b),.098,.081),(b,J(b),J(f),.082,.078)]:
            d=end-start;loft(bone,[start-d*.035,start+d*.45,end+d*.035],[(r0,r0*.93),(r0*.96,r0*.92),(r1,r1*.92)],PANTS,parts,8)
        ball(a,J(b),[.083,.080,.083],PANTS,parts,8)
    head(ref,parts)
    for p in parts:
        keep=np.linalg.norm(np.cross(p.pos[:,1]-p.pos[:,0],p.pos[:,2]-p.pos[:,0]),axis=1)>1e-12
        p.pos,p.col=p.pos[keep],p.col[keep]
        if p.uv is not None:p.uv=p.uv[keep]
    parts=intake.hide_unused(ref,parts)
    for bone in sorted({p.bone for p in parts}):
        ps=[p for p in parts if p.bone==bone and p.uv is None]
        if not ps:continue
        joined=intake.Part(bone,np.concatenate([p.pos for p in ps]),np.concatenate([p.col for p in ps]),None,'ff7_color')
        conform_edges(joined)
        parts=[p for p in parts if not(p.bone==bone and p.uv is None)]+[joined]
        n=corner_normals(joined.pos.reshape(-1,3)).reshape(-1,3,3);light=intake.LIGHT/np.linalg.norm(intake.LIGHT)
        joined.col*=(.64+.36*np.maximum(0,n@light))[:,:,None]
    ref.starter=source;raw=out.with_suffix('.raw.glb')
    intake.write_gltf(ref,parts,raw,None,{'author':'codex-models','concept':'CA-14-kramer','recipe':'mod/graphics/source/models/kramer_combat.py','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'status':'WIP'})
    doc,blob=templates._read_glb(raw);doc['extras']['fs7_kit']={'lit':True};templates._write_glb(raw,doc,blob)
    result=finish(raw,out);raw.unlink();return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();print(build(args.source,args.out))
