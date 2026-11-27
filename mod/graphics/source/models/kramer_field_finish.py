"""Kramer adult field wardrobe on the taller native YUFI rig.

Promoted from the independently verified T156 body study. Start with the
frozen unoccluded master; native eye panels and foot shapes are retained.
The field has painted folds and one local AO pass, with dynamic map lighting.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'mod/graphics/source/models'))
from fs7 import intake
from fs7.fieldmodel.gltf import Gltf
from jerry_field_finish import scene_parts,integrated_lapels
from elaine_combat import loft,transform,mesh,ball,paint,conform_edges
from surface_finish import finish
from vertex_ambient import build as ambient
COAT=np.array([130.,82,51]);SHIRT=np.array([218.,139,74]);PANTS=np.array([223.,209,177]);SKIN=np.array([238.,184,142]);SHOES=np.array([86.,53,32])


def curl_shell(part, origin):
    """Replace only the old hair shell; keep eyes, face and brows untouched.

    Six inset curl cells share the shell's boundary vertices. Their 24 new
    positions fit below the native 255-position head limit.
    """
    old=[];rings=[];n=16
    for row,(fraction,radius) in enumerate([(0,1),(.18,1.08),(.4,1.13),(.62,1.12),(.82,.9),(1,.42)]):
        before=[];after=[]
        for i in range(n):
            theta=i*2*np.pi/n
            base_y=.335+.1*max(0,np.sin(theta))+.085*min(0,np.sin(theta))
            lobes=1 if row==0 else 1+.15*np.cos(4*theta+np.pi*row)
            y=base_y*(1-fraction)+.685*fraction
            if row:y+=.025*np.sin(4*theta+.8*row)
            before.append([np.cos(theta)*.18*radius*lobes,y,-.04*fraction+np.sin(theta)*.15*radius*lobes])
            rounded=[1,1.09,1.12,1.10,.94,.63][row]
            curl=1 if row==0 else 1+.075*np.cos(6*theta+.65*row)+.035*np.sin(3*theta+row)
            y=base_y*(1-fraction)+.682*fraction
            if row:y+=.016*np.sin(6*theta+.7*row)
            after.append([np.cos(theta)*.18*rounded*curl,y,-.035*fraction+np.sin(theta)*.15*rounded*curl])
        old.extend(before);rings.append(np.array(after))
    q=part.pos-origin
    distance=np.linalg.norm(q[:,:,None,:]-np.asarray(old)[None,None,:,:],axis=3).min(2)
    remove=(distance<1e-6).all(1)
    if int(remove.sum())!=174:raise ValueError('Frozen Kramer hair shell does not match')
    vertices=list(np.concatenate(rings));faces=[];colours=[np.array([84.,52,34]) for _ in vertices]
    curl_cells={(1,2),(1,5),(2,1),(2,4),(3,2),(3,5)}
    for row in range(5):
        for i in range(n):
            ids=[row*n+i,row*n+(i+1)%n,(row+1)*n+(i+1)%n,(row+1)*n+i]
            if (row,i) not in curl_cells:
                faces.extend([(ids[0],ids[1],ids[2]),(ids[0],ids[2],ids[3])]);continue
            quad=np.asarray([vertices[j] for j in ids]);centre=quad.mean(0)
            outward=np.array([centre[0],.035,centre[2]+.035*row/5]);outward/=np.linalg.norm(outward)
            inner=centre+(quad-centre)*.48+outward*.023
            k=len(vertices);vertices.extend(inner)
            colours.extend(np.array([84.,52,34])*v for v in [.88,1.08,1.12,.94])
            for edge in range(4):
                a,b=ids[edge],ids[(edge+1)%4];c,d=k+edge,k+(edge+1)%4
                faces.extend([(a,b,d),(a,d,c)])
            faces.extend([(k,k+1,k+2),(k,k+2,k+3)])
    faces.extend([(5*n,5*n+i,5*n+i+1) for i in range(1,n-1)])
    triangles=np.asarray(vertices)[faces];colours=np.asarray(colours)[faces]
    volume=np.einsum('ij,ij->i',triangles[:,0],np.cross(triangles[:,1],triangles[:,2])).sum()
    if volume<0:triangles,colours=triangles[:,[0,2,1]],colours[:,[0,2,1]]
    part.pos=np.concatenate([part.pos[~remove],triangles+origin])
    part.col=np.concatenate([part.col[~remove],colours])


def build(source,out,*,unoccluded=None,refine_hair=True):
    source,out=Path(source),Path(out)
    if 'fs7_vertex_ambient' in Gltf(source).doc.get('extras',{}):
        raise ValueError('Start from the frozen unoccluded Kramer master')
    out.parent.mkdir(parents=True,exist_ok=True)
    raw,painted=out.with_suffix('.raw.glb'),out.with_suffix('.paint.glb')
    ref=intake.load_reference(intake.resolve('field-YUFI'));s=intake.read_scene(source);lengths,_,_=intake.input_lengths(s,ref)
    lengths.update({2:-145,3:-172,18:-48,19:-200,20:-198,22:-48,23:-200,24:-198,10:-110,15:-110,7:-130,12:-130})
    intake.reproportion(ref,lengths);J=ref.joint;parts=[]
    for old in scene_parts(source):
     b=old.bone
     if b not in (3,20,24):continue
     joint=s.skeleton.bone_numbers()[b];M0=s.skeleton.world[joint];M1=ref.bones[b]
     if b==3 and old.uv is None and refine_hair:curl_shell(old,M0[:3,3]+[0,-.025,0])
     q=(old.pos-M0[:3,3])@M0[:3,:3]
     if b==3:
      q*=.90
      old.pos=q@M1[:3,:3].T+M1[:3,3]
      if old.uv is None:
       col=old.col.mean(1);hair=(col[:,0]<120)&(col[:,1]<100);skin=col[:,0]>180
       x,y,z=np.moveaxis(old.pos-J(3),-1,0)
       theta=np.arctan2(z,x)
       shade=.72+.25*np.sin(np.pi*np.clip((y-.22)/.39,0,1))+.08*np.cos(theta*4+y*21)
       old.col[hair]*=np.clip(shade[hair],.52,1.06)[:,:,None]
       cheek=1-.12*np.clip(abs(x)/.15,0,1)-.14*np.exp(-((y-.10)/.055)**2)
       old.col[skin]*=cheek[skin,:,None]
     else:
      old.pos=q@M1[:3,:3].T+M1[:3,3];old.col[:]=SHOES
     parts.append(old)
    # Closed jacket, patterned shirt and lapels share a planned surface.
    M=ref.bones[2];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
    dummy=intake.Part(2,np.array([[[-.255,0,0],[.255,0,0],[0,.3,.12]]])@axes.T+J(2),np.zeros((1,3,3)),None,'vertex colour')
    chest=integrated_lapels(dummy,ref)
    for old,new in [([57,47,52],COAT),([81,69,73],COAT*.75),([118,153,186],SHIRT),([150,179,205],SHIRT*1.12)]:
     take=np.max(abs(chest.col-np.array(old)),axis=2)<.1;chest.col[take]=new
    q=(chest.pos-J(2))@axes
    # Widen the patterned shirt opening while retaining all shared cap vertices.
    for yrow in np.unique(np.round(q[:,:,1],8)):
     mask=np.isclose(q[:,:,1],yrow);x=q[:,:,0];a=np.abs(x[mask]);w=a.max()
     x[mask]=np.sign(x[mask])*np.interp(a,[0,min(.045,w*.45),w],[0,min(.073,w*.70),w])
    local_chest=intake.Part(2,q,chest.col,None,'vertex colour')
    for x,y in [(-.026,.14),(.025,.07),(-.020,-.025)]:
     paint(local_chest,[(x-.014,y),(x,y+.022),(x+.014,y),(x,y-.022)],[109,101,55])
    conform_edges(local_chest)
    chest.pos=local_chest.pos@axes.T+J(2);chest.col=local_chest.col
    q=local_chest.pos;x,y,z=np.moveaxis(q,-1,0)
    chest.col*=(1-.20*np.exp(-((y+.13)/.05)**2)-.13*np.clip(abs(x)/.26,0,1))[:,:,None];parts.append(chest)
    # Lower torso and trouser seat follow the pelvis.
    M=ref.bones[1];ax=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]]);local=[]
    loft(1,[[0,-.06,0],[0,.09,0],[0,.18,0]],[(.145,.10),(.15,.108),(.15,.10)],PANTS,local,6,([1,0,0],[0,0,1]))
    loft(1,[[0,.12,0],[0,.16,0]],[(.157,.112),(.157,.112)],SHOES,local,6,([1,0,0],[0,0,1]));parts.extend(transform(t,J(1),ax)for t in local)
    for upper,fore,hand,handbone in [(9,10,11,10),(14,15,16,16)]:
     for b,a,c,ra,rc in [(upper,J(upper),J(fore),.100,.078),(fore,J(fore),J(hand),.080,.065)]:
      d=c-a;rows=[-.055,.28,.72,1.04];radii=[(ra,ra*.9),(ra*.96,ra*.88),(rc*1.10,rc), (rc,rc*.9)]
      if b==upper:rows.insert(0,-.15);radii.insert(0,(.035,.035))
      sleeve=loft(b,[a+d*t for t in rows],radii,COAT,parts,6);t=(sleeve.pos-a)@d/(d@d);sleeve.col*=(1-.22*np.exp(-((t-.72)/.10)**2))[:,:,None]
     # A compact closed mitten aligned with the wrist; no former armoured cuff.
     d=J(hand)-J(fore);d/=np.linalg.norm(d)
     loft(handbone,[J(hand)-d*.025,J(hand)+d*.070],[(.060,.045),(.052,.040)],SKIN,parts,6)
    for thigh,shin,foot in [(18,19,20),(22,23,24)]:
     for b,a,c,ra,rc in [(thigh,J(thigh),J(shin),.092,.077),(shin,J(shin),J(foot),.078,.076)]:
      d=c-a;cloth=loft(b,[a+d*t for t in [-.04,.35,.76,1.04]],[(ra,ra*.95),(ra*.97,ra*.92),(rc*1.06,rc*.98),(rc,rc*.92)],PANTS,parts,6)
      t=(cloth.pos-a)@d/(d@d);cloth.col*=(1-.18*np.exp(-((t-.76)/.10)**2)-.12*np.exp(-((t-.03)/.1)**2))[:,:,None]
     # Overlap the rigid knee ends; keep a compact volume at the native pivot.
     ball(thigh,J(shin),[.071]*3,PANTS*.85,parts,6)
    for part in parts:
     if part.uv is None:part.material='vertex colour'
    intake.write_gltf(ref,parts,raw,None,{'author':'codex-models','status':'WIP','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'recipe':'mod/graphics/source/models/kramer_field_finish.py'})
    finish(raw,painted)
    if unoccluded is not None:
     import shutil
     shutil.copyfile(painted,unoccluded)
    info=ambient(painted,out,strength=.5,radius=.12)
    raw.unlink();painted.unlink()
    return info


if __name__=='__main__':
    from fs7.preview.sources import _DISCS
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path);ap.add_argument('out',type=Path)
    ap.add_argument('--unoccluded',type=Path)
    ap.add_argument('--keep-hair',action='store_true')
    args=ap.parse_args()
    try:print(json.dumps(build(args.source,args.out,unoccluded=args.unoccluded,refine_hair=not args.keep_hair),indent=2))
    finally:_DISCS.close()
