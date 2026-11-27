"""Kramer's rebuilt adult proportions, tailored cloth and painted vertex shading.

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

COAT=np.array([130,82,51.]); SHIRT=np.array([218,139,74.]); PANTS=np.array([223,209,177.])
SHOES=np.array([86,53,32.]); SKIN=np.array([237,183,143.]); HAIR=np.array([66,35,21.])


def inside(points,triangles):
    ray=np.array([.831,.373,.412]);ray/=np.linalg.norm(ray)
    e1=triangles[:,1]-triangles[:,0];e2=triangles[:,2]-triangles[:,0]
    h=np.cross(ray,e2);det=np.einsum('ij,ij->i',e1,h)
    inv=np.divide(1.,det,out=np.zeros_like(det),where=np.abs(det)>1e-9)
    d=points[:,None]-triangles[None,:,0];u=np.einsum('ptj,tj->pt',d,h)*inv
    q=np.cross(d,e1);v=np.einsum('ptj,j->pt',q,ray)*inv
    t=np.einsum('ptj,tj->pt',q,e2)*inv
    hit=(np.abs(det)>1e-9)&(u>1e-7)&(v>1e-7)&(u+v<1-1e-7)&(t>.003)
    return hit.sum(1)%2==1


def paint_face(part,outline,colour):
    front=part.pos[:,:,2].mean(1)>.025
    patch=intake.Part(part.bone,part.pos[front].copy(),part.col[front].copy(),None,part.material)
    paint(patch,outline,colour)
    part.pos=np.concatenate([part.pos[~front],patch.pos]);part.col=np.concatenate([part.col[~front],patch.col])


def head(ref,parts):
    bone=3;M=ref.bones[bone];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
    local=[]
    loft(bone,[[0,-.045,-.01],[0,.055,0]],[(.054,.051),(.058,.054)],SKIN,local,8,([1,0,0],[0,0,1]))
    rings=[(.025,.083,.085),(.075,.093,.105),(.145,.110,.113),(.225,.119,.112),(.295,.112,.104),(.345,.085,.080)]
    skull=loft(bone,[[0,y,.014]for y,x,z in rings],[(x,z)for y,x,z in rings],SKIN,local,10,([1,0,0],[0,0,1]))
    paint_face(skull,[(-.044,.098),(.043,.102),(.028,.087),(-.029,.082)],[125,65,45])
    paint_face(skull,[(-.029,.097),(.032,.1),(.024,.093),(-.023,.088)],[234,217,185])
    eyes=[]
    for sign in [-1,1]:
        x0,x1=sorted([sign*.017,sign*.099])
        e=eye_panel(skull,np.zeros(3),np.eye(3),1,(x0,.179,x1,.244),uv_rect=(8/176,29/64,58/176,57/64),mirror=sign>0,offset=.006,front_z=.04)
        e.material='ff7_tex_pal0';eyes.append(e)
        c=np.array([sign*.119,.185,-.001])
        ear=[c+[sign*.020,0,0],c+[-sign*.005,0,0],c+[0,.036,0],c+[0,0,.024],c+[0,-.034,0],c+[0,0,-.022]]
        mesh(bone,ear,[(0,2,3),(0,3,4),(0,4,5),(0,5,2),(1,3,2),(1,4,3),(1,5,4),(1,2,5)]
             if sign>0 else [(0,3,2),(0,4,3),(0,5,4),(0,2,5),(1,2,3),(1,3,4),(1,4,5),(1,5,2)],SKIN*.92,local)
        # Heavy raised brows and a narrow sideburn frame the native anime eyes.
        brow=[[sign*.022,.272,.121],[sign*.067,.287,.119],[sign*.107,.273,.095],
              [sign*.101,.287,.094],[sign*.065,.302,.116],[sign*.023,.287,.119]]
        mesh(bone,brow,[(0,1,4),(0,4,5),(1,2,3),(1,3,4)] if sign>0 else
             [(0,4,1),(0,5,4),(1,3,2),(1,4,3)],HAIR,local)
        mesh(bone,[[sign*.106,.271,.060],[sign*.126,.263,.035],
                   [sign*.123,.166,.028],[sign*.110,.170,.065]],
             [(0,1,2),(0,2,3)] if sign>0 else [(0,2,1),(0,3,2)],HAIR*.78,local)
    # A long bridge and pointed tip, with two small underside planes.
    mesh(bone,[[-.014,.225,.121],[.014,.225,.121],[0,.146,.177],[-.026,.142,.116],[.026,.142,.116],[0,.129,.128]],
         [(0,2,1),(0,3,2),(1,2,4),(2,3,5),(2,5,4)],SKIN,local)
    conform_edges(skull)
    # A broad pompadour cap with a lifted front hairline and lower rear edge.
    rings=[]
    for y,rx,rz,cz in [(.275,.123,.108,-.012),(.37,.145,.135,-.016),(.44,.125,.122,-.025),(.48,.074,.075,-.036)]:
        a=np.arange(10)*2*np.pi/10
        yy=np.full(10,y)
        if y<.28: yy+=np.sin(a)*.087
        rings.append(np.column_stack([np.cos(a)*rx,yy,np.sin(a)*rz+cz]))
    hair_start=len(local)
    ring_mesh(bone,rings,HAIR,local)
    # Swept locks use a few deliberate rings, not dense tessellated spheres.
    for i,(x,y,z,rx,rz) in enumerate([(-.09,.384,.025,.056,.060),(-.025,.427,.042,.056,.061),(.046,.411,.051,.057,.064),(.105,.366,.001,.053,.060),(-.075,.35,-.105,.059,.055),(.052,.373,-.111,.06,.055)]):
        y+=.065
        lock=loft(bone,[[x,y-.035,z],[x,y+.018,z+.005],[x-.018,y+.064,z-.028]],[(rx*.93,rz*.9),(rx,rz),(.012,.015)],HAIR*(.94+.035*(i%3)),local,6,([1,0,0],[0,0,1]))
        t=np.clip((lock.pos[:,:,1]-(y-.035))/.099,0,1)
        lock.col*=(.58+.55*np.sin(np.pi*t))[:,:,None]
    # Remove fully enclosed hair faces; intersections and silhouette triangles survive.
    hair_parts=local[hair_start:]
    occluders=[piece.pos.copy() for piece in hair_parts]
    for i,piece in enumerate(hair_parts):
        keep=np.ones(len(piece.pos),bool)
        samples=np.concatenate([piece.pos,piece.pos.mean(1)[:,None]],axis=1)
        for j,other in enumerate(occluders):
            if i==j:continue
            keep &= ~inside(samples.reshape(-1,3),other).reshape(-1,4).all(1)
        piece.pos,piece.col=piece.pos[keep],piece.col[keep]
    for p in local+eyes:parts.append(transform(p,ref.joint(bone),axes))


def build(source,out):
    source=Path(source);out=Path(out)
    doc,_=templates._read_glb(source)
    if doc.get('extras',{}).get('fs7',{}).get('model')!='YUFI':raise ValueError('Expected a YUFI source')
    ref=intake.load_reference(intake.resolve('battle-YUFI'));scene=intake.read_scene(source)
    lengths,_,_=intake.input_lengths(scene,ref)
    # Adult balance: longer ribcage and forearms, less exaggerated thigh/shin lengths.
    lengths.update({1:-128,2:-180,7:-155,8:-35,15:-155,16:-35,9:-158,10:-146,17:-158,18:-146,21:-270,22:-285,27:-270,28:-285})
    intake.reproportion(ref,lengths);J=ref.joint;parts=[]
    # Original hands and articulated feet remain on their true animation pivots.
    for bone in [12,19,23,25,29,31]:
        joint=scene.skeleton.bone_numbers()[bone];take=scene.tris.joint[:,0]==joint
        M0=scene.skeleton.world[joint];M1=ref.bones[bone]
        delta=M1@np.linalg.inv(M0)
        pos=scene.tris.pos[take]@delta[:3,:3].T+delta[:3,3];col=np.broadcast_to(SHOES if bone in [23,25,29,31]else SKIN,pos.shape).copy()
        if bone in [23,25,29,31]:
            # Broaden the narrow original shoes, preserving their contact height.
            M=ref.bones[bone];loc=(pos-J(bone))@M[:3,:3];loc[:,:,0]*=1.25;pos=loc@M[:3,:3].T+J(bone)
        parts.append(intake.Part(bone,pos,col,None,'ff7_color'))
    local=[];M=ref.bones[2];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
    p=loft(2,[[-.014,-.15,.020],[0,.02,.005],[0,.19,0],[0,.28,0],[0,.35,0]],[(.172,.120),(.157,.110),(.200,.120),(.222,.105),(.105,.078)],COAT,local,8,([1,0,0],[0,0,1]))
    paint(p,[(-.070,.35),(.070,.35),(.035,-.15),(-.035,-.15)],SHIRT)
    for sign in [-1,1]:
        paint(p,[(sign*.067,.33),(sign*.131,.22),(sign*.052,.04),(sign*.035,.085)],COAT*.78)
    # Sparse woven geometric motifs keep the shirt readable at native resolution.
    for x,y in [(-.025,.15),(.027,.095),(-.018,.025),(.019,-.05)]:
        paint(p,[(x-.012,y),(x,y+.016),(x+.012,y),(x,y-.016)],[104,100,53])
    # Broad vertex-painted coat folds, hem contact and warm/cool fabric planes.
    y=p.pos[:,:,1];x=p.pos[:,:,0];z=p.pos[:,:,2]
    fold=.18*np.exp(-((y+.14)/.045)**2)+.14*np.exp(-((y-.18)/.055)**2)*(np.abs(x)>.09)
    hem=.20*np.clip((-.24-y)/.07,0,1)
    flank=.15*np.clip((np.abs(x)-.09)/.08,0,1)
    p.col*=np.clip(1-fold-hem-flank,.52,1)[:,:,None]
    conform_edges(p);parts.extend(transform(p,J(2),axes)for p in local)
    # The hem follows the pelvis rather than the ribcage. Its closed upper
    # overlap remains inside the chest as the native rig bends at the waist.
    local=[];M=ref.bones[1];hip_axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
    hem=loft(1,[[0,-.08,0],[0,.04,0],[0,.17,0]],
             [(.181,.126),(.179,.125),(.166,.116)],COAT,local,8,([1,0,0],[0,0,1]))
    hem.col*=(.72+.15*np.clip((hem.pos[:,:,1]+.08)/.25,0,1))[:,:,None]
    parts.extend(transform(p,J(1),hip_axes)for p in local)
    local=[];M=ref.bones[1];ax=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
    loft(1,[[0,-.08,0],[0,.03,0]],[(.140,.094),(.125,.086)],PANTS,local,8,([1,0,0],[0,0,1]));parts.extend(transform(p,J(1),ax)for p in local)
    for a,b,h in [(9,10,12),(17,18,19)]:
        for bone,start,end,r0,r1 in [(a,J(a),J(b),.075,.061),(b,J(b),J(h),.063,.05)]:
            d=end-start
            centres=[start-d*.045,start+d*.38,start+d*.73,end+d*.02]
            radii=[(r0,r0*.9),(r0*.94,r0*.88),(r1*1.10,r1*.94),(r1,r1*.9)]
            if bone==a:
                centres.insert(0,start-d*.18);radii.insert(0,(r0*.28,r0*.25))
            cloth=loft(bone,centres,radii,COAT,parts,6)
            t=((cloth.pos-start)@d)/np.dot(d,d)
            shade=1-.22*np.exp(-((t-.73)/.10)**2)-.15*np.exp(-((t-1)/.08)**2)
            cloth.col*=shade[:,:,None]
    for a,b,f in [(21,22,23),(27,28,29)]:
        for bone,start,end,r0,r1 in [(a,J(a),J(b),.098,.081),(b,J(b),J(f),.082,.078)]:
            d=end-start
            upper=bone==a
            cloth=loft(bone,[start+d*(.08 if upper else -.04),start+d*.36,start+d*.70,start+d*.89,end+d*.04],
                 [(r0*(.75 if upper else 1),r0*(.70 if upper else .93)),(r0*.97,r0*.92),(r1*1.05,r1*.96),(r1*.94,r1*.87),(r1,r1*.92)],PANTS,parts,6)
            t=((cloth.pos-start)@d)/np.dot(d,d)
            shade=1-.23*np.exp(-((t-.89)/.09)**2)-.14*np.exp(-((t-.36)/.13)**2)
            cloth.col*=shade[:,:,None]
        joint=ball(a,J(b),[.073,.073,.073],PANTS,parts,6)
        joint.col*=.88
    head(ref,parts)
    # Standing removes the crouch's lost height. Scale the rebuilt anatomy as a
    # whole to remain tallest without dwarfing the other combat characters.
    old_joints={b:m[:3,3].copy() for b,m in ref.bones.items()}
    target=intake.target_model(ref.target)
    scaled={i:round(lengths.get(i,b.length)*.84) for i,b in enumerate(target.skeleton.bones)}
    intake.reproportion(ref,scaled)
    for p in parts:p.pos=(p.pos-old_joints[p.bone])*.84+ref.joint(p.bone)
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
        # One directional bake, with painted crease/contact colours above it.
        key=np.maximum(0,n@light)
        rim=np.maximum(0,n@np.array([-.65,.30,-.70]))
        joined.col*=(.46+.48*key+.06*rim)[:,:,None]
    ref.starter=source;raw=out.with_suffix('.raw.glb')
    intake.write_gltf(ref,parts,raw,None,{'author':'codex-models','concept':'CA-14-kramer','recipe':'mod/graphics/source/models/kramer_overhaul.py','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'status':'WIP'})
    doc,blob=templates._read_glb(raw)
    # The body was rebuilt from base paint; inherited finish metadata describes the old mesh.
    doc['extras'].pop('fs7_surface_finish',None)
    doc['extras'].pop('fs7_vertex_ambient',None)
    doc['extras']['fs7_kit']={'lit':True}
    templates._write_glb(raw,doc,blob)
    result=finish(raw,out);raw.unlink();return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();print(build(args.source,args.out))
