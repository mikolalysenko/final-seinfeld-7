"""Original Newman combat greatcoat, mailbag and native-eye head on SEFIROS.

A shortened installed source supplies the rig, clips and native TIM. Original
hands and feet keep their animation pivots; matching corners are welded and
body colour receives one lighting bake. Apply newman_letter_opener.py afterward.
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


def build(source,out):
    source=Path(source);out=Path(out)
    if templates._read_glb(source)[0]['extras']['fs7']['model']!='SEFIROS':raise ValueError('Expected a shortened SEFIROS source')
    ref=intake.load_reference(intake.resolve('battle-SEFIROS'));scene=intake.read_scene(source);lengths,_,_=intake.input_lengths(scene,ref);intake.reproportion(ref,lengths);J=ref.joint;parts=[]
    COAT=np.array([48,49,70.]);SHIRT=np.array([159,175,191.]);SKIN=np.array([234,178,135.]);HAIR=np.array([60,35,23.]);BLACK=np.array([40,35,34.]);BAG=np.array([135,80,43.]);GOLD=np.array([168,125,67.]);PANTS=np.array([57,57,77.])
    M=ref.bones[1];ax=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]]);local=[]
    rings=[(-.18,.28,.21),(-.05,.34,.27),(.13,.33,.255),(.22,.28,.20),(.26,.16,.13)]
    chest=loft(1,[[0,y,.01]for y,x,z in rings],[(x,z)for y,x,z in rings],COAT,local,12,([1,0,0],[0,0,1]))
    keep=~np.all(np.isclose(chest.pos[:,:,1],.26),axis=1);chest.pos,chest.col=chest.pos[keep],chest.col[keep]
    paint(chest,[(-.09,.35),(.09,.35),(.16,-.18),(-.16,-.18)],SHIRT)
    for sign in [-1,1]:paint(chest,[(sign*.10,.34),(sign*.21,.22),(sign*.12,.12),(sign*.15,.045),(sign*.055,-.04)],COAT*1.26)
    paint(chest,[(-.24,.34),(-.19,.34),(.28,-.18),(.23,-.18)],BAG)
    parts.extend(transform(x,J(1),ax)for x in local)
    # Low-poly standing collar: an open U, with tan shirt visible at the neck.
    local=[]
    for sign in [-1,1]:
     mesh(1,[[sign*.08,.22,.14],[sign*.18,.25,.04],[sign*.19,.32,-.04],[sign*.08,.24,.07]],[(0,1,2),(0,2,3),(2,1,0),(3,2,0)],COAT*1.2,local)
    parts.extend(transform(x,J(1),ax)for x in local)
    # Articulated coat panels share a broad flared hem, retaining the three native tail pivots.
    for bone,degrees in [(28,[-45,0,45,65]),(30,[115,135,180,225]),(32,[215,245,275,315])]:
     verts=[];faces=[];local=[]
     for y,rx,rz in [(-.12,.30,.23),(-.50,.37,.28),(-.96,.43,.34)]:
      for a in np.radians(degrees):verts.append([rx*np.cos(a),y,rz*np.sin(a)-.025])
     for k in range(2):
      for i in range(3):a=k*4+i;b=a+1;faces.extend([(a,b,b+4),(a,b+4,a+4)])
     mesh(bone,verts,faces+[(c,b,a)for a,b,c in faces],COAT,local);parts.extend(transform(x,J(21),ax)for x in local)
    local=[];loft(21,[[0,-.21,-.03],[0,.03,-.03]],[(.25,.19),(.24,.18)],PANTS,local,10,([1,0,0],[0,0,1]));parts.extend(transform(x,J(21),ax)for x in local)
    for a,b,h in [(40,41,42),(45,46,47)]:
     for bone,start,end,ra,rb in [(a,J(a),J(b),.135,.115),(b,J(b),J(h),.115,.085)]:
      d=end-start;loft(bone,[start-d*.08,start+d*.48,end+d*.05],[(ra,ra),(ra*.98,ra*.98),(rb,rb)],COAT,parts,8)
     ball(a,J(b),[.115,.115,.115],COAT,parts,6)
    for a,b,f in [(23,24,25),(34,35,36)]:
     for bone,start,end,ra,rb in [(a,J(a),J(b),.15,.13),(b,J(b),J(f),.13,.11)]:
      d=end-start;loft(bone,[start-d*.05,start+d*.5,end+d*.04],[(ra,ra),(ra,ra),(rb,rb)],PANTS,parts,8)
    # Keep hands on the exact sword-grip pivots and retain articulated native feet.
    for bone in [42,47,25,26,36,37]:
     joint=scene.skeleton.bone_numbers()[bone];take=scene.tris.joint[:,0]==joint;pos=scene.tris.pos[take].copy()
     if bone in [25,26,36,37]:
      M=ref.bones[bone];v=(pos-J(bone))@M[:3,:3];v[:,:,0]*=1.45;pos=v@M[:3,:3].T+J(bone)
     parts.append(intake.Part(bone,pos,np.broadcast_to(BLACK,pos.shape).copy(),None,'ff7_color'))
    # A separate box with an overhanging flap is the leather mailbag, not a flat plate.
    def box(bone,lo,hi,color,target):
     v=[[x,y,z]for x in [lo[0],hi[0]]for y in [lo[1],hi[1]]for z in [lo[2],hi[2]]]
     return mesh(bone,v,[(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)],color,target)
    local=[];box(21,[.23,-.43,.02],[.43,-.15,.19],BAG,local);box(21,[.22,-.27,.185],[.44,-.14,.215],BAG*.85,local);box(21,[.315,-.29,.216],[.345,-.23,.223],GOLD,local);parts.extend(transform(x,J(21),ax)for x in local)
    # Head: broad cheeks and double chin, short curls, native eyes and open aviator rims.
    bone=2;M=ref.bones[bone];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]]);local=[];origin=J(bone)+axes@np.array([0,-.025,0])
    loft(bone,[[0,-.025,-.02],[0,.075,0]],[(.09,.08),(.09,.08)],SKIN,local,8,([1,0,0],[0,0,1]))
    rings=[(.015,.085,.09),(.055,.125,.115),(.11,.155,.125),(.17,.15,.119),(.23,.139,.11),(.28,.10,.083),(.30,.065,.056)]
    skull=loft(bone,[[0,y,.015]for y,x,z in rings],[(x,z)for y,x,z in rings],SKIN,local,12,([1,0,0],[0,0,1]));paint(skull,[(-.048,.095),(.042,.105),(.032,.096),(-.033,.089)],[122,66,43]);eyes=[]
    for sign in [-1,1]:
     x0,x1=sorted([sign*.026,sign*.102]);e=eye_panel(skull,np.zeros(3),np.eye(3),1,(x0,.157,x1,.195),uv_rect=(15/176,14/64,48/176,31/64),mirror=sign>0,offset=.006,front_z=.05);e.material='ff7_tex_pal0';eyes.append(e)
     ball(bone,[sign*.15,.16,.003],[.022,.035,.027],SKIN,local,6)
     paint(skull,[(sign*.022,.212),(sign*.105,.229),(sign*.105,.235),(sign*.022,.222)],HAIR)
    ball(bone,[0,.153,.151],[.035,.028,.026],SKIN,local,6)
    # Colour-cut the actual scalp so no second hair cap overlaps skin triangles.
    from jerry_combat_shared import split,triangles
    ps=[];cs=[]
    for tri,col in zip(skull.pos,skull.col):
     front,back=split(list(np.column_stack([tri,col])),np.array([0,0]),np.array([0,1]),(1,2))
     for poly,slope in [(front,.65),(back,0)]:
      above,below=split(poly,np.array([.175,0]),np.array([1,-slope]),(1,2))
      for subset,color in [(above,HAIR),(below,None)]:
       for t in triangles(subset):ps.append(t[:,:3]);cs.append(t[:,3:]if color is None else np.broadcast_to(color,t[:,:3].shape))
    skull.pos=np.array(ps);skull.col=np.array(cs)
    for x,y,z in [(-.105,.27,.065),(-.055,.296,.075),(.005,.31,.072),(.065,.29,.073),(.12,.25,.034),(-.137,.23,.008),(.095,.29,-.045),(-.065,.31,-.04)]:ball(bone,[x,y,z],[.037,.031,.035],HAIR,local,5)
    def project(v):
     out=np.array(v,float)
     for p0 in out:
      hits=[]
      for t in skull.pos:
       a=np.column_stack([t[1,:2]-t[0,:2],t[2,:2]-t[0,:2]])
       if abs(np.linalg.det(a))<1e-10:continue
       u,v=np.linalg.solve(a,p0[:2]-t[0,:2])
       if min(u,v)>=-1e-7 and u+v<=1+1e-7:hits.append(t[0,2]+u*(t[1,2]-t[0,2])+v*(t[2,2]-t[0,2]))
      p0[2]=max(hits)+.014
     return out
    for sign in [-1,1]:
     a=np.arange(8)*2*np.pi/8;v=np.concatenate([np.column_stack([sign*.067+rx*np.cos(a),.176+ry*np.sin(a),np.zeros(8)])for rx,ry in [(.05,.031),(.046,.027)]]);f=[]
     for i in range(8):j=(i+1)%8;f.extend([(i,j,j+8),(i,j+8,i+8)])
     mesh(bone,project(v),f,GOLD,local)
     outer=project([[sign*.116,.177,0]])[0];rear=np.array([sign*.151,.17,.01]);up=np.array([0,.0025,0]);mesh(bone,[outer-up,outer+up,rear+up,rear-up],[(0,1,2),(0,2,3),(2,1,0),(3,2,0)],GOLD,local)
    mesh(bone,project([[-.019,.176,0],[.019,.176,0],[.019,.181,0],[-.019,.181,0]]),[(0,1,2),(0,2,3)],GOLD,local)
    conform_edges(skull);parts.extend(transform(x,origin,axes)for x in local+eyes)
    parts=intake.hide_unused(ref,parts)
    for bone in sorted({x.bone for x in parts}):
     ps=[x for x in parts if x.bone==bone and x.uv is None]
     if not ps:continue
     joined=intake.Part(bone,np.concatenate([x.pos for x in ps]),np.concatenate([x.col for x in ps]),None,'ff7_color');parts=[x for x in parts if not(x.bone==bone and x.uv is None)]+[joined];conform_edges(joined)
     n=corner_normals(joined.pos.reshape(-1,3)).reshape(-1,3,3);light=intake.LIGHT/np.linalg.norm(intake.LIGHT);joined.col*=(.64+.36*np.maximum(0,n@light))[:,:,None]
    ref.starter=source;raw=out.with_suffix('.raw.glb');intake.write_gltf(ref,parts,raw,None,{'author':'codex-models','concept':'CA-20-newman','recipe':'mod/graphics/source/models/newman_combat.py','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'status':'WIP'});doc,blob=templates._read_glb(raw);doc['extras']['fs7_kit']={'lit':True};doc['extras'].pop('fs7_surface_finish',None);templates._write_glb(raw,doc,blob);result=finish(raw,out);raw.unlink();return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();print(build(a.source,a.out))
