"""Jerry and Elaine field heads with continuous scalp joins and native eyes.

The skull and hair share a forehead boundary. Small orbital bands carry the
engine eye textures; the remaining face is original vertex-coloured geometry.
Hair valleys, cheek planes and neck contact are painted before local AO. Native
field lighting remains dynamic. Main body geometry and native clips survive.
"""
from pathlib import Path
import argparse
import hashlib
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'mod/graphics/source/models'))
from fs7 import intake
from elaine_combat import mesh,ring_mesh,loft
from surface_finish import finish
from jerry_field_family import bones
from george_field_eyes import preserve_body_attributes
from vertex_ambient import build as ambient

def head(character,ref,compact_hair=False):
 el=character=='elaine';b=3;parts=[];skin=np.array([235,179,141.]if el else[232,181,143.]);hair=np.array([62,34,22.]if el else[63,38,26.]);lip=np.array([137,57,51.]if el else[119,65,50.])
 # Explicit facial planes: projecting chin, cheeks, separate orbital row and forehead.
 outline=np.array([[-.75,1],[-.19,1.06],[.19,1.06],[.75,1],[1,.35],[.82,-.65],[.4,-1],[-.4,-1],[-.82,-.65],[-1,.35]])
 specs=([( .026,.083,.098),(.095,.124,.125),(.177,.161,.141),(.233,.162,.133),(.307,.148,.125),(.445,.161,.140)]if el else[(.035,.106,.132),(.11,.137,.143),(.207,.162,.149),(.26,.170,.147),(.334,.171,.139),(.423,.166,.124)])
 # The scalp boundary is also the first hair ring: no floating forehead edge.
 heights=np.array([.39,.405,.425,.39,.28,.20,.18,.18,.20,.28] if el else [.402,.43,.438,.41,.31,.225,.205,.205,.225,.31])
 rings=[np.column_stack([outline[:,0]*x,np.where(np.arange(10)<4,y,heights*(y/specs[-1][0])) if row<len(specs)-1 else heights,outline[:,1]*z])for row,(y,x,z)in enumerate(specs)]
 skull=ring_mesh(b,rings,skin,parts)
 # Leave the scalp open for the matching hair boundary; retain the chin closure.
 keep=np.ones(len(skull.pos),bool);keep[101::2]=False
 skull.pos,skull.col=skull.pos[keep],skull.col[keep]
 # Existing rear skull facets are wholly under the continuous hair shell.
 mask=(skull.pos.mean(1)[:,2]<-.015)&(skull.pos[:,:,1].min(1)>.18)
 skull.col[mask]=hair*.75
 projection_surface=skull.pos.copy()
 def front(x,y,lift=.008):
  hits=[]
  for t in projection_surface:
   A=np.column_stack([t[1,:2]-t[0,:2],t[2,:2]-t[0,:2]])
   if abs(np.linalg.det(A))<1e-10:continue
   u,v=np.linalg.solve(A,np.array([x,y])-t[0,:2])
   if min(u,v)>=-1e-7 and u+v<=1+1e-7:hits.append(t[0,2]+u*(t[1,2]-t[0,2])+v*(t[2,2]-t[0,2]))
  if not hits:raise ValueError(f"Facial detail outside skull: {(x,y)}")
  return [x,y,max(hits)+lift]
 low,high=(.233,.307)if el else(.26,.334)
 keep=np.ones(len(skull.pos),bool);keep[20:26]=False;keep[60:62]=False;keep[64:66]=False
 skull.pos,skull.col=skull.pos[keep],skull.col[keep]
 for sign in [-1,1]:
  idx=[0,1]if sign<0 else[2,3]
  lower=rings[3][idx];upper=rings[4][idx]
  bands=[lower+(upper-lower)*t for t in [0,.05,.98,1]]
  for lo,hi in zip(bands,bands[1:]):
   mesh(b,np.array([lo[0],lo[1],hi[1],hi[0]]),[(0,1,2),(0,2,3)],skin,parts)
  v=np.array([bands[1][0],bands[1][1],bands[2][1],bands[2][0]])+[0,0,.004]
  faces=[(0,1,2),(0,2,3)];uv=np.array([[4/32,29/32],[27/32,29/32],[27/32,16/32],[4/32,16/32]])
  if sign>0:uv[:,0]=1+31/32-uv[:,0]
  panel=mesh(b,v,faces,[255,255,255],parts);panel.uv=uv[np.array(faces)];panel.material='eye'
  # Distinct brow attitudes: Elaine's arch; Jerry's lifted outer brow.
  brow=[(.03,high+.019),(.083,high+.035),(.119,high+.021),(.116,high+.035),(.083,high+.050),(.031,high+.033)]if el else[(.032,high+.025),(.087,high+.026),(.119,high+.038),(.116,high+.054),(.085,high+.043),(.033,high+.042)]
  v=[front(sign*x,y)for x,y in brow];f=[(0,1,4),(0,4,5),(1,2,3),(1,3,4)];mesh(b,v,f if sign>0 else[(a,c,d)for a,d,c in f],hair,parts)
  # Ears are attached wedges, with a small dark inner plane.
  x=.164 if el else.179;y=.215 if el else.273
  v=[[sign*x,y-.034,0],[sign*x,y+.034,0],[sign*(x+.025),y+.012,.020],[sign*(x+.018),y-.025,.026]]
  if el:mesh(b,v,[(0,2,1),(0,3,2)]if sign>0 else[(0,1,2),(0,2,3)],skin*.92,parts)
  else:
   c=np.array([sign*.172,.267,.045]);r=np.array([.035,.046,.030])
   v=[c+[r[0],0,0],c+[-r[0],0,0],c+[0,r[1],0],c+[0,0,r[2]],c+[0,-r[1],0],c+[0,0,-r[2]]]
   mesh(b,v,[(0,2,3),(0,3,4),(0,4,5),(0,5,2),(1,3,2),(1,4,3),(1,5,4),(1,2,5)],skin*.92,parts)
 if not el:
  for sign in [-1,1]:
   v=[front(sign*x,y,.002) for x,y in [(.145,.331),(.162,.302),(.156,.257),(.143,.270)]]
   mesh(b,v,[(0,1,2),(0,2,3)] if sign>0 else [(0,2,1),(0,3,2)],hair*.72,parts)
 # Nose bridge has a ridge and a squared tip, with visible underside planes.
 ytop=.276 if el else .314;yn=.193 if el else .224;tip=.187 if el else .225
 v=[front(-.018,ytop),front(.018,ytop),[-(.017 if el else .029),yn+.009,tip],[(.017 if el else .029),yn+.009,tip],front(-.032,yn-.012),front(.032,yn-.012),[0,yn-.021,tip-.024]]
 f=[(0,2,3),(0,3,1),(0,4,2),(1,3,5),(2,4,6),(2,6,3),(3,6,5)];nose=mesh(b,v,f,skin,parts);nose.col[4:]*=.78
 # Smaller closed smile for Elaine; Jerry's longer asymmetric upper lip and teeth.
 y=.141 if el else.171;w=.071 if el else.101
 # Retopologize one cheek strip around nested mouth loops; no floating decals.
 outer=np.array(list(rings[1][:4])+list(rings[2][:4][::-1]))
 mouthxy=[(-w*.75,y-.016),(-w*.30,y-.023),(w*.30,y-.021),(w*.8,y-.011),(w,y+.006),(w*.35,y+.002),(-w*.30,y-.004),(-w,y)]
 if not el:mouthxy=[(x,y+(yy-y)*1.55)for x,yy in mouthxy]
 mouth=np.array([front(x,yy,0)for x,yy in mouthxy])
 patch=np.concatenate([outer,mouth]);fs=[]
 for i in range(8):j=(i+1)%8;fs.extend([(i,j,j+8),(i,j+8,i+8)])
 mesh(b,patch,fs,skin,parts)
 if not el:
  ctr=np.array([0,y-.007]);inner=np.array([front(*(ctr+(np.array([x,yy])-ctr)*[.83,.64]),0)for x,yy in mouthxy])
  mesh(b,np.concatenate([mouth,inner]),fs,lip,parts)
  mesh(b,inner,[(0,i,i+1)for i in range(1,7)],[232,220,199],parts)
 else:mesh(b,mouth,[(0,i,i+1)for i in range(1,7)],lip,parts)
 # ring_mesh emits 2 triangles per cell, front cells 0..2 of its second strip.
 loft(b,[[0,-.035,0],[0,.075,.01]],[(.064,.058),(.070,.062)],skin,parts,6,([1,0,0],[0,0,1]))
 # Continuous scalp edge and rounded curl masses, with painted root valleys.
 n=10;v=[];f=[];cols=[]
 boundary=rings[-1].copy()
 if el:
  # Long side/back curls share the forehead edge and have a closed dark underside.
  for i in range(4,10):
   boundary[i,0]*=1.45;boundary[i,2]*=1.55
   boundary[i,1]=.005 if i in [4,9] else -.075+.022*np.cos(i*2.1)
  bridge=np.concatenate([rings[-1],boundary]);bf=[]
  for i in range(10):j=(i+1)%10;bf.extend([(i,j,j+10),(i,j+10,i+10)])
  mesh(b,bridge,bf,hair*.62,parts)
 rows=[(0,1),(.27,1.13),(.54,1.15),(.80,.82),(1,.22)]
 for ri,(frac,rad)in enumerate(rows):
  for i in range(n):
   x,y,z=boundary[i];theta=np.arctan2(x,z+.012)
   rx=.30 if el else .194;rz=.255 if el else .175
   target=np.array([np.sin(theta)*rx*rad, (.66 if el else .61)+.018*np.sin(theta),-.022+np.cos(theta)*rz*rad])
   blend=min(1,frac*3)
   point=np.array([x*(1-blend)+target[0]*blend,y*(1-frac)+target[1]*frac,z*(1-blend)+target[2]*blend])
   if ri:
    point[1]+=.012*np.sin(i*1.9+ri)
    if el and ri<4:
     wave=1+.13*np.cos(3*theta+ri*1.7);point[0]*=wave;point[2]=-.022+(point[2]+.022)*wave
   v.append(point)
 for row in range(len(rows)-1):
  for i in range(n):
   j=(i+1)%n;q=[row*n+i,row*n+j,(row+1)*n+j,(row+1)*n+i];c=np.asarray([v[k]for k in q]).mean(0)
   outward=np.array([c[0],.3*(c[1]-.25),c[2]+.025]);outward/=np.linalg.norm(outward)
   curl=(row,i) in {(1,0),(1,2),(1,3),(2,9),(2,5)}
   if compact_hair and not curl:
    # Battle views need the shell's outline and painted curl valleys, not
    # a separate four-triangle peak in every interior hair cell.
    shades=[.72+.30*(.5+.5*np.cos(k*1.7+(row+(j>=2))*1.2)) for j,k in enumerate([i,(i+1)%n,(i+1)%n,i])]
    f.extend([(q[0],q[1],q[2]),(q[0],q[2],q[3])])
    cols.extend([[hair*shades[k] for k in (0,1,2)],[hair*shades[k] for k in (0,2,3)]])
   elif compact_hair and (row,i) not in {(1,0),(1,2),(1,3)}:
    centre=len(v);v.append(c+outward*(.060 if el else .045))
    for a,d in zip(q,q[1:]+q[:1]):
     f.append((a,d,centre));cols.append([hair*.66,hair*.66,hair*1.40])
   elif curl:
    # A second ring rounds five defining curls without dense sphere meshes.
    inner=[]
    for index in q:
     inner.append(len(v));v.append(c+(np.asarray(v[index])-c)*.48+outward*(.041 if el else .030))
    centre=len(v);v.append(c+outward*(.060 if el else .045))
    for k in range(4):
     j=(k+1)%4
     f.extend([(q[k],q[j],inner[j]),(q[k],inner[j],inner[k]),(inner[k],inner[j],centre)])
     cols.extend([[hair*.52,hair*.52,hair*1.05],[hair*.52,hair*1.05,hair*1.05],[hair*1.05,hair*1.05,hair*1.55]])
   else:
    c+=outward*(.037 if el else .024);center=len(v);v.append(c)
    for a,d in zip(q,q[1:]+q[:1]):
     f.append((a,d,center));cols.append([hair*.59,hair*.59,hair*(1.38 if(i+row)%3 else 1.50)])
 last=(len(rows)-1)*n
 for i in range(1,n-1):f.append((last,last+i,last+i+1));cols.append([hair]*3)
 pos=np.asarray(v)[np.asarray(f)];col=np.asarray(cols)
 parts.append(intake.Part(b,pos,col,None,'vertex colour'))
 if el:
  # Open six-sided gold hoops, beside the jaw, not across the eyes.
  for sign in [-1,1]:
   a=np.arange(6)*2*np.pi/6;v=np.concatenate([np.column_stack([sign*.184+np.cos(a)*r,.15+np.sin(a)*r,np.full(6,.170)])for r in[.033,.024]])
   mesh(b,v,[(i,(i+1)%6,(i+1)%6+6)for i in range(6)]+[(i,(i+1)%6+6,i+6)for i in range(6)],[196,148,68],parts)
 # Hand-painted cheek planes, temples and neck contact; native field light
 # remains dynamic, so these are material shadows rather than a second key light.
 for part in parts:
  if part.uv is not None:continue
  mask=(part.col[:,:,0]>180)&(part.col[:,:,1]>120)&(part.col[:,:,2]>100)&(part.col[:,:,2]<190)
  x,y,z=np.moveaxis(part.pos,-1,0)
  neck=.22*np.clip((.08-y)/.09,0,1)
  temple=.14*np.clip((np.abs(x)-.105)/.07,0,1)
  eye_line=.07*np.exp(-((y-(.22 if el else .245))/.026)**2)*(np.abs(x)>.04)
  factor=1-neck-temple-eye_line
  part.col=part.col.astype(float);part.col[mask]*=factor[mask,None]
 M=ref.bones[3];ax=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
 for p in parts:
  p.pos=p.pos@ax.T+ref.joint(3)
  if p.uv is None:p.material='vertex colour'
 return parts


def build(character,source,out):
    name={'jerry':'CLOUD','elaine':'TIFA'}[character]
    source,out=Path(source),Path(out)
    scene=intake.read_scene(source);ids=bones(scene)
    ref=intake.load_reference(intake.resolve('field-'+name))
    lengths,_,_=intake.input_lengths(scene,ref)
    if lengths:intake.reproportion(ref,lengths)
    parts=[]
    for bone,mi in sorted(set(zip(ids.tolist(),scene.tris.mat.tolist()))):
        if bone==3:continue
        take=(ids==bone)&(scene.tris.mat==mi);mat=scene.materials[mi].name
        parts.append(intake.Part(bone,scene.tris.pos[take].copy(),intake.linear_to_srgb(scene.tris.col[take])*255,
                                scene.tris.uv[take].copy() if mat in ('eye','mouth') else None,mat))
    parts+=head(character,ref)
    out.parent.mkdir(parents=True,exist_ok=True)
    raw=out.with_suffix('.raw.glb');lit=out.with_suffix('.paint.glb')
    intake.write_gltf(ref,parts,raw,None,{
        'author':'codex-models','status':'WIP','character':character,
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'recipe':'mod/graphics/source/models/player_field_heads.py',
        'source':'Continuous scalp topology, fitted native eye bands and painted face/curl planes',
    })
    finish(raw,lit);preserve_body_attributes(source,lit)
    result=ambient(lit,out)
    raw.unlink();lit.unlink()
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('character',choices=['jerry','elaine'])
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args();print(build(args.character,args.source,args.out))
