"""Original teal audition dress on each native TIFA-DRESS skeleton."""
from pathlib import Path
import argparse,sys
import numpy as np
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/'src'))
from fs7 import intake,config
ap=argparse.ArgumentParser();ap.add_argument('--revision',default='dress-r02');ap.add_argument('--model',default='COLNE_4-05');a=ap.parse_args()
ref=intake.load_reference(intake.resolve('field-TIFA'));export_ref=intake.load_reference(intake.resolve('field-'+a.model));J=ref.joint;parts=[]
SKIN=(231,166,119);HAIR=(83,46,29);JACKET=(27,78,84);CREAM=(221,207,176);SKIRT=JACKET;TIGHTS=SKIN;BOOT=(34,31,28);DARK=(29,24,22);GOLD=(176,128,63)
def mesh(b,v,f,col,uv=None,material="vertex colour"):
 t=np.array([[v[i] for i in z] for z in f],float);n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);good=np.linalg.norm(n,axis=1)>1e-9;t=t[good];n=n[good];n/=np.linalg.norm(n,axis=1)[:,None]
 light=np.array([.3,.8,.5]);light/=np.linalg.norm(light)
 c=np.repeat(((.8+.2*np.maximum(0,n@light))[:,None]*col)[:,None,:],3,axis=1)
 parts.append(intake.Part(b,t,c if uv is None else np.full_like(c,255),uv,material))
def loft(b,centers,radii,col,n=6,axes=None,caps=True):
 cs=np.array(centers,float)
 if axes is None:
  d=cs[-1]-cs[0];d/=np.linalg.norm(d);u=np.cross(d,[0,0,1.])
  if np.linalg.norm(u)<.01:u=np.cross(d,[0,1.,0])
  u/=np.linalg.norm(u);v=np.cross(u,d)
 else:u,v=axes
 vs=[c+np.cos(k*2*np.pi/n)*rx*u+np.sin(k*2*np.pi/n)*rz*v for c,(rx,rz) in zip(cs,radii) for k in range(n)];fs=[]
 for j in range(len(cs)-1):
  for i in range(n):
   z=j*n+i;q=j*n+(i+1)%n;fs.extend([(z,z+n,q+n),(z,q+n,q)])
 if caps:
  vs.extend([cs[0],cs[-1]])
  for i in range(n):fs.extend([(len(vs)-2,i,(i+1)%n),(len(vs)-1,(len(cs)-1)*n+(i+1)%n,(len(cs)-1)*n+i)])
 mesh(b,vs,fs,col)
def oval(b,c,sc,col,n=8,lat=5,axes=None):
 c=np.array(c);axes=np.eye(3) if axes is None else axes
 ph=np.linspace(-np.pi/2,np.pi/2,lat)
 loft(b,[c+axes[:,1]*np.sin(x)*sc[1] for x in ph],[(np.cos(x)*sc[0],np.cos(x)*sc[2]) for x in ph],col,n,(axes[:,0],axes[:,2]))
def box(b,lo,hi,col):
 v=[[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]
 mesh(b,v,[(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)],col)

for upper,fore,hand,thigh,shin,foot,sign in [(8,10,11,18,19,20,1),(14,15,16,22,23,24,-1)]:
 for b,nxt,rad in [(upper,fore,.145),(fore,hand,.085)]:
  p=J(b);q=J(nxt);d=q-p
  loft(b,[p-d*.12,q+d*.08],[(rad,rad),(rad*.85,rad*.85)],JACKET,4)
  if b==fore:
   near=((parts[-1].pos.mean(1)-p)@d)/(d@d)>.75
   parts[-1].col[near]*=np.array([42,91,96])/np.array(JACKET)
 oval(hand,J(hand)+[0,-.035,.015],[.075,.08,.065],SKIN,4,3)
 for b,nxt in [(shin,foot)]:
  p=J(b);q=J(nxt);d=q-p
  loft(b,[p-d*.06,q+d*.06],[(.07,.07),(.06,.06)],TIGHTS,3)
 # Flat chunky boots; front is +Z.
 c=J(foot);lo=c+[-.09,-.09,-.065];hi=c+[.09,.01,.14]
 v=[[x,y,z] for x in [lo[0],hi[0]] for y in [lo[1],hi[1]] for z in [lo[2],hi[2]]]
 for i,pt in enumerate(v):
  if pt[1]==hi[1]:pt[0]=c[0]+(pt[0]-c[0])*.78;pt[1]-=.025 if pt[2]==hi[2] else 0
 mesh(foot,v,[(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)],BOOT)
 # Open half-wrap, both skirts meet on the centre plane.
 p=np.array([0,.72,0]);q=np.array([0,.49,.01]);n=4
 angles=np.linspace(-np.pi/2,np.pi/2,n+1)
 vs=[c+[sign*np.cos(t)*rx,0,np.sin(t)*rz] for c,(rx,rz) in [(p,(.21,.14)),(q,(.225,.16))] for t in angles]
 fs=[]
 for k in range(n):
  faces=[(k,k+n+1,k+n+2),(k,k+n+2,k+1)]
  fs.extend([(x,z,y) for x,y,z in faces] if sign==1 else faces)
 mesh(thigh,vs,fs,SKIRT)
if 9 in export_ref.meshed:oval(9,J(9),[.07,.065,.07],JACKET,4,3)
p=J(1);loft(1,[p+[0,-.08,0],p+[0,.13,0]],[(.21,.14),(.18,.12)],SKIRT,4,caps=False)
b=2;p=J(b);q=J(3);d=q-p
loft(b,[p-d*.48,p+d*.38,q],[(.235,.17),(.23,.16),(.13,.095)],JACKET,4)
mesh(b,[q+[-.075,-.01,.106],q+[0,-.09,.135],q+[.075,-.01,.106]],[(0,1,2)],SKIN)
for sign in [-1,1]:mesh(b,[q+[sign*.05,-.01,.105],q+[sign*.12,-.035,.10],p+d*.24+[sign*.035,0,.17]],[(0,1,2)],(45,98,105))
# Broad teal hip bow; shallow closed lobes and two pointed tails.
b=1;c=np.array([.15,.71,.148])
for sign in [-1,1]:
 v=[c,c+[sign*.13,.075,.025],c+[sign*.13,-.065,.025],c+[sign*.07,0,.065]]
 mesh(b,v,[(0,1,2),(0,3,1),(0,2,3),(1,3,2)],(39,102,109))
 v=[c+[sign*.025,-.025,.014],c+[sign*.075,-.035,.03],c+[sign*.09,-.19,.055],c+[sign*.035,-.16,.055]]
 mesh(b,v,[(0,2,1),(0,3,2)],(26,76,84))
mesh(b,[c+[-.018,-.026,.068],c+[.018,-.026,.068],c+[.018,.026,.068],c+[-.018,.026,.068]],[(0,1,2),(0,2,3)],(53,114,121))
# Sparse silver flashes sit on actual cloth facets, visible at PS1 resolution.
cloth=[p for p in parts if p.bone in (2,8,14,18,22) and len(p.pos)>4]
for part in cloth:
 ts=part.pos
 chosen=sorted(range(len(ts)),key=lambda i:ts[i].mean(0)[2],reverse=True)[:2]
 for k in chosen:
  t=ts[k];normal=np.cross(t[1]-t[0],t[2]-t[0]);normal/=np.linalg.norm(normal);c=t.mean(0)+normal*.003
  u=t[1]-t[0];u/=np.linalg.norm(u);v=np.cross(normal,u);r=.022
  mesh(part.bone,[c+r*u,c+r*v,c-r*u,c-r*v],[(0,1,2),(0,2,3)],(192,212,210))
b=3;M=ref.bones[b];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]]);origin=J(b);HEAD_SCALE=1.5
def H(v):return origin+axes@(np.array(v)*HEAD_SCALE)
def ball(c,sc,col,n=4,lat=4):oval(b,H(c),np.array(sc)*HEAD_SCALE,col,n,lat,axes)
ball([0,.12,.02],[.135,.17,.125],SKIN,8,5);skull=parts[-1].pos.copy();local=((skull-origin)@axes)/HEAD_SCALE;cen=local.mean(1)
mask=(cen[:,2]<.0)|((np.abs(cen[:,0])>.10)&(cen[:,1]>.20));parts[-1].col[mask]*=np.array(HAIR)/np.array(SKIN)
def face(x,y,offset=.003):
 ts=((skull-origin)@axes)/HEAD_SCALE;zs=[]
 for tri in ts:
  mat=np.column_stack([tri[1,:2]-tri[0,:2],tri[2,:2]-tri[0,:2]])
  if abs(np.linalg.det(mat))<1e-10:continue
  u,v=np.linalg.solve(mat,np.array([x,y])-tri[0,:2])
  if u>=-1e-6 and v>=-1e-6 and u+v<=1+1e-6:zs.append(tri[0,2]+u*(tri[1,2]-tri[0,2])+v*(tri[2,2]-tri[0,2]))
 return H([x,y,max(zs)+offset+.015])
# The two eye panels retain FIELD.TDB materials for the native blink swaps.
for sign in [-1,1]:
 xy=[(sign*.028,.145),(sign*.095,.145),(sign*.095,.204),(sign*.028,.204)]
 vs=[face(x,y,.004) for x,y in xy];fs=[(0,1,2),(0,2,3)]
 if sign<0:fs=[(x,z,y) for x,y,z in fs]
 uv=np.array([[2/32,29/32],[28/32,29/32],[28/32,9/32],[2/32,9/32]],float)[np.array(fs)]
 # FIELD.BIN uploads a separate right-eye image into the next 32px bank.
 uv[...,0] += sign>0
 mesh(b,vs,fs,CREAM,uv,'eye')
 mesh(b,[face(sign*x,y,.006) for x,y in [(.022,.213),(.095,.205),(.095,.218),(.022,.229)]],([(0,1,2),(0,2,3)] if sign>0 else [(0,2,1),(0,3,2)]),HAIR)
 c=np.array([sign*.145,.07,.015]);vs=[H(c+[np.cos(t)*r,np.sin(t)*r,0]) for r in [.026,.014] for t in np.arange(3)*2*np.pi/3]
 mesh(b,vs,[(i,(i+1)%3,(i+1)%3+3) for i in range(3)]+[(i,(i+1)%3+3,i+3) for i in range(3)],GOLD)
ball([0,.115,.14],[.025,.03,.025],SKIN,4,3)
mesh(b,[face(x,y,.006) for x,y in [(-.05,.073),(0,.081),(.05,.073),(.033,.048),(-.033,.048)]],[(0,4,1),(1,4,3),(1,3,2)],(120,51,38))
mesh(b,[face(x,y,.008) for x,y in [(-.037,.071),(.037,.071),(.025,.059),(-.025,.059)]],[(0,2,1),(0,3,2)],CREAM)
for c,sc in [([-.10,.32,0],[.11,.12,.11]),([.04,.33,0],[.13,.125,.12]),([.16,.20,-.02],[.10,.13,.13]),([-.16,.14,-.02],[.10,.13,.13]),([.15,.06,-.04],[.10,.12,.13])]:ball(c,sc,HAIR)
# Compact curls follow the head; the native ponytail clip otherwise detaches them.
for dx in [-.12,.12]:oval(3,J(5)+[dx,.08,-.005],[.18,.21,.15],HAIR,5,4)
# A subpixel closed part replaces the unused native ponytail surface.
from fs7.preview.rigs import tetra
tris=np.asarray(tetra(J(5),.002))
mesh(5,tris.reshape(-1,3),np.arange(len(tris)*3).reshape(-1,3),HAIR)
for part in parts:
 inv=np.linalg.inv(ref.bones[part.bone]);local=part.pos@inv[:3,:3].T+inv[:3,3];local=np.rint(local*512)/512
 M=export_ref.bones[part.bone];part.pos=local@M[:3,:3].T+M[:3,3]
out=config.OUT/f'task-T156/models/elaine-{a.model}-{a.revision}.glb'
print(intake.write_gltf(export_ref,parts,out,None,{'author':'codex-models','status':'WIP','source':'original field-scale geometry','concept':'CA-12-elaine-audition-dress'}));print('triangles',sum(len(p.pos) for p in parts),out)
