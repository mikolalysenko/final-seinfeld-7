"""Original childhood Elaine geometry on each native TIFA-KID skeleton."""
from pathlib import Path
import argparse,sys
import numpy as np
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/'src'))
from fs7 import intake,config
ap=argparse.ArgumentParser();ap.add_argument('--revision',default='child-r02');ap.add_argument('--model',default='MTNVL2-08');a=ap.parse_args()
ref=intake.load_reference(intake.resolve('field-TIFA'));export_ref=intake.load_reference(intake.resolve('field-'+a.model));J=ref.joint;parts=[]
SKIN=(231,166,119);HAIR=(83,46,29);JACKET=(100,132,164);CREAM=(221,207,176);SKIRT=(228,187,105);TIGHTS=SKIN;BOOT=(224,219,201);DARK=(29,24,22);GOLD=(176,128,63)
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
 for b,nxt,rad in [(upper,fore,.105),(fore,hand,.085)]:
  p=J(b);q=J(nxt);d=q-p
  loft(b,[p-d*.12,q+d*.08],[(rad,rad),(rad*.85,rad*.85)],JACKET,4)
  if b==fore:
   near=((parts[-1].pos.mean(1)-p)@d)/(d@d)>.75
   parts[-1].col[near]*=np.array([151,170,183])/np.array(JACKET)
 oval(hand,J(hand)+[0,-.035,.015],[.075,.08,.065],SKIN,4,3)
 for b,nxt in [(shin,foot)]:
  p=J(b);q=J(nxt);d=q-p
  loft(b,[p-d*.06,q+d*.06],[(.07,.07),(.06,.06)],TIGHTS,3)
  low=((parts[-1].pos.mean(1)-p)@d)/(d@d)>.80
  parts[-1].col[low]*=np.array(BOOT)/np.array(TIGHTS)
 # Flat chunky boots; front is +Z.
 c=J(foot);lo=c+[-.09,-.09,-.065];hi=c+[.09,.01,.14]
 v=[[x,y,z] for x in [lo[0],hi[0]] for y in [lo[1],hi[1]] for z in [lo[2],hi[2]]]
 for i,pt in enumerate(v):
  if pt[1]==hi[1]:pt[0]=c[0]+(pt[0]-c[0])*.78;pt[1]-=.025 if pt[2]==hi[2] else 0
 mesh(foot,v,[(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)],BOOT)
 # Open half-wrap, both skirts meet on the centre plane.
 p=np.array([0,.72,0]);q=np.array([0,.33,.01]);n=4
 angles=np.linspace(-np.pi/2,np.pi/2,n+1)
 vs=[c+[sign*np.cos(t)*rx,0,np.sin(t)*rz] for c,(rx,rz) in [(p,(.21,.14)),(q,(.27,.18))] for t in angles]
 fs=[]
 for k in range(n):
  faces=[(k,k+n+1,k+n+2),(k,k+n+2,k+1)]
  fs.extend([(x,z,y) for x,y,z in faces] if sign==1 else faces)
 mesh(thigh,vs,fs,SKIRT)
 ts=parts[-1].pos.copy()
 for k in [4]:
  t=ts[k];c=t.mean(0);normal=np.cross(t[1]-t[0],t[2]-t[0]);normal/=np.linalg.norm(normal);c+=normal*.004
  u=t[1]-t[0];u/=np.linalg.norm(u);v=np.cross(normal,u)
  vs=[c]+[c+(.035 if i%2==0 else .013)*(np.cos(i*np.pi/3)*u+np.sin(i*np.pi/3)*v) for i in range(6)]
  mesh(thigh,vs,[(0,i+1,(i+1)%6+1) for i in range(6)],(244,220,162))
if 9 in export_ref.meshed:oval(9,J(9),[.07,.065,.07],JACKET,4,3)
p=J(1);loft(1,[p+[0,-.08,0],p+[0,.13,0]],[(.21,.14),(.18,.12)],SKIRT,4,caps=False)
b=2;p=J(b);q=J(3);d=q-p
loft(b,[p-d*.48,p+d*.38,q],[(.235,.17),(.23,.16),(.13,.095)],JACKET,4)
mesh(b,[p+d*.1+[-.04,0,.166],p+d*.1+[.04,0,.166],q+[.055,-.015,.10],q+[-.055,-.015,.10]],[(0,1,2),(0,2,3)],CREAM)
for sign in [-1,1]:mesh(b,[q+[sign*.05,-.01,.105],q+[sign*.12,-.035,.10],p+d*.24+[sign*.035,0,.17]],[(0,1,2)],(87,113,139))
# Two denim pockets and three brass buttons are strong small-scale cues.
for side in [-1,1]:
 c=p+d*.60+[side*.105,0,.126]
 mesh(b,[c+[-.03,-.025,0],c+[.03,-.025,0],c+[.03,.025,0],c+[-.03,.025,0]],[(0,1,2),(0,2,3)],(98,121,143))
for t in [.2,.45,.70]:
 c=p+d*t+[.057,0,.17-.07*t]
 mesh(b,[c+[-.007,-.007,0],c+[.007,-.007,0],c+[0,.007,0]],[(0,1,2)],GOLD)
# Brown shoulder bag, deliberately rigid to the coat, with front/back straps.
box(b,[-.37,.57,-.035],[-.23,.76,.095],(106,64,39))
# Crossbody strap follows two facets of the jacket front.
cs=[np.array([-.31,.76,.10]),np.array([-.02,.96,.174]),np.array([.15,1.14,.105])]
v=[c+[dx,0,0] for c in cs for dx in [-.01,.01]]
mesh(b,v,[(0,1,3),(0,3,2),(2,3,5),(2,5,4)],(106,64,39))
mesh(b,[[-.31,.65,.099],[-.28,.65,.099],[-.28,.675,.099],[-.31,.675,.099]],[(0,1,2),(0,2,3)],GOLD)
b=3;M=ref.bones[b];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]]);origin=J(b);HEAD_SCALE=1.6
def H(v):return origin+axes@(np.array(v)*HEAD_SCALE)
def ball(c,sc,col,n=4,lat=4):oval(b,H(c),np.array(sc)*HEAD_SCALE,col,n,lat,axes)
ball([0,.12,.02],[.150,.16,.125],SKIN,10,5);skull=parts[-1].pos.copy();local=((skull-origin)@axes)/HEAD_SCALE;cen=local.mean(1)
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
 mesh(b,[face(sign*x,y,.006) for x,y in [(.022,.215),(.095,.218),(.095,.229),(.022,.228)]],([(0,1,2),(0,2,3)] if sign>0 else [(0,2,1),(0,3,2)]),HAIR)
ball([0,.115,.14],[.025,.03,.025],SKIN,4,3)
mesh(b,[face(-.04,.069,.006),face(.04,.069,.006),face(0,.053,.006)],[(0,2,1)],(129,77,47))
for c,sc in [([-.10,.26,0],[.11,.10,.11]),([.04,.30,0],[.12,.095,.10]),([.16,.20,-.02],[.10,.13,.13]),([-.16,.14,-.02],[.10,.13,.13]),([.15,.06,-.04],[.10,.12,.13])]:ball(c,sc,HAIR)
# Compact curls follow the head; the native ponytail clip otherwise detaches them.
for dx in [-.12,.12]:oval(3,J(5)+[dx,.08,-.005],[.18,.21,.15],HAIR,5,4)
# Small cream ribbon, with both faces for the turnaround silhouette.
c=np.array([-.13,.30,.135])
v=[H(c+q) for q in [[-.055,.035,0],[-.045,-.025,0],[0,0,0],[.045,-.025,0],[.055,.035,0]]]
mesh(3,v,[(0,1,2),(0,2,1),(2,3,4),(2,4,3)],CREAM)
v=[H(c+q) for q in [[-.009,-.012,.003],[.009,-.012,.003],[.009,.012,.003],[-.009,.012,.003]]]
mesh(3,v,[(0,1,2),(0,2,3)],(240,227,195))
# A subpixel closed part replaces the unused native ponytail surface.
from fs7.preview.rigs import tetra
tris=np.asarray(tetra(J(5),.002))
mesh(5,tris.reshape(-1,3),np.arange(len(tris)*3).reshape(-1,3),HAIR)
for part in parts:
 inv=np.linalg.inv(ref.bones[part.bone]);local=part.pos@inv[:3,:3].T+inv[:3,3];local*=.88 if part.bone==3 else .82;local=np.rint(local*512)/512
 M=export_ref.bones[part.bone];part.pos=local@M[:3,:3].T+M[:3,3]
out=config.OUT/f'task-T156/models/elaine-{a.model}-{a.revision}.glb'
print(intake.write_gltf(export_ref,parts,out,None,{'author':'codex-models','status':'WIP','source':'original field-scale geometry','concept':'CA-12-elaine-child'}));print('triangles',sum(len(p.pos) for p in parts),out)
