"""Original George body study; native skeleton and animations only are retained."""
from pathlib import Path
import argparse,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
from fs7 import intake,config,templates
ap=argparse.ArgumentParser();ap.add_argument('--model',default='BARRETT');ap.add_argument('--revision',default='r03');a=ap.parse_args()
ref=intake.load_reference(intake.resolve('battle-'+a.model));roles=intake.ff7_roles(ref);J=ref.joint;parts=[]
SKIN=(224,166,121);TAN=(151,111,65);NAVY=(42,46,57);KHAKI=(142,122,91);WHITE=(226,223,207);HAIR=(52,32,23);GOLD=(154,126,78);DARK=(28,27,27);PLAID=(121,66,40)
def mesh(b,v,f,col):
 t=np.array([[v[i] for i in z] for z in f],float);n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);good=np.linalg.norm(n,axis=1)>1e-9;t=t[good];n=n[good];n/=np.linalg.norm(n,axis=1)[:,None]
 light=np.array([.3,.8,.5]);light/=np.linalg.norm(light)
 c=np.repeat(((.8+.2*np.maximum(0,n@light))[:,None]*col)[:,None,:],3,axis=1)
 parts.append(intake.Part(b,t,c,None,'ff7_color'))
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
# Puffy sleeves, deliberately built on each actual articulated segment.
for side in ('L','R'):
 for upper,lower,rad in [('upperarm','forearm',.185),('forearm','hand',.155)]:
  b=roles[upper+'.'+side];p=J(b);q=J(roles[lower+'.'+side])
  if side=='R' and upper=='forearm':q=np.array([-.543,1.180,.586])
  d=q-p
  loft(b,[p-d*.05,p+d*.3,p+d*.67,q+d*.06],[(rad*.76,rad*.76),(rad,rad),(rad*.94,rad*.94),(rad*.8,rad*.8)],TAN,8)
  if upper=='upperarm':
   sel=((parts[-1].pos.mean(1)-p)@d)/(d@d)<.2
   parts[-1].col[sel]*=np.array(NAVY)/np.array(TAN)
 # Compact hand; the prop arm ends inside its attachment collar.
 if side=='L':oval(roles['hand.L'],J(roles['hand.L'])+[0,-.04,.01],[.11,.12,.09],SKIN,6,4)
 for up,down in [('thigh','shin'),('shin','foot')]:
  b=roles[up+'.'+side];p=J(b);q=J(roles[down+'.'+side]);d=q-p
  loft(b,[p-d*.035,p+d*.45,q+d*.04],[(.16,.16),(.145,.15),(.105,.12)],KHAKI,5)
 for role in ('foot','toe'):
  b=roles[role+'.'+side];vs=ref.tris[ref.tri_bone==b].reshape(-1,3);lo=vs.min(0);hi=vs.max(0);c=(lo+hi)/2;dims=(hi-lo)/2
  # Follow native heel/toe volumes; tapered closed sneakers.
  x=c[0];w=dims[0]*.92;y0=lo[1];z0=lo[2];z1=hi[2];h=(hi[1]-lo[1])*.96
  v=[[x+dx,y,z] for z,hh in ((z0,h),(z1,h*.65)) for dx,y in [(-w,y0),(w,y0),(w*.75,y0+hh),(-w*.75,y0+hh)]]
  f=[(0,3,2),(0,2,1),(4,5,6),(4,6,7)]
  for i in range(4):j=(i+1)%4;f.extend([(i,j,j+4),(i,j+4,i+4)])
  mesh(b,v,f,WHITE)
  if role=='foot':
   sel=parts[-1].pos.mean(1)[:,1]>y0+.16
   parts[-1].col[sel]*=np.array(KHAKI)/np.array(WHITE)
# Waist, full coat with broad quilted bands, upper shoulder yoke.
b=roles['pelvis'];p=J(b);loft(b,[p-[0,.03,0],p+[0,.14,0]],[(.25,.18),(.28,.19)],KHAKI,6)
box(b,p+[-.06,.04,-.22],p+[.11,.16,-.18],(90,58,37))
b=roles['chest'];p=J(b);q=J(roles['head']);d=q-p
cs=[p+d*t for t in [-.09,.18,.28,.50,.60,.82,1.0]]
rs=[(.31,.22),(.40,.29),(.39,.28),(.40,.27),(.38,.26),(.36,.23),(.24,.16)]
loft(b,cs,rs,TAN,8)
sel=((parts[-1].pos.mean(1)-p)@d)/(d@d)>.62
parts[-1].col[sel]*=np.array(NAVY)/np.array(TAN)
# Flannel opening and a few strong plaid strokes, following the front coat surface.
def shirtquad(x0,x1,t0,t1,col,dz=0):
 def v(x,t):return p+d*t+[x,0,.292-.07*t+dz]
 mesh(b,[v(x0,t0),v(x1,t0),v(x1,t1),v(x0,t1)],[(0,1,2),(0,2,3)],col)
shirtquad(-.065,.065,-.02,.93,PLAID)
for x in [-.036,.032]:shirtquad(x-.006,x+.006,0,.90,(62,53,47),.002)
for t in [.2,.45,.7]:shirtquad(-.065,.065,t-.014,t+.014,(189,131,74),.003)
for x in [-.07,.07]:shirtquad(x-.004,x+.004,.02,.93,(173,157,116),.004)
# Folded hood around back of neck, as a coarse padded horseshoe.
for i in range(6):
 th=np.pi+i*np.pi/5;c=q+np.array([np.cos(th)*.205,-.025,np.sin(th)*.16-.045])
 oval(b,c,[.075,.065,.065],TAN,5,3)
# Head: broad oval, bald crown, sparse side/back fringe.
b=roles['head'];M=ref.bones[b];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]]);origin=J(b)
HEAD_SCALE=1.25
def H(v):return origin+axes@(np.array(v)*HEAD_SCALE)
def ball(c,sc,col,n=6,lat=4):oval(b,H(c),np.array(sc)*HEAD_SCALE,col,n,lat,axes)
ball([0,.115,.025],[.145,.175,.135],SKIN,10,6);skull=parts[-1].pos.copy();skull_part=parts[-1]
def face(v,offset=.003):
 x,y,_=v;ts=((skull-origin)@axes)/HEAD_SCALE;zs=[]
 for tri in ts:
  mat=np.column_stack([tri[1,:2]-tri[0,:2],tri[2,:2]-tri[0,:2]])
  if abs(np.linalg.det(mat))<1e-10:continue
  u,w=np.linalg.solve(mat,np.array([x,y])-tri[0,:2])
  if u>=-1e-6 and w>=-1e-6 and u+w<=1+1e-6:zs.append(tri[0,2]+u*(tri[1,2]-tri[0,2])+w*(tri[2,2]-tri[0,2]))
 if not zs:raise ValueError(v)
 return H([x,y,max(zs)+offset])
for s in (-1,1):ball([s*.14,.11,.015],[.025,.043,.025],SKIN,5,3)
ball([0,.11,.158],[.038,.043,.04],SKIN,6,4)
ball([0,.005,.085],[.09,.045,.075],SKIN,6,3)
# Side/back hair follows the skull envelope and leaves the crown visibly bare.
local=((skull-origin)@axes)/HEAD_SCALE
cen=local.mean(1)
hair=((cen[:,2]<.025)|(np.abs(cen[:,0])>.11))&(cen[:,1]<.23)&(cen[:,1]>.025)
skull_part.col[hair]*=np.array(HAIR)/np.array(SKIN)
for s in (-1,1):
 # Lens openings: skin/eye remains visible inside thin gold polygonal rims.
 c=np.array([s*.061,.155,0]);outer=[];inner=[]
 for t in np.linspace(0,2*np.pi,9)[:-1]:
  outer.append(face(c+[np.cos(t)*.047,np.sin(t)*.037,0],.008))
  inner.append(face(c+[np.cos(t)*.040,np.sin(t)*.030,0],.0085))
 v=outer+inner;mesh(b,v,[(i,(i+1)%8,(i+1)%8+8) for i in range(8)]+[(i,(i+1)%8+8,i+8) for i in range(8)],GOLD)
 for rx,ry,col,off in [(.021,.014,WHITE,.003),(.008,.010,DARK,.005)]:
  v=[face(c,off)]+[face(c+[np.cos(t)*rx,np.sin(t)*ry,0],off) for t in np.linspace(0,2*np.pi,7)[:-1]]
  mesh(b,v,[(0,i+1,(i+1)%6+1) for i in range(6)],col)
 mesh(b,[face([s*x,y,0],.005) for x,y in [(.026,.204),(.10,.20),(.10,.214),(.026,.217)]],[(0,1,2),(0,2,3)],HAIR)
mesh(b,[face([x,y,0],.01) for x,y in [(-.018,.16),(.018,.16),(.018,.167),(-.018,.167)]],[(0,1,2),(0,2,3)],GOLD)
mesh(b,[face([x,y,0],.005) for x,y in [(-.041,.027),(0,.037),(.041,.027),(0,.030)]],[(0,1,3),(1,2,3)],(109,58,43))
out=config.OUT/f'task-T156/models/george-{a.model}-{a.revision}.glb'
print(intake.write_gltf(ref,parts,out,None,{'author':'codex-models','status':'WIP','source':'original procedural geometry','concept':'CA-11-george-r07-01'}));print('triangles',sum(len(p.pos) for p in parts),out)
