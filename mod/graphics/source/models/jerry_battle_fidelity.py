"""Jerry combat reconstruction in native Cloud bone frames; original geometry."""
from pathlib import Path
import sys,numpy as np
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT/'src'))
from fs7 import intake,config
from mesh_paint import paint_front
ref=intake.load_reference(intake.resolve('battle-CLOUD'));J=ref.joint;parts=[]
SKIN=(231,178,132);HAIR=(78,43,25);COAT=(57,47,52);BLUE=(118,153,186);JEANS=(115,143,171);WHITE=(235,229,211);DARK=(35,27,26)
def mesh(b,v,f,col,uv=None,material="ff7_color"):
 t=np.array([[v[i] for i in z] for z in f],float);n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);good=np.linalg.norm(n,axis=1)>1e-9;t=t[good];n=n[good];n/=np.linalg.norm(n,axis=1)[:,None]
 light=np.array([.3,.8,.5]);light/=np.linalg.norm(light)
 c=np.broadcast_to(np.array(col,float),(len(t),3,3)).copy()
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
  for i in range(n):
   if caps is True or caps[0]:fs.append((len(vs)-2,i,(i+1)%n))
   if caps is True or caps[1]:fs.append((len(vs)-1,(len(cs)-1)*n+(i+1)%n,(len(cs)-1)*n+i))
 mesh(b,vs,fs,col)
def oval(b,c,sc,col,n=8,lat=5,axes=None):
 c=np.array(c);axes=np.eye(3) if axes is None else axes
 ph=np.linspace(-np.pi/2,np.pi/2,lat)
 loft(b,[c+axes[:,1]*np.sin(x)*sc[1] for x in ph],[(np.cos(x)*sc[0],np.cos(x)*sc[2]) for x in ph],col,n,(axes[:,0],axes[:,2]))
def box(b,lo,hi,col):
 v=[[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]
 mesh(b,v,[(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)],col)




def frame(b):
 M=ref.bones[b]
 return np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
def localmesh(b,v,f,col):mesh(b,np.array(v)@frame(b).T+J(b),f,col)
def local_loft(b,rings,col,n=6,caps=True):
 a=frame(b)
 loft(b,[J(b)+a@np.array([0,y,z]) for y,z,rx,rz in rings],[(rx,rz) for y,z,rx,rz in rings],col,n,(a[:,0],a[:,2]),caps)
for upper,fore,hand,thigh,shin,foot,toe in [(6,7,8,15,16,17,18),(11,12,13,20,21,22,23)]:
 for b,nxt,r0,r1,col in [(upper,fore,.095,.075,COAT),(fore,hand,.075,.060,COAT),(thigh,shin,.125,.105,JEANS),(shin,foot,.105,.085,JEANS)]:
  length=np.linalg.norm(J(nxt)-J(b))
  local_loft(b,[(-.018,0,r0*.95,r0*.85),(length*.45,0,r0,r0*.88),(length+.018,0,r1,r1*.9)],col,6)
 local_loft(hand,[(0,0,.045,.05),(.09,0,.060,.055),(.155,.0,.045,.04)],SKIN,6)
 for b,y0,y1,z0,z1,w in [(foot,-.035,.14,-.09,.10,.078),(toe,0,.215,-.10,-.008,.095)]:
  outline=[(-w*.72,z0),(-w,z0*.6),(-w,z1*.6),(-w*.7,z1),(w*.7,z1),(w,z1*.6),(w,z0*.6),(w*.72,z0)]
  v=[[x*(.85 if y==y1 else 1),y,z] for y in [y0,y1] for x,z in outline]
  f=[]
  for i in range(8):j=(i+1)%8;f.extend([(i,j,j+8),(i,j+8,i+8)])
  f.extend([(0,i+1,i) for i in range(1,7)]+[(8,8+i,9+i) for i in range(1,7)])
  localmesh(b,v,f,WHITE)
  loc=(parts[-1].pos-J(b))@frame(b)
  parts[-1].col[loc.mean(1)[:,2]<-.065]=(161,166,164)
  if b==toe:
   for y in [.045,.095]:
    localmesh(b,[[-.055,y,.004],[.055,y,.004],[.055,y+.012,.004],[-.055,y+.012,.004]],[(0,1,2),(0,2,3)],(190,195,190))
local_loft(1,[(-.09,0,.18,.135),(.12,0,.165,.12)],COAT,8)
b=2
local_loft(b,[(-.105,0,.225,.17),(.07,0,.195,.14),(.245,0,.205,.135),(.32,0,.105,.08)],COAT,6)
coat=(parts[-1].pos-J(b))@frame(b)
def surface(ts,x,y,offset=.01):
 zs=[]
 for t in ts:
  mat=np.column_stack([t[1,:2]-t[0,:2],t[2,:2]-t[0,:2]])
  if abs(np.linalg.det(mat))<1e-10:continue
  u,v=np.linalg.solve(mat,np.array([x,y])-t[0,:2])
  if u>=-1e-6 and v>=-1e-6 and u+v<=1+1e-6:zs.append(t[0,2]+u*(t[1,2]-t[0,2])+v*(t[2,2]-t[0,2]))
 return np.array([x,y,max(zs)+offset])

paint_front(parts[-1],J(b),frame(b),[(-.05,-.04),(.05,-.04),(.05,.31),(-.05,.31)],BLUE)
for sign in [-1,1]:
 pts=[(sign*.05,.31),(sign*.13,.23),(sign*.035,.03)]
 localmesh(b,[surface(coat,x,y,.01) for x,y in pts],[(0,1,2)] if sign>0 else [(2,1,0)],(81,69,73))
b=3;M=ref.bones[b];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]]);origin=J(b)
def H(v):return origin+axes@np.asarray(v)
def ball(c,sc,col,n=5,lat=3):oval(b,H(c),sc,col,n,lat,axes)
# One continuous skull: broad cheek line and jaw, eyes on a shared face plane.
outline=[(-.70,1),(.70,1),(1,.50),(1,-.45),(.65,-1),(-.65,-1),(-1,-.45),(-1,.50)]
rings=[(.02,.11,.10),(.14,.22,.175),(.38,.235,.175),(.46,.17,.14),(.50,.04,.04)]
v=[H([x*rx,y,z*rz]) for y,rx,rz in rings for x,z in outline];f=[]
for k in range(4):
 for i in range(8):j=(i+1)%8;a0=k*8+i;a1=k*8+j;f.extend([(a0,a0+8,a1+8),(a0,a1+8,a1)])
for i in range(1,7):f.extend([(0,i+1,i),(32,32+i,33+i)])
mesh(b,v,f,SKIN)
skull=parts[-1].pos.copy()
def face(x,y,offset=.008):
 ts=(skull-origin)@axes;zs=[]
 for t in ts:
  mat=np.column_stack([t[1,:2]-t[0,:2],t[2,:2]-t[0,:2]])
  if abs(np.linalg.det(mat))<1e-10:continue
  u,v=np.linalg.solve(mat,np.array([x,y])-t[0,:2])
  if u>=-1e-6 and v>=-1e-6 and u+v<=1+1e-6:zs.append(t[0,2]+u*(t[1,2]-t[0,2])+v*(t[2,2]-t[0,2]))
 return H([x,y,max(zs)+offset])
for sign in [-1,1]:
 ball([sign*.23,.255,.005],[.038,.06,.035],SKIN,4,3)
 # Native battle eye atlas; the engine renders these head-bound textured triangles.
 xy=[(sign*.027,.26),(sign*.155,.26),(sign*.155,.352),(sign*.027,.352)]
 f=[(0,1,2),(0,2,3)] if sign>0 else [(0,2,1),(0,3,2)]
 uv=np.array([[19/240,46/64],[47/240,46/64],[47/240,24/64],[19/240,24/64]])[np.array(f)]
 mesh(b,[face(x,y,.026) for x,y in xy],f,WHITE,uv,'ff7_tex_pal1')
 xy=[(sign*.03,.365),(sign*.15,.375),(sign*.145,.398),(sign*.035,.388)]
 mesh(b,[face(x,y,.035) for x,y in xy],f,HAIR)
# The bridge and tip are one small wedge, not stacked floating spheres.
v=[face(-.025,.32),face(.025,.32),face(-.04,.215),face(.04,.215),H([0,.23,.24])]
mesh(b,v,[(0,2,4),(0,4,1),(1,4,3),(2,3,4)],SKIN)
mesh(b,[face(x,y,.032) for x,y in [(-.085,.18),(.095,.195),(.068,.155),(-.065,.145)]],[(0,2,1),(0,3,2)],(112,58,42))
mesh(b,[face(x,y,.052) for x,y in [(-.07,.174),(.08,.187),(.06,.17),(-.058,.155)]],[(0,2,1),(0,3,2)],WHITE)
# A coherent dark cap with the concept's swept curl silhouette.
local=(skull-origin)@axes;cen=local.mean(1);parts[0:0]=[]
# Colour existing back/upper skull faces to close spaces between curls.
for part in parts:
 if np.array_equal(part.pos,skull):
  mask=(cen[:,2]<-.035)|(cen[:,1]>.40);part.col[mask]=HAIR
locks=[([-.13,.455,.00],[.105,.10,.12]),([-.025,.53,-.005],[.12,.105,.12]),([.115,.50,-.025],[.105,.10,.12]),([-.205,.355,-.055],[.075,.14,.105]),([.20,.355,-.055],[.075,.14,.105]),([0,.40,-.145],[.21,.15,.115])]
for c,sc in locks[:3]:ball(c,sc,HAIR,5,4)
# Continuous skull cap supplies the back; compact temple wedges join the curls.
for sign in [-1,1]:
 v=[H([sign*x,y,z]) for x,y,z in [(.16,.43,.08),(.235,.36,.02),(.20,.28,.03),(.23,.32,-.11),(.16,.43,-.12)]]
 f=[(0,1,2),(0,2,4),(2,3,4),(0,4,1),(1,4,3),(1,3,2)]
 mesh(b,v,f if sign>0 else [(a,c,b) for a,b,c in f],HAIR)
# Short neck overlaps the jaw and collar.
loft(b,[H([0,-.025,0]),H([0,.07,0])],[(.075,.07),(.085,.07)],SKIN,6,(axes[:,0],axes[:,2]),caps=False)
# Match native Cloud's face envelope; do not resize the rig or limbs.
for part in parts:
 if part.bone==3:
  local=(part.pos-origin)@axes
  local*=np.array([.52,.52,.56]);local[:, :, 1]+=.005
  part.pos=local@axes.T+origin
import argparse
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=config.OUT/'task-T156/concept-fidelity/jerry-battle-r10-raw.glb');args=ap.parse_args();out=args.out
print(intake.write_gltf(ref,parts,out,None,{'author':'codex-models','status':'WIP','concept':'CA-10-jerry','source':'native bone-frame combat proportion study'}));print('triangles',sum(len(p.pos) for p in parts))
