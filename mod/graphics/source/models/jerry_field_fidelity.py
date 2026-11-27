"""Jerry proportion and face reconstruction, original FF7-style geometry."""
from pathlib import Path
import sys,numpy as np
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT/'src'))
from fs7 import intake,config
from mesh_paint import paint_front
ref=intake.load_reference(intake.resolve('field-CLOUD'));J=ref.joint;parts=[]
SKIN=(231,178,132);HAIR=(78,43,25);COAT=(57,47,52);BLUE=(118,153,186);JEANS=(115,143,171);WHITE=(235,229,211);DARK=(35,27,26)
def mesh(b,v,f,col,uv=None,material="vertex colour"):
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
  for i in range(1,n-1):
   if caps is True or caps[0]:fs.append((0,i,i+1))
   if caps is True or caps[1]:fs.append(((len(cs)-1)*n,(len(cs)-1)*n+i+1,(len(cs)-1)*n+i))
 mesh(b,vs,fs,col)
def oval(b,c,sc,col,n=8,lat=5,axes=None):
 c=np.array(c);axes=np.eye(3) if axes is None else axes
 ph=np.linspace(-np.pi/2,np.pi/2,lat)
 loft(b,[c+axes[:,1]*np.sin(x)*sc[1] for x in ph],[(np.cos(x)*sc[0],np.cos(x)*sc[2]) for x in ph],col,n,(axes[:,0],axes[:,2]))
def box(b,lo,hi,col):
 v=[[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]
 mesh(b,v,[(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)],col)



for upper,fore,hand,thigh,shin,foot in [(6,7,8,15,16,17),(11,12,13,19,20,21)]:
 for b,nxt,r0,r1,col in [(upper,fore,.12,.105,COAT),(fore,hand,.105,.085,COAT),(thigh,shin,.135,.12,JEANS),(shin,foot,.12,.115,JEANS)]:
  p=J(b);q=J(nxt)
  if b==shin:q=q+[0,.09,0]
  d=q-p
  loft(b,[p-d*.14,q+d*.09],[(r0,r0*.83),(r1,r1*.83)],col,6)
 c=J(hand)
 v=[c+[x,y,z] for x,y,z in [(-.065,.02,-.065),(.065,.02,-.065),(-.075,-.12,-.035),(.075,-.12,-.035),(-.07,.015,.075),(.07,.015,.075),(-.08,-.11,.07),(.08,-.11,.07)]]
 mesh(hand,v,[(0,2,3),(0,3,1),(4,5,7),(4,7,6),(0,1,5),(0,5,4),(2,6,7),(2,7,3),(0,4,6),(0,6,2),(1,3,7),(1,7,5)],SKIN)
 c=J(foot);outline=[(-.12,-.09),(-.14,.12),(-.095,.24),(.095,.24),(.14,.12),(.12,-.09)]
 v=[c+[x,y,z] for y in [-.055,.09] for x,z in outline]
 for i in range(6,12):v[i][0]=c[0]+(v[i][0]-c[0])*.78;v[i][1]-=.05 if v[i][2]>c[2]+.1 else 0
 f=[]
 for i in range(6):j=(i+1)%6;f.extend([(i,j,j+6),(i,j+6,i+6)])
 f.extend([(0,i+1,i) for i in range(1,5)]+[(6,6+i,7+i) for i in range(1,5)])
 mesh(foot,v,f,WHITE)

p=J(1);loft(1,[p+[0,-.075,0],p+[0,.12,0]],[(.235,.17),(.19,.13)],COAT,6)
b=2;p=J(b);q=J(3);d=q-p
# Preserve the shoulder/waist rings; collapsing them caused the old coat gaps.
loft(b,[p+[0,-.14,0],p+[0,.025,0],p+[0,.215,-.025],q],[(.275,.205),(.235,.17),(.255,.15),(.12,.085)],COAT,6,caps=False)
coat=parts[-1].pos.copy()
def surface(ts,x,y,offset=.01):
 zs=[]
 for t in ts:
  mat=np.column_stack([t[1,:2]-t[0,:2],t[2,:2]-t[0,:2]])
  if abs(np.linalg.det(mat))<1e-10:continue
  u,v=np.linalg.solve(mat,np.array([x,y])-t[0,:2])
  if u>=-1e-6 and v>=-1e-6 and u+v<=1+1e-6:zs.append(t[0,2]+u*(t[1,2]-t[0,2])+v*(t[2,2]-t[0,2]))
 return np.array([x,y,max(zs)+offset])
paint_front(parts[-1],np.array([0,0,p[2]]),np.eye(3),[(-.06,p[1]-.06),(.06,p[1]-.06),(.06,q[1]-.015),(-.06,q[1]-.015)],BLUE)
for sign in [-1,1]:
 pts=[(sign*.055,q[1]-.02),(sign*.16,p[1]+.16),(sign*.05,p[1]-.025)]
 mesh(b,[surface(coat,x,y,.022) for x,y in pts],[(2,1,0)] if sign>0 else [(0,1,2)],(81,69,73))
 pts=[(sign*.012,q[1]-.016),(sign*.065,q[1]-.016),(sign*.045,q[1]-.095)]
 mesh(b,[surface(coat,x,y,.027) for x,y in pts],[(2,1,0)] if sign>0 else [(0,1,2)],(150,179,205))
b=3;M=ref.bones[b];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]]);origin=J(b)
def H(v):return origin+axes@np.asarray(v)
def ball(c,sc,col,n=5,lat=3):oval(b,H(c),sc,col,n,lat,axes)
# One continuous skull: angular cheek line and tapered jaw, shared eye plane.
outline=[(-.70,1),(.70,1),(1,.50),(1,-.45),(.65,-1),(-.65,-1),(-1,-.45),(-1,.50)]
rings=[(.04,.105,.09),(.14,.15,.13),(.20,.168,.138),(.33,.185,.145),(.42,.165,.13)]
v=[H([x*rx,y,z*rz]) for y,rx,rz in rings for x,z in outline];f=[]
for k in range(4):
 for i in range(8):j=(i+1)%8;a0=k*8+i;a1=k*8+j;f.extend([(a0,a0+8,a1+8),(a0,a1+8,a1)])
side_count=len(f)
for i in range(1,7):f.extend([(0,i+1,i),(32,32+i,33+i)])
# The rings' sides need reversing; the two caps already face outward.
mesh(b,v,[(a,c,b0) if i<side_count else (a,b0,c) for i,(a,b0,c) in enumerate(f)],SKIN)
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
 ball([sign*.185,.265,.005],[.028,.05,.03],SKIN,4,3)
 xy=[(sign*.035,.255),(sign*.125,.255),(sign*.125,.35),(sign*.035,.35)]
 f=[(0,1,2),(0,2,3)] if sign>0 else [(0,2,1),(0,3,2)]
 uv=np.array([[4/32,29/32],[27/32,29/32],[27/32,16/32],[4/32,16/32]])[np.array(f)]
 # FIELD.BIN uploads independent eyes: the positive-X eye uses the next 32px bank.
 uv[...,0] += sign>0
 mesh(b,[face(x,y,.012) for x,y in xy],f,WHITE,uv,'eye')
 xy=[(sign*.03,.365),(sign*.13,.375),(sign*.125,.391),(sign*.035,.381)]
 if sign<0:xy=[(x,y+.006) for x,y in xy]
 mesh(b,[face(x,y,.014) for x,y in xy],f,HAIR)
# The bridge and tip are one small wedge, not stacked floating spheres.
v=[face(-.025,.32),face(.025,.32),face(-.04,.215),face(.04,.215),H([0,.23,.208])]
mesh(b,v,[(0,2,4),(0,4,1),(1,4,3),(2,3,4)],SKIN)
mesh(b,[face(x,y,.012) for x,y in [(-.085,.18),(.095,.195),(.068,.155),(-.065,.145)]],[(0,2,1),(0,3,2)],(112,58,42))
mesh(b,[face(x,y,.024) for x,y in [(-.07,.174),(.08,.187),(.06,.17),(-.058,.155)]],[(0,2,1),(0,3,2)],WHITE)
# A coherent dark cap with the concept's swept curl silhouette.
local=(skull-origin)@axes;cen=local.mean(1)
# Colour existing back/upper skull faces to close spaces between curls.
for part in parts:
 if np.array_equal(part.pos,skull):
  mask=((cen[:,2]<-.035)&(cen[:,1]>.16))|(cen[:,1]>.40);part.col[mask]=HAIR
# A connected swept wave; scalloped upper silhouette describes grouped curls.
n=12;vs=[]
for z,cy,rx,ry in [(.205,.475,.10,.04),(.14,.47,.18,.075),(.005,.485,.19,.08),(-.135,.42,.145,.045)]:
 for i in range(n):
  a=2*np.pi*i/n;x=np.cos(a)*rx
  ridge=.026*np.cos((x+.02-z*.20)*np.pi/.07)*max(0,np.sin(a))**.35
  vs.append(H([x+.012*max(0,np.sin(a)),cy+ry*np.sin(a)+ridge,z+.018*np.cos((x+.02-z*.20)*np.pi/.07)*max(0,np.sin(a))*(z>.1)]))
fs=[]
for j in range(3):
 for i in range(n):
  a=j*n+i;c=j*n+(i+1)%n;fs.extend([(a,c,c+n),(a,c+n,a+n)])
for i in range(1,n-1):fs.extend([(0,i+1,i),(36,36+i,37+i)])
center=np.mean(vs,axis=0)
for i,(a,c,d) in enumerate(fs):
 tri=np.array([vs[a],vs[c],vs[d]])
 if np.dot(np.cross(tri[1]-tri[0],tri[2]-tri[0]),tri.mean(0)-center)<0:fs[i]=(a,d,c)
mesh(b,vs,fs,HAIR)
# Continuous skull cap supplies the back; compact temple wedges join the curls.
for sign in [-1,1]:
 v=[H([sign*x,y,z]) for x,y,z in [(.145,.43,.08),(.185,.36,.02),(.175,.28,.03),(.185,.32,-.11),(.145,.43,-.12)]]
 f=[(0,1,2),(0,2,4),(2,3,4),(0,4,1),(1,4,3),(1,3,2)]
 mesh(b,v,f if sign>0 else [(a,c,b) for a,b,c in f],HAIR)
# Short neck overlaps the jaw and collar.
loft(b,[H([0,-.025,0]),H([0,.07,0])],[(.075,.07),(.085,.07)],SKIN,6,(axes[:,0],axes[:,2]),caps=False)
# Match native Cloud's face envelope; do not resize the rig or limbs.
for part in parts:
 if part.bone==3:
  local=(part.pos-origin)@axes
  local*=np.array([.96,.96,.96])
  part.pos=local@axes.T+origin
import argparse
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=config.OUT/'task-T156/player-field-r02/CLOUD-production-raw.glb');args=ap.parse_args();out=args.out
print(intake.write_gltf(ref,parts,out,None,{'author':'codex-models','status':'WIP','concept':'CA-10-jerry','source':'adult angular face and swept hair on native Cloud joints'}));print('triangles',sum(len(p.pos) for p in parts))
