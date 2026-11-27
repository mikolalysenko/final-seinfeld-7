"""Slim field Elaine and close-ups on each instance's native TIFA skeleton.

Author unbaked colours for the field lights. Retain native anime eye banks;
flower panels share their geometry with the skirt instead of floating above it.
"""
from pathlib import Path
import argparse,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'mod/graphics/source/models'))
from fs7 import intake,config
ap=argparse.ArgumentParser();ap.add_argument('--revision');ap.add_argument('--model',default='TIFA');ap.add_argument('--out',type=Path);args=ap.parse_args()
CLOSEUP=args.model!='TIFA';args.revision=args.revision or 'r10'
ref=intake.load_reference(intake.resolve('field-TIFA'));export_ref=intake.load_reference(intake.resolve('field-'+args.model)) if CLOSEUP else ref;J=ref.joint;parts=[]
SKIN=(231,166,119);HAIR=(65,37,25);JACKET=(46,38,38);CREAM=(221,207,176);SKIRT=(144,65,43);TIGHTS=(61,44,39);BOOT=(45,33,28);DARK=(29,24,22);GOLD=(176,128,63)
def mesh(b,v,f,col,uv=None,material="vertex colour"):
 t=np.array([[v[i] for i in z] for z in f],float);n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);good=np.linalg.norm(n,axis=1)>1e-9;t=t[good];n=n[good];n/=np.linalg.norm(n,axis=1)[:,None]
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
   fs.extend([(0,i,i+1),((len(cs)-1)*n,(len(cs)-1)*n+i+1,(len(cs)-1)*n+i)])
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
  loft(b,[p-d*.12,q+d*.08],[(rad,rad),(rad*.85,rad*.85)],JACKET,6)
 c=J(hand)
 v=[c+np.array([x,y,z])*.8 for x,y,z in [(-.065,.02,-.065),(.065,.02,-.065),(-.075,-.12,-.035),(.075,-.12,-.035),(-.07,.015,.075),(.07,.015,.075),(-.08,-.11,.07),(.08,-.11,.07)]]
 mesh(hand,v,[(0,2,3),(0,3,1),(4,5,7),(4,7,6),(0,1,5),(0,5,4),(2,6,7),(2,7,3),(0,4,6),(0,6,2),(1,3,7),(1,7,5)],SKIN)
 for b,nxt in [(shin,foot)]:
  p=J(b);q=J(nxt);d=q-p
  loft(b,[p-d*.06,q+d*.06],[(.07,.07),(.06,.06)],TIGHTS,5)
 # Flat chunky boots; front is +Z.
 c=J(foot)
 # Rounded toe box, ankle shaft and broad flat sole are distinct forms.
 outline=[(-.08,-.06),(-.095,.07),(-.07,.16),(.07,.16),(.095,.07),(.08,-.06)]
 v=[c+[x,y,z] for y in [-.09,.015] for x,z in outline]
 for i in range(6,12):v[i][0]=c[0]+(v[i][0]-c[0])*.82;v[i][1]+=.025 if v[i][2]<c[2]+.07 else 0
 f=[]
 for i in range(6):j=(i+1)%6;f.extend([(i,j,j+6),(i,j+6,i+6)])
 f.extend([(0,i+1,i) for i in range(1,5)]+[(6,6+i,7+i) for i in range(1,5)])
 mesh(foot,v,f,BOOT)
 loft(foot,[c+[0,0,-.02],c+[0,.09,-.02]],[(.07,.065),(.065,.06)],BOOT,4,caps=False)
 for yy,zz in [(.05,.045)]:
  mesh(foot,[c+[-.037,yy,zz],c+[.037,yy,zz],c+[.037,yy+.008,zz],c+[-.037,yy+.008,zz]],[(0,1,2),(0,2,3)],(137,113,77))
 # Back half-wrap plus one deliberately triangulated floral front panel.
 # A shared inner/outer ring encodes the petals without coplanar overlays.
 angles=np.linspace(-np.pi/2,0,4)
 vs=[c+[sign*np.cos(t)*rx,0,np.sin(t)*rz] for c,(rx,rz) in [(np.array([0,.72,0]),(.19,.13)),(np.array([0,.33,.01]),(.235,.16))] for t in angles]
 fs=[]
 for k in range(3):
  faces=[(k,k+4,k+5),(k,k+5,k+1)]
  fs.extend([(x,z,y)for x,y,z in faces] if sign==1 else faces)
 mesh(thigh,vs,fs,SKIRT)
 def panel(u,v):
  rx=.235*(1-v)+.19*v;rz=.16*(1-v)+.13*v
  return [sign*rx*(1-u),.33+.39*v,.01*(1-v)+rz*u]
 n=15;outer=[];inner=[]
 for i in range(n):
  t=i*2*np.pi/n;u,v=np.cos(t),np.sin(t);edge=.5/max(abs(u),abs(v))
  outer.append((.5+edge*u,.5+edge*v))
  r=.45 if i%3==2 else 1
  inner.append((.5+.34*r*u,.52+.22*r*v))
 vs=[panel(*uv)for uv in outer+inner]+[panel(.5,.52)]
 skirt_faces=[];flower_faces=[]
 for i in range(n):
  j=(i+1)%n;skirt_faces.extend([(i,j,j+n),(i,j+n,i+n)]);flower_faces.append((2*n,i+n,j+n))
 if sign==1:
  skirt_faces=[(x,z,y)for x,y,z in skirt_faces];flower_faces=[(x,z,y)for x,y,z in flower_faces]
 mesh(thigh,vs,skirt_faces,SKIRT)
 mesh(thigh,vs,flower_faces,(224,183,115))
oval(9,J(9),[.07,.065,.07],JACKET,4,3)
p=J(1);loft(1,[p+[0,-.08,0],p+[0,.13,0]],[(.205,.145),(.165,.12)],JACKET,6,caps=False)
b=2;p=J(b);q=J(3);d=q-p
loft(b,[p-d*.95,p-d*.25,p+d*.55,q],[(.205,.145),(.165,.12),(.195,.135),(.105,.075)],JACKET,8,caps=False)
coat=parts[-1].pos.copy()
def surface(ts,x,y,offset=.01):
 zs=[]
 for t in ts:
  mat=np.column_stack([t[1,:2]-t[0,:2],t[2,:2]-t[0,:2]])
  if abs(np.linalg.det(mat))<1e-10:continue
  u,v=np.linalg.solve(mat,np.array([x,y])-t[0,:2])
  if u>=-1e-6 and v>=-1e-6 and u+v<=1+1e-6:zs.append(t[0,2]+u*(t[1,2]-t[0,2])+v*(t[2,2]-t[0,2]))
 return np.array([x,y,max(zs)+offset])
from mesh_paint import paint_front
paint_front(parts[-1],np.zeros(3),np.eye(3),[(-.035,p[1]-.04),(.035,p[1]-.04),(.065,q[1]-.015),(-.065,q[1]-.015)],CREAM)
for sign in [-1,1]:
 pts=[(sign*.055,q[1]-.02),(sign*.145,p[1]+.12),(sign*.035,p[1]-.035)]
 mesh(b,[surface(coat,x,y,.018) for x,y in pts],[(2,1,0)] if sign>0 else [(0,1,2)],(65,55,49))

b=3;M=ref.bones[b];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]]);origin=J(b)
def H(v):return origin+axes@np.asarray(v)
def ball(c,sc,col,n=5,lat=4):oval(b,H(c),sc,col,n,lat,axes)
outline=[(-.7,1),(.7,1),(1,.50),(1,-.45),(.65,-1),(-.65,-1),(-1,-.45),(-1,.50)]
rings=[(.025,.085,.085),(.10,.135,.115),(.275,.165,.135),(.39,.08,.065)]
v=[H([x*rx,y,z*rz]) for y,rx,rz in rings for x,z in outline];f=[]
for k in range(3):
 for i in range(8):j=(i+1)%8;a0=k*8+i;a1=k*8+j;f.extend([(a0,a0+8,a1+8),(a0,a1+8,a1)])
for i in range(1,7):f.append((0,i+1,i)) # top is fully inside the hair cap
mesh(b,v,[(a,c,d) if i>=48 else (a,d,c)for i,(a,c,d)in enumerate(f)],SKIN);skull=parts[-1].pos.copy()
local=(skull-origin)@axes;cen=local.mean(1);parts[-1].col[(cen[:,2]<-.025)&(cen[:,1]>.12)]=HAIR

def face(x,y,offset=.007):
 ts=(skull-origin)@axes;zs=[]
 for t in ts:
  mat=np.column_stack([t[1,:2]-t[0,:2],t[2,:2]-t[0,:2]])
  if abs(np.linalg.det(mat))<1e-10:continue
  u,v=np.linalg.solve(mat,np.array([x,y])-t[0,:2])
  if u>=-1e-6 and v>=-1e-6 and u+v<=1+1e-6:zs.append(t[0,2]+u*(t[1,2]-t[0,2])+v*(t[2,2]-t[0,2]))
 return H([x,y,max(zs)+offset])
for sign in [-1,1]:
 xy=[(sign*.025,.205),(sign*.115,.205),(sign*.115,.278),(sign*.025,.278)];f=[(0,1,2),(0,2,3)]if sign>0 else[(0,2,1),(0,3,2)]
 uv=np.array([[3/32,29/32],[28/32,29/32],[28/32,16/32],[3/32,16/32]])[np.array(f)];uv[...,0]+=sign>0
 mesh(b,[face(x,y,.012)for x,y in xy],f,CREAM,uv,'eye')
 mesh(b,[face(sign*x,y,.014)for x,y in[(.023,.298),(.115,.288),(.112,.307),(.03,.318)]],f,HAIR)
 ball([sign*.166,.207,.006],[.025,.043,.025],SKIN,3,3)
 n=4;c=np.array([sign*.173,.135,.075]);v=[H(c+[np.cos(t)*r,np.sin(t)*r,0])for r in[.029,.017]for t in np.arange(n)*2*np.pi/n]
 mesh(b,v,[(i,(i+1)%n,(i+1)%n+n)for i in range(n)]+[(i,(i+1)%n+n,i+n)for i in range(n)],GOLD)
mesh(b,[face(-.018,.245),face(.018,.245),face(-.028,.175),face(.028,.175),H([0,.185,.17])],[(0,2,4),(0,4,1),(1,4,3),(2,3,4)],SKIN)
mesh(b,[face(x,y,.012)for x,y in[(-.063,.137),(.064,.141),(.04,.117),(-.042,.113)]],[(0,2,1),(0,3,2)],(132,56,43))
mesh(b,[face(x,y,.024)for x,y in[(-.048,.135),(.052,.139),(.035,.127),(-.033,.123)]],[(0,2,1),(0,3,2)],CREAM)
# Broad shoulder-length curls with a swept part; no inherited ponytail planes.
# One continuous back curl shell, open towards the face. Varying the rings
# makes a wavy outline without the giant diamond of an octahedral back mass.
angles=np.linspace(-2.25,2.25,9);v=[]
for row,(y,rx,rz) in enumerate([(-.075,.19,.12),(.095,.245,.17),(.285,.235,.16),(.405,.12,.08)]):
 for i,t in enumerate(angles):
  wave=.022*np.cos(i*np.pi)*(1 if row in (0,3) else -.5)
  curl=1+.08*np.cos(i*np.pi+row*np.pi)
  v.append(H([np.sin(t)*rx*curl,y+wave,-.055-np.cos(t)*rz*curl]))
f=[]
for j in range(3):
 for i in range(8):
  a=j*9+i;f.extend([(a,a+1,a+10),(a,a+10,a+9)])
for i in range(1,8):f.extend([(0,i+1,i),(27,27+i,28+i)])
# Orient each strip away from the centre of the hair mass.
centre=H([0,.20,-.06])
for i,(a,c,d) in enumerate(f):
 tri=np.array([v[a],v[c],v[d]])
 if np.dot(np.cross(tri[1]-tri[0],tri[2]-tri[0]),tri.mean(0)-centre)<0:f[i]=(a,d,c)
mesh(b,v,f,HAIR)
for c,sc in [([-.11,.345,.045],[.095,.105,.105]),([.02,.405,.01],[.115,.085,.115]),([.135,.325,.01],[.09,.11,.10])]:
 ball(c,sc,HAIR,5 if abs(c[0])>.1 else 6,4)
for sign in [-1,1]:ball([sign*.18,.06,.025],[.075,.14,.085],HAIR,4,3)
loft(b,[H([0,-.035,0]),H([0,.065,0])],[(.06,.06),(.065,.06)],SKIN,4,(axes[:,0],axes[:,2]),caps=False)
from fs7.preview.rigs import tetra
tris=np.asarray(tetra(J(5),.002));mesh(5,tris.reshape(-1,3),np.arange(len(tris)*3).reshape(-1,3),HAIR)
if CLOSEUP:
 # Transfer bone-local geometry; every instance keeps its own native rig/clips.
 for part in parts:
  inv=np.linalg.inv(ref.bones[part.bone]);local=part.pos@inv[:3,:3].T+inv[:3,3]
  local=np.rint(local*512)/512
  M=export_ref.bones[part.bone];part.pos=local@M[:3,:3].T+M[:3,3]
out=args.out or config.OUT/f'task-T156/models/elaine-field-{args.model}-{args.revision}.glb'
out.parent.mkdir(parents=True,exist_ok=True)
print(intake.write_gltf(export_ref,parts,out,None,{'author':'codex-models','status':'WIP','source':'slim native-scale blazer, shared triangular flower panels and anime-eye head','concept':'CA-12-elaine'}));print('triangles',sum(len(p.pos)for p in parts),out)
