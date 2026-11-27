"""Original Elaine battle prototype, native TIFA skeleton/animations only."""
from pathlib import Path
import argparse,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
from fs7 import intake,config,templates
ap=argparse.ArgumentParser();ap.add_argument('--revision',default='r08');a=ap.parse_args()
ref=intake.load_reference(intake.resolve('battle-TIFA'));J=ref.joint;parts=[]
SKIN=(231,166,119);HAIR=(83,46,29);JACKET=(37,34,35);CREAM=(221,207,176);SKIRT=(116,51,38);TIGHTS=(61,44,39);BOOT=(45,33,28);DARK=(29,24,22);GOLD=(176,128,63)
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
# Manual TIFA mapping: the root is her chest; pelvis is its sibling bone09.
starter_doc,_=templates._read_glb(ref.starter)
RIGHT_HAND=np.array(next(n for n in starter_doc['nodes'] if n.get('name')=='weapon00')['translation'])
roles={'chest':1,'head':2,'pelvis':9,'upperarm.L':26,'forearm.L':27,'hand.L':28,'upperarm.R':31,'forearm.R':32,'hip.L':11,'thigh.L':12,'shin.L':13,'foot.L':15,'toe.L':16,'hip.R':18,'thigh.R':19,'shin.R':20,'foot.R':22,'toe.R':23}
for side in ['L','R']:
 for up,down in [('upperarm','forearm'),('forearm','hand')]:
  b=roles[up+'.'+side];p=J(b)
  if side=='R' and up=='forearm':q=RIGHT_HAND
  else:q=J(roles[down+'.'+side])
  d=q-p;rad=.10 if up=='upperarm' else .08
  loft(b,[p-d*.10,p+d*.45,q+d*.06],[(rad*.9,rad),(rad*1.1,rad),(rad*.8,rad*.8)],JACKET,6)
  if up=='forearm':oval(roles.get('hand.'+side,b),q+d*.11,[.065,.073,.065],SKIN,6,4)
 for up,down in [('thigh','shin'),('shin','foot')]:
  b=roles[up+'.'+side];p=J(b);q=J(roles[down+'.'+side]);d=q-p
  loft(b,[p-d*.08,q+d*.05],[(.075,.075),(.065,.065)],TIGHTS,6)
 for role in ['foot','toe']:
  b=roles[role+'.'+side];vs=ref.tris[ref.tri_bone==b].reshape(-1,3);lo=vs.min(0);hi=vs.max(0)
  box(b,lo,hi+[0,.025,0],BOOT)
  parts[-1].col[parts[-1].pos.mean(1)[:,1]<lo[1]+.025]*=np.array([24,20,18])/np.array(BOOT)
  if role=='foot':
   for t in [.35,.5,.65]:
    z=lo[2]+t*(hi[2]-lo[2]);x=(lo[0]+hi[0])/2;w=(hi[0]-lo[0])*.28;y=hi[1]+.027
    mesh(b,[[x-w,y,z-.004],[x+w,y,z-.004],[x+w,y,z+.004],[x-w,y,z+.004]],[(0,2,1),(0,3,2)],(114,95,72))
 # Two articulated half-wraps share a centre seam in the authoring pose.
 # The split opens for the kick animations instead of forming two trouser tubes.
 oval(roles['hip.'+side],J(roles['hip.'+side]),[.08,.09,.08],SKIRT,6,3)
 for up,down in [('thigh','shin')]:
  b=roles[up+'.'+side]
  p=(J(roles[up+'.L'])+J(roles[up+'.R']))/2+np.array([0,.14,0])
  q=(J(roles[down+'.L'])+J(roles[down+'.R']))/2-np.array([0,.03,0])
  sign=1 if side=='L' else -1
  n=6;angles=np.linspace(-np.pi/2,np.pi/2,n+1)
  top=(.24,.17);bot=(.30,.21)
  vs=[c+[sign*np.cos(t)*rx,0,np.sin(t)*rz] for c,(rx,rz) in [(p,top),(q,bot)] for t in angles];fs=[]
  for k in range(n):
   f=[(k,k+n+1,k+n+2),(k,k+n+2,k+1)]
   fs.extend([(x,z,y) for x,y,z in f] if sign==1 else f)
  mesh(b,vs,fs,SKIRT)
  # Broad cream flowers on both outer/front and rear skirt facets.
  tris=parts[-1].pos
  for k in [0,2,4,6,8,10]:
   t=tris[k];center=t.mean(0);normal=np.cross(t[1]-t[0],t[2]-t[0]);normal/=np.linalg.norm(normal)
   outward=center-(p+q)/2
   if normal@outward<0:normal=-normal
   center+=normal*.004;u=t[1]-t[0];u/=np.linalg.norm(u);v=np.cross(normal,u)
   vs=[center]+[center+(.04 if i%2==0 else .018)*(np.cos(i*np.pi/5)*u+np.sin(i*np.pi/5)*v) for i in range(10)]
   mesh(b,vs,[(0,i+1,(i+1)%10+1) for i in range(10)],(214,180,119))
b=9;p=J(b);loft(b,[p+[0,-.25,0],p+[0,.10,0]],[(.25,.17),(.20,.14)],SKIRT,6)
b=1;p=J(b);q=J(2);d=q-p
loft(b,[p-d*.7,p+d*.25,p+d*.72,q],[(.22,.15),(.18,.13),(.22,.15),(.15,.10)],JACKET,8)
# Cream blouse and lapels are original geometric panels.
mesh(b,[p+d*.15+[-.045,0,.151],p+d*.15+[.045,0,.151],q+[.06,-.02,.105],q+[-.06,-.02,.105]],[(0,1,2),(0,2,3)],CREAM)
for sign in [-1,1]:
 mesh(b,[q+[sign*.06,-.01,.11],q+[sign*.13,-.04,.09],p+d*.35+[sign*.045,0,.16]],[(0,1,2)],(57,51,50))
# Head and expressive face, projected onto the faceted skin surface.
b=2;M=ref.bones[b];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]]);origin=J(b)
HEAD_SCALE=1.12
def H(v):return origin+axes@(np.array(v)*HEAD_SCALE)
def ball(c,sc,col,n=6,lat=4):oval(b,H(c),np.array(sc)*HEAD_SCALE,col,n,lat,axes)
ball([0,.135,.02],[.135,.175,.125],SKIN,10,6);skull=parts[-1].pos.copy();local=((skull-origin)@axes)/HEAD_SCALE;cen=local.mean(1)
mask=(cen[:,2]<.0)|((np.abs(cen[:,0])>.10)&(cen[:,1]>.20))
parts[-1].col[mask]*=np.array(HAIR)/np.array(SKIN)
def face(x,y,offset=.003):
 ts=((skull-origin)@axes)/HEAD_SCALE;zs=[]
 for tri in ts:
  mat=np.column_stack([tri[1,:2]-tri[0,:2],tri[2,:2]-tri[0,:2]])
  if abs(np.linalg.det(mat))<1e-10:continue
  u,v=np.linalg.solve(mat,np.array([x,y])-tri[0,:2])
  if u>=-1e-6 and v>=-1e-6 and u+v<=1+1e-6:zs.append(tri[0,2]+u*(tri[1,2]-tri[0,2])+v*(tri[2,2]-tri[0,2]))
 return H([x,y,max(zs)+offset])
for sign in [-1,1]:
 ball([sign*.135,.125,.02],[.023,.035,.025],SKIN,5,3)
 for rx,ry,col,off in [(.028,.020,(231,222,207),.003),(.011,.015,DARK,.005)]:
  c=[sign*.056,.17];v=[face(*c,off)]+[face(c[0]+np.cos(t)*rx,c[1]+np.sin(t)*ry,off) for t in np.linspace(0,2*np.pi,7)[:-1]]
  mesh(b,v,[(0,i+1,(i+1)%6+1) for i in range(6)],col)
 mesh(b,[face(sign*x,y,.005) for x,y in [(.025,.219),(.095,.209),(.095,.225),(.025,.234)]],([(0,1,2),(0,2,3)] if sign>0 else [(0,2,1),(0,3,2)]),HAIR)
 # Hoop earring is a small open octagonal ring in the face plane.
 c=np.array([sign*.145,.08,.02]);vs=[H(c+[np.cos(t)*r,np.sin(t)*r,0]) for r in [.026,.017] for t in np.linspace(0,2*np.pi,7)[:-1]]
 mesh(b,vs,[(i,(i+1)%6,(i+1)%6+6) for i in range(6)]+[(i,(i+1)%6+6,i+6) for i in range(6)],GOLD)
ball([0,.125,.148],[.028,.035,.03],SKIN,6,4)
mesh(b,[face(x,y,.006) for x,y in [(-.052,.075),(0,.087),(.052,.075),(.033,.047),(-.033,.047)]],[(0,4,1),(1,4,3),(1,3,2)],(120,51,38))
mesh(b,[face(x,y,.008) for x,y in [(-.042,.073),(.042,.073),(.03,.059),(-.03,.059)]],[(0,2,1),(0,3,2)],CREAM)
# Big irregular crown curls; no texture or extracted hair meshes.
for c,sc in [([-.11,.27,-.005],[.10,.09,.11]),([.005,.32,.015],[.10,.085,.10]),([.105,.28,-.005],[.095,.09,.105]),([-.17,.19,-.015],[.11,.10,.11]),([.17,.19,-.015],[.11,.10,.11]),([-.16,.09,-.035],[.11,.10,.11]),([.16,.09,-.035],[.11,.10,.11]),([0,.24,-.09],[.16,.12,.09])]:ball(c,sc,HAIR,6,4)
# Only the upper two native hair joints carry visible curls. Lower ponytail
# segments are replaced by the importer's subpixel hidden tetrahedra.
for b in [4,5]:
 c=J(b)+np.array([0,.035,-.015])
 for dx,dy in [(-.14,.015),(0,-.04),(.14,.025)]:
  oval(b,c+[dx,dy,0],[.14,.13,.13],HAIR,7,4)
parts=intake.hide_unused(ref,parts)
out=config.OUT/f'task-T156/models/elaine-battle-TIFA-{a.revision}.glb'
print(intake.write_gltf(ref,parts,out,None,{'author':'codex-models','status':'WIP','source':'original procedural geometry','concept':'CA-12-elaine'}));print('triangles',sum(len(p.pos) for p in parts),out)
