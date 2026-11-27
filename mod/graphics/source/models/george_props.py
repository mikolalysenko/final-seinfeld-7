"""Original arm props in the original forearm weapon frame."""
from pathlib import Path
import sys,argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
from fs7 import intake,templates
from fs7.fieldmodel.gltf import Writer,UINT,ELEMENT_ARRAY_BUFFER
# Runtime file/attack groups matter: melee golf/mitt, ranged blueprint/toupee.
# KERNEL weapon record byte9: high nibble selects file, low nibble selects weapon slot.
# Assault Gun33 -> slot2; Cannon Ball34 -> slot1 (not sequential item order).
SLOTS=[('tube',0),('golf',0),('tube',1),('mitt',0),('tube',2),('golf',1),('tube',3),('toupee',0),('tube',2),('mitt',1),('toupee',1),('golf',3),('toupee',2),('mitt',3),('tube',3),('toupee',3)]
def design(kind,tier,compact=False):
 parts=[]
 def emit(v,f,col):
  t=np.asarray(v,float)[np.asarray(f)];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);good=np.linalg.norm(n,axis=1)>1e-8;t=t[good];n=n[good];n/=np.linalg.norm(n,axis=1)[:,None]
  light=np.array([.3,.8,.5]);light/=np.linalg.norm(light);c=np.repeat(((.82+.18*np.maximum(0,n@light))[:,None]*col)[:,None,:],3,axis=1);parts.append((t,c))
 def tube(zs,rs,col,n=6,center=(0,0),caps=True):
  v=[[center[0]+r*np.cos(i*2*np.pi/n),center[1]+r*np.sin(i*2*np.pi/n),z] for z,r in zip(zs,rs) for i in range(n)];f=[]
  for k in range(len(zs)-1):
   for i in range(n):
    a=k*n+i;b=k*n+(i+1)%n;f.extend([(a,b,b+n),(a,b+n,a+n)])
  if caps:
   for i in range(1,n-1):f.extend([(0,i+1,i),((len(zs)-1)*n,(len(zs)-1)*n+i,(len(zs)-1)*n+i+1)])
  emit(v,f,col)
 def box(lo,hi,col):
  v=[[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]
  emit(v,[(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)],col)
 def oval(c,sc,col,n=6,lat=4):
  v=[];ph=np.linspace(-np.pi/2,np.pi/2,lat)
  for p in ph:
   v.extend([np.array(c)+np.array([np.cos(t)*np.cos(p)*sc[0],np.sin(p)*sc[1],np.sin(t)*np.cos(p)*sc[2]]) for t in np.linspace(0,2*np.pi,n,endpoint=False)])
  f=[]
  for k in range(lat-1):
   for i in range(n):a=k*n+i;b=k*n+(i+1)%n;f.extend([(a,a+n,b+n),(a,b+n,b)])
  emit(v,f,col)
 dark=(43,35,29);metal=[(131,141,150),(183,188,192),(181,145,74),(221,192,112)][tier]
 tube([-.16,-.08],[.145,.145],dark,6)
 if kind=='tube':
  body=[(169,132,85),(140,121,91),(95,112,128),(70,87,108)][tier]
  tube([-.08,.52],[.125,.125],body,8,caps=not compact)
  for z in [-.06,.39]:tube([z,z+.055],[.134,.134],dark,8,caps=False)
  tube([.52,.56],[.137,.137],metal,8,caps=False)
  if compact:
   # One planar roll end replaces three stacked, mutually hidden cylinders.
   # Its nested rings retain the cream paper and dark rolled-paper line.
   radii=[.137,.112,.07,.059]
   v=[[r*np.cos(a),r*np.sin(a),.56]for r in radii for a in np.arange(8)*np.pi/4]
   for row,col in enumerate([metal,(226,223,202),(110,105,91)]):
    f=[]
    for i in range(8):
     a=row*8+i;b=row*8+(i+1)%8
     f.extend([(a,b,b+8),(a,b+8,a+8)])
    emit(v,f,col)
   emit(v,[(24,24+i,25+i)for i in range(1,7)],(226,223,202))
  else:
   tube([.555,.565],[.112,.112],(226,223,202),8)
   tube([.566,.568],[.07,.07],(110,105,91),8)
   tube([.569,.571],[.059,.059],(226,223,202),8)
 elif kind=='golf':
  tube([-.08,.25],[.034,.034],dark,6)
  tube([.22,1.02],[.018,.012],metal,6)
  box([-.04,-.055,.98],[.21,.055,1.10],metal)
  box([-.03,-.045,1.101],[.20,.045,1.107],(74,78,80))
 elif kind=='mitt':
  red=[(159,40,32),(47,88,112),(122,54,88),(193,147,49)][tier]
  tube([-.08,.06],[.14,.15],metal,6)
  oval([0,0,.24],[.155,.12,.27],red,8,5)
  oval([.15,-.01,.14],[.09,.08,.15],red,6,4)
  for z in [.13,.25,.37]:box([-.11,.112,z-.004],[.11,.116,z+.004],tuple(int(x*.65) for x in red))
 elif kind=='toupee':
  tube([-.08,.07,.40,.46],[.12,.15,.15,.18],metal,8)
  tube([.461,.465],[.145,.145],(40,31,23),8)
  hair=[(63,37,22),(31,27,25),(112,70,30),(157,147,119)][tier]
  for x,z in [(-.06,.48),(.04,.50)]:oval([x,.015,z],[.09,.10,.08],hair,6,4)
 return np.concatenate([x[0] for x in parts]),np.concatenate([x[1] for x in parts])
def attach(path,out):
 doc,blob=templates._read_glb(Path(path));source=next(n for n in doc['nodes'] if n.get('name')=='weapon00');meshnode=next(n for n in doc['nodes'] if n.get('name')=='weapon00_mesh')
 assert not any(n.get('name')=='weapon01' for n in doc['nodes'])
 w=Writer();intake._compact(doc,blob,w);mat=len(doc['materials']);doc['materials'].append({'name':'ff7_color','pbrMetallicRoughness':{'baseColorFactor':[1,1,1,1]}});mids={}
 for kind,tier in sorted(set(SLOTS)):
  t,c=design(kind,tier);flat=t.reshape(-1,3);pos=w.accessor(flat.astype(np.float32),'VEC3',minmax=True);col=w.accessor(intake.srgb_to_linear(c.reshape(-1,3)/255).astype(np.float32),'VEC3');idx=w.accessor(np.arange(len(flat),dtype=np.uint32),'SCALAR',UINT,ELEMENT_ARRAY_BUFFER)
  mid=meshnode['mesh'] if (kind,tier)==SLOTS[0] else len(doc['meshes']);mesh={'name':f'george_{kind}_{tier}','primitives':[{'attributes':{'POSITION':pos,'COLOR_0':col},'indices':idx,'material':mat}]}
  if (kind,tier)==SLOTS[0]:doc['meshes'][mid]=mesh
  else:doc['meshes'].append(mesh)
  mids[kind,tier]=mid;print(kind,tier,len(t),'triangles')
 roots=doc['scenes'][doc.get('scene',0)]['nodes']
 for slot,key in enumerate(SLOTS[1:],1):
  node={k:v for k,v in source.items() if k not in ('children','name')};node.update(name=f'weapon{slot:02}',children=[len(doc['nodes'])+1]);roots.append(len(doc['nodes']));doc['nodes'].extend([node,{'name':f'weapon{slot:02}_mesh','mesh':mids[key]}])
 for k in ('nodes','scenes','scene','skins','animations','meshes','materials','textures','samplers','images','extras'):
  if k in doc:w.doc[k]=doc[k]
 w.doc['asset']={'version':'2.0','generator':'Original George arm-prop family'};w.save(Path(out));print(out)
if __name__=='__main__':attach(sys.argv[1],sys.argv[2])
