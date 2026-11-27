"""Original purse geometry; append after body intake, retaining native weapon clips."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
from fs7 import intake,templates
from fs7.fieldmodel.gltf import Writer,UINT,ELEMENT_ARRAY_BUFFER
SLOTS=[(kind,tier) for kind in ['tote','leather','carpet','vintage'] for tier in range(4)]
def design(kind,tier,compact=False):
 parts=[]
 def emit(v,f,col):
  t=np.asarray(v,float)[np.asarray(f)];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);good=np.linalg.norm(n,axis=1)>1e-9;t=t[good];n=n[good];n/=np.linalg.norm(n,axis=1)[:,None]
  light=np.array([.3,.8,.5]);light/=np.linalg.norm(light);c=np.repeat(((.82+.18*np.maximum(0,n@light))[:,None]*col)[:,None,:],3,axis=1);parts.append((t,c))
 def box(lo,hi,col):
  v=[[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]
  emit(v,[(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)],col)
 def bag(rings,col,open_top=False):
  # Chamfered rectangular perimeter; y goes from bottom to top.
  outline=[(-1,-.6),(-.8,-1),(.8,-1),(1,-.6),(1,.6),(.8,1),(-.8,1),(-1,.6)]
  vs=[[x*w,y,z*d] for y,w,d in rings for x,z in outline];fs=[]
  for k in range(len(rings)-1):
   for i in range(8):a=k*8+i;b=k*8+(i+1)%8;fs.extend([(a,b,b+8),(a,b+8,a+8)])
  for i in range(1,7):fs.append((0,i+1,i))
  if not open_top:
   a=(len(rings)-1)*8
   for i in range(1,7):fs.append((a,a+i,a+i+1))
  emit(vs,[(a,c,b) for a,b,c in fs],col)
 def handle(width,base,top,z,col):
  # A continuous closed ribbon with a real opening, not a filled disk.
  xy=[(-width,base),(-width*.92,base*.35+top*.65),(-width*.50,top-.012),(0,top),(width*.50,top-.012),(width*.92,base*.35+top*.65),(width,base)]
  if compact:
   xy=[(-width,base),(-width*.80,top-.025),(0,top),(width*.80,top-.025),(width,base)]
  v=[]
  for i,(x,y) in enumerate(xy):
   a=np.array(xy[max(0,i-1)]);b=np.array(xy[min(len(xy)-1,i+1)]);t=b-a;t/=np.linalg.norm(t);normal=np.array([-t[1],t[0]])*.012
   for sign,dz in [(-1,-.007),(1,-.007),(1,.007),(-1,.007)]:v.append([x+sign*normal[0],y+sign*normal[1],z+dz])
  f=[]
  for k in range(len(xy)-1):
   for i in range(4):a=k*4+i;b=k*4+(i+1)%4;f.extend([(a,b,b+4),(a,b+4,a+4)])
  end=(len(xy)-1)*4
  f.extend([(0,2,1),(0,3,2),(end,end+1,end+2),(end,end+2,end+3)]);emit(v,f,col)
 def bloom(x,y,z,col):
  v=[[x,y,z]]+[[x+np.cos(t)*(.033 if i%2==0 else .014),y+np.sin(t)*(.033 if i%2==0 else .014),z] for i,t in enumerate(np.arange(10)*np.pi/5)]
  faces=[(0,i+1,(i+1)%10+1) for i in range(10)]
  emit(v,faces if z>0 else [(a,c,b) for a,b,c in faces],col)
 brass=[(153,111,54),(178,140,73),(191,151,75),(220,184,98)][tier]
 if kind=='tote':
  canvas=[(197,177,133),(178,166,133),(153,161,139),(205,192,157)][tier];trim=[(128,53,36),(91,64,43),(61,79,82),(115,68,42)][tier]
  bag([(-.35,.135,.055),(-.12,.16,.06)],canvas,True)
  box([-.137,-.35,-.057],[.137,-.29,.057],trim)
  box([-.14,-.136,-.045],[.14,-.132,.045],(68,55,39))
  for z in [-.06,.06]:handle(.10,-.12,.025,z,canvas)
 elif kind=='leather':
  color=[(43,34,31),(57,39,29),(49,38,46),(32,39,36)][tier]
  bag([(-.33,.14,.052),(-.28,.16,.065),(-.14,.14,.055)],color)
  handle(.115,-.14,.025,0,color)
  box([-.13,-.25,.052],[.13,-.145,.066],tuple(int(x*1.15) for x in color))
  box([-.022,-.267,.067],[.022,-.229,.079],brass)
  box([-.011,-.253,.080],[.011,-.245,.086],(54,39,28))
 elif kind=='carpet':
  color=[(78,92,73),(105,68,61),(73,80,108),(103,87,55)][tier]
  bag([(-.35,.18,.07),(-.20,.17,.075),(-.12,.135,.05)],color)
  handle(.105,-.12,.025,0,(110,53,34))
  for z in [-.076,.076]:
   for x,y in [(-.075,-.23),(.07,-.27),(0,-.18)]:bloom(x,y,z,(195,143,77) if x else (159,75,50))
  box([-.13,-.139,-.052],[.13,-.12,.052],brass)
 else:
  color=[(119,49,31),(87,39,46),(60,48,37),(145,70,42)][tier]
  bag([(-.33,.17,.07),(-.21,.16,.065),(-.13,.125,.045)],color)
  handle(.10,-.13,.025,0,(88,44,30))
  for x in [-.132,.123]:box([x,-.21,.048],[x+.009,-.125,.056],brass)
  box([-.132,-.133,.048],[.132,-.124,.056],brass)
  for x in [-.02,.02]:box([x-.012,-.123,-.01],[x+.012,-.096,.012],brass)
 t=np.concatenate([p[0] for p in parts]);c=np.concatenate([p[1] for p in parts])
 return t,c

def attach(path,out):
 doc,blob=templates._read_glb(Path(path));source=next(n for n in doc['nodes'] if n.get('name')=='weapon00');meshnode=next(n for n in doc['nodes'] if n.get('name')=='weapon00_mesh')
 assert not any(n.get('name')=='weapon01' for n in doc['nodes'])
 x,y,z,w=source['rotation'];R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
 writer=Writer();intake._compact(doc,blob,writer);mat=len(doc['materials']);doc['materials'].append({'name':'ff7_color','pbrMetallicRoughness':{'baseColorFactor':[1,1,1,1]}});mids={}
 for kind,tier in SLOTS:
  tri,col=design(kind,tier);tri=tri@R # world-upright design into the original weapon frame
  flat=tri.reshape(-1,3);pos=writer.accessor(flat.astype(np.float32),'VEC3',minmax=True);colors=writer.accessor(intake.srgb_to_linear(col.reshape(-1,3)/255).astype(np.float32),'VEC3');idx=writer.accessor(np.arange(len(flat),dtype=np.uint32),'SCALAR',UINT,ELEMENT_ARRAY_BUFFER)
  mid=meshnode['mesh'] if (kind,tier)==SLOTS[0] else len(doc['meshes']);mesh={'name':f'elaine_{kind}_{tier}','primitives':[{'attributes':{'POSITION':pos,'COLOR_0':colors},'indices':idx,'material':mat}]}
  if (kind,tier)==SLOTS[0]:doc['meshes'][mid]=mesh
  else:doc['meshes'].append(mesh)
  mids[kind,tier]=mid;print(kind,tier,len(tri),'triangles')
 roots=doc['scenes'][doc.get('scene',0)]['nodes']
 for slot,key in enumerate(SLOTS[1:],1):
  node={k:v for k,v in source.items() if k not in ('children','name')};node.update(name=f'weapon{slot:02}',children=[len(doc['nodes'])+1]);roots.append(len(doc['nodes']));doc['nodes'].extend([node,{'name':f'weapon{slot:02}_mesh','mesh':mids[key]}])
 for k in ('nodes','scenes','scene','skins','animations','meshes','materials','textures','samplers','images','extras'):
  if k in doc:writer.doc[k]=doc[k]
 writer.doc['asset']={'version':'2.0','generator':'Original Elaine purse family'};writer.save(Path(out));print(out)
if __name__=='__main__':attach(sys.argv[1],sys.argv[2])
