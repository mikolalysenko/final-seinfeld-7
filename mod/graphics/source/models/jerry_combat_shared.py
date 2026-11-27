"""Shared Jerry combat design with native per-model eyes and an integrated smile.

Use the saved pre-repair regular CLOUD GLB as --donor. --target-source supplies
that target's native skeleton, clips, embedded TIM and installed microphones.
The original torso/limb corner data is copied from the donor without relighting;
only the rebuilt head receives a new lighting bake. No kit sources are edited.
"""
from pathlib import Path
import argparse,copy,sys,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
from fs7 import intake
from fs7.fieldmodel.gltf import Gltf,Writer,FLOAT,UINT,ELEMENT_ARRAY_BUFFER
from native_face_panels import eye_panel
from npc_native_faces import conform_edges
from surface_finish import corner_normals
SKIN=np.array([231,178,132.]);HAIR=np.array([78,43,25.]);MOUTH=np.array([112,58,42.]);WHITE=np.array([235,229,211.]);PALETTE=np.array([SKIN,HAIR,MOUTH,WHITE])

def split(vertices,point,normal,axes=(0,1)):
 yes,no=[],[]
 for a,b in zip(vertices,vertices[1:]+vertices[:1]):
  da,db=(a[list(axes)]-point)@normal,(b[list(axes)]-point)@normal
  (yes if da>=0 else no).append(a)
  if(da>=0)!=(db>=0):
   at=a+(b-a)*da/(da-db);yes.append(at);no.append(at)
 return yes,no

def planes(outline):
 poly=np.asarray(outline,float)
 if sum(p[0]*q[1]-p[1]*q[0]for p,q in zip(poly,np.roll(poly,-1,axis=0)))<0:poly=poly[::-1]
 return[(p,np.array([-(q-p)[1],(q-p)[0]]))for p,q in zip(poly,np.roll(poly,-1,axis=0))]

def triangles(vertices):
 for i in range(1,len(vertices)-1):
  t=np.asarray([vertices[0],vertices[i],vertices[i+1]])
  if np.linalg.norm(np.cross(t[1,:3]-t[0,:3],t[2,:3]-t[0,:3]))>1e-10:yield t

def paint(part,outline,colour):
 ps,cs=[],[]
 for pos,col in zip(part.pos,part.col):
  remaining=list(np.column_stack([pos,col]));outside=[]
  if pos[:,2].mean()>.06:
   for point,normal in planes(outline):
    remaining,no=split(remaining,point,normal);outside+=list(triangles(no))
   for t in triangles(remaining):t[:,3:]=colour;outside.append(t)
  else:outside=[np.column_stack([pos,col])]
  for t in outside:ps.append(t[:,:3]);cs.append(t[:,3:])
 part.pos,part.col=np.asarray(ps),np.asarray(cs)

def eye_outline(part):
 # Trace the eye below the blond brow in HICLOUD's unchanged 8bpp atlas.
 outline=np.array([(22,60),(28,50),(38,44),(57,40),(80,38),(94,43),(98,56),(86,72),(70,79),(49,79),(34,72)],float)
 outline[:,0]=(outline[:,0]+128)/128;outline[:,1]/=192
 out=[]
 for pos,uv in zip(part.pos,part.uv):
  vertices=list(np.column_stack([pos,uv]))
  for point,normal in planes(outline):vertices,_=split(vertices,point,normal,(3,4))
  out+=list(triangles(vertices))
 out=np.asarray(out);part.pos,part.uv=out[:,:,:3],out[:,:,3:];part.col=np.full(part.pos.shape,255.)

def make_head(donor,hi):
 mid=next(n['mesh']for n in donor.doc['nodes']if n.get('name')=='bone03_mesh')
 p=next(p for p in donor.doc['meshes'][mid]['primitives']if 'TEXCOORD_0'not in p['attributes']);ix=donor.accessor(p['indices']).reshape(-1)
 pos=donor.accessor(p['attributes']['POSITION'])[ix].reshape(-1,3,3);col=intake.linear_to_srgb(donor.accessor(p['attributes']['COLOR_0'])[ix,:3]).reshape(-1,3,3)*255
 # Head authoring frame: X right, Y up, Z front; source dimensions are frozen.
 pos=pos[:,:,[0,2,1]]*np.array([1,1,-1]);pos[:,:,1]-=.005;pos/=[.52,.52,.56]
 u=col.mean(1);u/=np.linalg.norm(u,axis=1)[:,None];pu=PALETTE/np.linalg.norm(PALETTE,axis=1)[:,None]
 matches=np.linalg.norm(u[:,None]-pu,axis=2);ids=matches.argmin(1);assert matches.min(1).max()<.025
 if list(np.bincount(ids)) != [58,126,2,2]:raise ValueError('Use the saved original Jerry r10 combat donor, not an already repaired output')
 # Keep the prominent nose separate: eyes must follow the skull, not its tip.
 skin=(ids==0);nose=skin&(pos[:,:,2].max(1)>.19)
 # Preserve the scalp itself, replace the three block-like curl lumps.
 y=pos[:,:,1];rings=np.array([.02,.14,.38,.46,.50])
 scalp=(ids==1)&(np.abs(y[:,:,None]-rings).min(2).max(1)<1e-5)
 brow=(ids==1)&(y.min(1)>.355)&(y.max(1)<.405)&(pos[:,:,2].min(1)>.09)
 forehead=scalp&(pos[:,:,2].mean(1)>.035)&(y.mean(1)>.38)
 parts=[intake.Part(3,pos[nose].copy(),np.broadcast_to(SKIN,pos[nose].shape).copy(),None,'ff7_color'),
        intake.Part(3,pos[brow| (scalp&~forehead)].copy(),np.broadcast_to(HAIR,pos[brow| (scalp&~forehead)].shape).copy(),None,'ff7_color')]
 # A connected swept cap: front wave, raised crown, short back.
 ringspec=[(.18,.49,.205,.065),(.11,.50,.238,.080),(.015,.49,.240,.100),(-.09,.46,.220,.080),(-.18,.425,.175,.055)]
 vertices=[];faces=[];n=16
 for z,cy,rx,ry in ringspec:
  for i in range(n):
   angle=2*np.pi*i/n
   x=np.cos(angle)*rx+.016*max(0,np.sin(angle))
   ridge=.065*(.5+.5*np.cos((x+.025-z*.15)*np.pi/.075))*max(0,np.sin(angle))**.5*np.clip((z+.22)/.30,0,1)
   vertices.append([x,cy+np.sin(angle)*ry+ridge,z])
 for j in range(len(ringspec)-1):
  for i in range(n):
   a=j*n+i;b=j*n+(i+1)%n;faces.extend([(a,b,b+n),(a,b+n,a+n)])
 # Orient once by outward test after constructing the rings.
 inner=len(vertices)
 for point in vertices[:n]:
  x=.012+(point[0]-.012)*.55;y=.505+(point[1]-.505)*.55
  vertices.append([x,y,.218+.012*np.cos((x+.025)*np.pi/.075)])
 front_center=len(vertices);vertices.append([.012,.505,.237])
 for i in range(n):
  j=(i+1)%n;faces.extend([(i,j,inner+j),(i,inner+j,inner+i),(front_center,inner+j,inner+i)])
 for i in range(1,n-1):faces.append(((len(ringspec)-1)*n,(len(ringspec)-1)*n+i,(len(ringspec)-1)*n+i+1))
 hp=np.asarray(vertices)[np.asarray(faces)];cross=np.cross(hp[:,1]-hp[:,0],hp[:,2]-hp[:,0]);center=hp.mean(1)-[0,.49,0]
 flip=np.sum(cross*center,axis=1)<0;hp[flip]=hp[flip][:,[0,2,1]]
 valley=.84+.16*(.5+.5*np.cos((hp[:,:,0]+.025-hp[:,:,2]*.15)*np.pi/.075))
 parts.append(intake.Part(3,hp,HAIR*valley[:,:,None],None,'ff7_color'))
 skull_mask=(skin&~nose)|forehead
 skull=intake.Part(3,pos[skull_mask].copy(),np.broadcast_to(SKIN,pos[skull_mask].shape).copy(),None,'ff7_color')
 paint(skull,[(-.085,.18),(.095,.195),(.068,.155),(-.065,.145)],MOUTH)
 paint(skull,[(-.062,.174),(.074,.185),(.058,.168),(-.050,.157)],WHITE)
 eyes=[]
 for side in [-1,1]:
  x0,x1=sorted([side*.032,side*.150]);rect=(x0,.278,x1,.350)
  uv=(1+18/128,34/192,1+102/128,82/192)if hi else(19/240,24/64,47/240,46/64)
  eye=eye_panel(skull,np.zeros(3),np.eye(3),1,rect,uv_rect=uv,mirror=side<0,offset=.012,front_z=.06)
  if hi:eye_outline(eye)
  eyes.append(eye)
 # Propagate every cut into adjacent hair/skin/nose faces as well.
 combined=intake.Part(3,np.concatenate([p.pos for p in parts]+[skull.pos]),np.concatenate([p.col for p in parts]+[skull.col]),None,'ff7_color')
 conform_edges(combined)
 skull=combined
 parts=[]
 center=skull.pos.mean(1)
 for side in [-1,1]:
  patch=(center[:,0]*side>.032)&(center[:,0]*side<.150)&(center[:,1]>.278)&(center[:,1]<.350)&(center[:,2]>.06)
  skull.col[patch,:,2]+=2
 parts+=[skull]+eyes
 for p in parts:
  p.pos*=np.array([.47,.58,.56]);p.pos[:,:,1]+=.005;p.pos=p.pos[:,:,[0,2,1]]*np.array([1,-1,1])
 return parts

def primitive(w,pos,col,norm,material,uv=None):
 attrs={'POSITION':pos.reshape(-1,3),'COLOR_0':intake.srgb_to_linear(np.clip(col.reshape(-1,3)/255,0,1)),'NORMAL':norm.reshape(-1,3)}
 if uv is not None:attrs['TEXCOORD_0']=uv.reshape(-1,2)
 key=np.concatenate([np.round(a,7)for a in attrs.values()],axis=1);_,keep,inv=np.unique(key,axis=0,return_index=True,return_inverse=True)
 return {'attributes':{k:w.accessor(a[keep].astype(np.float32),'VEC'+str(a.shape[1]),minmax=k=='POSITION')for k,a in attrs.items()},'indices':w.accessor(inv,'SCALAR',UINT,ELEMENT_ARRAY_BUFFER),'material':material}

def build(name,donor_path,target_path,out):
 if name not in ('CLOUD','HICLOUD'):raise ValueError('Choose CLOUD or HICLOUD')
 source,target,out=Path(donor_path),Path(target_path),Path(out)
 donor=Gltf(source);g=Gltf(target)
 out.parent.mkdir(parents=True,exist_ok=True)
 doc=copy.deepcopy(g.doc);w=Writer();intake._compact(doc,g.buffer(0),w);worlds,_=intake.node_worlds(doc)
 head=make_head(donor,name=='HICLOUD');bone_nodes={n['name']:i for i,n in enumerate(doc['nodes'])if n.get('name','').startswith('bone')and'mesh'in n}
 for dn in donor.doc['nodes']:
  if not dn.get('name','').startswith('bone')or'mesh'not in dn:continue
  target_node=bone_nodes[dn['name']];mid=doc['nodes'][target_node]['mesh']
  if dn['name']=='bone03_mesh':
   prims=[]
   # Smooth shared head normals across colour seams; bake once in target rest pose.
   coloured=[p for p in head if p.uv is None];pos=np.concatenate([p.pos for p in coloured]);col=np.concatenate([p.col for p in coloured]);norm=corner_normals(pos.reshape(-1,3)).reshape(-1,3,3)
   normal_world=norm@np.linalg.inv(worlds[target_node][:3,:3]);normal_world/=np.linalg.norm(normal_world,axis=2)[:,:,None]
   light=intake.LIGHT/np.linalg.norm(intake.LIGHT);# Adjacent front triangles must not become long ordering-table quads.
   # Restrict separation to skin; hair and coplanar mouth faces still pair.
   unit=col.mean(1);unit/=np.maximum(np.linalg.norm(unit,axis=1)[:,None],1e-9)
   protect=np.linalg.norm(unit-SKIN/np.linalg.norm(SKIN),axis=1)<.025
   edges={};neighbours=[set()for _ in pos]
   for ti,t in enumerate(pos):
    if not protect[ti]:continue
    for a,b in zip(t,np.roll(t,-1,axis=0)):
     key=tuple(sorted([tuple(np.round(a,7)),tuple(np.round(b,7))]))
     for mate in edges.get(key,[]):neighbours[ti].add(mate);neighbours[mate].add(ti)
     edges.setdefault(key,[]).append(ti)
   colours={}
   for ti in sorted(np.flatnonzero(protect),key=lambda i:-len(neighbours[i])):
    used={colours[j]for j in neighbours[ti]if j in colours};c=next(c for c in range(8)if c not in used);colours[ti]=c
    col[ti,:,2]+=2*c
   col*= (.64+.36*np.maximum(0,normal_world@light))[:,:,None]
   mat=next(i for i,m in enumerate(doc['materials'])if m['name']=='ff7_color');prims.append(primitive(w,pos,col,norm,mat))
   eyes=[p for p in head if p.uv is not None];pos=np.concatenate([p.pos for p in eyes]);uv=np.concatenate([p.uv for p in eyes]);col=np.concatenate([p.col for p in eyes]);norm=corner_normals(pos.reshape(-1,3)).reshape(-1,3,3)
   mat=next(i for i,m in enumerate(doc['materials'])if m['name']==('ff7_tex_pal0'if name=='HICLOUD'else'ff7_tex_pal1'));prims.append(primitive(w,pos,col,norm,mat,uv))
   doc['meshes'][mid]['primitives']=prims
  else:
   prims=[]
   for original in donor.doc['meshes'][dn['mesh']]['primitives']:
    p=copy.deepcopy(original);p['attributes']={k:w.accessor(donor.accessor(a),'VEC'+str(donor.accessor(a).shape[1]),minmax=k=='POSITION')for k,a in original['attributes'].items()};p['indices']=w.accessor(donor.accessor(original['indices']).reshape(-1),'SCALAR',UINT,ELEMENT_ARRAY_BUFFER)
    p['material']=next(i for i,m in enumerate(doc['materials'])if m['name']==donor.doc['materials'][original['material']]['name']);prims.append(p)
   doc['meshes'][mid]['primitives']=prims
 doc['extras'].pop('fs7_kit',None)
 doc['extras']['fs7_intake']={'author':'codex-models','source':source.name,'method':'shared original Jerry body; cut and relit head; target native clips, texture and weapons'}
 doc['extras']['fs7_jerry_shared_combat']={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'target':name,'target_source_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'smile':'cut into skull','eyes':'native atlas','status':'WIP'}
 for k,v in doc.items():
  if k not in ('buffers','bufferViews','accessors'):w.doc[k]=v
 compact=Writer();intake._compact(w.doc,bytes(w.bin),compact)
 for k,v in w.doc.items():
  if k not in ('buffers','bufferViews','accessors'):compact.doc[k]=v
 compact.save(out);return out
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--model',choices=['CLOUD','HICLOUD'],required=True)
 parser.add_argument('--donor',type=Path,required=True)
 parser.add_argument('--target-source',type=Path,required=True)
 parser.add_argument('--out',type=Path,required=True)
 args=parser.parse_args()
 print(build(args.model,args.donor,args.target_source,args.out))
