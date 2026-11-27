"""Slim diamond-section steel letter opener with a real open brass grip.

Replaces SEFIROS's sixteen weapon sections or ENEMY332's one section. Keep
native weapon joints/tracks, weld matching corners and bake colour once.
"""
from pathlib import Path
import argparse,sys,numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'mod/graphics/source/models'))
from fs7 import intake,templates
from fs7.fieldmodel.gltf import Writer,UINT,ELEMENT_ARRAY_BUFFER
from elaine_combat import ring_mesh,mesh

def design(kind,tier,lit=True):
 parts=[];silver=np.array([206,216,226.]);gold=np.array([190,145,69.])
 rings=[]
 for z,w,t in [(.065,.032,.012),(.20,.062,.013),(1.87,.040,.010),(2.18,0,0)]:rings.append([[t,0,z],[0,w,z],[-t,0,z],[0,-w,z]])
 blade=ring_mesh(0,rings,silver,parts)
 # Distinct broad planes give the blade a polished diamond section.
 blade.col[blade.pos.mean(1)[:,0]<0]*=.75
 ring_mesh(0,[[[.023*np.cos(a),.061*np.sin(a),z]for a in np.arange(6)*2*np.pi/6]for z in [.015,.075]],gold,parts)
 # A leather tang runs through both fists and joins the blade collar. The
 # pierced brass leaf surrounds the wrap and remains visible at the pommel.
 angles=np.arange(6)*np.pi/3
 def collar(start,end,radius,colour):
  ring_mesh(0,[[[radius*np.cos(a),radius*np.sin(a),z] for a in angles] for z in (start,end)],colour,parts)
 collar(-.277,.023,.023,np.array([96.,62.,43.]))
 collar(-.30,-.267,.033,gold)
 collar(-.045,-.025,.031,gold)
 yz=np.array([[0,-.30],[.035,-.26],[.05,-.17],[.035,-.08],[0,-.02],[-.035,-.08],[-.05,-.17],[-.035,-.26]])
 inner=(yz-[0,-.16])*.62+[0,-.16];v=[];f=[]
 for x in [-.012,.012]:
  for ring in [yz,inner]:v.extend([[x,y,z]for y,z in ring])
 for i in range(8):
  j=(i+1)%8
  f.extend([(i,j,j+8),(i,j+8,i+8),(16+i,24+j,16+j),(16+i,24+i,24+j),(i,16+i,16+j),(i,16+j,j),(8+i,8+j,24+j),(8+i,24+j,24+i)])
 mesh(0,v,f,gold,parts)
 pos=np.concatenate([p.pos for p in parts]);col=np.concatenate([p.col for p in parts]);n=np.cross(pos[:,1]-pos[:,0],pos[:,2]-pos[:,0]);n/=np.linalg.norm(n,axis=1)[:,None];light=np.array([.3,.8,.5]);light/=np.linalg.norm(light)
 if lit:col*=(.72+.28*np.maximum(0,n@light))[:,None,None]
 return pos,col

def attach(source,out):
    doc,blob=templates._read_glb(Path(source));name=doc['extras']['fs7']['model']
    if name not in ['SEFIROS','ENEMY332']:raise ValueError('Expected a Newman combat model')
    slots=[('letter-opener',0)]*(16 if name=='SEFIROS'else 1)
    writer=Writer();intake._compact(doc,blob,writer)
    material=next((i for i,m in enumerate(doc['materials']) if m.get('name')=='ff7_color'),None)
    if material is None:
        material=len(doc['materials'])
        doc['materials'].append({'name':'ff7_color','pbrMetallicRoughness':{'metallicFactor':0,'roughnessFactor':1}})
    roots=doc['scenes'][doc.get('scene',0)]['nodes']
    base=next(n for n in doc['nodes']if n.get('name')=='weapon00')
    for slot in range(1,len(slots)):
        if any(n.get('name')==f'weapon{slot:02}'for n in doc['nodes']):continue
        node={k:v for k,v in base.items()if k not in ('name','children')}
        node.update(name=f'weapon{slot:02}',children=[len(doc['nodes'])+1]);roots.append(len(doc['nodes']))
        doc['nodes'].extend([node,{'name':f'weapon{slot:02}_mesh'}])
    rows=[]
    for slot,(kind,tier)in enumerate(slots):
        node=next(n for n in doc['nodes']if n.get('name')==f'weapon{slot:02}')
        meshnode=next(n for n in doc['nodes']if n.get('name')==f'weapon{slot:02}_mesh')
        tri,col=design(kind,tier);tri=tri.copy()
        flat=tri.reshape(-1,3);rgb=intake.srgb_to_linear(col.reshape(-1,3)/255)
        # Weld positions only when colours match; deliberate cover/page seams survive.
        lookup={};keep=[];indices=[]
        for i,row in enumerate(np.round(np.column_stack([flat,rgb]),7)):
            key=tuple(row)
            if key not in lookup:lookup[key]=len(keep);keep.append(i)
            indices.append(lookup[key])
        pa=writer.accessor(flat[keep].astype(np.float32),'VEC3',minmax=True);ca=writer.accessor(rgb[keep].astype(np.float32),'VEC3');ix=writer.accessor(np.array(indices,dtype=np.uint32),'SCALAR',UINT,ELEMENT_ARRAY_BUFFER)
        mid=len(doc['meshes']);doc['meshes'].append({'name':f'newman_{kind}_{tier}','primitives':[{'attributes':{'POSITION':pa,'COLOR_0':ca},'indices':ix,'material':material}]});meshnode['mesh']=mid
        rows.append({'slot':slot,'kind':kind,'tier':tier,'triangles':len(tri),'vertices':len(keep)})
    for k in ('nodes','scenes','scene','skins','animations','meshes','materials','textures','samplers','images','extras'):
        if k in doc:writer.doc[k]=doc[k]
    writer.doc['asset']={'version':'2.0','generator':'Newman original letter opener'}
    writer.doc.setdefault('extras',{})['fs7_newman_letter_opener']={'concept':'CA-20-newman-letter-opener','slots':rows,'lighting':'single baked colour pass'}
    # Remove superseded native mesh buffers rather than accumulating unused source data.
    used=sorted({n['mesh']for n in doc['nodes']if 'mesh'in n});mapping={m:i for i,m in enumerate(used)}
    writer.doc['meshes']=[doc['meshes'][i]for i in used]
    for n in writer.doc['nodes']:
        if 'mesh'in n:n['mesh']=mapping[n['mesh']]
    compact=Writer();intake._compact(writer.doc,bytes(writer.bin),compact)
    for k,v in writer.doc.items():
        if k not in ('buffers','bufferViews','accessors'):compact.doc[k]=v
    compact.save(Path(out));return rows




if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();print(attach(a.source,a.out))
