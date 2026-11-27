"""Four original coffee-table book designs across YUFI's 16 native weapon slots.

No texture atlas changes: covers, inset emblems, page edges and table legs use
baked vertex colour. Each slot retains its original joint and animation track.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
from fs7 import intake,templates
from fs7.fieldmodel.gltf import Writer,UINT,ELEMENT_ARRAY_BUFFER

SLOTS=[(kind,tier)for kind in ['thin','glossy','table','deluxe']for tier in range(4)]


def design(kind,tier):
    triangles=[];colours=[]
    cover=np.array([(118,27,40),(139,35,44),(102,29,43),(149,42,42)][tier],float)
    gold=np.array([(192,153,73),(214,177,94),(211,166,66),(228,191,106)][tier],float)
    paper=np.array([232,215,171.])
    w,h,t={'thin':(.18,.128,.021),'glossy':(.205,.145,.037),'table':(.205,.145,.034),'deluxe':(.218,.155,.045)}[kind]
    def emit(v,f,col):
        tri=np.asarray(v,float)[np.asarray(f,int)]
        n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);ln=np.linalg.norm(n,axis=1)
        if np.any(ln<1e-10):raise ValueError('Degenerate book triangle')
        n/=ln[:,None];light=np.array([.3,.8,.5]);light/=np.linalg.norm(light)
        c=np.repeat(((.72+.28*np.maximum(0,n@light))[:,None]*col)[:,None,:],3,axis=1)
        triangles.append(tri);colours.append(c)
    def box(lo,hi,col,front=True,back=True):
        v=[[x,y,z]for x in [lo[0],hi[0]]for y in [lo[1],hi[1]]for z in [lo[2],hi[2]]]
        f=[(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6)]
        if back:f.extend([(0,2,6),(0,6,4)])
        if front:f.extend([(1,5,7),(1,7,3)])
        emit(v,f,col)
    # Continuous page block, with two darker edge bands instead of many thin leaves.
    for i,(z0,z1)in enumerate(zip(np.linspace(-t,t,4)[:-1],np.linspace(-t,t,4)[1:])):
        box([-w+.012,-h+.009,z0],[w-.009,h-.009,z1],paper*(.90 if i==1 else 1.),front=False,back=False)
    box([-w,-h,-t-.009],[w,h,-t],cover*.90,front=False)
    box([-w,-h,t],[w,h,t+.009],cover,front=False,back=False)
    # An inset cover emblem: the full front is tessellated once, with no decal overlap.
    z=t+.009
    outer=np.array([[-w,-h,z],[w,-h,z],[w,h,z],[-w,h,z]])
    if kind=='thin':inner=np.array([[-.046,-.028,z],[.046,-.028,z],[.046,.028,z],[-.046,.028,z]])
    elif kind=='glossy':inner=np.array([[0,-.055,z],[.055,0,z],[0,.055,z],[-.055,0,z]])
    else:inner=np.array([[-.061,-.043,z],[.061,-.043,z],[.061,.043,z],[-.061,.043,z]])
    verts=np.concatenate([outer,inner]);f=[]
    for i in range(4):j=(i+1)%4;f.extend([(i,j,j+4),(i,j+4,i+4)])
    emit(verts,f,cover)
    if kind=='table':
        # Four gold panels separated by a real tessellated cover-colour cross.
        xs=[-.061,-.005,.005,.061];ys=[-.043,-.005,.005,.043]
        for j in range(3):
            for i in range(3):emit([[xs[i],ys[j],z],[xs[i+1],ys[j],z],[xs[i+1],ys[j+1],z],[xs[i],ys[j+1],z]],[(0,1,2),(0,2,3)],cover if i==1 or j==1 else gold)
    elif kind=='deluxe':
        # A four-point gold star, inset into the red panel.
        points=np.array([[0,-.043,z],[.012,-.012,z],[.061,0,z],[.012,.012,z],[0,.043,z],[-.012,.012,z],[-.061,0,z],[-.012,-.012,z]])
        for i in range(8):emit([[0,0,z],points[i],points[(i+1)%8]],[(0,1,2)],gold)
        for i in range(4):
            corner=inner[(i+1)%4];k=2*i;emit([corner,points[k],points[(k+1)%8],points[(k+2)%8]],[(0,2,1),(0,3,2)],cover)
    else:emit(inner,[(0,1,2),(0,2,3)],gold)
    # Rounded-looking six-plane spine, coloured separately from the fore-edge.
    for i in range(3):
        z0=-t-.009+(2*t+.018)*i/3;z1=-t-.009+(2*t+.018)*(i+1)/3
        x=-w-.009*(1 if i==1 else .6)
        emit([[x,-h,z0],[x,-h,z1],[x,h,z1],[x,h,z0]],[(0,1,2),(0,2,3)],cover*(.78+.05*i))
    if kind=='table':
        # Fixed deployed legs: the native rig has no separate hinge tracks.
        for x in [-w+.035,w-.035]:
            for y in [-h+.03,h-.03]:
                box([x-.012,y-.012,-t-.12],[x+.012,y+.012,-t-.01],gold*.82,front=False)
    if kind=='deluxe':
        for x in [-w,w-.043]:
            for y in [-h,h-.043]:
                # Corner guards sit on a bevel above the cover, no coplanar planes.
                box([x,y,z+.001],[x+.043,y+.043,z+.006],gold)
        for y in [-h+.035,-.012,h-.047]:box([-w-.010,y,-t-.011],[-w+.012,y+.012,t+.011],gold)
    tri=np.concatenate(triangles);col=np.concatenate(colours)
    # The hand grips the right edge. Keep the book's centre left of the wrist.
    tri+=np.array([-.14,.035,.015])
    return tri,col


def attach(source,out):
    doc,blob=templates._read_glb(Path(source));writer=Writer();intake._compact(doc,blob,writer)
    material=len(doc['materials']);doc['materials'].append({'name':'ff7_color','pbrMetallicRoughness':{'baseColorFactor':[1,1,1,1],'metallicFactor':0,'roughnessFactor':1}})
    roots=doc['scenes'][doc.get('scene',0)]['nodes']
    base=next(n for n in doc['nodes']if n.get('name')=='weapon00')
    for slot in range(1,16):
        if any(n.get('name')==f'weapon{slot:02}'for n in doc['nodes']):continue
        node={k:v for k,v in base.items()if k not in ('name','children')}
        node.update(name=f'weapon{slot:02}',children=[len(doc['nodes'])+1]);roots.append(len(doc['nodes']))
        doc['nodes'].extend([node,{'name':f'weapon{slot:02}_mesh'}])
    rows=[]
    for slot,(kind,tier)in enumerate(SLOTS):
        node=next(n for n in doc['nodes']if n.get('name')==f'weapon{slot:02}')
        meshnode=next(n for n in doc['nodes']if n.get('name')==f'weapon{slot:02}_mesh')
        x,y,z,w=node['rotation'];R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
        tri,col=design(kind,tier);tri=tri@R
        flat=tri.reshape(-1,3);rgb=intake.srgb_to_linear(col.reshape(-1,3)/255)
        # Weld positions only when colours match; deliberate cover/page seams survive.
        lookup={};keep=[];indices=[]
        for i,row in enumerate(np.round(np.column_stack([flat,rgb]),7)):
            key=tuple(row)
            if key not in lookup:lookup[key]=len(keep);keep.append(i)
            indices.append(lookup[key])
        pa=writer.accessor(flat[keep].astype(np.float32),'VEC3',minmax=True);ca=writer.accessor(rgb[keep].astype(np.float32),'VEC3');ix=writer.accessor(np.array(indices,dtype=np.uint32),'SCALAR',UINT,ELEMENT_ARRAY_BUFFER)
        mid=len(doc['meshes']);doc['meshes'].append({'name':f'kramer_{kind}_{tier}','primitives':[{'attributes':{'POSITION':pa,'COLOR_0':ca},'indices':ix,'material':material}]});meshnode['mesh']=mid
        rows.append({'slot':slot,'kind':kind,'tier':tier,'triangles':len(tri),'vertices':len(keep)})
    for k in ('nodes','scenes','scene','skins','animations','meshes','materials','textures','samplers','images','extras'):
        if k in doc:writer.doc[k]=doc[k]
    writer.doc['asset']={'version':'2.0','generator':'Kramer original coffee-table books'}
    writer.doc.setdefault('extras',{})['fs7_kramer_books']={'concept':'CA-14-kramer-books','slots':rows,'lighting':'single baked colour pass'}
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
