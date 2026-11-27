"""Replace Cloud's weapon slots with original chrome microphone-stand geometry.
Run on an intaken Jerry GLB. No game geometry is stored in this source.
"""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'src'))
from fs7 import intake,templates
from fs7.fieldmodel.gltf import Writer, UINT, ELEMENT_ARRAY_BUFFER


def ultima_microphone(writer, material):
    """A single connected shell for FF7's HP-tinted endgame weapon."""
    # Native coordinates, from the weighted foot through the grip to the grille.
    rings = [(159, 61, 6), (145, 67, 8), (129, 17, 8), (40, 12, 8), (-37, 13, 8),
             (-641, 10, 8), (-663, 21, 8), (-690, 33, 8), (-752, 34, 8), (-782, 20, 8)]
    metal, grip = (197, 205, 221), (83, 87, 104)
    paint = [grip, metal, metal, grip, metal, metal, grip, (122, 134, 150), metal]
    sections = []
    for height, radius, count in rings:
        angles = 2 * np.pi * np.arange(count) / count
        sections.append(np.column_stack((np.rint(radius * np.cos(angles)), np.rint(radius * np.sin(angles)),
                                         np.full(count, height))))
    positions, colours = [], []

    def triangle(a, b, c, colour):
        for x, y, z in (a, c, b):  # clockwise PS1 to counterclockwise glTF
            positions.append((x / 512, -y / 512, -z / 512))
            light = .80 + .18 * (x - y) / (max(1, np.hypot(x, y)) * 1.42)
            colours.append(np.rint(np.asarray(colour) * light) / 255)

    for end, colour in ((sections[0], grip), (sections[-1][::-1], metal)):
        for i in range(1, len(end) - 1):
            triangle(end[0], end[i], end[i + 1], colour)
    for lower, upper, colour in zip(sections, sections[1:], paint):
        i = j = 0
        while i < len(lower) or j < len(upper):
            a, b = lower[i % len(lower)], upper[j % len(upper)]
            if (i + 1) * len(upper) <= (j + 1) * len(lower):
                i += 1
                c = lower[i % len(lower)]
            else:
                j += 1
                c = upper[j % len(upper)]
            triangle(a, b, c, colour)
    attrs = {"POSITION": writer.accessor(np.asarray(positions), "VEC3", minmax=True),
             "COLOR_0": writer.accessor(intake.srgb_to_linear(np.asarray(colours)), "VEC3")}
    indices = writer.accessor(np.arange(len(positions)), "SCALAR", UINT, ELEMENT_ARRAY_BUFFER)
    return {"name": "ultima_microphone", "primitives": [{"attributes": attrs, "indices": indices, "material": material}]}


def attach(path, out):
    doc,blob=templates._read_glb(Path(path))
    if any(n.get('name') == 'weapon01' for n in doc['nodes']):
        raise ValueError('Expected a freshly intaken Cloud file with only weapon00; refusing duplicate weapon joints')
    source=next(n for n in doc['nodes'] if n.get('name')=='weapon00')
    meshnode=next(n for n in doc['nodes'] if n.get('name')=='weapon00_mesh')
    verts=[]; tris=[]; colours=[]
    def tube(zs,rs,c,n=6):
        start=len(verts)
        for z,r in zip(zs,rs):
            verts.extend([[r*np.cos(t),r*np.sin(t),z] for t in np.linspace(0,2*np.pi,n,endpoint=False)])
        faces=[]
        for k in range(len(zs)-1):
            for i in range(n):
                a=start+k*n+i; b=start+k*n+(i+1)%n
                faces.extend([(a,b,b+n),(a,b+n,a+n)])
        for k in range(1,n-1):
            faces.extend([(start,start+k+1,start+k),(start+(len(zs)-1)*n,start+(len(zs)-1)*n+k,start+(len(zs)-1)*n+k+1)])
        tris.extend(faces); colours.extend([c]*len(faces))
    tube([-.31,-.28,-.26],[.14,.14,.045],(105,114,127),6)  # circular weighted base
    tube([-.26,1.29],[.018,.018],(185,197,210))
    tube([-.065,.075],[.026,.026],(74,83,94))             # grip at original hand origin
    tube([.68,.73],[.027,.027],(102,114,130))             # telescopic collar
    tube([1.27,1.32],[.03,.055],(155,168,184))
    tube([1.31,1.34,1.49,1.54],[.04,.071,.071,.04],(65,73,87),6)
    for z in (1.35,1.415,1.48):
        tube([z,z+.012],[.074,.074],(211,215,215),6)     # readable silver grille bands
    flat=np.asarray(verts)[np.asarray(tris)].reshape(-1,3)
    col=np.repeat(np.asarray(colours),3,axis=0)
    w=Writer(); intake._compact(doc,blob,w)
    mat=len(doc['materials'])
    doc['materials'].append({'name':'ff7_color','pbrMetallicRoughness':{'baseColorFactor':[1,1,1,1],'metallicFactor':0,'roughnessFactor':1}})
    position=w.accessor(flat.astype(np.float32),'VEC3',minmax=True)
    color=w.accessor(intake.srgb_to_linear(col/255).astype(np.float32),'VEC3')
    indices=w.accessor(np.arange(len(flat),dtype=np.uint32),'SCALAR',UINT,ELEMENT_ARRAY_BUFFER)
    mid=meshnode['mesh']
    doc['meshes'][mid]={'name':'jerry_microphone','primitives':[{'attributes':{'POSITION':position,'COLOR_0':color},'indices':indices,'material':mat}]}
    roots=doc['scenes'][doc.get('scene',0)]['nodes']
    # Every equipped weapon uses its existing game animation and hand offset.
    for k in range(1,16):
        node={key:value for key,value in source.items() if key not in ('children','name')}
        node.update(name=f'weapon{k:02}',children=[len(doc['nodes'])+1])
        roots.append(len(doc['nodes']))
        doc['nodes'].extend([node,{'name':f'weapon{k:02}_mesh','mesh':mid}])
    doc['nodes'][-1]['mesh'] = len(doc['meshes'])
    doc['meshes'].append(ultima_microphone(w, mat))
    for key in ('nodes','scenes','scene','skins','animations','meshes','materials','textures','samplers','images','extras'):
        if key in doc: w.doc[key]=doc[key]
    w.doc['asset']={'version':'2.0','generator':'FS7 original Jerry microphone production'}
    w.save(Path(out)); print(f'{len(tris)} original prop triangles; 16 weapon slots -> {out}')


if __name__=='__main__': attach(sys.argv[1],sys.argv[2])
