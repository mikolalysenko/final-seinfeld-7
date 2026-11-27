"""Elaine's complete CA-12 wardrobe, retaining the user-selected r12 head.

Rebuild from fixed inputs, never from a previously shaded result. Field uses
native lighting plus local AO; battle receives one vertex lighting pass. The
fitted lapels and floral print are regions of the cloth surface, not overlays.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'mod/graphics/source/models'))
from fs7 import intake, templates
from fs7.fieldmodel.gltf import Gltf, Writer
from elaine_combat import mesh, loft, ring_mesh, transform, conform_edges
from jerry_field_family import bones
from surface_finish import finish, corner_normals
from vertex_ambient import build as ambient

COAT = np.array([47., 43., 45.])
LAPEL = np.array([73., 65., 63.])
SHIRT = np.array([233., 219., 185.])
SKIRT = np.array([143., 61., 43.])
FLOWER = np.array([223., 188., 132.])
TIGHTS = np.array([57., 45., 43.])
BOOT = np.array([53., 39., 31.])
SKIN = np.array([231., 166., 119.])


def tailor(bone, specs, parts):
    """Closed six-sided jacket, with the blouse/lapels sharing front edges."""
    rings, fronts = [], []
    for y, rx, rz, opening in specs:
        width, z = rx*.64, rz*.87
        inner = min(opening, width*.90)
        outer = min(inner+.027, width*.98) if inner else 0
        fronts.append(np.array([[x, y, z] for x in
                                [-width, -outer, -inner, inner, outer, width]]))
        rings.append(np.array([[rx,y,0], [width,y,z], [-width,y,z],
                               [-rx,y,0], [-width,y,-z], [width,y,-z]]))
    pos, colours = [], []
    def triangle(t, colour, direction):
        t = np.asarray(t)
        n = np.cross(t[1]-t[0], t[2]-t[0])
        if np.linalg.norm(n) < 1e-10:
            return
        if n@direction < 0:
            t = t[[0,2,1]]
        pos.append(t)
        colours.append(np.tile(colour, (3,1)))
    for row in range(len(specs)-1):
        for cell in range(5):
            a,b = fronts[row][cell:cell+2]
            c,d = fronts[row+1][cell:cell+2]
            col = SHIRT if cell == 2 else LAPEL if cell in (1,3) else COAT
            triangle([a,b,d], col, [0,0,1])
            triangle([a,d,c], col, [0,0,1])
        for edge in (0,2,3,4,5):
            nxt = (edge+1)%6
            a,b,c,d = rings[row][edge],rings[row][nxt],rings[row+1][nxt],rings[row+1][edge]
            direction = (a+b+c+d)/4
            direction[1] = 0
            triangle([a,b,c], COAT, direction)
            triangle([a,c,d], COAT, direction)
    for row in (0,len(specs)-1):
        boundary = np.concatenate([rings[row][:1],fronts[row][::-1],rings[row][3:]])
        centre = np.array([0,specs[row][0],0])
        for a,b in zip(boundary,np.roll(boundary,-1,axis=0)):
            triangle([centre,a,b], SHIRT if row else COAT, [0,1 if row else -1,0])
    p = intake.Part(bone,np.asarray(pos),np.asarray(colours),None,'vertex colour')
    # Paint waist tension, side seams, collar contact and the blouse placket.
    x,y,z = p.pos.transpose(2,0,1)
    lo,hi = specs[0][0],specs[-1][0]
    t = (y-lo)/(hi-lo)
    side = np.clip(abs(x)/max(s[1] for s in specs),0,1)
    p.col *= (1-.19*side**2-.16*np.exp(-((t-.43)/.10)**2)
              -.10*np.exp(-((t-.97)/.05)**2))[:,:,None]
    p.col += (np.exp(-((t-.81)/.16)**2)*(1-side)*3)[:,:,None]
    shirt = p.col[:,:,0] > 150
    p.col[shirt] *= (1-.10*np.exp(-(x[shirt]/.014)**2))[:,None]
    parts.append(p)
    return p


def floral_cell(bone, quad, flower, parts):
    """A rounded five-petal flower triangulated into one cloth cell."""
    from player_battle_finish import triangulate_outline
    q = np.asarray(quad)
    def point(uv):
        u,v = uv
        return (1-u)*(1-v)*q[0]+u*(1-v)*q[1]+u*v*q[2]+(1-u)*v*q[3]
    if not flower:
        return mesh(bone,q,[(0,1,2),(0,2,3)],SKIRT,parts)
    n = 20
    centre = np.array([.50,.53])
    petals = []
    for k in range(n):
        a = 2*np.pi*k/n+np.pi/2
        petals.append(centre+np.array([np.cos(a),np.sin(a)])*(.245+.065*np.cos(5*(a-np.pi/2))))
    petals = np.asarray(petals)
    # Divide the surrounding cloth at the left/right petal extrema. Ear-clip
    # the four simple regions without a fan of unnecessary perimeter cuts.
    left = int(np.argmin(petals[:,0]));right = int(np.argmax(petals[:,0]))
    def arc(start,end):
        out = [petals[start]]
        while start != end:
            start = (start+1)%n
            out.append(petals[start])
        return out
    a = arc(left,right);b = arc(right,left)
    upper,lower = (a,b[::-1]) if np.mean(a,axis=0)[1]>.5 else (b[::-1],a)
    regions = [np.array([[0,0],[1,0],*lower[::-1]]),
               np.array([[1,1],[0,1],*upper]),
               np.array([[0,0],petals[left],[0,1]]),
               np.array([[1,0],[1,1],petals[right]])]
    pos,cols = [],[]
    for region in regions:
        for tri in triangulate_outline(region):
            pos.append([point(v) for v in tri]);cols.append(np.tile(SKIRT,(3,1)))
    for k in range(n):
        pos.append([point(centre),point(petals[k]),point(petals[(k+1)%n])])
        cols.append([FLOWER*[.64,.59,.48],FLOWER,FLOWER])
    p = intake.Part(bone,np.asarray(pos),np.asarray(cols),None,'vertex colour')
    parts.append(p)
    return p


def skirt(bone, sign, top, bottom, radii, side, front, parts, knee_ease=False):
    """Overlapping closed half-wraps, articulated at each thigh pivot."""
    angles = np.linspace(-np.pi/2-.14,np.pi/2+.14,7)
    count=len(angles)
    rings = []
    for t in (0,.5,1):
        c = top+(bottom-top)*t
        rx,rz = np.asarray(radii[0])*(1-t)+np.asarray(radii[1])*t
        if knee_ease and t==.5:
            rx+=.025;rz+=.035
        rings.append(np.array([c+side*sign*np.cos(a)*rx+front*np.sin(a)*rz for a in angles]))
    begin = len(parts)
    for row in range(2):
        for cell in range(count-1):
            q = np.array([rings[row][cell],rings[row][cell+1],rings[row+1][cell+1],rings[row+1][cell]])
            p = floral_cell(bone,q,(row,cell) in ((0,4),(1,2)),parts)
            n = np.cross(p.pos[:,1]-p.pos[:,0],p.pos[:,2]-p.pos[:,0])
            radial = p.pos.mean(1)-(top+bottom)/2
            radial[:,1] = 0
            flip = np.einsum('ij,ij->i',n,radial)<0
            p.pos[flip] = p.pos[flip][:,[0,2,1]]
            p.col[flip] = p.col[flip][:,[0,2,1]]
    # Hidden inner seam and dark hem caps prevent see-through interiors when
    # the legs separate. Boundary positions exactly match the visible cloth.
    for row in range(2):
        q = np.array([rings[row][0],rings[row][-1],rings[row+1][-1],rings[row+1][0]])
        # Short depth spans keep the PS1 ordering table from pulling a long
        # hidden seam triangle in front of the outer skirt during leg swings.
        for i in range(4):
            a,b=i/4,(i+1)/4
            cell=[q[0]*(1-a)+q[1]*a,q[0]*(1-b)+q[1]*b,
                  q[3]*(1-b)+q[2]*b,q[3]*(1-a)+q[2]*a]
            p=mesh(bone,cell,[(0,1,2),(0,2,3)],SKIRT*.75,parts)
            if sign>0:p.pos=p.pos[:,[0,2,1]]
    for row,direction in ((0,np.array([0,1,0])),(2,np.array([0,-1,0]))):
        centre = rings[row].mean(0)
        vs = np.concatenate([[centre],rings[row]])
        p = mesh(bone,vs,[(0,i+1,(i+1)%count+1)for i in range(count)],SKIRT*.63,parts)
        n = np.cross(p.pos[:,1]-p.pos[:,0],p.pos[:,2]-p.pos[:,0])
        flip=n@direction<0;p.pos[flip]=p.pos[flip][:,[0,2,1]]
    for p in parts[begin:]:
        delta = p.pos-top
        angle = np.arctan2(delta@front/radii[1][1],delta@side/radii[1][0])
        pleat = .5+.5*np.cos(6*angle+.3)
        hem = np.clip((top[1]-p.pos[:,:,1])/(top[1]-bottom[1]),0,1)
        p.col *= (1-.17*pleat-.12*hem**5)[:,:,None]


def sleeve(bone,a,b,ra,rb,parts):
    d=b-a
    p=loft(bone,[a-d*.08,a+d*.78,b+d*.06],
           [(ra,ra*.91),(rb*1.06,rb*.96),(rb,rb*.90)],COAT,parts,6)
    t=(p.pos-a)@d/(d@d)
    p.col *= (1-.22*np.exp(-((t-.78)/.065)**2)-.12*np.exp(-((t-1.06)/.04)**2))[:,:,None]
    return p


def mitten(bone,centre,direction,scale,parts):
    d=np.asarray(direction);d=d/np.linalg.norm(d)
    u=np.cross(d,[0,0,1.]);u/=np.linalg.norm(u)
    v=np.cross(d,u)
    return loft(bone,[centre-d*.015,centre+d*.08*scale],
                [(.050*scale,.043*scale),(.045*scale,.038*scale)],SKIN,parts,5,(u,v))


def field_body(ref):
    J=ref.joint;parts=[]
    tailor(2,[(.69,.190,.143,0),(.86,.148,.111,0),
              (1.025,.185,.132,.030),(1.105,.193,.117,.053),
              (1.159,.075,.064,.042)],parts)
    loft(1,[[0,.61,0],[0,.735,0]],[(.205,.148),(.168,.12)],SKIRT,parts,6,([1,0,0],[0,0,1]))
    for upper,fore,hand,thigh,shin,foot,sign in [(8,10,11,18,19,20,1),(14,15,16,22,23,24,-1)]:
        sleeve(upper,J(upper),J(fore),.088,.071,parts)
        sleeve(fore,J(fore),J(hand),.073,.056,parts)
        mitten(hand,J(hand),J(hand)-J(fore),1,parts)
        for b,nxt,ra,rb in [(thigh,shin,.073,.058),(shin,foot,.058,.047)]:
            a,c=J(b),J(nxt);d=c-a
            p=loft(b,[a-d*.07,c+d*.06],[(ra,ra),(rb,rb)],TIGHTS,parts,5)
            p.col *= (1-.13*np.clip((p.pos[:,:,0]-a[0])*sign/.06,0,1))[:,:,None]
        skirt(thigh,sign,np.array([0,.73,0]),np.array([0,.285,.012]),
              ((.183,.137),(.252,.175)),np.array([1,0,0]),np.array([0,0,1]),parts)
        c=J(foot)
        outline=np.array([[-.075,-.065],[-.093,.075],[-.070,.165],[.070,.165],[.093,.075],[.075,-.065]])
        rings=[]
        for row,(y,scale) in enumerate([(-.090,1),(-.063,1),(.018,.85)]):
            rings.append(np.array([c+[x*scale,y+(.035 if row==2 and z<.08 else 0),z]for x,z in outline]))
        p=ring_mesh(foot,rings,BOOT,parts)
        p.col[p.pos[:,:,1]<c[1]-.062]*=.60
        p.col += np.clip((p.pos[:,:,2]-c[2])/.16,0,1)[:,:,None]*[7,5,3]
        loft(foot,[c+[0,.015,-.023],c+[0,.115,-.023]],[(.061,.058),(.058,.054)],BOOT,parts,6,([1,0,0],[0,0,1]))
    # Native attachment-only parts retain a tiny closed placeholder.
    return intake.hide_unused(ref,parts)


def retain_field_meshes(source,destination,head_only=True):
    """Copy finished field accessors exactly onto an identical native bind rig."""
    old,new=Gltf(Path(source)),Gltf(Path(destination))
    doc=copy.deepcopy(new.doc);w=Writer();intake._compact(doc,new.buffer(0),w)
    sources=[n for n in old.doc['nodes']if 'mesh'in n and (not head_only or n.get('name')=='part03')]
    targets={n['name']:n for n in doc['nodes']if 'mesh'in n}
    materials={m['name']:i for i,m in enumerate(doc['materials'])}
    def accessor(i):
        acc=copy.deepcopy(old.doc['accessors'][i]);view=old.doc['bufferViews'][acc['bufferView']]
        start=view.get('byteOffset',0)
        acc['bufferView']=w.view(old.buffer(view['buffer'])[start:start+view['byteLength']],view.get('target'))
        if 'byteStride'in view:w.doc['bufferViews'][acc['bufferView']]['byteStride']=view['byteStride']
        w.doc['accessors'].append(acc);return len(w.doc['accessors'])-1
    for a in sources:
        b=targets[a['name']]
        os,ns=old.doc['skins'][a['skin']],new.doc['skins'][b['skin']]
        old_names=[old.doc['nodes'][i]['name']for i in os['joints']]
        new_names=[new.doc['nodes'][i]['name']for i in ns['joints']]
        if old_names!=new_names:raise ValueError('Field skin ordering changed')
        np.testing.assert_allclose(old.accessor(os['inverseBindMatrices']),new.accessor(ns['inverseBindMatrices']),atol=1e-7)
        prims=[]
        for original in old.doc['meshes'][a['mesh']]['primitives']:
            p=copy.deepcopy(original)
            p['attributes']={k:accessor(v)for k,v in original['attributes'].items()}
            p['indices']=accessor(original['indices'])
            p['material']=materials[old.doc['materials'][original['material']]['name']]
            prims.append(p)
        doc['meshes'][b['mesh']]['primitives']=prims
    doc['extras']['elaine_full_character']['head_attributes_exact']=True
    for k,v in doc.items():
        if k not in ('buffers','bufferViews','accessors'):w.doc[k]=v
    compact=Writer();intake._compact(w.doc,bytes(w.bin),compact)
    for k,v in w.doc.items():
        if k not in ('buffers','bufferViews','accessors'):compact.doc[k]=v
    compact.save(Path(destination))


def build_closeup(master,name,out):
    """Identical adult geometry; each close-up keeps its own native clips."""
    if name not in ('FSHIP_12-02','MD8_5-02'):raise ValueError('Expected an adult Elaine close-up')
    master,out=Path(master),Path(out)
    ref=intake.load_reference(intake.resolve('field-'+name))
    source=intake.load_reference(intake.resolve('field-TIFA'))
    if intake.target_model(ref.target).bones!=intake.target_model(source.target).bones:
        raise ValueError('Close-up skeleton does not match main Elaine')
    scene=intake.read_scene(master);ids=bones(scene);parts=[]
    for bone,mi in sorted(set(zip(ids.tolist(),scene.tris.mat.tolist()))):
        take=(ids==bone)&(scene.tris.mat==mi);mat=scene.materials[mi].name
        parts.append(intake.Part(bone,scene.tris.pos[take].copy(),intake.linear_to_srgb(scene.tris.col[take])*255,
                                scene.tris.uv[take].copy()if mat=='eye'else None,mat))
    info={'author':'codex-models','status':'WIP','concept':'CA-12-elaine','head':'user-selected heads r12',
          'master_sha256':hashlib.sha256(master.read_bytes()).hexdigest(),'native_template':name,
          'recipe':'mod/graphics/source/models/elaine_full_character.py','directional_bakes':0}
    intake.write_gltf(ref,parts,out,None,info)
    doc,blob=templates._read_glb(out);doc['extras']['elaine_full_character']=info
    templates._write_glb(out,doc,blob)
    retain_field_meshes(master,out,head_only=False)
    return info


def build_field(source,out):
    source,out=Path(source),Path(out)
    ref=intake.load_reference(intake.resolve('field-TIFA'))
    scene=intake.read_scene(source);ids=bones(scene)
    lengths,_,_=intake.input_lengths(scene,ref)
    if lengths:intake.reproportion(ref,lengths)
    parts=[p for p in field_body(ref)if p.bone!=3]
    for mi in sorted(set(scene.tris.mat[ids==3])):
        take=(ids==3)&(scene.tris.mat==mi);mat=scene.materials[mi].name
        parts.append(intake.Part(3,scene.tris.pos[take].copy(),intake.linear_to_srgb(scene.tris.col[take])*255,
                                scene.tris.uv[take].copy()if mat=='eye'else None,mat))
    ref.starter=source
    return write(ref,parts,source,out,'field')


def build_battle(source,out):
    from player_battle_finish import battle_head
    source,out=Path(source),Path(out)
    ref=intake.load_reference(intake.resolve('battle-TIFA'));J=ref.joint
    lengths,_,_=intake.input_lengths(intake.read_scene(source),ref)
    if lengths:intake.reproportion(ref,lengths)
    parts=[]
    M=ref.bones[1];axes=np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
    p=tailor(1,[(-.165,.176,.111,0),(-.035,.127,.092,0),
                 (.105,.168,.110,.024),(.165,.162,.10,.043),
                 (.225,.076,.063,.038)],parts)
    transform(p,J(1),axes)
    doc,_=templates._read_glb(source)
    worlds,_=intake.node_worlds(doc)
    wrist=worlds[next(i for i,n in enumerate(doc['nodes'])if n.get('name')=='weapon00')][:3,3]
    for upper,fore,hand in [(26,27,28),(31,32,None)]:
        shoulder,elbow=J(upper),J(fore)
        end=J(hand)if hand is not None else wrist
        sleeve(upper,shoulder,elbow,.073,.059,parts)
        sleeve(fore,elbow,end,.061,.048,parts)
        if hand is not None:mitten(hand,end,end-elbow,.82,parts)
    side=J(11)-J(18);side[1]=0;side/=np.linalg.norm(side)
    front=np.cross(side,[0,1.,0])
    waist=J(9)+[0,-.15,0]
    hips=(J(12)+J(19))/2+[0,.09,0]
    hem=(J(13)+J(20))/2+[0,-.095,0]
    knee_mid=(J(13)+J(20))/2
    # Allow for the forward knee while keeping both hem seams coincident.
    hem += front*max((J(13)-knee_mid)@front,(J(20)-knee_mid)@front)*.70
    loft(9,[waist,hips+[0,-.13,0]],[(.145,.100),(.170,.130)],SKIRT,parts,6,(side,front))
    for hip,thigh,shin,foot,toe,sign in [(11,12,13,15,16,1),(18,19,20,22,23,-1)]:
        # The closed wrap replaces the hidden hip/thigh surfaces completely.
        # Retaining those capsules causes needless PS1 painter-order overdraw.
        for bone,a,b,ra,rb in [(shin,J(shin),J(foot),.042,.039)]:
            d=b-a
            centres=[a-d*.08,b+d*.04];radii=[(ra,ra),(rb,rb)]
            if bone==shin:
                # Split at the skirt hem: one long calf quad otherwise sorts
                # its hidden knee end in front of the cloth at side angles.
                for i,t in enumerate((.08,.24,.40),1):
                    centres.insert(i,a+d*t)
                    radius=ra+(rb-ra)*((t+.08)/1.12)
                    radii.insert(i,(radius,radius))
            loft(bone,centres,radii,TIGHTS,parts,5)
        skirt(thigh,sign,hips,hem,((.183,.155),(.285,.270)),side,front,parts,knee_ease=True)
        for bone,length,width in [(foot,.13,.061),(toe,.09,.065)]:
            boot=[];rings=[]
            for z,y,w in [(-.04,.02,width*.8),(0,.10,width),(length,.065,width*.94)]:
                rings.append(np.array([[-w,.014,z],[-w,y*.82,z],[-w*.65,y,z],
                                       [w*.65,y,z],[w,y*.82,z],[w,.014,z]]))
            p=ring_mesh(bone,rings,BOOT,boot)
            p.col[p.pos[:,:,1]<.025]*=.63
            p.col += np.clip(p.pos[:,:,2]/length,0,1)[:,:,None]*[6,4,2]
            parts.extend(transform(p,J(bone),ref.bones[bone][:3,:3])for p in boot)
    # Full r12 curl topology; budget is conserved in the outfit instead.
    head=battle_head('elaine','TIFA',ref,compact_hair=False)
    for p in head:
        if p.uv is not None:p.material='ff7_tex_pal0'
    parts.extend(head)
    parts=intake.hide_unused(ref,parts)
    ref.starter=source
    return write(ref,parts,source,out,'battle')


def write(ref,parts,source,out,kind):
    material='vertex colour'if kind=='field'else'ff7_color'
    for p in parts:
        if p.uv is None:p.material=material
    # Conform shared cloth boundaries before normals, AO and native welding.
    joined=[]
    hb=3 if kind=='field'else 2
    for bone in sorted({p.bone for p in parts}):
        ps=[p for p in parts if p.bone==bone and p.uv is None]
        if ps:
            p=intake.Part(bone,np.concatenate([p.pos for p in ps]),np.concatenate([p.col for p in ps]),None,material)
            if bone!=hb:conform_edges(p)
            if kind=='battle':
                normal=corner_normals(p.pos.reshape(-1,3)).reshape(-1,3,3)
                light=intake.LIGHT/np.linalg.norm(intake.LIGHT)
                p.col *= (.64+.36*np.maximum(0,normal@light))[:,:,None]
            joined.append(p)
        joined.extend(p for p in parts if p.bone==bone and p.uv is not None)
    out.parent.mkdir(parents=True,exist_ok=True)
    raw=out.with_suffix('.raw.glb');lit=out.with_suffix('.lit.glb')
    provenance={'author':'codex-models','concept':'CA-12-elaine','recipe':'mod/graphics/source/models/elaine_full_character.py',
                'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'head':'user-selected heads r12','status':'WIP'}
    intake.write_gltf(ref,joined,raw,None,provenance)
    doc,blob=templates._read_glb(raw)
    for key in ('fs7_surface_finish','fs7_vertex_ambient','fs7_player_battle_finish'):
        doc.get('extras',{}).pop(key,None)
    doc['extras']['elaine_full_character']=dict(provenance,directional_bakes=1 if kind=='battle'else 0)
    if kind=='battle':doc['extras']['fs7_kit']={'lit':True}
    templates._write_glb(raw,doc,blob)
    try:
        finish(raw,lit)
        info=ambient(lit,out,strength=.50,radius=.08 if kind=='battle'else .12)
        if kind=='field':
            retain_field_meshes(source,out)
            # The head above was only a temporary scaffold for the body pass;
            # its final attributes come directly from the frozen r12 input.
            info['meshes']=[m for m in info['meshes']if m['mesh']!='part03']
            info['head_preserved_from_source']=provenance['source_sha256']
            doc,blob=templates._read_glb(out)
            doc['extras']['fs7_vertex_ambient']=info
            templates._write_glb(out,doc,blob)
        return info
    finally:
        raw.unlink(missing_ok=True);lit.unlink(missing_ok=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kind',choices=['field','battle'],default='field')
    ap.add_argument('source',type=Path);ap.add_argument('out',type=Path)
    args=ap.parse_args()
    print(json.dumps((build_field if args.kind=='field'else build_battle)(args.source,args.out),indent=2))
