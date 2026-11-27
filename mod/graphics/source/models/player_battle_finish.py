"""Jerry/Elaine combat heads and hand-painted cloth, preserving native motion.

Start from an unoccluded installed body. The new head receives one directional
bake; the body's existing bake is retained. Sparse planar cuts support painted
cloth creases without changing the silhouette. Compatible corners are welded.
Native eyes, all equipment, skeletons and animation buffers are preserved.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'mod/graphics/source/models'))
from fs7 import intake
from fs7.fieldmodel.gltf import Gltf, Writer, FLOAT, UINT, ELEMENT_ARRAY_BUFFER
from player_field_heads import head
from elaine_combat import paint, conform_edges
from jerry_combat_shared import eye_outline
from surface_finish import corner_normals
from vertex_ambient import build as ambient

CONFIG = {
    'CLOUD': ('jerry', 3, .52, (19/240, 24/64, 47/240, 46/64), 'ff7_tex_pal1'),
    'HICLOUD': ('jerry', 3, .52, (1+18/128, 34/192, 1+102/128, 82/192), 'ff7_tex_pal0'),
    'TIFA': ('elaine', 2, .55, (12/176, 30/64, 53/176, 57/64), 'ff7_tex_pal0'),
}


def jerry_lapels(attrs, ref, world):
    """Closed jacket cells share their collar/lapel boundaries (T195)."""
    from jerry_field_finish import integrated_lapels
    pos = (attrs['POSITION']@world[:3, :3].T+world[:3, 3]).reshape(-1, 3, 3)
    source = intake.Part(2, pos, np.zeros_like(pos), None, 'ff7_color')
    p = integrated_lapels(source, ref)
    normals = corner_normals(p.pos.reshape(-1, 3)).reshape(-1, 3, 3)
    light = intake.LIGHT/np.linalg.norm(intake.LIGHT)
    rgb = p.col/255*(.64+.36*np.maximum(0, normals@light))[:, :, None]
    inv = np.linalg.inv(world)
    local = (p.pos@inv[:3, :3].T+inv[:3, 3]).reshape(-1, 3)
    return {'POSITION': local, 'NORMAL': corner_normals(local),
            'COLOR_0': np.c_[rgb.reshape(-1, 3), np.ones(len(local))]}


def elaine_blazer(ref, world):
    """Closed blazer cells with a tapered blouse opening and shared lapels."""
    M = ref.bones[1]
    axes = np.column_stack([M[:3,0],M[:3,2],-M[:3,1]])
    specs = [(-.16,.175,.111,0),(-.035,.130,.092,0),
             (.10,.166,.110,.023),(.16,.160,.100,.040),(.22,.106,.080,.050)]
    rings, fronts = [], []
    for y, rx, rz, opening in specs:
        width, z = rx*.5, rz*np.sqrt(3)/2
        inner = min(opening,width*.94)
        lapel = min(width*.98,inner+.024) if inner else inner
        fronts.append(np.array([[x,y,z] for x in [-width,-lapel,-inner,inner,lapel,width]]))
        rings.append(np.array([[rx,y,0],[width,y,z],[-width,y,z],[-rx,y,0],
                               [-width,y,-z],[width,y,-z]]))
    pos, cols = [], []
    coat, lapel, shirt = [40,37,38],[66,60,58],[225,211,174]
    def triangle(t, col, direction):
        t = np.asarray(t); n = np.cross(t[1]-t[0],t[2]-t[0])
        if np.linalg.norm(n)<1e-10:
            return
        if n@direction<0:
            t=t[[0,2,1]]
        pos.append(t);cols.append(np.tile(col,(3,1)))
    for row in range(4):
        for cell in range(5):
            col = shirt if cell==2 else lapel if cell in (1,3) else coat
            a,b=fronts[row][cell:cell+2];c,d=fronts[row+1][cell:cell+2]
            triangle([a,b,d],col,[0,0,1]);triangle([a,d,c],col,[0,0,1])
        for edge in (0,2,3,4,5):
            nxt=(edge+1)%6
            a,b,c,d=rings[row][edge],rings[row][nxt],rings[row+1][nxt],rings[row+1][edge]
            direction=(a+b+c+d)/4;direction[1]=0
            triangle([a,b,c],coat,direction);triangle([a,c,d],coat,direction)
    for row in (0,4):
        boundary=np.concatenate([rings[row][:1],fronts[row][::-1],rings[row][3:]])
        centre=np.array([0,specs[row][0],0])
        for a,b in zip(boundary,np.roll(boundary,-1,axis=0)):
            triangle([centre,a,b],shirt if row else coat,[0,1 if row else -1,0])
    p=np.asarray(pos)@axes.T+ref.joint(1)
    normal=corner_normals(p.reshape(-1,3)).reshape(-1,3,3)
    light=intake.LIGHT/np.linalg.norm(intake.LIGHT)
    rgb=np.asarray(cols)/255*(.64+.36*np.maximum(0,normal@light))[:,:,None]
    inv=np.linalg.inv(world);local=(p@inv[:3,:3].T+inv[:3,3]).reshape(-1,3)
    return {'POSITION':local,'NORMAL':corner_normals(local),
            'COLOR_0':np.c_[rgb.reshape(-1,3),np.ones(len(local))]}


def triangulate_outline(points):
    """Ear-clip a small simple cloth region; retain its exact painted boundary."""
    points = np.asarray(points, float)
    cross = lambda a, b: a[0]*b[1]-a[1]*b[0]
    index = list(range(len(points)))
    if sum(cross(a, b) for a, b in zip(points, np.roll(points, -1, axis=0))) < 0:
        index.reverse()
    result = []
    while len(index) > 3:
        for j, cur in enumerate(index):
            prev, nxt = index[j-1], index[(j+1)%len(index)]
            a, b, c = points[[prev, cur, nxt]]
            if cross(b-a, c-b) <= 1e-12:
                continue
            others = [points[k] for k in index if k not in (prev, cur, nxt)]
            if any(min(cross(b-a, p-a), cross(c-b, p-b), cross(a-c, p-c)) >= -1e-12
                   for p in others):
                continue
            result.append(points[[prev, cur, nxt]])
            index.pop(j)
            break
        else:
            raise ValueError('Cloth outline must be a simple polygon')
    result.append(points[index])
    return result


def floral_skirt(ref):
    """Closed skirt cells with rounded five-petal flowers in the same surface."""
    side = ref.joint(11)-ref.joint(18);side[1] = 0;side /= np.linalg.norm(side)
    front = np.cross(side, [0, 1, 0])
    hips = (ref.joint(12)+ref.joint(19))/2+[0, .09, 0]
    hem = (ref.joint(13)+ref.joint(20))/2+[0, -.045, 0]
    cloth, flower = np.array([135., 58., 41.]), np.array([217., 185., 138.])
    result = {}
    for bone, sign in ((12, 1), (19, -1)):
        angles = np.linspace(-np.pi/2-.16, np.pi/2+.16, 7)
        rings = [[hips+(hem-hips)*t+side*(sign*np.cos(a)*(.19+.075*t))
                  +front*(np.sin(a)*(.155+.060*t)) for a in angles] for t in (0, .5, 1)]
        pos, colors = [], []
        for row in range(2):
            for cell in range(6):
                quad = np.array([rings[row][cell], rings[row][cell+1],
                                 rings[row+1][cell+1], rings[row+1][cell]])
                if sign < 0:
                    quad = quad[::-1]
                def point(uv):
                    u, v = uv
                    return (1-u)*(1-v)*quad[0]+u*(1-v)*quad[1]+u*v*quad[2]+(1-u)*v*quad[3]
                if not ((row == 0 and cell in (1, 4)) or (row == 1 and cell == 3)):
                    pos.extend([quad[[0, 1, 2]], quad[[0, 2, 3]]])
                    colors.extend([np.tile(cloth, (3, 1))]*2)
                    continue
                petals = []
                for k in range(20):
                    angle = 2*np.pi*k/20+np.pi/2
                    d = np.array([np.cos(angle), np.sin(angle)])
                    petals.append([.5, .5]+d*(.245+.065*np.cos(5*(angle-np.pi/2))))
                corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
                # Four cloth regions reach the cell's existing corners. The
                # old radial spokes added twenty needless perimeter vertices,
                # then propagated those cuts into neighbouring skirt cells.
                for cell in range(4):
                    first = (8+5*cell)%20
                    arc = [petals[(first+j)%20] for j in range(5, -1, -1)]
                    region = [corners[cell], corners[(cell+1)%4]]+arc
                    for tri in triangulate_outline(region):
                        pos.append([point(v) for v in tri])
                        colors.append(np.tile(cloth, (3, 1)))
                for k in range(20):
                    n = (k+1)%20;a, b = petals[k], petals[n]
                    pos.append([point([.5, .5]), point(a), point(b)])
                    colors.append([flower*[.64, .59, .47], flower, flower])
        p = intake.Part(bone, np.asarray(pos), np.asarray(colors), None, 'ff7_color')
        normal = np.cross(p.pos[:, 1]-p.pos[:, 0], p.pos[:, 2]-p.pos[:, 0])
        radial = p.pos.mean(1)-(hips+hem)/2;radial[:, 1] = 0
        flip = np.einsum('ij,ij->i', normal, radial) < 0
        p.pos[flip] = p.pos[flip][:, [0, 2, 1]];p.col[flip] = p.col[flip][:, [0, 2, 1]]
        good = np.linalg.norm(normal, axis=1) > 1e-10;p.pos, p.col = p.pos[good], p.col[good]
        conform_edges(p)
        normal = corner_normals(p.pos.reshape(-1, 3)).reshape(-1, 3, 3)
        light = intake.LIGHT/np.linalg.norm(intake.LIGHT)
        p.col *= (.64+.36*np.maximum(0, normal@light))[:, :, None]
        result[bone] = p
    return result


def primitive(w, attrs, material):
    keys = np.column_stack([np.round(attrs[k], 7) for k in sorted(attrs)])
    _, keep, index = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return {'attributes': {k: w.accessor(a[keep], 'VEC'+str(a.shape[1]), FLOAT,
                                        minmax=k == 'POSITION') for k, a in attrs.items()},
            'indices': w.accessor(index, 'SCALAR', UINT, ELEMENT_ARRAY_BUFFER),
            'material': material, 'mode': 4}


def cut_rows(attrs, levels, quads=False):
    """Cut local-Z rings, interpolating existing corner data along shared edges."""
    keys = list(attrs)
    widths = np.cumsum([0]+[attrs[k].shape[1] for k in keys])
    soup = np.column_stack([attrs[k] for k in keys]).reshape(-1, 3, widths[-1])
    z = widths[keys.index('POSITION')]+2
    if quads and levels:
        from fs7.battlemodel import _quads
        tris = [('colour', 0, tuple(tuple(v) for v in np.round(t, 7))) for t in soup]
        polygons = []
        xyz = slice(widths[keys.index('POSITION')], widths[keys.index('POSITION')]+3)
        for _, _, corners in _quads(tris):
            p = np.asarray(corners)
            if len(p) == 4:
                q = p[[0, 1, 3, 2]]
                v = q[:, xyz]
                normal = np.cross(v[1]-v[0], v[2]-v[0])
                normal /= max(np.linalg.norm(normal), 1e-12)
                convex = all(np.cross(v[(j+1)%4]-v[j], v[(j+2)%4]-v[(j+1)%4])@normal > 1e-12
                             for j in range(4))
                if convex and abs((v[3]-v[0])@normal) < 1e-6:
                    polygons.append(q)
                    continue
                polygons.extend([p[[0, 1, 2]], p[[1, 3, 2]]])
            else:
                polygons.append(p)
        # Clip a complete planar cloth cell before triangulating it. Cutting
        # each old diagonal separately needlessly inserts another vertex.
        for level in levels:
            output = []
            for poly in polygons:
                if poly[:, z].min() >= level-1e-8 or poly[:, z].max() <= level+1e-8:
                    output.append(poly)
                    continue
                for sign in (-1, 1):
                    clipped = []
                    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
                        da, db = sign*(a[z]-level), sign*(b[z]-level)
                        if da >= 0:
                            clipped.append(a)
                        if da*db < 0:
                            clipped.append(a+(b-a)*da/(da-db))
                    if len(clipped) >= 3:
                        output.append(np.asarray(clipped))
            polygons = output
        flat = np.asarray([poly[[0, i, i+1]] for poly in polygons
                           for i in range(1, len(poly)-1)]).reshape(-1, widths[-1])
        return {k: flat[:, widths[i]:widths[i+1]].copy() for i, k in enumerate(keys)}
    for level in levels:
        output = []
        for tri in soup:
            if tri[:, z].min() >= level-1e-8 or tri[:, z].max() <= level+1e-8:
                output.append(tri)
                continue
            for sign in (-1, 1):
                poly = []
                for a, b in zip(tri, np.roll(tri, -1, axis=0)):
                    da, db = sign*(a[z]-level), sign*(b[z]-level)
                    if da >= 0:
                        poly.append(a)
                    if (da > 0 and db < 0) or (da < 0 and db > 0):
                        poly.append(a+(b-a)*da/(da-db))
                for i in range(1, len(poly)-1):
                    t = np.array([poly[0], poly[i], poly[i+1]])
                    p = t[:, widths[keys.index('POSITION')]:widths[keys.index('POSITION')]+3]
                    if np.linalg.norm(np.cross(p[1]-p[0], p[2]-p[0])) > 1e-10:
                        output.append(t)
        soup = np.asarray(output)
    flat = soup.reshape(-1, widths[-1])
    return {k: flat[:, widths[i]:widths[i+1]].copy() for i, k in enumerate(keys)}


def paint_cloth(attrs, bone, character, world, ref):
    """Broad material-specific folds; no second directional-light multiply."""
    q = attrs['POSITION'][:, [0, 2, 1]]*np.array([1, 1, -1])
    x, y, z = q.T
    rgb = attrs['COLOR_0'][:, :3]
    lo, hi = y.min(), y.max()
    t = (y-lo)/max(hi-lo, 1e-8)
    front = np.clip(z/max(abs(z).max(), 1e-8)*.5+.5, 0, 1)
    gauss = lambda at, width: np.exp(-((t-at)/width)**2)
    jerry = character == 'jerry'
    sleeves = (6, 7, 11, 12) if jerry else (26, 27, 31, 32)
    if bone in sleeves:
        at = .78 if bone in (6, 11, 26, 31) else .84
        crease = gauss(at, .055)
        edge = gauss(at-.075, .085)
        # Outer fabric catches a small cool highlight; elbow/cuff folds are warm-dark.
        rgb *= (1-.28*crease-.13*gauss(1, .055))[:, None]
        rgb += edge[:, None]*[.035, .037, .042]
        rgb += (np.clip(1-np.abs(x)/max(abs(x).max(), 1e-8), 0, 1)*.013)[:, None]
    elif jerry and bone in (15, 16, 20, 21):
        at = .82 if bone in (15, 20) else .83
        crease = gauss(at, .05)
        cuff = gauss(.91, .035) if bone in (16, 21) else 0
        rgb *= (1-.25*crease-.13*cuff-.12*gauss(0, .09))[:, None]
        worn = gauss(at-.12, .14)*front
        rgb += worn[:, None]*[.055, .050, .040]
        # Long faded ridge and darker side seam, carried by existing side vertices.
        ridge = np.exp(-(x/.045)**2)*front
        rgb += ridge[:, None]*[.028, .028, .024]
        rgb *= (1-.10*np.clip((abs(x)-.075)/.04, 0, 1))[:, None]
    elif bone == (2 if jerry else 1):
        coat = (rgb[:, 2] < rgb[:, 0]*1.15) & (rgb.max(1) < .5)
        flank = np.clip((abs(x)-.075)/.10, 0, 1)
        waist = np.exp(-((y-(-.065 if jerry else -.12))/.055)**2)
        collar = np.exp(-((y-(.30 if jerry else .21))/.025)**2)
        factor = 1-.20*flank-.20*waist-.12*collar
        rgb[coat] *= factor[coat, None]
        shoulder = np.clip((y-.08)/.18, 0, 1)*(1-.6*flank)
        rgb[coat] += shoulder[coat, None]*[.038, .035, .037]
        # Readable lapels and soft shirt placket shading, without floating decals.
        shirt = ~coat
        placket = np.exp(-(x/.014)**2)
        rgb[shirt] *= (1-.13*placket[shirt]-.12*collar[shirt])[:, None]
    elif jerry and bone == 1:
        rgb *= (1-.22*gauss(0, .12)-.12*np.clip(abs(x)/.18, 0, 1))[:, None]
    elif not jerry and bone in (9, 12, 19):
        skirt = rgb[:, 0] > .25
        pos = attrs['POSITION']@world[:3, :3].T+world[:3, 3]
        origin = (ref.joint(12)+ref.joint(19))/2
        side = ref.joint(11)-ref.joint(18);side[1] = 0;side /= np.linalg.norm(side)
        forward = np.cross(side, [0, 1, 0])
        offset = pos-origin
        angle = np.arctan2(offset@forward/.17, offset@side/.22)
        pleat = .5+.5*np.cos(angle*6+.3)
        hem = np.clip((origin[1]-.22-pos[:, 1])/.18, 0, 1)
        factor = 1-.19*pleat-.13*hem
        rgb[skirt] *= factor[skirt, None]
        rgb[skirt] += ((1-pleat[skirt])*.025)[:, None]*[1, .7, .45]
    attrs['COLOR_0'][:, :3] = np.clip(rgb, 0, 1)
    return attrs


def battle_head(character, name, ref, compact_hair=True):
    field = intake.load_reference(intake.resolve('field-'+('TIFA' if character == 'elaine' else 'CLOUD')))
    fp = head(character, field, compact_hair=compact_hair)
    F = field.bones[3];fa = np.column_stack([F[:3, 0], F[:3, 2], -F[:3, 1]])
    skull = fp[0];local = (skull.pos-field.joint(3))@fa
    # Paint each brow as two convex regions on the skull. Floating eyebrows can
    # disappear behind the head in the native battle ordering table.
    for brow in list(fp):
        q = (brow.pos-field.joint(3))@fa
        if len(q) != 4 or q[:, :, 1].min() < (.32 if character == 'elaine' else .35) or q[:, :, 2].min() < .05:
            continue
        front = local[:, :, 2].mean(1) > .05
        patch = intake.Part(3, local[front].copy(), skull.col[front].copy(), None, 'ff7_color')
        for half in (q[:2], q[2:]):
            vertices = np.unique(np.round(half.reshape(-1, 3), 8), axis=0)[:, :2]
            centre = vertices.mean(0)
            order = np.argsort(np.arctan2(vertices[:, 1]-centre[1], vertices[:, 0]-centre[0]))
            paint(patch, vertices[order], brow.col[0, 0])
        local = np.concatenate([local[~front], patch.pos])
        skull.col = np.concatenate([skull.col[~front], patch.col])
        fp = [p for p in fp if p is not brow]
    good = np.linalg.norm(np.cross(local[:, 1]-local[:, 0], local[:, 2]-local[:, 0]), axis=1) > 1e-9
    skull.pos = local[good]@fa.T+field.joint(3);skull.col = skull.col[good]
    conform_edges(skull)
    _, hb, scale, box, _ = CONFIG[name]
    B = ref.bones[hb];ba = np.column_stack([B[:3, 0], B[:3, 2], -B[:3, 1]])
    for part in fp:
        part.bone = hb
        part.pos = ((part.pos-field.joint(3))@fa*scale)@ba.T+ref.joint(hb)
        if part.uv is not None:
            uv = part.uv.copy()
            u, v = (uv[:, :, 0]%1-4/32)/(23/32), (uv[:, :, 1]-16/32)/(13/32)
            part.uv = np.stack([box[0]+u*(box[2]-box[0]), box[1]+v*(box[3]-box[1])], axis=-1)
            if name == 'HICLOUD':
                eye_outline(part)
    return fp


def build(name, source, out, cloth=True):
    source, out = Path(source), Path(out)
    character, hb, scale, box, eye_material = CONFIG[name]
    g = Gltf(source)
    if g.doc.get('extras', {}).get('fs7', {}).get('model') != name:
        raise ValueError('Source model does not match target')
    if any(k in g.doc.get('extras', {}) for k in ('fs7_player_battle_finish', 'fs7_vertex_ambient')):
        raise ValueError('Start from the frozen unoccluded body; do not paint or occlude twice')
    doc = copy.deepcopy(g.doc);w = Writer();intake._compact(doc, g.buffer(0), w)
    ref = intake.load_reference(intake.resolve('battle-'+name))
    lengths, _, _ = intake.input_lengths(intake.read_scene(source), ref)
    if lengths:
        intake.reproportion(ref, lengths)
    worlds, _ = intake.node_worlds(doc)
    mats = {m['name']: i for i, m in enumerate(doc['materials'])}
    fp = battle_head(character, name, ref)
    ni, node = next((i, n) for i, n in enumerate(doc['nodes']) if n.get('name') == f'bone{hb:02d}_mesh')
    inv = np.linalg.inv(worlds[ni]);prims = []
    for textured in (False, True):
        ps = [p for p in fp if (p.uv is not None) == textured]
        world = np.concatenate([p.pos for p in ps]);rgb = np.concatenate([p.col for p in ps])/255
        normal = corner_normals(world.reshape(-1, 3)).reshape(-1, 3, 3)
        if not textured:
            light = intake.LIGHT/np.linalg.norm(intake.LIGHT)
            rgb *= (.52+.48*np.maximum(0, normal@light))[:, :, None]
        pos = world@inv[:3, :3].T+inv[:3, 3]
        normal = normal@worlds[ni][:3, :3];normal /= np.linalg.norm(normal, axis=2)[:, :, None]
        attrs = {'POSITION': pos.reshape(-1, 3), 'NORMAL': normal.reshape(-1, 3),
                 'COLOR_0': np.c_[intake.srgb_to_linear(rgb.reshape(-1, 3)), np.ones(len(rgb)*3)]}
        if textured:
            attrs['TEXCOORD_0'] = np.concatenate([p.uv for p in ps]).reshape(-1, 2)
        prims.append(primitive(w, attrs, mats[eye_material if textured else 'ff7_color']))
    doc['meshes'][node['mesh']]['primitives'] = prims
    counts = []
    skirt = floral_skirt(ref) if cloth and character == 'elaine' else {}
    if cloth:
        for i, n in enumerate(g.doc['nodes']):
            label = n.get('name', '')
            if not label.startswith('bone') or 'mesh' not in n:
                continue
            bone = int(label[4:6])
            wanted = (1, 2, 6, 7, 11, 12, 15, 16, 20, 21) if character == 'jerry' else (1, 9, 12, 19, 26, 27, 31, 32)
            if bone not in wanted:
                continue
            for pi, original in enumerate(g.doc['meshes'][n['mesh']]['primitives']):
                if 'TEXCOORD_0' in original['attributes']:
                    continue
                attrs = {k: g.accessor(v) for k, v in original['attributes'].items()}
                idx = g.accessor(original['indices']).reshape(-1).astype(int)
                attrs = {k: v[idx].copy() for k, v in attrs.items()}
                before = len(idx)//3
                attrs['COLOR_0'][:, :3] = intake.linear_to_srgb(attrs['COLOR_0'][:, :3])
                if character == 'jerry' and bone == 2:
                    attrs = jerry_lapels(attrs, ref, worlds[i])
                elif character == 'elaine' and bone == 1:
                    attrs = elaine_blazer(ref, worlds[i])
                if bone in skirt:
                    # Replace only red/gold skirt cells, retaining the underlying tights.
                    keep = attrs['COLOR_0'][:, 0].reshape(-1, 3).mean(1) < .25
                    attrs = {k: a[np.repeat(keep, 3)] for k, a in attrs.items()}
                    p = skirt[bone];inv = np.linalg.inv(worlds[i])
                    pos = (p.pos@inv[:3, :3].T+inv[:3, 3]).reshape(-1, 3)
                    new = {'POSITION': pos, 'NORMAL': corner_normals(pos),
                           'COLOR_0': np.c_[p.col.reshape(-1, 3)/255, np.ones(len(pos))]}
                    new['COLOR_0'] = new['COLOR_0'][:, :attrs['COLOR_0'].shape[1]]
                    attrs = {k: np.concatenate([attrs[k], a]) for k, a in new.items()}
                ratios = ()
                if bone in ((6, 11) if character == 'jerry' else (26, 31)):
                    ratios = (.78,)
                elif bone in ((7, 12) if character == 'jerry' else (27, 32)):
                    ratios = (.84,)
                elif character == 'jerry' and bone in (15, 20):
                    ratios = (.82,)
                elif character == 'jerry' and bone in (16, 21):
                    ratios = (.83, .91)
                y = attrs['POSITION'][:, 2]
                attrs = cut_rows(attrs, [y.min()+(y.max()-y.min())*r for r in ratios], quads=True)
                attrs = paint_cloth(attrs, bone, character, worlds[i], ref)
                attrs['COLOR_0'][:, :3] = intake.srgb_to_linear(attrs['COLOR_0'][:, :3])
                doc['meshes'][n['mesh']]['primitives'][pi] = primitive(w, attrs, original['material'])
                counts.append({'bone': bone, 'triangles_before': before, 'triangles_after': len(attrs['POSITION'])//3})
    extras = doc.setdefault('extras', {})
    for key in ('fs7_surface_finish', 'fs7_jerry_shared_combat'):
        extras.pop(key, None)
    extras['fs7_player_battle_finish'] = {'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'model': name, 'recipe': 'mod/graphics/source/models/player_battle_finish.py',
        'head': 'continuous scalp; skull-painted brows; native eye atlas',
        'head_directional_bakes': 1, 'body_directional_bakes_added': 0,
        'rebuilt_skirt_directional_bakes': 1 if skirt else 0,
        'rebuilt_chest_directional_bakes': 1 if cloth else 0,
        'cloth_paint': counts, 'status': 'WIP'}
    for k, value in doc.items():
        if k not in ('buffers', 'bufferViews', 'accessors'):
            w.doc[k] = value
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_suffix('.raw.glb');w.save(raw)
    try:
        return ambient(raw, out, strength=.5, radius=.08)
    finally:
        raw.unlink(missing_ok=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model', choices=CONFIG)
    ap.add_argument('source', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--no-cloth', action='store_true')
    args = ap.parse_args()
    print(build(args.model, args.source, args.out, cloth=not args.no_cloth))
