"""Original Newman field greatcoat, mailbag, curl shell and native face21 eyes.

The native NIVL-03 joints anchor every part. Shortened legs, wider hips and
broad coat follow CA-20. Upper coat stays on the pelvis; overlapping lower tails
follow the thighs. Matching corners are indexed and field colours stay unbaked.

Sephiroth's iris occupies a different rectangle from the party eyes. Runtime
face21 maps open state1 to TDB102 and closed state2 to blank126. Small closed
lids beneath the textured panels make that native blank state readable. Buried
upper skull sides are omitted to stay inside the native255-position head limit.
"""
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from fs7 import intake
from fs7.modelkit import Kit, sculpt as S
from elaine_combat import mesh, loft, ring_mesh, paint
from native_face_panels import eye_panel
from surface_finish import finish


def build(raw, out):
    raw, out = Path(raw), Path(out)
    name = 'NIVL-03'
    ref = intake.load_reference(intake.resolve('field-' + name))
    old = intake.target_model(ref.target).bones
    lengths = {i: int(round(ln * {3: 0.9, 7: 1.2, 9: 0.9, 10: 0.9, 12: 1.2, 14: 0.9, 15: 0.9, 17: 1.4, 18: 0.8, 19: 0.8, 21: 1.4, 22: 0.8, 23: 0.8}.get(i, 1))) for i, (ln, _, _) in enumerate(old) if i}
    intake.reproportion(ref, lengths)
    J = ref.joint
    parts = []
    coat = np.array([48, 49, 70.0])
    shirt = np.array([159, 175, 191.0])
    skin = np.array([234, 178, 135.0])
    hair = np.array([60, 35, 23.0])
    black = np.array([40, 35, 34.0])
    bag = np.array([135, 80, 43.0])
    gold = np.array([168, 125, 67.0])
    pants = np.array([57, 57, 77.0])
    local = []
    rings = []
    for y, rx, rz, shirt_x, lapel_x in [(-0.16, 0.3, 0.22, 0.16, 0.19), (-0.04, 0.39, 0.29, 0.15, 0.2), (0.12, 0.38, 0.28, 0.12, 0.22), (0.24, 0.31, 0.22, 0.09, 0.18), (0.3, 0.17, 0.12, 0.07, 0.105)]:
        rings.append(np.array([[-0.7 * rx, y, rz + 0.015], [-lapel_x, y, rz + 0.015], [-shirt_x, y, rz + 0.015], [shirt_x, y, rz + 0.015], [lapel_x, y, rz + 0.015], [0.7 * rx, y, rz + 0.015], [rx, y, 0.5 * rz + 0.015], [rx, y, -0.45 * rz + 0.015], [0.65 * rx, y, -rz + 0.015], [-0.65 * rx, y, -rz + 0.015], [-rx, y, -0.45 * rz + 0.015], [-rx, y, 0.5 * rz + 0.015]]))
    chest = ring_mesh(2, rings, coat, local, caps=True)
    for row in range(4):
        for panel in range(12):
            col = shirt if panel == 2 else coat * 1.3 if panel in [1, 3] else coat
            chest.col[2 * (row * 12 + panel):2 * (row * 12 + panel) + 2] = col
    paint(chest, [(-0.24, 0.31), (-0.19, 0.31), (0.27, -0.16), (0.22, -0.16)], bag)
    from npc_native_faces import conform_edges
    conform_edges(chest)
    for x in local:
        x.pos += J(2)
    parts += local
    for sign in [-1, 1]:
        v = [J(2) + [sign * x, y, z] for x, y, z in [(0.09, 0.25, 0.14), (0.19, 0.27, 0.04), (0.25, 0.36, -0.08), (0.11, 0.32, -0.12)]]
        f = [(0, 1, 2), (0, 2, 3)]
        mesh(2, v, f + [(c, b, a) for a, b, c in f], coat * 1.2, parts)
    for leg, angles in [(17, [-90, -40, 15, 70]), (21, [110, 165, 220, 270])]:
        for bone, levels in [(1, [(0.02, 0.32, 0.24), (-0.24, 0.39, 0.285)]), (leg, [(-0.18, 0.375, 0.27), (-0.65, 0.44, 0.32)])]:
            v = []
            f = []
            for y, rx, rz in levels:
                for a in np.radians(angles):
                    v.append(J(1) + [rx * np.cos(a), y, rz * np.sin(a)])
            for i in range(3):
                f.extend([(i, i + 1, i + 5), (i, i + 5, i + 4)])
            # Give the coat tails a thin closed volume, including their hems.
            # Inner and outer walls share their boundary with the edge caps.
            outer=np.asarray(v);radial=outer-J(1);radial[:,1]=0
            radial/=np.linalg.norm(radial,axis=1)[:,None]
            v=list(outer)+list(outer-radial*.012);faces=list(f)
            faces.extend((c+8,b+8,a+8) for a,b,c in f)
            for a,b in [(0,1),(1,2),(2,3),(3,7),(7,6),(6,5),(5,4),(4,0)]:
                faces.extend([(a,a+8,b+8),(a,b+8,b)])
            tail=mesh(bone,v,faces,coat,parts)
            tail.col[len(f):2*len(f)]*=.68
            tail.col[2*len(f):]*=.82
    loft(1, [J(1) + [0, -0.14, 0], J(1) + [0, 0.07, 0]], [(0.27, 0.2), (0.29, 0.21)], pants, parts, 8, ([1, 0, 0], [0, 0, 1]))
    for a, b, h in [(8, 9, 10), (13, 14, 15)]:
        for bone, start, end, ra, rb in [(a, J(a), J(b), 0.15, 0.13), (b, J(b), J(h), 0.13, 0.095)]:
            d = end - start
            sleeve=loft(bone, [start-d*.08,start+d*.65,end+d*.05], [(ra,ra),((ra+rb)*.51,(ra+rb)*.51),(rb,rb)], coat, parts, 6)
            t=(sleeve.pos-start)@d/(d@d)
            sleeve.col*=(1-.21*np.exp(-((t-.65)/.12)**2))[:,:,None]
    for a, b, f in [(17, 18, 19), (21, 22, 23)]:
        for bone, start, end, ra, rb in [(a, J(a), J(b), 0.14, 0.125), (b, J(b), J(f), 0.125, 0.105)]:
            d = end - start
            leg=loft(bone, [start-d*.04,start+d*.75,end+d*.03], [(ra,ra),(rb*1.05,rb*1.05),(rb,rb)], pants, parts, 6)
            t=(leg.pos-start)@d/(d@d)
            leg.col*=(1-.20*np.exp(-((t-.75)/.11)**2))[:,:,None]
    k = Kit('field-' + name)
    from george_field_family import transfer
    for bone in [10, 15, 19, 23]:
        take = k.bones(bone)
        pos = transfer(k.pos[take], k.ref, ref, bone)
        if bone in [19, 23]:
            pos[:, :, 0] = J(bone)[0] + (pos[:, :, 0] - J(bone)[0]) * 1.2
        parts.append(intake.Part(bone, pos, np.broadcast_to(black, pos.shape).copy(), None, 'vertex colour'))

    def box(bone, lo, hi, colour):
        v = [J(bone) + [x, y, z] for x in [lo[0], hi[0]] for y in [lo[1], hi[1]] for z in [lo[2], hi[2]]]
        return mesh(bone, v, [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)], colour, parts)
    box(1, [0.28, -0.3, 0.04], [0.49, -0.02, 0.22], bag)
    box(1, [0.27, -0.13, 0.215], [0.5, 0.005, 0.24], bag * 0.85)
    box(1, [0.37, -0.16, 0.241], [0.4, -0.1, 0.248], gold)
    bone = 3
    origin = J(3) + [0, -0.02, 0]
    local = []
    outline = np.array([[-0.7, 1], [0.7, 1], [1, 0.5], [1, -0.45], [0.65, -1], [-0.65, -1], [-1, -0.45], [-1, 0.5]])
    rings = [np.column_stack([outline[:, 0] * rx, np.full(8, y), outline[:, 1] * rz + 0.015]) for y, rx, rz in [(0.02, 0.12, 0.1), (0.08, 0.19, 0.14), (0.18, 0.235, 0.16), (0.28, 0.22, 0.15), (0.36, 0.19, 0.13), (0.4, 0.13, 0.09)]]
    skull = ring_mesh(bone, rings, skin, local)
    keep = skull.pos[:, :, 1].min(1) < 0.399
    skull.pos, skull.col = (skull.pos[keep], skull.col[keep])
    keep = ~((skull.pos[:, :, 1].min(1) >= 0.359) & ~np.all(skull.pos[:, :, 2] >= 0.1, axis=1))
    skull.pos, skull.col = (skull.pos[keep], skull.col[keep])
    # Integrate the upper side scalp with the hair colour. Preserve the temple
    # surface: squeezing it inward exposes a gap beneath the raised hairline.
    scalp=(skull.pos[:,:,1].min(1)>=.279)&~np.all(skull.pos[:,:,2]>=.1,axis=1)
    skull.col[scalp]=hair
    for sign in [-1, 1]:
        local.append(eye_panel(skull, np.zeros(3), np.eye(3), 1, (sign * 0.093 - 0.048, 0.225, sign * 0.093 + 0.048, 0.29), uv_rect=(6 / 32 + (sign > 0), 8 / 32, 26 / 32 + (sign > 0), 21 / 32), mirror=sign > 0, offset=0.018))

    def front(vertices, lift=0.012):
        out = np.array(vertices, float)
        for point in out.reshape(-1, 3):
            hits = []
            for t in skull.pos:
                a = np.column_stack([t[1, :2] - t[0, :2], t[2, :2] - t[0, :2]])
                if abs(np.linalg.det(a)) < 1e-10:
                    continue
                u, v = np.linalg.solve(a, point[:2] - t[0, :2])
                if min(u, v) >= -1e-07 and u + v <= 1 + 1e-07:
                    hits.append(t[0, 2] + u * (t[1, 2] - t[0, 2]) + v * (t[2, 2] - t[0, 2]))
            point[2] = max(hits) + lift
        return out
    for sign in [-1, 1]:
        x = sign * 0.093
        mesh(bone, front([[x - 0.032, 0.251, 0], [x + 0.032, 0.251, 0], [x + 0.032, 0.259, 0], [x - 0.032, 0.259, 0]], 0.009), [(0, 1, 2), (0, 2, 3)], [87, 49, 32], local)
        mesh(bone, front([[sign * 0.035, 0.31, 0], [sign * 0.15, 0.33, 0], [sign * 0.145, 0.345, 0], [sign * 0.035, 0.322, 0]]), [(0, 1, 2), (0, 2, 3)] if sign > 0 else [(0, 2, 1), (0, 3, 2)], hair, local)
        c = np.array([sign * 0.235, 0.225, 0])
        mesh(bone, [c + [0, -0.045, 0], c + [0, 0.045, 0], c + [sign * 0.025, 0, 0.025]], [(0, 2, 1), (0, 1, 2)], skin, local)
        arm = S.strip([(sign * 0.153, 0.26, 0.17), (sign * 0.23, 0.265, 0.025)], 0.004)[:2]
        local.append(intake.Part(bone, arm, np.broadcast_to(gold, arm.shape).copy(), None, 'vertex colour'))
        rims = front(S.rim((sign * 0.093, 0.26, 0.17), 0.06, 0.04, 0.0045, 8)[:16], 0.016)
        local.append(intake.Part(bone, rims, np.broadcast_to(gold, rims.shape).copy(), None, 'vertex colour'))
        bridge = front(S.strip([(-0.033, 0.27, 0.17), (0.033, 0.27, 0.17)], 0.005)[:2], 0.016)
    local.append(intake.Part(bone, bridge, np.broadcast_to(gold, bridge.shape).copy(), None, 'vertex colour'))
    v = list(front([[-0.025, 0.265, 0], [0.025, 0.265, 0], [-0.04, 0.195, 0], [0.04, 0.195, 0]])) + [[-0.025, 0.215, 0.235], [0.025, 0.215, 0.235]]
    mesh(bone, v, [(0, 2, 4), (0, 4, 5), (0, 5, 1), (1, 5, 3), (2, 3, 5), (2, 5, 4)], skin, local)
    mesh(bone, front([[-0.065, 0.135, 0], [0.068, 0.15, 0], [0.045, 0.135, 0], [-0.053, 0.127, 0]]), [(0, 2, 1), (0, 3, 2)], [122, 66, 43], local)
    loft(bone, [[0, -0.045, 0], [0, 0.07, 0]], [(0.095, 0.08), (0.11, 0.085)], skin, local, 6, ([1, 0, 0], [0, 0, 1]))
    rings = []
    n = 12
    for row, (y, rx, rz) in enumerate([(0.3, 0.255, 0.19), (0.415, 0.26, 0.195), (0.475, 0.21, 0.16), (0.51, 0.12, 0.09)]):
        ring = []
        for i in range(n):
            t = i * 2 * np.pi / n
            yy = y
            if row == 0:
                yy += 0.09 * max(0, np.sin(t)) + 0.06 * min(0, np.sin(t))
            else:
                yy += 0.009 * np.sin(6 * t + row * 0.8)
            lobes = 1 if row == 0 else 1 + 0.07 * np.cos(6 * t + .85 * row)
            ring.append([rx * np.cos(t) * lobes, yy, rz * np.sin(t) * lobes - 0.015])
        rings.append(np.array(ring))
    v = list(np.concatenate(rings))
    curl_centres = []
    f = []
    for row in range(len(rings) - 1):
        for i in range(n):
            a = row * n + i
            b = row * n + (i + 1) % n
            c = b + n
            d = a + n
            if row == 1 or (row == 2 and i % 2 == 0):
                centre = (v[a] + v[b] + v[c] + v[d]) / 4
                normal = centre - [0, 0.35, 0]
                normal /= np.linalg.norm(normal)
                at = len(v)
                v.append(centre + normal * 0.030)
                curl_centres.append(v[-1])
                f.extend([(a, b, at), (b, c, at), (c, d, at), (d, a, at)])
            else:
                f.extend([(a, b, c), (a, c, d)])
    for i in range(1, n - 1):
        f.append(((len(rings) - 1) * n, (len(rings) - 1) * n + i, (len(rings) - 1) * n + i + 1))
    h = mesh(bone, v, f, hair, local)
    volume = np.sum(np.einsum('ij,ij->i', h.pos[:, 0], np.cross(h.pos[:, 1], h.pos[:, 2]))) / 6
    if volume < 0:
        h.pos = h.pos[:, [0, 2, 1]]
    crown=h.pos[-(n-2):]
    assert np.all(np.cross(crown[:,1]-crown[:,0],crown[:,2]-crown[:,0])[:,1]>0), 'Hair crown must face outward'
    # Paint small curl crowns and dark roots on the shared shell vertices.
    x,y,z=np.moveaxis(h.pos,-1,0)
    theta=np.arctan2((z+.015)/.18,x/.245)
    shade=.72+.16*(.5+.5*np.cos(6*theta+.8*(y-.30)/.07))
    shade+=.12*np.sin(np.pi*np.clip((y-.30)/.21,0,1))
    crowns=np.min(np.linalg.norm(h.pos[:,:,None]-np.array(curl_centres),axis=-1),axis=-1)<1e-7
    shade[crowns]=1.28
    h.col*=shade[:,:,None]
    for part in local:
        if part.uv is not None:continue
        skin_tri=np.max(abs(part.col-skin),axis=(1,2))<.01
        if not np.any(skin_tri):continue
        part.col=part.col.astype(float)
        x,y,z=np.moveaxis(part.pos,-1,0)
        shade=1-.13*np.clip(abs(x)/.235,0,1)-.16*np.clip((.16-y)/.14,0,1)
        part.col[skin_tri]*=shade[skin_tri,:,None]
    for part in local:
        part.pos += origin
    parts += local
    for part in parts:
        if part.uv is None:
            part.material = 'vertex colour'

    raw.parent.mkdir(parents=True, exist_ok=True)
    intake.write_gltf(ref, parts, raw, None, {
        'author': 'codex-models', 'status': 'WIP',
        'concept': 'CA-20-newman', 'recipe': 'newman_field.py',
    })
    return finish(raw, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    print(build(args.raw, args.out))
