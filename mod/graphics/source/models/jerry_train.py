"""Adult train Jerry: blue rolled-sleeve shirt, compact shoes, shared field head.

The frozen installed ROOTMAP-00 supplies hands and jeans. Two short shoe
sections per foot preserve the native articulated toe pivots.
The native rig supplies every pivot and clip. The master supplies the adult field head, fitted using the original models' skin
landmarks. Pass an unoccluded head donor when applying a later AO pass.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'mod/graphics/source/models'))
from fs7 import intake
from exceptional_field_faces import jerry_parts, bind_face
from elaine_combat import loft, ring_mesh, transform, paint, conform_edges


def build(source, master, out):
    source, master, out = Path(source), Path(master), Path(out)
    ref, parts, details = jerry_parts(source, master, 'ROOTMAP-00')
    J = ref.joint
    shirt = np.array([119., 150., 185.])
    seam = np.array([93., 119., 153.])
    skin = np.array([231., 178., 132.])
    jeans = np.array([115., 143., 171.])
    belt = np.array([52., 38., 31.])
    replaced = {1, 2, 6, 7, 11, 12, 17, 18, 22, 23}
    parts = [part for part in parts if part.bone not in replaced]
    for part in parts:
        if part.bone in (8, 13):
            part.col[:] = skin

    # Two deliberately triangulated sneaker sections per foot. Their overlap
    # spans the native toe pivot, retaining the original bend without long toes.
    for heel, toe in [(17, 18), (22, 23)]:
        cx = J(heel)[0]
        for bone, outline, top in [
            (heel, [(-.09, -.105), (-.105, .055), (-.085, .115),
                    (.085, .115), (.105, .055), (.09, -.105)],
             lambda z: .155 - .035 * (z + .105) / .22),
            (toe, [(-.085, .065), (-.105, .17), (-.075, .245),
                   (.075, .245), (.105, .17), (.085, .065)],
             lambda z: .125 - .055 * (z - .065) / .18),
        ]:
            lower = np.array([[cx + x, .012, z] for x, z in outline])
            upper = np.array([[cx + x * .9, top(z), z] for x, z in outline])
            ring_mesh(bone, [lower, upper], [239., 235., 218.], parts)

    # Author torso rings in the chest's X/right, Y/up, Z/front frame.
    m = ref.bones[2]
    axes = np.column_stack([m[:3, 0], m[:3, 2], -m[:3, 1]])
    local = []
    torso = loft(2, [[0, y, 0] for y in [-.11, .02, .28, .38]],
                 [(.19, .12), (.175, .11), (.220, .125), (.095, .065)],
                 shirt, local, 8, ([1, 0, 0], [0, 0, 1]))
    paint(torso, [(-.012, -.11), (.012, -.11), (.012, .38), (-.012, .38)], seam)
    paint(torso, [(-.055, .39), (.055, .39), (0, .305)], skin)
    for sign in [-1, 1]:
        paint(torso, [(sign * .045, .385), (sign * .100, .335),
                      (sign * .048, .285), (sign * .020, .330)], shirt * 1.13)
    conform_edges(torso)
    parts.extend(transform(part, J(2), axes) for part in local)

    local = []
    loft(1, [[0, -.105, 0], [0, .02, 0]], [(.18, .125), (.19, .125)],
         jeans, local, 8, ([1, 0, 0], [0, 0, 1]))
    waist = loft(1, [[0, -.005, 0], [0, .037, 0]], [(.193, .13)] * 2,
                 belt, local, 8, ([1, 0, 0], [0, 0, 1]))
    paint(waist, [(-.027, -.002), (.027, -.002), (.027, .034), (-.027, .034)],
          [172., 143., 83.])
    parts.extend(transform(part, J(1), axes) for part in local)

    for upper, fore, hand in [(6, 7, 8), (11, 12, 13)]:
        a, b, c = J(upper), J(fore), J(hand)
        d = b - a
        cap = a + [-np.sign(a[0])*.04, .015, 0]
        loft(upper, [cap, a + d * .16, a + d * .55, b + d * .06],
             [(.055, .070), (.090, .090), (.088, .085), (.080, .078)], shirt, parts, 8)
        d = c - b
        loft(fore, [b - d * .07, b + d * .30],
             [(.084, .082), (.082, .080)], shirt, parts, 8)
        loft(fore, [b + d * .23, b + d * .34],
             [(.090, .088), (.090, .088)], shirt * 1.13, parts, 8)
        loft(fore, [b + d * .30, c + d * .04],
             [(.075, .072), (.065, .062)], skin, parts, 8)

    for part in parts:
        if part.bone in (2, 6, 7, 11, 12) and part.uv is None:
            colour = part.col.astype(float)
            shirt_mask = (colour[:, :, 2] > colour[:, :, 0]*1.12)
            if part.bone == 2:
                local = (part.pos-J(2))@axes
                x,y,z = np.moveaxis(local,-1,0)
                shade = 1-.19*np.clip((abs(x)-.1)/.12,0,1)-.14*np.exp(-((y+.07)/.055)**2)
                highlight = .055*np.exp(-((y-.22)/.12)**2)*(z>0)
            else:
                upper = part.bone in (6,11)
                start=J(part.bone);end=J(part.bone+1);axis=end-start;reach=np.linalg.norm(axis);axis/=reach
                t=(part.pos-start)@axis/reach
                shade=1-.20*np.exp(-((t-(.87 if upper else .27))/.08)**2)
                highlight=.045*np.exp(-((t-(.66 if upper else .16))/.10)**2)
            colour[shirt_mask]*=shade[shirt_mask,None]
            colour[shirt_mask]+=highlight[shirt_mask,None]*np.array([180.,200.,225.])
            part.col=np.clip(colour,0,255)
        if part.uv is None:
            part.material = 'vertex colour'
    out.parent.mkdir(parents=True, exist_ok=True)
    bind_face(ref, 'ROOTMAP-00', 0, out.with_name(out.stem + '-starter.glb'))
    return intake.write_gltf(ref, parts, out, None, {
        'author': 'codex-models', 'status': 'WIP',
        'concept': 'CA-05-train-jerry', 'recipe': 'jerry_train.py',
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'native_face': 0, 'shoe_z_bounds': [-.105, .245], **details,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--master', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(build(args.source, args.master, args.out))
