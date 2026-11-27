"""Build deliberately low-poly vehicles matching the authored BIKEGET design.

Run from the repository: uv run --with fast-simplification python tools/cine/highway_export.py
Only the authored field GLBs supply cast geometry; game mesh data is not exported.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from PIL import Image
from fs7 import config
from fs7.disc import Disc
from fs7.fieldmodel.scene import Library
from fs7.fieldmodel import faces as fieldfaces
from fs7.fieldmodel.importer import import_all
from fs7.preview.model import from_field
from fs7.preview.render import posed, render_frame
from fs7.preview.raster import ortho


def bake_face(model, indices, triangles):
    """Bake field eye/mouth cutouts onto the skin underneath before simplifying."""
    materials = model.tris.tex[indices]
    if np.any(materials == -2):
        raise ValueError(f"{model.name} has a missing face texture")
    solid = materials == -1
    body = triangles[solid]
    # Sample the whole face. Skin and texture quads can have opposite diagonals.
    weights = np.array([(i + 1/3, j + 1/3, 6 - i - j - 2/3)
                        for i in range(6) for j in range(6-i)]) / 6
    points = weights @ body
    colors = weights @ model.tris.rgb[indices[solid]]
    for index, triangle in zip(indices[~solid], triangles[~solid]):
        u, v = triangle[1:] - triangle[0]
        basis = np.array([u, v])
        if np.linalg.matrix_rank(basis) < 2:
            continue
        delta = points - triangle[0]
        uv = delta @ np.linalg.pinv(basis)
        inside = ((uv.min(axis=-1) >= -1e-6) & (uv.sum(axis=-1) <= 1+1e-6)
                  & (np.linalg.norm(delta - uv @ basis, axis=-1) < 1.0))
        if not inside.any():
            continue
        coords = np.column_stack([1 - uv[inside].sum(axis=1), uv[inside]])
        tex = model.textures[model.tris.tex[index]]
        xy = (coords @ model.tris.uv[index]).round().astype(int)
        pixels = tex[xy[:, 1] % tex.shape[0], xy[:, 0] % tex.shape[1]]
        tint = coords @ model.tris.rgb[index] * model.textured_scale
        alpha = pixels[:, 3:4] / 255
        colors[inside] = colors[inside] * (1-alpha) + pixels[:, :3] * tint * alpha
    return body, colors.mean(axis=1)



def face_tile(model, source, indices, origin):
    """Photograph the authored eyes, mouth and skin at their atlas resolution."""
    panels = source[model.tris.tex[indices] >= 0].reshape(-1, 3)
    low, high = panels.min(axis=0), panels.max(axis=0)
    centre = (low + high) / 2
    width = max((high - low)[:2]) * 1.24
    camera = ortho(centre + origin, 0, 128 / width, (128, 128))
    # Dilate the ragged outside edge so a subpixel silhouette cannot paint a
    # background-coloured triangle across a brow when projected at a new angle.
    background = (255, 0, 255)
    picture = render_frame(model, camera=camera, floor=False, lighting=False, dither=False,
                           background=background)
    occupied = np.any(np.asarray(picture) != background, axis=2)
    picture.putalpha(Image.fromarray((occupied * 255).astype(np.uint8)))
    tile = np.array(picture.resize((16, 16), Image.Resampling.LANCZOS))
    inside = np.argwhere(tile[:, :, 3] >= 128)
    for y, x in np.argwhere(tile[:, :, 3] < 128):
        sy, sx = inside[np.argmin(((inside - (y, x))**2).sum(axis=1))]
        tile[y, x] = tile[sy, sx]
    return tile[:, :, :3].tolist(), centre[:2] - width / 2, width


def heads():
    import fast_simplification

    disc = Disc.open(config.base_bin(1))
    try:
        seats = (('EARITH', -.43, -.14), ('TIFA', .43, -.14),
                 ('BALLET', -.36, .88), ('YUFI', .36, .88))
        imported = import_all(Library(disc), [config.MOD/'models/field'/f'{name}.glb'
                                              for name, _, _ in seats], party_maps=[])
        sheets, problems = fieldfaces.load(config.MOD)
        if problems:
            raise ValueError('; '.join(problems))
        imported.files[fieldfaces.TDB] = fieldfaces.write(
            imported.files.get(fieldfaces.TDB) or Library(disc).tdb.raw, sheets)
        lib = Library(disc, overrides=imported.files)
        out, tiles = [], []
        for slot, (name, x, y) in enumerate(seats):
            model = from_field(lib.party(name), None)
            mats = model.poses(0)[0]
            chosen = np.flatnonzero(model.tris.bone == 3)
            source = posed(model, mats)[chosen] - mats[3, :3, 3]
            tile, corner, width = face_tile(model, source, chosen, mats[3, :3, 3])
            tiles.append(tile)
            body, colors = bake_face(model, chosen, source)
            points, faces = np.unique(body.reshape(-1, 3).round(3), axis=0, return_inverse=True)
            verts, faces = fast_simplification.simplify(points, faces.reshape(-1, 3), target_count=92)
            centres = body.mean(axis=1)
            offset = np.array([x*850, -1.54*850, y*850-250])
            seen = set()
            for face in faces:
                tri = verts[face]
                xyz = (tri + offset).round(2)
                a, b, c = xyz.round().astype(int)
                key = min(tuple(map(tuple, order)) for order in ((a, b, c), (b, c, a), (c, a, b)))
                if key in seen or not np.cross(b-a, c-a).any():
                    continue
                seen.add(key)
                nearest = np.argmin(((centres-tri.mean(axis=0))**2).sum(axis=1))
                item = [xyz.tolist(), colors[nearest].clip(0, 255).round().astype(int).tolist()]
                # Project onto the existing front surface. The tile shares its depth
                # and outline with the head at every camera angle.
                uv = (tri[:, :2] - corner) * (16 / width) - 0.5
                normal = np.cross(b-a, c-a)
                midpoint = uv.mean(axis=0)
                in_tile = np.all((-2 <= midpoint) & (midpoint <= 17))
                if in_tile and normal[2] > .08 * np.linalg.norm(normal) and tri.mean(axis=0)[2] < 0:
                    item.append([slot, uv.round().clip(0, 15).astype(int).tolist()])
                out.append(item)
        return out, tiles
    finally:
        disc.close()

# Native vehicles use closed, deliberately simple solids. Reduction of the
# detailed movie wheels destroys their silhouette at the PS1's polygon budget.
import math
class Native:
    def __init__(self, scale, offset):
        self.faces=[];self.scale=scale;self.offset=offset
    def face(self, points, rgb):
        normal=np.cross(np.array(points[1])-points[0],np.array(points[2])-points[0]);normal/=max(np.linalg.norm(normal),1e-9)
        shade=.70+.30*max(0,normal.dot((np.array((.3,-.45,.84))/np.linalg.norm((.3,-.45,.84)))))
        self.faces.append([[[round(x*self.scale),round(-z*self.scale),round(y*self.scale+self.offset)] for x,y,z in reversed(points)], [round(c*shade) for c in rgb]])
    def box(self,p,size,rgb):
        x,y,z=p;a,b,c=[v/2 for v in size]
        v=[(x+sx*a,y+sy*b,z+sz*c) for sx,sy,sz in ((-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1))]
        for ids in ((0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)):
            self.face([v[i] for i in ids],rgb)
    def tube(self,a,b,r,rgb,n=6):
        a,b=np.array(a,dtype=float),np.array(b,dtype=float);d=b-a;d/=np.linalg.norm(d);u=np.cross(d,(0,0,1))
        if np.linalg.norm(u)<.01:u=np.cross(d,(0,1,0))
        u/=np.linalg.norm(u);v=np.cross(d,u)
        rings=[[p+r*(math.cos(k*math.tau/n)*u+math.sin(k*math.tau/n)*v) for k in range(n)] for p in (a,b)]
        for k in range(n):
            j=(k+1)%n;self.face([rings[0][k],rings[0][j],rings[1][j],rings[1][k]],rgb)
        for end,ring in enumerate(rings):
            for k in range(1,n-1):
                pts=[ring[0],ring[k],ring[k+1]]
                self.face(pts if end else pts[::-1],rgb)
    def wheels(self,width,ys,r):
        for x in (-width,width):
            for y in ys:
                self.tube((x-.09,y,r),(x+.09,y,r),r,(28,32,34),8)
                side=x+(.095 if x>0 else -.095)
                self.tube((side,y,r),(side+(.015 if x>0 else -.015),y,r),r*.55,(144,153,155),6)
red=(144,30,47);metal=(147,157,162);black=(31,36,40);cream=(235,213,163);teal=(31,121,116);wood=(128,78,42)

def fleet_panel(mesh, corners):
    """Tessellate the panel itself. Both strokes share their edges with the upholstery."""
    bl, br, tr, tl = map(np.asarray, corners)
    # The lower stripe tapers to the blunt point in the Vandelay V. Its
    # amber insert is large enough to survive the pursuit camera's pixel size.
    bottom = (0, .37, .47, .53, .63, 1)
    top = (0, .04, .32, .68, .96, 1)
    palette = ((213,193,152),(26,55,99),(222,163,55),(26,55,99),(213,193,152))
    for i, color in enumerate(palette):
        mesh.face([bl+(br-bl)*bottom[i], bl+(br-bl)*bottom[i+1],
                   tl+(tr-tl)*top[i+1], tl+(tr-tl)*top[i]], color)

s=Native(950,-748)
s.box((0,.02,.29),(.68,1.45,.17),red)
s.box((0,-.27,.39),(.56,.72,.12),black)
# The rounded battery cover, chrome bumper and tail lamp face the player
# through almost the entire chase. Give the cover its own curved silhouette.
rings = []
for z, width, length in ((.32, .46, .42), (.50, .49, .44), (.61, .39, .33)):
    rings.append([(width*math.cos(k*math.tau/8), .46 + length*math.sin(k*math.tau/8), z)
                  for k in range(8)])
for k in range(8):
    j = (k+1) % 8
    for lower, upper in zip(rings, rings[1:]):
        s.face([lower[k], lower[j], upper[j], upper[k]], red)
    s.face([rings[-1][k], rings[-1][j], (0,.46,.66)], red)
    s.face([rings[0][j], rings[0][k], (0,.46,.32)], red)
s.box((0,.88,.47),(.40,.07,.10),(247,63,44))
s.box((0,.87,.32),(.57,.10,.065),metal)
s.tube((0,.24,.4),(0,.24,.87),.07,metal)
s.box((0,.2,.88),(.57,.55,.15),black)
s.box((0,.46,1.16),(.57,.14,.57),black)
# The fifth box face points at the chase lens (+Y).
del s.faces[-2]
fleet_panel(s,[(.285,.53,.875),(-.285,.53,.875),(-.285,.53,1.445),(.285,.53,1.445)])
s.tube((0,-.62,.3),(0,-.25,1.09),.05,red)
s.tube((-.34,-.25,1.09),(.34,-.25,1.09),.035,black)
s.box((0,-.25,1.1),(.29,.17,.08),cream)
# The grocery basket is carried by two struts bolted into the front deck.
for x in (-.14, .14):
    s.tube((x,-.59,.32),(x,-.90,.87),.026,metal,n=3)
s.box((0,-.9,.97),(.35,.26,.26),cream)
# Leave both rear tyres visible from the chase camera, outside the seat back.
s.wheels(.44,(-.57,.51),.22)
for x in (-.34, .34):
    s.box((x,.18,1.04),(.07,.42,.07),black)
    s.box((x,.34,.95),(.05,.06,.16),metal)
for y in (-1.08,-.72):
    s.box((0,y,1.14),(.48,.035,.035),metal)
for x in (-.23,.23):
    s.box((x,-.90,1.14),(.035,.39,.035),metal)
    s.box((x,-1.08,1.01),(.035,.035,.27),metal)
# Nine pursuit slots allocate their own GPU packets. Keep the four-wheel
# silhouette, upright back, tiller and basket in a smaller mesh for the troops.
pursuit=Native(950,-748)
pursuit.box((0,.02,.32),(.80,1.54,.19),teal)
pursuit.box((0,.29,.62),(.60,.62,.48),teal)
pursuit.box((0,.23,.90),(.65,.63,.14),black)
# The low rear bolster sits between the overspilling hips, below the trouser line.
a=np.array((0,.60,.60)); b=np.array((0,1.23,.96))
side=np.array((.32,0,0)); thick=np.array((0,.045,-.047))
corners=[p + dx*side + dz*thick for p in (a,b) for dx,dz in ((-1,-1),(1,-1),(1,1),(-1,1))]
for ids in ((0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)):
    points=[corners[i] for i in ids]
    if np.dot(np.cross(points[1]-points[0],points[2]-points[0]),np.mean(points,axis=0)-(a+b)/2)<0:
        points.reverse()
    if ids == (2,6,7,3):
        fleet_panel(pursuit,[corners[i] for i in (2,3,7,6)])
    else:
        pursuit.face(points,cream)
pursuit.tube((0,-.72,.35),(0,-1.11,1.59),.052,metal,4)
# Both ends terminate inside sealed solids (deck and handlebar clamp).
del pursuit.faces[-4:]
pursuit.box((0,-1.11,1.59),(1.40,.09,.075),black)
for x in (-.70,.70):
    pursuit.box((x,-.97,1.59),(.075,.36,.075),black)
pursuit.box((0,-1.19,.96),(.47,.53,.29),cream)
for x in (-.44,.44):
    for y in (-.56,.49):
        # Two convex quads close each six-sided wheel. The outboard cap
        # doubles as a brushed-steel hub under the highway packet limit.
        rings = [[(ax, y+.23*math.cos(k*math.tau/6), .23+.23*math.sin(k*math.tau/6))
                  for k in range(6)] for ax in (x-.095, x+.095)]
        for k in range(6):
            j=(k+1)%6
            pursuit.face([rings[0][k],rings[0][j],rings[1][j],rings[1][k]],black)
        for end,ring in enumerate(rings):
            for ids in ((0,1,2,3),(0,3,4,5)):
                points=[ring[k] for k in ids]
                pursuit.face(points if end else points[::-1], metal if bool(end)==(x>0) else black)

c=Native(850,-250)
c.box((0,.1,.44),(1.65,2.8,.23),teal)
c.box((0,-1.2,.69),(1.6,.35,.52),cream)
c.box((0,-1.39,.43),(1.83,.12,.13),metal)
for x in (-.59,.59): c.box((x,-1.385,.77),(.22,.03,.18),(255,240,171))
for x in (-.78,.78):
    for y in (-.72,.32):c.box((x,y,1.42),(.045,.045,1.64),metal)
    c.box((x,.92,.82),(.08,1.13,.62),teal)
c.box((0,-.12,.85),(1.43,.66,.14),black)
c.box((0,.2,1.1),(1.43,.13,.55),black)
c.box((0,.91,.81),(1.42,.62,.14),wood)
c.box((0,1.48,.81),(1.64,.08,.62),teal)
c.box((0,-.18,2.25),(1.91,1.56,.09),cream)
for x in (-.8,-.4,0,.4,.8):c.box((x,-.18,2.3),(.19,1.55,.015),teal)
# Suitcases strapped above the rear cargo deck.
for x,y,z,w,h in ((-.52,1.59,1.28,.44,.35),(.52,1.57,1.32,.48,.4),(.52,1.57,1.68,.4,.31),(-.52,1.59,1.6,.35,.26)):
    c.box((x,y,z),(w,.52,h),wood if x<0 else cream)
    c.box((x,y-.266,z),(.045,.02,h),black)
for x in (-.56,.56):
    c.box((x,1.48,.96),(.4,.46,.19),wood)
    for dx in (-.1,.1):c.tube((x+dx,1.48,1.05),(x+dx,1.48,1.17),.105,(213,149,65),5)
c.tube((-.43,-.8,.61),(-.43,-.48,1.25),.035,metal)
for k in range(8):
    a,b=k*math.tau/8,(k+1)*math.tau/8
    c.tube((-.43+.21*math.cos(a),-.48+.1*math.sin(a),1.25+.16*math.sin(a)),(-.43+.21*math.cos(b),-.48+.1*math.sin(b),1.25+.16*math.sin(b)),.025,black,4)
c.tube((.78,1.15,.65),(.88,1.25,1.5),.13,black,6)
for x in (.85,.95):
    c.box((x,1.3,1.75),(.025,.025,.9),metal)
    c.box((x+.05,1.3,2.2),(.15,.06,.07),metal)
c.wheels(.84,(-.88,1.02),.32)
vehicle=list(c.faces)
# Compact seated bodies retain the movie's clothes and physical seat contacts.
# The sculpted heads below retain the individual cast likenesses.
skin=(220,163,123)
for x,y,shirt,pants in ((-.43,-.14,(77,125,46),(183,178,156)),(.43,-.14,(48,32,29),(49,31,29)),(-.36,.88,(109,103,81),(50,64,80)),(.36,.88,(142,93,58),(97,86,63))):
    c.box((x,y,1.28),(.38,.25,.52),shirt)
    c.box((x,y,.97),(.4,.35,.18),pants)
    for sign in (-1,1):
        hip=(x+sign*.13,y,.96);knee=(x+sign*.14,y-.35,.87);ankle=(x+sign*.14,y-.39,.61)
        c.tube(hip,knee,.105,pants,4);c.tube(knee,ankle,.085,pants,4)
        c.box((ankle[0],ankle[1]-.08,.6),(.16,.24,.12),(47,39,32))
        shoulder=(x+sign*.23,y,1.47);elbow=(x+sign*.25,y-.15,1.24);hand=(x+sign*.21,y-.3,1.22)
        c.tube(shoulder,elbow,.075,shirt,4);c.tube(elbow,hand,.065,skin,4)
def hull(part, rings, colors, cap_color=None):
    """Closed ring loft. Each band has its own uniform fabric or trim colour."""
    count = len(rings[0])
    for lower, upper, color in zip(rings, rings[1:], colors):
        for k in range(count):
            j = (k + 1) % count
            part.face([lower[k], lower[j], upper[j], upper[k]], color)
    for k in range(1, count-1, 2):
        indices = [0, *range(k, min(k+3, count))]
        part.face([rings[0][i] for i in reversed(indices)], colors[0])
        part.face([rings[-1][i] for i in indices], cap_color or colors[-1])


def coat_ring(x, y, z, width, depth, count=10):
    return [(x + width*math.cos(k*math.tau/count), y + depth*math.sin(k*math.tau/count), z)
            for k in range(count)]


def sleeve(part, a, b, sections, colors, count=5):
    """Rounded sleeves and boots, tapered toward the wrist or ankle."""
    a, b = np.array(a), np.array(b)
    axis = b-a
    cross = np.cross(axis, (1, 0, 0))
    cross /= np.linalg.norm(cross)
    across = np.cross(cross, axis)
    across /= np.linalg.norm(across)
    rings = [[a+t*axis + width*across*math.cos(k*math.tau/count)
              + depth*cross*math.sin(k*math.tau/count) for k in range(count)]
             for t,width,depth in sections]
    hull(part, rings, colors)


def guard_uniform():
    from fs7.cine import pursuit as pose

    uniform = {bone: Native(950, -748) for bone in (4, 5, 7, 8, 11, 12, 14, 15, 17, 18)}
    blue = (89, 105, 169)
    navy = (58, 68, 117)
    trousers = (55, 62, 99)
    belt = (40, 43, 56)
    steel = (153, 164, 183)
    # The trousers disappear under the overhang. Use one continuous surface
    # from the waistband to the collar so the bare waist stays attached on hits.
    flesh = (242, 173, 132)
    def stomach_panel(part, corners):
        lo_l, lo_r, hi_r, hi_l = map(np.asarray, corners)
        def inset(u, v):
            left = (1-v)*lo_l + v*hi_l
            right = (1-v)*lo_r + v*hi_r
            return (1-u)*left + u*right + (0, .04, 0)
        navel = [inset(.44,.43), inset(.57,.44), inset(.59,.57), inset(.42,.58)]
        for k in range(4):
            j = (k+1) % 4
            part.face([corners[k],corners[j],navel[j],navel[k]], flesh)
        part.face(navel, (143, 83, 69))

    def shirt_front(part, corners):
        left, right, top_right, top_left = map(np.asarray, corners)
        # The last button holds the two shirt fronts together above a wedge
        # of exposed belly. All three panels share edges, including the slit.
        lower_l = left + .34*(right-left)
        lower_r = left + .66*(right-left)
        button = (top_left+top_right)/2
        part.face([left,lower_l,button,top_left], blue)
        part.face([lower_l,lower_r,button], flesh)
        part.face([lower_r,right,top_right,button], (82,97,155))

    def shirt_hem(part, corners):
        a, b, c, d = map(np.asarray, corners)
        for lo, hi, colour in ((0,.34,navy),(.34,.66,flesh),(.66,1,navy)):
            part.face([a+lo*(b-a),a+hi*(b-a),d+hi*(c-d),d+lo*(c-d)], colour)

    jacket = uniform[5]
    # Front is -Y. The lower fold hangs over the knees, while the rolled
    # hem rides up at the front and dips across the small of the back.
    rings = []
    for y,z,w,d,front,back in (
        (.27,1.00,.55,.48,-.12,.03), (.13,.94,.82,.78,-.19,.10),
        (-.05,1.12,1.18,1.01,-.33,-.02), (-.05,1.37,1.32,1.18,-.16,-.09),
        (.09,1.57,1.13,1.03,.14,-.19), (.10,1.63,1.15,1.03,.14,-.19),
        (.35,1.85,.87,.81,.075,-.14), (.73,1.97,.56,.55,.01,-.08),
        (1.11,2.01,.23,.20,0,0)):
        ring = []
        for x,ry,_ in coat_ring(0,y,z,w,d):
            t = (ry-y)/d
            # The front drops into the lap. The back tapers into the cushion.
            ring.append((x*(1-.25*max(0,t)), ry,
                         z + front*max(0,-t) + back*max(0,t)))
        rings.append(ring)
    # Rear half-sections, seen from Jerry's camera. The outer point is the
    # hip; the cheek peaks farther aft, then draws inward to the centre seam.
    # The bottom hangs to either side of the 0.65-wide seat, clear of the tyres.
    rear = [
        ((.68,.63,.72),(.46,.96,.69),(0,.86,.96)),
        ((.95,.69,.66),(.56,1.20,.65),(0,1.04,.93)),
        ((1.17,.77,1.03),(.62,1.44,.81),(0,1.23,1.01)),
        ((1.25,.81,1.29),(.60,1.55,1.19),(0,1.31,1.21)),
        ((1.06,.88,1.52),(.53,1.43,1.58),(0,1.31,1.61)),
        ((1.07,.89,1.58),(.53,1.44,1.64),(0,1.32,1.67)),
    ]
    for i,ring in enumerate(rings):
        if i < len(rear):
            hip,cheek,centre = rear[i]
            ring[1:5] = [hip,cheek,centre,(-cheek[0],*cheek[1:]),(-hip[0],*hip[1:])]
        else:
            ring.insert(3,tuple((np.asarray(ring[2])+ring[3])/2))

    colours = [belt,(218,143,108),flesh,(249,185,145),navy,blue,(120,132,183),navy]
    front_detail = {2: stomach_panel, 4: shirt_hem, 5: shirt_front}
    for band,(bottom,top) in enumerate(zip(rings,rings[1:])):
        for i in range(len(bottom)):
            j = (i+1)%len(bottom)
            corners = [bottom[i],bottom[j],top[j],top[i]]
            colour = colours[band]
            if i == 8 and band in front_detail:
                front_detail[band](jacket,corners)
            elif i in (2,3) and band in (2,3):
                # Two flush strips meet inside the sculpted cleft. Taper the
                # shadow to a point below the shirt; make it broadest at the waistband.
                a,b,c,d = map(np.asarray,corners)
                lo,hi = (.21,.16) if band == 2 else (.16,0)
                if i == 2:
                    p,q = b+lo*(a-b), c+hi*(d-c)
                    jacket.face([a,p,q,d],colour)
                    jacket.face([p,b,c,q] if hi else [p,b,c],(115,65,57))
                else:
                    p,q = a+lo*(b-a), d+hi*(c-d)
                    jacket.face([p,b,c,q],colour)
                    jacket.face([a,p,q,d] if hi else [a,p,d],(143,80,65))
            else:
                if 1 <= i <= 4 and band < 2:
                    colour = trousers if band == 0 else (66,77,110)
                jacket.face(corners,colour)
    # A fan follows the scalloped underside without bridging the two low lobes.
    for i in range(len(rings[0])):
        j = (i+1)%len(rings[0])
        jacket.face([rings[0][j],rings[0][i],(0,.28,.93)],trousers)
    collar = rings[-1]
    for k in range(1,len(collar)-1,2):
        jacket.face([collar[t] for t in [0,*range(k,min(k+3,len(collar)))]],navy)
    hips = uniform[4]
    hull(hips,[coat_ring(0,.34,.89,.38,.31,8),coat_ring(0,.34,1.09,.61,.50,8)],[trousers])
    for sign, upper, fore, thigh, shin in ((-1,7,8,14,15),(1,11,12,17,18)):
        shoulder, elbow, hand, hip, knee, ankle = [
            pose.side(point,sign) for point in (pose.SHOULDER,pose.ELBOW,pose.GRIP,pose.HIP,pose.KNEE,pose.ANKLE)]
        sleeve(uniform[upper], shoulder, elbow,
               [(-.12,.105,.12),(.16,.15,.15),(.32,.095,.10),(1.06,.083,.088)],
               [steel, belt, blue])
        sleeve(uniform[fore], elbow, hand,
               [(-.06,.085,.087),(.23,.097,.091),(.78,.071,.068),(1.07,.076,.075)],
               [blue, navy, belt])
        sleeve(uniform[thigh], hip, knee,
               [(-.14,.21,.22),(.32,.26,.24),(1.1,.19,.19)], [trousers, trousers])
        sleeve(uniform[shin], knee, ankle,
               [(-.06,.18,.17),(.24,.19,.20),(.96,.125,.12)], [steel, belt])
        x,y,z = ankle
        hull(uniform[shin], [coat_ring(x,y-.12,z+dz,w,d,6) for dz,w,d in
                             ((-.12,.15,.26),(-.05,.17,.28),(.09,.13,.20))], [black, belt])
    return {str(bone): part.faces for bone,part in uniform.items()}


if __name__ == '__main__':
    passengers, tiles = heads()
    c.faces += passengers
    result={'version':4,'scooter':s.faces,'cart':c.faces,'arcade_cart':vehicle,
            'face_tiles':tiles,'pursuit_scooter':pursuit.faces,'pursuit_uniform':guard_uniform()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='compare the generated geometry with the installed export')
    args = parser.parse_args()
    path = config.MOD/'models/highway/getaway.json'
    encoded = json.dumps(result, separators=(',', ':')) + '\n'
    if args.check:
        if path.read_text() != encoded:
            raise SystemExit("Stale highway export. Run tools/cine/highway_export.py to regenerate it.")
    else:
        path.write_text(encoded)
    print('EXPORTED',{k:len(v) for k,v in result.items() if isinstance(v,list)},flush=True)
