"""Elaine crosses the display floor; the camera pans ahead to the courtesy cart."""
import math

import disney
import gang
from common import TIFA, cast, facing, seen, showroom

CUT = {
    "shot": 3, "frames": [139, 192],
    "note": "Elaine strides off the display stage toward the camera, then away to the golf cart",
    "plate": {"fn": "s03_banner:plate", "clean": True},
}

TURN = (165, 177)           # she turns from walking at the lens to walking away right


def build(c):
    import props
    elaine = cast(c, "elaine")
    first, last = CUT["frames"]
    period = 14
    for f in range(first, last + 1):
        t = gang.at_keys([(TURN[0], 0.0), (TURN[1], 1.0)], f)
        elaine.place(f, pos=(0, 0, 0), yaw=72 * t, ease="linear")
    names = ["stride_l", "stride_fl", "stride_r", "stride_fr"]
    # Natural relaxed arm carry (slight outward right shoulder keeps purse clear of her skirt;
    # curled fingers grip the strap) plus an authentic step-down off the display stage at f144-153
    # matching FF7's 54 px drop at f145->151.
    bag_arm = {"upper_arm.R": [("y", -68), ("x", 4)], "forearm.R": [("x", -22)], "fingers.R": [("y", 52)]}
    for k in range(0, 4 * (last - first) // period + 3):
        f = int(round(first + k * period / 4.0))
        if 144 <= f <= 152:
            continue
        lead_z = 22.0 * gang.at_keys([(TURN[0] - 5, 0.0), (TURN[0] + 2, 1.0), (TURN[1] + 2, 0.0)], f)
        elaine.pose(f, names[k % 4], ease="spline" if k else None,
                    neck=[("z", lead_z * 0.35)], head=[("x", -4), ("z", lead_z * 0.65)],
                    **bag_arm)
    # Step/hop-down off the raised display stage (f144 anticipation -> f148 airborne step -> f151 soft knee absorb)
    elaine.pose(144, "stride_fl", ease="spline",
                _shift=(0, 0, -0.03), spine=[("x", 8)], head=[("x", 2)],
                **{"thigh.L": [("x", -26)], "shin.L": [("x", 32)], **bag_arm})
    elaine.pose(148, "stride_r", ease="out",
                _shift=(0, 0, 0.025), spine=[("x", 10)], head=[("x", -2)],
                **{"thigh.L": [("x", -34)], "shin.L": [("x", 18)],
                   "thigh.R": [("x", 14)], "shin.R": [("x", 48)],
                   "upper_arm.L": [("y", 70), ("x", -10)], "forearm.L": [("x", -24)], **bag_arm})
    elaine.pose(151, "stride_fr", ease="in_out3",
                _shift=(0, 0, -0.055), spine=[("x", 11)], head=[("x", 4)],
                **{"thigh.L": [("x", -36)], "shin.L": [("x", 52)],
                   "thigh.R": [("x", 6)], "shin.R": [("x", 28)], **bag_arm})
    # Confident swinging Manhattan stride: hip sway, pelvic roll, opposing chest twist & relaxed swinging elbows
    disney.overlap(elaine, "snappy", scale=0.75)
    disney.walk_layer(elaine, first, last, speed=1.0 / period, style="elaine",
                      amp=0.65, arms=0.25, legs=0.0, torso=0.80, fade=2.0)
    bag = c.prop(props.purse)
    for f in range(first, last + 1):
        # Hang the purse in world space under gravity from her curled right fingers (never parented to
        # hand.R's local frame, whose -Z points inward into her hip). The top of the leather arch sits
        # directly inside her hand while the flat bag hangs parallel to her thigh, clear of her skirt.
        yaw = elaine.place_keys.at(f)[3]
        a = math.radians(yaw)
        p = elaine.where(f, "hand.R", 0.78)
        out = 0.010
        bx = p.x - out * math.cos(a)
        by = p.y - out * math.sin(a)
        bz = p.z - 0.005
        turn_flare = 12.0 * gang.at_keys([(TURN[0], 0.0), (TURN[0] + 6, 1.0), (TURN[1] + 6, 0.0)], f)
        drop_bob = 8.0 * gang.at_keys([(145, 0.0), (149, 1.0), (154, 0.0)], f)
        swing = 14.0 * gang.at_keys([(first, 0), (first + 3, 1)], f) * math.sin(math.tau * (f - first - 2.0) / period)
        bag.key(f, pos=(bx, by, bz), rot=(-5.0 - turn_flare - drop_bob, swing, yaw - 90.0), ease="linear")
    rows = [(r[0], 0, 4, (r[3] - r[2]) / 1.62, (r[1], r[3])) for r in TIFA]
    gang.follow(c, rows, point=(0, 0, 0))
    import podium
    podium.parked(c, first, last)
    window_crossing(c, first, last)
    showroom(c, key=(-30, 35, 1.75), fill=.32)


# The two figures behind the glass never uncover the wall in the source pan. Fill only
# their tiny silhouettes along window rows; temporal cleaning alone brings them back.
WINDOW_FIGURES = [
    (139, 50, 88, 140, 6, 108, 140),
    (145, 67, 94, 138, 35, 108, 138),
    (151, 80, 96, 136, 58, 108, 136),
    (157, 88, 98, 135, 73, 109, 135),
    (163, 89, 99, 135, 88, 109, 135),
    (169, 91, 100, 139, 104, 109, 139),
    (175, 100, 101, 139, 113, 110, 139),
    (181, 140, 107, 139, 161, 112, 139),
    (187, 201, 112, 140, 226, 117, 140),
    (192, 254, 117, 140, 280, 120, 140),
]
_PLATES = None


def window_crossing(c, first, last):
    """The banner hides their torsos while Elaine walks in front of the display."""
    import bpy
    # A transparent holdout at the physical depth of the sign leaves Elaine and
    # the cart in front intact. Only the part of each distant actor below it shows.
    mesh = bpy.data.meshes.new("reverse of hanging sign")
    mesh.from_pydata([(0,0,0)]*4, [], [(0,1,2,3)])
    sign = bpy.data.objects.new("hanging showroom banner",mesh)
    c.scene.collection.objects.link(sign)
    mat = bpy.data.materials.new("banner holdout")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.links.new(tree.nodes.new("ShaderNodeHoldout").outputs[0],
                   tree.nodes.get("Material Output").inputs["Surface"])
    mesh.materials.append(mat)
    susan = gang.cast(c,"susan",head="gentle")
    kramer = gang.cast(c,"kramer",head="neutral")
    track = [(r[0],r[1:]) for r in WINDOW_FIGURES]
    for f in range(first,last+1):
        a,top,foot,b,_,bfoot = gang.at_keys(track,f,smooth=True)
        _,zoom = c.camera.matrix(f)
        # The sign edge cuts Susan just below the chest. Keep the same
        # floor scale for Kramer now that the lab escapee stands upright.
        depth = zoom*1.12/(foot-top)
        for actor,x,y,offset in ((susan,a,foot,0),(kramer,b,bfoot,1)):
            point = seen(c,f,x,y,depth+offset*.12)
            actor.place(f,pos=point,yaw=facing(c,f,point,36 if actor is susan else 76),ease="linear")
        for v,(x,y) in zip(mesh.vertices,((min(a,b)-24,-160),(max(a,b)+24,-160),
                                         (max(a,b)+24,top),(min(a,b)-24,top))):
            v.co = seen(c,f,x,y,depth-.6)
            v.keyframe_insert("co",frame=f)
    for actor,phase in ((susan,0),(kramer,2)):
        for j,f in enumerate(range(first,last+4,4)):
            actor.pose(f,("stride_l","stride_fl","stride_r","stride_fr")[(j+phase)%4],ease="spline" if j else None)


def plate(f, ff7, cut):
    from fs7.cine import clean
    import numpy as np
    global _PLATES
    if _PLATES is None or _PLATES[0] is not ff7:
        _PLATES = (ff7, clean.frames(cut, ff7))
    img = _PLATES[1][f - cut.first].copy()
    a, top, foot, b, btop, bfoot = gang.at_keys([(r[0], r[1:]) for r in WINDOW_FIGURES], f, smooth=False)
    # Merging overlaps prevents sampling either figure as the other's replacement.
    for y in range(int(top), int(max(foot, bfoot)) + 1):
        spans = [(int(a - 9), int(a + 10))]
        if y >= btop:
            spans.append((int(b - 13), int(b + 13)))
        spans.sort()
        if len(spans) == 2 and spans[1][0] <= spans[0][1] + 6:
            spans = [(spans[0][0], max(s[1] for s in spans))]
        for l, r in spans:
            l, r = max(0, l), min(319, r)
            left, right = img[y, max(0, l - 2)].copy(), img[y, min(319, r + 2)].copy()
            if l == 0:
                left = right
            t = np.linspace(0, 1, r - l + 1)[:, None]
            img[y, l:r + 1] = left * (1 - t) + right * t
    import podium
    return podium.reveal(f, ff7, cut, img)
