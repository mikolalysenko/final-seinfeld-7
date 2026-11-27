"""Shot 1 (f0-164): Frank's airship from below against the Final Package, and the Seinfeld cast
parachuting out of its belly (replacing FF7's Cloud and party).

The Final Package hangs huge in its ring of fire at depth 0 (200 m from camera). A depth-sorted
3D holdout quad at depth -120 (80 m) punches the clean Highwind hull (with Cloud and FF7's party
erased) through the Final Package, while Jerry (with his mic stand), Elaine, George, Kramer and
Air Bud emerge out of the ship's belly hatch and plummet past the camera in front of both ship
and Package.
"""
import math
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix

import air_bud
import disney
import final_package as fp
import gang
import track

CUT = {
    "shot": 1, "frames": [0, 164],
    "note": "the Final Package behind Frank's airship as Jerry, Elaine, George, Kramer and Air Bud drop from its belly",
    "plate": {"fn": "sky:clean_plate"},
    "bloom": 0.2,
}

# in the clean sky's pixels (track.py): FF7's Meteor's rim is a circle of 120 about (95, -25)
FIRE = (95.0, -25.0, 160.0)       # the ring of fire on FF7's Meteor: solid from 49 to 140 pixels out
BOX = (104.0, 34.0)               # the parcel: low in its ring, so nearly all of it is in the picture
WIDE = 165.0                      # its long side in pixels
TURN = (-14.0, 0.0, -22.0)        # its bottom and right end toward us (we look up at it)
TUMBLE = 8.0                      # and it turns slowly over the shot (degrees about its own up)
TILT = 12.0                       # and its right end dipped toward the moon (degrees, clockwise in the picture)

SHIP_DEPTH = -120.0               # holdout quad plane (80 m from camera): between Final Package (200 m) and skydivers

SKYDIVE_POSES = {
    **gang.POSES,
    "skydive": {
        "spine": [("x", -16)], "chest": [("x", -14)], "neck": [("x", -14)], "head": [("x", -18)],
        "upper_arm": [("y", -28), ("x", 22)], "forearm": [("x", -34)], "fingers": [("y", -12)],
        "thigh.L": [("x", -28), ("y", -14)], "shin.L": [("x", 48)],
        "thigh.R": [("x", -12), ("y", 16)], "shin.R": [("x", 36)],
    },
    "hero_dive": {
        "spine": [("x", -12)], "chest": [("x", -10)], "neck": [("x", -20)], "head": [("x", -24)],
        "upper_arm": [("y", -18), ("x", 28)], "forearm": [("x", -26)], "fingers": [("y", 16)],
        "thigh.L": [("x", -36), ("y", -10)], "shin.L": [("x", 56)],
        "thigh.R": [("x", 8), ("y", 10)], "shin.R": [("x", 34)],
    },
}


def _ship_holdout(c, sc, mask_dir: Path):
    """Camera-aligned quad at SHIP_DEPTH turning clean Highwind hull pixels transparent (holdout)
    so the clean plate's Highwind appears in front of the Final Package and behind our skydivers."""
    bm = bmesh.new()
    # Slightly overscan frustum by 1 px to avoid any edge fringe
    pts = [
        sc.pos(-1.0, 225.0, SHIP_DEPTH),
        sc.pos(321.0, 225.0, SHIP_DEPTH),
        sc.pos(321.0, -1.0, SHIP_DEPTH),
        sc.pos(-1.0, -1.0, SHIP_DEPTH),
    ]
    vs = [bm.verts.new(p) for p in pts]
    face = bm.faces.new(vs)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for loop, uv in zip(face.loops, uvs):
        loop[uv_layer].uv = uv

    m = bpy.data.materials.new("highwind holdout")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.extension = "CLIP"
    tex.interpolation = "Linear"
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    hold = nt.nodes.new("ShaderNodeHoldout")
    mix = nt.nodes.new("ShaderNodeMixShader")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tex.outputs["Color"], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(hold.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    m.surface_render_method = "BLENDED"
    m.use_backface_culling = False

    ob = c.mesh_object("highwind holdout", bm, [m])
    ob.visible_shadow = False

    # Preload per-frame holdout masks lazily on each frame
    loaded = {}

    def update(f):
        p = mask_dir / f"{f:04d}.png"
        if f not in loaded and p.exists():
            im = bpy.data.images.load(str(p), check_existing=True)
            im.colorspace_settings.name = "Non-Color"
            loaded[f] = im
        if f in loaded:
            tex.image = loaded[f]

    update(CUT["frames"][0])
    c.each_frame(update)
    return ob


def _set_visible(meshes, shown: bool):
    for ob in meshes:
        ob.hide_render = not shown


def _stage_skydivers(c, sc):
    """Stage Jerry (+ mic stand), Elaine, George, Kramer, and Air Bud dropping from the Highwind belly."""
    c.poses.update(SKYDIVE_POSES)
    first, last = CUT["frames"]

    # Helper: convert (px, py, pixel_height) to world pos & depth in fp.Screen coordinates.
    # For a figure of height H m, apparent size = zoom * H / (dist + depth) => depth = zoom * H / px_h - dist.
    def drop_pos(px, py, px_h, H_m):
        cam_dist = sc.zoom * H_m / max(px_h, 4.0)
        depth = cam_dist - sc.dist
        return sc.pos(px, py, depth), depth

    # Human skydivers: (name, head, start_f, end_f, pose, keyframes [(f, px, py, px_h, yaw, pitch, roll)], seed)
    # Note: pitch ~ +95..+110 puts face/chest looking down toward Midgar (and toward our low upward-looking camera!).
    divers = [
        (
            "kramer", None, 122, 162, "skydive",
            [
                (122, 178, 42, 17, -30, 82, -18),
                (132, 198, 56, 25, -15, 86, -8),
                (144, 224, 80, 38, 12, 90, 14),
                (154, 254, 114, 54, 34, 94, 26),
                (162, 286, 152, 70, 52, 96, 32),
            ],
            11,
        ),
        (
            "elaine", "neutral", 126, 164, "skydive",
            [
                (126, 158, 48, 17, 25, 84, 12),
                (136, 140, 68, 26, 10, 88, 22),
                (148, 108, 100, 44, -12, 92, 18),
                (158, 72, 144, 68, -28, 94, 8),
                (164, 44, 188, 86, -38, 96, 0),
            ],
            17,
        ),
        (
            "george", "neutral", 132, 164, "skydive",
            [
                (132, 154, 34, 17, 18, 78, -22),
                (142, 138, 56, 27, -22, 84, -12),
                (152, 118, 92, 46, -58, 90, 14),
                (160, 98, 138, 70, -85, 94, 28),
                (164, 84, 176, 84, -100, 96, 36),
            ],
            23,
        ),
        (
            "jerry", "neutral", 138, 164, "hero_dive",
            [
                # Hero foreground drop replacing Cloud: plunges right out of the Highwind belly past the lens!
                (138, 160, 62, 22, -25, 80, -15),
                (144, 150, 82, 34, -18, 84, -10),
                (150, 140, 108, 52, -10, 88, -4),
                (155, 136, 138, 76, -2, 90, 4),
                (159, 138, 168, 108, 8, 92, 10),
                (162, 146, 198, 138, 16, 94, 15),
                (164, 156, 226, 164, 22, 96, 18),
            ],
            31,
        ),
    ]

    for name, head, start_f, end_f, pose_name, keys, seed in divers:
        actor = gang.cast(c, name, head=head)
        h_m = gang.HEIGHT.get(name, 1.75)
        actor.pivot = (0.0, 0.0, h_m * 0.5)
        extra_objs = []
        if name == "jerry":
            stand = gang.sling(c.prop(gang.mic_stand, name="jerry mic stand", fat=1.45, glow=0.15), actor, side="R")
            extra_objs.append(stand.obj)

        actor.pose(start_f, pose_name)
        actor.pose(end_f, pose_name, head=[("x", -28), ("z", 14 if name != "jerry" else -10)], ease="spline")
        disney.flail(actor, start_f, end_f, intensity=0.95 if name == "george" else 0.72, seed=seed, fade=2.0)

        for f in range(start_f, end_f + 1):
            px, py, px_h, yaw, pitch, roll = gang.at_keys([(r[0], r[1:]) for r in keys], f, smooth=False)
            pos, _ = drop_pos(px, py, px_h, h_m)
            # Offset z by -pivot so the actor's torso center lands squarely on (px, py)
            actor.place(f, pos=(pos[0], pos[1], pos[2] - h_m * 0.5), yaw=yaw, pitch=pitch, roll=roll, ease="linear")

        wanted_head = actor.heads.get(actor.head_keys.at(start_f))
        vis_meshes = [m for m in actor.meshes if (m not in actor.heads.values() or m == wanted_head)] + extra_objs
        hidden_heads = [m for m in actor.heads.values() if m != wanted_head]
        for hh in hidden_heads:
            hh.hide_render = True

        def toggle(f, ms=vis_meshes, a=start_f, b=end_f):
            _set_visible(ms, a <= f <= b)

        c.each_frame(toggle)

    # Air Bud: golden retriever skydiving belly-down with ears swept back and happy paddling paws!
    dog = air_bud.Dog(c, height=0.72, name="air bud", pup=False, collar=True)
    dog_keys = [
        (130, 174, 44, 12, -55, 8, -12),
        (140, 188, 66, 19, -46, 12, -8),
        (150, 206, 102, 30, -38, 15, -2),
        (158, 224, 142, 42, -32, 18, 4),
        (164, 244, 182, 52, -26, 20, 8),
    ]
    dog_objs = [p.obj for p in dog.parts]
    for f in range(130, 165):
        px, py, px_h, yaw, pitch, roll = gang.at_keys([(r[0], r[1:]) for r in dog_keys], f, smooth=False)
        pos, _ = drop_pos(px, py, px_h, 0.72)
        ph = (f - 130) * 0.65
        dog.key(
            f,
            (pos[0], pos[1], pos[2] - 0.34),
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            head=(-12.0, 6.0 * math.sin(ph * 0.6), 10.0 * math.cos(ph * 0.5)),
            jaw_open=20.0 + 5.0 * math.sin(ph),
            ears=(24.0 + 6.0 * math.sin(ph * 1.3), 48.0),
            wag=0.75,
            wag_phase=ph * 1.4,
            tail_pitch=-14.0,
            leg_angles={
                "FL": -48.0 + 18.0 * math.sin(ph),
                "FR": -48.0 + 18.0 * math.cos(ph),
                "BL": 42.0 - 16.0 * math.sin(ph),
                "BR": 42.0 - 16.0 * math.cos(ph),
            },
        )
    c.each_frame(lambda f, ms=dog_objs: _set_visible(ms, 130 <= f <= 164))


def build(c):
    sc = fp.Screen(c, 0, dist=200.0, zoom=2000.0)       # nearly flat: FF7's Meteor is far off
    pk = c.prop(fp.package, name="package", glow=2.2)
    fl = c.prop(fp.fire, name="fire", inner=0.1, peak=0.66, strength=0.5)     # FF7's Meteor here is a dark, smoky red
    first, last = CUT["frames"]
    for f in range(first, last + 1):
        turn = (TURN[0], TURN[1], TURN[2] + TUMBLE * (f - first) / (last - first))
        base = Euler([math.radians(v) for v in turn], "XYZ").to_matrix()
        s = track.scale(f)
        spin = Matrix.Rotation(math.radians(track.roll(f) + TILT), 3, "Y")      # +y is away from us: clockwise in the picture
        rot = [math.degrees(v) for v in (spin @ base).to_euler("XYZ")]
        size = sc.units(WIDE * s) / 1.62                                       # 1.62: the box's width as it is turned
        pk.key(f, pos=sc.pos(*track.to_frame(f, *BOX)), rot=rot, ease="linear")
        pk.size(f, (size, size, size), ease="linear")
        fx, fy = track.to_frame(f, FIRE[0], FIRE[1])
        fp.facing(fl, f, sc.pos(fx, fy, depth=14.0), sc.eye, sc.units(FIRE[2] * s, depth=14.0), ease="linear")
    fp.flicker(c, pk, glow=2.2)

    # Holdout quad at SHIP_DEPTH punches clean Highwind hull through Final Package while keeping skydivers in front
    mask_dir = Path(c.job["out"]).parents[1] / "clean" / "s01_package" / "ship_mask"
    _ship_holdout(c, sc, mask_dir)

    # Our Seinfeld cast jumping from the Highwind belly (zero Cloud / FF7 party!)
    _stage_skydivers(c, sc)

    c.sun(az=-40, el=-25, strength=1.5, color=(1.0, 0.72, 0.5))    # the red sky's light, from below with us
    c.sun(az=150, el=20, strength=2.2, color=(1.0, 0.42, 0.18))   # the Final Package's warm fire glow from behind
    c.sun(az=15, el=35, strength=1.1, color=(0.82, 0.86, 0.96))   # cool sky rim so the falling cast reads crisply
    c.ambient(0.24, (0.95, 0.62, 0.48))
