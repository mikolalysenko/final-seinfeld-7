# blender -b -P turntable.py -- model.glb out_prefix
import bpy, sys, math, mathutils
glb, out = sys.argv[sys.argv.index("--") + 1:][:2]
if glb.endswith(".blend"):
    bpy.ops.wm.open_mainfile(filepath=glb)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)
objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
for o in objs:
    for p in o.data.polygons:
        p.use_smooth = True
pts = [o.matrix_world @ mathutils.Vector(c) for o in objs for c in o.bound_box]
lo = mathutils.Vector([min(p[i] for p in pts) for i in range(3)])
hi = mathutils.Vector([max(p[i] for p in pts) for i in range(3)])
ctr = (lo + hi) / 2
h = max(hi - lo)
sc = bpy.context.scene
sc.render.engine = "BLENDER_EEVEE"
sc.render.resolution_x, sc.render.resolution_y = 480, 640
sc.view_settings.view_transform = "Standard"
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.35, 0.36, 0.4, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.6
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); sc.collection.objects.link(sun)
sun.data.energy = 3.5; sun.rotation_euler = (math.radians(50), 0, math.radians(30))
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.lens = 85
up = "Z" if (hi - lo).z >= (hi - lo).y else "Y"
pivot = bpy.data.objects.new("pivot", None); sc.collection.objects.link(pivot)
pivot.location = ctr
for o in [o for o in sc.objects if o.parent is None and o not in (pivot, cam, sun)]:
    o.parent = pivot
    o.matrix_parent_inverse = pivot.matrix_world.inverted()
axis = 2 if up == "Z" else 1
def shoot(az, name, target, dist):
    r = [0, 0, 0]; r[axis] = math.radians(-az); pivot.rotation_euler = r
    bpy.context.view_layer.update()
    if up == "Z":
        cam.location = target + mathutils.Vector((0, -dist, 0))
    else:
        cam.location = target + mathutils.Vector((0, 0, dist))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", up).to_euler()
    sc.render.filepath = f"{out}-{name}.png"
    bpy.ops.render.render(write_still=True)
for az, n in ((0, "front"), (45, "threequarter"), (90, "side"), (180, "back")):
    shoot(az, n, ctr, h * 3.2)
headc = ctr.copy()
if up == "Z":
    headc.z = hi.z - h * .12
else:
    headc.y = hi.y - h * .12
shoot(0, "face", headc, h * .75)
shoot(30, "face34", headc, h * .75)
