"""Canyon fly-in, running reverse and the camera lifting over the summit."""

from gang import at_keys, frame_point

# Native picture marks at the descendant's feet. Scale is square display
# pixels per metre. The camera never follows the individual footfalls.
RUN = [
    (161, (38, 69, 0.5, 176, 93)),
    (177, (38, 68, 2, 178, 96)),
    (190, (37, 65, 4.6, 183, 96)),
    (205, (37, 62, 7.8, 185, 104)),
    (220, (41, 57, 15, 177, 114)),
    (232, (48, 42, 22, 149, 116)),
    (242, (52, 35, 32, 98, 119)),
    (250, (56, 28, 40, 87, 132)),
    (270, (58, 26, 45, 103, 139)),
    (300, (56, 24, 50, 137, 137)),
    (335, (49, 20, 56, 141, 138)),
    (358, (48, 18, 58, 137, 134)),
]
CLIMB = [
    (359, (78, 4, 115, 129, 166)),
    (379, (72, 4, 116, 144, 166)),
    (393, (60, 5, 114, 142, 165)),
    (406, (18, 7, 106, 154, 164)),
    (416, (2, 8, 107, 136, 163)),
    (427, (-13, 6, 122, 55, 169)),
    (438, (-31, 6, 128, -38, 175)),
    (451, (-54, 6, 108, -120, 156)),
    (468, (-81, 7, 84, -169, 151)),
    (479, (-98, 13, 44, -103, 141)),
    (480, (114, 21, 30, 145, 120)),
    (489, (119, 24, 36, 111, 105)),
    (504, (123, 22, 35, 88, 86)),
    (517, (120, 19, 39, 76, 94)),
    (530, (121, 22, 34, 119, 74)),
    (542, (125, 26, 32, 115, 62)),
    (553, (128, 26, 25, 145, 75)),
    (562, (129, 23, 21, 166, 74)),
    (573, (133, 18, 17, 184, 66)),
    (583, (138, 16, 19, 170, 68)),
    (594, (145, 12, 23, 160, 100)),
    (606, (151, 8, 29, 150, 100)),
    (616, (143, 6, 41, 124, 91)),
    (632, (134, 6, 70, 130, 132)),
]
SUMMIT = [
    (633, (163, 6, 72, 130, 137)),
    (643, (154, 7, 72, 132, 136)),
    (658, (143, 8, 72, 134, 140)),
    (690, (137, 8, 72, 142, 144)),
    (700, (137, 9, 61, 142, 151)),
    (710, (137, 11, 49, 143, 162)),
    (725, (139, 16, 35, 131, 175)),
    (740, (145, 22, 25, 125, 179)),
    (756, (152, 25, 16, 123, 179)),
    (775, (152, 26, 13, 129, 176)),
    (800, (151, 28, 12, 137, 177)),
    (851, (151, 28, 8, 146, 175)),
    (912, (151, 28, 6, 151, 173)),
    (977, (151, 28, 5.5, 154, 173)),
]


def light(c):
    c.sun(az=144, el=56, strength=2.35, color=(1, 0.87, 0.66), angle=9)
    c.ambient(0.36, (0.67, 0.73, 0.88))


def follow(c, adult, marks):
    for f in range(c.first, c.last + 1):
        az, el, size, x, y = at_keys(marks, f, smooth=False)
        root = adult.body.point(f, (0, 0, 0))
        # During flight the family passes above the ledge. Its contact plane
        # and jump come from the solved rig, with the shot framing the landing.
        if marks is RUN:
            root.z = 0
        frame_point(c, f, root, az, el, 300 / size, (x, y), zoom=300, ease="linear")
    c.flash(c.first, 0)
    c.plate(c.first, 1)


# The two cubs disappear on opposite edges in the running reverse, return on
# different ledges, and cross close to the camera as it clears the summit.
# Each mark gives the film-plane location of the feet and standing height.
CHICKS = {
    "run": [
        (161, (173, 91, 1), (177, 92, 1)),
        (190, (182, 80, 3), (193, 86, 3)),
        (205, (186, 79, 6), (202, 88, 5)),
        (220, (184, 72, 9), (205, 90, 10)),
        (242, (149, 53, 15), (184, 88, 18)),
        (250, (150, 57, 17), (200, 94, 19)),
        (270, (183, 60, 18), (231, 100, 23)),
        (300, (205, 50, 18), (263, 92, 23)),
        (335, (206, 59, 19), (268, 101, 25)),
        (358, (191, 56, 19), (262, 112, 25)),
    ],
    "climb": [
        (359, (-80, 133, 25), (390, 146, 26)),
        (387, (-70, 129, 30), (360, 131, 26)),
        (409, (-64, 136, 26), (294, 99, 37)),
        (429, (-80, 134, 25), (265, 96, 40)),
        (441, (114, 86, 19), (243, 116, 48)),
        (454, (107, 85, 23), (217, 129, 54)),
        (468, (44, 85, 27), (162, 137, 51)),
        (479, (5, 84, 24), (125, 128, 53)),
        (480, (184, 148, 27), (236, 140, 25)),
        (500, (150, 134, 35), (216, 129, 29)),
        (519, (145, 138, 35), (235, 130, 40)),
        (540, (185, 176, 46), (260, 178, 43)),
        (555, (134, 119, 31), (216, 174, 34)),
        (570, (168, 135, 31), (230, 185, 28)),
        (585, (163, 140, 23), (208, 182, 27)),
        (600, (173, 146, 21), (227, 184, 24)),
        (614, (217, 188, 28), (278, 194, 31)),
        (632, (301, 190, 124), (-74, 178, 72)),
    ],
    "summit": [
        (633, (154, 193, 153), (335, 210, 132)),
        (636, (104, 182, 134), (207, 202, 178)),
        (640, (90, 177, 103), (353, 190, 135)),
        (649, (53, 145, 49), (345, 154, 75)),
        (658, (51, 147, 56), (291, 151, 51)),
        (674, (51, 147, 54), (270, 150, 53)),
        (690, (74, 150, 53), (270, 149, 51)),
        (704, (88, 156, 48), (250, 156, 47)),
        (714, (78, 168, 40), (220, 170, 37)),
        (725, (86, 184, 32), (186, 184, 30)),
        (740, (95, 187, 24), (159, 189, 21)),
        (765, (111, 182, 14), (146, 181, 13)),
        (800, (120, 182, 11), (154, 181, 10)),
        (880, (141, 177, 7), (157, 177, 6)),
        (977, (144, 176, 6), (161, 177, 5)),
    ],
}


def place_family(c, birds, shot, stump=None):
    import bpy
    from mathutils import Vector

    tracks = CHICKS[shot]
    receivers = []
    left_shifts = {}
    for i, bird in enumerate(birds):
        receiver = c.floor(0, size=3.8 if i == 0 else 1.5, strength=0.30)
        # A single horizontal contact surface under each dog can receive a
        # cast shadow without colouring the vertical faces of the real cliffs.
        dark = next(
            n
            for n in receiver.data.materials[0].node_tree.nodes
            if n.type == "EMISSION"
        )
        dark.inputs[0].default_value = (0.009, 0.005, 0.003, 1)
        receivers.append(receiver)
        if i == 0:
            continue
        parent = bpy.data.objects.new(bird.name + " lane", None)
        c.scene.collection.objects.link(parent)
        for prop in c.props.values():
            if prop.obj.name.startswith(bird.name + " "):
                prop.obj.parent = parent
        height = 0.52 if i == 1 else 0.50
        keys = [(row[0], row[i]) for row in tracks]
        for f in range(c.first, c.last + 1):
            x, y, pixels = at_keys(keys, f, smooth=False)
            cam, zoom = c.camera.matrix(f)
            distance = zoom * height / max(1, pixels)
            ray = Vector(((x - 160) / zoom, (112 - y) / zoom, -1))
            wanted = cam.translation + cam.to_3x3() @ (ray * distance)
            origin = bird.body.point(f, (0, 0, 0))
            shift = wanted - origin
            if i == 1:
                left_shifts[f] = shift
                if stump is not None and f == 698:
                    position = stump.point(f, (0, 0, 0)) + shift
                    stump.key(633, pos=position)
            parent.location = shift
            parent.keyframe_insert("location", frame=f)
            feet = [p.point(f, (0, 0, 0)).z for p in bird.feet.values()]
            receiver.location = (wanted.x, wanted.y, min(feet) + shift.z - 0.002)
            receiver.keyframe_insert("location", frame=f)
    for f in range(c.first, c.last + 1):
        root = birds[0].body.point(f, (0, 0, 0))
        if shot == "climb":
            import ascent_rig

            floor = ascent_rig.height(root.x, root.y)
        else:
            floor = 5 if shot == "summit" else 0
        receivers[0].location = (root.x, root.y, floor - 0.002)
        receivers[0].keyframe_insert("location", frame=f)
    return left_shifts
