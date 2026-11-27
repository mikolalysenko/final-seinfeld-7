"""Shot 2 (f30-36; its last frame, f37, which the extraction counts in shot 3, is s03_tail): a flash of Newman's bare shoulder and arm through the crystal."""

import crystal

CUT = {
    "shot": 2,
    "frames": [30, 36],
    "note": "a flash of Newman's shoulder through the crystal",
    "plate": {"fn": "stone:flash"},
}


def build(c):
    from mathutils import Vector
    from gang import frame_point

    man = crystal.newman(c)
    man.place(30, pos=(0, 0, 0), yaw=0)
    man.pose(30, "float")
    crystal.in_stone(man, 0.55, 0.95, tint=0.17)
    for f in range(30, 38):
        t = (f - 30) / 7
        shoulder = man.where(f, "upper_arm.L")
        frame_point(c, f, shoulder, 38 - 8 * t, 6, 0.48, (194 + 10 * t, -18 + 9 * t))
        cam, zoom = c.camera.matrix(f)
        depth = c.camera.project(f, shoulder)[2] * 0.94

        def handpoint(x, y):
            return cam @ Vector(
                ((x - 160) * depth / zoom, (112 - y) * depth / zoom, -depth)
            )

        man.reach(
            "hand.L", f, handpoint(64 + 6 * t, 205 + 12 * t), hint=(0.9, 0.8, -0.4)
        )
        man.aim("hand.L", f, handpoint(30 + 6 * t, 220 + 12 * t))
    crystal.light(c, key=1.22, fill=0.64)
    c.exposure(30, 0.85)
    import crystal_chamber

    crystal_chamber.skin(c)
