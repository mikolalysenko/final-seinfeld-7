"""Authored wooden Highwind observation deck and cold crater light."""

from geometry import mat, cube, tube


def build(c, photographed=False):
    wood = mat("weathered dark deck", (0.072, 0.034, 0.026), 0.72)
    wood2 = mat("warm deck boards", (0.095, 0.052, 0.039), 0.75)
    bronze = mat("aged railing brass", (0.15, 0.074, 0.043), 0.35, 0.65)
    steel = mat("dark structural steel", (0.035, 0.045, 0.053), 0.45, 0.65)
    canvas = mat("airship envelope underside", (0.12, 0.10, 0.075), 0.8)
    for i in range(-48, 81):
        cube(
            "deck plank",
            (-3.2 + i * 0.2, 0.46, -0.07),
            (0.198, 3.12, 0.14),
            wood if i % 3 else wood2,
            0.008,
        )
    for y in [-1.05, 1.9]:
        for z, r in [(0.96, 0.043), (0.49, 0.026), (0.12, 0.033)]:
            tube("continuous rail", [(-12.6, y, z), (12.6, y, z)], [r, r], bronze)
        for x in [0.1 + i * 0.9 for i in range(-14, 15)]:
            tube(
                "railing upright", [(x, y, 0.02), (x, y, 0.96)], [0.024, 0.024], bronze
            )
    if photographed:
        from crater_world import lights

        lights(c.scene)
        cube("rolled lip below the near handrail", (0, -1.05, 0.905),
             (25.2, 0.076, 0.063), bronze, 0.014)
        return
    for x in [-3.55, 3.55]:
        tube("canopy support", [(x, 1.7, 0), (x, 1.7, 3.25)], [0.09, 0.09], steel)
        tube("canopy brace", [(x, 1.7, 2.2), (x * 0.7, 1.7, 3.2)], [0.05, 0.05], steel)
    cube("envelope underside", (0, 0.7, 3.6), (12, 5, 0.7), canvas, 0.3)
    for x in [-3, -1.5, 0, 1.5, 3]:
        tube("envelope rib", [(x, -1.8, 3.28), (x, 2.7, 3.28)], [0.04, 0.04], steel)
    import crater_world

    crater_world.build(c)
    c.plate(c.first, 0)
    c.flash(c.first, 0)
    c.each_frame(lambda f: setattr(c.scene.render, "film_transparent", False))
