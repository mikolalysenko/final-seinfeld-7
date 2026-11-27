"""Shot 1 (f0-108): the Final Package hangs in the dusk sky where FF7's Meteor does, turning
slowly in its ring of fire, FF7's moon beside it. FF7's helicopter banks across in front of
it (f38-100) and flies off. The sky, the moon, the glow on the clouds and the helicopter are
FF7's frames; the parcel and its fire are rendered over FF7's Meteor and cover its rock."""
import final_package as fp

CUT = {
    "shot": 1, "frames": [0, 108],
    "note": "the Final Package where FF7's Meteor hangs, the helicopter crossing in front",
    "plate": {"fn": "mattes:plate", "front": "mattes:helicopter"},
    "bloom": 0.2,
}

# FF7's Meteor, measured (a circle fitted to its flame ring, 320 x 224): its centre and how
# much bigger it gets as the camera pushes in
CENTRE = {0: (116.0, 107.6), 108: (114.9, 107.3)}
GROW = {0: 1.0, 108: 1.08}
CORE = 40.0                      # the rock's radius in pixels at f0; FF7's flames reach 48
WIDE = 110.0                     # the parcel's long side in pixels


def build(c):
    sc = fp.Screen(c, 0)
    pk = c.prop(fp.package, name="package", glow=2.2)
    fl = c.prop(fp.fire, name="fire", inner=0.2, peak=0.62)
    for f in (0, 108):
        s = sc.units(WIDE * GROW[f]) / 1.78                       # 1.78: the box's width as it is turned here
        pk.key(f, pos=sc.pos(*CENTRE[f]), rot=(24, 6, -32) if f == 0 else (17, -5, -14), ease="linear")
        pk.size(f, (s, s, s), ease="linear")
        fp.facing(fl, f, sc.pos(*CENTRE[f], depth=6.0), sc.eye, sc.units(64.0 * GROW[f], depth=6.0), ease="linear")
    fp.flicker(c, pk, glow=2.2)
    c.sun(az=-45, el=40, strength=2.4, color=(1.0, 0.8, 0.62))    # its own fire on its face
    c.sun(az=150, el=-20, strength=2.2, color=(1.0, 0.35, 0.12))  # and from behind and below
    c.ambient(0.3, (1.0, 0.55, 0.4))
