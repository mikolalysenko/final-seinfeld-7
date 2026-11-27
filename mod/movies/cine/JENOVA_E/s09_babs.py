"""Shot 9, from where FF7's creature shows (f512-641): Babs, the Mother Dough, floats in FF7's
tank where Jenova floats, her head up inside FF7's helmet like a customer under a salon dryer:
closed eyes and blue eyeshadow under its rim, lipstick, her blonde bob, pearls, a pink shawl, a
dish towel, a body of risen dough and its tentacles. The camera is FF7's, measured (tank.py):
it pushes in and climbs to her face and the plaque, which reads BABS. The tank, the helmet, its
cables, the haze and the creature's wings and tentacles around her are FF7's picture; the
shot's first 22 frames (f490-511, the chamber, the tank still murky) are FF7's."""
import math

import props
import tank

CUT = {
    "shot": 9, "frames": [512, 641],
    "note": "Babs in FF7's tank; up to her face under the helmet and the plaque: BABS",
    # FF7's picture, with the lettering of its plaque smudged out of the plaque's own metal (the box rides
    # the camera's move: tank.pixel of (106, 21)-(214, 67) every six frames), so no JENOVA ghosts through ours
    "plate": {"ff7": True, "feather": 1.5,
              "erase": [[512, 151, 69, 168, 76], [518, 151, 67, 169, 75], [524, 149, 65, 170, 73], [530, 148, 61, 171, 71],
                        [536, 146, 56, 173, 68], [542, 144, 51, 175, 65], [548, 141, 46, 178, 62], [554, 138, 41, 181, 59],
                        [560, 135, 37, 184, 58], [566, 131, 35, 188, 60], [572, 126, 33, 193, 61], [578, 120, 29, 200, 63],
                        [584, 112, 25, 208, 65], [590, 106, 21, 214, 67], [596, 104, 20, 216, 67], [597, 104, 20, 216, 67]]},
}

PX_M = 400.0                 # pixels to the metre in the reference frame (f590)
EYES = (160.0, 166.0)        # where the point between her eyes is in it
RIM = 150.0                  # the lower edge of the helmet's visor there: above it FF7's helmet is in front of her
PLAQUE = (160.0, 44.0)       # the middle of FF7's plaque there
FAR = 40.0                   # the camera stands this far off, on a long lens: FF7's move is a zoom and a shift


def world(p, y=0.0):
    """The reference frame's pixel `p` as a point of the stage (on the plane y)."""
    return ((p[0] - EYES[0]) / PX_M, y, (EYES[1] - p[1]) / PX_M)


def build(c):
    frames = range(512, 642)
    bob = lambda f: 0.011 * math.sin((f - 512) * 2 * math.pi / 86.0) + 0.003 * math.sin((f - 512) * 2 * math.pi / 47.0 + 0.8)
    babs = c.prop(props.babs, name="babs")
    for f in frames:
        t = (f - 512) * 2 * math.pi
        babs.key(f, pos=(0.003 * math.sin(t / 130.0), 0.0, bob(f)),
                 rot=(1.4 * math.sin(t / 110.0), 1.8 * math.cos(t / 94.0), 1.2 * math.sin(t / 145.0)), ease="linear")
    hip = babs.points["hip"]
    for i, (out, length, lean, curl, thick) in enumerate([
            (-150, 0.50, 34, 130, 0.045), (-100, 0.58, 30, 150, 0.050), (-52, 0.62, 26, 160, 0.052), (-12, 0.66, 16, 120, 0.055),
            (30, 0.60, 22, 150, 0.052), (75, 0.64, 30, 165, 0.050), (118, 0.56, 32, 140, 0.048), (165, 0.50, 34, 130, 0.045)]):
        t = c.prop(props.tentacle, name=f"tentacle{i}", out=out, length=length, lean=lean, curl=curl, thick=thick, seed=i)
        a = math.radians(out)
        root = (hip[0] + 0.13 * math.sin(a), hip[1] - 0.11 * math.cos(a), hip[2] - 0.12)
        for f in frames:
            ph = (f - 512) * 2 * math.pi
            sway = 7.5 * math.sin(ph / 68.0 + i * 1.45) + 2.5 * math.cos(ph / 41.0 + i * 2.1)
            twist = 4.0 * math.sin(ph / 83.0 + i * 1.1)
            t.key(f, pos=(root[0], root[1], root[2] + bob(f)),
                  rot=(sway * math.cos(a), sway * math.sin(a) * 0.65, twist), ease="linear")

    card = c.prop(props.plaque, name="plaque")
    card.key(512, pos=world(PLAQUE, y=-0.6))
    hood = c.prop(props.holdout, name="helmet holdout")
    hood.key(512, pos=world((160.0, RIM), y=-0.35))

    # FF7's camera: a zoom and a shift of the reference framing, frame by frame
    for f in frames:
        s, _tx, _ty = tank.at(f)
        u, v = tank.pixel(f, EYES)
        ppm = PX_M * s
        x, z = -(u - 160.0) / ppm, (v - 112.0) / ppm
        c.camera.key(f, pos=(x, -FAR, z), target=(x, 0.0, z), zoom=ppm * FAR, ease="linear")

    # the tank's light: the lamp over the helmet, the water's blue from every side
    c.sun(az=-10, el=62, strength=2.2, color=(0.84, 0.92, 1.0), angle=20)
    c.sun(az=20, el=8, strength=0.7, color=(0.66, 0.82, 1.0), angle=40)
    c.ambient(0.34, (0.5, 0.66, 1.0))
    # she comes up out of the murk as FF7's creature does, and goes out with FF7's fade
    # (never quite solid: a little of FF7's haze and glass comes through her, so she is in the tank)
    c.opacity(512, 0.0)
    c.opacity(520, 0.2)
    c.opacity(534, 0.88)
    for f, gain in ((608, 1.0), (612, 0.94), (616, 0.80), (620, 0.66), (624, 0.52), (628, 0.38), (632, 0.25), (636, 0.11), (640, 0.0)):
        c.exposure(f, gain, ease="linear")
