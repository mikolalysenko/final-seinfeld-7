"""Shot 1, the opening drift (f0-47): Newman's giant letter opener, where FF7 has the Masamune,
driven down through the pale shell of light: its brass guard and wrapped grip in the flare at the
top, the blade going into the glass. FF7's own camera (camera.bin) carries it: the opener lies on
the line `blade` fitted to the sword in the field's space, so it needs no tracking. FF7's sword is
smudged out of the mist above the shell (`mist:sword`); inside the glass the opener is drawn
half-solid over it, as the glass shows FF7's."""
import math
from pathlib import Path

from mathutils import Vector

import blade
from common import OPENER

CUT = {
    "shot": 1, "frames": [0, 47],
    "note": "Newman's letter opener through the shell of light, where FF7 has the Masamune",
    "plate": {"fn": "mist:sword", "front": "mist:scallop"},
    "fade_out": 4,
    "bloom": 0.3,          # one grade for the shot (T354)
}

UNIT = 1.0 / 57.0               # metres a field unit
COVER = 1.15                    # the blade's full width against FF7's band
INSIDE = 0.4                    # how solid the blade is inside the glass shell


def glass_fade(prop, y0, y1, inside):
    """The steel solid up to local y0 (along the blade), `inside` solid from y1 on."""
    for m in prop.obj.data.materials:
        if "steel" not in m.name:
            continue
        nt = m.node_tree
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        link = next(lk for lk in nt.links if lk.to_node == out and lk.to_socket.name == "Surface")
        shader = link.from_socket
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        ramp = nt.nodes.new("ShaderNodeMapRange")
        ramp.inputs["From Min"].default_value, ramp.inputs["From Max"].default_value = y0, y1
        ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = 1.0, inside
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(tc.outputs["Object"], sep.inputs[0])
        nt.links.new(sep.outputs["Y"], ramp.inputs["Value"])
        nt.links.new(ramp.outputs["Result"], mix.inputs[0])
        nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(shader, mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
        m.surface_render_method = "BLENDED"


def build(c):
    a, d, width, rim = blade.line(Path(c.job["out"]).parents[1] / "camera.bin")
    cams = c.movie_camera(0, 47, unit=UNIT, origin=tuple(a))      # the sword's upper end is the origin
    d = Vector(d)
    k = COVER * width * UNIT / 0.078                    # the opener's scale: its blade over the band
    guard = OPENER["grip"] + 0.013                      # the guard's middle, along the opener
    opener = c.prop("opener", **OPENER)
    pommel = -d * guard * k
    # turn its flat to the camera (as it stands at f20)
    q0 = d.to_track_quat("Y", "Z")
    x0, z0 = q0 @ Vector((1, 0, 0)), q0 @ Vector((0, 0, 1))
    v = cams[20][0] - Vector((0, 0, 0))
    v = v - d * v.dot(d)
    roll = math.degrees(math.atan2(v.dot(x0), v.dot(z0)))
    opener.key(0, pos=tuple(pommel), aim=tuple(pommel + d), roll=roll)
    opener.size(0, (k, k, k))
    glass_fade(opener, guard + rim * UNIT / k, guard + rim * UNIT / k + 0.04, INSIDE)
    steel = next(m for m in opener.obj.data.materials if "steel" in m.name)
    b = steel.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (0.55, 0.6, 0.68, 1.0)
    b.inputs["Metallic"].default_value = 0.9
    b.inputs["Roughness"].default_value = 0.32

    # light: the flare above and behind the camera, and the Lifestream's blue all round
    pos, fwd, up, _ = cams[20]
    right = fwd.cross(up)
    frm = (-fwd * 0.5 + up * 0.7 - right * 0.4).normalized()
    c.sun(az=math.degrees(math.atan2(frm.x, -frm.y)), el=math.degrees(math.asin(max(-1, min(1, frm.z)))),
          strength=4.0, color=(0.85, 0.92, 1.0), angle=10)
    c.ambient(0.3, (0.45, 0.6, 1.0))
    # a broad soft light up by the flare at the top of FF7's picture, for a long highlight on the steel
    c.lamp(tuple(pos + fwd * 6 + up * 9 - right * 4), energy=12000, color=(0.85, 0.92, 1.0), radius=6, kind="AREA",
           target=(0, 0, 0))
