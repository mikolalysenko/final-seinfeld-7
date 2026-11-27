"""HIWIND0's own props (tools/cine/stage.py: `c.prop(props.ladder)`). Metres; x across, y front to
back, z up."""
import bmesh
from mathutils import Matrix

RUNG = 0.3                      # between rungs


def ladder(stage, width=0.52, bottom=-5.0, top=3.23, radius=0.010):
    """The tower's service ladder: two rails and round rungs every RUNG metres (z = 0 is a rung),
    dark painted steel. Points: base (z = 0, between the rails)."""
    bm = bmesh.new()
    paint = stage.principled("ladder paint", (0.18, 0.12, 0.074), roughness=0.6, metallic=0.3)
    h = top - bottom
    for x in (-width / 2, width / 2):
        bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=radius * 1.3, radius2=radius * 1.3, depth=h,
                              matrix=Matrix.Translation((x, 0, bottom + h / 2)))
    k = int(bottom / RUNG)
    while k * RUNG <= top:
        bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=radius, radius2=radius, depth=width,
                              matrix=Matrix.Translation((0, 0, k * RUNG)) @ Matrix.Rotation(1.5708, 4, "Y"))
        k += 1
    o = stage.mesh_object("ladder", bm, [paint])
    return o, {"base": (0, 0, 0)}
