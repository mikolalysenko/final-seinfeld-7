"""Air Bud (and Seto / the 500-year descendants & pups): sculptural golden retriever rig.

Built by procedural lofted bmesh + smooth Subdivision Surface + continuous anatomical
golden-retriever fur shader (no hard polygon color seams), with articulated head, lower
jaw + tongue, broad velvety floppy ears, feathered plumed tail, and four limbs.

Follows the shared cine stage convention: metres, z up, nose faces -y at yaw 0, dog's
left is +x, paws stand on z = 0.

    dog = air_bud.Dog(c, height=0.72)
    dog.key(f, pos=(x, y, 0), yaw=0, head=(pitch, roll, yaw), jaw_open=16, wag=0.5, wag_phase=t)

`height` scales the crown of the head (at rest, H0 = 0.72 m).
Set `collar=False` for Seto's stone statue and the 500-years-later wild descendants, and
`pup=True` for fluffier, creamier, bigger-headed golden retriever puppies.
"""

import math

H0 = 0.72  # canonical standing height to top of crown (m)

# Joint origins in canonical H0 space (x left, -y forward, z up, paws at z = 0)
NECK = (0.0, -0.245, 0.485)
TAIL = (0.0, 0.305, 0.470)
SHOULDER = (0.092, -0.195, 0.415)
HIP = (0.095, 0.215, 0.425)
PIVOT_Z = 0.38

# Head-local joint offsets (relative to NECK, in H0 space)
EAR_ROOT = (0.078, -0.072, 0.168)
JAW_ROOT = (0.0, -0.105, 0.068)


def _golden_coat_mat(
    stage,
    name,
    base_col,
    saddle_col,
    cream_col,
    *,
    z_lo=0.22,
    z_hi=0.54,
    roughness=0.80,
    scale=48.0,
    bump_strength=0.14,
    s=1.0,
):
    """Continuous anatomical fur shader: blends warm golden-honey coat into richer amber on
    upper surfaces and soft cream-gold on chest/belly/undersides with velvety fur sheen."""
    m = stage.principled(name, base_col, roughness=roughness)
    nt = m.node_tree
    bs = nt.nodes.get("Principled BSDF")
    if bs is None:
        return m
    if "Sheen Weight" in bs.inputs:
        bs.inputs["Sheen Weight"].default_value = 0.48
    if "Sheen Roughness" in bs.inputs:
        bs.inputs["Sheen Roughness"].default_value = 0.62

    tex = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")

    # Fine anisotropic fur grain in Object space
    stretch = nt.nodes.new("ShaderNodeVectorMath")
    stretch.operation = "MULTIPLY"
    stretch.inputs[1].default_value = (1.8 / max(s, 0.1), 0.55 / max(s, 0.1), 1.5 / max(s, 0.1))
    nt.links.new(tex.outputs["Object"], stretch.inputs[0])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(stretch.outputs[0], noise.inputs["Vector"])

    # Soft macro coat variation
    macro = nt.nodes.new("ShaderNodeTexNoise")
    macro.inputs["Scale"].default_value = 7.0 / max(s, 0.1)
    macro.inputs["Detail"].default_value = 3.0
    nt.links.new(tex.outputs["Object"], macro.inputs["Vector"])

    # Vertical gradient in Object Z for smooth saddle/belly shading (zero hard polygon seams!)
    sep_obj = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex.outputs["Object"], sep_obj.inputs["Vector"])

    # Use normal Z too so top of snout/back is richer golden-amber & underside is softer cream
    sep_nrm = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_nrm.inputs["Vector"])

    # Belly/chest cream mask (low Z or downward normal)
    z_norm = nt.nodes.new("ShaderNodeMapRange")
    z_norm.interpolation_type = "SMOOTHSTEP"
    z_norm.inputs["From Min"].default_value = z_lo * s
    z_norm.inputs["From Max"].default_value = z_hi * s
    nt.links.new(sep_obj.outputs["Z"], z_norm.inputs["Value"])

    # Mix cream_col (low) -> base_col (mid)
    mix_low = nt.nodes.new("ShaderNodeMix")
    mix_low.data_type = "RGBA"
    mix_low.inputs["A"].default_value = (*cream_col, 1.0)
    mix_low.inputs["B"].default_value = (*base_col, 1.0)
    nt.links.new(z_norm.outputs["Result"], mix_low.inputs["Factor"])

    # Top saddle/crown warmth from upward normal + macro noise
    top_map = nt.nodes.new("ShaderNodeMapRange")
    top_map.interpolation_type = "SMOOTHSTEP"
    top_map.inputs["From Min"].default_value = 0.25
    top_map.inputs["From Max"].default_value = 0.92
    nt.links.new(sep_nrm.outputs["Z"], top_map.inputs["Value"])

    saddle_fac = nt.nodes.new("ShaderNodeMath")
    saddle_fac.operation = "MULTIPLY"
    saddle_fac.inputs[1].default_value = 0.65
    nt.links.new(top_map.outputs["Result"], saddle_fac.inputs[0])

    mix_top = nt.nodes.new("ShaderNodeMix")
    mix_top.data_type = "RGBA"
    mix_top.inputs["B"].default_value = (*saddle_col, 1.0)
    nt.links.new(saddle_fac.outputs["Value"], mix_top.inputs["Factor"])
    nt.links.new(mix_low.outputs["Result"], mix_top.inputs["A"])

    # Subtle fur strand luminance modulation (0.86 .. 1.10)
    fur_amp = nt.nodes.new("ShaderNodeMapRange")
    fur_amp.inputs["From Min"].default_value = 0.25
    fur_amp.inputs["From Max"].default_value = 0.78
    fur_amp.inputs["To Min"].default_value = 0.86
    fur_amp.inputs["To Max"].default_value = 1.08
    nt.links.new(noise.outputs["Fac"], fur_amp.inputs["Value"])

    mod_col = nt.nodes.new("ShaderNodeMix")
    mod_col.data_type = "RGBA"
    mod_col.blend_type = "MULTIPLY"
    mod_col.inputs["Factor"].default_value = 1.0
    nt.links.new(mix_top.outputs["Result"], mod_col.inputs["A"])
    nt.links.new(fur_amp.outputs["Result"], mod_col.inputs["B"])
    nt.links.new(mod_col.outputs["Result"], bs.inputs["Base Color"])

    # Subtle fur bump
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.005 * max(s, 0.3)
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bs.inputs["Normal"])
    return m


def _mats(stage, pup=False, s=1.0):
    P = stage.principled
    if pup:
        # Warm sunlit golden-cream puppy coat (rich honey-cream with soft amber ears)
        coat = _golden_coat_mat(
            stage, "air bud pup coat",
            base_col=(0.78, 0.48, 0.125),
            saddle_col=(0.60, 0.31, 0.064),
            cream_col=(0.92, 0.68, 0.28),
            z_lo=0.22, z_hi=0.52, roughness=0.84, scale=54.0, bump_strength=0.16, s=s,
        )
        head_coat = _golden_coat_mat(
            stage, "air bud pup head",
            base_col=(0.80, 0.50, 0.140),
            saddle_col=(0.62, 0.33, 0.072),
            cream_col=(0.92, 0.69, 0.29),
            z_lo=0.04, z_hi=0.20, roughness=0.82, scale=58.0, bump_strength=0.13, s=s,
        )
        ear_coat = _golden_coat_mat(
            stage, "air bud pup ear",
            base_col=(0.56, 0.27, 0.052),
            saddle_col=(0.42, 0.18, 0.028),
            cream_col=(0.72, 0.40, 0.100),
            z_lo=-0.16, z_hi=0.0, roughness=0.82, scale=50.0, bump_strength=0.16, s=s,
        )
        feather = _golden_coat_mat(
            stage, "air bud pup cream",
            base_col=(0.89, 0.64, 0.25),
            saddle_col=(0.76, 0.48, 0.14),
            cream_col=(0.95, 0.75, 0.37),
            z_lo=-0.20, z_hi=0.45, roughness=0.86, scale=58.0, bump_strength=0.16, s=s,
        )
    else:
        # Canonical rich Air Bud golden retriever coat (warm honey-gold, glows golden even in bright scenes!)
        coat = _golden_coat_mat(
            stage, "air bud coat",
            base_col=(0.68, 0.35, 0.068),
            saddle_col=(0.48, 0.20, 0.030),
            cream_col=(0.86, 0.57, 0.19),
            z_lo=0.24, z_hi=0.54, roughness=0.78, scale=44.0, bump_strength=0.14, s=s,
        )
        head_coat = _golden_coat_mat(
            stage, "air bud head coat",
            base_col=(0.70, 0.37, 0.076),
            saddle_col=(0.50, 0.22, 0.034),
            cream_col=(0.86, 0.57, 0.20),
            z_lo=0.04, z_hi=0.21, roughness=0.76, scale=52.0, bump_strength=0.11, s=s,
        )
        ear_coat = _golden_coat_mat(
            stage, "air bud ear",
            base_col=(0.47, 0.19, 0.028),
            saddle_col=(0.33, 0.12, 0.015),
            cream_col=(0.62, 0.29, 0.056),
            z_lo=-0.17, z_hi=0.0, roughness=0.76, scale=42.0, bump_strength=0.15, s=s,
        )
        feather = _golden_coat_mat(
            stage, "air bud feather",
            base_col=(0.84, 0.55, 0.18),
            saddle_col=(0.69, 0.39, 0.095),
            cream_col=(0.92, 0.68, 0.29),
            z_lo=-0.30, z_hi=0.48, roughness=0.82, scale=48.0, bump_strength=0.15, s=s,
        )

    nose = P("air bud nose", (0.014, 0.011, 0.010), roughness=0.20)
    bs_nose = nose.node_tree.nodes.get("Principled BSDF")
    if bs_nose and "Coat Weight" in bs_nose.inputs:
        bs_nose.inputs["Coat Weight"].default_value = 0.45

    return {
        "coat": coat,
        "head_coat": head_coat,
        "ear": ear_coat,
        "feather": feather,
        "nose": nose,
        "lip": P("air bud lip", (0.018, 0.012, 0.010), roughness=0.42),
        "mouth": P("air bud mouth", (0.12, 0.022, 0.022), roughness=0.52),
        "tongue": P("air bud tongue", (0.62, 0.16, 0.18), roughness=0.32),
        "eye": P("air bud iris", (0.072, 0.028, 0.008), roughness=0.06),
        "pupil": P("air bud pupil", (0.003, 0.003, 0.003), roughness=0.03),
        "glint": P("air bud glint", (1.0, 0.98, 0.94), roughness=0.05, emission=(1.0, 0.98, 0.94), strength=0.95),
        "collar": P("air bud collar", (0.54, 0.018, 0.015), roughness=0.42),
        "tag": P("air bud tag", (0.86, 0.62, 0.14), roughness=0.20, metallic=0.90),
        "pad": P("air bud pad", (0.025, 0.018, 0.015), roughness=0.72),
    }


class _Sculpt:
    """Procedural bmesh builder for smooth lofted organic forms."""

    def __init__(self, stage, names, s, pup=False):
        import bmesh
        self.bm, self.stage, self.s = bmesh.new(), stage, s
        allm = _mats(stage, pup=pup, s=s)
        self.names = list(names)
        self.mats = [allm[n] for n in self.names]

    def _m(self, name):
        return self.names.index(name)

    def blob(self, centre, radii, mat, rot=(0, 0, 0), segs=(20, 14)):
        import bmesh
        from mathutils import Euler, Vector
        s = self.s
        r = bmesh.ops.create_uvsphere(self.bm, u_segments=segs[0], v_segments=segs[1], radius=1.0)
        R = Euler(tuple(math.radians(a) for a in rot), "XYZ").to_matrix()
        for v in r["verts"]:
            p = Vector((v.co.x * radii[0], v.co.y * radii[1], v.co.z * radii[2]))
            v.co = (R @ p + Vector(centre)) * s
        mi = self._m(mat)
        for f in {f for v in r["verts"] for f in v.link_faces}:
            f.material_index, f.smooth = mi, True

    def loft(self, stations, mat, segs=18, cap_start=True, cap_end=True, axis="Y", mat_fn=None):
        """Loft a smooth closed shell through a sequence of elliptical/superellipse cross-sections."""
        from mathutils import Vector
        s = self.s
        rings = []
        for st in stations:
            c = Vector(st[0])
            ra, rb = st[1], st[2]
            p = st[3] if len(st) > 3 else 1.0
            ring = []
            for k in range(segs):
                a = math.tau * k / segs
                ca, sa = math.cos(a), math.sin(a)
                u = math.copysign(abs(ca) ** p, ca) * ra
                v = math.copysign(abs(sa) ** p, sa) * rb
                if axis == "Y":
                    pt = Vector((c.x + u, c.y, c.z + v))
                elif axis == "Z":
                    pt = Vector((c.x + u, c.y + v, c.z))
                else:
                    pt = Vector((c.x, c.y + u, c.z + v))
                ring.append(self.bm.verts.new(pt * s))
            rings.append(ring)
        default_mi = self._m(mat)
        for i, (ra, rb) in enumerate(zip(rings, rings[1:])):
            for k in range(segs):
                kn = (k + 1) % segs
                f = self.bm.faces.new((ra[k], ra[kn], rb[kn], rb[k]))
                a_mid = math.tau * (k + 0.5) / segs
                f.material_index = self._m(mat_fn(i, a_mid)) if mat_fn else default_mi
                f.smooth = True
        if cap_start:
            v0 = self.bm.verts.new(Vector(stations[0][0]) * s)
            mi0 = self._m(mat_fn(0, 0.0)) if mat_fn else default_mi
            for k in range(segs):
                kn = (k + 1) % segs
                f = self.bm.faces.new((v0, rings[0][kn], rings[0][k]))
                f.material_index, f.smooth = mi0, True
        if cap_end:
            ve = self.bm.verts.new(Vector(stations[-1][0]) * s)
            mie = self._m(mat_fn(len(rings) - 2, 0.0)) if mat_fn else default_mi
            for k in range(segs):
                kn = (k + 1) % segs
                f = self.bm.faces.new((ve, rings[-1][k], rings[-1][kn]))
                f.material_index, f.smooth = mie, True

    def tube(self, pts, radii, mat, segs=14, cap=True, mat_fn=None):
        """Smooth variable-radius tube along a 3D spine with parallel-transported frames."""
        from mathutils import Vector
        s = self.s
        n = len(pts)
        rings = []
        prev_t = None
        a_vec = None
        for i, (p, r) in enumerate(zip(pts, radii)):
            p = Vector(p)
            t = (Vector(pts[min(i + 1, n - 1)]) - Vector(pts[max(i - 1, 0)])).normalized()
            if a_vec is None:
                ref = Vector((1, 0, 0)) if abs(t.x) < 0.85 else Vector((0, 0, 1))
                a_vec = (ref - t * ref.dot(t)).normalized()
            else:
                rot_q = prev_t.rotation_difference(t)
                a_vec = (rot_q @ a_vec).normalized()
            b_vec = t.cross(a_vec).normalized()
            prev_t = t
            rx, ry = (r, r) if isinstance(r, (int, float)) else r
            rings.append([
                self.bm.verts.new((p + a_vec * (math.cos(math.tau * k / segs) * rx) + b_vec * (math.sin(math.tau * k / segs) * ry)) * s)
                for k in range(segs)
            ])
        default_mi = self._m(mat)
        for i, (ra, rb) in enumerate(zip(rings, rings[1:])):
            for k in range(segs):
                kn = (k + 1) % segs
                f = self.bm.faces.new((ra[k], ra[kn], rb[kn], rb[k]))
                f.material_index = self._m(mat_fn(i, math.tau * (k + 0.5) / segs)) if mat_fn else default_mi
                f.smooth = True
        if cap:
            for idx, (ring, flip) in enumerate(((rings[0], True), (rings[-1], False))):
                cp = self.bm.verts.new(Vector(pts[0 if idx == 0 else -1]) * s)
                for k in range(segs):
                    kn = (k + 1) % segs
                    tri = (cp, ring[kn], ring[k]) if flip else (cp, ring[k], ring[kn])
                    f = self.bm.faces.new(tri)
                    f.material_index, f.smooth = default_mi, True

    def flap(self, pts, widths, thicks, flat_side, mat):
        """Smooth rounded volumetric flap (ears, tongue, tail plume)."""
        from mathutils import Vector
        s = self.s
        n = len(pts)
        side_ref = Vector(flat_side).normalized()
        rows = []
        for i, (p, w, th) in enumerate(zip(pts, widths, thicks)):
            p = Vector(p)
            t = (Vector(pts[min(i + 1, n - 1)]) - Vector(pts[max(i - 1, 0)])).normalized()
            side = side_ref - t * side_ref.dot(t)
            if side.length < 1e-4:
                side = t.orthogonal()
            side.normalize()
            nrm = t.cross(side).normalized()
            # 6-point rounded oval cross-section (not diamond!) for soft organic thickness
            profile = ((-1.0, 0.0), (-0.55, 0.85), (0.55, 0.85), (1.0, 0.0), (0.55, -0.85), (-0.55, -0.85))
            rows.append([
                self.bm.verts.new((p + side * (w * 0.5 * u) + nrm * (th * 0.5 * h)) * s)
                for u, h in profile
            ])
        mi = self._m(mat)
        for ra, rb in zip(rows, rows[1:]):
            for k in range(6):
                kn = (k + 1) % 6
                f = self.bm.faces.new((ra[k], ra[kn], rb[kn], rb[k]))
                f.material_index, f.smooth = mi, True
        for idx, (row, flip) in enumerate(((rows[0], True), (rows[-1], False))):
            cp = self.bm.verts.new(Vector(pts[0 if idx == 0 else -1]) * s)
            for k in range(6):
                kn = (k + 1) % 6
                tri = (cp, row[kn], row[k]) if flip else (cp, row[k], row[kn])
                f = self.bm.faces.new(tri)
                f.material_index, f.smooth = mi, True

    def done(self, name, subsurf=1):
        ob = self.stage.mesh_object(name, self.bm, self.mats, smooth=True)
        if subsurf > 0:
            mod = ob.modifiers.new("Smooth", "SUBSURF")
            mod.levels = subsurf
            mod.render_levels = subsurf
        return ob


def body(stage, s=1.0, pup=False, collar=True):
    """Deep-chested golden retriever torso with smooth pillowy chest ruff, neck transition, and flat red collar."""
    m = _Sculpt(stage, ["coat", "feather", "collar", "tag"], s, pup=pup)

    # Continuous anatomical torso loft along Y (front brisket -y -> deep ribcage -> waist -> rump +y)
    if pup:
        stations = [
            ((0.0, -0.315, 0.400), 0.032, 0.042, 0.94),
            ((0.0, -0.260, 0.398), 0.114, 0.128, 0.88),   # fluffy broad puppy chest
            ((0.0, -0.165, 0.402), 0.142, 0.138, 0.86),
            ((0.0, -0.025, 0.402), 0.136, 0.128, 0.88),
            ((0.0,  0.115, 0.412), 0.130, 0.124, 0.88),
            ((0.0,  0.230, 0.418), 0.122, 0.116, 0.90),
            ((0.0,  0.300, 0.422), 0.068, 0.068, 0.94),
            ((0.0,  0.328, 0.428), 0.022, 0.022, 1.00),
        ]
    else:
        stations = [
            ((0.0, -0.335, 0.405), 0.034, 0.044, 0.94),   # full furry brisket tip
            ((0.0, -0.275, 0.412), 0.126, 0.142, 0.86),   # lush deep golden chest ruff
            ((0.0, -0.175, 0.424), 0.146, 0.152, 0.84),   # deep ribcage / withers
            ((0.0, -0.035, 0.432), 0.132, 0.132, 0.86),   # mid barrel
            ((0.0,  0.095, 0.450), 0.116, 0.108, 0.88),   # athletic waist tuck
            ((0.0,  0.215, 0.448), 0.128, 0.120, 0.88),   # muscular pelvis / haunches
            ((0.0,  0.295, 0.452), 0.076, 0.078, 0.92),   # rump
            ((0.0,  0.328, 0.458), 0.024, 0.024, 1.00),
        ]
    m.loft(stations, "coat", segs=20, axis="Y")

    # Strong arched retriever neck flowing seamlessly up from withers/chest toward NECK joint
    neck_pts = [
        (0.0, -0.168, 0.450),
        (0.0, -0.215, 0.482),
        (0.0, -0.252, 0.512),
        (0.0, -0.278, 0.538),
    ]
    neck_r = [(0.116, 0.118), (0.100, 0.104), (0.086, 0.090), (0.072, 0.076)]
    m.tube(neck_pts, neck_r, "coat", segs=16)

    # Smooth anatomical shoulder blades and thighs blended cleanly inside the torso (no hard balls!)
    for sx in (-1.0, 1.0):
        m.blob((sx * 0.082, -0.188, 0.420), (0.064, 0.092, 0.098), "coat", rot=(14, 0, sx * -10), segs=(16, 12))
        m.blob((sx * 0.084,  0.205, 0.418), (0.068, 0.102, 0.100), "coat", rot=(-16, 0, sx * 10), segs=(16, 12))

    # Sleek flat red leather collar + brass ID tag (Air Bud!)
    if collar:
        from mathutils import Euler, Vector
        c_center = (0.0, -0.246, 0.502)
        segs = 24
        R_rot = Euler((math.radians(-42), 0.0, 0.0), "XYZ").to_matrix()
        rx, ry = 0.094, 0.100
        # Flat wide leather strap profile (width 0.036, thin 0.008) so it hugs neck instead of looking puffy
        profile = ((-0.004, -0.018), (0.006, -0.017), (0.008, 0.0), (0.006, 0.017), (-0.004, 0.018), (-0.006, 0.0))
        c_rings = []
        for k in range(segs):
            a = math.tau * k / segs
            ca, sa = math.cos(a), math.sin(a)
            base = Vector((rx * ca, ry * sa, 0.0))
            out = Vector((ca, sa, 0.0)).normalized()
            up = Vector((0.0, 0.0, 1.0))
            c_rings.append([
                m.bm.verts.new((R_rot @ (base + out * ro + up * ru) + Vector(c_center)) * s)
                for ro, ru in profile
            ])
        ci = m._m("collar")
        for k in range(segs):
            kn = (k + 1) % segs
            for j in range(len(profile)):
                jn = (j + 1) % len(profile)
                f = m.bm.faces.new((c_rings[k][j], c_rings[kn][j], c_rings[kn][jn], c_rings[k][jn]))
                f.material_index, f.smooth = ci, True
        # Flat gold disc tag hanging cleanly at the throat
        m.blob((0.0, -0.342, 0.434), (0.020, 0.005, 0.021), "tag", rot=(-16, 0, 0), segs=(16, 10))
        m.blob((0.0, -0.336, 0.453), (0.004, 0.004, 0.008), "tag", segs=(10, 6))

    return m.done("air bud body", subsurf=1), {
        "chest": (0.0, -0.33 * s, 0.40 * s),
        "back": (0.0, 0.05 * s, 0.56 * s),
        "withers": (0.0, -0.17 * s, 0.57 * s),
    }


def head(stage, s=1.0, pup=False):
    """Warm, authentic golden retriever head: broad cranium, defined stop, friendly square muzzle,
    wet black nose, soulful dark-brown eyes — continuous fur shader with zero lumpy seams."""
    m = _Sculpt(stage, ["head_coat", "feather", "nose", "lip", "mouth", "eye", "pupil", "glint"], s, pup=pup)

    sc = 1.18 if pup else 1.0
    ml = 0.72 if pup else 1.0

    # 1. Neck sleeve blending smoothly into occiput
    m.tube(
        [(0.0, 0.025, -0.012), (0.0, -0.022, 0.044), (0.0, -0.068, 0.095)],
        [(0.074 * sc, 0.078 * sc), (0.070 * sc, 0.074 * sc), (0.068 * sc, 0.070 * sc)],
        "head_coat",
        segs=16,
    )

    # 2. Continuous sculpted retriever cranium -> forehead stop -> broad square muzzle (lofted along -Y)
    head_stations = [
        ((0.0,  0.008 * sc, 0.130 * sc), 0.028 * sc, 0.028 * sc, 0.96),
        ((0.0, -0.032 * sc, 0.134 * sc), 0.080 * sc, 0.078 * sc, 0.90),
        ((0.0, -0.086 * sc, 0.138 * sc), 0.098 * sc, 0.090 * sc, 0.86),   # broad friendly golden dome & cheeks
        ((0.0, -0.138 * sc, 0.130 * sc), 0.088 * sc, 0.078 * sc, 0.84),   # eyes & forehead stop
        ((0.0, (-0.138 - 0.036 * ml) * sc, 0.106 * sc), 0.064 * sc, 0.052 * sc, 0.78),  # stop transition
        ((0.0, (-0.138 - 0.088 * ml) * sc, 0.100 * sc), 0.055 * sc, 0.044 * sc, 0.76),  # broad muzzle bridge
        ((0.0, (-0.138 - 0.132 * ml) * sc, 0.098 * sc), 0.044 * sc, 0.036 * sc, 0.78),  # rounded snout end
        ((0.0, (-0.138 - 0.152 * ml) * sc, 0.100 * sc), 0.020 * sc, 0.018 * sc, 0.92),  # nose seat
    ]

    def head_mat(ring_idx, angle):
        sa = math.sin(angle)
        if ring_idx >= 5 and sa < -0.82:
            return "lip"
        if ring_idx == 4 and sa < -0.78:
            return "mouth"
        return "head_coat"

    m.loft(head_stations, "head_coat", segs=20, axis="Y", mat_fn=head_mat)

    # 3. Subtle integrated cheek fullness & smooth brow contour (blended cleanly, never sticking out!)
    for sx in (-1.0, 1.0):
        m.blob((sx * 0.060 * sc, -0.092 * sc, 0.102 * sc), (0.040 * sc, 0.056 * sc, 0.044 * sc), "head_coat", rot=(6, 0, sx * 12), segs=(14, 10))
        m.blob((sx * 0.040 * sc, -0.136 * sc, 0.165 * sc), (0.026 * sc, 0.028 * sc, 0.011 * sc), "head_coat", rot=(-10, sx * 10, sx * -8), segs=(12, 8))

    # 4. Sculpted wet black dog nose pad (classic broad retriever leather nose)
    nose_y = (-0.138 - 0.155 * ml) * sc
    nose_z = 0.110 * sc
    m.blob((0.0, nose_y, nose_z), (0.028 * sc, 0.020 * sc, 0.020 * sc), "nose", rot=(10, 0, 0), segs=(16, 12))
    for sx in (-1.0, 1.0):
        m.blob((sx * 0.013 * sc, nose_y - 0.005 * sc, nose_z + 0.003 * sc), (0.014 * sc, 0.013 * sc, 0.013 * sc), "nose", segs=(12, 8))

    # 5. Soulful warm dark-brown golden retriever eyes (set forward-facing into the stop!)
    for sx in (-1.0, 1.0):
        ex, ey, ez = sx * 0.048 * sc, -0.147 * sc, 0.145 * sc
        # Dark almond lid rim framing the eye cleanly
        m.blob((ex, ey + 0.002 * sc, ez), (0.025 * sc, 0.019 * sc, 0.024 * sc), "lip", rot=(0, 0, sx * -24), segs=(16, 12))
        # Warm dark chestnut iris
        m.blob((ex + sx * 0.003 * sc, ey - 0.007 * sc, ez), (0.021 * sc, 0.018 * sc, 0.021 * sc), "eye", segs=(16, 12))
        # Deep pupil
        m.blob((ex + sx * 0.005 * sc, ey - 0.015 * sc, ez), (0.0125 * sc, 0.011 * sc, 0.0125 * sc), "pupil", segs=(12, 8))
        # Crisp gentle catchlight tucked inside upper-outer iris
        m.blob((ex + sx * 0.008 * sc, ey - 0.021 * sc, ez + 0.006 * sc), (0.0052 * sc, 0.0035 * sc, 0.0052 * sc), "glint", segs=(8, 6))

    mouth_y = (-0.138 - 0.115 * ml) * sc
    return m.done("air bud head", subsurf=1), {
        "nose": (0.0, (nose_y - 0.020 * sc) * s, nose_z * s),
        "beak": (0.0, (nose_y - 0.020 * sc) * s, nose_z * s),
        "eyes": (0.0, -0.152 * sc * s, 0.146 * sc * s),
        "mouth": (0.0, mouth_y * s, 0.068 * sc * s),
        "crown": (0.0, -0.086 * sc * s, 0.228 * sc * s),
    }


def jaw(stage, s=1.0, pup=False, tongue=True):
    """Articulated lower jaw + optional warm pink tongue pivoted at JAW_ROOT in head space.
    Positive X rotation opens the mouth DOWNWARD cleanly!"""
    m = _Sculpt(stage, ["head_coat", "lip", "mouth", "tongue"], s, pup=pup)
    sc = 1.18 if pup else 1.0
    ml = 0.72 if pup else 1.0

    # Lower jaw extends along -Y from JAW_ROOT (0,0,0)
    stations = [
        ((0.0,  0.008 * sc,  0.000), 0.044 * sc, 0.022 * sc, 0.88),
        ((0.0, -0.052 * ml * sc, -0.005 * sc), 0.042 * sc, 0.019 * sc, 0.82),
        ((0.0, -0.108 * ml * sc, -0.008 * sc), 0.035 * sc, 0.016 * sc, 0.80),
        ((0.0, -0.142 * ml * sc, -0.007 * sc), 0.023 * sc, 0.012 * sc, 0.86),
        ((0.0, -0.156 * ml * sc, -0.005 * sc), 0.009 * sc, 0.006 * sc, 0.96),
    ]

    def jaw_mat(ring_idx, angle):
        sa = math.sin(angle)
        if sa > 0.42:
            return "mouth"
        if sa > 0.10 and ring_idx >= 1:
            return "lip"
        return "head_coat"

    m.loft(stations, "head_coat", segs=14, axis="Y", mat_fn=jaw_mat)

    if tongue:
        # Friendly pink golden retriever tongue resting cleanly ABOVE the jaw bone (zero poke-through!)
        t_pts = [
            (0.0, -0.032 * ml * sc,  0.016 * sc),
            (0.0, -0.084 * ml * sc,  0.019 * sc),
            (0.0, -0.136 * ml * sc,  0.015 * sc),
            (0.0, -0.168 * ml * sc,  0.000 * sc),
            (0.0, -0.180 * ml * sc, -0.020 * sc),
        ]
        m.flap(
            t_pts,
            [0.036 * sc, 0.044 * sc, 0.044 * sc, 0.036 * sc, 0.018 * sc],
            [0.014 * sc, 0.014 * sc, 0.012 * sc, 0.010 * sc, 0.007 * sc],
            (1, 0, 0),
            "tongue",
        )
    return m.done("air bud jaw", subsurf=1), {"tip": (0.0, -0.154 * ml * sc * s, -0.005 * sc * s)}


def ear(stage, s=1.0, side=1.0, pup=False):
    """Broad, soft, velvety golden-retriever folded floppy ear hanging from EAR_ROOT."""
    m = _Sculpt(stage, ["ear"], s, pup=pup)
    sc = 1.24 if pup else 1.0
    # Starts smoothly on side-top of skull, arches out slightly, then drapes softly down over the cheek
    pts = [
        (0.0, 0.0, 0.0),
        (side * 0.026 * sc, -0.004 * sc, -0.024 * sc),
        (side * 0.034 * sc, -0.016 * sc, -0.072 * sc),
        (side * 0.028 * sc, -0.020 * sc, -0.122 * sc),
        (side * 0.018 * sc, -0.016 * sc, -0.156 * sc),
    ]
    m.flap(
        pts,
        [0.095 * sc, 0.122 * sc, 0.124 * sc, 0.092 * sc, 0.042 * sc],
        [0.026 * sc, 0.028 * sc, 0.024 * sc, 0.018 * sc, 0.012 * sc],
        (0, 1, 0),
        "ear",
    )
    return m.done(f"air bud ear {'L' if side > 0 else 'R'}", subsurf=1), {
        "tip": (side * 0.018 * sc * s, -0.016 * sc * s, -0.156 * sc * s),
    }


def tail(stage, s=1.0, pup=False):
    """Graceful feathered golden retriever plumed tail extending along +Y from TAIL."""
    m = _Sculpt(stage, ["coat", "feather"], s, pup=pup)
    tl = 0.76 if pup else 1.0
    pts = [
        (0.0, 0.000, 0.000),
        (0.0, 0.090 * tl, -0.008 * tl),
        (0.0, 0.195 * tl,  0.002 * tl),
        (0.0, 0.295 * tl,  0.032 * tl),
        (0.0, 0.375 * tl,  0.072 * tl),
        (0.0, 0.425 * tl,  0.102 * tl),
    ]
    radii = [
        (0.045, 0.045),
        (0.039, 0.044),
        (0.033, 0.042),
        (0.026, 0.034),
        (0.018, 0.022),
        (0.008, 0.010),
    ]
    m.tube(pts, radii, "coat", segs=14)
    # Lush cream-gold plume flowing seamlessly right along the underside of the tail
    plume_pts = [
        (0.0, 0.045 * tl, -0.020 * tl),
        (0.0, 0.140 * tl, -0.038 * tl),
        (0.0, 0.235 * tl, -0.026 * tl),
        (0.0, 0.325 * tl,  0.010 * tl),
        (0.0, 0.415 * tl,  0.078 * tl),
    ]
    m.flap(
        plume_pts,
        [0.038, 0.076, 0.082, 0.056, 0.018],
        [0.034, 0.046, 0.044, 0.030, 0.012],
        (0, 0, 1),
        "feather",
    )
    return m.done("air bud tail", subsurf=1), {"tip": (0.0, 0.425 * tl * s, 0.102 * tl * s)}


def leg(stage, s=1.0, front=True, side=1.0, pup=False):
    """Single-piece standing/running retriever leg pivoted at shoulder/hip, paw sole at z = -origin_z."""
    m = _Sculpt(stage, ["coat", "feather", "pad"], s, pup=pup)
    z0 = -(SHOULDER[2] if front else HIP[2])
    paw_s = 1.24 if pup else 1.0

    if front:
        pts = [
            (0.0, -0.008,  0.042),       # embedded smoothly inside shoulder muscle
            (0.0,  0.002,  0.000),
            (0.0,  0.022, -0.132),       # elbow slightly back
            (0.0,  0.004, -0.278),       # forearm
            (0.0, -0.008,  z0 + 0.052),  # wrist
            (0.0, -0.024,  z0 + 0.022),  # paw ankle
        ]
        radii = [
            (0.052, 0.068),
            (0.054, 0.066),
            (0.043, 0.050),
            (0.035, 0.040),
            (0.029, 0.032),
            (0.033 * paw_s, 0.024 * paw_s),
        ]
        m.tube(pts, radii, "coat", segs=14)
        # Tight, flush foreleg feathering tucked right onto the back of the forearm (zero floating gap!)
        m.flap(
            [(0.0, 0.034, -0.100), (0.0, 0.036, -0.190), (0.0, 0.022, -0.275), (0.0, 0.010, z0 + 0.075)],
            [0.036, 0.044, 0.034, 0.014],
            [0.034, 0.038, 0.028, 0.012],
            (1, 0, 0),
            "feather",
        )
        paw_y = -0.040
    else:
        # Muscular canine hind leg: broad curved thigh -> forward stifle -> backward hock -> paw
        pts = [
            (0.0, -0.005,  0.045),       # embedded cleanly inside pelvis
            (0.0,  0.000,  0.000),
            (0.0, -0.042, -0.130),       # forward stifle/knee
            (0.0,  0.042, -0.270),       # crisp canine hock
            (0.0,  0.028,  z0 + 0.052),
            (0.0,  0.002,  z0 + 0.022),
        ]
        radii = [
            (0.058, 0.084),
            (0.064, 0.086),
            (0.052, 0.066),
            (0.034, 0.040),
            (0.029, 0.032),
            (0.033 * paw_s, 0.024 * paw_s),
        ]
        m.tube(pts, radii, "coat", segs=14)
        # Flush thigh britches feathering hugging the back edge of the thigh (zero gap!)
        m.flap(
            [(0.0, 0.044, -0.020), (0.0, 0.040, -0.115), (0.0, 0.048, -0.215), (0.0, 0.042, -0.280)],
            [0.052, 0.056, 0.040, 0.016],
            [0.042, 0.044, 0.032, 0.014],
            (1, 0, 0),
            "feather",
        )
        paw_y = -0.014

    # Compact rounded golden retriever paw with three toe cushions resting flush on z0
    m.blob((0.0, paw_y, z0 + 0.024 * paw_s), (0.038 * paw_s, 0.048 * paw_s, 0.024 * paw_s), "feather", segs=(14, 10))
    for tx, ty in ((-0.018, -0.025), (0.0, -0.033), (0.018, -0.025)):
        m.blob((tx * paw_s, paw_y + ty * paw_s, z0 + 0.017 * paw_s), (0.014 * paw_s, 0.020 * paw_s, 0.016 * paw_s), "feather", segs=(10, 8))
    m.blob((0.0, paw_y - 0.004, z0 + 0.008 * paw_s), (0.028 * paw_s, 0.032 * paw_s, 0.008 * paw_s), "pad", segs=(10, 6))

    ob = m.done(f"air bud leg {'F' if front else 'B'}{'L' if side > 0 else 'R'}", subsurf=1)
    floor = min(v.co.z for v in ob.data.vertices)
    shift_z = z0 * s - floor
    for v in ob.data.vertices:
        v.co.z += shift_z
    return ob, {"foot": (0.0, paw_y * s, z0 * s)}


class Dog:
    """Air Bud on the cine stage: smooth articulated golden retriever keyed from one root."""

    def __init__(self, c, height=0.72, name="air bud", pup=False, collar=True, tongue=True):
        self.c, self.name, self.pup = c, name, pup
        self.s = height / H0
        s = self.s
        self.body = c.prop(lambda st: body(st, s, pup=pup, collar=collar), name=f"{name} body")
        self.head = c.prop(lambda st: head(st, s, pup=pup), name=f"{name} head")
        self.jaw = c.prop(lambda st: jaw(st, s, pup=pup, tongue=tongue), name=f"{name} jaw")
        self.ears = {
            k: c.prop(lambda st, k=k: ear(st, s, 1.0 if k == "L" else -1.0, pup=pup), name=f"{name} ear {k}")
            for k in "LR"
        }
        self.tail = c.prop(lambda st: tail(st, s, pup=pup), name=f"{name} tail")
        self.legs = {
            k: c.prop(
                lambda st, k=k: leg(st, s, front=k[0] == "F", side=1.0 if k[1] == "L" else -1.0, pup=pup),
                name=f"{name} leg {k}",
            )
            for k in ("FL", "FR", "BL", "BR")
        }
        self.roots = {}

    @property
    def parts(self):
        return (self.body, self.head, self.jaw, *self.ears.values(), self.tail, *self.legs.values())

    def set_material(self, material):
        """Replace all part materials (e.g. granite stone for Seto)."""
        for part in self.parts:
            part.obj.data.materials.clear()
            part.obj.data.materials.append(material)
            for poly in part.obj.data.polygons:
                poly.material_index = 0

    def root(self, pos, yaw=0.0, pitch=0.0, roll=0.0):
        from mathutils import Matrix
        s = self.s
        return (
            Matrix.Translation(pos)
            @ Matrix.Rotation(math.radians(yaw), 4, "Z")
            @ Matrix.Translation((0, 0, PIVOT_Z * s))
            @ Matrix.Rotation(math.radians(roll), 4, "Y")
            @ Matrix.Rotation(math.radians(pitch), 4, "X")
            @ Matrix.Translation((0, 0, -PIVOT_Z * s))
        )

    @staticmethod
    def _key(prop, f, m, ease="linear"):
        loc, q, _ = m.decompose()
        prop.key(f, pos=tuple(loc), rot=tuple(math.degrees(a) for a in q.to_euler("XYZ")), ease=ease)

    def key(
        self,
        f,
        pos,
        yaw=0.0,
        pitch=0.0,
        roll=0.0,
        run=None,
        head=(0.0, 0.0, 0.0),
        head_shift=(0.0, 0.0, 0.0),
        jaw_open=16.0,
        ears=(0.0, 0.0),
        wag=0.45,
        wag_phase=0.0,
        tail_pitch=8.0,
        crouch=0.0,
        leg_angles=None,
        stride=36.0,
        ease="linear",
    ):
        """Key every part at frame f.

        - `head`: `(pitch_deg, roll_deg, yaw_deg)` — positive pitch tilts nose DOWN, positive yaw turns left.
        - `jaw_open`: degrees lower jaw opens DOWNWARD (0 = closed, 16 = friendly panting smile, 32 = wide bark/grab).
        - `ears`: `(flare_deg, sweep_back_deg)` — secondary ear flop/perk & wind sweep.
        - `wag` / `wag_phase`: feathered tail wag amplitude (0..1) and cycle phase (radians).
        - `crouch`: downward body squat (m in H0 space) while paws stay braced.
        """
        from mathutils import Matrix
        s = self.s
        bob = 0.0
        la = {"FL": 0.0, "FR": 0.0, "BL": 0.0, "BR": 0.0}
        lift = {"FL": 0.0, "FR": 0.0, "BL": 0.0, "BR": 0.0}
        if run is not None:
            a = math.tau * run
            phases = {"FL": a, "FR": a + 0.55, "BL": a + math.pi, "BR": a + math.pi + 0.55}
            for k, ph in phases.items():
                la[k] = stride * math.sin(ph)
                lift[k] = max(0.0, math.cos(ph)) * 0.045
            bob = 0.025 * abs(math.cos(a))
            pitch += 4.5 * math.sin(a)
        if leg_angles:
            la.update(leg_angles)

        M = self.root((pos[0], pos[1], pos[2] + (bob - crouch) * s), yaw, pitch, roll)
        self._key(self.body, f, M, ease)

        # Head on NECK (positive X rotation tilts -Y nose DOWN!)
        hp, hr, hy = head
        hsx, hsy, hsz = head_shift
        H_local = (
            Matrix.Translation(((NECK[0] + hsx) * s, (NECK[1] - hsy) * s, (NECK[2] + hsz) * s))
            @ Matrix.Rotation(math.radians(hy), 4, "Z")
            @ Matrix.Rotation(math.radians(hr), 4, "Y")
            @ Matrix.Rotation(math.radians(hp), 4, "X")
        )
        MH = M @ H_local
        self._key(self.head, f, MH, ease)

        # Lower jaw + tongue (positive X rotation drops -Y chin DOWNWARD cleanly!)
        sc_head = 1.18 if self.pup else 1.0
        J_local = (
            Matrix.Translation((JAW_ROOT[0] * sc_head * s, JAW_ROOT[1] * sc_head * s, JAW_ROOT[2] * sc_head * s))
            @ Matrix.Rotation(math.radians(jaw_open), 4, "X")
        )
        self._key(self.jaw, f, MH @ J_local, ease)

        # Floppy retriever ears (flare outward around Y + sweep back around X)
        eflare, esweep = ears
        for k, sg in (("L", 1.0), ("R", -1.0)):
            E_local = (
                Matrix.Translation((EAR_ROOT[0] * sg * sc_head * s, EAR_ROOT[1] * sc_head * s, EAR_ROOT[2] * sc_head * s))
                @ Matrix.Rotation(math.radians(sg * eflare), 4, "Y")
                @ Matrix.Rotation(math.radians(esweep), 4, "X")
            )
            self._key(self.ears[k], f, MH @ E_local, ease)

        # Feathered tail wagging smoothly
        wag_z = 34.0 * wag * math.sin(wag_phase)
        wag_x = tail_pitch + 7.0 * wag * math.cos(2.0 * wag_phase)
        T_local = (
            Matrix.Translation(tuple(v * s for v in TAIL))
            @ Matrix.Rotation(math.radians(wag_z), 4, "Z")
            @ Matrix.Rotation(math.radians(wag_x), 4, "X")
        )
        self._key(self.tail, f, M @ T_local, ease)

        # Four legs
        for k, sg in (("FL", 1.0), ("FR", -1.0), ("BL", 1.0), ("BR", -1.0)):
            orig = SHOULDER if k[0] == "F" else HIP
            c_lift = crouch * 0.85 if crouch else 0.0
            L_local = (
                Matrix.Translation((orig[0] * sg * s, orig[1] * s, (orig[2] + lift[k] + c_lift) * s))
                @ Matrix.Rotation(math.radians(la[k]), 4, "X")
            )
            self._key(self.legs[k], f, M @ L_local, ease)

        self.roots[f] = (tuple(pos), yaw, pitch, roll)

    def where(self, f, part="body", point=(0, 0, 0)):
        """World point on a part at frame f (`point` in that part's local space, or named marker)."""
        p = {"body": self.body, "head": self.head, "jaw": self.jaw, "tail": self.tail}[part]
        return p.point(f, point)
