"""A cast member's look as every movie shows it (docs/FMV.md "Consistency and rework"): texture
retouches from the canonical definition, `mod/movies/cast/<name>.cine.json` "movie": {"look": ...},
applied by stage.py when the model is loaded, so every cut of every movie gets the same fix and
the model need not be rebuilt. Blender side.

    "look": {"head.serene": [{"op": "tone", "box": [-0.075, 0.075, 0.03, 0.13],
                              "note": "the pale band on her forehead (FUNERAL)"}]}

`op` "tone": the texels of the part's faces inside `box` ([x0, x1, z0, z1], metres from the tip of
the nose at the canonical height: x to the character's left, z up; `front` faces only, by default)
are first despeckled (white texels no view painted take their skin neighbours' colour), then their
skin is brought to the skin of the same head inside `ref` (default: round the nose and under the
eyes) by matching the median and the spread per channel, which keeps the texture's detail; hair,
brows and lashes in the box are left alone. `strength` (0-1) how far; the region's edge is
feathered (`feather` texels) so no seam shows.
"""
import json

import numpy as np


def _image(o):
    for slot in o.material_slots:
        m = slot.material
        for node in (m.node_tree.nodes if m and m.node_tree else []):
            if node.type == "TEX_IMAGE" and node.image:
                return node.image
    return None


def _box_sum(a, k):
    pad = [(k + 1, k), (k + 1, k)] + [(0, 0)] * (a.ndim - 2)
    c = np.cumsum(np.cumsum(np.pad(a, pad), 0), 1)
    return c[2 * k + 1:, 2 * k + 1:] - c[:-2 * k - 1, 2 * k + 1:] - c[2 * k + 1:, :-2 * k - 1] + c[:-2 * k - 1, :-2 * k - 1]


def _blur(m, k):
    return _box_sum(m, k) / float((2 * k + 1) ** 2)


def uv_mask(me, loops_sel, w, h, values=None):
    """Texels covered by the selected triangles (polygons whose loops are all selected), by
    sampling each triangle on a barycentric grid fine enough for its size in texels. With
    `values` (one per loop) also returns that value interpolated over the triangles, per texel."""
    nl = len(me.loops)
    uv = np.empty(nl * 2, np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2) * (w, h)
    tot = np.empty(len(me.polygons), np.int32)
    start = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", tot)
    me.polygons.foreach_get("loop_start", start)
    mask = np.zeros((h, w), bool)
    vmap = np.zeros((h, w), np.float32) if values is not None else None
    for n in np.unique(tot):
        polys = np.nonzero(tot == n)[0]
        idx = start[polys][:, None] + np.arange(n)[None, :]
        keep = loops_sel[idx].all(1)
        idx = idx[keep]
        for t in range(1, n - 1):                       # fan triangles
            corners = np.stack([idx[:, 0], idx[:, t], idx[:, t + 1]], 1)
            tri = uv[corners]                                                   # (T, 3, 2)
            val = values[corners] if values is not None else None               # (T, 3)
            size = np.abs(tri - tri[:, :1]).max((1, 2))
            for steps in (2, 4, 8, 16, 32, 64):
                sel = (size <= steps) if steps < 64 else np.ones(len(tri), bool)
                if not sel.any():
                    continue
                g = np.linspace(0, 1, steps + 1)
                a, b = np.meshgrid(g, g)
                ok = a + b <= 1
                a, b = a[ok], b[ok]
                T = tri[sel]
                pts = T[:, :1] + a[None, :, None] * (T[:, 1:2] - T[:, :1]) + b[None, :, None] * (T[:, 2:3] - T[:, :1])
                x = np.clip(pts[..., 0].astype(int), 0, w - 1).ravel()
                y = np.clip(pts[..., 1].astype(int), 0, h - 1).ravel()
                mask[y, x] = True
                if val is not None:
                    V = val[sel]
                    vmap[y, x] = (V[:, :1] + a[None, :] * (V[:, 1:2] - V[:, :1]) + b[None, :] * (V[:, 2:3] - V[:, :1])).ravel()
                    val = val[~sel]
                tri, size = tri[~sel], size[~sel]
                if not len(tri):
                    break
    return mask if values is None else (mask, vmap)


def _region(me, p, normals, box, front):
    inside = (p[:, 0] >= box[0]) & (p[:, 0] <= box[1]) & (p[:, 2] >= box[2]) & (p[:, 2] <= box[3])
    if front:
        inside &= normals[:, 1] < 0.0
    return inside


def _smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def tone(o, nose, scale, skin, box, ref=(-0.045, 0.045, -0.03, 0.015), despeckle=True, front=True, strength=1.0,
         feather=4, radius=24, detail=0.35, **_):
    """The `tone` op on mesh object `o` (see the module docstring). Returns texels changed."""
    me = o.data
    img = _image(o)
    if img is None:
        return 0
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    p = (co.reshape(-1, 3) - np.asarray(nose, np.float32)) * scale
    nr = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("normal", nr)
    nr = nr.reshape(-1, 3)
    vi = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", vi)
    w, h = img.size
    mask = uv_mask(me, _region(me, p, nr, box, front)[vi], w, h)
    rmask = uv_mask(me, _region(me, p, nr, ref, True)[vi], w, h)
    if not mask.any() or not rmask.any():
        return 0
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    rgb = px[..., :3]
    out = rgb.copy()
    white = (rgb.max(-1) > 0.6) & (rgb.max(-1) - rgb.min(-1) < 0.16)      # unpainted: light and colourless
    skinlike = _smooth(rgb[..., 0], 0.75, 0.85) * (~white)          # not hair, brows or lashes; not a speck
    rf = rgb[rmask & (skinlike > 0.5)]
    if len(rf) < 50:
        return 0
    target = np.median(rf, 0)
    # the skin's colour field in the box: its broad colour (a wide blur of the skin texels alone)
    # is replaced by the reference skin's, its fine detail kept; what no view painted is that
    # skin outright (a toon face is flat there)
    wsk = skinlike * mask
    broad = _box_sum(rgb * wsk[..., None], radius) / np.maximum(_box_sum(wsk, radius), 1e-6)[..., None]
    toned = np.clip(target + (rgb - broad) * detail, 0, 1)
    if despeckle:
        toned[mask & white] = target
        wt = np.maximum(skinlike, (mask & white).astype(np.float32))[..., None]
    else:
        wt = skinlike[..., None]
    toned = rgb * (1 - wt) + toned * wt
    soft = np.clip(_blur(mask.astype(np.float32), int(feather)), 0, 1)
    soft = np.where(mask, np.maximum(soft, 0.75), soft)[..., None] * float(strength)
    rgb[:] = rgb * (1 - soft) + toned * soft
    img.pixels.foreach_set(px.ravel())
    img.update()
    return int(mask.sum())


def mirror(o, nose, scale, skin, box, split=0.0, cell=0.002, radius=0.012, front=True, strength=1.0, **_):
    """The `mirror` op: a split down the face baked into the texture (the views that painted it
    disagreed: one side pinker and darker than the other; Susan's `pained` head). The skin's broad
    colour inside `box` (a blur over `radius` metres, seen from the front) is made the same on both
    sides of x = `split` (metres from the tip of the nose, x to the character's left): each texel
    takes the mean of its own broad colour and its mirror image's, its fine detail kept, so what
    both sides share (blush on both cheeks, the nose's shading) stays and only the difference goes.
    Hair, brows and lashes are left alone. Returns texels changed."""
    me = o.data
    img = _image(o)
    if img is None:
        return 0
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    p = (co.reshape(-1, 3) - np.asarray(nose, np.float32)) * scale
    nr = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("normal", nr)
    nr = nr.reshape(-1, 3)
    vi = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", vi)
    w, h = img.size
    sel = _region(me, p, nr, box, front)[vi]
    mask, xmap = uv_mask(me, sel, w, h, values=p[vi, 0] - float(split))
    _, zmap = uv_mask(me, sel, w, h, values=p[vi, 2])
    if not mask.any():
        return 0
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    rgb = px[..., :3]
    white = (rgb.max(-1) > 0.6) & (rgb.max(-1) - rgb.min(-1) < 0.16)
    skinlike = _smooth(rgb[..., 0], 0.75, 0.85) * (~white) * mask
    # the skin seen from the front on a grid of `cell` metres, symmetric about the split
    half = max(abs(box[0] - split), abs(box[1] - split))
    nx = 2 * int(np.ceil(half / cell))
    nz = int(np.ceil((box[3] - box[2]) / cell)) + 1
    ys, xs = np.nonzero(mask)
    ix = np.clip(((xmap[ys, xs] + half) / cell).astype(int), 0, nx - 1)
    iz = np.clip(((zmap[ys, xs] - box[2]) / cell).astype(int), 0, nz - 1)
    wt = skinlike[ys, xs]
    acc = np.zeros((nz, nx, 3), np.float64)
    wacc = np.zeros((nz, nx), np.float64)
    np.add.at(acc, (iz, ix), rgb[ys, xs] * wt[:, None])
    np.add.at(wacc, (iz, ix), wt)
    k = max(1, int(round(radius / cell)))
    bw = _box_sum(wacc, k)
    broad = _box_sum(acc, k) / np.maximum(bw, 1e-6)[..., None]
    ok = bw > 0.25 * (2 * k + 1) ** 2 * 0.2                  # enough skin round the cell to say its colour
    mx = nx - 1 - ix
    good = ok[iz, ix] & ok[iz, mx]
    delta = 0.5 * (broad[iz, mx] - broad[iz, ix]) * good[:, None]
    rgb[ys, xs] = np.clip(rgb[ys, xs] + delta * (wt * float(strength))[:, None], 0, 1)
    img.pixels.foreach_set(px.ravel())
    img.update()
    changed = good & (wt > 0.01)
    print(f"look mirror: {int(changed.sum())} texels, mean step {np.abs(delta[changed]).mean(0).round(3).tolist()}")
    return int(changed.sum())


def cloth_weights(points, box, feather=0.003):
    """Rest-space sleeve mask, bounded in x/z relative to the canonical nose.

    The shirt, cuff and hand remain outside the explicitly authored boxes.
    Feathering is in model space, so the correction cannot crawl with the UVs.
    """
    p=np.asarray(points)
    distance=np.minimum.reduce((p[:,0]-box[0],box[1]-p[:,0],p[:,2]-box[2],box[3]-p[:,2]))
    if feather <= 0:
        return (distance >= 0).astype(np.float32)
    t=np.clip(distance/feather,0,1)
    return (t*t*(3-2*t)).astype(np.float32)


def cloth(o, nose, scale, skin, box, color, threshold=(0.27,0.35), feather=0.003, **_):
    """Repair pale/skin-colored texture bleed on explicitly selected dark cloth.

    The original texture supplies the cloth's dark detail. Only bright outliers
    inside the rest-space mask fall back to its declared sRGB fabric color.
    Applying this in the shader also repairs filtered samples across UV seams;
    painting only triangle texels leaves their neighboring bleed untouched.
    """
    me=o.data
    coords=np.empty(len(me.vertices)*3,np.float32)
    me.vertices.foreach_get('co',coords)
    p=(coords.reshape(-1,3)-np.asarray(nose))*scale
    weights=cloth_weights(p,box,feather)
    attr=me.color_attributes.new(name='cine_cloth_repair',type='FLOAT_COLOR',domain='POINT')
    values=np.ones((len(weights),4),np.float32);values[:,:3]=weights[:,None]
    attr.data.foreach_set('color',values.ravel())
    def linear(v):
        v=np.asarray(v,dtype=float)
        return np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
    low,high=linear(threshold);rgb=linear(color)
    for m in me.materials:
        if not m or not m.node_tree:continue
        nt=m.node_tree;bs=nt.nodes.get('Principled BSDF')
        if bs is None:continue
        old=next((link.from_socket for link in nt.links if link.to_socket==bs.inputs['Base Color']),None)
        if old is None:continue
        sep=nt.nodes.new('ShaderNodeSeparateXYZ');nt.links.new(old,sep.inputs[0])
        first=nt.nodes.new('ShaderNodeMath');first.operation='MAXIMUM'
        nt.links.new(sep.outputs[0],first.inputs[0]);nt.links.new(sep.outputs[1],first.inputs[1])
        maximum=nt.nodes.new('ShaderNodeMath');maximum.operation='MAXIMUM'
        nt.links.new(first.outputs[0],maximum.inputs[0]);nt.links.new(sep.outputs[2],maximum.inputs[1])
        ramp=nt.nodes.new('ShaderNodeMapRange');ramp.clamp=True
        ramp.inputs['From Min'].default_value=low;ramp.inputs['From Max'].default_value=high
        nt.links.new(maximum.outputs[0],ramp.inputs['Value'])
        attribute=nt.nodes.new('ShaderNodeAttribute');attribute.attribute_name=attr.name
        amount=nt.nodes.new('ShaderNodeMath');amount.operation='MULTIPLY'
        nt.links.new(attribute.outputs['Fac'],amount.inputs[0]);nt.links.new(ramp.outputs['Result'],amount.inputs[1])
        mix=nt.nodes.new('ShaderNodeMixRGB')
        nt.links.new(amount.outputs[0],mix.inputs[0]);nt.links.new(old,mix.inputs[1])
        mix.inputs[2].default_value=(*rgb,1)
        nt.links.new(mix.outputs[0],bs.inputs['Base Color'])
    return int((weights>0).sum())


OPS = {"tone": tone, "mirror": mirror, "cloth": cloth}


def apply(arm, parts, look, height):
    """Apply a look ({part: [op, ...]}) to a freshly loaded model; `parts` is {saved name: object}.
    Returns {part: [what was done]} for the cut's record."""
    nose = arm.get("cine_nose")
    model_h = float(arm.get("cine_height", 2.0))
    scale = height / model_h
    skin = list(arm.get("cine_skin") or [0.9, 0.7, 0.55])
    done = {}
    for part, ops in (look or {}).items():
        o = parts.get(part)
        if o is None:
            continue
        for op in ops:
            fn = OPS[op.get("op", "tone")]
            k = fn(o, nose, scale, skin, **{k: v for k, v in op.items() if k not in ("op", "note")})
            unit = "vertices" if op.get("op") == "cloth" else "texels"
            done.setdefault(part, []).append(f"{op.get('op', 'tone')}: {k} {unit}")
    return done


def digest(look_ops):
    """What a part's look ops change, hashed (notes left out): the cut's record keeps it per part
    shown, and fs7.cine.deps `look_digest` hashes the recipe the same way."""
    if not look_ops:
        return None
    import hashlib
    text = json.dumps([{k: v for k, v in op.items() if k != "note"} for op in look_ops], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]
