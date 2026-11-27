"""Fingerprints of a rigged cast model's parts, for knowing which renders a model change makes
stale (docs/FMV.md "Consistency and rework"). Blender side; stage.py imports it.

    blender -b --factory-startup -P tools/cine/fingerprint.py -- model.blend [model.blend ...]

writes `<model>.parts.json` beside each model:

    {"blend": {"size": bytes, "mtime_ns": n}, "parts": {"rig": h, "body": h, "head.serene": h, ...}}

A part is what a render of one head sees: the armature (bones' rest pose and the cine_* numbers
rig.py stores), each mesh object (its vertices, faces, UVs, colour attributes, shape keys,
skin weights, materials and their textures). Numbers are rounded (positions 1e-5, weights 1e-4)
so a rebuild from the same recipe gives the same fingerprints; a cut stale-checks only the parts
it showed (the rig, the body, the heads on screen), so fixing one head's texture leaves the cuts
that never show that head current. The sidecar is valid while the .blend's size and mtime match;
stage.py writes it on first load when rig.py has not.
"""
import hashlib
import json
import os
import sys

import bpy
import numpy as np

VERSION = 1            # bump when the hashing below changes (every recorded fingerprint is then re-taken)


def _h():
    return hashlib.sha256()


def _put(h, a, digits=None):
    a = np.asarray(a)
    if digits is not None:
        a = np.round(a.astype(np.float64), digits) + 0.0          # + 0.0: no negative zero
    h.update(a.tobytes())


def _get(coll, attr, n, dtype=np.float32):
    a = np.empty(n, dtype)
    if n:
        coll.foreach_get(attr, a)
    return a


def _value(v):
    """A socket default or node property, comparable and JSON-able."""
    if isinstance(v, (bool, int, str)) or v is None:
        return v
    if isinstance(v, float):
        return round(v, 5)
    try:
        return [round(float(x), 5) for x in v]
    except TypeError:
        return str(v)


def image_hash(im):
    h = _h()
    h.update(f"{im.source} {im.colorspace_settings.name} {im.alpha_mode}".encode())
    if im.packed_file is not None:
        h.update(bytes(im.packed_file.data))
    else:
        path = bpy.path.abspath(im.filepath)
        if path and os.path.isfile(path):
            with open(path, "rb") as fh:
                h.update(fh.read())
        elif im.size[0] and im.size[1]:
            px = np.empty(im.size[0] * im.size[1] * im.channels, np.float32)
            im.pixels.foreach_get(px)
            _put(h, px, 4)
    return h.hexdigest()[:16]


NODE_PROPS = ("blend_type", "data_type", "operation", "interpolation_type", "interpolation", "layer_name",
              "attribute_name", "attribute_type", "use_clamp", "clamp", "uv_map", "projection", "extension",
              "distribution", "subsurface_method", "factor_mode", "space")


def material_hash(m, images=True):
    """A material's settings and node set-up; with `images`, its textures' contents too."""
    h = _h()
    if m is None:
        return "none"
    h.update(f"{m.name.split('.')[0]} {m.blend_method if hasattr(m, 'blend_method') else ''} "
             f"{getattr(m, 'surface_render_method', '')} {m.use_backface_culling}".encode())
    if m.node_tree is None:
        h.update(json.dumps(_value(m.diffuse_color)).encode())
        return h.hexdigest()[:16]
    nt = m.node_tree
    for n in sorted(nt.nodes, key=lambda n: n.name):
        row = [n.name, n.bl_idname]
        for p in NODE_PROPS:
            if hasattr(n, p):
                row.append([p, _value(getattr(n, p))])
        if getattr(n, "image", None) is not None:
            row.append(["image", image_hash(n.image) if images else n.image.name.split(".")[0]])
        for s in n.inputs:
            if hasattr(s, "default_value") and not s.is_linked:
                row.append([s.identifier, _value(s.default_value)])
        h.update(json.dumps(row).encode())
    for lk in sorted(nt.links, key=lambda k: (k.from_node.name, k.from_socket.identifier, k.to_node.name, k.to_socket.identifier)):
        h.update(f"{lk.from_node.name}:{lk.from_socket.identifier}>{lk.to_node.name}:{lk.to_socket.identifier}".encode())
    return h.hexdigest()[:16]


def mesh_hash(o):
    me = o.data
    h = _h()
    n, nl = len(me.vertices), len(me.loops)
    _put(h, _get(me.vertices, "co", n * 3), 5)
    _put(h, _get(me.loops, "vertex_index", nl, np.int32))
    _put(h, _get(me.polygons, "loop_total", len(me.polygons), np.int32))
    for uv in me.uv_layers:
        h.update(uv.name.encode())
        _put(h, _get(uv.data, "uv", nl * 2), 5)
    for ca in me.color_attributes:
        h.update(f"{ca.name} {ca.domain} {ca.data_type}".encode())
        _put(h, _get(ca.data, "color", len(ca.data) * 4), 4)
    if me.shape_keys:
        for kb in me.shape_keys.key_blocks:
            h.update(kb.name.encode())
            _put(h, _get(kb.data, "co", n * 3), 5)
    names = [g.name for g in o.vertex_groups]
    h.update(json.dumps(names).encode())
    gi, gw = [], []
    for v in me.vertices:
        for g in v.groups:
            if g.weight > 5e-5:
                gi.append((v.index, g.group))
                gw.append(g.weight)
    _put(h, np.asarray(gi, np.int32))
    _put(h, np.asarray(gw, np.float32), 4)
    h.update(json.dumps([material_hash(s.material) for s in o.material_slots]).encode())
    h.update(json.dumps([[md.type, getattr(getattr(md, "object", None), "name", None) and "arm"] for md in o.modifiers]).encode())
    _put(h, np.asarray(o.matrix_world, np.float64), 5)
    h.update(str(bool(o.hide_render)).encode())
    return h.hexdigest()[:16]


def rig_hash(arm):
    h = _h()
    for b in arm.data.bones:
        h.update(f"{b.name} {b.parent.name if b.parent else ''} {b.use_connect}".encode())
        _put(h, [*b.head_local, *b.tail_local], 5)
        _put(h, np.asarray(b.matrix_local, np.float64), 5)
    for k in sorted(arm.keys()):
        if k.startswith("cine_"):
            v = arm[k]
            v = v.to_list() if hasattr(v, "to_list") else v
            h.update(f"{k}={json.dumps(_value(v) if not isinstance(v, str) else v)}".encode())
    _put(h, np.asarray(arm.matrix_world, np.float64), 5)
    return h.hexdigest()[:16]


def parts(arm, meshes):
    """{"rig": h, "<mesh object name>": h, ...} for a freshly loaded model; `meshes` is
    [(name as saved, object)] (a second copy of a model in one scene gets "body.001")."""
    out = {"rig": rig_hash(arm)}
    for name, o in meshes:
        out[name] = mesh_hash(o)
    return out


def sidecar(path):
    return os.path.splitext(path)[0] + ".parts.json"


def stat_of(path):
    st = os.stat(path)
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def read(path):
    """The model's part fingerprints from its sidecar, or None when it is missing or stale."""
    try:
        with open(sidecar(path)) as fh:
            d = json.load(fh)
    except (OSError, ValueError):
        return None
    return d.get("parts") if d.get("blend") == stat_of(path) and d.get("version") == VERSION else None


def write(path, p):
    side = sidecar(path)
    tmp = f"{side}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w") as fh:
            json.dump({"blend": stat_of(path), "parts": p, "version": VERSION}, fh, indent=1, sort_keys=True)
        os.replace(tmp, side)
    except OSError as e:               # a read-only share: the fingerprints are still reported
        print("fingerprint: could not write", side, e, flush=True)


def of_objects(path, arm, meshes):
    """The parts of a model just loaded from `path`: from its sidecar when current, else hashed
    now and the sidecar written."""
    p = read(path)
    if p is None or set(p) != {"rig", *(name for name, _ in meshes)}:
        p = parts(arm, meshes)
        write(path, p)
    return p


def main():
    for path in sys.argv[sys.argv.index("--") + 1:]:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        with bpy.data.libraries.load(path, link=False) as (frm, to):
            names = list(frm.objects)
            to.objects = list(names)
        arm = next(o for o in to.objects if o.type == "ARMATURE")
        meshes = [(n, o) for n, o in zip(names, to.objects) if o.type == "MESH"]
        p = parts(arm, meshes)
        write(path, p)
        print("PARTS " + json.dumps({"model": path, "parts": p}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
