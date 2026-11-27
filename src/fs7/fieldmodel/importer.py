"""glTF -> BCX/BSX: put an edited model back.

The original model (from the disc being built) is the template: the glTF
must have the same skeleton (joints `bone00` … by name) and its triangles
must be skinned to bones that carry a part. Every triangle corner is
unskinned with its joint's inverse bind matrix back into the bone's frame.

The extra UV maps of the export (gltf.py) say which part, polygon, corner
and vertex each corner was and its normal index and polygon kind, so an
unchanged model comes back byte for byte and edits stay minimal:

* a vertex moves when any of its corners moved (the mean of the moved
  ones), so it does not matter whether Blender kept the corners merged;
* colours come from COLOR_0; textured polygons take their texture from the
  material (by name) and their texcoords from TEXCOORD_0;
* triangles without ids (new geometry) become new polygons, with new
  vertices merged by position and normal indices picked from the engine's
  table (from NORMAL, or the face normal); a polygon whose corners got
  different colours becomes gouraud;
* polygons whose triangles are all gone are deleted.

Edited images of VRAM textures (same size) are quantised to their CLUT and
written back into the BSX; edited eyes/mouths go back into FIELD.TDB.
"""

from __future__ import annotations

import io
import re
import struct
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import proportions, rig, surfaces
from .gltf import Gltf
from .psx import BSX_MODEL, KINDS, PARTY_FILES, Mesh, ModelFile, Poly, _mesh_bytes
from .scene import FACE_FLAG, NO_FACE, TDB_SIZE, Library, TexMap, View, flag_fields

UNTEXTURED = "vertex colour"
PARTY_BUFFERS = "party models"
RAM_BUDGET = "RAM budget"      # mod.fit_budget's lines (T345)
LIGHTS_REPORT = "model lights"  # mod/models/field/lights.toml (T574)
_LIGHT_COLORS = {"global": 8, "color0": 20, "color1": 32, "color2": 44}
_LIGHT_DIRS = {"dir0": 12, "dir1": 24, "dir2": 36}


class ImportError_(ValueError):
    pass


@dataclass
class Corner:
    bone: int
    pos: np.ndarray                 # bone frame, PS1 units (float)
    color: tuple[int, int, int] | None
    uv: tuple[float, float]
    normal: np.ndarray | None       # bone frame, PS1 axes
    flag: int | None                # texture setting (None = untextured)
    part: int | None = None
    poly: int | None = None
    corner: int | None = None
    vertex: int | None = None
    nidx: int | None = None
    kind: int | None = None


@dataclass
class Report:
    target: str
    changed: list[int] = field(default_factory=list)        # parts whose mesh changed
    notes: list[str] = field(default_factory=list)
    textures: list[str] = field(default_factory=list)
    packets: int = 0                                          # GPU packet bytes added (per frame buffer)
    lengths: dict[str, tuple[int, int]] = field(default_factory=dict)   # boneNN: (FF7's, the file's) (T145)
    root: dict = field(default_factory=dict)                  # how the animations were refitted (proportions.Refit)
    animations: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.target in (PARTY_BUFFERS, RAM_BUDGET, LIGHTS_REPORT):
            return f"{self.target}: " + "; ".join(self.notes)
        bits = [f"{len(self.changed)} parts changed" if self.changed else "geometry unchanged"]
        if self.textures:
            bits.append("textures: " + ", ".join(self.textures))
        if self.animations:
            bits.append("authored animations: " + ", ".join(self.animations))
        if self.packets:
            bits.append(f"GPU packets {self.packets:+d} bytes")
        if self.lengths:
            bits.append(self.proportions())
        return f"{self.target}: " + "; ".join(bits)

    def proportions(self) -> str:
        """One line on the bone lengths and the animations refitted to them, or ''."""
        if not self.lengths:
            return ""
        r = self.root
        out = f"{len(self.lengths)} bone lengths from the file"
        if r.get("blocks"):
            out += (f"; root {r.get('rest') or 0:+d} units at rest ({r.get('min') or 0:+d} to {r.get('max') or 0:+d}) "
                    f"in {r['blocks']} animations")
            if r.get("files", 0) > 1:
                out += f" in {r['files']} files"
            out += " to keep the feet on FF7's floor"
            if r.get("added"):
                out += f" ({r['added']} constant hip heights became tracks)"
        return out


def target_of(name: str) -> tuple[str, int]:
    """File stem -> (FIELD/X.BCX or FIELD/MAP.BSX, model index)."""
    stem = name.upper()
    if stem in PARTY_FILES.values():
        return f"FIELD/{stem}.BCX", 0
    m = re.fullmatch(r"([A-Z0-9_]+)-(\d+)", stem)
    if not m:
        raise ImportError_(f"{name}: name it after the export (CLOUD, MD1STIN-03)")
    return f"FIELD/{m.group(1)}.BSX", int(m.group(2))


def template(lib: Library, name: str, map_only: bool = False) -> View:
    path, index = target_of(name)
    if path.endswith(".BCX"):
        if map_only:
            raise ImportError_(f"{name}: map_only requires a party member in a named BSX map instance")
        return lib.party(path[6:-4])
    views = lib.map_views(path[6:-4])
    if index >= len(views):
        raise ImportError_(f"{name}: {path} has {len(views)} models")
    v = views[index]
    if map_only and v.character not in PARTY_FILES:
        raise ImportError_(f"{name}: map_only requires a party member, not an NPC-owned BSX model")
    if v.character in PARTY_FILES and not map_only:
        raise ImportError_(f"{name} is {PARTY_FILES[v.character]}, whose bones and parts are in "
                           f"{PARTY_FILES[v.character]}.BCX: edit {PARTY_FILES[v.character]}.glb instead")
    return v


def _int(x: float) -> int | None:
    r = round(float(x))
    return r if abs(float(x) - r) < 1e-3 else None


def _base_name(name: str) -> str:
    return re.sub(r"\.\d{3}$", "", name or "")


def face_binding(lib: Library, view: View, g: Gltf) -> int | None:
    """Opt an owned BSX model into an explicit FIELD.TDB face bank.

    Exported `face` remains descriptive metadata. Only `face_override` changes
    the runtime header, and materials must explicitly select the native flag.
    Existing atlas materials are never reassigned based on an `eye` name.
    """
    requested = [n.get("extras", {}).get("fs7", {})["face_override"]
                 for n in g.doc.get("nodes", [])
                 if "face_override" in n.get("extras", {}).get("fs7", {})]
    if not requested:
        # A BCX can gain an expression surface that its retail mesh never used.
        # Use the current face bank only for an explicitly flagged material.
        if view.face is not None and view.face < NO_FACE:
            for mat in g.doc.get("materials", []):
                flag = (mat.get("extras") or {}).get("fs7_flag")
                if flag in (FACE_FLAG, FACE_FLAG | 1) and flag not in view.texmaps:
                    view.texmaps[flag] = lib.face_texmap(view.face, flag)
        return None
    if len(requested) != 1:
        raise ImportError_(f"{view.name}: exactly one face_override is allowed")
    face = requested[0]
    if type(face) is not int or not 0 <= face < 33:
        raise ImportError_(f"{view.name}: face_override must be an integer from 0 to 32")
    if not view.source.endswith(".BSX") or view.character in PARTY_FILES:
        raise ImportError_(f"{view.name}: face_override requires an owned BSX model; BCX faces belong to maps")
    view.face = face
    for flag in (FACE_FLAG, FACE_FLAG | 1):
        view.texmaps[flag] = lib.face_texmap(face, flag)
    return face


def map_face_binding(lib: Library, view: View, face: int, maps: dict[str, bytes]) -> None:
    """The loader uses DAT section 7, not the duplicate BSX face byte.

    FIELD.BIN 0x800ADAA4 reads 8-byte model records starting at section+4;
    0x800ADC14 stores record byte 0 into runtime model+0x15. Patch just that
    byte, keeping scripts, placement, enable flags and all pointers intact.
    """
    from .. import lzss
    from ..field import FieldDat
    path = view.source.removesuffix(".BSX") + ".DAT"
    raw = maps.get(path)
    if raw is None:
        raw = lib.overrides.get(path)
    if raw is None:
        raw = lzss.decompress(lib.disc.read(path))
    dat = FieldDat.parse(raw)
    section = dat.sections[6]
    count = int.from_bytes(section[2:4], "little")
    if len(section) < 4 + 8 * count or view.index >= count or count != len(view.file.models):
        raise ImportError_(f"{view.name}: DAT model table does not match BSX; face binding refused")
    offset = dat.pointers[6] - dat.pointers[0] + 0x1C + 4 + 8 * view.index
    out = bytearray(raw)
    out[offset] = face
    maps[path] = bytes(out)


def read_corners(g: Gltf, view: View) -> tuple[list[list[Corner]], list[str]]:
    """Every triangle of every skinned mesh, as three Corners in bone frames."""
    d = g.doc
    notes = []
    nodes = d.get("nodes", [])
    flag_by_name = {tm.name: flag for flag, tm in view.texmaps.items()}
    materials = []
    for mat in d.get("materials", []):
        name = _base_name(mat.get("name", ""))
        flag = (mat.get("extras") or {}).get("fs7_flag")
        if flag is None:
            flag = flag_by_name.get(name)
        if flag is None and name != UNTEXTURED:
            notes.append(f"material {mat.get('name')!r} is not one of the model's; drawn untextured")
        materials.append(flag)
    tris: list[list[Corner]] = []
    lin = np.array([rig.srgb_to_linear(i / 255) for i in range(256)])
    for ni, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        if _base_name(node.get("name", "")).lower().startswith("ref_"):
            continue                  # a template's reference layer (fs7 template, docs/ART.md)
        if "skin" not in node:
            raise ImportError_(f"mesh {node.get('name', ni)!r} is not skinned to the armature")
        skin = d["skins"][node["skin"]]
        bones = []
        for j in skin["joints"]:
            m = re.fullmatch(r"bone(\d+)", _base_name(nodes[j].get("name", "")))
            if not m:
                raise ImportError_(f"joint {nodes[j].get('name')!r}: the skeleton must keep the export's bone names")
            bones.append(int(m.group(1)))
        ibm = g.accessor(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        mesh = d["meshes"][node["mesh"]]
        mesh_part = re.fullmatch(r"part(\d+)", _base_name(mesh.get("name") or node.get("name", "")))
        for pr in mesh["primitives"]:
            if pr.get("mode", 4) != 4:
                raise ImportError_(f"mesh {mesh.get('name')!r}: only triangles can be imported")
            a = {k: g.accessor(v) for k, v in pr["attributes"].items()}
            n = len(a["POSITION"])
            idx = g.accessor(pr["indices"])[:, 0].astype(int) if "indices" in pr else np.arange(n)
            if "JOINTS_0" not in a:
                raise ImportError_(f"mesh {mesh.get('name')!r} has no skin weights")
            joints = a["JOINTS_0"].astype(int)
            weights = a.get("WEIGHTS_0", np.tile([1.0, 0, 0, 0], (n, 1)))
            best = joints[np.arange(n), np.argmax(weights, axis=1)]
            jm = ibm[best]
            local = np.einsum("nij,nj->ni", jm, np.c_[a["POSITION"], np.ones(n)])[:, :3]
            pos = rig.point_from_gltf(local)
            nor = None
            if "NORMAL" in a:
                nor = np.einsum("nij,nj->ni", jm[:, :3, :3], a["NORMAL"]) @ rig.C
            col = None
            if "COLOR_0" in a:
                c = np.clip(a["COLOR_0"][:, :3], 0, 1)
                col = np.searchsorted((lin[1:] + lin[:-1]) / 2, c)     # nearest sRGB byte
            uv0 = a.get("TEXCOORD_0", np.zeros((n, 2)))
            uv1 = a.get("TEXCOORD_1")
            uv2 = a.get("TEXCOORD_2")
            flag = materials[pr["material"]] if "material" in pr and pr["material"] < len(materials) else None
            for t in range(0, len(idx) - 2, 3):
                tri = []
                for k in idx[t:t + 3]:
                    c = Corner(bones[best[k]], pos[k], tuple(int(x) for x in col[k]) if col is not None else None,
                               (float(uv0[k][0]), float(uv0[k][1])), None if nor is None else nor[k], flag)
                    if uv1 is not None:
                        part, pc = _int(uv1[k][0]), _int(uv1[k][1])
                        if part is not None and pc is not None and pc >= 0:
                            c.part, c.poly, c.corner = part, pc // 4, pc % 4
                    elif mesh_part:
                        c.part = int(mesh_part.group(1))
                    if uv2 is not None:
                        vtx, nk = _int(uv2[k][0]), _int(uv2[k][1])
                        if vtx is not None and nk is not None and nk >= 0:
                            c.vertex, c.nidx, c.kind = vtx, nk % 256, nk // 256
                    tri.append(c)
                tris.append(tri)
    return tris, notes


def _kind(corners: int, textured: bool, gouraud: bool) -> int:
    for i, k in enumerate(KINDS):
        if k.corners == corners and k.textured == textured and k.gouraud == gouraud:
            return i
    raise AssertionError


def _nearest_normal(table: np.ndarray, n: np.ndarray) -> int:
    ln = np.linalg.norm(n)
    if not ln:
        return 0
    return int(np.argmax(table @ (n / ln)))


def _face_axis(coords: list[float], wrap: int, original: list[int] | None) -> list[int]:
    """Quantize authored texels without rounding the last texel into the next eye bank.

    Newly authored geometry addresses the whole page (right eye at U+32, mouth
    at V+160). Exported original corners encode their bank in the native UV.
    Keep genuine cross-tile spans intact.
    """
    first, last = min(coords), max(coords)
    start = int((first + last) // (2 * wrap)) * wrap
    if original is not None and 0 <= first <= last <= wrap:
        start = 0   # original corners are exported relative to each corner's native bank
    values = [round(x) for x in coords]
    if start - 1e-5 <= first <= last <= start + wrap + 1e-5:
        values = [min(max(x, start), start + wrap - 1) for x in values]
    if original is not None:
        values = [base // wrap * wrap + x for x, base in zip(values, original)]
    return values


def rebuild_part(view: View, pi: int, tris: list[list[Corner]], table: np.ndarray, report: Report) -> Mesh:
    part = view.model.parts[pi]
    orig = view.file.meshes[part.mesh]
    verts = [tuple(v) for v in orig.vertices]
    nv0 = len(verts)

    # -- polygons: triangles grouped by their original polygon ---------------
    by_poly: dict[int, list[list[Corner]]] = {}
    new_tris: list[list[Corner]] = []
    for tri in tris:
        ids = {(c.part, c.poly) for c in tri}
        ks = [c.corner for c in tri]
        if len(ids) == 1 and tri[0].part == pi and tri[0].poly is not None and tri[0].poly < len(orig.polys) \
                and len(set(ks)) == 3 and all(k < KINDS[orig.polys[tri[0].poly].kind].corners for k in ks):
            by_poly.setdefault(tri[0].poly, []).append(tri)
        else:
            new_tris.append(tri)
    # a polygon keeps the first triangle(s) that cover its corners; later copies
    # (faces duplicated in Blender keep their UVs) are new geometry
    for qi, got in by_poly.items():
        need = KINDS[orig.polys[qi].kind].corners
        keep: list[list[Corner]] = []
        covered: set[int] = set()
        for tri in got:
            ks = {c.corner for c in tri}
            if len(keep) < need - 2 and not (need == 4 and keep and ks == {c.corner for c in keep[0]}):
                keep.append(tri)
                covered |= ks
            else:
                new_tris.append(tri)
        by_poly[qi] = keep

    # -- vertices: original ones follow their moved corners -------------------
    seen: dict[int, list[np.ndarray]] = {}
    for got in by_poly.values():
        for tri in got:
            for c in tri:
                v = _vertex_of(c, orig, pi)
                if v is not None:
                    seen.setdefault(v, []).append(np.round(c.pos))
    for v, positions in seen.items():
        o = np.array(verts[v][:3], float)
        moved = [p for p in positions if not np.array_equal(p, o)]
        if moved:
            p = np.round(np.mean(moved, axis=0)).astype(int)
            verts[v] = (int(p[0]), int(p[1]), int(p[2]), verts[v][3])
    at_pos: dict[tuple[int, int, int], int] = {}
    for i, v in enumerate(verts):
        at_pos.setdefault(tuple(v[:3]), i)

    def index_of(c: Corner, matched: bool) -> int:
        """Corners of kept polygons are their original vertex; new triangles
        (whose copied UVs may name any vertex) weld to whatever is at their position."""
        v = _vertex_of(c, orig, pi) if matched else None
        if v is not None:
            return v
        key = tuple(int(x) for x in np.round(c.pos))
        if key not in at_pos:
            at_pos[key] = len(verts)
            verts.append(key + (0,))
        return at_pos[key]

    texcoords = list(orig.texcoords)
    flags = list(orig.flags)

    def texcoord(uv: tuple[int, int], orig_index: int | None) -> int:
        if orig_index is not None and orig_index < len(texcoords) and texcoords[orig_index] == uv:
            return orig_index
        if uv in texcoords:
            return texcoords.index(uv)
        texcoords.append(uv)
        return len(texcoords) - 1

    def control_for(flag: int, old: Poly | None) -> int:
        if old is not None and KINDS[old.kind].textured and old.control & 0xF < len(orig.flags) \
                and orig.flags[old.control & 0xF] == flag:
            return old.control
        if flag not in flags:
            flags.append(flag)
        return flags.index(flag) | ((old.control & 0xF0) if old is not None else 0)

    def make(corners: list[Corner], old: Poly | None) -> Poly:
        n = len(corners)
        flag = corners[0].flag
        textured = flag is not None
        vs = tuple(index_of(c, old is not None) for c in corners)
        cols = []
        for k, c in enumerate(corners):
            ocol = old.corner_colors()[k] if old is not None else None
            rgb = c.color if c.color is not None else (ocol[:3] if ocol else (128, 128, 128))
            if old is not None and c.nidx is not None and c.nidx < len(table):
                ni = c.nidx
            elif ocol is not None:
                ni = ocol[3]
            elif c.normal is not None:
                ni = _nearest_normal(table, c.normal)
            else:
                ps = [np.array(verts[v][:3], float) for v in vs[:3]]
                ni = _nearest_normal(table, -np.cross(ps[1] - ps[0], ps[2] - ps[0]))
            cols.append(tuple(rgb) + (ni,))
        okind = KINDS[old.kind] if old is not None else None
        gouraud = len(set(cols)) > 1 or (okind is not None and okind.gouraud)
        kind = _kind(n, textured, gouraud)
        colors = tuple(cols) if gouraud else (cols[0],)
        uv = ()
        control = 0
        if textured:
            # A changed material has a new UV coordinate system. In particular,
            # do not add the old motorcycle atlas's V bank to new TDB eye UVs.
            same_texture = old is not None and old.uv and orig.flags[old.control & 0xF] == flag
            original = [orig.texcoords[k] for k in old.uv] if same_texture else None
            tm = view.texmaps.get(flag)
            if tm is None or tm.image is None:
                points = original or [(0, 0)] * n
            else:
                pixels = []
                for axis, (size, offset) in enumerate(zip(tm.image.size, (tm.ox, tm.oy))):
                    coords = [c.uv[axis] * size + offset for c in corners]
                    if tm.wrap:
                        bases = [p[axis] for p in original] if original is not None else None
                        values = _face_axis(coords, tm.wrap, bases)
                    else:
                        values = [round(x) for x in coords]
                    pixels.append([min(max(v, 0), 255) for v in values])
                points = list(zip(*pixels))
            uv = tuple(texcoord(point, old.uv[k] if same_texture else None)
                       for k, point in enumerate(points))
            control = control_for(flag, old)
        pad = old.pad if old is not None and old.kind == kind else (b"\0" if n == 3 else b"") + \
            (b"\0" if n == 3 and textured else b"")
        return Poly(kind, vs, colors, uv, control, pad)

    polys: list[Poly] = []
    deleted = 0
    for qi, old in enumerate(orig.polys):
        got = by_poly.get(qi)
        if not got:
            deleted += 1
            continue
        nc = KINDS[old.kind].corners
        corners: dict[int, Corner] = {}
        for tri in got:
            for c in tri:
                corners.setdefault(c.corner, c)
        if len(corners) < nc:
            # a quad that lost a triangle (e.g. Blender's Merge Vertices): keep the missing corner
            report.notes.append(f"part {pi}: polygon {qi} lost corner(s) {sorted(set(range(nc)) - set(corners))}; "
                                f"kept from the original")
            for k in range(nc):
                if k not in corners:
                    oc = old.corner_colors()[k]
                    corners[k] = Corner(part.bone, np.array(orig.vertices[old.v[k]][:3], float), oc[:3],
                                        got[0][0].uv, None, got[0][0].flag, pi, qi, k, old.v[k], oc[3], old.kind)
        cs = [corners[k] for k in range(nc)]
        if len({c.flag for c in cs}) > 1:
            cs = [dataclass_replace(c, flag=cs[0].flag) for c in cs]
        polys.append(make(cs, old))
    if deleted:
        report.notes.append(f"part {pi}: {deleted} polygons deleted (if that was not you: Blender's import "
                            f"option Merge Vertices drops faces that share all their corners with another)")
    polys += _quads([make(_reverse(tri), None) for tri in new_tris], verts)
    if new_tris:
        report.notes.append(f"part {pi}: {len(new_tris)} new triangles")
    if len(verts) > 255:
        # Replacement geometry need not retain the deleted model's vertices.
        # Keep ordinary edits/unchanged exports lossless; only reclaim slots
        # when the combined old/new table would exceed the byte index limit.
        used = sorted({v for p in polys for v in p.v})
        remap = {old: new for new, old in enumerate(used)}
        removed = len(verts) - len(used)
        verts = [verts[i] for i in used]
        polys = [dataclass_replace(p, v=tuple(remap[i] for i in p.v)) for p in polys]
        if len(verts) > 255:
            raise ImportError_(f"part {pi}: {len(verts)} used vertices; maximum is 255")
        report.notes.append(f"part {pi}: removed {removed} unused vertices to fit byte indices")
    out = Mesh(verts, polys, flags, texcoords, orig.head, orig.tail, orig.offset)
    out.sort()
    if len(verts) > nv0:
        report.notes.append(f"part {pi}: {len(verts) - nv0} new vertices")
    return out


QUAD_FOLD = surfaces.FOLD_COS
QUAD_SLIVER = 4.0                           # model units squared: below this a triangle has no plane to speak of


def _quads(tris: list[Poly], verts: list | None = None) -> list[Poly]:
    """New triangles (a, b, c) + (b, d, c) that share an edge, and agree on that edge's corners
    (colour, normal, texture coordinate) and texture setting, become one quad (a, b, c, d): the
    GPU draws a quad as exactly those two triangles, so the model is one polygon instead of two
    (the 424-polygon party budget) and its GPU packets smaller (g4 36 bytes, two g3 56). New
    geometry arrives as triangles (glTF has nothing else), so without this a re-modelled party
    member spent its budget twice as fast (T165).

    But the field engine decides whether to draw a quad from its first three corners alone
    (T220, seen in the emulator; docs/MODELS.md "the quads the engine drops"). So, given the
    part's vertices (`verts`): the larger triangle of a pair comes first, or a sliver whose
    screen area rounds to nothing takes the visible half with it (holes in the cast's foreheads
    at ordinary map scale, T224); and two triangles folded over an edge by more than 12 degrees
    stay two triangles, or on the silhouette the half facing away takes the half facing the
    camera. Without `verts` every pair is joined as before."""
    from ..battlemodel import _pair

    def plane(t) -> tuple[np.ndarray, float]:
        a, b, c = (np.array(verts[k[0]][:3], float) for k in t)
        n = np.cross(b - a, c - a)
        area = float(np.linalg.norm(n)) / 2
        return (n / (2 * area) if area > 0 else n), area

    def corners(p: Poly) -> tuple:
        cc = p.corner_colors()
        return tuple((p.v[k], cc[k], p.uv[k] if p.uv else None) for k in range(3))

    keyed = [(KINDS[p.kind].textured, p.control, corners(p), p) for p in tris]
    edges: dict[tuple, list[int]] = {}
    for i, (tex, ctl, t, _) in enumerate(keyed):
        for r in range(3):
            edges.setdefault((tex, ctl, t[(r + 1) % 3], t[(r + 2) % 3]), []).append(i)
    out: list[Poly | None] = [p for *_, p in keyed]
    gone: set[int] = set()
    for i, (tex, ctl, t2, p2) in enumerate(keyed):
        if i in gone:
            continue
        for r in range(3):
            x, y = t2[r], t2[(r + 2) % 3]
            mate = next((j for j in edges.get((tex, ctl, x, y), ()) if j != i and j not in gone), None)
            if mate is None:
                continue
            first, second = keyed[mate][2], t2
            if verts is not None:
                (n1, a1), (n2, a2) = plane(first), plane(second)
                if min(a1, a2) >= QUAD_SLIVER and float(n1 @ n2) < QUAD_FOLD:
                    continue                                # folded over this edge: two triangles
                if a2 > a1:
                    first, second = second, first           # the engine tests the first three corners
            quad = _pair(first, second)
            if quad is None:
                continue
            cols = tuple(c[1] for c in quad)
            gouraud = len(set(cols)) > 1 or KINDS[p2.kind].gouraud
            out[mate] = Poly(_kind(4, tex, gouraud), tuple(c[0] for c in quad), cols if gouraud else (cols[0],),
                             tuple(c[2] for c in quad) if tex else (), ctl, b"")
            out[i] = None
            gone |= {i, mate}
            break
    return [p for p in out if p is not None]


def dataclass_replace(c: Corner, **kw) -> Corner:
    from dataclasses import replace
    return replace(c, **kw)


def _reverse(tri: list[Corner]) -> list[Corner]:
    """glTF winds counter-clockwise; the PS1 data clockwise (gltf.corner_order)."""
    return [tri[0], tri[2], tri[1]]


def _vertex_of(c: Corner, orig: Mesh, pi: int) -> int | None:
    if c.part == pi and c.vertex is not None and c.vertex < len(orig.vertices):
        return c.vertex
    if c.part == pi and c.poly is not None and c.poly < len(orig.polys) and c.corner is not None:
        p = orig.polys[c.poly]
        if c.corner < len(p.v):
            return p.v[c.corner]
    return None


def import_view(view: View, g: Gltf, table: np.ndarray) -> tuple[dict[int, Mesh], Report]:
    """New meshes for the parts that changed."""
    tris, notes = read_corners(g, view)
    keep_bones = {int(b) for b in ((g.doc.get("extras") or {}).get("fs7_keep_bones") or ())}
    changed, report = import_corners(view, tris, table, keep_bones=keep_bones)
    report.notes[:0] = notes
    return changed, report


def import_corners(view: View, tris: list[list[Corner]], table: np.ndarray,
                   *, keep_bones: set[int] | tuple[int, ...] = ()) -> tuple[dict[int, Mesh], Report]:
    report = Report(view.name)
    keep = set(keep_bones)
    nb = len(view.bones)
    bone_parts: dict[int, list[int]] = {}
    for pi, p in enumerate(view.model.parts):
        bone_parts.setdefault(p.bone, []).append(pi)
    per_part: dict[int, list[list[Corner]]] = {pi: [] for pi in range(len(view.model.parts))}
    for tri in tris:
        for c in tri:
            if c.bone >= nb:
                raise ImportError_(f"{view.name}: skinned to bone {c.bone}, the model has {nb}")
        pi = tri[0].part
        bone = tri[0].bone
        if pi is None or pi >= len(view.model.parts) or view.model.parts[pi].bone != bone:
            if bone not in bone_parts:
                raise ImportError_(f"{view.name}: triangles on bone{bone:02d}, which has no part "
                                   f"(parts can't be added yet)")
            pi = bone_parts[bone][0]
            for c in tri:      # its ids belong to another part: treat it as new geometry
                c.part, c.poly, c.corner, c.vertex, c.nidx, c.kind = pi, None, None, None, None, None
        for c in tri:
            if c.bone != bone:
                raise ImportError_(f"{view.name}: a triangle spans bones {bone} and {c.bone}; "
                                   f"weight each face's corners to one bone")
        per_part[pi].append(tri)
    changed: dict[int, Mesh] = {}
    for pi, ptris in per_part.items():
        if not ptris and view.model.parts[pi].bone in keep:
            continue
        orig = view.file.meshes[view.model.parts[pi].mesh]
        mesh = rebuild_part(view, pi, ptris, table, report)
        if _mesh_bytes(mesh) != _mesh_bytes(orig):
            mesh.polys = surfaces.stable_polys(mesh.polys, mesh.vertices, table)
            mesh.sort()
            changed[pi] = mesh
            report.changed.append(pi)
            report.packets += mesh.buffer_size - orig.buffer_size
    return changed, report


def apply_meshes(mf: ModelFile, model_index: int, changed: dict[int, Mesh]) -> None:
    """Point the model's parts at their new meshes (a mesh other parts share is copied)."""
    uses: dict[int, int] = {}
    for m in mf.models:
        for p in m.parts:
            uses[p.mesh] = uses.get(p.mesh, 0) + 1
    model = mf.models[model_index]
    for pi, mesh in sorted(changed.items()):
        part = model.parts[pi]
        if uses[part.mesh] > 1:
            uses[part.mesh] -= 1
            mf.meshes.append(mesh)
            part.mesh = len(mf.meshes) - 1
            uses[part.mesh] = 1
        else:
            mf.meshes[part.mesh] = mesh


def reshare_meshes(orig: ModelFile, mf: ModelFile) -> int:
    """Store a mesh block once again where FF7 shared it and the import gave every sharer the same bytes
    (T564): the copies of one NPC in a BSX (the farm's seven chickens) share their parts' meshes in FF7,
    `apply_meshes` copies a shared mesh per model, and the field engine lights a shared mesh once, with
    one model's lights: un-shared, each copy shows its own header light (the farm's four pens came out
    yellow, red, green and blue). Only parts whose FF7 meshes were the same block are joined, and only
    when their new meshes are byte for byte equal. Returns the number of mesh blocks dropped."""
    if len(orig.models) != len(mf.models):
        return 0
    before = {p.mesh for m in mf.models for p in m.parts}
    first: dict[tuple[int, bytes], int] = {}
    for om, m in zip(orig.models, mf.models):
        if len(om.parts) != len(m.parts):
            continue
        for op, p in zip(om.parts, m.parts):
            key = (op.mesh, _mesh_bytes(mf.meshes[p.mesh]))
            p.mesh = first.setdefault(key, p.mesh)
    gone = before - {p.mesh for m in mf.models for p in m.parts}
    if not gone:
        return 0
    keep = [i for i in range(len(mf.meshes)) if i not in gone]
    remap = {old: new for new, old in enumerate(keep)}
    for m in mf.models:
        for p in m.parts:
            p.mesh = remap[p.mesh]
    mf.meshes = [mf.meshes[i] for i in keep]
    return len(gone)


# -- textures --------------------------------------------------------------------

def _rgba(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGBA"), dtype=np.int32)


def _quantise(img: np.ndarray, palette: list[int]) -> np.ndarray:
    """Nearest palette index per pixel; transparent pixels take the 0x0000 entry."""
    from ..tim import to_rgba
    pal = np.array([to_rgba(c) for c in palette], dtype=np.int32)
    opaque = pal[:, 3] > 0
    flat = img.reshape(-1, 4)
    d = ((flat[:, None, :3] - pal[None, :, :3]) ** 2).sum(-1)
    d[:, ~opaque] = 1 << 30
    idx = np.argmin(d, axis=1)
    clear = [i for i, c in enumerate(palette) if c == 0]
    if clear:
        idx[flat[:, 3] < 128] = clear[0]
    return idx.reshape(img.shape[:2])


def edited_images(g: Gltf, view: View) -> dict[int, Image.Image]:
    """flag -> the material's image, where it differs from the export."""
    d = g.doc
    out = {}
    flag_by_name = {tm.name: flag for flag, tm in view.texmaps.items()}
    for mat in d.get("materials", []):
        tex = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        flag = (mat.get("extras") or {}).get("fs7_flag", flag_by_name.get(_base_name(mat.get("name", ""))))
        if tex is None or flag is None or flag not in view.texmaps or view.texmaps[flag].image is None:
            continue
        src = d["textures"][tex["index"]].get("source")
        if src is None:
            continue
        img = Image.open(io.BytesIO(g.image_bytes(src)))
        orig = view.texmaps[flag].image
        if img.size != orig.size:
            raise ImportError_(f"{view.name}: texture {mat.get('name')!r} is {img.size[0]}x{img.size[1]}, "
                               f"must stay {orig.size[0]}x{orig.size[1]}")
        a, b = _rgba(img), _rgba(orig)
        same = ((a[..., 3] < 128) == (b[..., 3] < 128)) & ((np.abs(a - b)[..., :3].max(-1) <= 4) | (b[..., 3] < 128))
        if not same.all():
            out[flag] = img
    return out


def write_vram_texture(mf: ModelFile, tm: TexMap, flag: int, img: Image.Image) -> None:
    f = flag_fields(flag)
    x, y, w, h = tm.rect
    tex = next(t for t in mf.textures if (t.x, t.y, t.w, t.h) == tm.rect)
    cx, cy = f["clut"]
    ncol = 16 if f["bpp"] == 4 else 256
    clut_tex = next(t for t in mf.textures if t.y == cy and t.x <= cx < t.x + t.w)
    words = np.frombuffer(clut_tex.data, dtype="<u2")
    palette = [int(c) for c in words[cx - clut_tex.x:cx - clut_tex.x + ncol]]
    idx = _quantise(_rgba(img), palette)
    if f["bpp"] == 4:
        q = idx.reshape(h, w, 4).astype(np.uint16)
        data = q[..., 0] | q[..., 1] << 4 | q[..., 2] << 8 | q[..., 3] << 12
    else:
        q = idx.reshape(h, w, 2).astype(np.uint16)
        data = q[..., 0] | q[..., 1] << 8
    tex.data = data.astype("<u2").tobytes()


def write_tdb_image(tdb_raw: bytearray, index: int, palette: int, img: Image.Image) -> None:
    import struct
    from .scene import Tdb
    _, _, _, io_, po = Tdb(bytes(tdb_raw)).header
    pal = [struct.unpack_from("<H", tdb_raw, po + 32 * palette + 2 * k)[0] for k in range(16)]
    idx = _quantise(_rgba(img), pal).reshape(-1)
    packed = bytes(int(idx[i]) | int(idx[i + 1]) << 4 for i in range(0, TDB_SIZE * TDB_SIZE, 2))
    tdb_raw[io_ + 512 * index:io_ + 512 * (index + 1)] = packed


# -- whole imports -----------------------------------------------------------------

@dataclass
class Result:
    files: dict[str, bytes]           # FIELD/X -> new decompressed bytes
    reports: list[Report]
    refits: dict[str, proportions.Refit] = field(default_factory=dict)   # model name -> its refit (new lengths)


def file_lengths(view: View, g: Gltf) -> tuple[dict[int, int], list[str]]:
    """The bones whose length the glTF changes (T145), checked against the limits
    (ImportError_ beyond them), and warnings."""
    found, warn = proportions.gltf_lengths(g.doc, view.bones)
    changed = {b: ln for b, ln in found.items() if ln != view.bones[b][0]}
    if not changed:
        return {}, []
    bad = proportions.length_problems(proportions.Body.of(view.file, view.model), view.rest_pose(), changed)
    if bad:
        raise ImportError_(f"{view.name}: bone lengths out of bounds: " + "; ".join(bad[:4])
                           + (f" (+{len(bad) - 4} more)" if len(bad) > 4 else ""))
    return changed, warn


def _animation_sources(lib: Library, sources: list[Path]) -> list[tuple[Path, Gltf]]:
    """A single-map preview uses the same adjacent BCX source as a full build.

    Explicitly supplied party sources take precedence. This is only enabled by
    map_only metadata; ordinary mesh imports retain their existing behavior.
    """
    from .animation_import import selection
    inputs = [(src, Gltf(src)) for src in sorted(sources)]
    explicit = {target_of(src.stem) for src in sources}
    companions = {}
    for src, g in inputs:
        spec = selection(g.doc)
        if not spec or not spec.get('map_only', False):
            continue
        view = template(lib, src.stem, map_only=True)
        party = PARTY_FILES[view.character]
        if (f'FIELD/{party}.BCX', 0) in explicit:
            continue
        found = [p for p in src.parent.iterdir()
                 if p.stem.upper() == party and p.suffix.lower() in ('.glb', '.gltf')]
        if len(found) > 1:
            raise ImportError_(f'{src.name}: multiple adjacent {party} sources; keep one')
        if found:
            previous = companions.setdefault(party, found[0])
            if previous.resolve() != found[0].resolve():
                raise ImportError_(f'{party}: conflicting adjacent party sources; supply one explicitly')
    return sorted(inputs + [(p, Gltf(p.resolve())) for p in companions.values()], key=lambda item: item[0])


def import_all(lib: Library, sources: list[Path], party_maps: list[str] | None = None,
               lengths: bool = True) -> Result:
    """Apply glTF files (named after their target) to the disc's models; also
    raises every BSX's runtime buffer when a party model needs more, and
    (T145) refits the hip height of every animation a model with new bone
    lengths plays (`proportions`; a party member's: in every BSX it is on).
    `party_maps` limits that to some BSX files (["FIELD/MD1STIN.BSX"]; [] =
    none): previews and `fs7 model try` only visit one map, and the full
    sweep recompresses ~700 files. `lengths=False`: FF7's bone lengths (the
    mesh-only import of before T145). Explicit map_only animation files also load
    an adjacent party BCX glTF, when present and not already supplied, so previews
    and per-file validation use the same final rig as the full build."""
    files: dict[str, ModelFile] = {}
    face_maps: dict[str, bytes] = {}
    reports = []
    tdb: bytearray | None = None
    party_growth: dict[int, int] = {}
    party_refit: dict[int, proportions.Refit] = {}
    refits: dict[str, proportions.Refit] = {}
    from .animation_import import import_field, selection
    map_clips = []
    for src, g in _animation_sources(lib, sources):
        spec = selection(g.doc)
        if spec and spec.get('map_only', False):
            template(lib, src.stem, map_only=True)  # Validate the target before any import.
            map_clips.append((src, g))
            continue
        view = template(lib, src.stem)
        face = face_binding(lib, view, g)
        new_lengths, warn = file_lengths(view, g) if lengths else ({}, [])
        old_body = proportions.Body.of(view.file, view.model) if new_lengths else None
        changed, report = import_view(view, g, lib.normals)
        report.notes += warn
        path = view.source
        mf = files.setdefault(path, lib.model_file(path))
        if face is not None:
            map_face_binding(lib, view, face, face_maps)
            model = mf.models[view.index]
            previous = model.face
            model.header = bytes([face]) + model.header[1:]
            report.notes.append(f"FIELD.TDB face binding {previous} -> {face}")
        gltf_light = (g.doc.get("extras") or {}).get("fs7_light")
        if gltf_light is not None:
            if not path.endswith(".BSX"):
                raise ImportError_(f"{view.name}: extras.fs7_light requires a BSX map model")
            if not isinstance(gltf_light, dict):
                raise ImportError_(f"{view.name}: extras.fs7_light must be an object")
            model = mf.models[view.index]
            model.header = patch_header_light(model.header, gltf_light, f"{view.name} extras.fs7_light")
            report.notes.append("BSX header light overridden by extras.fs7_light")
        if changed:
            apply_meshes(mf, view.index, changed)
            # runtime buffers only ever grow (a larger one is harmless)
            if path.endswith(".BSX"):
                mf.buffer += max(0, 2 * report.packets)
            elif report.packets > 0:
                party_growth[view.character] = 2 * report.packets
        if new_lengths:
            model = mf.models[view.index]
            report.lengths = {f"bone{b:02d}": (model.bones[b][0], ln) for b, ln in sorted(new_lengths.items())}
            model.bones = [(new_lengths.get(b, ln), p, f) for b, (ln, p, f) in enumerate(model.bones)]
            refit = proportions.Refit(old_body, proportions.Body.of(mf, model))
            refit.stats["rest"] = int(refit.lift(view.animations[0])[0]) if view.animations else 0
            if proportions.refit_file(mf, [view.index], refit):
                refit.stats["files"] += 1
            refits[view.name] = refit
            report.root = refit.stats
            if path.endswith(".BCX"):
                party_refit[view.character] = refit
        try:
            report.animations = import_field(view, mf, g)
        except ValueError as e:
            raise ImportError_(f"{view.name}: animation import: {e}") from e
        for flag, img in edited_images(g, view).items():
            tm = view.texmaps[flag]
            if tm.wrap:
                if tdb is None:
                    tdb = bytearray(lib.tdb.raw)
                pair = lib.tdb.images_for(view.face)
                write_tdb_image(tdb, pair[flag & 0x3F], lib.tdb.palette_for(view.face), img)
                report.textures.append(f"{tm.name} (FIELD.TDB face {view.face})")
            else:
                write_vram_texture(mf, tm, flag, img)
                report.textures.append(tm.name)
        reports.append(report)
    if party_growth or party_refit:
        selected_maps = None if party_maps is None else sorted(set(party_maps) |
                            {target_of(src.stem)[0] for src, _ in map_clips})
        _party_maps(lib, files, party_growth, party_refit, reports, selected_maps)
    # A party map View combines BCX bones/own clips with BSX-only extra slots.
    # Apply authored extras last, against the final BCX rig and refitted BSX.
    # Explicit map_only files never import their reference mesh or face images.
    current_files = {**lib.overrides, **{path: mf.build() for path, mf in files.items()}} if map_clips else {}
    for src, g in map_clips:
        current = Library(lib.disc, overrides=current_files)
        view = template(current, src.stem, map_only=True)
        if any('face_override' in n.get('extras', {}).get('fs7', {}) for n in g.doc.get('nodes', [])):
            raise ImportError_(f'{view.name}: map_only cannot change face bindings')
        changed_lengths, _ = file_lengths(view, g)
        if changed_lengths:
            raise ImportError_(f'{view.name}: map_only rig differs from the final BCX; export that rig first')
        mf = files.setdefault(view.source, current.model_file(view.source))
        report = Report(view.name, notes=['map_only: reference geometry and textures are not imported'])
        try:
            report.animations = import_field(view, mf, g)
        except ValueError as e:
            raise ImportError_(f'{view.name}: animation import: {e}') from e
        reports.append(report)
        current_files[view.source] = mf.build()
    for path, mf in files.items():
        if path.endswith(".BSX"):        # the file as it was (lib.model_file is the one edited above)
            orig = (ModelFile.parse(lib.overrides[path]) if path in lib.overrides
                    else ModelFile.from_file(lib.disc.read(path)))
            reshare_meshes(orig, mf)
    out = {path: mf.build() for path, mf in files.items()}
    out.update(face_maps)
    if tdb is not None:
        out["FIELD/FIELD.TDB"] = bytes(tdb)
    return Result(out, reports, refits)


def load_lights(path: Path) -> dict[str, dict]:
    """Read `mod/models/field/lights.toml`: `[model.<MAP>-<NN>]` tables overriding a BSX model header's
    ambient `global` RGB, directional light colours (`color0`..`color2`), or directions (`dir0`..`dir2`)."""
    if not path.exists():
        return {}
    raw = tomllib.loads(path.read_text())
    models = raw.get("model", {})
    if not isinstance(models, dict):
        raise ImportError_(f"{path.name}: [model] must be a table of <MAP>-<NN> entries")
    out: dict[str, dict] = {}
    for key, spec in models.items():
        if not isinstance(spec, dict):
            raise ImportError_(f"{path.name}: [model.{key}] must be a table")
        path_bsx, _ = target_of(key)
        if not path_bsx.endswith(".BSX"):
            raise ImportError_(f"{path.name}: {key} is a party BCX; header lights belong to BSX map models")
        _validate_light_spec(spec, f"{path.name} [model.{key}]")
        out[key.upper()] = dict(spec)
    return out


def _validate_light_spec(spec: dict, where: str) -> None:
    allowed = set(_LIGHT_COLORS) | set(_LIGHT_DIRS)
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise ImportError_(f"{where}: unknown light field(s) {', '.join(unknown)}")
    for k in _LIGHT_COLORS:
        if k in spec:
            v = spec[k]
            if not (isinstance(v, (list, tuple)) and len(v) == 3
                    and all(type(x) is int and 0 <= x <= 255 for x in v)):
                raise ImportError_(f"{where}: {k} must be 3 integers in 0..255")
    for k in _LIGHT_DIRS:
        if k in spec:
            v = spec[k]
            if not (isinstance(v, (list, tuple)) and len(v) == 3
                    and all(type(x) is int and -32768 <= x <= 32767 for x in v)):
                raise ImportError_(f"{where}: {k} must be 3 signed 16-bit integers")


def patch_header_light(header: bytes, spec: dict, where: str = "BSX model") -> bytes:
    """Return a copy of a 48-byte BSX model header with the requested light fields replaced."""
    if len(header) != BSX_MODEL:
        raise ImportError_(f"{where}: expected {BSX_MODEL}-byte BSX model header, got {len(header)}")
    _validate_light_spec(spec, where)
    h = bytearray(header)
    for k, off in _LIGHT_COLORS.items():
        if k in spec:
            h[off:off + 3] = bytes(spec[k])
    for k, off in _LIGHT_DIRS.items():
        if k in spec:
            struct.pack_into("<3h", h, off, *spec[k])
    return bytes(h)


def apply_lights(lib: Library, result: Result, lights: dict[str, dict]) -> None:
    """Apply BSX model header light overrides (`lights.toml`) to `result.files` (T574)."""
    if not lights:
        return
    by_path: dict[str, list[tuple[int, str, dict]]] = {}
    for name, spec in sorted(lights.items()):
        path, idx = target_of(name)
        if not path.endswith(".BSX"):
            raise ImportError_(f"{name}: header lights belong to BSX map models, not BCX")
        by_path.setdefault(path, []).append((idx, name, spec))
    notes = []
    for path, items in sorted(by_path.items()):
        mf = ModelFile.parse(result.files[path]) if path in result.files else lib.model_file(path)
        changed = False
        for idx, name, spec in items:
            if idx >= len(mf.models):
                raise ImportError_(f"{name}: {path} has {len(mf.models)} models")
            model = mf.models[idx]
            patched = patch_header_light(model.header, spec, name)
            if patched != model.header:
                model.header = patched
                changed = True
                desc = ", ".join(f"{k}={tuple(spec[k])}" for k in sorted(spec))
                notes.append(f"{name} ({desc})")
        if changed:
            result.files[path] = mf.build()
    if notes:
        result.reports.append(Report(LIGHTS_REPORT, notes=notes))


def _party_maps(lib: Library, files: dict[str, ModelFile], growth: dict[int, int],
                refits: dict[int, proportions.Refit], reports: list[Report], only: list[str] | None = None) -> None:
    """Every BSX a changed party model is on: its runtime buffer raised by the model's
    growth, the party member's map animations refitted to its new bone lengths."""
    n = 0
    paths = [e.path for e in lib.disc.iso.entries()] if only is None else list(only)
    for path in paths:
        if not (path.startswith("FIELD/") and path.endswith(".BSX")):
            continue
        try:
            mf = files.get(path) or lib.model_file(path)
        except ValueError:
            continue        # 1-sector stubs
        extra = sum(growth.get(m.character, 0) for m in mf.models)
        if extra:
            mf.buffer += extra
            files[path] = mf
            n += 1
        for c, refit in refits.items():
            targets = [i for i, m in enumerate(mf.models) if m.character == c]
            if targets and proportions.refit_file(mf, targets, refit):
                refit.stats["files"] += 1
                files[path] = mf
    if growth:
        reports.append(Report(PARTY_BUFFERS, notes=[f"runtime buffer raised in {n} maps"]))
