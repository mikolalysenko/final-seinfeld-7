"""Recipe-side helper (T168): FF7's native textured eyes and mouth on a sculpted head.

Mikola's direction: native FF7 eyes on every head, not geometry eyes. T167 makes the kit
keep the slot's textured head polygons (field FIELD.TDB `eye`/`mouth` materials; battle
`ff7_tex_palN` rows) with their UVs and materials (`Kit.native_material`). A recipe keeps
those polygons when it removes FF7's head, and this moves them onto its sculpted face:
each group (eyes, mouth) is scaled and placed at the recipe's targets, then every corner is
pushed onto the sculpted skin along +z, a few millimetres in front of it.
"""
import numpy as np

from fs7.modelkit import sculpt as S


def native(k, bone) -> np.ndarray:
    """The slot's textured polygons on `bone` (role or number)."""
    return k.bones(bone) & (np.asarray(k.native_material, object) != "")


def skin_surface(elements, origin, scale=1.0, offset=(0, 0, 0)) -> np.ndarray:
    """The sculpted skin as world triangles, placed as Kit.sculpt places it (model axes)."""
    t = S.mesh(elements, None, None)
    return np.asarray(origin) + t * scale + np.asarray(offset, float)


def _surface_z(tris: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Front-most z of the triangles under each (x, y); nan where none is."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    v0 = (b - a)[:, :2]
    v1 = (c - a)[:, :2]
    den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    ok = np.abs(den) > 1e-12
    out = np.full(len(xy), np.nan)
    for i, p in enumerate(xy):
        v2 = p - a[:, :2]
        u = (v2[:, 0] * v1[:, 1] - v2[:, 1] * v1[:, 0]) / np.where(ok, den, 1)
        w = (v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0]) / np.where(ok, den, 1)
        inside = ok & (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6)
        if inside.any():
            z = a[inside, 2] + u[inside] * (b - a)[inside, 2] + w[inside] * (c - a)[inside, 2]
            out[i] = z.max()
    return out


def groups(k, sel: np.ndarray, low_eyes: bool = False) -> dict[str, np.ndarray]:
    """Split the textured face into eyes and mouth: by material on the field (eye, mouth),
    by height in battle (the upper cluster is the eyes)."""
    mats = np.asarray(k.native_material, object)
    idx = np.flatnonzero(sel)
    names = set(mats[idx])
    if {"eye", "mouth"} & names:
        return {"eyes": idx[mats[idx] == "eye"], "mouth": idx[mats[idx] == "mouth"]}
    y = k.pos[idx].mean(1)[:, 1]
    if len(idx) < 2 or np.ptp(y) < 1e-3:
        return {"eyes": idx, "mouth": idx[:0]}
    cut = (y.min() + y.max()) / 2
    if low_eyes:                       # a slot whose eye texture is the lower cluster (HICLOUD)
        return {"eyes": idx[y < cut], "mouth": idx[y >= cut]}
    return {"eyes": idx[y >= cut], "mouth": idx[y < cut]}


def fit(k, sel_idx: np.ndarray, centre, width: float, skin: np.ndarray, lift: float = .003) -> None:
    """Scale the polygons `sel_idx` to `width` (x extent) about their centre, move that centre
    to `centre` (world), and push each corner onto the skin's front surface plus `lift`."""
    if not len(sel_idx):
        return
    p = k.pos[sel_idx].reshape(-1, 3)
    lo, hi = p.min(0), p.max(0)
    c0 = (lo + hi) / 2
    s = width / max(hi[0] - lo[0], 1e-6)
    q = np.asarray(centre, float) + (p - c0) * s
    z = _surface_z(skin, q[:, :2])
    q[:, 2] = np.where(np.isnan(z), q[:, 2], z + lift)
    k.pos[sel_idx] = q.reshape(-1, 3, 3)


def place_face(k, head, skin: np.ndarray, eyes, eye_width: float, mouth=None, mouth_width: float | None = None,
               keep=None, low_eyes: bool = False) -> dict:
    """Keep the head's native textured polygons (or those of `keep`, a mask choosing a crop),
    put the eyes at `eyes` (world) `eye_width` wide and the mouth at `mouth`."""
    sel = native(k, head) if keep is None else keep
    g = groups(k, sel, low_eyes)
    fit(k, g["eyes"], eyes, eye_width, skin)
    if mouth is not None and len(g["mouth"]):
        fit(k, g["mouth"], mouth, mouth_width or eye_width * .45, skin)
    else:
        k.remove(np.isin(np.arange(len(k.pos)), g["mouth"]))
    return {name: len(v) for name, v in g.items()}


def sculpt_head(k, groups, scale: float, offset=(0, 0, 0), eyes=(.162, .11, .12), mouth=(.078, .11, .05),
                native_sel=None, bone="head", whole=None, low_eyes: bool = False) -> dict:
    """Sculpt a head (its "eyes"/"pupils" groups dropped: the slot's native textured eyes take
    their place) and fit the native face onto it. `eyes`/`mouth` are (y, z, width) in the head's
    unsculpted units (the same numbers as the recipe's head(), before `scale`). `whole` = (y, z, width):
    a slot whose textured polygons are its whole face (HICLOUD) is fitted as one piece there, since
    the texture already places the eyes and mouth within it."""
    keep = native(k, bone) if native_sel is None else native_sel
    kept = [g for g in groups if g.name not in ("eyes", "pupils")]
    counts = k.sculpt(bone, kept, scale=scale, offset=offset)
    o = k.ref.joint(k.roles[bone] if isinstance(bone, str) else bone)
    off = np.asarray(offset, float)
    skin = skin_surface(kept[0].elements, o, scale, off)
    at = lambda y, z: o + np.array([0, y, z]) * scale + off
    if whole is not None:
        idx = np.flatnonzero(keep)
        fit(k, idx, at(whole[0], whole[1]), whole[2] * scale, skin)
        counts["native face"] = {"whole": len(idx)}
        return counts
    counts["native face"] = place_face(k, bone, skin, eyes=at(eyes[0], eyes[1]), eye_width=eyes[2] * scale,
                                       mouth=at(mouth[0], mouth[1]) if mouth else None,
                                       mouth_width=mouth[2] * scale if mouth else None, keep=keep,
                                       low_eyes=low_eyes)
    return counts
