"""Finish the named ensemble's field heads after running the NPC kit and intake.

Run with a directory of the unmodified intake GLBs and a destination directory.
Each map keeps its own skeleton and clips. Bob's alternate rig takes the face
panels from his primary rig; both use his primary map's FIELD.TDB bank.
"""

import argparse
import copy
from pathlib import Path

import numpy as np
from npc_native_faces import front_surface

from fs7 import intake
from fs7.fieldmodel.cast import COSTUMES
from fs7.fieldmodel.gltf import ELEMENT_ARRAY_BUFFER, FLOAT, USHORT, Gltf, Writer

SUBJECTS = {
    "babs",
    "bania",
    "bob",
    "bookman",
    "jimmy",
    "kruger",
    "lippman",
    "lloyd",
    "mr-pitt",
    "mr-wilhelm",
    "mulva",
    "ping",
    "president-vandelay",
    "sid-fields",
    "sue-ellen",
    "whatley",
}
FRINGE = {"lippman", "kruger", "president-vandelay", "mr-wilhelm"}
SKIN = {"ping": (232, 190, 150), "mr-wilhelm": (236, 166, 136), "president-vandelay": (236, 160, 130)}
# Minimum extra clearance measured on the decoded FF7 packets from the front
# and both three-quarter views. The PS1 depth-sorts an entire cheek packet.
EYE_LIFT = {
    "ZACK": 0.005,
    "ZACK-NOSWORD": 0.005,
    "ZACK-SWORD": 0.005,
    "RENO": 0.020,
    "RENO-B": 0.030,
    "HEIDEGGER": 0.005,
    "PALMER": 0.010,
    "REEVE": 0.005,
    "DYNE": 0.010,
    "RUFUS": 0.030,
    "STANIV": 0.005,
    "SHAKE": 0.020,
    "CHEKHOV": 0.010,
    "HOJO-YOUNG": 0.010,
}
LIPS = {"mulva": (190, 90, 90), "sue-ellen": (200, 40, 50)}
WEIGHTS = np.array([(i, j, 8 - i - j) for i in range(9) for j in range(9 - i)]) / 8


def read_head(g):
    mesh = next(i for i, m in enumerate(g.doc["meshes"]) if m["name"] == "part03")
    result = []
    for prim in g.doc["meshes"][mesh]["primitives"]:
        attrs = {k: g.accessor(v).copy() for k, v in prim["attributes"].items()}
        indices = g.accessor(prim["indices"]).astype(int).reshape(-1, 3)
        result.append((g.doc["materials"][prim["material"]]["name"], attrs, indices))
    return mesh, result


def normals_at_corners(pos, indices, rgb, original):
    """Average by area within each material. Retain part of the original facet."""
    tri = pos[indices]
    face = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    _, weld = np.unique(np.column_stack((np.round(pos, 6), rgb)), axis=0, return_inverse=True)
    summed = np.zeros((int(weld.max()) + 1, 3))
    np.add.at(summed, weld[indices].ravel(), np.repeat(face, 3, axis=0))
    smooth = summed[weld]
    smooth /= np.maximum(np.linalg.norm(smooth, axis=1)[:, None], 1e-10)
    normal = 0.72 * smooth + 0.28 * original
    return normal / np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-10)


def head_shape(a, ix, subject):
    p = a["POSITION"]
    rgb = np.rint(255 * intake.linear_to_srgb(a["COLOR_0"])).astype(int)
    skin = (rgb == SKIN.get(subject, (236, 182, 144))).all(1)
    lips = (rgb == LIPS.get(subject, (150, 72, 62))).all(1)
    assert skin[ix].all(axis=1).sum() == 70 and lips[ix].all(axis=1).sum() == 2
    # Hair is the largest remaining colour group. Ignore separate eyebrows, lip and eyes.
    colours, counts = np.unique(rgb[~skin & ~lips], axis=0, return_counts=True)
    hair = (rgb == colours[counts.argmax()]).all(1)
    lo, hi = p[skin].min(0), p[skin].max(0)
    height = hi[1] - lo[1]
    relative_y = (p[:, 1] - lo[1]) / height
    if subject in FRINGE:
        # The original fringe was a ring wider than the cranium: its ends
        # projected like ears. Bring its temples onto the sides of the skull.
        if subject == "president-vandelay":
            hair &= relative_y > 0.52  # preserve the president's moustache
        p[hair, 0] *= 0.77
        p[hair, 2] -= 0.009
    else:
        # The decimated head protruded through its cap at the crown and temples.
        crown = np.clip((relative_y[skin] - 0.69) / 0.31, 0, 1)
        p[skin, 1] -= 0.115 * height * crown**1.25
        p[skin, 0] *= 1 - 0.10 * crown
        p[hair, 1] += 0.016 * height * np.clip((relative_y[hair] - 0.64) / 0.36, 0, 1)
    surface = p[ix[skin[ix].all(axis=1)]]
    # The original lip was one almost horizontal triangle emitted twice with
    # opposite winding. Give the existing two front-facing triangles a bow.
    lip_tri = ix[lips[ix].all(1)]
    if len(np.unique(lip_tri)) != 6:
        raise ValueError("Expected six separately authored lip corners")
    xy = p[lip_tri].reshape(-1, 3)
    cx, cy = 0.5 * (xy.max(0) + xy.min(0))[:2]
    w = 0.125 * (hi[0] - lo[0])
    outline = np.array([(cx - w, cy + 0.001), (cx, cy - 0.012), (cx + w, cy + 0.001), (cx, cy + 0.004)])
    z = front_surface(surface, outline)
    if not np.isfinite(z).all():
        raise ValueError("The resting mouth extends past the face")
    lip = np.column_stack((outline, z + 0.005))
    p[lip_tri] = lip[[[0, 1, 3], [3, 1, 2]]]
    normal = normals_at_corners(p, ix, rgb, a["NORMAL"])
    normal[lips] = [0, 0, 1]
    a["NORMAL"] = normal
    # Low-contrast ambient paint leaves directional lighting to the map.
    # Lift the forehead and crown, cool the neck and the underside of the hair.
    y = np.clip((p[:, 1] - lo[1]) / height, 0, 1)
    light = 0.88 + 0.085 * y + 0.055 * np.maximum(0, normal @ np.array([-0.34, 0.70, 0.63]))
    painted = rgb * light[:, None]
    painted[skin, 0] += 4 * y[skin]
    painted[skin, 2] += 4 * (1 - y[skin])
    painted[hair] += (1.5 + 4.5 * y[hair])[:, None]
    a["COLOR_0"] = intake.srgb_to_linear(np.clip(painted / 255, 0, 1))
    return surface


def fit_panel(a, ix, surface, material, eye_lift=0):
    """Fit to the final decimated skull, with clearance through triangle interiors."""
    p = a["POSITION"]
    # Centre-seam coordinates often round just to one side of X=0 on both
    # eyes. The UV bank identifies each complete triangle unambiguously.
    banks = np.floor(a["TEXCOORD_0"][:, 0]).astype(int)
    groups = [banks == b for b in np.unique(banks)] if material == "eye" else [np.ones(len(p), bool)]
    # Several source decals compressed the whole 32-row expression into
    # a very thin band. Recover its height before fitting it to the temple.
    if material == "eye":
        low, high = p[:, 1].min(), p[:, 1].max()
        height = high - low
        centre = 0.5 * (low + high)
        p[:, 1] = centre + (p[:, 1] - centre) * np.clip(0.135 / height, 1, 1.65)
    for group in groups:
        tris = ix[group[ix].all(1)]
        if not len(tris):
            continue
        z = front_surface(surface, p[group, :2])
        if not np.isfinite(z).all():
            raise ValueError("Expression panel extends past the face")
        p[group, 2] = z
        samples = (WEIGHTS @ p[tris]).reshape(-1, 3)
        gap = np.nanmax(front_surface(surface, samples[:, :2]) - samples[:, 2])
        p[group, 2] += max(0, gap) + (0.004 + eye_lift if material == "eye" else 0.007)
    # The skin supplies variation underneath the transparent texels. A red
    # vertex from the FF7 donor would permanently tint one corner of an eye.
    a["COLOR_0"][:] = 1
    a["NORMAL"] = normals_at_corners(p, ix, a["COLOR_0"], a["NORMAL"])


def borrow_bob_face(g, w, donor):
    """Translate Bob's whole authored head onto the second rig's neck pivot."""
    _, head = read_head(donor)
    _, target = read_head(g)
    _, body, _ = next(item for item in head if item[0] == "vertex colour")
    _, old, _ = target[0]

    def skin_minimum(attrs):
        rgb = np.rint(intake.linear_to_srgb(attrs["COLOR_0"]) * 255)
        return attrs["POSITION"][(rgb == [236, 182, 144]).all(1)].min(0)

    offset = skin_minimum(old) - skin_minimum(body)
    for _, attrs, _ in head:
        attrs["POSITION"] += offset
        attrs["JOINTS_0"][:] = old["JOINTS_0"][0]
    if w.doc.get("images") or w.doc.get("textures"):
        raise ValueError("Expected Bob’s untextured alternate")
    for key in ("images", "textures", "samplers"):
        w.doc[key] = copy.deepcopy(donor.doc[key])
    for img in w.doc["images"]:
        img["bufferView"] = w.view(donor.view_bytes(img["bufferView"]))
    # Preserve the existing vertex-colour material's index on all body parts.
    w.doc["materials"].extend(
        copy.deepcopy([m for m in donor.doc["materials"] if m["name"] != "vertex colour"])
    )
    w.doc["nodes"][0]["extras"]["fs7"]["face_override"] = 21
    return head


def seat_babs_head(g, w):
    """Join the dough head to the tapered upper body on the same moving bone."""
    i = next(i for i, m in enumerate(g.doc["meshes"]) if m["name"] == "part02")
    (prim,) = g.doc["meshes"][i]["primitives"]
    attrs = prim["attributes"]
    p = g.accessor(attrs["POSITION"]).copy()
    colours = np.rint(intake.linear_to_srgb(g.accessor(attrs["COLOR_0"])) * 255)
    ix = g.accessor(prim["indices"]).astype(int).reshape(-1, 3)
    skin = (colours == [236, 222, 196]).all(1)
    hair = (colours == [214, 196, 150]).all(1)
    eye = (colours == [30, 26, 30]).all(1)
    sculpt = skin | hair | eye
    if not (p[sculpt, 1].min() > 7 and p[sculpt, 2].mean() > 3):
        raise ValueError("Expected the original elevated Babs head")
    p[sculpt] -= [0, 0.45, 0.40]
    # Carry a warm dough tone from the torso into the underside of the jaw.
    neck = (colours == [75, 30, 20]).all(1) & (p[:, 1] > 5.5)
    blend = np.clip((p[neck, 1] - 5.5) / 1.6, 0, 1)[:, None]
    colours[neck] = (1 - blend) * colours[neck] + blend * [189, 153, 109]
    p[neck, 1] -= np.maximum(0, p[neck, 1] - 7.3) * 0.6
    normal = normals_at_corners(p, ix, colours, g.accessor(attrs["NORMAL"]))
    light = 0.86 + 0.14 * np.maximum(0, normal @ np.array([-0.34, 0.70, 0.63]))
    colours[skin] *= light[skin, None]
    colours[hair] = np.array([183, 151, 100]) * light[hair, None]
    out = w.doc["meshes"][i]["primitives"][0]["attributes"]
    out["POSITION"] = w.accessor(p, "VEC3", minmax=True)
    out["NORMAL"] = w.accessor(normal, "VEC3")
    out["COLOR_0"] = w.accessor(intake.srgb_to_linear(colours / 255), "VEC3")


def save_model(w, dst):
    w.doc.setdefault("extras", {})["fs7_ensemble_field_finish"] = 1
    compact = Writer()
    intake._compact(w.doc, bytes(w.bin), compact)
    for k, v in w.doc.items():
        if k not in ("buffers", "bufferViews", "accessors"):
            compact.doc[k] = v
    compact.save(dst)


def finish(src, dst, costume, donor=None):
    g = Gltf(src)
    if g.doc.get("extras", {}).get("fs7_ensemble_field_finish"):
        raise ValueError("Start from the unmodified NPC intake")
    w = Writer()
    w.doc = copy.deepcopy(g.doc)
    w.bin = bytearray(g.buffer(0))
    if costume.subject == "babs":
        seat_babs_head(g, w)
        save_model(w, dst)
        return
    mesh, head = read_head(g)
    if costume.key == "RENO-B":
        head = borrow_bob_face(g, w, donor)
    _, opaque, ix = next(item for item in head if item[0] == "vertex colour")
    surface = head_shape(opaque, ix, costume.subject)
    prims = []
    for mat, attrs, indices in head:
        if mat in ("eye", "mouth"):
            # Whatley's cannon-platform pose tips the cheek towards the camera.
            clearance = 0.010 if src.stem == "CANON_2-08" else EYE_LIFT.get(costume.key, 0)
            fit_panel(attrs, indices, surface, mat, clearance)
        material = next(i for i, m in enumerate(w.doc["materials"]) if m["name"] == mat)
        prim = {
            "material": material,
            "attributes": {},
            "indices": w.accessor(
                indices.astype("uint16").ravel(), "SCALAR", USHORT, ELEMENT_ARRAY_BUFFER
            ),
        }
        for name, arr in attrs.items():
            prim["attributes"][name] = w.accessor(
                arr,
                "VEC" + str(arr.shape[1]),
                USHORT if name == "JOINTS_0" else FLOAT,
                minmax=name == "POSITION",
            )
        prims.append(prim)
    w.doc["meshes"][mesh]["primitives"] = prims
    save_model(w, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    donor = Gltf(args.source / "CHRIN_1A-02.glb")
    for costume in COSTUMES:
        if costume.subject not in SUBJECTS:
            continue
        for name in costume.instances:
            source = args.source / (name + ".glb")
            if source.is_file():
                finish(source, args.output / source.name, costume, donor)


if __name__ == "__main__":
    main()
