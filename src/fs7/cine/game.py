"""`fs7 cine game CAST --as ASSET`: a cine cast member as an in-game model (docs/MODELS.md).

The movie cast is the mod's best likeness of each character, so the game's own models are made
from it: `tools/cine/game_model.py` reduces the rigged model to a PS1 budget (vertex colours,
capped per-bone parts, brows as pieces on the face), and `fs7 model intake` fits it onto the
slot's FF7 skeleton with the character's own proportions.

Two things come from the model installed now, not from the cast: a battle model's weapons (the
mod's props, not FF7's), and the eyes. The game draws eyes itself, from textured polygons on
the head (field: FIELD.TDB images that blink; battle: the slot's texture page), so none are
painted: the installed model's eye polygons are moved onto the new face, where the reduction
found the cast model's eyes, with their texture coordinates untouched.

Per asset, the cast recipe (`mod/movies/cast/<name>.cine.json`) can say how:

    "game": {"head": "neutral", "tint": [[[118, 66, 46], [58, 36, 28], 0.3]],      # every asset of this cast member
             "battle": {"legs": 1.3}, "field": {"head_size": 1.3},                 # every battle / field asset
             "jerry/battle/CLOUD": {"eye_colour": [74, 46, 30], "brows": 1.25}}    # one asset
"""
from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

from .. import config, intake
from .cuts import CineError
from .render import cast_dir

SCRIPT = config.ROOT / "tools" / "cine" / "game_model.py"
# eye_span: how wide the game's eye polygons are laid, in pupil-to-pupil distances
# battle: FF7's count x 1.25 is intake's default budget (Cloud 1,118); the party slot's memory holds more
# (docs/MODELS.md, Memory), and the limbs need it once every part has its lids
DEFAULTS = {"battle": {"head_tris": 300, "body_tris": 900, "eye_span": 1.9, "legs": 1.3, "head_size": 0.9, "pop": 1.15},
            "field": {"head_tris": 150, "body_tris": 370, "eye_span": 2.0, "pop": 1.15, "lids": 1}}


def settings(cast: str, asset: str, kind: str) -> dict:
    recipe = config.MOD / "movies" / "cast" / f"{cast}.cine.json"
    game = json.loads(recipe.read_text()).get("game", {}) if recipe.exists() else {}
    shared = {k: v for k, v in game.items() if "/" not in k and k not in DEFAULTS}   # for every asset of this cast member
    return {"head": None, **DEFAULTS.get(kind, DEFAULTS["battle"]), **shared, **game.get(kind, {}), **game.get(asset, {})}


def reduce(cast: str, asset: str, kind: str, exe: Path, out: Path, overrides: dict | None = None) -> dict:
    """Blender: the rigged cast model -> the low-polygon .glb intake reads."""
    s = {**settings(cast, asset, kind), **(overrides or {})}
    blend = cast_dir() / f"{cast}.blend"
    if not blend.exists():
        raise CineError(f"no rigged cast model {blend} (fs7 cine rig {cast})")
    out.parent.mkdir(parents=True, exist_ok=True)
    s.setdefault("hands", json.loads((config.MOD / "movies" / "cast" / f"{cast}.cine.json").read_text()).get("hands", "skin"))
    cmd = [str(exe), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SCRIPT), "--", str(blend), str(out),
           "--head-tris", str(s["head_tris"]), "--body-tris", str(s["body_tris"]), "--preview", str(out.with_suffix(""))]
    for key, flag in (("head", "--head"), ("head_pitch", "--head-pitch"), ("face", "--face"),
                      ("features", "--features"), ("legs", "--legs"), ("head_size", "--head-size"),
                      ("brows", "--brows"), ("pop", "--pop"), ("gain", "--gain"), ("ends", "--ends"), ("dome", "--dome"), ("glasses", "--glasses"), ("rim", "--rim"), ("voxel", "--voxel"), ("seal", "--seal"), ("hands", "--hands"), ("lids", "--lids"), ("hollow", "--hollow"), ("height", "--height"), ("debug", "--debug")):
        if s.get(key) is not None:
            cmd += [flag, str(s[key])]
    for key, flag in (("tint", "--tint"), ("tint_body", "--tint-body")):
        if s.get(key):          # [[from rgb, to rgb, reach], ...]
            cmd += [flag, ";".join(",".join(str(v) for v in a) + ">" + ",".join(str(v) for v in b) + f"~{reach}"
                                   for a, b, reach in (list(rule) + [0.25] * (3 - len(rule)) for rule in s[key]))]
    r = subprocess.run(cmd, capture_output=True, text=True)
    line = next((x for x in r.stdout.splitlines() if x.startswith("GAME ")), None)
    if r.returncode or not line:
        raise CineError("game_model.py failed:\n" + "\n".join((r.stdout + r.stderr).splitlines()[-20:]))
    notes = [x for x in r.stdout.splitlines() if x.split(" ", 1)[0] in ("PARTS", "PART", "PIT", "EYE", "SOLID", "COLLAPSE", "DECIMATE", "ARMS", "PLUGS", "LUMP")]
    return {"settings": s, "file": str(out), "blender": line[5:], "notes": notes, **json.loads(line[5:])}


def _front_height(tris: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """The front-most z of the triangles under each (x, y); nan where there is none."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    v0, v1 = (b - a)[:, :2], (c - a)[:, :2]
    den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    ok = np.abs(den) > 1e-12
    out = np.full(len(xy), np.nan)
    for i, q in enumerate(xy):
        v2 = q - a[:, :2]
        u = (v2[:, 0] * v1[:, 1] - v2[:, 1] * v1[:, 0]) / np.where(ok, den, 1)
        w = (v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0]) / np.where(ok, den, 1)
        inside = ok & (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6)
        if inside.any():
            out[i] = (a[inside, 2] + u[inside] * (b - a)[inside, 2] + w[inside] * (c - a)[inside, 2]).max()
    return out


def _glb_read(path: Path) -> tuple[dict, bytearray]:
    raw = path.read_bytes()
    jlen = struct.unpack_from("<I", raw, 12)[0]
    blen = struct.unpack_from("<I", raw, 20 + jlen)[0]
    return json.loads(raw[20:20 + jlen]), bytearray(raw[28 + jlen:28 + jlen + blen])


def _glb_write(path: Path, doc: dict, blob: bytearray) -> None:
    while len(blob) % 4:
        blob.append(0)
    doc["buffers"][0]["byteLength"] = len(blob)
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    path.write_bytes(b"glTF" + struct.pack("<II", 2, 28 + len(js) + len(blob)) + struct.pack("<I", len(js)) + b"JSON" + js
                     + struct.pack("<I", len(blob)) + b"BIN\0" + bytes(blob))


def gesture_recipe(glb: Path) -> str | None:
    """The recipe that authored a model's gesture clip (extras.fs7_party_gesture, T209), if any."""
    return ((_glb_read(glb)[0].get("extras") or {}).get("fs7_party_gesture") or {}).get("recipe")


def regesture(glb: Path, recipe: str | None = None, log=print) -> bool:
    """A party member's authored gesture clip was made for the body installed before: on a body
    with other proportions it floats or sinks. Drop the clip if the file carries it (the build
    then keeps FF7's, refitted to the new bone lengths) and run the recipe that made it again on
    this body (`recipe`: the installed model's, for a file that carries none). False (and FF7's
    clip stays) when there is none or the recipe refuses."""
    doc, blob = _glb_read(glb)
    extras = doc.get("extras") or {}
    had = extras.pop("fs7_party_gesture", None)
    recipe = recipe or (had or {}).get("recipe")
    if had:
        clips = set(had.get("clips") or [])
        imp = extras.get("fs7_animation_import")
        if imp:
            imp["clips"] = [c for c in imp.get("clips", []) if c not in clips]
            if imp.get("retime"):
                imp["retime"] = [c for c in imp["retime"] if c not in clips]
            if not imp["clips"]:
                extras.pop("fs7_animation_import")
        _glb_write(glb, doc, blob)
    if not recipe:
        return False
    script = config.MOD / "graphics" / "source" / "models" / recipe
    if not script.exists():
        log(f"  gesture: {recipe} is gone; FF7's clip stays")
        return False
    plain = glb.parent / "plain" / glb.name             # the field recipe names the model by the file
    plain.parent.mkdir(exist_ok=True)
    plain.write_bytes(glb.read_bytes())
    r = subprocess.run([sys.executable, str(script), str(plain), str(glb)], capture_output=True, text=True, cwd=config.ROOT)
    if r.returncode:
        glb.write_bytes(plain.read_bytes())
        log(f"  gesture: {recipe} refused this body ({(r.stderr.strip().splitlines() or ['?'])[-1][:160]}); FF7's clip stays")
        return False
    log(f"  gesture: made again on this body ({recipe})")
    return True


def eye_colour(glb: Path, colour) -> int:
    """Recolour the irises in a battle model's texture page (the slot's page still has FF7's
    eyes: Cloud's are blue): every blue pixel takes `colour` (r, g, b 0-255) at its own
    brightness. The page keeps its size and its count of colours. Returns the pixels changed."""
    import io

    from PIL import Image
    doc, blob = _glb_read(glb)
    want = set()
    for m in doc.get("materials", []):
        t = (m.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if t is not None and re.fullmatch(r"ff7_tex_pal\d+", intake._base(m.get("name", ""))):
            want.add(doc["textures"][t["index"]]["source"])
    changed = 0
    for i in sorted(want):
        im = doc["images"][i]
        if "bufferView" not in im:
            continue
        v = doc["bufferViews"][im["bufferView"]]
        at = v.get("byteOffset", 0)
        a = np.asarray(Image.open(io.BytesIO(bytes(blob[at:at + v["byteLength"]]))).convert("RGBA")).copy()
        r, g, b = (a[..., k].astype(float) for k in range(3))
        blue = (a[..., 3] > 0) & (b > r * 1.25) & (b > g * 1.1)
        if not blue.any():
            continue
        lum = (0.3 * r + 0.59 * g + 0.11 * b)[blue]
        k = lum / max(float(np.percentile(lum, 85)), 1.0)
        a[blue, :3] = np.clip(np.outer(k, np.asarray(colour, float)), 0, 255).astype(np.uint8)
        out = io.BytesIO()
        Image.fromarray(a).save(out, "PNG")
        while len(blob) % 4:
            blob.append(0)
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": out.tell()})
        im["bufferView"] = len(doc["bufferViews"]) - 1
        im["mimeType"] = "image/png"
        blob += out.getvalue()
        changed += int(blue.sum())
    if changed:
        _glb_write(glb, doc, blob)
    return changed


def native_eyes(scene: intake.Scene, donor: Path, target: intake.Target, marks: dict, s: dict, log=print) -> int:
    """Move the installed model's textured eye polygons onto the new head (`scene`: the reduced
    model, T-pose, Y up, facing +Z). They keep their material, texture coordinates and colours;
    the group is scaled to `eye_span` pupil distances wide, centred between the found eyes
    (`eye_raise`, `eye_shift`: nudges, in pupil distances) and each corner laid on the skin."""
    if not marks.get("eyes") or not marks.get("ipd"):
        return 0
    ref = intake.load_reference(target, None, lambda *a: None)
    roles = intake.ff7_roles(ref)
    hb = roles.get("head")
    axis = intake._bone_axis(ref)
    if hb is None or axis is None:
        return 0
    d = intake.read_scene(donor)
    num = {j: b for b, j in d.skeleton.bone_numbers().items()}
    on_head = np.array([num.get(int(j), -1) == hb for j in d.tris.joint[:, 0]], bool)
    native = [mi for mi, m in enumerate(d.materials) if m.image is not None
              and (intake._base(m.name) in ("eye", "mouth") or re.fullmatch(r"ff7_tex_pal\d+", intake._base(m.name)))]
    sel = on_head & np.isin(d.tris.mat, native)
    if target.kind == "field":                          # the mouth stays blank unless a scene opens it: eyes only
        eye = [mi for mi in native if intake._base(d.materials[mi].name) == "eye"]
    else:                                               # battle: a palette row each; the eyes are the highest
        used = [mi for mi in native if (sel & (d.tris.mat == mi)).any()]
        eye = sorted(used, key=lambda mi: -float(d.tris.pos[sel & (d.tris.mat == mi)][..., 1].mean()))[:1]
    sel &= np.isin(d.tris.mat, eye)
    if not sel.any():
        log(f"  no textured eye polygons on {donor.name}'s head: the face is left without eyes")
        return 0
    t = d.tris.pos[sel]
    # the head as FF7 holds it at rest: up along its bone, facing where the eyes face
    up = ref.bones[hb][:3, :3] @ axis
    up /= np.linalg.norm(up)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]).sum(0)
    front = n - up * np.dot(n, up)
    front /= np.linalg.norm(front)
    frame = np.stack([np.cross(up, front), up, front], 1)       # columns: left, up, front
    q = t.reshape(-1, 3) @ frame                                # upright, facing +Z
    lo, hi = q.min(0), q.max(0)
    ipd = float(marks["ipd"])
    scale = float(s.get("eye_span", 1.9)) * ipd / max(hi[0] - lo[0], 1e-6)
    centre = np.array(marks["eyes"], float) + [float(s.get("eye_shift", 0.0)) * ipd, float(s.get("eye_raise", 0.0)) * ipd, 0.0]
    q = centre + (q - (lo + hi) / 2) * scale
    names = scene.skeleton.names
    head_joints = [j for j, nm in enumerate(names) if intake.name_role(nm) in ("head", "neck")]
    skin = scene.tris.pos[np.isin(scene.tris.joint[:, 0], head_joints)]
    z = _front_height(skin, q[:, :2])
    q[:, 2] = np.where(np.isnan(z), centre[2], z) + float(s.get("eye_lift", 0.004))
    k = int(sel.sum())
    hj = next(j for j in head_joints if intake.name_role(names[j]) == "head")
    like = int(np.flatnonzero(np.isin(scene.tris.joint[:, 0], head_joints))[0])
    mats = {}
    for mi in sorted(set(int(m) for m in d.tris.mat[sel])):
        mats[mi] = len(scene.materials)
        scene.materials.append(d.materials[mi])
    add = {"pos": q.reshape(-1, 3, 3), "uv": d.tris.uv[sel], "col": d.tris.col[sel],
           "mat": np.array([mats[int(m)] for m in d.tris.mat[sel]], scene.tris.mat.dtype),
           "joint": np.full((k, 3), hj, scene.tris.joint.dtype),
           "node": np.full(k, scene.tris.node[like], scene.tris.node.dtype),
           "skinned": np.full(k, scene.tris.skinned[like], bool),
           "local": np.zeros((k, 3, 3), scene.tris.local.dtype)}
    for f in intake.Tris.FIELDS:
        setattr(scene.tris, f, np.concatenate([getattr(scene.tris, f), add[f].astype(getattr(scene.tris, f).dtype)]))
    log(f"  eyes: {k} textured polygons from {donor.name} ({', '.join(d.materials[mi].name for mi in mats)}), "
        f"{scale * (hi[0] - lo[0]):.3f} wide at {np.round(centre, 3).tolist()}")
    return k


def to_game(cast: str, asset: str, exe: Path, install: bool = True, try_: bool = True, submit: bool = True,
            who: str = "cine", note: str = "", overrides: dict | None = None, lint: bool = True,
            log=print) -> intake.Report:
    """Reduce, then intake (fit, checks, preview, install, emulator, board). A battle model's
    weapons come from the file installed now. `lint=False` skips intake's art lint, which reads
    the whole mod (minutes): for a batch, with `fs7 check` once after it."""
    target = intake.resolve(asset, None)
    from ..tasks import channel
    glb = config.OUT / channel() / "cine-game" / f"{asset.replace('/', '-')}.glb"
    info = reduce(cast, asset, target.kind, exe, glb, overrides)
    log(f"reduced {cast}: {info['blender']}")
    for x in info["notes"]:
        log("  " + x)
    donor = recipe = None
    paths = intake.install_paths(target)
    if paths and paths[0].exists():
        # keep a copy: installing replaces the file we take the weapons and the eyes from
        donor = glb.with_name(glb.stem + "-installed.glb")
        donor.write_bytes(paths[0].read_bytes())
        recipe = gesture_recipe(donor)
        if target.kind == "battle" and info["settings"].get("eye_colour"):
            n = eye_colour(donor, info["settings"]["eye_colour"])
            if n:
                log(f"  eyes: {n} iris pixels of the texture page recoloured {info['settings']['eye_colour']}")
    write, read, art_lint = intake.write_gltf, intake.read_scene, intake.art_lint

    def with_mod_weapons(ref, parts, out, atlas, prov, keep_materials=None):
        starter = ref.starter
        if donor is not None and target.kind == "battle":
            ref.starter = donor
        try:
            done = write(ref, parts, out, atlas, {**prov, "source": f"cine cast {cast} (fs7 cine game)"}, keep_materials)
        finally:
            ref.starter = starter
        if recipe:
            regesture(Path(out), recipe, log)
        return done

    def with_native_eyes(path, refs="skip"):
        scene = read(path, refs)
        if donor is not None and refs == "skip" and Path(path) == glb:
            intake.read_scene = read                    # the donor and the starter are read plainly
            try:
                native_eyes(scene, donor, target, info.get("marks") or {}, info["settings"], log)
            finally:
                intake.read_scene = with_native_eyes
        return scene

    intake.write_gltf, intake.read_scene = with_mod_weapons, with_native_eyes
    if not lint:
        intake.art_lint = lambda target, installed: {"problems": [], "warnings": []}      # noqa: E731
    try:
        st = info["settings"]
        opts = intake.Options(proportions="file", install=install,
                              max_polys=(int(st["head_tris"]) + int(st["body_tris"]) + 80) if target.kind == "battle" else None, try_=try_ and install, submit=submit and install,
                              who=who, note=note or f"from the movie cast model ({cast}): fs7 cine game {cast} --as {asset}")
        return intake.run(glb, asset, opts, log=log)
    finally:
        intake.write_gltf, intake.read_scene, intake.art_lint = write, read, art_lint
