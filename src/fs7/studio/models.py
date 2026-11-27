"""Models for the studio's viewer: field, battle and summon creature models as
.glb, original (base disc) or mod (as the build would import it), with counts
against the budgets.

The mod side is not the edited glTF as saved: it is the importer's result
exported again (`fs7 model import` / `battlemodel.import_gltf` / summon
[model]), so the viewer shows the geometry, colours and textures the game
will get, driven by the original animations (the importers keep them).
Battle and summon models also get their mod/graphics/tim and [textures]
replacements. `mod` can be any folder laid out like mod/, e.g. a review
snapshot ($FS7_WORK/review/snapshots/<hash>).
"""

from __future__ import annotations

import tempfile
from collections import OrderedDict
from pathlib import Path

from .. import battlemodel, lzss, partyfrog, summons, textures
from ..fieldmodel.psx import PARTY_FILES

# Budgets (docs/FORMATS.md): battle models
BATTLE_BUDGET = {"biggest": battlemodel.BIGGEST,      # the game's largest models (Bizarro Sephiroth)
                 "tested": 3639,                      # a solo Cloud this big worked in battle 300
                 "hangs": 4827}                       # a solo Cloud this big hung it
# field models: party BCX models have 370-424 polygons; the largest field
# model on disc 1 (a vehicle) has 1,586; the RAM limit is not known yet.
FIELD_BUDGET = {"party_low": 370, "party_high": 424, "biggest": 1586, "part_vertices": 255}
KINDS = ("battle", "field", "summon")


class ModelError(ValueError):
    pass


def _summon_file(stem: str) -> str:
    stem = stem.upper()
    for f in summons.MODEL_AT:
        if f.split(".")[0] == stem:
            return f
    raise ModelError(f"no summon model {stem} ({', '.join(f.split('.')[0] for f in summons.MODEL_AT)})")


def carried_pictures(model, src: Path) -> dict[str, bytes]:
    """The pictures a mod glTF carries for the textured polygons of a model that has no picture of its own, as
    {material name: PNG}. A limit form is such a model: the game draws its eyes and mouth from the party member's
    texture, still in video memory (`extras.fs7.texture_page`, T239), and the form's glTF holds a 256 x 256 page
    with those cells on its `ff7_tex_clutNNNN` material so previews can show them."""
    import io
    import re
    if model.texture() is not None:
        return {}
    g = battlemodel.Gltf(src)
    out = {}
    for mat in g.doc.get("materials", []):
        name = battlemodel._base_name(mat.get("name", ""))
        t = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if t is None or not re.fullmatch(r"ff7_tex_clut[0-9a-f]{4}", name):
            continue
        source = g.doc["textures"][t["index"]].get("source")
        if source is None:
            continue
        buf = io.BytesIO()
        g.image(source).convert("RGBA").save(buf, "PNG")
        out[name] = buf.getvalue()
    return out


def embed_pictures(glb: bytes, pictures: dict[str, bytes]) -> bytes:
    """A .glb with `pictures` ({material name: PNG}) set as the base colour texture of its materials of those names
    that have none (nearest sampling, alpha masked, as the exporter writes a model's own texture)."""
    import json
    import struct
    if glb[:4] != b"glTF":
        raise ModelError("not a .glb")
    n = struct.unpack_from("<I", glb, 12)[0]
    doc = json.loads(glb[20:20 + n])
    at = 20 + n
    blob = bytearray()
    if at < len(glb):
        m = struct.unpack_from("<I", glb, at)[0]
        blob = bytearray(glb[at + 8:at + 8 + m])
    changed = False
    for mat in doc.get("materials", []):
        png = pictures.get(mat.get("name", ""))
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        if png is None or "baseColorTexture" in pbr:
            continue
        blob += b"\0" * (-len(blob) % 4)
        doc.setdefault("bufferViews", []).append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(png)})
        blob += png
        doc.setdefault("images", []).append({"name": mat["name"], "mimeType": "image/png",
                                             "bufferView": len(doc["bufferViews"]) - 1})
        samplers = doc.setdefault("samplers", [])
        if not samplers:
            samplers.append({"magFilter": 9728, "minFilter": 9728})
        doc.setdefault("textures", []).append({"sampler": 0, "source": len(doc["images"]) - 1})
        pbr["baseColorTexture"] = {"index": len(doc["textures"]) - 1}
        mat["alphaMode"] = "MASK"
        changed = True
    if not changed:
        return glb
    blob += b"\0" * (-len(blob) % 4)
    doc.setdefault("buffers", [{}])[0]["byteLength"] = len(blob)
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def _summon_of(file: str) -> summons.Summon:
    return next(s for s in summons.SUMMONS if file in s.files)


class Models:
    def __init__(self, disc, mod: Path):
        self.disc = disc
        self.mod = mod
        self._cache: OrderedDict = OrderedDict()
        self._catalog = None

    # -- what there is ---------------------------------------------------------------
    def catalog(self) -> dict:
        if self._catalog is None:
            names = battlemodel._enemy_names(self.disc)
            battle = []
            from ..review import PEOPLE
            cast = {b.model: f"{w.name} ({w.ff7})" for w in PEOPLE for b in w.battle}
            cast |= {c: f"{w.name} ({w.ff7})" for w in PEOPLE for b in w.battle for c in b.copies}
            order = sorted(battlemodel.model_paths(self.disc).items(),
                           key=lambda kv: (kv[0].startswith("ENEMY"), kv[0] not in cast, kv[1]))
            for name, path in order:
                who = sorted(names.get(int(name[5:]), ())) if name[5:].isdigit() else ["party/guest"]
                who = ", ".join(w for w in who if w)
                battle.append({"name": name, "path": path, "who": f"{cast[name]}: {who}" if name in cast else who})
            # the model of FF7's Frog status is not a file: a container inside BATTLE.X (partyfrog.py, T248)
            at = next((i for i, r in enumerate(battle) if r["name"].startswith("ENEMY")), len(battle))
            battle.insert(at, {"name": partyfrog.NAME, "path": partyfrog.MODULE,
                               "who": "Potato (FF7's Frog status): what a party member becomes"})
            summ = [{"name": f.split(".")[0], "file": f, "summon": s.key, "cameo": s.cameo, "ff7": s.ff7}
                    for s in summons.SUMMONS for f in s.files if f in summons.MODEL_AT]
            field_cast = dict.fromkeys(PARTY_FILES.values(), "party")
            field_cast.update({n: f"{w.name} ({w.ff7})" for w in PEOPLE for n in w.field})
            field = [{"name": n, "who": who} for n, who in field_cast.items()]
            from ..fieldmodel import cast       # the named cast's map models (T089): the representative copy
            field += [{"name": c.rep, "who": f"{cast.subject_title(c.subject)}: {c.label}, {len(c.instances)} copies",
                       "instances": list(c.instances)} for c in cast.COSTUMES]
            self._catalog = {"battle": battle, "field": field, "summon": summ}
        mod_battle, _ = battlemodel.mod_models(self.mod)
        mod_field = {p.stem.upper() for p in (self.mod / "models" / "field").glob("*.gl*")}
        tims = {r.path for r in textures.find(self.mod)[0]}
        patches, _ = summons.load(self.mod)
        mod_summon = {f.split(".")[0] for p in patches for f in p.summon.files
                      if f in summons.MODEL_AT and (p.hide or f in p.gltf or p.replace)}
        out = {}
        for kind, rows in self._catalog.items():
            out[kind] = []
            for r in rows:
                if kind == "battle" and r["name"] == partyfrog.NAME:
                    has = partyfrog.mod_gltf(self.mod)[0] is not None
                elif kind == "battle":
                    has = r["name"] in mod_battle or r["path"] in tims
                elif kind == "field":
                    has = r["name"] in mod_field or any(i in mod_field for i in r.get("instances", ()))
                else:
                    has = r["name"] in mod_summon or f"MAGIC/{r['file']}" in tims
                out[kind].append({**r, "mod": has})
        out["mod_field_maps"] = sorted(n for n in mod_field if n not in PARTY_FILES.values())
        return out

    # -- loading ---------------------------------------------------------------------------
    def _key(self, kind: str, name: str, mod: Path | None) -> tuple:
        if mod is None:
            return ()
        files = []
        if kind == "battle" and name == partyfrog.NAME:
            files += sorted(mod.joinpath(*partyfrog.MOD_DIR).glob("*"))
        elif kind == "battle":
            files += sorted((mod / "models" / "battle" / name).glob("*"))
            files += sorted((mod / "graphics" / "tim").glob(f"ENEMY*/{name}.LZS/*.png"))
        elif kind == "field":
            files += sorted((mod / "models" / "field").glob(f"{name}.*"))
            files += sorted((mod / "models" / "field" / "faces").glob("[!.]*"))
        else:
            files += sorted((mod / "summons").rglob("*"))
            files += sorted((mod / "graphics" / "tim" / "MAGIC").rglob("*.png"))
        return tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files if p.is_file())

    def _frog(self, mod: Path | None):
        """The party's frog (FF7's Frog status) out of BATTLE.X; the mod side as the build imports mod/models/frog/."""
        model = partyfrog.load(self.disc.module(partyfrog.MODULE))
        extra = {"slot_bytes": partyfrog.ROOM}
        if mod is None:
            return model, [], False, extra
        gltf, problems = partyfrog.mod_gltf(mod)
        notes = [f"PROBLEM: {p}" for p in problems]
        if gltf is None:
            return model, notes, False, extra
        model, rep = partyfrog.imported(model, gltf)
        notes += rep.warnings
        notes.append("geometry: " + (" ".join(rep.changed) or "unchanged"))
        notes.append(f"{len(model.encode())} of {partyfrog.ROOM} bytes of BATTLE.X (the model and its clips)")
        notes += [f"PROBLEM: {p}" for p in partyfrog.problems(model)]
        return model, notes, True, extra

    def _battle(self, name: str, mod: Path | None):
        path = battlemodel.resolve(self.disc, name)
        raw = self.disc.read(path)
        notes, changed = [], False
        if mod is None:
            return battlemodel.BattleModel.parse(lzss.decompress(raw), name), notes, False, {}
        cont = textures.Container(path, raw)
        for r in textures.find(mod)[0]:
            if r.path == path:
                textures.apply(cont, r)
                notes.append(f"texture {r.png.name}")
                changed = True
        model = battlemodel.BattleModel.parse(bytes(cont.part("decoded")), name)
        found, problems = battlemodel.mod_models(mod)
        pictures = {}
        if name in found:
            model, rep = battlemodel.import_gltf(model, found[name])
            notes += rep.warnings
            notes.append("geometry: " + (" ".join(rep.changed) or "unchanged"))
            changed = True
            pictures = carried_pictures(model, found[name])
            if pictures:
                notes.append("face: this model has no picture of its own; the game draws its textured polygons from "
                             "the party member's texture, shown here from the picture the glTF carries "
                             f"({', '.join(sorted(pictures))})")
        return model, notes, changed, pictures

    def _summon(self, stem: str, mod: Path | None):
        file = _summon_file(stem)
        path = f"MAGIC/{file}"
        part = "decoded" if file.endswith(".LZS") else ""
        cont = textures.Container(path, self.disc.read(path))
        notes, changed, hidden = [], False, False
        patch = None
        if mod is not None:
            patches, problems = summons.load(mod)
            patch = next((p for p in patches if file in p.summon.files), None)
            reps = [r for r in textures.find(mod)[0] if r.path == path]
            reps += [r for r in (patch.replace if patch else []) if r.path == path]
            for r in reps:
                textures.apply(cont, r)
                notes.append(f"texture {r.png.name}")
                changed = True
        blob = bytes(cont.part(part))
        slot = summons.model_slot(file, blob)
        if patch is not None and patch.hide:
            blob = summons.hide_model(slot, blob)
            notes.append("hidden ([model] hide = true): the effects play, the creature is never drawn")
            changed = hidden = True
        model = summons.load_model(slot, blob)
        if patch is not None and file in patch.gltf:
            model, rep = battlemodel.import_gltf(model, patch.gltf[file])
            notes += rep.warnings
            notes.append("geometry: " + (" ".join(rep.changed) or "unchanged"))
            changed = True
            try:
                summons.encode_model(slot, blob, model)
            except ValueError as e:
                notes.append(f"PROBLEM: {e}")
        room = slot.end - slot.offset if not slot.knight else None
        return model, notes, changed, {"slot_bytes": room, "hidden": hidden,
                                       "summon": _summon_of(file).key}

    def _field(self, name: str, mod: Path | None):
        from ..fieldmodel import Library, faces, views
        from ..fieldmodel.importer import import_all
        name = name.upper()
        lib = Library(self.disc)
        if mod is None:
            return lib, views(lib, name)[0], [], False
        files = {}
        notes = []
        srcs = [p for p in (mod / "models" / "field").glob(f"{name}.*") if p.suffix.lower() in (".glb", ".gltf")]
        if srcs:
            try:
                result = import_all(lib, srcs, party_maps=[])
            except (ValueError, KeyError) as e:
                raise ModelError(f"mod/models/field/{srcs[0].name}: {e}") from e
            files.update(result.files)
            notes = [n for r in result.reports for n in [r.summary()] + list(r.notes)]
        sheets, problems = faces.load(mod)
        if problems:
            raise ModelError("; ".join(problems))
        if sheets:
            # Match Builder.field_models: install sheets after the glTF's embedded face images.
            raw = files[faces.TDB] if faces.TDB in files else lib.tdb.raw
            files[faces.TDB] = faces.write(raw, sheets)
        if files:
            lib = Library(self.disc, overrides=files)
        view = views(lib, name)[0]
        changed = bool(srcs) or any(s.face == view.face for s in sheets)
        return lib, view, notes, changed

    # -- public ------------------------------------------------------------------------------
    def _load(self, kind: str, name: str, mod: Path | None):
        if kind == "battle" and name == partyfrog.NAME:
            model, notes, changed, extra = self._frog(mod)
            return {"model": model, "notes": notes, "changed": changed, "extra": extra}
        if kind == "battle":
            model, notes, changed, pictures = self._battle(name, mod)
            return {"model": model, "notes": notes, "changed": changed, "extra": {}, "pictures": pictures}
        if kind == "summon":
            model, notes, changed, extra = self._summon(name, mod)
            return {"model": model, "notes": notes, "changed": changed, "extra": extra}
        if kind == "field":
            lib, view, notes, changed = self._field(name, mod)
            return {"lib": lib, "view": view, "notes": notes, "changed": changed, "extra": {}}
        raise ModelError(f"kind must be one of {', '.join(KINDS)}")

    def get(self, kind: str, name: str, mod: Path | None) -> dict:
        name = name.upper()
        key = ("load", kind, name, str(mod), self._key(kind, name, mod))
        if key not in self._cache:
            try:
                self._cache[key] = self._load(kind, name, mod)
            except (KeyError, ValueError) as e:
                raise ModelError(e.args[0] if isinstance(e, KeyError) else str(e))
            while len(self._cache) > 48:
                self._cache.popitem(last=False)
        self._cache.move_to_end(key)
        return self._cache[key]

    def glb(self, kind: str, name: str, mod: Path | None = None, weapon: int | None = None,
            animations: bool = True) -> bytes:
        got = self.get(kind, name, mod)
        key = ("glb", kind, name.upper(), str(mod), self._key(kind, name.upper(), mod), weapon, animations)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        with tempfile.TemporaryDirectory(prefix="fs7-studio-") as td:
            if kind == "field":
                from ..fieldmodel import gltf
                path = Path(td) / f"{got['view'].name}.glb"
                gltf.export(got["view"], path, got["lib"].normals)
            else:
                m = got["model"]
                w = None
                if m.weapons:
                    w = weapon if weapon is not None and 0 <= weapon < len(m.weapons) else 0
                path = battlemodel.export(m, Path(td), weapon=w, glb=True, animations=animations)
            data = path.read_bytes()
            if got.get("pictures"):
                data = embed_pictures(data, got["pictures"])
        self._cache[key] = data
        while len(self._cache) > 48:
            self._cache.popitem(last=False)
        return data

    def info(self, kind: str, name: str, mod: Path | None = None) -> dict:
        got = self.get(kind, name, mod)
        if kind == "field":
            v = got["view"]
            parts = list(v.parts())
            polys = sum(len(m.polys) for _, _, m in parts)
            verts = sum(len(m.vertices) for _, _, m in parts)
            biggest_part = max((len(m.vertices) for _, _, m in parts), default=0)
            anims = [{"name": n, "frames": a.frames} for n, a in zip(v.anim_names, v.animations)]
            warn = []
            if polys > FIELD_BUDGET["biggest"]:
                warn.append(f"{polys} polygons: more than any field model in the game ({FIELD_BUDGET['biggest']})")
            if biggest_part > FIELD_BUDGET["part_vertices"]:
                warn.append(f"a part has {biggest_part} vertices (max {FIELD_BUDGET['part_vertices']})")
            return {"kind": kind, "name": v.name, "source": v.source, "polygons": polys, "vertices": verts,
                    "bones": len(v.bones), "parts": len(v.model.parts), "animations": anims, "fps": 30,
                    "weapons": 0, "textures": len(v.texmaps), "largest_part_vertices": biggest_part,
                    "budget": FIELD_BUDGET, "warnings": warn, "notes": got["notes"], "changed": got["changed"]}
        m = got["model"]
        s = battlemodel.summary(m)
        body, _, _ = m.animations()
        polys = sum(s["polygons"].values())
        meshes = [b.mesh for b in m.skeleton.bones if b.mesh]
        warn = []
        if kind == "battle" or not got["extra"].get("hidden"):
            if polys >= BATTLE_BUDGET["hangs"]:
                warn.append(f"{polys} polygons: a solo Cloud with {BATTLE_BUDGET['hangs']} hung the battle")
            elif polys > BATTLE_BUDGET["tested"]:
                warn.append(f"{polys} polygons: more than tested in battle ({BATTLE_BUDGET['tested']})")
            elif polys > BATTLE_BUDGET["biggest"]:
                warn.append(f"{polys} polygons: more than any model in the game ({BATTLE_BUDGET['biggest']}); "
                            "check it with the full party")
        warn += [n.removeprefix("PROBLEM: ") for n in got["notes"] if n.startswith("PROBLEM: ")]
        notes = [n for n in got["notes"] if not n.startswith("PROBLEM: ")] + \
            [f"not decoded: {p}" for p in s["problems"]]
        return {"kind": kind, "name": m.name, "polygons": polys, "polygon_kinds": s["polygons"],
                "vertices": s["vertices"], "bones": s["bones"], "parts": s["meshes"],
                "largest_mesh_vertices": max((len(x.vertices) for x in meshes), default=0),
                "animations": [{"name": f"anim{k:02d}", "frames": len(a.frames)} for k, a in sorted(body.items())],
                "fps": battlemodel.FPS, "weapons": len(m.weapons), "texture": s["texture"],
                "budget": BATTLE_BUDGET, "warnings": warn, "notes": notes, "changed": got["changed"],
                **got["extra"]}
