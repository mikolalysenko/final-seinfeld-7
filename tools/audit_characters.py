"""Check native character banks on a set of raw PS1 disc images and render front/rear samples.

uv run python tools/audit_characters.py --retail work/disc/ff7-disc1.bin --out out/<branch>/proof disc*.bin

The inventory counts model slots, including repeated NPC placements and props. A path
with the same bytes and field dependencies on several discs is decoded once.
"""
from __future__ import annotations

import argparse
import hashlib
from html import escape
import json
import struct
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from fs7 import battlemodel, config, highway, lzss, partyfrog, summons
from fs7.disc import Disc
from fs7.fieldmodel.psx import KINDS
from fs7.fieldmodel.scene import Library, View
from fs7.fieldmodel.runtime import minigame_banks
from fs7.fieldmodel.surfaces import FIRST, SECOND, flat_pair, layered_caps, normal
from fs7.preview.model import from_battle, from_field
from fs7.preview.render import draw, fit_camera, posed


def bank_kind(path):
    name = Path(path)
    if path.startswith("FIELD/") and name.suffix in (".BSX", ".BCX"):
        return "field"
    if path.startswith("ENEMY") and name.suffix == ".LZS" and name.stem != "SEFFECT":
        return "battle"
    if path.startswith("MAGIC/") and name.name in summons.MODEL_AT:
        return "summon"
    if path == partyfrog.MODULE:
        return "potato"
    if path.startswith("WORLD/") and name.suffix == ".BSZ":
        return "world"
    return {highway.MODEL: "highway", "MINI/CHOCOBO.DAT": "racing",
            "MINI/TMD.LZS": "tmd", "MINI/TMD2.LZS": "tmd"}.get(path)


def runtime_views(path, blob):
    kind = bank_kind(path)
    if kind == "highway":
        banks = [highway.Highway.parse(blob).file]
    else:
        banks = minigame_banks(blob, world=kind == "world")
    for bank_index, bank in enumerate(banks):
        for i, model in enumerate(bank.models):
            clips = [bank.animations[j] for j in model.animations]
            name = f"{Path(path).stem}-{bank_index}-{i:02}"
            yield View(name, path, i, bank, model, clips, [str(j) for j in range(len(clips))], None)


def field_packets(mesh):
    for p in mesh.polys:
        textured = KINDS[p.kind].textured
        if textured:
            if mesh.flags and (p.control & 15) >= len(mesh.flags):
                raise ValueError(f"missing texture setting {p.control & 15}")
            if any(index >= len(mesh.texcoords) for index in p.uv):
                raise ValueError(f"invalid UV indices {p.uv}")
        yield "tex" if textured else "color", tuple(mesh.vertices[i][:3] for i in p.v)


def combat_packets(mesh):
    for p in mesh.polys:
        layer = "tex" if p.kind[0] == "t" else "semi" if p.code in battlemodel.SEMI else "color"
        yield layer, tuple(mesh.vertices[i] for i in p.v)


@lru_cache(maxsize=1024)
def packet_counts(packets):
    layers = {"tex": defaultdict(set), "color": defaultdict(set)}
    triangles = []
    stats = Counter()
    for layer, points in packets:
        orders = (FIRST, SECOND) if len(points) == 4 else (FIRST,)
        halves = [tuple(points[i] for i in order) for order in orders]
        if len(halves) == 2:
            a, b = (normal(*t) for t in halves)
            if any(a) and any(b) and not flat_pair(a, b):
                stats["curved_quads"] += 1
        if layer in layers:
            keys = frozenset(min(t, t[1:] + t[:1], t[2:] + t[:2]) for t in halves)
            for key in keys:
                layers[layer][key].add(keys)
        triangles.extend((layer, t) for t in halves)
    for key in layers["tex"].keys() & layers["color"].keys():
        if len(layers["tex"][key] | layers["color"][key]) > 1:
            stats["mismatched_backing_halves"] += 1
    stats.update(surface_counts(triangles))
    return stats


def surface_counts(triangles):
    """Count exact coincidences per rigid mesh. Open and non-manifold edges are not holes by definition."""
    same = set()
    faces = []
    textured = set()
    stats = Counter()
    for layer, tri in triangles:
        stats["triangles"] += 1
        key = min(tri, tri[1:] + tri[:1], tri[2:] + tri[:2])
        if not any(normal(*tri)):
            stats["zero_area"] += 1
        elif layer == "color":
            if key in same:
                stats["duplicate_opaque"] += 1
            same.add(key)
            faces.append(tri)
        elif layer == "tex":
            textured.add(key)
    if caps := layered_caps(same):
        stats["layered_caps"] += len(caps)
    for key in textured - same:
        if (key[0], key[2], key[1]) in same:
            stats["opposed_backings"] += 1

    edges = defaultdict(list)
    for i, tri in enumerate(faces):
        for a, b in zip(tri, tri[1:] + tri[:1]):
            edges[min(a, b), max(a, b)].append((i, a < b))
    graph = defaultdict(list)
    boundary = set()
    for uses in edges.values():
        if len(uses) == 2:
            (i, a), (j, b) = uses
            graph[i].append((j, a == b))
            graph[j].append((i, a == b))
        else:
            boundary.update(i for i, _ in uses)
    visited = set()
    for seed in graph:
        if seed in visited:
            continue
        parity = {seed: False}
        todo = [seed]
        orientable = True
        while todo:
            i = todo.pop()
            for j, mismatch in graph[i]:
                flip = parity[i] ^ mismatch
                if j in parity:
                    orientable &= parity[j] == flip
                else:
                    parity[j] = flip
                    todo.append(j)
        visited.update(parity)
        if not orientable or len(parity) < 3:
            continue
        flips = sum(parity.values())
        if flips:
            stats["inconsistent_patches"] += 1
        elif boundary.isdisjoint(parity):
            volume = sum(sum(a*b for a, b in zip(faces[i][0], normal(*faces[i]))) for i in parity)
            if volume > 0:
                stats["inward_shells"] += 1
    return stats


def tmd_objects(blob):
    """Both retail MINI TMD banks use unlit G3 and FT3 primitives with trailing vertex indices."""
    data = lzss.decompress(blob)
    magic, flags, count = struct.unpack_from("<III", data)
    if (magic, flags) != (0x41, 0) or 12 + count * 28 > len(data):
        raise ValueError("invalid TMD header")
    for i in range(count):
        vp, nv, no, nn, pp, npoly, _ = struct.unpack_from("<7I", data, 12 + 28*i)
        if 12 + max(vp + 8*nv, no + 8*nn, pp) > len(data):
            raise ValueError("TMD object exceeds bank")
        vertices = [struct.unpack_from("<3h", data, 12 + vp + 8*j) for j in range(nv)]
        at = 12 + pp
        triangles = []
        for _ in range(npoly):
            olen, words, option, mode = struct.unpack_from("<4B", data, at)
            if (olen, words, option, mode) not in ((6, 5, 1, 0x31), (7, 6, 1, 0x25)):
                raise ValueError(f"unexpected TMD primitive {mode:#x}")
            at += 4 + 4*words
            ids = struct.unpack_from("<3H", data, at-8)
            triangles.append(("color" if mode == 0x31 else "tex", tuple(vertices[j] for j in ids)))
        yield {"name": f"object-{i:03}", "parts": 1, "clips": 0, "frames": 0, **surface_counts(triangles)}


def poses_and_tile(model):
    if any(parent >= i or parent < -1 for i, parent in enumerate(model.parents)):
        raise ValueError(f"{model.name}: invalid bone hierarchy")
    for i, clip in enumerate(model.anims):
        pose = model.poses(i)
        if len(pose) != clip.frames or not np.isfinite(pose).all() or not np.allclose(
                np.linalg.det(pose[:, :, :3, :3]), 1, atol=1e-6):
            raise ValueError(f"{model.name}: invalid transform in {clip.name}")
    tile = Image.new("RGB", (192, 108), (40, 46, 55))
    ImageDraw.Draw(tile).text((3, 2), model.name, fill="white")
    if len(model.tris):
        pose = model.poses(None)[0]
        points = posed(model, pose).reshape(-1, 3)
        for x, yaw in enumerate((24, 163)):
            camera = fit_camera(points, yaw, 5, (96, 90))
            tile.paste(draw(model, pose, camera, floor=False), (96*x, 18))
    return tile


def field_result(view, normals):
    stats = Counter()
    for _, _, mesh in view.parts():
        stats.update(packet_counts(tuple(field_packets(mesh))))
    for clip in view.animations:
        # The viewer tolerates truncated tracks. Validate native accesses separately.
        if clip.frames:
            clip.pose(clip.frames-1)
    model = from_field(view, normals)
    return model, {"parts": len(view.model.parts), **stats}


def combat_result(model):
    stats = Counter()
    parts = [b.mesh for b in model.skeleton.bones if b.mesh is not None]
    weapons = [b.mesh for w in model.weapons.values() for b in w.bones if b.mesh is not None]
    for mesh in parts + weapons:
        counts = packet_counts(tuple(combat_packets(mesh))).copy()
        if counts["triangles"] == counts["zero_area"] == 1:
            del counts["zero_area"]
            counts["empty_bone_markers"] += 1
        stats.update(counts)
    view = from_battle(model)
    notes = view.stats["problems"]
    short_tracks = []
    if model.name == "ENEMY012" and notes:
        # Retail ENEMY012 has two six-track streams for its seven-track body.
        # Verify their stored frames separately; the attachment of the seventh track is unknown.
        for slot in (14, 15):
            clip = battlemodel.Animation.parse(model.sections[model.animation_slots()[slot]], 6)
            short_tracks.append({"slot": slot, "tracks": 6, "frames": len(clip.frames)})
    return view, {"parts": len(parts), "weapons": len(weapons), "clip_notes": notes,
                  "short_tracks": short_tracks, **stats}


def read_bank(path, disc, lib):
    kind = bank_kind(path)
    if kind == "field":
        stem = Path(path).stem
        views = [lib.party(stem)] if path.endswith(".BCX") else lib.map_views(stem)
        for view in views:
            model, stats = field_result(view, lib.normals)
            if path.endswith(".BSX"):
                model.lights = lib.model_file(path).models[view.index].light or None
            yield model, stats
    elif kind in ("highway", "world", "racing"):
        yield from (field_result(v, lib.normals) for v in runtime_views(path, disc.read(path)))
    elif kind == "battle":
        model = battlemodel.BattleModel.parse(lzss.decompress(disc.read(path)), Path(path).stem)
        yield combat_result(model)
    elif kind == "potato":
        yield combat_result(partyfrog.load(disc.module(path)))
    elif kind == "summon":
        name = Path(path).name
        blob = summons._magic(disc, name)
        yield combat_result(summons.load_model(summons.model_slot(name, blob), blob))


def gallery_index(out, images, banks):
    rows = ["<!doctype html><html lang=en><meta charset=utf-8><title>Character models</title>",
            "<h1>Character models</h1><p>Each sheet shows two views of the loaded geometry. "
            "World and racing sheets use neutral lighting and omit external texture pages. "
            "TMD scenery objects have packet counts in the inventory.</p>"]
    for image in images:
        rows.append(f"<h2>{escape(str(image))}</h2>")
        for kind in sorted({b["kind"] for b in banks}):
            matches = [b for b in banks if b["kind"] == kind and str(image) in b["images"] and b["models"]]
            rows.append(f"<details><summary>{escape(kind)} · {len(matches)} banks</summary><ul>")
            for bank in matches:
                name = escape(bank["path"])
                if "sheet" in bank:
                    name = f'<a href="{escape(bank["sheet"], quote=True)}">{name}</a>'
                names = sorted({m["asset"] for m in bank["models"] if "asset" in m})
                rows.append(f"<li>{name} · {len(bank['models'])} slots {escape(', '.join(names))}</li>")
            rows.append("</ul></details>")
    (out / "index.html").write_text("\n".join(rows) + "</html>")


def scan(images, out, retail=None):
    # These one-sector ISO entries contain padding or other overlay data in the original.
    # Only classify one as such if the reference image confirms the exact bytes.
    placeholders = {f"FIELD/WM{i}.BSX" for i in range(64)}
    placeholders.update(f"FIELD/{stem}.BSX" for stem in
                        "BLACKBGF BLACKBGG BLIN69_2 FSHIP_26 HYOU14 JUNMON M_ENDO PASS Q_5 SUBIN_4 TRAP".split())
    stock = {}
    if retail is not None:
        reference = Disc.open(retail)
        try:
            stock = {p: hashlib.sha256(reference.read(p)).hexdigest() for p in placeholders
                     if reference.entry(p).size == 2048}
        finally:
            reference.close()
    out.mkdir(parents=True, exist_ok=True)
    gallery = out / "views"
    gallery.mkdir(exist_ok=True)
    inventory, versions = {}, {}
    catalogue = json.loads((config.MOD / "graphics/source/models/inventory.json").read_text())
    cast = {(row["kind"], name): row["asset"] for row in catalogue for name in row.get("instances", [])}
    summon_names = {row["file"]: row["asset"] for row in catalogue if row["kind"] == "summon"}

    failures = []
    for image in images:
        print(f"Reading {image}", flush=True)
        with closing(Disc.open(image)) as disc:
            lib = Library(disc)
            resources = sorted(e.path for e in disc.iso.entries() if bank_kind(e.path)
                               or e.path.startswith(("MINI/", "WORLD/", "MAGIC/"))
                               or e.path in ("FIELD/FIELD.TDB", "FIELD/FIELD.BIN"))
            hashes = {path: hashlib.sha256(disc.read(path)).hexdigest() for path in resources}
            inventory[str(image)] = hashes
            dependencies = (hashlib.sha256(lib.normals.tobytes()).hexdigest(),
                            *(hashes[p] for p in resources if p.endswith((".BCX", ".TDB"))))
            for path in resources:
                kind = bank_kind(path)
                if not kind:
                    continue
                key = (path, hashes[path], dependencies if kind == "field" else ())
                if key in versions:
                    versions[key]["images"].append(str(image))
                    continue
                bank = {"path": path, "kind": kind, "images": [str(image)], "models": []}
                versions[key] = bank
                if path in stock and hashes[path] == stock[path]:
                    bank["retail_placeholder"] = True
                    continue
                tiles = []
                try:
                    if kind == "tmd":
                        bank["models"] = list(tmd_objects(disc.read(path)))
                    else:
                        for model, stats in read_bank(path, disc, lib):
                            tiles.append(poses_and_tile(model))
                            asset = cast.get((f"{kind}-model", model.name))
                            if kind == "summon":
                                asset = summon_names.get(Path(path).name)
                            if asset:
                                stats["asset"] = asset
                            bank["models"].append({"name": model.name, "clips": len(model.anims),
                                                   "frames": sum(a.frames for a in model.anims), **stats})
                except (ValueError, IndexError, KeyError, struct.error) as exc:
                    failures.append({"image": str(image), "path": path, "error": str(exc)})
                    print("  exception:", path, str(exc), flush=True)
                if tiles:
                    cols = min(len(tiles), 5)
                    sheet = Image.new("RGB", (192*cols, 108*((len(tiles)+cols-1)//cols)))
                    for i, tile in enumerate(tiles):
                        sheet.paste(tile, (192*(i%cols), 108*(i//cols)))
                    name = f"{len(versions):04}-{Path(path).stem}.jpg"
                    sheet.save(gallery/name, quality=87)
                    bank["sheet"] = "views/" + name
                if path.endswith(".BSX"):
                    lib._cache.pop(path, None)
    (out/"files.json").write_text(json.dumps(inventory, indent=1))
    (out/"roster.json").write_text(json.dumps({"banks": list(versions.values()), "errors": failures}, indent=1))
    gallery_index(out, images, list(versions.values()))
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retail", type=Path, help="original image for identifying unchanged field placeholders")
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    raise SystemExit(bool(scan(args.images, args.out, args.retail)))
