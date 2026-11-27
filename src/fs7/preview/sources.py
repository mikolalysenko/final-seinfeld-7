"""Where a model comes from: the base disc, a built image, or a mod glTF run
through the real importer (so a preview shows what the build would put in).

    load_model("field", "CLOUD")                     # FIELD/CLOUD.BCX, base disc 1
    load_model("field", "MD1STIN-03")                # one map model
    load_model("field", "CLOUD", gltf="mod/models/field/CLOUD.glb")
    load_model("battle", "CLOUD", image="out/<branch>/final-seinfeld-7-disc1.bin")
    load_model("summon", "kujata")                   # the creature in MAGIC/KUJATA.BIN

A field party model has 3 animations of its own (stand, walk, run); each map
adds more. `anims="map:MD1STIN"` adds one map's, `anims="all"` every distinct
one on the disc (Cloud: ~500, read from all 712 BSX files in ~4 s).
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .. import config, lzss
from .model import PreviewModel, from_battle, from_field

KINDS = ("field", "battle", "summon")


@dataclass
class Loaded:
    """A model plus what the import said about it."""
    model: PreviewModel
    notes: list[str] = field(default_factory=list)       # importer notes and warnings
    errors: list[str] = field(default_factory=list)      # the import or encode failed
    extra: dict = field(default_factory=dict)            # kind-specific: file sizes, slot room, ...


class DiscCache:
    """Open discs by path, closed together."""

    def __init__(self):
        self.discs: dict[str, object] = {}

    def get(self, image: Path | str | None = None, disc: int = 1):
        from ..disc import Disc
        path = Path(image) if image else config.base_bin(disc)
        if path.suffix.lower() == ".cue":
            path = path.with_suffix(".bin")
        key = str(path.resolve())
        if key not in self.discs:
            if not config.readable(path):
                raise FileNotFoundError(f"{path} not readable (make discs / fs7 build, or the NAS is not responding)")
            self.discs[key] = Disc.open(path)
        return self.discs[key]

    def close(self) -> None:
        for d in self.discs.values():
            d.close()
        self.discs.clear()


_DISCS = DiscCache()


# -- field --------------------------------------------------------------------

_ANIM_INDEX: dict[tuple[str, int], list[tuple[str, object]]] = {}


def field_animations(disc, character: int) -> list[tuple[str, object]]:
    """Every distinct field animation of party member `character` (1-9) on
    the disc: (name "MAP-NN-k", Animation), deduplicated by content, BCX ones
    excluded."""
    import pickle

    from ..fieldmodel.psx import ModelFile
    path = Path(getattr(disc.image, "path", "") or "")
    key = (str(path) or str(id(disc)), character)
    if key in _ANIM_INDEX:
        return _ANIM_INDEX[key]
    cache = None
    if path.is_file():       # reading all 712 BSX files takes 4-7 s from the NAS: keep the result
        st = path.stat()
        cache = config.WORK / "cache" / "preview" / f"field-anims-{path.stem}-{st.st_size}-{int(st.st_mtime)}-{character}.pickle"
        try:
            _ANIM_INDEX[key] = pickle.loads(cache.read_bytes())
            return _ANIM_INDEX[key]
        except (OSError, pickle.UnpicklingError, EOFError, AttributeError):
            pass
    seen: set[str] = set()
    out = []
    for e in disc.iso.entries():
        if not (e.path.startswith("FIELD/") and e.path.endswith(".BSX")):
            continue
        try:
            mf = ModelFile.from_file(disc.read(e.path))
        except ValueError:
            continue
        stem = e.path[6:-4]
        for i, m in enumerate(mf.models):
            if m.character != character:
                continue
            first = m.first[2]
            for k, a in enumerate(m.animations):
                an = mf.animations[a]
                h = hashlib.sha1(repr((an.frames, an.channels, an.translations, an.statics,
                                       an.rotations)).encode()).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                out.append((f"{stem.lower()}-{i:02d}-{first + k if first != 0xFF else k}", an))
    _ANIM_INDEX[key] = out
    if cache is not None:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(out))
            tmp.rename(cache)
        except OSError:
            pass
    return out


def _field_view(lib, name: str, anims: str, refit=None):
    """`refit` (fieldmodel.proportions.Refit): a model with new bone lengths; the map
    animations added here (`map:`, `all`) get its hip height as the build gives them."""
    from ..fieldmodel import views
    from ..fieldmodel.psx import PARTY_FILES
    vs = views(lib, name)
    if len(vs) != 1:
        raise KeyError(f"{name}: {len(vs)} models; name one ({vs[0].name} … {vs[-1].name})")
    v = vs[0]
    extra = []
    if anims.startswith("map:") and v.character in PARTY_FILES and v.source.endswith(".BCX"):
        mv = [x for x in lib.map_views(anims[4:]) if x.character == v.character]
        if not mv:
            raise KeyError(f"{anims[4:]} has no {PARTY_FILES[v.character]}")
        own = len(v.animations)
        extra = list(zip(mv[0].anim_names[own:], mv[0].animations[own:]))
    elif anims == "all" and v.character in PARTY_FILES:
        extra = field_animations(lib.disc, v.character)
    if extra and refit is not None:
        extra = [(n, refit.apply(a) or a) for n, a in extra]
    if extra:
        v.animations = list(v.animations) + [a for _, a in extra]
        v.anim_names = list(v.anim_names) + [n for n, _ in extra]
    return v


def load_field(name: str, gltf: Path | None = None, image=None, disc: int = 1, anims: str = "own") -> Loaded:
    from ..fieldmodel import Library
    from ..fieldmodel.importer import ImportError_, import_all
    d = _DISCS.get(image, disc)
    src = f"{name.upper()} ({Path(image).name if image else f'base disc {disc}'})"
    if gltf is None:
        lib = Library(d)
        v = _field_view(lib, name, anims)
        return Loaded(from_field(v, lib.normals, src), extra={"file": v.source})
    gltf = Path(gltf)
    base = Library(d)
    try:
        with named_as(gltf, name) as src:
            result = import_all(base, [src], party_maps=[])
    except (ImportError_, ValueError, KeyError, OSError) as e:
        return Loaded(_failed(name, "field", str(e)), errors=[f"{gltf}: {e}"])
    notes = [n for r in result.reports for n in [r.summary()] + r.notes]
    lib = Library(d, overrides=result.files)
    v = _field_view(lib, name, anims, result.refits.get(name.upper()))
    extra = {"file": v.source, "packets": sum(r.packets for r in result.reports)}
    extra["imported_clips"] = [clip for report in result.reports for clip in report.animations]
    rep = next((r for r in result.reports if r.lengths), None)
    if rep is not None:                  # T145: the file's bone lengths, the animations refitted to them
        extra["lengths"], extra["root"] = rep.lengths, rep.root
        notes.append(f"proportions: {rep.proportions()}")
    errors = []
    try:
        raw = lib.model_file(v.source).build()
        orig = lzss.decompress(d.read(v.source))
        extra["bytes"] = (len(orig), len(raw))
        packed = len(lzss.compress(raw)) if raw != orig else len(d.read(v.source))
        extra["packed"] = (len(d.read(v.source)), packed)
        e = d.entry(v.source)
        extra["sectors"] = (e.sectors, -(-packed // 2048))
    except ValueError as e:
        errors.append(f"{gltf}: {e}")
    return Loaded(from_field(v, lib.normals, f"{gltf.name} via the importer"), notes, errors, extra)


@contextmanager
def named_as(gltf: Path, name: str):
    """The field importer finds its target from the file name: a path to
    `gltf` (with its .bin and images) under the model's name."""
    gltf = Path(gltf)
    if gltf.stem.upper() == name.upper():
        yield gltf
        return
    with tempfile.TemporaryDirectory(prefix="fs7-preview-") as tmp:
        dest = Path(tmp) / f"{name.upper()}{gltf.suffix}"
        shutil.copy(gltf, dest)
        if gltf.suffix.lower() == ".gltf":           # its .bin and images sit beside it
            for p in gltf.parent.iterdir():
                if p != gltf and p.suffix.lower() in (".bin", ".png"):
                    shutil.copy(p, Path(tmp) / p.name)
        from ..fieldmodel.gltf import Gltf
        from ..fieldmodel.animation_import import selection
        from ..fieldmodel.psx import PARTY_FILES
        spec = selection(Gltf(gltf).doc)
        if spec and spec.get('map_only', False):
            # import_all resolves the final rig beside a map-only source. Keep
            # that companion available when a candidate has a temporary name.
            for p in gltf.parent.iterdir():
                if p != gltf and p.stem.upper() in PARTY_FILES.values() and p.suffix.lower() in ('.glb', '.gltf'):
                    (Path(tmp)/p.name).symlink_to(p.resolve())
        yield dest


def _failed(name: str, kind: str, why: str) -> PreviewModel:
    from .model import Tris
    return PreviewModel(name, kind, f"import failed: {why}", [-1], Tris.empty(), [], [],
                        lambda i: __import__("numpy").eye(4)[None, None])


# -- battle --------------------------------------------------------------------

def load_battle(name: str, gltf: Path | None = None, image=None, disc: int = 1, weapon: int | None = 0) -> Loaded:
    from .. import battlemodel as bm
    d = _DISCS.get(image, disc)
    model = bm.load(d, name)
    src = f"{model.name} ({Path(image).name if image else f'base disc {disc}'})"
    path = bm.resolve(d, name)
    extra = {"file": path}
    if gltf is None:
        return Loaded(from_battle(model, src, weapon), extra=extra)
    try:
        new, rep = bm.import_gltf(model, Path(gltf))
        raw = new.encode()
    except (bm.ModelError, ValueError, KeyError) as e:
        return Loaded(_failed(model.name, "battle", str(e)), errors=[f"{gltf}: {e}"], extra=extra)
    notes = [f"geometry changed: {' '.join(rep.changed) or 'nothing'}; {len(rep.kept)} bones unchanged; "
             f"textures {', '.join(rep.textures) or 'unchanged'}"] + rep.warnings
    orig = d.read(path)
    extra["bytes"] = (len(lzss.decompress(orig)), len(raw))
    extra["changed"] = rep.changed
    extra["footprint"] = bm.footprint(raw, model.name).lines()
    errors = [f"{gltf}: {p}" for p in bm.budget_problems(model, raw)]     # T159: the build refuses these
    if rep.lengths:
        extra["lengths"], extra["root"] = rep.lengths, rep.root
        notes.append(f"proportions: {rep.proportions()}")
    return Loaded(from_battle(bm.BattleModel.parse(raw, model.name), f"{Path(gltf).name} via the importer", weapon),
                  notes, errors, extra)


# -- summon creatures ----------------------------------------------------------

def summon_files(name: str) -> list[str]:
    from .. import summons
    s = summons.find(int(name) if str(name).isdigit() else name)
    return [f for f in s.files if f in summons.MODEL_AT]


def load_summon(name: str, gltf: Path | None = None, image=None, disc: int = 1, file: str | None = None) -> Loaded:
    """A summon's creature: `name` is a summon (kujata, Sacamano, 8) or a
    MAGIC/ file with a creature (KUJATA.BIN); the first creature file of the
    summon unless `file` picks another."""
    from .. import battlemodel as bm
    from .. import summons
    d = _DISCS.get(image, disc)
    if name.upper() in summons.MODEL_AT:
        f = name.upper()
    else:
        files = summon_files(name)
        if not files:
            raise KeyError(f"{name} has no creature model")
        f = (file or files[0]).upper()
    data = d.read(f"MAGIC/{f}")
    blob = lzss.decompress(data) if f.endswith(".LZS") else data
    slot = summons.model_slot(f, blob)
    model = summons.load_model(slot, blob)
    extra = {"file": f"MAGIC/{f}", "room": slot.end - slot.offset}
    src = f"MAGIC/{f} ({Path(image).name if image else f'base disc {disc}'})"
    if gltf is None:
        return Loaded(from_battle(model, src, None, "summon"), extra=extra)
    try:
        new, rep = bm.import_gltf(model, Path(gltf))
        out = summons.encode_model(slot, blob, new)
    except (bm.ModelError, ValueError) as e:
        return Loaded(_failed(model.name, "summon", str(e)), errors=[f"{gltf}: {e}"], extra=extra)
    again = summons.load_model(summons.model_slot(f, out), out)
    extra["bytes"] = (slot.end - slot.offset, len(new.encode()))
    notes = [f"geometry changed: {' '.join(rep.changed) or 'nothing'}"] + rep.warnings
    if rep.lengths:
        extra["lengths"], extra["root"] = rep.lengths, rep.root
        notes.append(f"proportions: {rep.proportions()}")
    return Loaded(from_battle(again, f"{Path(gltf).name} via the importer", None, "summon"), notes, [], extra)


def load(kind: str, name: str, gltf=None, image=None, disc: int = 1, **kw) -> Loaded:
    if kind == "field":
        return load_field(name, gltf, image, disc, kw.get("anims", "own"))
    if kind == "battle":
        return load_battle(name, gltf, image, disc, kw.get("weapon", 0))
    if kind == "summon":
        return load_summon(name, gltf, image, disc, kw.get("file"))
    raise ValueError(f"kind must be one of {KINDS}")


def mod_gltf(kind: str, name: str) -> Path | None:
    """The model's glTF in mod/, if there is one."""
    if kind == "field":
        from ..fieldmodel.mod import SUFFIXES, folder
        for s in SUFFIXES:
            p = folder(config.MOD) / f"{name.upper()}{s}"
            if p.exists():
                return p
        return None
    if kind == "battle":
        from ..battlemodel import mod_models
        found, _ = mod_models(config.MOD)
        return found.get(name.upper())
    return None
