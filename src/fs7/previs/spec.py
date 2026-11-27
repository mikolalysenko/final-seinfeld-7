"""Previs specs: `mod/movies/previs/<NAME>/shotNN.toml` (docs/FMV.md "Previs").

A spec stages one shot of a movie: which models stand where, what they do
frame by frame, where the camera is, and what plate sits behind them. Every
frame number in a spec is a movie frame (the storyboards' `f561–605`), so a
spec reads next to its storyboard section. Positions are metres in a z-up
world (`units = "metre"`) or, for shots driven by FF7's movie camera, FF7
field units (`units = "field"`): the camera blocks and the field's walkmesh
are in those, and `field_scale` of them make a Blender metre (512, the glTF
exports' unit). The field engine draws its models smaller than their raw
units: `model_scale` (default 0.125 with field units, the BSX model scale
512 / 4096) scales every actor to match. Checked once, on JUNELE2 against
an emulator capture of Cloud (docs/FMV.md "Previs"); unverified elsewhere.

Values between keys are linear (held before the first key and after the
last); `ease = true` on a key list smooths each segment (smoothstep).
Nothing here needs Blender: `fs7.previs.render` turns a spec into per-frame
values and hands those to `tools/blender/previs_scene.py`.
"""

from __future__ import annotations

import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

FPS = 15                       # movie frames per second
UNITS = ("metre", "field")
ENGINES = ("eevee", "workbench", "cycles")
SHAPES = ("box", "cylinder", "sphere")
FIELD_MODEL_SCALE = 0.125      # field models drawn / raw size: BSX scale 512 / 4096 (JUNELE2, emulator)
FILE = re.compile(r"shot(\d+)\.toml$")


class SpecError(ValueError):
    pass


@dataclass(frozen=True)
class Key:
    """A value at a movie frame."""
    frame: int
    value: tuple[float, ...]


@dataclass(frozen=True)
class Clip:
    """Play animation `anim` from movie frame `frame` on: its frame `start`
    shows at `frame`, at `speed` × game speed, looping or holding its end."""
    frame: int
    anim: int | str
    start: float = 0.0
    speed: float = 1.0
    loop: bool = True


@dataclass(frozen=True)
class IK:
    """Pull `bone` (and `chain` bones above it) toward keyed world positions."""
    bone: str
    chain: int
    keys: tuple[Key, ...]
    ease: bool = False


@dataclass(frozen=True)
class Actor:
    name: str
    model: str                       # field:MAP-NN | field:CLOUD | battle:NAME | path to .glb/.gltf
    cast: str
    clips: tuple[Clip, ...]
    keys: tuple[Key, ...]            # (x, y, z, yaw degrees)
    scale: tuple[float, float, float]
    ik: tuple[IK, ...] = ()
    ease: bool = False
    skeleton: str | None = None      # keypoint table for the pose pass (fs7.previs.pose)
    cg: int = 0                      # movie-grade look: subdivision levels (2 or 3), smooth shading,
                                     # soft materials (T191); 0 = the model as the game draws it
    anims: str | None = None         # take the animations from this model (same skeleton): the mod's
                                     # cast model with the map's own FF7 animations (T191)


@dataclass(frozen=True)
class Prop:
    """A stand-in object: a box, cylinder or sphere of `size` metres (x, y, z;
    a box's length runs along +y from its origin). It follows `attach`
    ("actor:bone") or keyed positions, and turns its +y toward `aim` keys."""
    name: str
    shape: str
    size: tuple[float, float, float]
    color: tuple[float, float, float]
    attach: tuple[str, str] | None
    offset: tuple[float, float, float]
    keys: tuple[Key, ...]
    aim: tuple[Key, ...]
    ease: bool = False


@dataclass(frozen=True)
class CameraKey:
    frame: int
    position: tuple[float, float, float]
    target: tuple[float, float, float]
    zoom: float | None = None
    roll: float = 0.0


@dataclass(frozen=True)
class Camera:
    source: str                      # movie | keys
    keys: tuple[CameraKey, ...] = ()
    zoom: float = 300.0              # projection distance in pixels of the 320-wide picture
    offset: int = 0                  # movie: read the camera block of frame + offset
    ease: bool = False


@dataclass(frozen=True)
class Erase:
    """Paint over a box of FF7's plate (320×224 movie pixels) on frames a–b:
    filled in from the pixels around it, so FF7's own people don't show
    through behind the stand-ins."""
    box: tuple[int, int, int, int]
    frames: tuple[int, int]


@dataclass(frozen=True)
class Plate:
    source: str = "ff7"              # ff7 | none | an image or video file
    erase: tuple[Erase, ...] = ()


@dataclass(frozen=True)
class Light:
    sun: tuple[float, float] = (30.0, 50.0)   # azimuth, elevation in degrees
    strength: float = 3.0
    ambient: float = 0.5
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)            # the sun's colour (T197: match the plate)
    ambient_color: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class Guide:
    walkmesh: str                    # a field map whose walkmesh to draw (check renders)
    color: tuple[float, float, float] = (1.0, 0.0, 1.0)


@dataclass
class Spec:
    path: Path
    movie: str
    shot: int
    first: int
    last: int
    note: str = ""
    units: str = "metre"
    field_scale: float = 512.0
    model_scale: float = 1.0
    engine: str = "eevee"
    samples: int = 16
    plate: Plate = field(default_factory=Plate)
    camera: Camera = field(default_factory=lambda: Camera("keys"))
    light: Light = field(default_factory=Light)
    actors: list[Actor] = field(default_factory=list)
    props: list[Prop] = field(default_factory=list)
    guides: list[Guide] = field(default_factory=list)

    @property
    def frames(self) -> int:
        return self.last - self.first + 1

    def metres(self, p) -> tuple[float, ...]:
        """A position in spec units -> Blender metres."""
        k = 1.0 / self.field_scale if self.units == "field" else 1.0
        return tuple(float(v) * k for v in p)


# ---- reading -----------------------------------------------------------------

def _vec(v, n: int, where: str) -> tuple[float, ...]:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return (float(v),) * n
    if not isinstance(v, list) or len(v) != n or not all(isinstance(x, (int, float)) for x in v):
        raise SpecError(f"{where}: expected {n} numbers, got {v!r}")
    return tuple(float(x) for x in v)


def _frame(v, spec_range: tuple[int, int], where: str) -> int:
    if not isinstance(v, int) or isinstance(v, bool):
        raise SpecError(f"{where}: frame must be a whole movie frame, got {v!r}")
    a, b = spec_range
    if not a <= v <= b:
        raise SpecError(f"{where}: frame {v} is outside the shot (f{a}–{b})")
    return v


def _keys(rows, n: int, names: tuple[str, ...], rng, where: str, defaults: dict | None = None) -> tuple[Key, ...]:
    """[[x.key]] rows {frame, name...} -> Keys whose value concatenates the
    named fields (each a number or a list of numbers)."""
    out = []
    for i, row in enumerate(rows or []):
        w = f"{where} key {i + 1}"
        if not isinstance(row, dict) or "frame" not in row:
            raise SpecError(f"{w}: needs a frame")
        vals: list[float] = []
        for name, size in zip(names, n if isinstance(n, tuple) else (n,)):
            v = row.get(name, (defaults or {}).get(name))
            if v is None:
                raise SpecError(f"{w}: needs {name}")
            vals += _vec(v, size, f"{w} {name}")
        out.append(Key(_frame(row["frame"], rng, w), tuple(vals)))
    frames = [k.frame for k in out]
    if frames != sorted(frames) or len(set(frames)) != len(frames):
        raise SpecError(f"{where}: keys must be in frame order, one per frame")
    return tuple(out)


def _clips(a: dict, rng, where: str) -> tuple[Clip, ...]:
    rows = a.get("clip")
    if rows is None:
        if "anim" not in a:
            raise SpecError(f"{where}: needs anim (an animation index or name) or [[actor.clip]]")
        rows = [{"frame": rng[0], **{k: a[k] for k in ("anim", "start", "speed", "loop") if k in a}}]
    out = []
    for i, c in enumerate(rows):
        w = f"{where} clip {i + 1}"
        anim = c.get("anim")
        if not isinstance(anim, (int, str)) or isinstance(anim, bool):
            raise SpecError(f"{w}: anim must be an index or a name")
        out.append(Clip(_frame(c.get("frame", rng[0]), rng, w), anim, float(c.get("start", 0)),
                        float(c.get("speed", 1.0)), bool(c.get("loop", True))))
    if [c.frame for c in out] != sorted(c.frame for c in out):
        raise SpecError(f"{where}: clips must be in frame order")
    if out[0].frame != rng[0]:
        out.insert(0, Clip(rng[0], out[0].anim, out[0].start, out[0].speed, out[0].loop))
    return tuple(out)


def _bone(v: str, where: str) -> tuple[str, str]:
    if not isinstance(v, str) or ":" not in v:
        raise SpecError(f"{where}: attach must be \"actor:bone\", got {v!r}")
    actor, bone = v.split(":", 1)
    return actor, bone


def parse(data: dict, path: Path, movie: str | None = None, shot: int | None = None) -> Spec:
    """A spec from its TOML table. `movie` and `shot` default to the file's
    place (mod/movies/previs/<NAME>/shotNN.toml)."""
    path = Path(path)
    where = str(path)
    m = FILE.search(path.name)
    movie = str(data.get("movie") or movie or path.parent.name).upper()
    shot = int(data.get("shot") or shot or (int(m[1]) if m else 0))
    if shot < 1:
        raise SpecError(f"{where}: no shot number (name the file shotNN.toml or set shot)")
    fr = data.get("frames")
    if not (isinstance(fr, list) and len(fr) == 2 and all(isinstance(x, int) for x in fr) and fr[0] <= fr[1]):
        raise SpecError(f"{where}: frames must be [first, last] movie frames of the shot")
    rng = (fr[0], fr[1])
    spec = Spec(path, movie, shot, fr[0], fr[1], note=str(data.get("note", "")))
    spec.units = data.get("units", "metre")
    if spec.units not in UNITS:
        raise SpecError(f"{where}: units must be one of {', '.join(UNITS)}")
    spec.field_scale = float(data.get("field_scale", 512))
    spec.model_scale = float(data.get("model_scale", FIELD_MODEL_SCALE if spec.units == "field" else 1.0))
    spec.engine = str(data.get("engine", "eevee")).lower()
    if spec.engine not in ENGINES:
        raise SpecError(f"{where}: engine must be one of {', '.join(ENGINES)}")
    spec.samples = int(data.get("samples", 16))

    p = data.get("plate", {})
    erase = []
    for i, e in enumerate(p.get("erase", [])):
        w = f"{where} plate.erase {i + 1}"
        box = tuple(int(v) for v in _vec(e.get("box"), 4, w + " box"))
        if not (0 <= box[0] < box[2] and 0 <= box[1] < box[3]):
            raise SpecError(f"{w}: box is [x0, y0, x1, y1] with x0 < x1, y0 < y1")
        fs = e.get("frames", list(rng))
        erase.append(Erase(box, (_frame(fs[0], rng, w), _frame(fs[1], rng, w))))
    spec.plate = Plate(str(p.get("source", "ff7")), tuple(erase))

    c = data.get("camera", {})
    source = c.get("source", "keys" if c.get("key") else "movie")
    if source not in ("movie", "keys"):
        raise SpecError(f"{where}: camera.source must be movie or keys")
    ckeys = []
    for i, k in enumerate(c.get("key", [])):
        w = f"{where} camera key {i + 1}"
        ckeys.append(CameraKey(_frame(k.get("frame"), rng, w), _vec(k.get("position"), 3, w + " position"),
                               _vec(k.get("target"), 3, w + " target"),
                               float(k["zoom"]) if "zoom" in k else None, float(k.get("roll", 0.0))))
    if source == "keys" and not ckeys:
        raise SpecError(f"{where}: camera.source = \"keys\" needs [[camera.key]] rows")
    if [k.frame for k in ckeys] != sorted({k.frame for k in ckeys}):
        raise SpecError(f"{where}: camera keys must be in frame order, one per frame")
    spec.camera = Camera(source, tuple(ckeys), float(c.get("zoom", 300.0)), int(c.get("offset", 0)),
                         bool(c.get("ease", False)))

    li = data.get("light", {})
    spec.light = Light(_vec(li.get("sun", [30, 50]), 2, where + " light.sun"), float(li.get("strength", 3.0)),
                       float(li.get("ambient", 0.5)), _vec(li.get("color", [1, 1, 1]), 3, where + " light.color"),
                       _vec(li.get("ambient_color", [1, 1, 1]), 3, where + " light.ambient_color"))

    names = set()
    for i, a in enumerate(data.get("actor", [])):
        w = f"{where} actor {a.get('name', i + 1)}"
        name = a.get("name")
        if not name or not isinstance(name, str) or name in names or ":" in name:
            raise SpecError(f"{w}: needs a unique name (no ':')")
        names.add(name)
        if not a.get("model"):
            raise SpecError(f"{w}: needs model (field:ANCNT2-02, battle:SEFIROS, or a .glb path)")
        base = {"position": a.get("position", [0, 0, 0]), "yaw": a.get("yaw", 0)}
        keys = _keys(a.get("key"), (3, 1), ("position", "yaw"), rng, w, base)
        if not keys:
            keys = (Key(rng[0], _vec(base["position"], 3, w + " position") + (float(base["yaw"]),)),)
        iks = []
        for j, ik in enumerate(a.get("ik", [])):
            wi = f"{w} ik {j + 1}"
            if not ik.get("bone"):
                raise SpecError(f"{wi}: needs bone")
            ks = _keys(ik.get("key"), 3, ("position",), rng, wi)
            if not ks:
                raise SpecError(f"{wi}: needs [[actor.ik.key]] rows")
            iks.append(IK(str(ik["bone"]), int(ik.get("chain", 2)), ks, bool(ik.get("ease", False))))
        spec.actors.append(Actor(name, str(a["model"]), str(a.get("cast", "")), _clips(a, rng, w), keys,
                                 _vec(a.get("scale", 1.0), 3, w + " scale"), tuple(iks),
                                 bool(a.get("ease", False)), a.get("skeleton"),
                                 int(a.get("cg", 0)) if not isinstance(a.get("cg"), bool) else (2 if a["cg"] else 0),
                                 str(a["anims"]) if a.get("anims") else None))

    for i, pr in enumerate(data.get("prop", [])):
        w = f"{where} prop {pr.get('name', i + 1)}"
        shape = pr.get("shape", "box")
        if shape not in SHAPES:
            raise SpecError(f"{w}: shape must be one of {', '.join(SHAPES)}")
        attach = _bone(pr["attach"], w) if "attach" in pr else None
        if attach and attach[0] not in names:
            raise SpecError(f"{w}: attach names no actor {attach[0]!r}")
        keys = _keys(pr.get("key"), 3, ("position",), rng, w)
        if not attach and not keys:
            raise SpecError(f"{w}: needs attach or [[prop.key]] positions")
        spec.props.append(Prop(str(pr.get("name", f"prop{i + 1}")), shape, _vec(pr.get("size", 0.1), 3, w + " size"),
                               _vec(pr.get("color", [0.8, 0.8, 0.8]), 3, w + " color"), attach,
                               _vec(pr.get("offset", 0.0), 3, w + " offset"), keys,
                               _keys(pr.get("aim"), 3, ("position",), rng, w + " aim"), bool(pr.get("ease", False))))

    for i, g in enumerate(data.get("guide", [])):
        if not g.get("walkmesh"):
            raise SpecError(f"{where} guide {i + 1}: needs walkmesh (a field map name)")
        spec.guides.append(Guide(str(g["walkmesh"]).upper(), _vec(g.get("color", [1, 0, 1]), 3, where + " guide")))
    return spec


def load(path: Path) -> Spec:
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise SpecError(f"{path}: {e}") from None
    return parse(data, path)


def spec_path(mod: Path, movie: str, shot: int) -> Path:
    return Path(mod) / "movies" / "previs" / movie.upper() / f"shot{shot:02d}.toml"


def find(mod: Path) -> list[Path]:
    root = Path(mod) / "movies" / "previs"
    return sorted(p for p in root.glob("*/shot*.toml") if FILE.search(p.name)) if root.exists() else []


def check_shot(spec: Spec, shots: list[dict]) -> list[str]:
    """The spec's frame range against the extraction's shot list."""
    for s in shots:
        if s["shot"] == spec.shot:
            if (s["first"], s["last"]) != (spec.first, spec.last):
                return [f"{spec.path}: frames f{spec.first}–{spec.last}, but {spec.movie} shot {spec.shot} "
                        f"is f{s['first']}–{s['last']}"]
            return []
    return [f"{spec.path}: {spec.movie} has no shot {spec.shot} (it has {len(shots)})"]


# ---- per-frame values --------------------------------------------------------

def _smooth(t: float) -> float:
    return t * t * (3 - 2 * t)


def interpolate(keys, frame: float, ease: bool = False) -> tuple[float, ...]:
    """Keys (anything with .frame and .value) at `frame`: linear between
    keys, held outside them."""
    if not keys:
        raise SpecError("no keys to interpolate")
    if frame <= keys[0].frame:
        return tuple(keys[0].value)
    for a, b in zip(keys, keys[1:]):
        if frame <= b.frame:
            t = (frame - a.frame) / (b.frame - a.frame)
            if ease:
                t = _smooth(t)
            return tuple(x + (y - x) * t for x, y in zip(a.value, b.value))
    return tuple(keys[-1].value)


def anim_frame(clip: Clip, frame: int, frames: int, anim_fps: float) -> float:
    """The animation frame `clip` shows at movie `frame`, for an animation
    of `frames` frames at `anim_fps` (FF7 field 30, battle 15). Looping
    wraps over all `frames`; holding stops on the last one. A fraction
    falls between two frames (Blender interpolates)."""
    if frames <= 1:
        return 0.0
    a = clip.start + clip.speed * (frame - clip.frame) * anim_fps / FPS
    if clip.loop:
        a %= frames
        return min(a, frames - 1.0)
    return max(0.0, min(a, frames - 1.0))


def clip_at(clips, frame: int) -> Clip:
    cur = clips[0]
    for c in clips:
        if c.frame <= frame:
            cur = c
    return cur


def camera_key_values(keys: tuple[CameraKey, ...], default_zoom: float):
    """CameraKeys as plain Keys of (position, target, zoom, roll)."""
    return [Key(k.frame, k.position + k.target + (k.zoom if k.zoom is not None else default_zoom, k.roll))
            for k in keys]


def shot_frames(spec: Spec) -> range:
    return range(spec.first, spec.last + 1)


def yaw_matrix(yaw_deg: float):
    """Rotation about +z: yaw 0 leaves a model facing -y (glTF exports face
    -y in Blender), 90 turns it to face +x."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))
