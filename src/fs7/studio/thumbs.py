"""Server-side previews for the review board (T093, absorbs T090), and
`fs7 review verify`.

Every card shows FF7's original next to the current version for each
pipeline stage (fs7.review). The board asks for a picture by asset, stage
and side; `previews` says what that picture is (a render spec), and
`Thumbs` makes it once and keeps the PNG in the review store's thumbs/,
keyed by a hash of the spec (which carries the content hash, so a new
version gets a new picture and nobody renders the same thing twice):

* model, turntable, clip (a GIF of one animation): field, battle and summon
  models through T079's PS1-style software renderer (`fs7.preview`), FF7's
  original from the base disc, the mod side
  through the studio's importer path (`studio.models.Models`: glTF import,
  mod/graphics/tim and summon [textures]), so it is what the build gets;
* sprite: menu portraits, the naming-screen portraits, TIM textures and UI,
  decoded from the disc for the original and *encoded the way the build
  does* for the mod (Tim.import_image, textures.apply, rawrgb.encode), then
  decoded again: a PNG the build can't take fails here, not in the build;
* image: concept sheets, WIP exports, template sheets, keyframes (downscaled);
* candidate: a concept candidate (T115's images on the NAS, T116) as a small
  JPEG for the gallery grid, keyed by the candidate's sha1;
* frame: one frame of a movie (the original, a generated shot, the encoded
  replacement) with ffmpeg.

`verify` renders every card's original and current preview for every stage
that has content and reports what failed: an exception, a missing source,
or a blank picture.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from .. import config, review

VERSION = 2                    # bump when a renderer changes: every cached picture is made again
CARD = 192                     # card thumbnails (models, sprites): square
IMAGE_MAX = 384                # concept sheets, WIP exports, keyframes, movie frames: longest side
CANDIDATE_MAX = 360            # concept candidates in the gallery grid (JPEG): longest side
CANDIDATE_GROUND = (255, 255, 255)   # what a transparent candidate is flattened onto (run.flat's white)
BACKGROUND = (13, 11, 10)      # the board's thumbnail background (studio.css .thumbs)
MOVIE_FPS = 15


class RenderError(Exception):
    """A preview that can't be made: a missing source, an import that fails."""


class Hidden(Exception):
    """Nothing to draw on purpose (a hidden summon creature)."""


def spec_key(spec: dict) -> str:
    """The cache name of a preview: a hash of what it shows (a caption, "label", doesn't count)."""
    spec = {k: v for k, v in spec.items() if k != "label"}
    return f"v{VERSION}-" + hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:24]


# -- what each card shows -------------------------------------------------------------------------

def _file_hash(p: Path) -> str:
    try:
        st = p.stat()
    except OSError:
        return "missing"
    return f"{st.st_size}-{st.st_mtime_ns}"


def previews(row: dict, stage: dict, mod: Path | None = None, store: review.Store | None = None) -> dict:
    """{"original": spec | {"text"} | None, "current": ...} for one stage of
    a board row (review.row). Specs are plain dicts (`Thumbs.render`)."""
    mod = mod or config.MOD
    view, s = row["view"], stage["stage"]
    if "music" in view:                              # a music cue: audio and spectrograms (studio/musicboard.py)
        from .musicboard import previews as music_previews
        return music_previews(row, stage)
    if "previews" in stage.get("info", {}):          # a stage that names its own pictures (review.STAGE_HOOKS)
        return {"original": None, "current": None, **stage["info"]["previews"]}
    snap = stage["snapshot"] if stage.get("snapshot") and stage["snapshot"] != stage["hash"] else None
    here = stage["hash"] not in (None, review.ORIGINAL)
    side = {"side": "mod", "hash": snap or stage["hash"], "snapshot": snap} if (snap or here) else None
    orig = cur = None
    if s == "final":
        if "model" in view and view["model"].get("name"):
            m = view["model"]
            pose = {"pose": m["pose"]} if m.get("pose") else {}
            orig = {"type": "model", "kind": m["kind"], "name": m["name"], "side": "original", **pose}
            if side:
                cur = {"type": "model", "kind": m["kind"], "name": m["name"], **pose, **side}
                if m["kind"] == "field" and not snap:
                    cur["face_sheets"] = review.files_hash(["models/field/faces"], mod)
        elif "sprite" in view:
            sp = view["sprite"]
            orig = {"type": "sprite", **sp, "side": "original"}
            if side:
                cur = {"type": "sprite", **sp, **side}
                if sp["how"] == "tims":           # FF7's side shows the same TIMs as the replacements
                    from .. import textures
                    root = ((store or review.Store()).snapshot_dir(snap) if snap else None) or mod
                    orig["replaced"] = [[r.part, r.offset, r.palette] for r in textures.find(root)[0]
                                        if r.path == sp["file"]]
        elif "movie" in view:
            name = view["movie"]["name"]
            orig = {"type": "image", "root": "work", "path": f"movies/{name}/sheet.jpg"}
            enc = next((x for x in row["stages"] if x["stage"] == "encoded"), None)
            if enc and enc["has"]:
                cur = {"type": "frame", "root": "out", "video": enc["info"]["video"], "frame": None,
                       "hash": enc["hash"]}
        return {"original": orig, "current": cur}
    if s == "concept":
        sheets = stage["info"].get("sheets", []) if not snap else stage["files"]
        if sheets:
            cur = {"type": "image", "root": "snapshot" if snap else "mod", "path": sheets[0],
                   "snapshot": snap, "hash": stage["hash"]}
        elif stage["info"].get("cover"):          # no sheet exported yet: the pick, else the newest candidate
            cur = candidate_spec(stage["info"]["cover"])
        return {"original": None, "current": cur}
    if s == "wip":
        files = stage["files"]
        if files:
            cur = {"type": "image", "root": "snapshot" if snap else "mod", "path": files[0], "snapshot": snap,
                   "hash": stage["hash"]}
        return {"original": None, "current": cur}
    if s == "template":
        info = stage["info"]
        if stage["hash"]:
            index = info.get("index", {})       # T094: {thumb, sheets: [{file, title, role}], files: [...]}
            pic = index.get("thumb") or index.get("preview") or next(
                (i.get("file") for i in index.get("sheets", index.get("images", [])) if i.get("file")), None)
            cur = {"type": "image", "root": "work", "path": f"{info['dir']}/{pic}", "hash": stage["hash"]} \
                if pic else {"text": "template without images"}
        return {"original": None, "current": cur}
    if s == "ingame":
        shots = stage["info"].get("shots", [])
        if shots:
            sh = shots[0]
            cur = {"type": "image", "root": "store", "path": sh["file"]} if sh.get("file") else \
                {"type": "image", "root": "out", "path": sh["out"]}
            cur["hash"] = sh.get("time") or sh.get("out")
        return {"original": None, "current": cur}
    shot = view.get("shot") or {}
    movie = shot.get("movie") or view.get("movie", {}).get("name")
    first, last = shot.get("first"), shot.get("last")
    if s == "storyboard":
        if shot and first is not None:
            orig = {"type": "image", "root": "work", "path": f"movies/{movie}/shots/{first:04d}.png"}
        elif not shot:
            orig = {"type": "image", "root": "work", "path": f"movies/{movie}/sheet.jpg"}
        cur = {"text": "storyboard"} if stage["hash"] else None
        return {"original": orig, "current": cur}
    if s == "keyframe":
        refs, keys = stage["info"].get("refs", []), stage["info"].get("keys", [])
        if refs:
            orig = {"type": "image", "root": "work", "path": refs[0]}
        elif first is not None:
            orig = {"type": "image", "root": "work", "path": f"movies/{movie}/shots/{first:04d}.png"}
        if keys:
            cur = {"type": "image", "root": "work", "path": keys[0], "hash": stage["hash"]}
        elif stage["info"].get("cover"):          # KF- candidates (T116), none exported as key.png yet
            cur = candidate_spec(stage["info"]["cover"])
        return {"original": orig, "current": cur}
    if s == "layout":
        if first is not None:
            orig = {"type": "image", "root": "work", "path": f"movies/{movie}/shots/{first:04d}.png"}
        if here:
            cur = {"type": "frame", "root": "work", "video": f"movies/{movie}/gen/shot{shot['shot']:02d}/out.mp4",
                   "frame": None, "hash": stage["hash"]}
        return {"original": orig, "current": cur}
    if s == "encoded":
        if stage["hash"]:
            mid = (first + last) // 2 if first is not None and last is not None else None
            orig = {"type": "frame", "root": "work", "video": f"movies/{movie}/{movie}.mp4", "frame": mid}
            cur = {"type": "frame", "root": "out", "video": stage["info"]["video"], "frame": mid, "hash": stage["hash"]}
        return {"original": orig, "current": cur}
    return {"original": None, "current": None}


def candidate_spec(c: dict, full: bool = False) -> dict:
    """A concept candidate's gallery thumbnail ({path, sha1} from review's stage info): named by its sha1.
    `full`: the full-size picture flattened onto the sheet's light ground (a transparent candidate)."""
    return {"type": "candidate-full" if full else "candidate", "root": "work", "path": c["path"], "hash": c["sha1"],
            "ground": "light"}


# -- making pictures ----------------------------------------------------------------------------------

class Thumbs:
    """Render previews and keep them in `cache` (the review store's thumbs/)."""

    def __init__(self, cache: Path, mod: Path, store: review.Store | None = None, disc=None, models=None):
        self.cache = cache
        self.mod = mod
        self.store = store or review.Store()
        self._disc = disc
        self._models = models
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self._disc_lock = threading.Lock()        # the disc file handle and Models' LRU cache are not thread-safe

    @property
    def disc(self):
        if self._disc is None:
            from ..disc import Disc
            path = config.base_bin(1)
            if not config.readable(path):
                raise RenderError(f"{path} not readable (make discs, or the NAS is not responding)")
            self._disc = Disc.open(path)
        return self._disc

    @property
    def models(self):
        if self._models is None:
            from .models import Models
            self._models = Models(self.disc, self.mod)
        return self._models

    def path(self, spec: dict) -> Path:
        ext = {"clip": "gif", "audio": "mp3", "candidate": "jpg"}.get(spec.get("type"), "png")   # candidate-full: png
        return self.cache / f"{spec_key(spec)}.{ext}"

    def cached(self, spec: dict) -> Path | None:
        p = self.path(spec)
        return p if p.exists() else None

    def get(self, spec: dict, fresh: bool = False) -> Path:
        """The cached PNG, rendering it first if needed (once, even when
        several requests ask at the same time)."""
        out = self.path(spec)
        if out.exists() and not fresh:
            return out
        if fresh and spec.get("type") == "spectrogram":
            self.get(spec["audio"], fresh=True)          # --fresh: the audio it shows too, not only the picture
        with self._guard:
            lock = self._locks.setdefault(out.name, threading.Lock())
        with lock:
            if out.exists() and not fresh:
                return out
            img = self.render(spec)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(f".{out.stem}.{threading.get_ident()}.tmp")
            if isinstance(img, bytes):           # audio (music cues, T103): MP3
                tmp.write_bytes(img)
            elif isinstance(img, list):            # an animation clip: a looping GIF at the game's rate
                img[0].save(tmp, "GIF", save_all=True, append_images=img[1:], loop=0,
                            duration=int(1000 / spec.get("fps", 15)), disposal=2)
            elif out.suffix == ".jpg":
                img.save(tmp, "JPEG", quality=82, optimize=True, progressive=True)
            else:
                img.save(tmp, "PNG")
            tmp.replace(out)
        return out

    def _root(self, spec: dict) -> Path:
        root = spec.get("root", "mod")
        if root == "snapshot" or spec.get("snapshot"):
            d = self.store.snapshot_dir(spec.get("snapshot") or "")
            if d is None:
                raise RenderError(f"no review snapshot {spec.get('snapshot')}")
            return d
        return {"mod": self.mod, "work": config.WORK, "out": config.OUT, "store": self.store.root,
                "refs": self.mod.parent / "references"}[root]

    def render(self, spec: dict) -> Image.Image:
        kind = spec.get("type")
        if kind == "model":
            return frame_model(self.preview_model(spec), spec.get("pose"))
        if kind == "turntable":
            from ..preview.render import render_turntable
            return render_turntable(self.preview_model(spec), views=4, size=(200, 200), background=BACKGROUND)
        if kind == "clip":
            from ..preview.render import render_animation
            pm = self.preview_model(spec)
            if not 0 <= spec["anim"] < len(pm.anims):
                raise RenderError(f"{spec['name']} has {len(pm.anims)} animations, not {spec['anim'] + 1}")
            frames = render_animation(pm, spec["anim"], size=(200, 200), background=BACKGROUND, floor=False)
            return [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames[:240]]
        if kind == "sprite":
            return self._sprite(spec)
        if kind == "image":
            return self._image(spec)
        if kind in ("candidate", "candidate-full"):
            # A transparent candidate goes on the sheet's light ground, as the runner's exports and contact
            # sheets do: on the board's dark ground the noise under its alpha showed as dark halos (T117).
            img = self._image(spec, CANDIDATE_MAX if kind == "candidate" else 4096)
            flat = Image.new("RGBA", img.size, CANDIDATE_GROUND + (255,))
            flat.alpha_composite(img)
            return flat.convert("RGB")
        if kind == "frame":
            return self._frame(spec)
        if kind in ("audio", "spectrogram", "roll"):
            from . import musicboard
            return musicboard.render(self, spec)
        raise RenderError(f"nothing to render for {spec}")

    # -- models ---------------------------------------------------------------------------------
    def preview_model(self, spec: dict):
        """A model spec -> T079's PreviewModel (FF7's, or ours through the studio's importer path)."""
        from ..preview.model import from_battle, from_field
        from .models import ModelError
        mod = None if spec["side"] == "original" else self._root({**spec, "root": "mod"})
        with self._disc_lock:
            try:
                got = self.models.get(spec["kind"], spec["name"], mod)
            except ModelError as e:
                raise RenderError(f"{spec['kind']} {spec['name']}: {e}") from None
        if got["extra"].get("hidden"):
            raise Hidden("hidden: the creature is never drawn")
        problems = [n.removeprefix("PROBLEM: ") for n in got["notes"] if n.startswith("PROBLEM: ")]
        if problems:
            raise RenderError("; ".join(problems))
        if spec["kind"] == "field":
            return from_field(got["view"], got["lib"].normals, spec["name"])
        m = got["model"]
        return from_battle(m, spec["name"], 0 if m.weapons else None, spec["kind"])

    # -- sprites --------------------------------------------------------------------------------
    def _sprite(self, spec: dict) -> Image.Image:
        from contextlib import closing
        from .. import rawrgb, textures
        from ..disc import Disc
        from ..tim import Tim, scan
        how, file = spec["how"], spec["file"]
        mod = None if spec["side"] == "original" else self._root({**spec, "root": "mod"})
        disc_number = spec.get("disc", 1)
        try:
            if disc_number == 1:
                with self._disc_lock:
                    data = self.disc.read(file)
            else:
                with closing(Disc.open(config.base_bin(disc_number))) as disc:
                    data = disc.read(file)
        except KeyError:
            raise RenderError(f"no {file} on disc {disc_number}") from None
        if how == "portrait":
            tim = Tim.parse(data)
            if mod is not None:
                png = mod / spec["png"]
                if not png.is_file():
                    raise RenderError(f"missing mod/{spec['png']}")
                tim = Tim.parse(tim.import_image(Image.open(png)))       # what the build writes (build.portraits)
            return fit(tim.to_image(0).convert("RGBA"), CARD)
        if how == "background":                   # a map's small edits (build.backgrounds): around what they change
            from .. import background as bgmod
            name = spec["map"]
            with self._disc_lock:
                bg = bgmod.Background.from_disc(self.disc, name)
            edits, bad = bgmod.load_edits((mod or self.mod) / "backgrounds" / name)
            if bad and mod is not None:
                raise RenderError("; ".join(bad))
            before = bg.compose()
            report = bgmod.edit(bg, edits)
            if report.problems and mod is not None:
                raise RenderError("; ".join(report.problems))
            pic = before if mod is None else bg.compose()
            if report.boxes:
                x0 = max(0, min(b[0] for b in report.boxes) - 24)
                y0 = max(0, min(b[1] for b in report.boxes) - 24)
                x1 = min(pic.width, max(b[2] for b in report.boxes) + 24)
                y1 = min(pic.height, max(b[3] for b in report.boxes) + 24)
                pic = pic.crop((x0, y0, x1, y1))
            return fit(pic, IMAGE_MAX)
        if how == "naming":                       # NAMEMENU.MNU's portrait copies, as build.portraits writes them
            from ..build import NAMING_FIRST, NAMING_SLOTS, NAMING_STRIDE, naming_portraits
            if mod is not None:
                with self._disc_lock:
                    old = {s: self.disc.read(f"MENU/{s}.TIM") for s in NAMING_SLOTS}
                tims = {s: (old[s], Tim.parse(old[s]).import_image(Image.open(mod / "graphics" / "menu" / f"{s}.png")))
                        for s in NAMING_SLOTS if (mod / "graphics" / "menu" / f"{s}.png").is_file()}
                if not tims:
                    raise RenderError("no mod/graphics/menu portraits")
                data = naming_portraits(data, tims)
            tiles = [Tim.parse(data, NAMING_FIRST + NAMING_STRIDE * i).to_image(0).convert("RGBA")
                     for i in range(len(NAMING_SLOTS))]
            return contact(tiles, IMAGE_MAX)
        if how == "opening":
            from .. import lzss, opening
            if mod is not None:
                data = opening.patch(data, mod / "graphics" / "opening")
            offsets = opening.sections(data)
            pic = Image.new("RGBA", (320, 240))
            for i, x in ((17, 0), (18, 256)):
                a, b = offsets[i:i + 2]
                pic.paste(Tim.parse(lzss.decompress(data[a:b])).to_image().convert("RGBA"), (x, 0))
            if mod is not None:
                page, _, y, h = opening.credit_layout()[0]
                atlas = Tim.parse(lzss.decompress(data[offsets[page]:offsets[page+1]])).to_image().convert("RGBA")
                text = atlas.crop((0, y, opening.WIDTH, y+h))
                shadow = Image.new("RGBA", text.size, "black")
                shadow.putalpha(text.getchannel("A"))
                pic.alpha_composite(shadow, (161, 17))
                pic.alpha_composite(text, (160, 16))
            return fit(pic, IMAGE_MAX)
        if how == "title":
            cont = textures.Container(file, data)
            if mod is None:
                return fit(rawrgb.decode(bytes(cont.part("decoded"))).convert("RGBA"), IMAGE_MAX)
            png = mod / spec["png"]
            if not png.is_file():
                raise RenderError(f"missing mod/{spec['png']}")
            return fit(rawrgb.decode(rawrgb.encode(Image.open(png), size=(320, 224))).convert("RGBA"), IMAGE_MAX)
        if how == "tims":
            cont = textures.Container(file, data)
            reps = []
            if mod is not None:
                reps, problems = textures.find(mod)
                if problems:
                    raise RenderError("; ".join(problems))
                reps = [r for r in reps if r.path == file]
                if not reps:
                    raise RenderError(f"no mod/graphics/tim/{file}/ replacements")
                for r in reps:
                    textures.apply(cont, r)                               # what the build does (build.textures)
            # the same TIMs on both sides: the replaced ones, else every TIM in the file
            if spec["side"] == "original" and spec.get("replaced"):
                want = [tuple(x) for x in spec["replaced"]]
            else:
                want = [(r.part, r.offset, r.palette) for r in reps] or None
            tiles = []
            parts = [""] if cont.kind == "raw" else [k for k in cont.parts if k]
            for part in parts:
                for off, tim in scan(bytes(cont.parts[part])):
                    pal = 0
                    if want is not None:
                        hit = next((w for w in want if w[1] == off and _same_part(w[0], part)), None)
                        if hit is None:
                            continue
                        pal = hit[2]
                    try:
                        tiles.append(tim.to_image(pal if pal < max(1, tim.clut_h) else 0).convert("RGBA"))
                    except (ValueError, IndexError) as e:
                        raise RenderError(f"{file} TIM at {off:#x}: {e}") from None
            if not tiles:
                raise RenderError(f"no TIM images in {file}")
            return contact(tiles[:16], IMAGE_MAX)
        raise RenderError(f"unknown sprite kind {how}")

    # -- files ------------------------------------------------------------------------------------
    def _image(self, spec: dict, size: int = IMAGE_MAX) -> Image.Image:
        root = self._root(spec)
        p = root / spec["path"]
        if not p.is_file() and spec.get("root") == "snapshot":
            from .. import review
            for old, new in review.LEGACY_ASSET_PREFIXES:
                legacy = f"{review.WIP_DIR}/{old}"
                current = f"{review.WIP_DIR}/{new}"
                if spec["path"].startswith(current):
                    alt = root / (legacy + spec["path"].removeprefix(current))
                    if alt.is_file():
                        p = alt
                        break
        if not p.is_file():
            raise RenderError(f"missing {spec.get('root', 'mod')}:{spec['path']}")
        try:
            img = Image.open(p)
            if size < IMAGE_MAX and img.format == "JPEG":
                img.draft("RGB", (size, size))       # a JPEG decodes small
            img.load()
        except OSError as e:
            raise RenderError(f"{spec['path']}: {e}") from None
        img = img.convert("RGBA")
        img.thumbnail((size, size), Image.LANCZOS)
        return img

    def _frame(self, spec: dict) -> Image.Image:
        video = self._root(spec) / spec["video"]
        if not video.is_file():
            raise RenderError(f"missing {spec.get('root')}:{spec['video']}")
        args = ["ffmpeg", "-v", "error", "-nostdin"]
        if spec.get("frame") is not None:
            args += ["-ss", f"{(spec['frame'] + 0.5) / MOVIE_FPS:.3f}", "-i", str(video),
                     "-vf", f"scale='min({IMAGE_MAX},iw)':-2"]
        else:
            args += ["-i", str(video), "-vf", f"thumbnail=30,scale='min({IMAGE_MAX},iw)':-2"]
        args += ["-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"]
        r = subprocess.run(args, capture_output=True, timeout=120)
        if r.returncode or not r.stdout:
            raise RenderError(f"ffmpeg {spec['video']}: {r.stderr.decode(errors='replace')[-200:] or 'no frame'}")
        import io
        return Image.open(io.BytesIO(r.stdout)).convert("RGBA")


def _same_part(a: str, b: str) -> bool:
    return a == b or bool(a and b and a.split("-")[0] == b.split("-")[0])


# -- layout helpers ---------------------------------------------------------------------------------

def frame_model(pm, pose=None, size: int = CARD, fill: float = 0.86) -> Image.Image:
    """The model filling a square thumbnail at the renderer's own pixel size
    (a first render finds its screen box, the second is zoomed to fill)."""
    from ..preview.render import render_frame
    anim, fr = None, 0
    if pose:
        try:
            anim = pm.anim_index(pose)
            fr = pm.anims[anim].frames // 2
        except (KeyError, IndexError):
            anim = None                  # a mod model without that animation: its rest pose
    kw = {"anim": anim, "frame": fr, "yaw": 25, "pitch": 8, "background": BACKGROUND, "floor": False}
    first = render_frame(pm, size=(size, size), **kw)
    box = first.info.get("bbox")
    if not box:
        return first
    w, h = box[2] - box[0], box[3] - box[1]
    k = min(4.0, fill * size / max(w, h, 1))
    if k <= 1.05:
        return first
    big = int(size * k)
    img = render_frame(pm, size=(big, big), **kw)
    x0, y0, x1, y1 = img.info.get("bbox") or (0, 0, big, big)
    crop = img.crop((x0, y0, x1, y1))
    out = Image.new("RGB", (size, size), BACKGROUND)
    out.paste(crop.crop((0, 0, min(size, crop.width), min(size, crop.height))),
              ((size - min(size, crop.width)) // 2, (size - min(size, crop.height)) // 2))
    return out


def fit(img: Image.Image, size: int) -> Image.Image:
    """Pixel art scaled by a whole factor (or down) to fit `size`."""
    k = size // max(img.width, img.height)
    if k >= 2:
        return img.resize((img.width * k, img.height * k), Image.NEAREST)
    if max(img.width, img.height) > size:
        img = img.copy()
        img.thumbnail((size, size), Image.NEAREST)
    return img


def contact(tiles: list[Image.Image], size: int) -> Image.Image:
    """Several TIMs in a grid, each drawn at the same whole scale."""
    if len(tiles) == 1:
        return fit(tiles[0], size)
    cols = min(len(tiles), 4 if len(tiles) > 6 else 3)
    rows = -(-len(tiles) // cols)
    cw, ch = max(t.width for t in tiles), max(t.height for t in tiles)
    sheet = Image.new("RGBA", (cols * cw + (cols - 1) * 2, rows * ch + (rows - 1) * 2), (0, 0, 0, 0))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * (cw + 2), (i // cols) * (ch + 2)))
    return fit(sheet, size)


def blank(img: Image.Image) -> bool:
    """Nothing visible: fewer than 16 opaque pixels that differ from the
    board's background (a model that draws nothing, a sprite whose pixels all
    came out as the PS1's transparent 0x0000)."""
    import numpy as np
    a = np.asarray(img.convert("RGBA"))
    rgb = a[..., :3][a[..., 3] > 0].astype(int)
    return int((np.abs(rgb - np.array(BACKGROUND)).max(axis=1) > 6).sum()) < 16


# -- fs7 review verify ------------------------------------------------------------------------------

def foreign(spec: dict, here: str | None = None) -> bool:
    """True when a preview comes from another branch: a submitted snapshot, or a file under
    out/<other branch>/ (scenario and audio-check takes), possibly wrapped in a spectrogram."""
    if spec.get("snapshot"):
        return True
    inner = spec.get("audio") if isinstance(spec.get("audio"), dict) else spec
    if inner.get("snapshot"):
        return True
    if inner.get("root") == "out" and inner.get("path"):
        if here is None:
            from ..tasks import channel
            here = channel()
        return str(inner["path"]).split("/", 1)[0] != here
    return False


def verify(rows: list[dict], thumbs: Thumbs, fresh: bool = False, jobs: int = 4, log=print) -> dict:
    """Render every card's original and current preview for every stage that
    has content. Returns {"checked", "ok", "hidden", "failures": [...], "seconds"}."""
    t0 = time.monotonic()
    work: list[tuple[str, str, str, dict]] = []
    texts = 0
    for r in rows:
        for st in r["stages"]:
            if st["hash"] is None and not st.get("snapshot"):
                continue
            pv = previews(r, st, thumbs.mod, thumbs.store)
            for side in ("original", "current"):
                spec = pv[side]
                if spec is None:
                    if side == "original" and st["main"] and r["kind"] != "concept" and r["pipe"] != "movie":
                        work.append((r["id"], st["stage"], side, {"type": "none"}))
                    continue
                if "text" in spec:
                    texts += 1
                    continue
                work.append((r["id"], st["stage"], side, spec))
            if st.get("owner", r["id"]) == r["id"]:      # concept candidates (T116): every gallery thumbnail
                for c in st.get("info", {}).get("candidates", []):
                    work.append((r["id"], st["stage"], f"candidate {c['id']}", candidate_spec(c)))
    failures, hidden = [], 0

    def one(item):
        aid, stage, side, spec = item
        if spec.get("type") == "none":
            return item, "no original preview"
        try:
            p = thumbs.get(spec, fresh=fresh)
            with Image.open(p) as img:
                # a model or sprite that draws nothing is broken; a black movie frame or a
                # plain sheet may be real, so those only fail when there is no picture at all
                if blank(img) if spec["type"] in ("model", "sprite") else not img.width * img.height:
                    return item, "blank picture"
        except Hidden:
            return item, None
        except RenderError as e:
            return item, str(e)
        except Exception as e:            # noqa: BLE001 - verify reports, it doesn't stop
            return item, f"{type(e).__name__}: {e}"
        return item, ""

    seen: dict[str, str] = {}
    unique = []
    for item in work:
        k = spec_key(item[3])
        if k not in seen:
            seen[k] = ""
            unique.append(item)
    results: dict[str, str | None] = {}
    with ThreadPoolExecutor(max(1, jobs)) as pool:
        for item, err in pool.map(one, unique):
            results[spec_key(item[3])] = err
    warnings = []
    for aid, stage, side, spec in work:
        err = results[spec_key(spec)]
        if err is None:
            hidden += 1
        elif err:
            row = {"asset": aid, "stage": stage, "side": side, "error": err,
                   "spec": {k: v for k, v in spec.items() if k != "hash"}}
            # a submission snapshotted from another branch (an agent's unmerged work, T127) or a
            # take another branch wrote under out/<branch>/ (T135) is that branch's to fix; it
            # must not fail this checkout's make check
            (warnings if foreign(spec) else failures).append(row)
    return {"checked": len(work), "unique": len(unique), "texts": texts, "hidden": hidden,
            "failures": failures, "warnings": warnings, "seconds": round(time.monotonic() - t0, 1)}
