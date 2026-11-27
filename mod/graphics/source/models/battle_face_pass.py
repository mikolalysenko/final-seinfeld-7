"""Faces on the cast's battle heads: the grin off, their own eyes and a mouth on the texture (T218).

    uv run python mod/graphics/source/models/battle_face_pass.py newman      # SEFIROS and ENEMY332 in place
    uv run python mod/graphics/source/models/battle_face_pass.py kramer --out DIR

Mikola, 2026-11-11: "jerry needs a better face, it looks dumb that he is constantly
grinning like an idiot". The battle heads had a sculpted grin with teeth and FF7's own
eyes on their texture (Cloud's blue ones on Jerry, Yuffie's on Kramer). A battle model
has no FIELD.TDB: its eyes are textured polygons on the model's own TIM (4 bits, 16
colours, material `ff7_tex_palN`), which the engine draws as it is. So here

* the grin's lips and teeth are deleted and the hole is closed with skin between the
  vertices around it (face_pass.fill_holes);
* the TIM is repainted: the character's eye from face_sheets.LOOKS in the rectangle the
  head's eye polygons already sample, and a closed mouth in an unused corner;
* the mouth goes on the face as a strip of twelve small textured triangles on the skin, lifted as far
  as the head's eye polygons are (the battle heads float theirs 2-5 mm off the skin). The
  head ends with fewer polygons than it had.

Only the head mesh and the texture image change; skeleton, clips, weapons and the other
meshes stay byte for byte. A head that already has `fs7_battle_face_pass` is refused.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import face_pass as fp  # noqa: E402
import face_sheets as fs  # noqa: E402
from fs7.fieldmodel import faces as F  # noqa: E402

BATTLE = ROOT / "mod" / "models" / "battle"
# a battle mesh is stored in its bone's frame: x across, z along the bone (up the head), -y out of the face
AXES = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])


@dataclass(frozen=True)
class Spec:
    models: tuple[str, ...]                 # mod/models/battle/<M>/<M>.glb
    look: str                               # face_sheets.LOOKS
    # x0, y0, x1, y1 (face frame, metres): where the sculpted mouth is; None: eyes only, the mouth stays
    mouth_zone: tuple[float, float, float, float] | None = None
    mouth: tuple[float, float, float, float] | None = None    # the mouth image on the face: x0, y0, x1, y1
    mouth_at: tuple[int, int] = (64, 8)     # where the 96 x 48 mouth picture goes in the texture
    node: str = "bone03_mesh"
    eye_units: tuple[float, float] = (4.0, 27.5)     # sheet columns shown across the eye rectangle


def skin(s: fp.Soup) -> np.ndarray:
    """Skin by hue: the battle models' light is baked into their colours, so brightness says little."""
    c = s.srgb.mean(1)
    rg = c[:, 0] / np.maximum(c[:, 1], 1)
    return np.isin(s.mat, fp.PLAIN) & (rg > 1.18) & (rg < 1.42) & (c[:, 0] > 55) & (s.normal[:, 2] > .2)


def sculpted_mouth(s: fp.Soup, zone) -> np.ndarray:
    """Lips (red) and teeth (grey) inside the zone, and whatever lies wholly between the lips."""
    c, cen = s.srgb.mean(1), s.pos.mean(1)
    rg = c[:, 0] / np.maximum(c[:, 1], 1)
    x0, y0, x1, y1 = zone
    front = np.isin(s.mat, fp.PLAIN) & (s.normal[:, 2] > .3)
    inside = (cen[:, 0] > x0) & (cen[:, 0] < x1) & (cen[:, 1] > y0) & (cen[:, 1] < y1)
    lips = front & inside & (rg >= 1.5) & (c.max(1) > 45)
    if not lips.any():
        return lips
    lo, hi = s.pos[lips].reshape(-1, 3).min(0) - .001, s.pos[lips].reshape(-1, 3).max(0) + .001
    between = front & ((s.pos[..., :2] >= lo[:2]) & (s.pos[..., :2] <= hi[:2])).all((1, 2)) & (s.pos[..., 2].min(1) > lo[2] - .01)
    return lips | (front & inside & (rg <= 1.18)) | between


def paint(old: Image.Image, look: fs.Look, eye: tuple[int, int, int, int], aspect: float,
          units: tuple[float, float], mouth_at: tuple[int, int] | None) -> Image.Image:
    """The texture with the open eye in `eye` (pixels x0, y0, x1, y1) and, with `mouth_at`, the closed
    mouth (MW x MH) there. A 16-colour texture is redrawn whole (only the face used it); a 256-colour
    one (the final-duel models) keeps everything outside those two rectangles."""
    x0, y0, x1, y1 = eye
    w, h = x1 - x0, y1 - y0
    zx = w / (units[1] - units[0])
    zy = zx * aspect                                  # so the eye keeps its shape on the head
    canvas = fs.Canvas((w, h), (zx, zy), (units[0], fs.EYE_C[1] - h / zy / 2))
    small = len(set(old.tobytes())) <= 16
    out = Image.new("RGBA", old.size, (0, 0, 0, 0)) if small else old.convert("RGBA")
    out.paste(_stored(fs.eye_frame(look, canvas=canvas, brow=False)), (x0, y0))
    if mouth_at is not None:
        out.paste(_stored(fs.mouth_frame(look, canvas=fs.Canvas((MW, MH), (MW / 32, MW / 32), (0.0, 0.0)), bold=.62)), mouth_at)
    return out


MW, MH = 96, 48       # the mouth picture: the sheet's top rows at three texels a unit (a 48 x 24 one drew the
#                       smirk as a five-texel bar, a wedge in the final duel's close-up)
LIGHT = 0.72          # as fieldmodel.faces.LIGHT: the battle engine brightens face texels too (a brown mouth
#                       stored as drawn comes out lipstick red in the final duel's close-up)


def _stored(img: Image.Image) -> Image.Image:
    a = np.asarray(img.convert("RGBA")).astype(float)
    a[..., :3] *= LIGHT
    return Image.fromarray(a.round().astype(np.uint8), "RGBA")


def indexed(img: Image.Image, colours: int) -> bytes:
    """A palette PNG as the battle importer reads it: index 0 see-through, at most `colours` - 1 others."""
    from fs7.tim import from_rgba, to_rgba
    a = np.asarray(img.convert("RGBA"))
    clear = a[..., 3] < 128
    if colours <= 16:
        words, idx = F.reduce(img)
    else:
        keys = np.array([from_rgba(int(r), int(g), int(b)) for r, g, b in a[..., :3].reshape(-1, 3)]).reshape(a.shape[:2])
        used = np.unique(keys[~clear])
        if len(used) >= colours:
            raise ValueError(f"{len(used)} colours, the texture holds {colours - 1}")
        words = [0] + [int(w) for w in used]
        idx = np.zeros(a.shape[:2], int)
        idx[~clear] = np.searchsorted(used, keys[~clear]) + 1
    pal = []
    for wd in words:
        pal += list(to_rgba(wd)[:3])
    p = Image.fromarray(idx.astype(np.uint8), "P")
    p.putpalette(pal + [0] * (768 - len(pal)))
    buf = io.BytesIO()
    p.save(buf, "PNG", transparency=0)
    return buf.getvalue()


def battle_face_pass(src: Path, out: Path, spec: Spec) -> dict:
    g = fp.Glb(src)
    if "fs7_battle_face_pass" in g.doc.get("extras", {}):
        raise ValueError(f"{src.name} already has its battle face pass: start from the model before it")
    head = g.soup(spec.node, AXES)
    textured = np.array([m.startswith("ff7_tex") for m in head.mat])
    if not textured.any():
        raise ValueError(f"{src.name}: no textured eye polygons on {spec.node}")
    material = head.mat[textured][0]
    old = g.image(material)
    report: dict = {"recipe": "mod/graphics/source/models/battle_face_pass.py", "source_sha256": g.sha,
                    "triangles_before": len(head), "look": spec.look}
    # the eye rectangle and its shape on the head. The 256-colour final-duel textures keep a page
    # bank in their UVs (u runs 1..2 across the image): `bank` takes it off and puts it back
    eyes = head.take(textured)
    bank = np.floor(eyes.uv.reshape(-1, 2).min(0))
    px = (eyes.uv.reshape(-1, 2) - bank) * old.size
    rect = (int(np.floor(px[:, 0].min())), int(np.floor(px[:, 1].min())), int(np.ceil(px[:, 0].max())),
            int(np.ceil(px[:, 1].max())))
    side = eyes.pos[..., 0].mean(1) > 0
    xy = eyes.pos[side].reshape(-1, 3)[:, :2]
    uv = (eyes.uv[side].reshape(-1, 2) - bank) * old.size
    ppm_x = np.ptp(uv[:, 0]) / max(np.ptp(xy[:, 0]), 1e-9)
    ppm_y = np.ptp(uv[:, 1]) / max(np.ptp(xy[:, 1]), 1e-9)
    lift = float(np.median(eyes.pos[..., 2])) - float(np.median(_under(head.take(~textured), eyes.pos.mean(1))))
    report["eye"] = {"texture_rect": rect, "pixels_per_metre": [round(float(ppm_x)), round(float(ppm_y))],
                     "lift_m": round(lift, 4)}
    parts = [head]
    if spec.mouth_zone is not None:
        # the sculpted mouth off, the hole closed
        gone = sculpted_mouth(head, spec.mouth_zone)
        report["sculpted_mouth_triangles"] = int(gone.sum())
        before = len(head) - int(gone.sum())
        head, n = fp.fill_holes(head, gone, skin, open_rim=True)
        report["hole_fill_triangles"] = n
        # the corners of the old mouth carried its baked shadow: every skin corner on the fill's rim
        # takes the colour of the skin around the mouth, or the shadow stays as a dark wedge beside it
        fill = np.arange(len(head)) >= before
        rim = {fp._key(v) for t in head.pos[fill] for v in t}
        x0, y0, x1, y1 = spec.mouth_zone
        cen = head.pos.mean(1)
        near = skin(head) & ~fill & (cen[:, 0] > x0) & (cen[:, 0] < x1) & (cen[:, 1] > y0 - .02) & (cen[:, 1] < y1 + .01)
        clean = [head.col[k, c] for k in np.flatnonzero(near) for c in range(3) if fp._key(head.pos[k, c]) not in rim]
        if clean:
            tone = np.median(np.array(clean), axis=0)
            healed = 0
            for k in np.flatnonzero(np.isin(head.mat, fp.PLAIN) & (head.normal[:, 2] > 0)):
                for c in range(3):
                    if fp._key(head.pos[k, c]) in rim:
                        head.col[k, c] = tone
                        healed += 1
            report["rim_corners_recoloured"] = healed
        # the mouth: a strip of twelve small regular triangles over the part of the picture that has the art,
        # each corner on the skin and lifted as the eyes are. Copies of the fill's long thin
        # triangles carried the line too, but the PS1 maps textures without perspective and bent it
        # across them in the final duel's close-up. It is also fewer polygons: a party's battle
        # polygons share one GPU buffer that George, Elaine and Kramer already fill to 113,752 of
        # 114,688 bytes (docs/MODELS.md).
        x0, y0, x1, y1 = spec.mouth
        mx, my = spec.mouth_at
        ax0, ay0, ax1, ay1 = 14, 8, 82, 40                  # the art's texels in the picture
        gx = np.linspace(x0 + (x1 - x0) * ax0 / MW, x0 + (x1 - x0) * ax1 / MW, 7)
        gy = (y1 - (y1 - y0) * ay1 / MH, y1 - (y1 - y0) * ay0 / MH)
        surface = head.take(np.isin(head.mat, fp.PLAIN) & (head.normal[:, 2] > .2))
        up = max(lift, .002) + .001

        def corner(x, y):
            z = _under(surface, np.array([[x, y, 0.0]]))
            return [x, y, float(z.max()) + up]

        grid = [[corner(x, y) for x in gx] for y in gy]
        zmax = max(v[2] for row in grid for v in row)
        for row in grid:                                   # a corner that fell off the face: as far out as the rest
            for v in row:
                if v[2] <= up + 1e-9:
                    v[2] = zmax
        tris, uvs = [], []
        for i in range(len(gx) - 1):
            quad = [grid[0][i], grid[0][i + 1], grid[1][i + 1], grid[1][i]]
            for t in ((0, 1, 2), (0, 2, 3)):
                tris.append([quad[k] for k in t])
                uvs.append([[(mx + (quad[k][0] - x0) / (x1 - x0) * MW) / old.size[0] + bank[0],
                             (my + (y1 - quad[k][1]) / (y1 - y0) * MH) / old.size[1] + bank[1]] for k in t])
        pos = np.array(tris)
        nrm = np.zeros_like(pos)
        nrm[..., 2] = 1
        decal = fp.Soup(pos, nrm, np.ones_like(pos), np.array(uvs), np.full(len(pos), material, object))
        report["mouth"] = {"triangles": len(decal), "texture_rect": [mx, my, mx + MW, my + MH]}
        parts = [head, decal]
    # the texture
    look = fs.LOOKS[spec.look]
    art = paint(old, look, rect, float(ppm_y / ppm_x), spec.eye_units, spec.mouth_at if spec.mouth_zone is not None else None)
    g.material(material, None, indexed(art, 16 if len(set(old.tobytes())) <= 16 else 256))
    out_soup = fp.Soup.join(parts)
    g.set_soup(spec.node, out_soup, AXES, plain=fp.PLAIN)
    report["triangles_after"] = len(out_soup)
    g.doc.setdefault("extras", {})["fs7_battle_face_pass"] = report
    g.save(out)
    return report


def _under(skin_soup: fp.Soup, points: np.ndarray) -> np.ndarray:
    """The front-most surface height (z) under each point (x, y)."""
    out = []
    for p in points:
        best = None
        for t in skin_soup.pos:
            a = np.column_stack([t[1, :2] - t[0, :2], t[2, :2] - t[0, :2]])
            if abs(np.linalg.det(a)) < 1e-12:
                continue
            u, v = np.linalg.solve(a, p[:2] - t[0, :2])
            if min(u, v) >= -1e-9 and u + v <= 1 + 1e-9:
                z = t[0, 2] + u * (t[1, 2] - t[0, 2]) + v * (t[2, 2] - t[0, 2])
                best = z if best is None else max(best, z)
        if best is not None:
            out.append(best)
    return np.array(out) if out else np.array([0.0])


SPECS: dict[str, Spec] = {
    # Jerry's CLOUD and HICLOUD are built whole by jerry_ff7.py (T223), not passed over here
    # Kramer's YUFI is built whole by kramer_ff7.py (T230)
    # Newman keeps his sculpted mouth; his eyes were Sephiroth's
    "newman": Spec(("SEFIROS", "ENEMY332"), "newman", node="bone02_mesh"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name", choices=sorted(SPECS))
    ap.add_argument("--out", type=Path, help="a folder for the results (default: over the installed models)")
    ap.add_argument("--source", type=Path, help="a folder with the models from before the pass (<MODEL>.glb)")
    a = ap.parse_args()
    spec = SPECS[a.name]
    for m in spec.models:
        src = (a.source / f"{m}.glb") if a.source else BATTLE / m / f"{m}.glb"
        dst = (a.out / f"{m}.glb") if a.out else BATTLE / m / f"{m}.glb"
        print(m, json.dumps(battle_face_pass(src, dst, spec)))


if __name__ == "__main__":
    main()
