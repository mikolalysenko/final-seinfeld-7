"""Elaine's battle model on FF7's own models: Tifa's face (T227), Elena's jacket and Tifa's legs (T229).

    uv run python mod/graphics/source/models/elaine_ff7.py            # TIFA in place
    uv run python mod/graphics/source/models/elaine_ff7.py --out DIR

Mikola, 2026-11-11, after Jerry's and George's rebuilds (jerry_ff7.py, george_ff7.py): "can
you fix elaine and george now … remove painted eyes on elaine and george".

The head before was a flat doll face inside quilted hair: brows, nose and lips were polygons
laid on the face, and the eyes were four small polygons showing Tifa's red irises. Next to
Jerry and George, whose faces are FF7's own (shaded skin, FF7's eye and mouth polygons), it
was another kind of head.

References: the show stills in $FS7_WORK/art-ref/elaine (NAS, never in git), the concept sheet
mod/graphics/concept/CA-12-elaine.png, and FF7's Tifa, read from the base disc when this runs.
What makes her Elaine: a great mass of dark curls round the face and down to the shoulders,
strong dark brows, brown eyes, a closed, pleased smile, hoop earrings.

The face is Tifa's, polygon for polygon: its skin with FF7's own shading, its eight eye
polygons and its three mouth polygons, set into the opening of Elaine's hair where the doll
face was (a little back, so the hair frames it). The eye picture is recoloured (the red iris
brown, the brow darker and a line fuller) and Elaine's smile is drawn where Tifa's mouth
picture was; FF7 keeps the two in one image under two palettes, here they share one.

Her hair and her hoop earrings are the installed model's (T205's accepted head: the quilted
mass of curls reads as hers, and a plain faceted shell tried here did not): every polygon of
the old head that is hair or gold stays where it is, everything that was face, painted
feature or neck goes. A model that already has `fs7_elaine_ff7` is refused: start from the
model before it (Tifa's shadowed skin is as dark as the hair, so the sorting is for the old head).

The body (T229; Mikola, after George's rebuild: "kramer and elaine seem the same, no changes
to battle model … we need to give the same treatment to all the player character models").
With only the face changed she still stood on the kit's flat-shaded tubes. Now:

* the blazer is Elena's (the Turk: FF7's own woman in a suit jacket), her torso and both arms
  put on Tifa's skeleton part by part, each scaled along its bone, repainted black with the
  blouse where Elena's shirt and tie show, FF7's gradients kept;
* the left hand, the lower legs and the boots are Tifa's own from the disc (the same
  skeleton, nothing to fit): the hand in skin, the legs as dark tights, the boots brown;
* the long skirt stays the installed one (hips and the panels on the thighs), and with it the
  blazer's hem below the waist that meets it: FF7 has no long skirt on a kicking fighter to
  take, and Elena's jacket ends at her belt.

The purse props, the skeleton, the clips and the extras of the installed file stay. A model
that already has `fs7_elaine_ff7_body` is refused.

Nothing is stored from the disc but the model this writes.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import battle_face_pass as bp  # noqa: E402
import face_pass as fp  # noqa: E402
import jerry_ff7 as jf  # noqa: E402

BATTLE = ROOT / "mod" / "models" / "battle"
MODEL = "TIFA"
SOURCE = "TIFA"
HEAD = "bone02_mesh"
PLAIN = jf.PLAIN
AX = jf.AX

FACE_SCALE = 1.0
FACE_AT = (0.0, -0.008, -0.045)                 # Tifa's face in the hair's opening: a little down and back
EYE = 64                                        # the eye picture's cell in Tifa's texture; the mouth's is the rest
MOUTH_AT = (120, 14)                            # where Tifa's mouth polygons look for the mouth's middle
LIP, LIP_DARK = (112, 44, 44, 255), (58, 22, 20, 255)
BROW = (40, 22, 14, 255)
BROW_ROWS = 22                                  # the brow lies in the eye cell's top rows

# -- the body (T229) -------------------------------------------------------------------------
JACKET_FROM = "ENEMY296"                        # Elena
BLAZER = (26, 24, 30)
BLOUSE = (176, 164, 138)
TIGHTS = (30, 24, 26)
BOOT = (58, 36, 26)
SKIRT_SHADE = (0.72, 0.42)                      # the kept skirt: its darkest, and how much the light adds
SKIRT_LIGHT = np.array([0.35, -0.55, 0.75]) / np.linalg.norm([0.35, -0.55, 0.75])       # in a part's own frame
# Elaine's bone -> (the FF7 model, its part, Elaine's bones whose lengths the part spans, the model's, across)
PARTS = {
    "bone01": (JACKET_FROM, "bone01", ("bone02",), ("bone02",), 1.0),       # the jacket: hips to neck
    "bone26": (JACKET_FROM, "bone18", ("bone27",), ("bone19",), 1.0),       # sleeves
    "bone31": (JACKET_FROM, "bone23", ("bone32",), ("bone24",), 1.0),
    "bone27": (JACKET_FROM, "bone19", ("bone28",), ("bone20",), 1.0),
    "bone32": (JACKET_FROM, "bone24", ("bone28",), ("bone20",), 1.0),
    "bone28": (SOURCE, "bone28", None, None, 1.0),                          # her left hand (the right is the purse's)
    "bone13": (SOURCE, "bone13", None, None, 1.0),                          # lower legs
    "bone20": (SOURCE, "bone20", None, None, 1.0),
    "bone15": (SOURCE, "bone15", None, None, 1.0),                          # boots
    "bone22": (SOURCE, "bone22", None, None, 1.0),
    "bone16": (SOURCE, "bone16", None, None, 1.0),
    "bone23": (SOURCE, "bone23", None, None, 1.0),
}


def is_skin(s: fp.Soup) -> np.ndarray:
    """Tifa's skin among her head's plain triangles: her hair is a dark neutral brown, her skin runs from a
    bright cheek to a deep red shadow."""
    c = s.srgb.mean(1)
    gb, rg, lum = c[:, 1] / np.maximum(c[:, 2], 1), c[:, 0] / np.maximum(c[:, 1], 1), c.mean(1)
    return (s.mat == PLAIN) & (gb < 1.22) & ((lum > 60) | (rg > 1.7))


def kept(old: fp.Soup) -> tuple[fp.Soup, fp.Soup]:
    """The installed head's hair and its hoop earrings; the face, its painted features and the neck are left out."""
    c = old.srgb.mean(1)
    rg, gb, lum = c[:, 0] / np.maximum(c[:, 1], 1), c[:, 1] / np.maximum(c[:, 2], 1), c.mean(1)
    cen = old.pos.mean(1)
    plain = old.mat == PLAIN
    gold = plain & (c[:, 0] > 120) & (gb > 1.8) & (rg < 1.5)
    skin = plain & (rg < 1.5) & (lum > 50) & ~gold
    # brows, lips and nose shadow were small dark and red polygons on the face
    on_face = (np.abs(cen[:, 0]) < .074) & (cen[:, 1] > .04) & (cen[:, 1] < .215) & (cen[:, 2] > .045)
    hair = plain & ~gold & ~skin & ~on_face
    return old.take(hair), old.take(gold)


def border(s: fp.Soup):
    """Directed boundary edges with their original corner positions and colours."""
    edges = {}
    for t, tri in enumerate(np.rint(s.pos * fp.UNIT).astype(int)):
        for i, a in enumerate(tri):
            j = (i + 1) % 3
            key = tuple(sorted((tuple(a), tuple(tri[j]))))
            edges.setdefault(key, []).append((t, i, j))
    for owners in edges.values():
        if len(owners) == 1:
            t, i, j = owners[0]
            yield s.pos[t, [i, j]], s.col[t, [i, j]]


def plain_faces(pos, col):
    pos = np.array(pos)
    s = fp.Soup(pos, np.empty_like(pos), np.array(col), np.zeros((len(pos), 3, 2)), np.full(len(pos), PLAIN, object))
    s.nrm = np.repeat(s.normal[:, None], 3, axis=1)
    return s


def hair_lining(hair: fp.Soup) -> fp.Soup:
    rim = list(border(hair))
    centre = np.mean([p[0] for p, _ in rim], axis=0) + [0, .015, -.035]
    shade = np.mean([c[0] for _, c in rim], axis=0) * .65
    pts, cols = [], []
    for (a, b), (ca, cb) in rim:
        pts.append((b, a, centre))
        cols.append((cb, ca, shade))
    return plain_faces(pts, cols)


def nape(skin: fp.Soup) -> fp.Soup:
    """Close the rear of Tifa's face inside the curls, following her ear and jaw edges."""
    pole = np.array([0., .160, -.103])
    rim = list(border(skin))
    shade = np.mean([c[0] for _, c in rim], axis=0) * .70
    return plain_faces([(b, a, pole) for (a, b), _ in rim],
                       [(cb, ca, shade) for _, (ca, cb) in rim])


def join_stocking_cuffs(shin: fp.Soup) -> fp.Soup:
    """Replace the two buried flat discs with ledges joining stocking to cuff."""
    edges = list(border(shin))
    depth = np.rint(shin.pos[..., 2] * fp.UNIT).astype(int)
    discard = np.zeros(len(shin), bool)
    pts, cols = [], []
    for level in sorted({round(edge[0, 2] * fp.UNIT) for edge, _ in edges}):
        caps = (depth == level).all(1)
        rim = [(p, c) for p, c in edges if round(p[0, 2] * fp.UNIT) == level]
        if caps.sum() != 2 or len(rim) != 4:
            raise ValueError("expected a four-corner stocking cuff at each open ring")
        outer = np.unique(shin.pos[caps].reshape(-1, 3), axis=0)
        centre = outer.mean(0)
        tone = [shin.col[caps][(shin.pos[caps] == point).all(2)].mean(0) for point in outer]
        for (a, b), (ca, cb) in rim:
            ia, ib = (np.argmax((outer - centre) @ (point - centre)) for point in (a, b))
            pts.extend([(b, a, outer[ia]), (b, outer[ia], outer[ib])])
            cols.extend([(cb, ca, tone[ia]), (cb, tone[ia], tone[ib])])
        discard |= caps
    return fp.Soup.join([shin.take(~discard), plain_faces(pts, cols)])


def hoop_backing(hoops: fp.Soup) -> fp.Soup:
    # Give the annuli two native units of depth so the edge also reads in profile.
    depth = np.array([0, 0, -2 / fp.UNIT])
    pts = list(hoops.pos[:, ::-1] + depth)
    cols = list(hoops.col[:, ::-1] * .80)
    for (a, b), (ca, cb) in border(hoops):
        pts.extend(((b, a, a + depth), (b, a + depth, b + depth)))
        cols.extend(((cb, ca, ca * .80), (cb, ca * .80, cb * .80)))
    return plain_faces(pts, cols)


def eye_picture(ff7: Image.Image) -> Image.Image:
    """Tifa's eye picture as Elaine's: the red iris brown, the brow dark and a line fuller."""
    a = np.asarray(ff7.convert("RGBA")).astype(float)
    r, g, b, alpha = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    lum = (r + g + b) / 3
    seen = alpha > 0
    iris = seen & (r > g * 1.35) & (b >= g * .9) & (lum < 150)
    yy = np.mgrid[0:a.shape[0], 0:a.shape[1]][0]
    brow = seen & (yy <= BROW_ROWS) & (r > b * 1.3) & (g > b * 1.1) & (lum > 50) & ~iris      # the brow is the cell's top
    out = a.copy()
    out[iris, :3] = np.clip(lum[iris][:, None] * np.array([1.30, .80, .46]), 0, 255)
    out[brow, :3] = BROW[:3]
    img = Image.fromarray(out.round().astype(np.uint8), "RGBA").copy()
    px = img.load()
    for y, x in zip(*np.nonzero(brow)):                              # a line fuller, downwards
        if y + 1 < img.height and px[int(x), int(y) + 1][3] == 0:
            px[int(x), int(y) + 1] = BROW
    return img


def mouth_picture(size: tuple[int, int]) -> Image.Image:
    """Elaine's mouth where Tifa's was: closed, pleased, lips with colour."""
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy = MOUTH_AT
    d.polygon([(cx - 15, cy - 1), (cx - 6, cy + 1), (cx + 6, cy + 1), (cx + 15, cy - 1), (cx + 7, cy + 6), (cx - 7, cy + 6)], fill=LIP)
    d.line([(cx - 18, cy - 3), (cx - 15, cy - 1), (cx - 6, cy + 1), (cx + 6, cy + 1), (cx + 15, cy - 1), (cx + 18, cy - 3)],
           fill=LIP_DARK, width=1)
    d.line([(cx - 13, cy - 2), (cx - 5, cy - 1), (cx, cy), (cx + 5, cy - 1), (cx + 13, cy - 2)], fill=LIP, width=1)
    return img


def head(tifa: fp.Glb, old: fp.Soup, size, bank, tex: str, colours: int):
    s = jf.read(tifa, HEAD, AX)
    skin = s.take(is_skin(s))
    eyes, mouth = s.take(s.mat == "ff7_tex_pal0"), s.take(s.mat == "ff7_tex_pal1")
    was = np.array(tifa.image("ff7_tex_pal0").size, float)
    for part in (skin, eyes, mouth):
        part.pos = part.pos * FACE_SCALE + FACE_AT
    for part in (eyes, mouth):
        part.uv = part.uv * was / size + bank
        part.mat[:] = tex
    art = mouth_picture(tuple(int(v) for v in was))
    art.paste(eye_picture(tifa.image("ff7_tex_pal0").convert("RGBA").crop((0, 0, EYE, EYE))), (0, 0))
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    canvas.paste(art, (0, 0))
    hair, hoops = kept(old)
    # Seat the top of each hoop in the lock beside the cheek. The lower rim
    # hangs forward. A hoop entirely in the face plane floats clear in profile.
    height = hoops.pos[..., 1]
    hoops.pos[..., 2] -= 9 / fp.UNIT + .5 * (height - height.min())
    hoops.nrm = np.repeat(hoops.normal[:, None], 3, axis=1)
    out = fp.Soup.join([hair, hair_lining(hair), hoops, hoop_backing(hoops), skin, nape(skin), eyes, mouth])
    report = {"head_source": SOURCE, "face_scale": FACE_SCALE, "face_at": list(FACE_AT), "face_triangles": len(skin),
              "textured_polygons": len(eyes) + len(mouth), "hair_triangles_kept": len(hair), "hoop_triangles_kept": len(hoops),
              "old_face_triangles_removed": len(old) - len(hair) - len(hoops), "uv_bank": [float(v) for v in bank]}
    return out, bp.indexed(canvas, colours), report


def _length(g: fp.Glb, bones) -> float:
    return sum(float(np.linalg.norm(next(n for n in g.doc["nodes"] if n.get("name") == b).get("translation", [0, 0, 0])))
               for b in bones)


def _suit(s: fp.Soup) -> np.ndarray:
    """Elena's navy suit among a part's triangles (the rest is shirt, tie or skin)."""
    c = s.srgb.mean(1)
    return (c[:, 2] > c[:, 0] * 1.05) & (c.mean(1) < 110)


def blazer_waist(chest, old):
    """Join Elena's seven-corner waist to the last complete row of Elaine's peplum."""
    bottom = chest.pos[..., 2].min()
    cap = (chest.pos[..., 2] == bottom).any(1)
    upper = np.unique(chest.pos[cap].reshape(-1, 3), axis=0)
    upper = upper[upper[:, 2] > bottom]
    chest = chest.take(~cap)
    # The next row of the original fitted jacket belongs to the replaced trunk.
    # Taking whole faces by their centres used to leave an alternating set of spikes here.
    hem_z = -18 / 512
    hem = old.take(old.pos[..., 2].max(1) < hem_z + .001)
    lower = np.unique(hem.pos.reshape(-1, 3), axis=0)
    lower = lower[np.abs(lower[:, 2] - hem_z) < .001]
    if len(lower) != len(upper) or len(lower) != 7:
        raise ValueError("expected the seven native waist and hem corners")

    def ring(points, mesh):
        order = np.argsort(np.arctan2(points[:, 0], -points[:, 1]) % (2 * np.pi))
        points = points[order]
        colours = [mesh.srgb[(mesh.pos == point).all(2)].mean(0) for point in points]
        return points, colours

    lower, low_rgb = ring(lower, hem)
    upper, high_rgb = ring(upper, chest)
    pts, rgb = [], []
    for i in range(len(lower)):
        k = (i + 1) % len(lower)
        pts.extend([(lower[i], lower[k], upper[k]), (lower[i], upper[k], upper[i])])
        rgb.extend([(low_rgb[i], low_rgb[k], high_rgb[k]), (low_rgb[i], high_rgb[k], high_rgb[i])])
    band = jf.facets(pts, rgb, (0, 0, hem_z))
    return fp.Soup.join([chest, band, hem]), len(hem)


def body(container: Path, out: Path) -> dict:
    """The blazer, sleeves, left hand, lower legs and boots from FF7's own models; the skirt stays."""
    g = fp.Glb(container)
    if "fs7_elaine_ff7_body" in g.doc.get("extras", {}):
        raise ValueError(f"{container.name} already has the FF7 body: start from the model before it")
    face = jf.read(g, HEAD, AX)
    skin_tone = face.srgb[is_skin(face)].reshape(-1, 3)
    skin = skin_tone[skin_tone.mean(1) >= np.median(skin_tone.mean(1))].mean(0)
    report = {"recipe": "mod/graphics/source/models/elaine_ff7.py", "jacket_from": JACKET_FROM + " (Elena)", "legs_from": SOURCE,
              "container_sha256": g.sha, "parts": {}, "kept": ["bone09_mesh", "bone12_mesh", "bone19_mesh"]}
    with tempfile.TemporaryDirectory() as tmp:
        models = {name: jf.ff7_model(Path(tmp), name) for name in {v[0] for v in PARTS.values()}}
        for bone, (model, src, mine, his, across) in PARTS.items():
            s = jf.read(models[model], src + "_mesh")
            s = s.take(s.mat == PLAIN)
            z = _length(g, mine) / _length(models[model], his) if mine else 1.0
            s.pos = s.pos * [across, across, z]
            every = np.ones(len(s), bool)
            if model == JACKET_FROM:
                suit = _suit(s)
                c = s.srgb.mean(1)
                skin_like = ~suit & (c[:, 0] > c[:, 2] * 1.25) & (c.mean(1) > 70)        # Elena's neck
                jf.repaint(s, suit, BLAZER, keep=.7, lo=.5, hi=2.2)
                jf.repaint(s, ~suit & ~skin_like, BLOUSE, keep=.4, hi=1.2)
                jf.repaint(s, skin_like, skin, keep=.5)
            elif bone == "bone28":
                jf.repaint(s, every, skin, keep=.6)
            elif bone in ("bone13", "bone20"):
                jf.repaint(s, every, TIGHTS, keep=.6, lo=.5, hi=2.0)
                s = join_stocking_cuffs(s)
            else:
                jf.repaint(s, every, BOOT, keep=.6, hi=1.6)
            if bone == "bone01":
                s, report["blazer_hem_triangles_kept"] = blazer_waist(s, jf.read(g, "bone01_mesh"))
            s.mat[:] = PLAIN
            g.set_soup(bone + "_mesh", s, plain=(PLAIN,))
            report["parts"][bone + "_mesh"] = len(s)
    # the skirt that stays was flat colour: light baked in per corner, as FF7 bakes it into every part
    for name in report["kept"]:
        k = jf.read(g, name)
        lit = np.clip(SKIRT_SHADE[0] + SKIRT_SHADE[1] * (k.nrm @ SKIRT_LIGHT), SKIRT_SHADE[0] * .85, 1.12)
        k.col = jf.linear(np.clip(k.srgb * lit[..., None], 0, 255))
        g.set_soup(name, k, plain=(PLAIN,))
    g.doc.setdefault("extras", {})["fs7_elaine_ff7_body"] = report
    g.save(out)
    return report


def build(container: Path, out: Path) -> dict:
    g = fp.Glb(container)
    if "fs7_elaine_ff7" in g.doc.get("extras", {}):
        raise ValueError(f"{container.name} already has Tifa's face: start from the model before it")
    old = jf.read(g, HEAD, AX)
    textured = np.array([str(m).startswith("ff7_tex") for m in old.mat])
    tex = str(old.mat[textured][0])
    bank = np.floor(old.uv[textured].reshape(-1, 2).min(0))
    img = g.image(tex)
    colours = 16 if len(set(img.tobytes())) <= 16 else 256
    with tempfile.TemporaryDirectory() as tmp:
        head_soup, texture, report = head(jf.ff7_model(Path(tmp), SOURCE), old, img.size, bank, tex, colours)
    report = {"recipe": "mod/graphics/source/models/elaine_ff7.py", "ff7_source": SOURCE, "container_sha256": g.sha,
              **report, "triangles_before": len(old), "triangles": len(head_soup)}
    g.material(tex, None, texture)
    g.set_soup(HEAD, head_soup, AX, plain=(PLAIN,))
    g.doc.setdefault("extras", {})["fs7_elaine_ff7"] = report
    g.save(out)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the result (default: over the installed model)")
    a = ap.parse_args()
    src = BATTLE / MODEL / f"{MODEL}.glb"
    dst = (a.out / f"{MODEL}.glb") if a.out else src
    extras = fp.Glb(src).doc.get("extras", {})
    if "fs7_elaine_ff7" not in extras:                        # the face first (T227), then the body (T229)
        print(MODEL, "face", json.dumps(build(src, dst)))
        src = dst
    print(MODEL, "body", json.dumps(body(src, dst)))


if __name__ == "__main__":
    main()
