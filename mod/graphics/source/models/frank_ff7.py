"""Frank's battle model rebuilt on FF7's own models: Rude's body, Cid's head (T231).

    uv run python mod/graphics/source/models/frank_ff7.py            # CID in place
    uv run python mod/graphics/source/models/frank_ff7.py --out DIR

Mikola, 2026-11-11, after George's rebuild (george_ff7.py): "george looks great … we need to
give the same treatment to all the player character models". Earlier, and still binding:
"the game engine draws eyes and faces so dont paint those on the models", "we should use the
eye polygons not painted eyes to keep with the anime aesthetic", "its ok to have a smirk but
wide teeth grin is too much", "check each model side by side using jerry as a reference for
proportions".

The model before was the kit's: Cid's body recoloured (flight jacket with its flying skirt,
gauntlets, baggy trousers in boots) under a sculpted head a quarter larger than Jerry's, whose
hair read as a flat cap in the game, with polygon brows, Cid's own eye and stubble pictures
and no moustache.

References: the show stills in $FS7_WORK/art-ref/frank (NAS, never in git), the concept sheet
mod/graphics/concept/CA-18-frank.png, and FF7's models, read from the base disc when this
runs. What makes him Frank: a man of seventy; sandy hair going grey, combed up off a high
forehead and swept straight back, receding at the temples; a thin trimmed moustache; pale
eyes under brows drawn down in a scowl, bags under them; no glasses; the maroon button
cardigan over a pale shirt with a long pointed collar, khaki trousers, brown shoes.

Body: FF7's Rude (battle model ENEMY128: a man in a plain closed jacket, slacks and shoes,
the nearest thing FF7 has to a cardigan and trousers; Cid's jacket, tried first, stayed a
flight jacket), polygon for polygon, on the installed skeleton, which is Cid's with shorter
legs. Rude's skeleton is not Cid's, so every part is put on the bone that does its job here
and scaled along that bone to the length this skeleton gives it: his one-piece torso rides
the chest bone and hangs a little below its joint; his jacket's skirt, which hangs down from
his waist, is turned over onto the hip bone, which points up, and shortened to a cardigan's
hem; arms, legs and shoes go limb for limb. The two bones that carry the skirt and back flap
of Cid's jacket carry nothing. The hands are Cid's, bare: they are shaped to hold the pole.
Repainted with FF7's light-to-dark gradients kept: jacket to cardigan, the upper lapels to the
shirt's collar points, the lower ones and the closing seam to the buttoned band, shirt and tie
to the shirt in the V, slacks to khakis, black shoes to brown.

Head: Cid's face as jerry_ff7.cid_face leaves it (goggles, cigarette, pack, stubble and hair
off), a little heavier at the jaw, the nose longer and lower, ruddy, the neck thinner (Rude's
collar is closer than Cid's); the forehead carried up to a hairline that is high in the
middle and higher beside it; the hair as a faceted shell that stands straight up from that
hairline and runs back in combed ridges, close over the ears, short at the nape; FF7's eye
polygons with the eye cell recoloured grey-blue, his brows drawn into it and a bag under the
eye; the moustache and a closed, flat mouth in the mouth cell. Same head scale as Jerry and
George (1.10).

The installed file is the container: skeleton, clips, the pole and extras stay.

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
import face_pass as fp  # noqa: E402
import jerry_ff7 as jf  # noqa: E402

BATTLE = ROOT / "mod" / "models" / "battle"
MODELS = ("CID",)
SOURCE = "CID"                                  # the head, the hands
BODY = "ENEMY128"                               # Rude: the body
PLAIN = jf.PLAIN
AX = jf.AX
TEX = "ff7_tex_pal0"                            # Cid's eye palette: both cells use it now

# stored colours, sRGB (the battle engine's light lifts them)
CARDIGAN = (70, 10, 22)
PLACKET = (54, 8, 16)                           # the buttoned front, a shade darker
SHIRT = (136, 139, 146)
KHAKI = (122, 100, 70)
SHOE = (66, 38, 20)
HAIR_DARK, HAIR_LIGHT = (84, 64, 46), (172, 148, 116)
HAND, LEG = .92, 1.10                           # Cid's gloved hands a little smaller; slacks, roomier than Rude's suit

# Frank's bone -> (FF7 model, its part, the bones whose lengths the part spans here and there or None, how wide across)
PARTS = {
    "bone07": (BODY, "bone18", ("bone08", "bone19"), 1.0), "bone15": (BODY, "bone23", ("bone16", "bone24"), 1.0),    # upper arms
    "bone08": (BODY, "bone19", ("bone09", "bone20"), 1.0), "bone16": (BODY, "bone24", ("bone17", "bone25"), 1.0),    # forearms
    "bone09": (SOURCE, "bone09", None, HAND), "bone17": (SOURCE, "bone17", None, HAND),                              # Cid's hands: they hold a pole
    "bone19": (BODY, "bone05", ("bone20", "bone06"), LEG), "bone25": (BODY, "bone11", ("bone26", "bone12"), LEG),    # thighs
    "bone20": (BODY, "bone06", ("bone21", "bone07"), LEG), "bone26": (BODY, "bone12", ("bone27", "bone13"), LEG),    # shins
    "bone21": (BODY, "bone07", ("bone22", "bone08"), 1.0), "bone27": (BODY, "bone13", ("bone28", "bone14"), 1.0),    # heels
    "bone23": (BODY, "bone09", None, 1.0), "bone29": (BODY, "bone15", None, 1.0),                                    # toes
}
TORSO = ("bone02", "bone01")                    # Rude's torso, waist to collar in one part, rides Frank's chest bone
WAIST = .065                                    # ... and reaches this far below the chest joint (metres)
SKIRT = ("bone01", "bone03")                    # the jacket's skirt hangs from Rude's root; Frank's hip bone points up
SKIRT_LONG = .50                                # its length against Rude's: a cardigan's hem, not a jacket's
BUILD = .94                                     # the torso across: a slighter man than Rude
HEM = (1.0, 1.04)                               # the skirt across and front to back: it hangs over the hips
EMPTY = ("bone11", "bone12")                    # the skirt and back flap of Cid's jacket: gone
COLLAR = .40                                    # Rude's lapels above this height are the shirt's collar points
V_NECK = .25                                    # the cardigan is buttoned below this height (on Rude's torso, metres)

# -- the head (Cid's face frame, metres, before HEAD_SCALE) ------------------------------------
HEAD_SCALE = jf.HEAD_SCALE
HEAD_AT = jf.HEAD_AT
JAW = -.04                                      # a little wider towards the chin: jowls
NOSE = (.005, .007)                             # longer, and lower at the tip
TONE = (1.30, 1.25, 1.27)                       # paler than Cid, ruddy
# the hairline, right half, from the middle of the forehead round to the nape: high in front, higher at the
# temple (receding), then Jerry's line over the ear and down behind it, ending a little higher on the neck
TOP = [(0.000, 0.207, 0.136), (0.043, 0.214, 0.118), (0.080, 0.204, 0.091)]
HAIRLINE = [*TOP, jf.LINE[3], *jf.HAIRLINE[4:7], (0.047, 0.058, -0.047), (0.000, 0.056, -0.054)]
HAIR_C = np.array([0.0, 0.165, 0.015])          # the middle of the hair mass
HAIR_RX, HAIR_UP, HAIR_DOWN, HAIR_FRONT, HAIR_BACK = .124, .124, .108, .136, .122
HAIR_STANDS = (.70, .66, .50, .26, .16, .22, .30, .30, .30)      # how far off the head the hair starts, per hairline point
HAIR_ROWS = (0.0, .30, .56, .80)
POMP = np.array([0.0, .040, -.004])             # the front of it stands this much higher, straight up: a brim reads as a cap
POMP_K = (1.0, .92, .55)                        # ... at the middle, beside it, at the temple
RIDGE = .007                                    # combed back: every other line of points stands out this far
HAIR_SIDE = (112, 90, 68)                       # short hair at the temples
NECK = .72                                      # Cid's neck, thinner: Rude's collar is closer, and the head turns in it
TOP_SHADE = 1.0                                 # the upper forehead is in the light (Jerry's is under his hair)


def _edge():
    n = 16
    out = []
    for i in range(n):
        x, y, z = HAIRLINE[i if i <= 8 else 16 - i]
        out.append(np.array([x if i <= 8 else -x, y, z]))
    return out


def forehead(base) -> fp.Soup:
    """Jerry's forehead (brow to his hairline) and above it the strip up to Frank's: 40 triangles."""
    low = jf.forehead(base)
    lit = low.pos[..., 1] > .168                                       # Jerry's hairline row, shaded as under hair
    low.col = np.where(lit[..., None], jf.linear(np.clip(low.srgb * (TOP_SHADE / jf.ROW_SHADE[2]), 0, 255)), low.col)
    tris, cols = [], []

    def colour(p, k):
        return np.clip(np.asarray(base, float) * (TOP_SHADE, .84)[k] * (1 + jf.SIDE_LIGHT * p[0]), 0, 255)

    for sign in (1, -1):
        def m(p):
            return (p[0] * sign, p[1], p[2])
        a, b = jf.LINE, [*TOP, jf.LINE[3]]
        for i in range(3):
            q = [(m(a[i]), 0), (m(a[i + 1]), 0), (m(b[i + 1]), 1), (m(b[i]), 1)]
            for t in ((0, 1, 2), (0, 2, 3)):
                if i == 2 and t == (0, 1, 2):
                    continue                                           # the two lines meet at the temple
                tris.append([q[j][0] for j in t])
                cols.append([colour(*q[j]) for j in t])
    return fp.Soup.join([low, jf.facets(tris, cols, jf.SKULL)])


def hair() -> fp.Soup:
    """Frank's hair: combed up off the forehead and straight back. It stands highest over the forehead, runs
    back in ridges (every other line of points out), lies close over the ears and stops short at the nape.
    A closed shell of 144 facets on the hairline, sandy going grey."""
    n = 16
    edge = _edge()
    up = np.array([0.0, 1.0, -0.10])

    def outer(d):
        d = d / np.linalg.norm(d)
        r = np.array([HAIR_RX, HAIR_UP if d[1] > 0 else HAIR_DOWN, HAIR_FRONT if d[2] > 0 else HAIR_BACK])
        return HAIR_C + d / np.sqrt(((d / r) ** 2).sum())

    rows = [edge]
    for j, f in enumerate(HAIR_ROWS):
        ring = []
        for i, e in enumerate(edge):
            k = min(i, n - i)                               # 0 in front .. 8 behind
            d0 = (e - HAIR_C) / np.linalg.norm(e - HAIR_C)
            p = outer((1 - f) * d0 + f * up)
            if j == 0:                                      # the lip: the hair standing off the head where it starts
                p = e + (p - e) * HAIR_STANDS[k]
            if k <= 2:                                      # the pompadour
                p = p + POMP * POMP_K[k] * (1 - .55 * f)
            ridge = RIDGE * (-.4 if i % 2 else 1) * (0 if j == 0 else 1)
            ring.append(p + (p - HAIR_C) / np.linalg.norm(p - HAIR_C) * ridge)
        rows.append(ring)
    crown = HAIR_C + np.array([0, HAIR_UP - .004, -.024])           # flat on top, not a point
    tris = []
    for a, b in zip(rows, rows[1:]):
        for i in range(n):
            k = (i + 1) % n
            tris += [(a[i], a[k], b[k]), (a[i], b[k], b[i])]
    for i in range(n):
        tris.append((rows[-1][i], rows[-1][(i + 1) % n], crown))
    pos = np.array(tris)
    nrm = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    out = (nrm * (pos.mean(1) - HAIR_C)).sum(1) < 0
    pos[out] = pos[out][:, [0, 2, 1]]
    nrm = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-9)
    light = np.array([.25, .80, .55])
    light /= np.linalg.norm(light)
    d = pos - HAIR_C
    d = d / np.linalg.norm(d, axis=2, keepdims=True)
    shade = np.clip(.35 * (d @ light) + .65 * (nrm @ light)[:, None], 0, 1) ** 1.3       # baked, as FF7's hair is
    col = np.asarray(HAIR_DARK, float) + (np.asarray(HAIR_LIGHT, float) - HAIR_DARK) * shade[..., None]
    return fp.Soup(pos, np.repeat(nrm[:, None], 3, 1), jf.linear(col), np.zeros((len(pos), 3, 2)), np.full(len(pos), PLAIN, object))


# Cid's eye cell, its colours as FF7 stores them -> Frank's: a grey-blue iris, a clear white
EYE_TONES = {(0, 8, 33): (12, 16, 24), (0, 33, 90): (30, 42, 58), (8, 66, 148): (54, 74, 98), (16, 82, 181): (74, 96, 122),
             (173, 148, 115): (176, 164, 148), (189, 173, 115): (200, 190, 172), (123, 99, 74): (140, 122, 106)}
BROW, BROW_EDGE = (98, 76, 56, 255), (58, 40, 28, 255)         # sandy going grey, and the line under it
TASH = (82, 57, 49, 255)                                       # a colour Cid's eye cell has: greyer, darker than the brow


def eye_cell(ff7: Image.Image) -> Image.Image:
    """Frank's eye cell: a grey-blue iris, a clear white, a bushy sandy brow drawn down to the nose (the scowl
    is his own) and a bag under the eye."""
    img = jf.eye_base(ff7, EYE_TONES)
    d = ImageDraw.Draw(img)
    brow = [(8, 19), (16, 16), (28, 12), (40, 9), (52, 8)]
    d.line(brow, fill=BROW, width=4)
    d.line([(x, y - 2) for x, y in brow[:4]], fill=BROW, width=2)               # bushy at the nose
    d.line([(x, y + 2) for x, y in brow[:4]], fill=BROW_EDGE, width=1)
    d.line([(15, 42), (24, 45), (35, 45), (45, 42)], fill=TASH, width=1)          # the bag under the eye
    return img


def mouth_cell() -> Image.Image:
    """The thin trimmed moustache, a closed flat mouth under it, the lines from the nose to its corners."""
    img = Image.new("RGBA", (jf.CELL, jf.CELL), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.polygon([(15, 17), (21, 11), (29, 9), (32, 10), (35, 9), (43, 11), (49, 17), (43, 16), (32, 15), (21, 16)], fill=TASH)
    d.line([(16, 17), (21, 16), (32, 15), (43, 16), (48, 17)], fill=BROW_EDGE, width=1)
    d.line([(32, 10), (32, 14)], fill=BROW_EDGE, width=1)                          # parted under the nose
    d.line([(17, 24), (24, 23), (40, 23), (47, 24)], fill=jf.BROW_DARK, width=1)   # the mouth, closed
    d.line([(15, 25), (17, 24)], fill=jf.BROW_DARK, width=1)
    d.line([(47, 24), (49, 25)], fill=jf.BROW_DARK, width=1)
    d.line([(26, 29), (38, 29)], fill=jf.LINE_SOFT, width=1)                       # under the lower lip
    d.line([(12, 13), (9, 20), (10, 27)], fill=TASH, width=1)                      # nose to the mouth's corner
    d.line([(52, 13), (55, 20), (54, 27)], fill=TASH, width=1)
    return img


def head(cid: fp.Glb, size, bank, tex: str, colours: int):
    skin, eyes, mouth, base, k = jf.cid_face(cid, jaw=JAW, nose=NOSE, strap=HAIR_SIDE)
    strap = skin.srgb.mean((1, 2)) < 40
    skin.col = np.where(strap[:, None, None], skin.col, jf.linear(np.clip(skin.srgb * TONE, 0, 255)))
    jf.repaint(skin, strap & (skin.pos[..., 1].mean(1) > .09), HAIR_SIDE, keep=.3)       # what is left of Cid's strap at the temples
    q = skin.pos                                                                         # (a view)
    neck = (q[..., 1] < .012) & (q[..., 2] < .06)
    q[..., 0] = np.where(neck, q[..., 0] * NECK, q[..., 0])
    q[..., 2] = np.where(neck, q[..., 2] * NECK, q[..., 2])
    base = np.clip(base * TONE, 0, 255)
    texture = jf.face_texture(cid, eyes, mouth, eye_cell(jf.eye_source(cid)), mouth_cell(), size, bank, tex, colours)
    parts = [skin, forehead(base), jf.sideburns(np.asarray(HAIR_SIDE) * .7), eyes, mouth, hair()]
    out = fp.Soup.join(parts)
    out.pos = out.pos * HEAD_SCALE + HEAD_AT
    report = {"head_source": SOURCE, "head_scale": HEAD_SCALE, "face_triangles": len(skin) + len(parts[1]),
              "textured_polygons": len(eyes) + len(mouth), "hair_triangles": len(parts[5]) + len(parts[2]),
              "removed": {name: int(v.sum()) for name, v in k.items() if name not in ("eyes", "mouth")},
              "uv_bank": [float(v) for v in bank]}
    return out, texture, report, base


# -- the body --------------------------------------------------------------------------------

def _length(g: fp.Glb, bone: str) -> float:
    return float(np.linalg.norm(next(n for n in g.doc["nodes"] if n.get("name") == bone).get("translation", [0, 0, 0])))


def _part(src: fp.Glb, name: str) -> fp.Soup:
    s = jf.read(src, name + "_mesh")
    return s.take(s.mat == PLAIN)


def _blue(c):
    return (c[:, 2] > c[:, 0] * 1.15) & (c[:, 2] > c[:, 1] * 1.15)


def torso(rude: fp.Glb, g: fp.Glb, skin) -> tuple[fp.Soup, float]:
    """Rude's jacket as the cardigan. His lapels' upper halves are the shirt's long collar points, the lower
    halves the cardigan's front band; shirt and tie are the shirt in the V, the tie's lower end and the
    jacket's closing seam the buttoned band; the pocket square is gone."""
    s = _part(rude, TORSO[1])
    c = s.srgb.mean(1)
    cen = s.pos.mean(1)
    grey = np.ptp(c, axis=1) < 6                                      # the tie, the closing seam
    blue = _blue(c)
    flesh = ~blue & ~grey & (c[:, 0] > c[:, 2] * 1.2)                 # the neck
    pale = ~blue & ~grey & ~flesh                                     # shirt, collar, pocket square
    square = pale & (np.abs(cen[:, 0]) > .12)
    lapel = blue & (c[:, 2] < 48) & (np.abs(cen[:, 0]) < .10) & (cen[:, 1] < -.09) & (cen[:, 2] > .2)
    jf.repaint(s, (blue & ~lapel) | square, CARDIGAN, keep=.6)
    jf.repaint(s, lapel & (cen[:, 2] > COLLAR), SHIRT, keep=.3, lo=.8, hi=1.15)
    jf.repaint(s, (lapel & (cen[:, 2] <= COLLAR)) | (grey & (cen[:, 2] <= V_NECK)), PLACKET, keep=.3)
    jf.repaint(s, pale & ~square, SHIRT, keep=.45, lo=.7, hi=1.2)
    jf.repaint(s, grey & (cen[:, 2] > V_NECK), SHIRT, keep=.2, lo=.85, hi=1.1)       # no tie
    jf.repaint(s, flesh, skin, keep=.5)
    z = (_length(g, "bone03") + WAIST) / _length(rude, "bone02")
    s.pos = s.pos * [BUILD, BUILD, z] - [0, 0, WAIST]
    return s, z


def skirt(rude: fp.Glb, g: fp.Glb) -> fp.Soup:
    """The jacket below the waist: the cardigan's hem. Rude's hip bone points down from his waist, Frank's up
    from his hip joints: the part is turned over (half a turn about x) and shortened to a cardigan's length."""
    s = _part(rude, SKIRT[1])
    seam = np.abs(s.pos[..., 0]).max(1) < .004                        # where the fronts meet: the buttoned band
    jf.repaint(s, ~seam, CARDIGAN, keep=.6)
    jf.repaint(s, seam, PLACKET, keep=.3)
    s.pos = s.pos * [HEM[0], -HEM[1], -SKIRT_LONG] + [0, 0, _length(g, "bone02") - WAIST]             # waist on waist
    return s


def body(cid: fp.Glb, rude: fp.Glb, g: fp.Glb, skin) -> tuple[dict[str, fp.Soup], dict[str, float]]:
    out, scales = {}, {}
    src = {SOURCE: cid, BODY: rude}
    for bone, (model, part, span, wide) in PARTS.items():
        s = _part(src[model], part)
        z = _length(g, span[0]) / _length(rude, span[1]) if span else 1.0
        s.pos = s.pos * ([wide, wide, wide] if span is None else [wide, wide, z])
        out[bone + "_mesh"] = s
        if span:
            scales[bone] = round(z, 3)
    out[TORSO[0] + "_mesh"], scales[TORSO[0]] = torso(rude, g, skin)
    scales[TORSO[0]] = round(scales[TORSO[0]], 3)
    out[SKIRT[0] + "_mesh"] = skirt(rude, g)
    scales[SKIRT[0]] = SKIRT_LONG
    every = lambda s: np.ones(len(s), bool)  # noqa: E731
    for arm in ("bone07_mesh", "bone15_mesh", "bone08_mesh", "bone16_mesh"):
        jf.repaint(out[arm], every(out[arm]), CARDIGAN, keep=.6)
    for hand in ("bone09_mesh", "bone17_mesh"):
        jf.repaint(out[hand], every(out[hand]), skin, keep=.6)
    for leg in ("bone19_mesh", "bone25_mesh", "bone20_mesh", "bone26_mesh"):
        jf.repaint(out[leg], every(out[leg]), KHAKI, keep=.6)
    for foot in ("bone21_mesh", "bone27_mesh", "bone23_mesh", "bone29_mesh"):
        jf.repaint(out[foot], every(out[foot]), SHOE, keep=.6)
    for s in out.values():
        s.nrm = np.repeat(s.normal[:, None], 3, 1)
    return out, scales


def build(container: Path, out: Path) -> dict:
    g = fp.Glb(container)
    old = jf.read(g, "bone03_mesh", AX)
    textured = np.array([str(m).startswith("ff7_tex") for m in old.mat])
    bank = np.floor(old.uv[textured].reshape(-1, 2).min(0))
    img = g.image(TEX)
    with tempfile.TemporaryDirectory() as tmp:
        cid, rude = jf.ff7_model(Path(tmp), SOURCE), jf.ff7_model(Path(tmp), BODY)
        head_soup, texture, report, skin = head(cid, img.size, bank, TEX, 16)
        parts, scales = body(cid, rude, g, skin)
    report = {"recipe": "mod/graphics/source/models/frank_ff7.py", "ff7_source": BODY, "container_sha256": g.sha,
              **report, "bone_scales": scales, "parts": {}}
    for name, s in parts.items():
        s.mat[:] = PLAIN
        g.set_soup(name, s, plain=(PLAIN,))
        report["parts"][name] = len(s)
    for bone in EMPTY:                               # a mesh node without triangles: the build drops FF7's part
        g.doc["meshes"][g.node(bone + "_mesh")["mesh"]]["primitives"] = []    # (a node without a mesh keeps it)
    g.material(TEX, None, texture)
    g.set_soup("bone03_mesh", head_soup, AX, plain=(PLAIN,))
    report["parts"]["bone03_mesh"] = len(head_soup)
    report["triangles"] = sum(report["parts"].values())
    g.doc.setdefault("extras", {})["fs7_frank_ff7"] = report
    g.save(out)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--out", type=Path, help="a folder for the results (default: over the installed models)")
    a = ap.parse_args()
    for m in a.models:
        src = BATTLE / m / f"{m}.glb"
        print(m, json.dumps(build(src, (a.out / f"{m}.glb") if a.out else src)))


if __name__ == "__main__":
    main()
