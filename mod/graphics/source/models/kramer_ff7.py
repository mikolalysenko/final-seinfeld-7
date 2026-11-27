"""Kramer's battle model rebuilt on FF7's own models: Reno's body, Cid's face (T230).

    uv run python mod/graphics/source/models/kramer_ff7.py            # YUFI in place
    uv run python mod/graphics/source/models/kramer_ff7.py --out DIR

Mikola, 2026-11-11: "george looks great, but kramer and elaine seem the same, no changes to
battle model. can you fix that and get them in the model viewer? we need to give the same
treatment to all the player character models". Before that: "make sure kramer is tall but
not giant head deformed", and earlier "he is tall not megalocephalic".

The model before was the kit's: flat-shaded tubes, a narrow head with Yuffie's eye picture
repainted. Next to Jerry and George (FF7's own polygons, FF7's faces) it was another kind of
figure.

References: the show stills in $FS7_WORK/art-ref/kramer (NAS, never in git), the concept sheet
mod/graphics/concept/CA-14-kramer.png, and FF7's Reno and Cid, read from the base disc when
this runs. What makes him Kramer: tall and lanky; a shock of dark hair standing straight up
off a long face, long sideburns; brows up near the hair and wide eyes; a long nose; a brown
vintage jacket over an orange print shirt, pale slacks, brown shoes.

Body: Reno's (the Turk: FF7's own lanky man in an open jacket, an untucked shirt, slacks and
shoes; Cloud's baggy soldier's trousers, tried first, stood as lumps on an upright Kramer),
polygon for polygon, put on Kramer's skeleton part by part: each part scaled along its bone
to the length that skeleton gives it (his trunk is two bones where Reno's is one: Reno's
hips ride the lower, his jacket the upper), repainted with FF7's gradients kept: the jacket
brown, the shirt orange, the slacks pale, the shoes brown. Reno's rod and ponytail are not
taken. Yuffie's skeleton as the kit refitted it stays, with its specks on the unused bones.

Head: Cid's face as jerry_ff7.cid_face leaves it, narrower at the jaw and with a longer nose;
the forehead; long sideburns; FF7's eye polygons with the eye cell recoloured and Kramer's
brows drawn high; a crooked closed mouth; and his hair built here as a tall faceted shell,
every point pushed in or out so it stands as a shock, not a cap. Head scale 1.10, as Jerry's
and George's: the three faces are one size, so he is tall and his head is not.

The installed file is the container: skeleton, clips, the books he fights with, and extras
stay. Nothing is stored from the disc but the model this writes.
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
MODEL = "YUFI"
BODY, FACE = "ENEMY048", "CID"                  # Reno; Cid
PLAIN = jf.PLAIN
AX = jf.AX

# stored colours, sRGB (the battle engine's light lifts them)
JACKET = (84, 48, 30)
SHIRT = (168, 86, 34)
SLACKS = (158, 140, 108)
SHOE = (60, 34, 22)
BELT = (48, 30, 20)
HAIR_DARK, HAIR_LIGHT = (14, 9, 8), (64, 42, 30)

# Kramer's bone -> (Reno's part, Kramer's bones whose lengths the part spans, Reno's, across)
# (a number in place of the bone lists is the scale along the bone itself)
PARTS = {
    # (his hips are not here: Reno's hip part hangs down from his root, see hips())
    "bone02": ("bone01", 0.76, None, 1.0),                               # the jacket: chest bone to neck
    "bone09": ("bone22", ("bone10",), ("bone23",), 1.0),                 # upper arms
    "bone17": ("bone27", ("bone18",), ("bone28",), 1.0),
    "bone10": ("bone23", ("bone12",), ("bone24",), 1.0),                 # forearms
    "bone18": ("bone28", ("bone19",), ("bone29",), 1.0),
    "bone21": ("bone09", ("bone22",), ("bone10",), 1.0),                 # thighs
    "bone27": ("bone15", ("bone28",), ("bone16",), 1.0),
    "bone22": ("bone10", ("bone23",), ("bone11",), 1.0),                 # shins
    "bone28": ("bone16", ("bone29",), ("bone17",), 1.0),
    "bone23": ("bone11", 0.95, None, 0.95),                              # feet and toes
    "bone29": ("bone17", 0.95, None, 0.95),
    "bone25": ("bone13", 0.95, None, 0.95),
    "bone31": ("bone19", 0.95, None, 0.95),
}

# Hips: Reno's hip part hangs from his root in a frame of its own (his legs are its children) and sat on Kramer's
# upward hip bone as a wedgie, then as a tail; Yuffie's own hips are on this very bone, so they are taken, wider.
HIPS_FROM = "bone01"
HIPS_ACROSS = (1.42, 1.30, 1.25)                # a man's hips for a girl's: across, front to back, up to the waist
HAND_FROM = "YUFI"                              # hands: Yuffie's own, on her own bones (Reno's sat twisted on them)
HANDS = ("bone12", "bone19")
HEM = 0.45                                      # the jacket's hem: this far up the hip part
HAND_SCALE = 1.25                               # a man's hands

# -- the head (Cid's face frame, metres, before HEAD_SCALE) ------------------------------------
HEAD_SCALE = jf.HEAD_SCALE
HEAD_AT = jf.HEAD_AT
JAW = .20                                       # a long, narrow face
NOSE = (.012, .005)
HAIR_C = np.array([0.0, 0.175, 0.012])
HAIR_UP = .180                                  # how far the hair stands above its middle
HAIR_TOP = (.100, .095)                         # the brush's half sizes at the top: across, front to back
HAIR_BULGE = .022                               # and how much wider it is half way up
HAIR_STANDS = (.55, .55, .45, .30, .20, .22, .26, .26, .26)      # how far off the head the hair starts, per hairline point
HAIR_ROWS = (0.0, .26, .50, .72, .90)
SHOCK = .020                                    # how far each point of the hair is pushed in or out
SHOCK_SEED = 7


def hair() -> fp.Soup:
    """Kramer's hair: 176 facets standing straight up off the hairline as a ragged brush, as wide at the top as at
    the head and wider in between."""
    n = 16
    edge = []
    for i in range(n):
        x, y, z = jf.HAIRLINE[i if i <= 8 else 16 - i]
        edge.append(np.array([x if i <= 8 else -x, y, z]))
    bump = np.random.default_rng(SHOCK_SEED).uniform(-1, 1, (len(HAIR_ROWS), n))
    rows = [edge]
    for j, f in enumerate(HAIR_ROWS):
        ring = []
        for i, e in enumerate(edge):
            k = min(i, n - i)
            flat = np.array([e[0] - HAIR_C[0], 0.0, e[2] - HAIR_C[2]])
            flat = flat / max(float(np.linalg.norm(flat)), 1e-9)
            base = e + flat * HAIR_STANDS[k] * .05                     # the lip: just off the head
            top = HAIR_C + flat * [HAIR_TOP[0], 0, HAIR_TOP[1]] + [0, HAIR_UP, 0]
            g = f ** .8
            p = base + (top - base) * g + flat * HAIR_BULGE * np.sin(np.pi * min(g, 1.0))
            push = SHOCK * (.55 * (1 if (i + j) % 2 else -1) + .45 * bump[j, i]) * (.4 if j == 0 else 1.0)
            ring.append(p + flat * push + [0, max(push, 0) * 1.2, 0])
        rows.append(ring)
    crown = HAIR_C + np.array([0.008, HAIR_UP + .012, 0.0])
    tris = []
    for a, b in zip(rows, rows[1:]):
        for i in range(n):
            k = (i + 1) % n
            tris += [(a[i], a[k], b[k]), (a[i], b[k], b[i])]
    for i in range(n):
        tris.append((rows[-1][i], rows[-1][(i + 1) % n], crown))
    pos = np.array(tris)
    mid = HAIR_C + [0, HAIR_UP * .45, 0]
    nrm = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    out = (nrm * (pos.mean(1) - mid)).sum(1) < 0
    pos[out] = pos[out][:, [0, 2, 1]]
    nrm = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-9)
    light = np.array([.25, .80, .55])
    light /= np.linalg.norm(light)
    d = pos - mid
    d = d / np.linalg.norm(d, axis=2, keepdims=True)
    shade = np.clip(.30 * (d @ light) + .70 * (nrm @ light)[:, None], 0, 1) ** 1.3
    col = np.asarray(HAIR_DARK, float) + (np.asarray(HAIR_LIGHT, float) - HAIR_DARK) * shade[..., None]
    return fp.Soup(pos, np.repeat(nrm[:, None], 3, 1), jf.linear(col), np.zeros((len(pos), 3, 2)), np.full(len(pos), PLAIN, object))


def eye_cell(ff7: Image.Image) -> Image.Image:
    """Kramer's eye cell: brown iris, a clear white, the brow a high arc up by the hair (surprise)."""
    img = jf.eye_base(ff7)
    d = ImageDraw.Draw(img)
    arch = [(8, 11), (15, 6), (25, 4), (36, 4), (46, 6), (53, 11)]
    d.line(arch, fill=jf.BROW_DARK, width=4)
    d.line([(x, y + 2) for x, y in arch[1:5]], fill=jf.BROW_DARK, width=2)
    return img


def mouth_cell() -> Image.Image:
    """A closed, lopsided grin: both corners up, one higher."""
    img = Image.new("RGBA", (jf.CELL, jf.CELL), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.line([(13, 21), (21, 24), (32, 25), (43, 23), (51, 19)], fill=jf.BROW_DARK, width=1)
    d.line([(21, 25), (32, 26), (42, 24)], fill=jf.BROW_DARK, width=1)
    d.line([(26, 31), (37, 30)], fill=jf.LINE_SOFT, width=1)
    d.line([(52, 16), (53, 20)], fill=jf.LINE_SOFT, width=1)
    return img


def head(cid: fp.Glb, size, bank, tex: str, colours: int):
    skin, eyes, mouth, base, k = jf.cid_face(cid, jaw=JAW, nose=NOSE)
    texture = jf.face_texture(cid, eyes, mouth, eye_cell(jf.eye_source(cid)), mouth_cell(), size, bank, tex, colours)
    parts = [skin, jf.forehead(base), jf.sideburns(), eyes, mouth, hair()]
    out = fp.Soup.join(parts)
    out.pos = out.pos * HEAD_SCALE + HEAD_AT
    report = {"head_source": FACE, "head_scale": HEAD_SCALE, "face_triangles": len(skin) + 30,
              "textured_polygons": len(eyes) + len(mouth), "hair_triangles": len(parts[-1]) + len(parts[2]),
              "uv_bank": [float(v) for v in bank]}
    return out, texture, report, base


# -- the body --------------------------------------------------------------------------------

def _length(g: fp.Glb, bones) -> float:
    return sum(float(np.linalg.norm(next(n for n in g.doc["nodes"] if n.get("name") == b).get("translation", [0, 0, 0])))
               for b in bones)


def _jacket(s: fp.Soup) -> np.ndarray:
    """Reno's navy suit among a part's triangles (the rest is shirt, tie or skin)."""
    c = s.srgb.mean(1)
    return (c[:, 2] > c[:, 0] * 1.05) & (c.mean(1) < 110)


def hands(yuffie: fp.Glb, skin) -> dict[str, fp.Soup]:
    """Yuffie's own hands and hips, on her own bones."""
    out = {}
    for bone in HANDS:
        s = jf.read(yuffie, bone + "_mesh")
        s = s.take(s.mat == PLAIN)
        s.pos = s.pos * HAND_SCALE
        jf.repaint(s, np.ones(len(s), bool), skin, keep=.6)
        out[bone + "_mesh"] = s
    hips = jf.read(yuffie, HIPS_FROM + "_mesh")
    hips = hips.take(hips.mat == PLAIN)
    hips.pos = hips.pos * HIPS_ACROSS
    out["bone01_mesh"] = hips
    return out


def body(reno: fp.Glb, g: fp.Glb, skin, own: dict[str, fp.Soup]) -> dict[str, fp.Soup]:
    out = dict(own)
    for bone, (src, mine, his, across) in PARTS.items():
        s = jf.read(reno, src + "_mesh")
        s = s.take(s.mat == PLAIN)
        z = mine if isinstance(mine, float) else (_length(g, mine) / _length(reno, his) if mine else 1.0)
        s.pos = s.pos * [across, across, z]
        out[bone + "_mesh"] = s
    every = lambda s: np.ones(len(s), bool)  # noqa: E731
    hips = out["bone01_mesh"]
    waist = float(hips.pos[..., 2].max())
    chest = out["bone02_mesh"]
    suit = _jacket(chest)
    jf.repaint(chest, suit, JACKET, keep=.6, hi=1.4)
    jf.repaint(chest, ~suit, SHIRT, keep=.45, hi=1.25)           # Reno's shirt front: the orange print shirt
    for arm in ("bone09_mesh", "bone17_mesh", "bone10_mesh", "bone18_mesh"):
        a = out[arm]
        suit = _jacket(a)
        jf.repaint(a, suit, JACKET, keep=.6, hi=1.4)
        jf.repaint(a, ~suit, SHIRT, keep=.45)                    # a cuff
    zc = hips.pos[..., 2].mean(1)
    hem = zc > waist * HEM                                        # the jacket hangs over the hips
    jf.repaint(hips, hem, JACKET, keep=.6, hi=1.4)
    jf.repaint(hips, ~hem, SLACKS, keep=.6)
    for leg in ("bone21_mesh", "bone27_mesh", "bone22_mesh", "bone28_mesh"):
        jf.repaint(out[leg], every(out[leg]), SLACKS, keep=.6)
    for foot in ("bone23_mesh", "bone29_mesh", "bone25_mesh", "bone31_mesh"):
        jf.repaint(out[foot], every(out[foot]), SHOE, keep=.5)
    return out


def build(container: Path, out: Path) -> dict:
    g = fp.Glb(container)
    old = jf.read(g, "bone03_mesh", AX)
    textured = np.array([str(m).startswith("ff7_tex") for m in old.mat])
    tex = str(old.mat[textured][0])
    bank = np.floor(old.uv[textured].reshape(-1, 2).min(0))
    img = g.image(tex)
    colours = 16 if len(set(img.tobytes())) <= 16 else 256
    with tempfile.TemporaryDirectory() as tmp:
        head_soup, texture, report, skin = head(jf.ff7_model(Path(tmp), FACE), img.size, bank, tex, colours)
        parts = body(jf.ff7_model(Path(tmp), BODY), g, skin, hands(jf.ff7_model(Path(tmp), HAND_FROM), skin))
    report = {"recipe": "mod/graphics/source/models/kramer_ff7.py", "ff7_body": BODY + " (Reno)", "ff7_face": FACE, "container_sha256": g.sha,
              **report, "parts": {}}
    for name, s in parts.items():
        s.mat[:] = PLAIN
        g.set_soup(name, s, plain=(PLAIN,))
        report["parts"][name] = len(s)
    g.material(tex, None, texture)
    g.set_soup("bone03_mesh", head_soup, AX, plain=(PLAIN,))
    report["parts"]["bone03_mesh"] = len(head_soup)
    report["triangles"] = sum(report["parts"].values())
    extras = g.doc.setdefault("extras", {})
    for stale in ("fs7_battle_face_pass", "fs7_battle_proportions"):
        extras.pop(stale, None)                    # passes on the body and head this replaces (the knee fix is in the clips: it stays)
    extras["fs7_kramer_ff7"] = report
    g.save(out)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="a folder for the result (default: over the installed model)")
    a = ap.parse_args()
    src = BATTLE / MODEL / f"{MODEL}.glb"
    print(MODEL, json.dumps(build(src, (a.out / f"{MODEL}.glb") if a.out else src)))


if __name__ == "__main__":
    main()
