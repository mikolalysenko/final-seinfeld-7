"""George's battle models rebuilt on FF7's own Cid (T226).

    uv run python mod/graphics/source/models/george_ff7.py            # BARRETT, BARRETT2-4 in place
    uv run python mod/graphics/source/models/george_ff7.py --out DIR

Mikola, 2026-11-11, after Jerry's rebuild (jerry_ff7.py): "can you fix elaine and george now
and also check each model side by side using jerry as a reference for proportions? … remove
painted eyes on elaine and george and make sure the anime eyes work with glasses".

The model before was the kit's: a head a quarter of his height, sneakers the size of his
shins, Barret's scowling red eyes behind the rims and brows laid on as polygons. Next to
Jerry (FF7's Cloud, head about a seventh of his height) it was another kind of figure.

References: the show stills in $FS7_WORK/art-ref/george (NAS, never in git), the concept sheet
mod/graphics/concept/CA-11-george.png, and FF7's Cid, read from the base disc when this runs.
What makes him George: short and stocky; bald on top with a dark fringe round the sides and
back; round wire glasses; brows raised in the middle (worry) and a mouth turned down; the
two-colour parka over a plaid shirt, khakis, white sneakers.

Body: Cid's, polygon for polygon (an adult in a blue jacket and tan trousers, the nearest
thing FF7 has to George's parka and khakis), put on George's skeleton part by part: every
part is scaled along its bone to the length George's skeleton gives it (his thighs are three
quarters of Cid's, his forearms half) and made a little stouter across, then repainted with
FF7's light-to-dark gradients kept. The skeleton is Barret's as the kit refitted it: its
shoulder bones carried the kit's parka shoulders, which are gone (Cid's chest has shoulders).
The right forearm ends in a cuff and Cid's right hand (T418): the arm props (golf iron, oven mitt,
blueprint tube, toupee cannon) sit where Barret's gun did, round that hand.

Head: Cid's face as jerry_ff7.cid_face leaves it (goggles, cigarette, pack, stubble and hair
off), a little wider at the jaw; a bald dome built on the hairline, in the face's skin, with
the fringe as a roll of dark facets from temple to temple round the back; FF7's eye polygons
with the eye cell recoloured brown and George's brows drawn into it, a frown in the mouth
cell; and his glasses as round wire rims standing in front of the eye polygons, with a bridge
and arms to the ears. There are no lenses: the engine's eyes show through the rims.

The installed files are the containers: skeleton, clips, arm props and extras stay. All four
(one body, four clip and prop families) get the same body and head.

Nothing is stored from the disc but the models this writes.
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
MODELS = ("BARRETT", "BARRETT2", "BARRETT3", "BARRETT4")
SOURCE = "CID"
PLAIN = jf.PLAIN
AX = jf.AX

# stored colours, sRGB (the battle engine's light lifts them)
NAVY = (38, 48, 92)
TAN = (150, 116, 66)
PLAID = (98, 40, 30)
KHAKI = (136, 116, 80)
BELT = (52, 34, 22)
SNEAKER = (196, 196, 190)
FRINGE_DARK, FRINGE_LIGHT = (24, 16, 12), (92, 66, 48)
RIM = (128, 100, 44)

# George's bone -> (Cid's part, George's bones whose lengths the part spans, Cid's, how much stouter across)
PARTS = {
    "bone01": ("bone01", ("bone02",), ("bone02",), 1.10),          # hips
    "bone02": ("bone02", ("bone03",), ("bone03",), 1.10),          # chest
    "bone06": ("bone07", ("bone07",), ("bone08",), 1.15),          # upper arms
    "bone11": ("bone15", ("bone12",), ("bone16",), 1.15),
    "bone07": ("bone08", ("bone08",), ("bone09",), 1.15),          # forearms (the right one has no hand bone after it)
    "bone12": ("bone16", ("bone08",), ("bone17",), 1.15),
    "bone08": ("bone09", None, None, 1.0),                         # the left hand
    "bone14": ("bone19", ("bone15",), ("bone20",), 1.12),          # thighs
    "bone19": ("bone25", ("bone20",), ("bone26",), 1.12),
    "bone15": ("bone20", ("bone16",), ("bone21",), 1.12),          # shins
    "bone20": ("bone26", ("bone21",), ("bone27",), 1.12),
    "bone16": ("bone21", ("bone17",), ("bone22", "bone23"), None), # feet and toes: one scale, all ways
    "bone21": ("bone27", ("bone22",), ("bone28", "bone29"), None),
    "bone17": ("bone23", ("bone17",), ("bone22", "bone23"), None),
    "bone22": ("bone29", ("bone22",), ("bone28", "bone29"), None),
}
KIT_SHOULDERS = ("bone05", "bone10")            # the kit's parka shoulders rode these spine bones; FF7's Barret has nothing there

# -- the head (Cid's face frame, metres, before HEAD_SCALE) ------------------------------------
HEAD_SCALE = jf.HEAD_SCALE
HEAD_AT = jf.HEAD_AT
JAW = -.10                                      # wider towards the chin: a round face
NOSE = (-.006, -.004)                           # a shorter nose than Cid's
TONE = (1.28, 1.32, 1.38)                       # paler than Cid
DOME_C = np.array([0.0, 0.160, 0.018])
DOME_RX, DOME_UP, DOME_DOWN, DOME_FRONT, DOME_BACK = .113, .100, .130, .132, .108
DOME_ROWS = (.34, .62, .86)
FRINGE_TOP = .172                               # the fringe reaches this high at the sides and back
FRINGE_OUT = .009                               # how far the roll of hair stands off the head
# glasses: the lens centre and radius (right side), how far the rims stand off the face
LENS = (0.046, 0.090)
LENS_R = 0.031
RIM_W = 0.007
RIM_OFF = 0.012
RIM_SIDES = 8


def _edge():
    n = 16
    out = []
    for i in range(n):
        x, y, z = jf.HAIRLINE[i if i <= 8 else 16 - i]
        out.append(np.array([x if i <= 8 else -x, y, z]))
    return out


def _outer(d):
    d = d / np.linalg.norm(d)
    r = np.array([DOME_RX, DOME_UP if d[1] > 0 else DOME_DOWN, DOME_FRONT if d[2] > 0 else DOME_BACK])
    return DOME_C + d / np.sqrt(((d / r) ** 2).sum())


def _rings():
    """The hairline and three rings above it on the skull, then the crown."""
    edge = _edge()
    up = np.array([0.0, 1.0, -0.04])
    rows = [edge]
    for f in DOME_ROWS:
        ring = []
        for e in edge:
            d0 = (e - DOME_C) / np.linalg.norm(e - DOME_C)
            p = _outer((1 - f) * d0 + f * up)
            ring.append(p)
        rows.append(ring)
    return rows, DOME_C + np.array([0, DOME_UP - .002, -.008])


def scalp_panels():
    """One shell from the hairline to the crown. Each panel is either scalp or fringe."""
    rows, crown = _rings()
    edge, middle, high, summit = rows

    # The hairline hooks forward behind each ear. Above the ears the rows
    # must continue round the skull or the narrow temple panels fold back.
    def round_temple(row, i):
        d = row[i] - DOME_C
        neighbours = (row[i - 1] + row[i + 1]) / 2 - DOME_C
        xz = neighbours[[0, 2]]
        d[[0, 2]] = xz * np.linalg.norm(d[[0, 2]]) / np.linalg.norm(xz)
        row[i] = _outer(d)

    for row in (middle, high, summit):
        for i in (6, 10):
            round_temple(row, i)
    skin, hair = [], []
    crest = {}
    for i in range(4, 13):
        a, b = edge[i], high[i]
        t = np.clip((FRINGE_TOP - a[1]) / (b[1] - a[1]), 0, 1)
        crest[i] = _outer(a + t * (b - a) - DOME_C)
        if i in (4, 12):
            middle[i] = crest[i]   # the roll tapers into the temple
        else:
            radial = middle[i] - DOME_C
            middle[i] += radial / np.linalg.norm(radial) * (FRINGE_OUT + .004 * (-1 if i % 2 == 0 else 1))

    for i in (6, 10):
        round_temple(crest, i)

    def strip(target, a, b, c, d):
        if not np.array_equal(b, c):
            target.append((a, b, c))
        if not np.array_equal(a, d):
            target.append((a, c, d))

    for i in range(16):
        k = (i + 1) % 16
        covered = i in crest and k in crest
        if i == 10:  # mirror the diagonal across the matching right-hand ear notch
            strip(hair, edge[k], middle[k], middle[i], edge[i])
        else:
            strip(hair if covered else skin, edge[i], edge[k], middle[k], middle[i])
        if covered:
            strip(hair, middle[i], middle[k], crest[k], crest[i])
            strip(skin, crest[i], crest[k], high[k], high[i])
        else:
            strip(skin, middle[i], middle[k], high[k], high[i])
        strip(skin, high[i], high[k], summit[k], summit[i])
        skin.append((summit[i], summit[k], crown))
    return skin, hair


def dome(base, quarter: bool = False) -> fp.Soup:
    """Exposed scalp above and in front of the fringe, with the original gradient (quartered as the fringe is:
    the shared edges keep matching vertices, no cracks)."""
    tris, _ = scalp_panels()
    tris = _quarter(tris) if quarter else tris
    pos = np.array(tris)
    d = pos - DOME_C
    d = d / np.linalg.norm(d, axis=2, keepdims=True)
    light = np.array([.30, .78, .55])
    light /= np.linalg.norm(light)
    shade = .74 + .36 * np.clip(d @ light, -.4, 1)
    cols = np.clip(np.asarray(base, float) * shade[..., None] * (1 + jf.SIDE_LIGHT * .5 * pos[..., 0:1]), 0, 255)
    return jf.facets(tris, cols, DOME_C)


def _quarter(tris):
    """Each triangle as four (edge midpoints): the PS1 sorts a polygon by its average depth, and the fringe's long
    panels stood in front of the dome or behind it all at once as the head turned (Mikola: flickering on the hair)."""
    out = []
    for a, b, c in tris:
        a, b, c = (np.asarray(v, float) for v in (a, b, c))
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        out += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
    return out


def fringe(quarter: bool = False) -> fp.Soup:
    """The dark panels share the dome's upper edge and its temple vertices."""
    _, tris = scalp_panels()
    tris = _quarter(tris) if quarter else tris
    pos = np.array(tris)
    nrm = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-9)
    nrm = nrm * np.sign((nrm * (pos.mean(1) - DOME_C)).sum(1))[:, None]
    light = np.array([.25, .80, .55])
    light /= np.linalg.norm(light)
    d = pos - DOME_C
    d = d / np.linalg.norm(d, axis=2, keepdims=True)
    shade = np.clip(.35 * (d @ light) + .65 * (nrm @ light)[:, None], 0, 1) ** 1.3
    cols = np.asarray(FRINGE_DARK, float) + (np.asarray(FRINGE_LIGHT, float) - FRINGE_DARK) * shade[..., None]
    return jf.facets(tris, cols, DOME_C)


def _face_z(x: float) -> float:
    """Roughly where Cid's face is, at the eyes' height, x metres from the middle."""
    return .160 - .55 * max(abs(x) - .006, 0.0)


def glasses() -> fp.Soup:
    """Round wire rims in front of the eye polygons, a bridge, and arms back to the ears. No lenses."""
    tris = []
    for sign in (1, -1):
        cx, cy = LENS[0] * sign, LENS[1]
        ring = []
        for k in range(RIM_SIDES):
            a = 2 * np.pi * (k + .5) / RIM_SIDES
            pts = []
            for r in (LENS_R - RIM_W / 2, LENS_R + RIM_W / 2):
                x, y = cx + r * np.cos(a), cy + r * np.sin(a)
                pts.append(np.array([x, y, _face_z(x) + RIM_OFF]))
            ring.append(pts)
        for k in range(RIM_SIDES):
            (i0, o0), (i1, o1) = ring[k], ring[(k + 1) % RIM_SIDES]
            tris += [(i0, o0, o1), (i0, o1, i1)]
        # the arm: from the rim's outer side back to the top of the ear
        x = cx + sign * LENS_R
        front = np.array([x, cy + .004, _face_z(x) + RIM_OFF])
        ear = np.array([.119 * sign, .132, .040])
        tris += [(front, front + [0, -.007, 0], ear), (front + [0, -.007, 0], ear + [0, -.007, 0], ear)]
    # the bridge
    x = LENS[0] - LENS_R
    z = _face_z(x) + RIM_OFF
    tris += [(np.array([-x, LENS[1] + .010, z]), np.array([x, LENS[1] + .010, z]), np.array([x, LENS[1] + .004, z])),
             (np.array([-x, LENS[1] + .010, z]), np.array([x, LENS[1] + .004, z]), np.array([-x, LENS[1] + .004, z]))]
    pos = np.array(tris)
    cols = np.empty_like(pos)
    cols[:] = RIM
    cols *= np.where(pos[..., 1:2] > LENS[1], 1.15, .85)            # lit from above
    return jf.facets(tris, cols, DOME_C)


def eye_cell(ff7: Image.Image) -> Image.Image:
    """George's eye cell: brown iris, a clear white, and a thick dark brow raised at the nose (worry)."""
    img = jf.eye_base(ff7)
    d = ImageDraw.Draw(img)
    brow = [(8, 9), (18, 9), (30, 11), (42, 14), (51, 18)]
    d.line(brow, fill=jf.BROW_DARK, width=4)
    d.line([(x, y + 2) for x, y in brow[:4]], fill=jf.BROW_DARK, width=2)
    d.line([(x, y - 2) for x, y in brow[:3]], fill=jf.LASH, width=1)
    return img


def mouth_cell() -> Image.Image:
    """A mouth turned down at both corners."""
    img = Image.new("RGBA", (jf.CELL, jf.CELL), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.line([(13, 27), (19, 24), (32, 22), (45, 24), (51, 27)], fill=jf.BROW_DARK, width=1)
    d.line([(20, 23), (32, 21), (44, 23)], fill=jf.BROW_DARK, width=1)
    d.line([(26, 29), (38, 29)], fill=jf.LINE_SOFT, width=1)                             # under the lower lip
    d.line([(11, 28), (11, 30)], fill=jf.LINE_SOFT, width=1)
    d.line([(53, 28), (53, 30)], fill=jf.LINE_SOFT, width=1)
    return img


def head(cid: fp.Glb, size, bank, tex: str, colours: int):
    skin, eyes, mouth, base, k = jf.cid_face(cid, jaw=JAW, nose=NOSE, strap=FRINGE_DARK)
    strap = skin.srgb.mean((1, 2)) < 40
    skin.col = np.where(strap[:, None, None], skin.col, jf.linear(np.clip(skin.srgb * TONE, 0, 255)))
    base = np.clip(base * TONE, 0, 255)
    texture = jf.face_texture(cid, eyes, mouth, eye_cell(jf.eye_source(cid)), mouth_cell(), size, bank, tex, colours)
    parts = [skin, jf.forehead(base), jf.sideburns(base * .56), eyes, mouth, dome(base, quarter=True), fringe(quarter=True), glasses()]   # quartered on the battle model only (T418)
    out = fp.Soup.join(parts)
    out.pos = out.pos * HEAD_SCALE + HEAD_AT
    report = {"head_source": SOURCE, "head_scale": HEAD_SCALE, "face_triangles": len(skin) + 30 + len(parts[2]) + len(parts[5]),
              "textured_polygons": len(eyes) + len(mouth), "fringe_triangles": len(parts[6]),
              "glasses_triangles": len(parts[7]), "uv_bank": [float(v) for v in bank]}
    return out, texture, report, base


# -- the body --------------------------------------------------------------------------------

def _length(g: fp.Glb, bones) -> float:
    return sum(float(np.linalg.norm(next(n for n in g.doc["nodes"] if n.get("name") == b).get("translation", [0, 0, 0])))
               for b in bones)


def _blue(c):
    return (c[:, 2] > c[:, 0] * 1.15) & (c[:, 2] > c[:, 1])


def body(cid: fp.Glb, g: fp.Glb, skin) -> dict[str, fp.Soup]:
    out = {}
    for bone, (src, mine, his, stout) in PARTS.items():
        s = jf.read(cid, src + "_mesh")
        s = s.take(s.mat == PLAIN)
        z = _length(g, mine) / _length(cid, his) if mine else 1.0
        s.pos = s.pos * ([z, z, z] if stout is None else [stout, stout, z])
        out[bone + "_mesh"] = s
    every = lambda s: np.ones(len(s), bool)  # noqa: E731
    # the parka: navy across the shoulders and upper arms, tan below; the plaid shirt where Cid's shirt shows
    chest = out["bone02_mesh"]
    c = chest.srgb.mean(1)
    zc = chest.pos[..., 2].mean(1)
    jacket = _blue(c)
    top = float(chest.pos[..., 2].max())
    jf.repaint(chest, jacket & (zc > top * .52), NAVY, keep=.6)
    jf.repaint(chest, jacket & (zc <= top * .52), TAN, keep=.6)
    jf.repaint(chest, ~jacket, PLAID, keep=.5)
    for arm in ("bone06_mesh", "bone11_mesh"):
        jf.repaint(out[arm], every(out[arm]), NAVY, keep=.6)
    for arm in ("bone07_mesh", "bone12_mesh"):
        a = out[arm]
        cuff = a.pos[..., 2].mean(1) > a.pos[..., 2].max() * .78
        jf.repaint(a, ~cuff, TAN, keep=.6)
        jf.repaint(a, cuff, NAVY, keep=.5)
    jf.repaint(out["bone08_mesh"], every(out["bone08_mesh"]), skin, keep=.6)
    # T418 (Mikola: "during george's limits his hand disappears"): the right forearm has no hand bone after it, so
    # it ended in an empty cuff and only the arm prop stood for a hand; the Snaps stash the prop, which left a stump.
    # Cid's own right hand rides on the forearm's end (a skin hand, as the left), inside the prop when it is out.
    hand = jf.read(cid, "bone17_mesh")
    hand = hand.take(hand.mat == PLAIN)
    hand.pos = hand.pos + np.array([0.0, 0.0, _length(g, ("bone08",))])
    jf.repaint(hand, every(hand), skin, keep=.6)
    out["bone12_mesh"] = fp.Soup.join([out["bone12_mesh"], hand])
    hips = out["bone01_mesh"]
    jf.repaint(hips, every(hips), KHAKI, keep=.6)
    belt = hips.pos[..., 2].mean(1) > np.percentile(hips.pos[..., 2], 80)
    jf.repaint(hips, belt, BELT, keep=.4)
    for leg in ("bone14_mesh", "bone19_mesh", "bone15_mesh", "bone20_mesh"):
        jf.repaint(out[leg], every(out[leg]), KHAKI, keep=.6)
    for foot in ("bone16_mesh", "bone21_mesh", "bone17_mesh", "bone22_mesh"):
        jf.repaint(out[foot], every(out[foot]), SNEAKER, keep=.5, lo=.7, hi=1.2)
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
        cid = jf.ff7_model(Path(tmp), SOURCE)
        head_soup, texture, report, skin = head(cid, img.size, bank, tex, colours)
        parts = body(cid, g, skin)
    report = {"recipe": "mod/graphics/source/models/george_ff7.py", "ff7_source": SOURCE, "container_sha256": g.sha,
              **report, "parts": {}}
    for name, s in parts.items():
        s.mat[:] = PLAIN
        g.set_soup(name, s, plain=(PLAIN,))
        report["parts"][name] = len(s)
    shoulders = {bone + "_mesh" for bone in KIT_SHOULDERS}
    for node in g.doc["nodes"]:
        if node.get("name") in shoulders:
            node.pop("mesh", None)  # these bones carry nothing, including on a rebuild
    g.material(tex, None, texture)
    g.set_soup("bone03_mesh", head_soup, AX, plain=(PLAIN,))
    report["parts"]["bone03_mesh"] = len(head_soup)
    report["triangles"] = sum(report["parts"].values())
    g.doc.setdefault("extras", {})["fs7_george_ff7"] = report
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
