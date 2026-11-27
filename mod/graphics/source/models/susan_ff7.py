"""Susan's battle model rebuilt on FF7's own models: Elena's body and head (T232).

    uv run python mod/graphics/source/models/susan_ff7.py            # EARITH in place
    uv run python mod/graphics/source/models/susan_ff7.py --out DIR

Mikola, 2026-11-11, after George's rebuild (george_ff7.py): "george looks great, but kramer
and elaine seem the same, no changes to battle model. … we need to give the same treatment
to all the player character models". Elaine had only her face swapped then, so the treatment
is the whole model: body and head.

The model before was the kit's: Aerith's dress and bolero recoloured (a long cream skirt, a
green jacket with puffed sleeves), and on it a flat sculpted head with a slab of sandy hair
and Aerith's green eyes. Its head part stood 260 units against Jerry's 203, and it read as
Aerith in other colours.

References: the show stills in $FS7_WORK/art-ref/susan (NAS, never in git), the concept sheet
mod/graphics/concept/CA-13-susan.png, and FF7's models, read from the base disc when this
runs. What makes her Susan: a woman in her thirties; straight strawberry-blond hair parted
near the middle, the forehead open, falling to the shoulders where the ends turn out; a fair
face, light eyes, thin level brows, a closed, pleasant mouth; a green cardigan over a coral
top, cream trousers, brown shoes.

FF7 has that woman: Elena of the Turks (battle model ENEMY296), an adult in a jacket and
trousers with a parted bob and an open forehead. So the source is Elena, not Aerith, as
Jerry's head is Cid's and not Cloud's (jerry_ff7.py): Aerith is a girl in a dress and a
bolero, her hair up in a braid.

Body: Elena's polygons put on the installed skeleton (Aerith's own, unchanged) part by part:
torso, arms and legs each scaled along its bone to the length that bone has here; her hips,
which hang down from the waist in Elena's skeleton, turned to stand up from Aerith's root.
The jacket becomes the cardigan (green, the flared hem drawn in so it hangs straight), shirt
and tie the coral top, the trousers cream; FF7's light-to-dark gradients are kept. Hands and
boots are Aerith's own from the disc (her hands close round the staff, her feet sit on this
skeleton's ankles), the boots brown under the trouser legs. Aerith's braid and the
back panel of her dress are gone from the game too: the kit's file had no braid, but the
importer keeps FF7's part on a bone the file leaves out, so Aerith's braid still hung from
Susan's head in battle (EMPTY below).

Head: Elena's, polygon for polygon: its skin with FF7's shading, its six eye polygons and
three mouth polygons. The eye picture is recoloured (the brown iris grey-blue) and Elena's
stern brow, low at the nose, is replaced by a thin level one; Susan's mouth, closed with
the corners a little up, is drawn where Elena's mouth picture was (FF7 keeps eye and mouth
in one image under two palettes, here they share one). The hair is Elena's bob recoloured
strawberry blond, its fringe drawn back to the forehead, and from under it a curtain of
facets falls to the shoulders on both sides and behind, turned out at the ends.

Two things only the emulator showed are handled here (EMPTY and quads below): a bone the
file leaves out keeps FF7's mesh, and the importer joins FF7's lone triangles into folded
quads that the battle engine drops whole.

The installed file is the container: skeleton, clips, the weapon and extras stay.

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
import elaine_nibel as en  # noqa: E402
import face_pass as fp  # noqa: E402
import jerry_ff7 as jf  # noqa: E402

BATTLE = ROOT / "mod" / "models" / "battle"
MODEL = "EARITH"
SOURCE = "ENEMY296"                             # FF7's Elena
OWN = "EARITH"                                  # FF7's Aerith: hands and boots
PLAIN = jf.PLAIN
AX = jf.AX
HEAD = "bone03_mesh"

# stored colours, sRGB (the battle engine's light lifts them)
CARDIGAN = (62, 86, 48)
CORAL = (176, 84, 66)
CREAM = (168, 156, 132)
SHOE = (66, 38, 22)
HAIR = (148, 100, 56)

# Susan's bone -> (Elena's part, Susan's bones whose lengths the part spans, Elena's)
PARTS = {
    "bone11": ("bone23", ("bone12",), ("bone24",)),         # upper arms (left, right)
    "bone16": ("bone18", ("bone17",), ("bone19",)),
    "bone12": ("bone24", ("bone13",), ("bone25",)),         # forearms
    "bone17": ("bone19", ("bone18",), ("bone20",)),
    "bone20": ("bone11", ("bone21",), ("bone12",)),         # thighs
    "bone28": ("bone05", ("bone29",), ("bone06",)),
    "bone21": ("bone12", ("bone22",), ("bone13",)),         # shins
    "bone29": ("bone06", ("bone30",), ("bone07",)),
}
CHEST = ("bone02", "bone01")                    # Susan's, Elena's
HIPS = ("bone01", "bone03")
ELENA_SHOULDER, SUSAN_SHOULDER = "bone17", "bone10"       # the bone that ends at the shoulder's height, off the waist
AERITH = ("bone13", "bone18", "bone22", "bone23", "bone30", "bone31")      # hands, feet and toes: Aerith's own
# Aerith's braid and the back panel of her dress: Susan has neither. A bone without a mesh in the file keeps FF7's
# own at import (docs/FORMATS.md), so the braid hung from the kit's model in the game; each of these bones gets one
# triangle of no size at its joint, which the importer writes in place of Aerith's part and the game draws as nothing.
EMPTY = ("bone05", "bone06", "bone07", "bone08", "bone25", "bone26")
HEM = (.06, .172, .12)                          # Elena's jacket flares from here to here along her hips; how much of it is drawn in
JACKET_ABOVE = .15                              # a polygon of Elena's hips that starts above this (along the bone) is jacket
KNEE = .5                                       # Elena's trouser legs run past the knee into each other; this much of that stays (Susan's stance bends the knee)

# -- the head (Elena's face frame: x across, y up, z out of the face; metres, before HEAD_SCALE) --
HEAD_SCALE = 1.08                               # Elena's head on Aerith's body; still a little smaller than Jerry's (Cid's at 1.10)
HEAD_AT = (0.0, 0.0, 0.0)
EYE = 64                                        # the eye picture's cell in Elena's texture
MOUTH_AT = (120, 9)                             # where Elena's mouth polygons look for the mouth's middle
# Elena's eye picture, its colours as FF7 stores them -> Susan's
IRIS = {(49, 16, 16): (28, 34, 44), (66, 33, 24): (44, 58, 72), (74, 41, 33): (60, 80, 96), (90, 49, 33): (84, 108, 124)}
BROW_WAS = ((115, 41, 0), (140, 66, 16))        # Elena's brow; its outline is the cell's (33, 8, 8) above the lid
OUTLINE = (33, 8, 8)
BROW = (92, 50, 24, 255)
LIP, LIP_LINE = (150, 74, 70, 255), (33, 8, 8, 255)
# the hair below the bob: an ellipse round the head, rows from under the bob down to the shoulders
FALL_RX, FALL_BACK, FALL_FRONT = .127, .108, .085
FALL_ROWS = ((.150, .93, 100.0, 1.00), (.085, 1.00, 114.0, .95), (.015, 1.00, 128.0, .80), (-.045, 1.08, 135.0, .92))   # y, how far out, how far round to the front (degrees from the back), light
FALL_SEGMENTS = 10
FALL_INSIDE = .5                                # the inside of the fall, seen past the neck: this much darker
FRINGE = (.10, .17, .5)                         # Elena's fringe stands out over the forehead like a peak: in front of this z, above this y, this much of it stays
FLAT = 12.0                                     # degrees: two triangles further apart than this are not one quad (see quads)


def is_hair(srgb: np.ndarray) -> np.ndarray:
    """Elena's blond among her head's colours, corner by corner: yellow (green well over blue), down to the pale
    gold where the hairline shades into the forehead; her skin is pink (green and blue nearly level)."""
    return srgb[..., 1] > srgb[..., 2] * 1.3


def fall() -> fp.Soup:
    """The hair from under the bob to the shoulders: 60 facets outside, on both sides and behind, the ends turned
    out; and the inside of its lower two rows (40), which shows past the neck from the front."""
    half = FALL_SEGMENTS // 2
    rows = []
    for y, out, round_, light in FALL_ROWS:
        ring = []
        for i in range(FALL_SEGMENTS + 1):
            a = np.radians(round_ * (i - half) / half)                  # 0 behind the head
            r = FALL_BACK if np.cos(a) > 0 else FALL_FRONT
            strand = 1 + .07 * (1 if i % 2 else -1)                      # every other point lighter: strands
            ring.append((np.array([FALL_RX * np.sin(a) * out, y, -r * np.cos(a) * out]), light * strand))
        rows.append(ring)
    tris, cols = [], []
    for k, (a, b) in enumerate(zip(rows, rows[1:])):
        for i in range(FALL_SEGMENTS):
            q = [a[i], a[i + 1], b[i + 1], b[i]]
            for t in ((0, 1, 2), (0, 2, 3)):
                tris.append([q[j][0] for j in t])
                cols.append([np.asarray(HAIR, float) * q[j][1] for j in t])
                if k:                                                    # the inside: the same facet turned round
                    tris.append([q[j][0] for j in t[::-1]])
                    cols.append([np.asarray(HAIR, float) * q[j][1] * FALL_INSIDE for j in t[::-1]])
    pos = np.array(tris, float)
    n = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    n = n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)
    return fp.Soup(pos, np.repeat(n[:, None], 3, 1), jf.linear(np.clip(cols, 0, 255)), np.zeros((len(pos), 3, 2)),
                   np.full(len(pos), PLAIN, object))


def eye_picture(ff7: Image.Image) -> Image.Image:
    """Elena's eye picture as Susan's: the brown iris grey-blue, and for Elena's stern brow (low at the nose,
    rising outwards) a thin level one, a shade darker than the hair."""
    a = np.asarray(ff7.convert("RGBA")).copy()
    rgb = a[..., :3].astype(int)
    seen = a[..., 3] > 0
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    for was in BROW_WAS:
        a[(np.abs(rgb - was).sum(-1) < 8) & seen] = 0
    outline = (np.abs(rgb - OUTLINE).sum(-1) < 8) & seen
    a[outline & ((yy <= 23) | ((yy == 24) & (xx < 16)) | ((yy == 25) & (xx < 12)))] = 0       # the brow's underline; the lid's crease stays
    for was, now in IRIS.items():
        a[(np.abs(rgb - was).sum(-1) < 8) & (a[..., 3] > 0), :3] = now
    img = Image.fromarray(a)
    d = ImageDraw.Draw(img)
    d.line([(9, 21), (18, 18), (30, 17), (42, 18), (51, 21)], fill=BROW, width=2)
    return img


def mouth_picture(size: tuple[int, int]) -> Image.Image:
    """Susan's mouth where Elena's was: closed, the corners a little up, colour on the lower lip."""
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy = MOUTH_AT
    d.polygon([(cx - 10, cy + 1), (cx + 10, cy + 1), (cx + 6, cy + 4), (cx - 6, cy + 4)], fill=LIP)
    d.line([(cx - 15, cy - 2), (cx - 11, cy), (cx - 5, cy + 1), (cx + 5, cy + 1), (cx + 11, cy), (cx + 15, cy - 2)], fill=LIP_LINE, width=1)
    return img


def head(elena: fp.Glb, size, bank, tex: str, colours: int):
    """Susan's head from Elena's, its texture (`size`, the container's) and a report."""
    s = jf.read(elena, "bone02_mesh", AX)
    eyes, mouth = s.take(s.mat == "ff7_tex_pal0"), s.take(s.mat == "ff7_tex_pal1")
    plain = s.take(s.mat == PLAIN)
    z0, y0, keep = FRINGE
    front = (plain.pos[..., 2] > z0) & (plain.pos[..., 1] > y0)          # by where a corner is: skin and hair share corners
    plain.pos[..., 2] = np.where(front, z0 + (plain.pos[..., 2] - z0) * keep, plain.pos[..., 2])
    hairy = is_hair(plain.srgb)                                          # per corner: the hairline shades into the skin
    skin = plain.srgb[~hairy].mean(0)
    jf.repaint(plain, hairy, HAIR, keep=.65)
    was = np.array(elena.image("ff7_tex_pal0").size, float)
    for part in (eyes, mouth):
        part.uv = part.uv * was / size + bank
        part.mat[:] = tex
    art = mouth_picture(tuple(int(v) for v in was))
    art.paste(eye_picture(elena.image("ff7_tex_pal0").convert("RGBA").crop((0, 0, EYE, EYE))), (0, 0))
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    canvas.paste(art, (0, 0))
    long_hair = fall()
    out = fp.Soup.join([plain, eyes, mouth, long_hair])
    out.pos = out.pos * HEAD_SCALE + HEAD_AT
    report = {"head_source": SOURCE, "head_scale": HEAD_SCALE, "face_and_bob_triangles": len(plain),
              "textured_polygons": len(eyes) + len(mouth), "hair_fall_triangles": len(long_hair),
              "uv_bank": [float(v) for v in bank]}
    return out, bp.indexed(canvas, colours), report, skin


# -- the body --------------------------------------------------------------------------------

def _length(g: fp.Glb, bones) -> float:
    return sum(float(np.linalg.norm(next(n for n in g.doc["nodes"] if n.get("name") == b).get("translation", [0, 0, 0])))
               for b in bones)


def _child(bone: str) -> str:
    return f"bone{int(bone[4:]) + 1:02d}"


def _renormal(s: fp.Soup) -> fp.Soup:
    s.nrm = np.repeat(s.normal[:, None], 3, 1)
    return s


def _navy(c: np.ndarray) -> np.ndarray:
    return c[..., 2] >= np.maximum(c[..., 0], c[..., 1]) * 1.3


def chest(elena: fp.Glb, g: fp.Glb, skin) -> fp.Soup:
    """Elena's torso on Susan's chest bone: up to the shoulders at the scale of the two skeletons' shoulder
    heights, the collar and neck above them fitted under the head joint. Jacket green, shirt and tie coral."""
    s = jf.read(elena, CHEST[1] + "_mesh")
    s = s.take(s.mat == PLAIN)
    sh_e, sh_s = _length(elena, (ELENA_SHOULDER,)), _length(g, (SUSAN_SHOULDER,))
    top_e, top_s = _length(elena, (_child(CHEST[1]),)), _length(g, (_child(CHEST[0]),))
    z = s.pos[..., 2]
    s.pos[..., 2] = np.where(z <= sh_e, z * sh_s / sh_e, sh_s + (z - sh_e) * (top_s - sh_s) / (top_e - sh_e))
    c = s.srgb
    jacket = _navy(c)
    flesh = ~jacket & (c[..., 0] > c[..., 1] * 1.2) & (c[..., 0] > c[..., 2])
    jf.repaint(s, jacket, CARDIGAN, keep=.6)
    jf.repaint(s, flesh, skin, keep=.6)
    jf.repaint(s, ~jacket & ~flesh, CORAL, keep=.35, lo=.7, hi=1.25)       # the white shirt and the dark tie: one top
    return _renormal(s)


def hips(elena: fp.Glb, g: fp.Glb) -> fp.Soup:
    """Elena's hips hang down from her waist; Susan's bone stands up from the root to the waist. Turned over
    (about the axis across the body), the waist put at the bone's end, the hip joints at the root. The jacket's
    flared hem is drawn in: a cardigan hangs straight."""
    s = jf.read(elena, HIPS[1] + "_mesh")
    s = s.take(s.mat == PLAIN)
    waist, drop = _length(g, (_child(HIPS[0]),)), _length(elena, (_child(HIPS[1]),))
    z = s.pos[..., 2].copy()
    # the jacket: every corner a polygon from above the hem reaches (its wall down to the hem's edge), and with
    # them the hem's underside; the rest of the part is the trousers' seat
    key = np.round(s.pos * 4096).astype(np.int64)
    wall = {tuple(k) for tri, zz in zip(key, z) if zz.min() < JACKET_ABOVE for k in tri}
    of_jacket = np.array([[tuple(k) in wall for k in tri] for tri in key])
    jacket = of_jacket.any(1)
    lo, hi, pull = HEM
    t = np.clip((z - lo) / (hi - lo), 0, 1)
    draw_in = np.where(of_jacket, 1 - pull * t * t * (3 - 2 * t), 1.0)
    s.pos = np.stack([s.pos[..., 0] * draw_in, -s.pos[..., 1] * draw_in, waist - z * waist / drop], -1)
    jf.repaint(s, jacket, CARDIGAN, keep=.6)
    jf.repaint(s, ~jacket, CREAM, keep=.5, lo=.7, hi=1.2)
    return _renormal(s)


def body(elena: fp.Glb, aerith: fp.Glb, g: fp.Glb, skin) -> dict[str, fp.Soup]:
    out = {HIPS[0] + "_mesh": hips(elena, g), CHEST[0] + "_mesh": chest(elena, g, skin)}
    every = lambda s: np.ones(len(s), bool)  # noqa: E731
    for bone, (src, mine, hers) in PARTS.items():
        s = jf.read(elena, src + "_mesh")
        s = s.take(s.mat == PLAIN)
        s.pos = s.pos * [1.0, 1.0, _length(g, mine) / _length(elena, hers)]
        arm = bone in ("bone11", "bone12", "bone16", "bone17")
        z, length = s.pos[..., 2], _length(g, mine)
        if bone in ("bone20", "bone28"):                                 # the thigh's end below the knee
            s.pos[..., 2] = np.where(z > length, length + (z - length) * KNEE, z)
        elif bone in ("bone21", "bone29"):                               # the shin's end above it
            s.pos[..., 2] = np.where(z < 0, z * KNEE, z)
        jf.repaint(s, every(s), CARDIGAN if arm else CREAM, keep=.6 if arm else .5, lo=.55 if arm else .7, hi=1.45 if arm else 1.2)
        out[bone + "_mesh"] = _renormal(s)
    for bone in AERITH:
        s = jf.read(aerith, bone + "_mesh")
        s = s.take(s.mat == PLAIN)
        hand = bone in ("bone13", "bone18")
        jf.repaint(s, every(s), skin if hand else SHOE, keep=.6 if hand else .5)
        out[bone + "_mesh"] = s
    return out


def _empty(g: fp.Glb, bone: str) -> None:
    """One triangle of no size on `bone` (see EMPTY), in a mesh node of its own if the container has none."""
    nodes = g.doc["nodes"]
    name = bone + "_mesh"
    if not any(n.get("name") == name for n in nodes):
        like = g.doc["meshes"][g.node(HEAD)["mesh"]]
        g.doc["meshes"].append({"name": name, "primitives": [dict(like["primitives"][0])]})
        nodes.append({"name": name, "mesh": len(g.doc["meshes"]) - 1})
        next(n for n in nodes if n.get("name") == bone).setdefault("children", []).append(len(nodes) - 1)
    zero = np.zeros((1, 3, 3))
    g.set_soup(name, fp.Soup(zero, zero + [0.0, 0.0, 1.0], zero, np.zeros((1, 3, 2)), np.full(1, PLAIN, object)), plain=(PLAIN,))


def quads(s: fp.Soup) -> fp.Soup:
    """Which triangles the importer may join into PS1 quads. The battle engine culls a quad by its first three
    corners, and the importer joins any two triangles that share an edge and its colours (battlemodel._quads), so
    FF7's lone triangles came back as quads folded round a trouser leg (up to 93 degrees) and the half that faced
    the camera went with the half that did not: a hole at the knee in the emulator. elaine_nibel.engine_quads
    (written for the field importer, which had the same fault until T224) pairs only triangles within FLAT
    degrees, marks every group in the lowest bit of its colours so nothing else can join, and writes the smaller
    triangle first, which makes the larger one the quad's first three corners here too."""
    flat = fp.Soup(s.pos, np.tile([0.0, 0.0, 1.0], (len(s), 3, 1)), s.col, s.uv, s.mat)       # a battle model stores no normals
    return _renormal(en.engine_quads(flat, FLAT)[0])


def build(container: Path, out: Path) -> dict:
    g = fp.Glb(container)
    old = jf.read(g, HEAD, AX)
    textured = np.array([str(m).startswith("ff7_tex") for m in old.mat])
    tex = sorted({str(m) for m in old.mat[textured]})[0]
    bank = np.floor(old.uv[textured].reshape(-1, 2).min(0))
    img = g.image(tex)
    colours = 16 if len(set(img.tobytes())) <= 16 else 256
    with tempfile.TemporaryDirectory() as tmp:
        elena, aerith = jf.ff7_model(Path(tmp), SOURCE), jf.ff7_model(Path(tmp), OWN)
        head_soup, texture, report, skin = head(elena, img.size, bank, tex, colours)
        parts = body(elena, aerith, g, skin)
    report = {"recipe": "mod/graphics/source/models/susan_ff7.py", "ff7_source": SOURCE, "ff7_hands_and_boots": OWN,
              "container_sha256": g.sha, **report, "parts": {}}
    for name, s in parts.items():
        s.mat[:] = PLAIN
        g.set_soup(name, quads(s), plain=(PLAIN,))
        report["parts"][name] = len(s)
    for bone in EMPTY:
        _empty(g, bone)
    g.material(tex, None, texture)
    g.set_soup(HEAD, quads(head_soup), AX, plain=(PLAIN,))
    report["parts"][HEAD] = len(head_soup)
    report["triangles"] = sum(report["parts"].values())
    extras = g.doc.setdefault("extras", {})
    extras.pop("fs7_susan_eyes", None)                 # a pass on the head this replaces
    extras["fs7_susan_ff7"] = report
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
