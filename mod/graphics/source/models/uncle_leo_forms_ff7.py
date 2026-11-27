"""Uncle Leo's four limit forms rebuilt on FF7's own form models with Leo's head (T234).

    uv run python mod/graphics/source/models/uncle_leo_forms_ff7.py            # GALL, DEATHGIG, HELLMASK, CHAOS in place
    uv run python mod/graphics/source/models/uncle_leo_forms_ff7.py --out DIR

Mikola, 2026-11-11: "we need to give the same treatment to all the player character models
and all the transformations for uncle leo." The treatment is uncle_leo_ff7.py's (T233): FF7's
own polygons read from the base disc, repainted with FF7's gradients kept, and an FF7 face
whose eyes and mouth the engine draws from the texture.

The forms before were the creature kit's (T168): FF7's Galian Beast, Death Gigas, Hellmasker
and Chaos recoloured grey, with sculpted bits (a moustache on the beast's snout, a party hat
on the hockey mask). None had Leo's head, and none could have engine eyes: a limit form's
file carries a 16-colour palette and no picture.

Which form is which (concept sheets mod/graphics/concept/CA-17-leo-*.png):

* GALL (Galian Beast), "Ignored": the hunched beast in a fur-trimmed brown coat, big hands.
* DEATHGIG (Death Gigas), "Proud Father": the bolted giant in a torn coat.
* HELLMASK (Hellmasker), "Carving": apron, party hat, the saw as the electric carving knife.
* CHAOS, "Unacknowledged": the coat's tatters as wings.

Body: FF7's polygons for that form, every part on its own bone (the installed file is the
container: skeleton, clips, extras), repainted in Leo's colours: brown coat, brown trousers,
dark shoes, bare hands, grey fur where the beast has its mane. What is not Leo goes: the
beast's jaw and tail, the Hellmasker's mask straps (those bones get a mesh without
primitives, uncle_leo_ff7.empty).

Head: the head of T233 (Cid's face, bald dome, grey hair at the sides, moustache) with the
red scarf rolled round the neck, upright on the form's head bone, a little larger than on
Leo himself because the forms are bigger creatures. The Hellmasker's gets the party hat.

Eyes and mouth: FF7's eye and mouth polygons, textured. A form's file has no picture, but
the battle draws the form in the party member's place while Leo's own face texture is still
in video memory: the polygons name that texture page (extras.fs7.texture_page) and palette
row 0, and the form's 16-colour palette is given Leo's colours (extras.fs7.palette), since
the form's palette is what the engine loads over his when he changes. Nothing is painted on
the head.

Nothing is stored from the disc but the models this writes.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import face_pass as fp  # noqa: E402
import jerry_ff7 as jf  # noqa: E402
import uncle_leo_ff7 as lf  # noqa: E402

BATTLE = ROOT / "mod" / "models" / "battle"
PLAIN = jf.PLAIN
FACE = "ff7_tex_clut7800"                       # the party slot's first palette row (the form's own palette lands there)
PAGE = 0x25                                     # the party slot's texture page, as Vincent's own head names it
LEO = "VINSENT"                                 # whose face texture is in video memory when the form appears

# stored colours, sRGB (the battle engine's light lifts them)
COLOURS = {
    "coat": lf.COAT, "dark": (44, 30, 27), "trousers": lf.TROUSERS, "shoes": lf.SHOES, "scarf": lf.SCARF,
    "fur": (112, 98, 88), "apron": (200, 194, 178), "steel": (132, 134, 142),
}
HAT = ((214, 208, 190), (92, 120, 176), (190, 60, 52), (206, 170, 70))     # the party hat's facets; the pom-pom is the scarf's red

# form -> its head bone, how big Leo's head is on it (Leo's own: uncle_leo_ff7.HEAD_SCALE), how far the head sits
# above (up) and in front of (out) where FF7's head was, in metres; what each bone wears (the rest: coat); the bones
# that carry nothing
FORMS = {
    "GALL": dict(
        head="bone16", scale=1.30, up=0.035, out=-0.15,
        wear={"skin": (6, 8, 10, 12, 14, 22, 24, 26, 28, 30), "trousers": (33, 47), "shoes": (34, 48)},
        bare=(18, 36, 37, 38, 39, 40, 41, 42, 43, 44), mane="fur"),
    "DEATHGIG": dict(
        head="bone03", scale=1.40, up=0.0, out=0.0,
        wear={"skin": (8, 9, 11, 16, 18, 19), "trousers": (21, 22, 25, 26), "shoes": (23, 27)},
        bare=()),
    "HELLMASK": dict(
        head="bone04", scale=1.20, up=0.0, out=0.0,
        wear={"skin": (13, 15, 17, 22), "trousers": (26, 27, 30, 31), "shoes": (28, 32), "scarf": (3,), "steel": (24,),
              "apron": (1, 2)},
        bare=(6, 7, 8), hat=True),
    "CHAOS": dict(
        head="bone04", scale=1.40, up=0.0, out=0.0,
        wear={"skin": (9, 22), "trousers": (25, 26, 29, 30), "shoes": (27, 31), "scarf": (3,),
              "dark": (11, 12, 13, 16, 17, 18)},
        bare=()),
}
HEAD_MIDDLE = np.array([0.0, 0.125, 0.02])      # the middle of the head in the face's frame, before any scale


def scarf_roll() -> fp.Soup:
    """The red scarf rolled round the neck, in the face's frame (it rides the head here): 16 facets."""
    n = 8
    rings = []
    for y, rx, rz in ((-.045, .100, .092), (.022, .082, .076)):
        rings.append([np.array([rx * np.sin(2 * np.pi * (k + .5) / n), y, .012 + rz * np.cos(2 * np.pi * (k + .5) / n)]) for k in range(n)])
    tris, cols = [], []
    for k in range(n):
        a, b, c, d = rings[0][k], rings[0][(k + 1) % n], rings[1][(k + 1) % n], rings[1][k]
        for t in ((a, b, c), (a, c, d)):
            tris.append(t)
            cols.append([np.asarray(lf.SCARF, float) * (.74 + .45 * (p[1] > 0) + .9 * p[0]) * (1.0 if p[2] > -.03 else .8) for p in t])
    return jf.facets(tris, np.clip(cols, 0, 255), np.array([0.0, -.012, .012]))


def party_hat() -> fp.Soup:
    """A paper cone on the bald crown with a red pom-pom: 16 facets, each side of the cone its own colour."""
    n = 8
    base = [np.array([.072 * np.sin(2 * np.pi * k / n), .232 - .012 * np.cos(2 * np.pi * k / n), .012 + .072 * np.cos(2 * np.pi * k / n)])
            for k in range(n)]
    tip = np.array([0.0, .455, -.004])
    tris, cols = [], []
    for k in range(n):
        tris.append((base[k], base[(k + 1) % n], tip))
        c = np.asarray(HAT[(0, 1, 0, 2, 0, 3, 0, 2)[k]], float)
        cols.append([c * .86, c * .86, c * 1.08])
    cone = jf.facets(tris, np.clip(cols, 0, 255), np.array([0.0, .30, .0]))
    r = .022
    top = tip + [0, r * .6, 0]
    ring = [top + r * np.array([np.sin(a), 0, np.cos(a)]) for a in np.arange(4) * np.pi / 2]
    tris, cols = [], []
    for k in range(4):
        for apex, f in ((top + [0, r, 0], 1.15), (top - [0, r, 0], .8)):
            tris.append((ring[k], ring[(k + 1) % 4], apex))
            cols.append([np.asarray(lf.SCARF, float) * f] * 3)
    return fp.Soup.join([cone, jf.facets(tris, np.clip(cols, 0, 255), top)])       # the pom-pom faces out of its own middle


def leo_palette(leo: fp.Glb) -> list[list[int]]:
    """The 16 colours of Leo's face texture as the importer stores them: [r, g, b, a], a = 0 for the transparent one."""
    img = leo.image(next(m["name"] for m in leo.doc["materials"] if m["name"].startswith("ff7_tex_pal")))
    pal = (img.getpalette() or [])[:48] + [0] * 48
    alpha = img.info.get("transparency", b"")
    if isinstance(alpha, int):
        alpha = bytes(0 if i == alpha else 255 for i in range(16))
    return [[*pal[3 * i:3 * i + 3], alpha[i] if i < len(alpha) else 255] for i in range(16)]


def head(cid: fp.Glb, hat: bool) -> tuple[fp.Soup, bytes, np.ndarray, dict]:
    """Leo's head in the face's frame (uncle_leo_ff7.head's parts; the eye and mouth polygons point into the party
    slot's 256-wide texture page, where Leo's own texture has its cells), the skin colour, and a report."""
    skin, eyes, mouth, base, _ = jf.cid_face(cid, jaw=lf.JAW, nose=lf.NOSE, strap=lf.HAIR_DARK)
    strap = skin.srgb.mean((1, 2)) < 40
    skin.col = np.where(strap[:, None, None], skin.col, jf.linear(np.clip(skin.srgb * lf.TONE, 0, 255)))
    base = np.clip(base * lf.TONE, 0, 255)
    picture = jf.face_texture(cid, eyes, mouth, lf.eye_cell(jf.eye_source(cid)), lf.mouth_cell(), (256, 256), (0.0, 0.0), FACE, 16)
    parts = [skin, jf.forehead(base), jf.sideburns(np.asarray(lf.HAIR_DARK) * 1.1), eyes, mouth, lf.dome(base), lf.tufts(),
             lf.moustache(), scarf_roll()] + ([party_hat()] if hat else [])
    report = {"head_source": lf.HEAD_SOURCE, "textured_polygons": len(eyes) + len(mouth), "hair_triangles": len(parts[6]) + len(parts[2]),
              "moustache_triangles": len(parts[7]), "scarf_triangles": len(parts[8]), "hat_triangles": len(parts[9]) if hat else 0}
    return fp.Soup.join(parts), picture, base, report


def upright(leo_stance: dict) -> np.ndarray:
    """Face frame -> model axes for a head that stands upright and looks where the model faces: Leo's own head in his
    stance, squared up."""
    r = leo_stance[lf.HEAD][:3, :3] @ jf.AX.T
    out = np.zeros((3, 3))
    for k in range(3):
        i = int(np.abs(r[:, k]).argmax())
        out[i, k] = np.sign(r[i, k])
    return out


def _child(g: fp.Glb, bone: str) -> str | None:
    """The first bone that hangs from `bone` (its offset is the bone's length)."""
    nodes = g.doc["nodes"]
    for i in next(n for n in nodes if n.get("name") == bone).get("children", []):
        name = nodes[i].get("name", "")
        if name.startswith("bone") and not name.endswith("_mesh"):
            return name
    return None


def paint(s: fp.Soup, what: str, skin) -> None:
    colour = skin if what == "skin" else COLOURS[what]
    jf.repaint(s, np.ones(len(s), bool), colour, keep=.5 if what in ("shoes", "steel") else .6)


def build(form: str, container: Path, out: Path) -> dict:
    spec = FORMS[form]
    g = fp.Glb(container)
    st = lf.stance(container)
    leo_path = BATTLE / LEO / f"{LEO}.glb"
    leo = fp.Glb(leo_path)
    with tempfile.TemporaryDirectory() as tmp:
        ff7, hf = lf.ff7_model(Path(tmp), form)
        h, picture, skin, report = head(jf.ff7_model(Path(tmp), lf.HEAD_SOURCE), bool(spec.get("hat")))
        wear = {f"bone{b:02d}": what for what, bones in spec["wear"].items() for b in bones}
        bare = {f"bone{b:02d}" for b in spec["bare"]}
        parts = {}
        for node in ff7.doc["nodes"]:
            name = node.get("name", "")
            if not (name.endswith("_mesh") and name.startswith("bone") and "mesh" in node):
                continue
            bone = name[:-5]
            if bone == spec["head"] or bone in bare:
                continue
            s = lf._part(ff7, bone)
            kid = _child(ff7, bone)
            if kid is not None and lf._offset(ff7, kid) > 1e-6:       # the part is as long as the container's bone
                s.pos = s.pos * [1, 1, lf._offset(g, kid) / lf._offset(ff7, kid)]
            what = wear.get(bone, "coat")
            if what == "apron":                       # the Hellmasker's white coat stays light, his red sash is the scarf's red
                c = s.srgb.mean(1)
                red = (c[:, 0] > c[:, 1] * 1.6) & (c[:, 0] > 40)
                light = (c.mean(1) > 70) & ~red
                jf.repaint(s, light, COLOURS["apron"], keep=.6)
                jf.repaint(s, red, COLOURS["scarf"], keep=.5)
                jf.repaint(s, ~(light | red), COLOURS["coat"], keep=.6)
            elif spec.get("mane") and what == "coat":      # the beast's red mane and spines: the coat's fur trim
                c = s.srgb.mean(1)
                mane = (c[:, 0] > c[:, 2] * 1.25) & (c[:, 0] > c[:, 1] * 1.4)
                jf.repaint(s, mane, COLOURS[spec["mane"]], keep=.6)
                jf.repaint(s, ~mane, COLOURS["coat"], keep=.6)
            else:
                paint(s, what, skin)
            parts[bone] = s
        # the head: upright where FF7's head was
        was = lf._part(ff7, spec["head"])
        m = hf[spec["head"]]
        middle = was.pos.reshape(-1, 3)
        middle = ((middle.min(0) + middle.max(0)) / 2) @ m[:3, :3].T + m[:3, 3]
        r = upright(lf.stance(leo_path))
        scale = lf.HEAD_SCALE * spec["scale"]
        at = middle - r @ (HEAD_MIDDLE * scale) + r @ np.array([0.0, spec["up"], spec["out"]])
        inv = np.linalg.inv(st[spec["head"]])
        h.pos = ((h.pos * scale) @ r.T + at) @ inv[:3, :3].T + inv[:3, 3]
        h.nrm = np.repeat(h.normal[:, None], 3, 1)
    report = {"recipe": "mod/graphics/source/models/uncle_leo_forms_ff7.py", "ff7_source": form, "container_sha256": g.sha,
              "head_scale": round(scale, 3), **report, "parts": {}}
    for bone, s in parts.items():
        s.mat[:] = PLAIN
        g.set_soup(bone + "_mesh", s, plain=(PLAIN,))
        report["parts"][bone + "_mesh"] = len(s)
    for bone in sorted(bare):
        lf.empty(g, bone)
    g.material(FACE, 0, picture)
    g.set_soup(spec["head"] + "_mesh", h, plain=(PLAIN,))
    report["parts"][spec["head"] + "_mesh"] = len(h)
    report["triangles"] = sum(report["parts"].values())
    extras = g.doc.setdefault("extras", {})
    extras.pop("fs7_kit", None)
    extras.setdefault("fs7", {}).update({"texture_page": PAGE, "palette": leo_palette(leo)})
    extras["fs7_uncle_leo_forms_ff7"] = report
    g.save(out)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="*", default=list(FORMS))
    ap.add_argument("--out", type=Path, help="a folder for the results (default: over the installed models)")
    a = ap.parse_args()
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
    for m in a.models:
        src = BATTLE / m / f"{m}.glb"
        print(m, json.dumps(build(m, src, (a.out / f"{m}.glb") if a.out else src)))


if __name__ == "__main__":
    main()
