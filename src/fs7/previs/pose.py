"""The pose pass: OpenPose (COCO-18) keypoints from FF7 skeletons, drawn the
way pose control adapters expect them (coloured limbs on black).

A skeleton table names, for each keypoint, the bone it rides on and where on
it: the head of `bone`, or a point between its head and the head of
`toward` (`t`, 0..1) moved by `offset` × that distance along the model's
rest axes (x = the model's left, y = behind it, z = up; Blender axes after
the glTF import, where the model faces -y). Without `toward`, `offset` is in
metres. Blender poses each point with its bone
(`tools/blender/previs_scene.py`) and writes pixels per frame.
"""

from __future__ import annotations

COCO = ("nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
        "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "r_eye", "l_eye", "r_ear", "l_ear")
LIMBS = ((1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12),
         (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17))
COLOURS = ((255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
           (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
           (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85))


def _head(neck: str, top: str) -> dict:
    """Face points on the head bone (neck -> top of the head)."""
    return {
        "nose": {"bone": neck, "toward": top, "t": 0.5, "offset": [0.0, -0.35, 0.0]},
        "r_eye": {"bone": neck, "toward": top, "t": 0.6, "offset": [-0.12, -0.3, 0.0]},
        "l_eye": {"bone": neck, "toward": top, "t": 0.6, "offset": [0.12, -0.3, 0.0]},
        "r_ear": {"bone": neck, "toward": top, "t": 0.5, "offset": [-0.28, 0.0, 0.0]},
        "l_ear": {"bone": neck, "toward": top, "t": 0.5, "offset": [0.28, 0.0, 0.0]},
    }


def _limbs(**bones: str) -> dict:
    return {k: {"bone": v} for k, v in bones.items()}


# FF7 field humanoids with 24 bones (Aerith, Sephiroth, and the other NPCs
# built like them): bone00 hips, 01-02 spine, 03 neck -> 04 top of the head
# (04-05 hair), 06-10 left arm (08 shoulder, 09 elbow, 10 wrist), 11-15 right
# arm, 16-19 left leg (17 hip, 18 knee, 19 ankle), 20-23 right leg. Read off
# the rest pose of ANCNT2-02 and ANCNT3-02.
FIELD24 = {"bones": 24, **_head("bone03", "bone04"),
           **_limbs(neck="bone03", r_shoulder="bone13", r_elbow="bone14", r_wrist="bone15",
                    l_shoulder="bone08", l_elbow="bone09", l_wrist="bone10",
                    r_hip="bone21", r_knee="bone22", r_ankle="bone23",
                    l_hip="bone17", l_knee="bone18", l_ankle="bone19")}

# 22 bones (Cloud's field model; Barret's and Cid's have the same count, not
# checked): bone00 hips, 02 spine, 03 the head (no bone above it, so the
# face points are offsets in metres from the neck), 04-08 left arm (06
# shoulder, 07 elbow, 08 wrist), 09-13 right arm, 14-17 left leg (15 hip,
# 16 knee, 17 ankle), 18-21 right leg. Read off the rest pose of CLOUD.
FIELD22 = {"bones": 22,
           "nose": {"bone": "bone03", "offset": [0.0, -0.11, 0.15]},
           "r_eye": {"bone": "bone03", "offset": [-0.04, -0.1, 0.19]},
           "l_eye": {"bone": "bone03", "offset": [0.04, -0.1, 0.19]},
           "r_ear": {"bone": "bone03", "offset": [-0.09, 0.0, 0.16]},
           "l_ear": {"bone": "bone03", "offset": [0.09, 0.0, 0.16]},
           **_limbs(neck="bone03", r_shoulder="bone11", r_elbow="bone12", r_wrist="bone13",
                    l_shoulder="bone06", l_elbow="bone07", l_wrist="bone08",
                    r_hip="bone19", r_knee="bone20", r_ankle="bone21",
                    l_hip="bone15", l_knee="bone16", l_ankle="bone17")}

TABLES = {"ff7-field-24": FIELD24, "ff7-field-22": FIELD22}


def table_for(name: str | None, bones: int) -> tuple[str | None, dict | None]:
    """The keypoint table a spec names, or the one matching the bone count."""
    if name:
        if name not in TABLES:
            raise KeyError(f"no skeleton table {name!r} (have {', '.join(TABLES)})")
        return name, TABLES[name]
    for k, t in TABLES.items():
        if t["bones"] == bones:
            return k, t
    return None, None


def keypoint_spec(table: dict) -> list[dict]:
    """The table as the list Blender reads: one entry per COCO keypoint."""
    out = []
    for name in COCO:
        e = table.get(name)
        if e:
            out.append({"name": name, "bone": e["bone"], "toward": e.get("toward"), "t": e.get("t", 0.0),
                        "offset": e.get("offset", [0.0, 0.0, 0.0])})
    return out


def draw(size: tuple[int, int], people: list[dict], skeleton_bones: bool = False):
    """One pose picture: per person {"keypoints": {name: [x, y, depth]},
    "bones": [[x0, y0, x1, y1], ...]}. COCO people are drawn as OpenPose
    does; people without keypoints (no table) as plain grey bone sticks."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", size, (0, 0, 0))
    d = ImageDraw.Draw(im)
    w = max(2, round(size[0] / 160))
    for person in people:
        kp = person.get("keypoints") or {}
        if not kp or skeleton_bones:
            for x0, y0, x1, y1 in person.get("bones", []):
                d.line([(x0, y0), (x1, y1)], fill=(160, 160, 160), width=w)
        if not kp:
            continue

        def visible(name):
            p = kp.get(name)
            return p is not None and p[2] > 0 and -size[0] < p[0] < 2 * size[0] and -size[1] < p[1] < 2 * size[1]

        for i, (a, b) in enumerate(LIMBS):
            na, nb = COCO[a], COCO[b]
            if visible(na) and visible(nb):
                c = tuple(int(v * 0.6) for v in COLOURS[i])
                d.line([tuple(kp[na][:2]), tuple(kp[nb][:2])], fill=c, width=w * 2)
        for i, name in enumerate(COCO):
            if visible(name):
                x, y = kp[name][:2]
                d.ellipse([x - w * 1.5, y - w * 1.5, x + w * 1.5, y + w * 1.5], fill=COLOURS[i])
    return im
