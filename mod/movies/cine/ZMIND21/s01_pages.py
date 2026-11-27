"""Shot 1 (f0-72): the central island again, the pages adrift over it as the camera turns up past the dark rooftops. The same loose pages of George's resume
as ZMIND11's, hung in this field's own space (units of 100 field units) under the movie's
camera, fading (from f44) as the memory takes the picture. Everything else is FF7's frame."""
import resume_pages as rp

CUT = {
    "shot": 1, "frames": [0, 72],
    "note": "resume pages adrift among the islands of Jerry's mind",
    "plate": {"ff7": True},
    "bloom": 0.15,
}

U = 0.01                          # stage units to a field unit
LAST, FADE = 72, 44
PAGES = [
    dict(seed=6, at=(3900, -4200, 2200), tall=440, rot=((-20, 15, 30), (5, -10, -8)), drift=(40, 60, 80)),
    dict(seed=7, at=(3600, -3000, 1500), tall=560, rot=((-12, -18, -25), (-26, 6, 10)), drift=(-60, 80, 100), marks=("ring", "tick", "cross")),
    dict(seed=8, at=(4500, -2500, 1300), tall=600, rot=((-25, 10, 18), (-10, -12, 38)), drift=(60, 0, -80), marks=("strike", "cross", "arrow")),
    dict(seed=9, at=(5800, -1800, 1700), tall=600, rot=((-5, 22, -18), (-20, -6, 12)), drift=(50, 100, 90), marks=("ring", "strike")),
    dict(seed=10, at=(4200, -800, 1500), tall=680, rot=((-15, -8, 12), (-28, 12, -14)), drift=(-50, 60, 80), sheets=3, marks=("ring", "tick", "arrow")),
]


def build(c):
    c.movie_camera(0, LAST, unit=U)
    for i, pg in enumerate(PAGES):
        p = c.prop(rp.page, name=f"page {i}", seed=pg["seed"], sheets=pg.get("sheets", 1), glow=0.4,
                   marks=pg.get("marks", ("ring", "strike", "tick", "cross", "arrow")))
        x, y, z = pg["at"]
        dx, dy, dz = pg["drift"]
        p.key(0, pos=(x * U, y * U, z * U), rot=pg["rot"][0], ease="linear")
        p.key(LAST, pos=((x + dx) * U, (y + dy) * U, (z + dz) * U), rot=pg["rot"][1], ease="linear")
        s = pg["tall"] * U
        p.size(0, (s, s, s))
    c.opacity(0, 1.0)
    c.opacity(FADE, 1.0)
    c.opacity(LAST, 0.0, ease="linear")
    c.sun(az=-20, el=60, strength=1.6, color=(0.8, 1.0, 0.85))
    c.ambient(0.5, (0.72, 1.0, 0.8))
