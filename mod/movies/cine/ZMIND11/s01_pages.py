"""Shot 1 (f0-99): loose pages of the resume George wrote for Jerry turn slowly in the air
among FF7's floating islands as the camera eases off the central island, and fade as the
street of Jerry's memory comes up through the green. The pages stand in the field's own space
(units of 100 field units) under the movie's camera, so they slide past it as the islands do.
Everything else in the picture is FF7's frame; from f100 the frames are FF7's alone."""
import resume_pages as rp

CUT = {
    "shot": 1, "frames": [0, 99],
    "note": "resume pages adrift among the islands of Jerry's mind",
    "plate": {"ff7": True},
    "bloom": 0.15,
}

U = 0.01                          # stage units to a field unit
# where each page hangs (field units), how tall it is, how it lies at the first frame and the
# last (degrees about x, y, z), and how far it drifts over the shot
PAGES = [
    dict(seed=1, at=(-900, -9800, 600), tall=480, rot=((-18, 12, 28), (8, -14, -10)), drift=(-40, 60, 90)),                      # near, on the left: gone past by f45
    dict(seed=2, at=(680, -6000, -150), tall=620, rot=((-10, -20, -30), (-24, 8, 6)), drift=(-60, 80, 110), marks=("ring", "tick", "cross")),
    dict(seed=3, at=(-600, -6000, 300), tall=600, rot=((-25, 10, 15), (-8, -12, 40)), drift=(70, 0, -90), marks=("strike", "cross", "arrow")),
    dict(seed=4, at=(-1300, -6800, -200), tall=560, rot=((-5, 25, -20), (-22, -5, 12)), drift=(50, 120, 100), marks=("ring", "strike")),
    dict(seed=5, at=(120, -5200, 330), tall=640, rot=((-15, -8, 12), (-28, 12, -14)), drift=(-50, 60, 80), sheets=3, marks=("ring", "tick", "arrow")),   # the stapled set, far, above the far island
]


def build(c):
    c.movie_camera(0, 99, unit=U)
    for i, pg in enumerate(PAGES):
        p = c.prop(rp.page, name=f"page {i}", seed=pg["seed"], sheets=pg.get("sheets", 1), glow=0.4,
                   marks=pg.get("marks", ("ring", "strike", "tick", "cross", "arrow")))
        x, y, z = pg["at"]
        dx, dy, dz = pg["drift"]
        p.key(0, pos=(x * U, y * U, z * U), rot=pg["rot"][0], ease="linear")
        p.key(99, pos=((x + dx) * U, (y + dy) * U, (z + dz) * U), rot=pg["rot"][1], ease="linear")
        s = pg["tall"] * U
        p.size(0, (s, s, s))
    c.opacity(0, 1.0)
    c.opacity(62, 1.0)
    c.opacity(99, 0.0, ease="linear")
    c.sun(az=-20, el=60, strength=1.6, color=(0.8, 1.0, 0.85))
    c.ambient(0.5, (0.72, 1.0, 0.8))
