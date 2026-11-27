"""Newman turns into the tank light as the camera moves from profile to front."""
import disney
from common import chamber_light, frame_point, newman

CUT = {
    "shot": 8, "frames": [465, 489],
    "note": "Newman turns from the tank into the light and smiles",
    "plate": {"fn": "walls:closeup", "unletter": True},
}

# Eye centre and viewing direction, measured at the turn and its settle.
TURN = [
    (465, 269, 157, -81, .59), (467, 231, 143, -69, .59),
    (469, 204, 130, -50, .60), (471, 185, 117, -34, .61),
    (473, 169, 107, -22, .61), (475, 153, 102, -12, .62),
    (479, 147, 94, -5, .62), (485, 146, 91, -2, .61),
    (489, 146, 90, -1, .61),
]


def build(c):
    man, face = newman(c)
    man.place(465, pos=(0, 0, 0), yaw=0)
    man.pose(465, "stand", chest=[("x", 3), ("z", -5)], neck=[("x", 4), ("z", -3)], head=[("x", 13), ("z", -6)])
    man.pose(478, "stand", chest=[("x", 0), ("z", 2)], neck=[("x", 0)], head=[("x", 3), ("z", 2)], ease="in_out3")
    man.pose(489, "stand", chest=[("x", -1), ("z", 1)], neck=[("x", -1)], head=[("x", -2), ("z", 0)], ease="overshoot_soft")
    disney.overlap(man, "heavy", scale=0.8)
    disney.alive(man, 465, 489, style="newman", amp=0.8, arms=0.25, hips=0.2, seed=4)
    face.smile(469, 0.0)
    face.smile(485, 1.25, ease="overshoot_soft")
    face.finish(range(465, 490))
    for f, x, y, az, distance in TURN:
        eye = man.where(f, "head", local=man.face(0, -0.023, 0.034))
        frame_point(c, f, eye, az, 4, distance, (x, y), zoom=420, ease="linear")
    light = chamber_light(c, up=0.55, rim=1.25, tank=1.75, fill=0.16, front=0.65)
    light.key(465, energy=0.45)
    light.key(478, energy=1.1)
    light.key(489, energy=2.55)
    c.opacity(465, 0.70)
    c.opacity(466, 1)
