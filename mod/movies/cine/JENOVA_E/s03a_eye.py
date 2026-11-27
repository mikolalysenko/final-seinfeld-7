"""Shot 3, first part (f270-284): very close on Newman's eyes behind his glasses, turned up to
the figure. He has decided."""
import disney
from common import chamber_light, frame_point, newman

CUT = {
    "shot": 3, "frames": [270, 284],
    "note": "close on Newman's eyes: he has decided",
    # his face fills the picture: behind it the dark wall of shot 2 (FF7's f168, its figure and hand smudged
    # out as in shot 2), pushed in
    "plate": {"ff7": True, "retime": [[270, 168], [284, 168]], "erase": [[270, 0, 84, 228, 223]], "source_max": 90,
              "pan": [[270, 2.4, -72, -70]], "blur": 1.0},
}


def build(c):
    man, face = newman(c)
    man.place(270, pos=(0, 0, 0), yaw=0)
    man.pose(270, "up", head=[("x", -12), ("z", -4)])
    man.pose(275, "up", head=[("x", -11), ("z", -4.5)], ease="antic_soft")
    man.pose(284, "up", head=[("x", -15.5), ("z", -1.5)], ease="in_out3")
    disney.alive(man, 270, 284, style="newman", amp=0.6, sway=0.35, arms=0.0, hips=0.1, seed=3)
    face.finish(range(270, 285))
    # his eyes in the middle of the picture, from his right and a little below; his collar is under its edge
    eyes = lambda f: man.where(f, "head", local=man.face(0, 0, 0.035))
    frame_point(c, 270, eyes(270), -52, -4, 0.54, (150, 98), zoom=420)
    frame_point(c, 284, eyes(284), -50, -4, 0.50, (154, 98), zoom=420)
    chamber_light(c, up=0.7, rim=0.6, front=1.0)
