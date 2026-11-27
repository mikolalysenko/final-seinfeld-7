"""The running family in the original canyon camera."""

import json
from pathlib import Path


def build(c):
    import gait as rig
    import family_camera

    family_camera.light(c)
    birds = [
        rig.Retriever(c, "descendant", True, 1.35),
        rig.Retriever(c, "pup left", False, 0.52),
        rig.Retriever(c, "pup right", False, 0.50),
    ]
    origin = 190 / 15 * 1.4
    args = [
        (1.4, 10, (0, origin, 0), 0),
        (1.4, 5, (-1.2, origin + 0.6, 0), 0.13),
        (1.4, 5, (0.8, origin + 1.6, 0), 0.46),
    ]
    if c.job.get("only"):
        for f in range(359):
            for b, a in zip(birds, args):
                b.key(f, *a)
    else:
        rig.bake_motion(c, birds, args)
        Path(c.job["out"], "contact-targets.json").write_text(
            json.dumps({b.name: b.proof for b in birds}) + "\n"
        )
    family_camera.follow(c, birds[0], family_camera.RUN)
    family_camera.place_family(c, birds, "run")
    c.opacity(c.first, 0.1)
    c.opacity(180, 1, ease="smooth")
