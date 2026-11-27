"""The running family in the original canyon camera."""

import json
from pathlib import Path


def build(c):
    import family_camera
    import ascent_rig as rig

    family_camera.light(c)
    birds = [
        rig.Retriever(c, "descendant", True, 1.35),
        rig.Retriever(c, "pup left", False, 0.52),
        rig.Retriever(c, "pup right", False, 0.50),
    ]
    rig.keys(c, birds, 359, 632, dense=not bool(c.job.get("only")))
    Path(c.job["out"], "contact-targets.json").write_text(
        json.dumps({b.name: b.proof for b in birds}) + "\n"
    )
    family_camera.follow(c, birds[0], family_camera.CLIMB)
    family_camera.place_family(c, birds, "climb")
