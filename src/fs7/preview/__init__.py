"""Model preview: see a field, battle or summon model PS1-style in seconds,
check its skinning through every original animation, and try it in game.

Python API (also used by the studio, T080):

    from fs7.preview import load_model, render_frame, render_turntable, render_animation
    m = load_model("battle", "CLOUD")                       # base disc 1
    m = load_model("field", "CLOUD", gltf="mod/models/field/CLOUD.glb")   # through the importer
    m = load_model("battle", "ENEMY016", image="out/main/final-seinfeld-7-disc1.bin")
    render_frame(m, anim=0, frame=5, yaw=30).save("x.png")  # PIL image, 320x240
    render_turntable(m, views=8)                            # one row of 8 views
    render_animation(m, 3)                                  # [PIL image] per frame, camera fixed

Modules: `model` (the PreviewModel and the rigs), `raster` (the software
rasteriser), `render` (posing, cameras, turntables, clips), `sources`
(base disc / built image / mod glTF), `sheets` (contact sheets, GIF/MP4,
stats cards), `skin` (the skin check), `ingame` (`fs7 model try`,
`fs7 battlemodel try`), `cli` (`fs7 preview`). docs/ART.md has the workflow.
"""

from __future__ import annotations

from .model import PreviewModel
from .render import render_animation, render_frame, render_turntable


def load_model(kind: str, name: str, gltf=None, image=None, disc: int = 1, **kw) -> PreviewModel:
    """kind field|battle|summon; `gltf` runs that file through the build's
    importer; `image` reads a built disc instead of the base disc. Raises
    ValueError when the import fails (`sources.load` returns the reasons)."""
    from .sources import load
    got = load(kind, name, gltf, image, disc, **kw)
    if got.errors:
        raise ValueError("; ".join(got.errors))
    return got.model


__all__ = ["PreviewModel", "load_model", "render_frame", "render_turntable", "render_animation"]
