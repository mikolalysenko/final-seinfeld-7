"""Cine: the movies re-made with the mod's own rigged cast (docs/FMV.md "Cine").

A movie is a set of cuts, `mod/movies/cine/<MOVIE>/<cut>.py`. Each stages a run of movie frames
in Blender (tools/cine/stage.py): the rigged movie cast (tools/cine/rig.py) animated on FF7's
own footage with its people painted out (the plate). `fs7 cine render` renders cuts, and
`fs7 cine assemble` lays them over FF7's frames shot by shot, writes each shot's
`gen/shotNN/out.mp4` (what the review board plays) and the whole movie for `mod/movies/<NAME>.toml`.
"""
