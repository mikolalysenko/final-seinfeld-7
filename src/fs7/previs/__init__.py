"""Blender previs for the movies (docs/FMV.md "Previs").

For the few shots where a re-cast interaction has to be staged exactly (who
touches whom, a reveal, a fight beat), a small spec in
`mod/movies/previs/<NAME>/shotNN.toml` places stand-in models (FF7's own
glTF exports or the mod's) with their animations, keyed moves and IK reaches
in front of FF7's frames, under FF7's movie camera where the movie has one or
a hand-keyed camera where it doesn't. `fs7 previs render NAME SHOT` runs
Blender headless (`tools/blender/previs_scene.py`) and writes a layout clip
at the shot's exact frame count, plus depth, pose and mask clips for control
adapters, next to the shot's other files. The video model restyles it; every
other shot keeps FF7's footage as its layout.

    spec      reading and checking specs; per-frame values (keys, animation time)
    camera    FF7 camera blocks and keyed cameras -> Blender camera matrices
    pose      COCO-18 keypoint tables for FF7 skeletons, OpenPose-style drawing
    render    model exports, the Blender job, plates, post-processing, promote
    cli       `fs7 previs ls|init|check|camera|render|layout`
"""
