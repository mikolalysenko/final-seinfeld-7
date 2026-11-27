"""Measure FF7's lightning per frame of METEOFIX and write light.py (not a cut).

    uv run python mod/movies/cine/METEOFIX/_measure.py

LIGHT[f] is the share of the picture that is FF7's lightning (mattes.lightning, 0-1 summed
over the picture / its area), so a cut can flash a blue light on the Package and its debris
when FF7's bolts flash.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mattes  # noqa: E402


def main():
    from fs7.previs.cli import load_movie
    m, _ = load_movie("METEOFIX")
    vals = []
    for f in range(len(m.frames)):
        a = m.decode(m.frames[f]).astype(np.float32)
        vals.append(float(mattes.lightning(a).mean()))
    rows = ", ".join(f"{v:.3f}" for v in vals)
    with open(os.path.join(HERE, "light.py"), "w") as fh:
        fh.write('"""FF7\'s lightning per frame of METEOFIX: the share of the picture it covers (written by\n'
                 '_measure.py; plain Python, so Blender\'s side reads it)."""\n\n'
                 f"LIGHT = [{rows}]\n\n\ndef at(f):\n    return LIGHT[min(max(int(f), 0), len(LIGHT) - 1)]\n")
    print(len(vals), "frames; max", max(vals), "median", sorted(vals)[len(vals) // 2])


if __name__ == "__main__":
    main()
