"""Proportions of a battle model, part by part, without touching its skeleton (T218).

    uv run python mod/graphics/source/models/battle_proportions.py kramer        # YUFI in place

Mikola, 2026-11-11: "kramers combat model looks bad, fix the proportions for all parts. he
is tall not megalocephalic". Kramer's battle head with its hair was a quarter of his height
and nearly as wide as his chest (0.26 m against 0.29 m), on thin limbs. A battle mesh is
stored in its bone's own frame, z along the bone, so a part is resized about its joint
without moving a joint: the skeleton, every clip, the weapons and the attachment bones stay
byte for byte, and no polygon is added (the party's GPU buffer is nearly full,
docs/MODELS.md "Rendering").

A scale is (x, y, z) in the bone's frame: z along the bone, x and y across it. A model
that already has `fs7_battle_proportions` is refused.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import face_pass as fp  # noqa: E402

BATTLE = ROOT / "mod" / "models" / "battle"

SPECS: dict[str, tuple[tuple[str, ...], dict[str, tuple[float, float, float]]]] = {
    # Kramer's YUFI was resized here in T218 (head to four fifths, a broader trunk, thicker limbs); kramer_ff7.py
    # (T230) now builds it whole from FF7's Reno and Cid
}


def resize(src: Path, out: Path, scales: dict[str, tuple[float, float, float]]) -> dict:
    g = fp.Glb(src)
    if "fs7_battle_proportions" in g.doc.get("extras", {}):
        raise ValueError(f"{src.name} already has its proportions pass: start from the model before it")
    report = {"recipe": "mod/graphics/source/models/battle_proportions.py", "source_sha256": g.sha, "parts": {}}
    for node, scale in scales.items():
        s = g.soup(node)
        before = s.pos.reshape(-1, 3).max(0) - s.pos.reshape(-1, 3).min(0)
        s.pos = s.pos * scale
        n = s.nrm / scale                      # normals follow the inverse scale
        s.nrm = n / ((n ** 2).sum(-1, keepdims=True) ** .5).clip(1e-9)
        g.set_soup(node, s, plain=fp.PLAIN)
        report["parts"][node] = {"scale": list(scale), "size_before_m": [round(float(v), 3) for v in before],
                                 "triangles": len(s)}
    g.doc.setdefault("extras", {})["fs7_battle_proportions"] = report
    g.save(out)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name", choices=sorted(SPECS))
    ap.add_argument("--source", type=Path, help="a folder with the models to start from (<MODEL>.glb)")
    ap.add_argument("--out", type=Path, help="a folder for the results (default: over the installed models)")
    a = ap.parse_args()
    models, scales = SPECS[a.name]
    for model in models:
        installed = BATTLE / model / f"{model}.glb"
        src = (a.source / f"{model}.glb") if a.source else installed
        print(model, json.dumps(resize(src, (a.out / f"{model}.glb") if a.out else installed, scales)))


if __name__ == "__main__":
    main()
