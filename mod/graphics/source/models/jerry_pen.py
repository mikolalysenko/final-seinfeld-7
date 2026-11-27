"""Astronaut Pen: an opaque, hand-anchored prop inside KYOGIRI's fixed memory budget.

The rebuilt clips leave a tail before the original TIM. Reserve it while
packing, then install the mesh/callback there. Never overwrite live animation
bytes or grow into the overlay's primitive buffers.
"""
from __future__ import annotations

import json
import struct

import cameo_kit as C
import snap_kit as K
from elaine_props import BASE, draw_callback

CALLBACK = 0xF00
MESH = 0x10A0
CASTER = 0x14C8


def pen_mesh():
    # Slightly oversized so a metal barrel, gold nib and blue cap survive native resolution (T368: 1.6x).
    # T406 (Mikola: "the direction of the pen should be facing forward not up"): the pen lies along the hand bone
    # (+z runs from the wrist out past the fingers), nib out front like a dagger thrust at the foe, the blue cap
    # behind the fist.
    k = 1.6
    parts = [C.tube([(0, 0, -60 * k), (0, 0, 190 * k)], [20 * k, 20 * k], (165, 183, 197), sides=6, caps=True),
             C.tube([(0, 0, 190 * k), (0, 0, 265 * k)], [20 * k, 0], (229, 214, 162), sides=6, caps=True),
             C.tube([(0, 0, -105 * k), (0, 0, -60 * k)], [22 * k, 22 * k], (25, 54, 125), sides=6, caps=True)]
    return bytes.fromhex(K.mesh_json(C.Soup.join(parts))["hex"])


def apply(path):
    from fs7 import config
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        blob = d.read("MAGIC/KYOGIRI.BIN")
    finally:
        d.close()
    raw = pen_mesh()
    code = draw_callback(0x63C, MESH, bone=K.R_HAND, actor_ptr=BASE + CASTER,
                         primitive_ptr=0x801D3620, flags=0x20)
    assert CALLBACK + len(code) <= MESH and MESH + len(raw) <= CASTER
    data = json.loads(path.read_text())
    data["scratch"] = [{"at": hex(at), "hex": value.hex(), "about": note}
                       for at, value, note in [(CALLBACK, code, "Draw the pen after the native buffer reset"),
                                               (MESH, raw, "Silver pen with gold nib and blue cap"),
                                               (CASTER, bytes(4), "Actual caster index, written by effect init")]]
    # Keep all original hit/effect callbacks. Only wrap the per-frame buffer
    # reset; its original reset runs first, then the pen uses that buffer.
    changes = [(0x6CC, struct.pack("<II", 0x3C04801B, 0x24840000 | CALLBACK)),
               (0x6D8, struct.pack("<I", (43 << 26) | (4 << 21) | (17 << 16) | (CASTER - CALLBACK)))]
    data["code"] = [{"at": hex(at), "old": blob[at:at + len(raw)].hex(), "new": raw.hex(),
                     "about": "Pen callback and caster in the reserved clip tail"} for at, raw in changes]
    # Keep the native tracking camera: the approach moves Jerry in world
    # space. Move its two front variants sideways to separate his pen from
    # the target. Variant 1 uses the opposite shoulder. Mirror-specific
    # depth and the tracking focus remain intact across all CAMDAT files.
    data["camera"] = [{"id": 52, "script": 0, "variant": v, "offset": 0,
                       "old": "e700000030f8", "new": "e700dc0588fa",
                       "about": "Track the pen from a side angle clear of foreground enemies"}
                      for v in (0, 2)]
    data["camera"] += [{"id": 52, "script": 0, "variant": v, "offset": 12,
                        "old": "e500000030f8", "new": "e500d00750fb",
                        "about": "Keep the writing and hit shot clear of the enemy's back"}
                       for v in (0, 2)]
    data["camera"].append({"id": 52, "script": 0, "variant": 1, "offset": 2,
                           "old": "e40030f830f8d0073c", "new": "e400d00750fb08073c",
                           "about": "Keep Jerry's writing hand on the clear side of the enemy"})
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
