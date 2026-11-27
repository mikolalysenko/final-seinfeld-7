"""Susan's Snap! props (T408): real things drawn in effects that have no mesh for them, on lil_jerry_props' kit.

Each of Aerith's effect files used here has the same frame as SLDFANG's (docs/LIMITS.md "Lil Jerry's new set"):
the entry stub calls the init (a1: the caster), which registers a job that flips the effect's primitive buffer every
frame (the watchdog; it retires when it is the last job). `effect_props` wraps that job with
`lil_jerry_props.keyframed_prop` (FF7's job first, then the props along per-frame Tracks) and the init with a shim
that keeps the caster and starts the Tracks; callback, state, Tracks and meshes are packed flush with the end of the
rebuilt clip container (snaps `scratch`), and every patched instruction is checked against FF7's bytes.

The files (base disc, read in the disassembly):

* BRAND (Fury Brand, The Doll): stub 0x28 `jal 0x801B0C38`; init 0xC38 (s0 = a1, the caster); watchdog 0xBD8,
  registered at 0xC68 (`lui a0, 0x801b; addiu a0, a0, 0xbd8`): the cursor 0x801D6DFC = 0x801B6DFC + (step << 16);
  the clip container 0x5148 + 7,244; the dome mesh 0x4BC4 emptied for the code.
* S_GUARD (Planet Protector, Bubble Boy): stub 0x8 `jal 0x801B0B5C`; init 0xB5C (s1 = a1); watchdog 0xAFC,
  registered at 0xB8C; the cursor 0x801D3B88; the clip container 0x10DC + 8,500 (no meshes at all).
* GOSPEL (Great Gospel, The Foundation): stub 0x50 `jal 0x801B3914`; init 0x3914 (s1 = a1); watchdog 0x38A8,
  registered at 0x3948 (it retires with fewer than 3 jobs); the cursor 0x801E09A8 = 0x801B3A84 (the uploaded sky
  TIM, reused) + 0 or 0x8000; the clip container 0x2DCE4 + 10,524.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import lil_jerry_props as P


@dataclass(frozen=True)
class Effect:
    name: str
    stub: int            # the entry's `jal init`
    init: int
    watchdog: int        # the primitive-buffer job
    watchdog_reg: int    # its `lui a0 / addiu a0` in the init
    prim: int            # the effect's primitive cursor (RAM)
    container: int       # the clip container and its span: the props go in its tail
    span: int
    hole: int | None = None   # a mesh of FF7's emptied for room: the code goes in its zeroed tail


# BRAND's dome (0x4BC4, textured, 916 bytes) is emptied: the doll needs the room, and FF7's yellow bloom over the
# party would only hide the reaction.
BRAND = Effect("BRAND", stub=0x28, init=0xC38, watchdog=0xBD8, watchdog_reg=0xC68, prim=0x801D6DFC,
               container=0x5148, span=7244, hole=0x4BC4)


# S_GUARD has no meshes: everything goes in the container's tail.
S_GUARD = Effect("S_GUARD", stub=0x8, init=0xB5C, watchdog=0xAFC, watchdog_reg=0xB8C, prim=0x801D3B88,
                 container=0x10DC, span=8500)


# GOSPEL: its sky TIM (0x3A84) is the primitive buffer once uploaded; the container's tail holds the cheque.
GOSPEL = Effect("GOSPEL", stub=0x50, init=0x3914, watchdog=0x38A8, watchdog_reg=0x3948, prim=0x801E09A8,
                container=0x2DCE4, span=10524)


def blob_of(name: str) -> bytes:
    from fs7 import config
    from fs7.disc import Disc
    d = Disc.open(config.base_bin(1))
    try:
        return d.read(f"MAGIC/{name}.BIN")
    finally:
        d.close()


def effect_props(e: Effect, track, meshes: list[bytes], flags=0x20) -> tuple[dict, list[dict], list[dict], int]:
    """`meshes` drawn along one Track (or a list of two, each with its own render `flags` if a tuple) on `e`'s
    watchdog. Returns (meshes for the look: the emptied hole, if any; scratch: what goes flush with the end of the
    clip container; code: the hole's contents plus the two checked hooks; the first scratch byte: the clips must
    pack in front of it). With a hole, the callback, state and init shim go in its zeroed tail and the Tracks and
    meshes in the container's; without one, all of it in the container's."""
    from fs7 import battlemodel as bm
    tracks = track if isinstance(track, list) else [track]
    slots = (4, 8)[:len(tracks)]
    blob = blob_of(e.name)
    end = e.container + e.span

    def code_parts(lay, at_tracks, at_mesh):
        state = lay.reserve(24, "the props' state: frame, two tracks, anchor x, z, y")
        caster = lay.reserve(4, "the caster (the init's a1)")
        table = lay.put(struct.pack(f"<{len(meshes)}I", *(P.BASE + a for a in at_mesh)), "the prop meshes' addresses")
        wrap = lay.put(P.keyframed_prop(e.watchdog, state, table, P.BASE + caster, e.prim, slots=slots, flags=flags),
                       "the watchdog job, then the props")
        shim = lay.put(P.init_shim(state, tuple(at_tracks + [0] * (2 - len(at_tracks))), e.init, caster=caster),
                       "the init through the shim: the caster, the Tracks")
        return wrap, shim

    def data_parts(lay):
        at_tracks = [lay.put(t.encode(), f"prop track {k}") for k, t in enumerate(tracks)]
        return at_tracks, [lay.put(m, f"prop mesh {k}") for k, m in enumerate(meshes)]

    hole = {}
    if e.hole is not None:
        old, hole_end = bm.Mesh.parse(blob, e.hole)
        empty = bm.Mesh([], [], old.pages).encode()
        need = sum((len(m) + 15) & ~15 for m in meshes) + sum((len(t.encode()) + 15) & ~15 for t in tracks)
        tail = P.Layout((end - need) & ~15, end)
        at_tracks, at_mesh = data_parts(tail)
        lay = P.Layout((e.hole + len(empty) + 15) & ~15, hole_end)
        wrap, shim = code_parts(lay, at_tracks, at_mesh)
        code = [{"at": hex(a), "old": bytes(len(raw)).hex(), "new": raw.hex(), "about": about}
                for a, raw, about in lay.parts if any(raw)]
        hole = {hex(e.hole): {"hex": empty.hex(), "bytes": len(empty), "about": "emptied: its tail holds the props' code"}}
    else:
        dry = P.Layout(0x10, None)                  # (not 0: a Track at 0 reads as none and shortens the shim)
        code_parts(dry, *data_parts(dry))
        tail = P.Layout((end - (dry.at - 0x10)) & ~15, end)
        at_tracks, at_mesh = data_parts(tail)
        wrap, shim = code_parts(tail, at_tracks, at_mesh)
        code = []
    assert blob[e.stub:e.stub + 4] == P.jal_bytes(e.init), f"{e.name} {e.stub:#x}: not jal init"
    for at, raw, about in ((e.watchdog_reg, P.lui_addiu_a0(blob, e.watchdog_reg, wrap), "the watchdog through the props"),
                           (e.stub, P.jal_bytes(shim), "the init through the props' shim")):
        code.append({"at": hex(at), "old": blob[at:at + len(raw)].hex(), "new": raw.hex(), "about": about})
    return hole, tail.scratch(), code, tail.parts[0][0]
