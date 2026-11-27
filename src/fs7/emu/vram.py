"""The PS1's VRAM (1024 x 512 halfwords) out of a PCSX ReARMed save state,
and checks that a TIM the game keeps resident is still intact (T159).

The core doesn't expose VRAM through libretro's memory API, but its save
state (libpcsxcore/misc.c SaveState) is a fixed layout:

    32-byte header ("STv4 PCSX..."), u32 version, u8 HLE,
    a 128 x 96 RGB thumbnail, RAM (2 MiB), BIOS (512 KiB), scratch/IO
    (64 KiB), part of psxRegs (its size depends on the core's build),
    then the GPU plugin's GPUFreeze_t: u32 version (1), u32 status,
    256 x u32 control, VRAM 1 MiB.

`from_state` finds the GPUFreeze_t after the registers (version 1 and a
status word with the GPU's ready bits) instead of trusting a register size.

The field and menu modules never reload INIT/WINDOW.BIN after a battle: the
dialog font (section 1, a 4 bpp TIM at VRAM (896, 256), CLUT (256, 496))
and the window graphics stay from boot, so anything the battle writes over
them shows as broken text until the game is reset. `font_damage` compares
the font's VRAM with the TIM on the disc being run.
"""

from __future__ import annotations

import struct
from functools import lru_cache
from pathlib import Path

import numpy as np

W, H = 1024, 512
HEADER = 32 + 4 + 1 + 128 * 96 * 3          # header, version, HLE flag, thumbnail
RAM_SIZE, BIOS_SIZE, HW_SIZE = 0x200000, 0x80000, 0x10000
READY = 0x14000000                           # GPU status: ready for a command word and for DMA


class VramError(RuntimeError):
    pass


def from_state(blob: bytes) -> np.ndarray:
    """VRAM (512 rows x 1024 u16) from a PCSX ReARMed save state."""
    if not blob.startswith(b"STv4 PCSX"):
        raise VramError(f"not a PCSX ReARMed save state (header {blob[:12]!r})")
    base = HEADER + RAM_SIZE + BIOS_SIZE + HW_SIZE
    for k in range(base, min(base + 0x2000, len(blob) - 8 - 4 * 256), 4):
        version, status = struct.unpack_from("<II", blob, k)
        if version != 1 or status & READY != READY:
            continue
        # ulControl[i] keeps the last GP1(i) word, command byte on top: the game has set
        # display enable (3) to display mode (8) before anything is on screen
        control = struct.unpack_from("<9I", blob, k + 8)
        if any(control[i] >> 24 != i for i in range(3, 9)):
            continue
        start = k + 8 + 4 * 256
        if start + 2 * W * H > len(blob):
            break
        return np.frombuffer(blob, dtype="<u2", count=W * H, offset=start).reshape(H, W).copy()
    raise VramError("no GPU state (GPUFreeze_t) after the CPU registers in this save state")


def read(m) -> np.ndarray:
    """The machine's VRAM now (a save state is taken; nothing changes)."""
    return from_state(m.save_state())


def ram_of_state(blob: bytes) -> bytes:
    return blob[HEADER:HEADER + RAM_SIZE]


def rgb(v: np.ndarray) -> np.ndarray:
    """15-bit VRAM words as an 8-bit RGB image (STP bit dropped)."""
    return np.stack([(v & 31) << 3, ((v >> 5) & 31) << 3, ((v >> 10) & 31) << 3], -1).astype(np.uint8)


# -- resident TIMs -------------------------------------------------------------------

def tim_blocks(blob: bytes) -> list[tuple[str, int, int, int, int, np.ndarray]]:
    """A TIM's VRAM blocks: ("clut" | "image", x, y, w, h, words)."""
    from ..tim import Tim
    t = Tim.parse(blob)
    out = []
    for what, off in (("clut", t.clut_off), ("image", t.img_off)):
        if off is None:
            continue
        x, y, w, h = struct.unpack_from("<4H", t.blob, off - 8)
        words = np.frombuffer(t.blob, dtype="<u2", count=w * h, offset=off).reshape(h, w)
        out.append((what, x, y, w, h, words))
    return out


@lru_cache(maxsize=4)
def _window_tims(image: str) -> tuple[bytes, bytes]:
    from ..disc import Disc
    from ..kernel import Kernel
    bin_ = Path(image).with_suffix(".bin")
    d = Disc.open(bin_ if bin_.exists() else Path(image))
    try:
        k = Kernel(d.read("INIT/WINDOW.BIN"))
        return k.sections[0].raw, k.sections[1].raw
    finally:
        d.close()


def damage(v: np.ndarray, blob: bytes) -> dict:
    """How many VRAM words of a TIM differ from it: {"image": n, "clut": n, "where": (x, y, w, h) of the
    damaged part of the image or None}."""
    out = {"image": 0, "clut": 0, "where": None}
    for what, x, y, w, h, words in tim_blocks(blob):
        bad = v[y:y + h, x:x + w] != words
        out[what] = int(bad.sum())
        if what == "image" and bad.any():
            ys, xs = np.nonzero(bad)
            out["where"] = (x + int(xs.min()), y + int(ys.min()), int(xs.max() - xs.min()) + 1,
                            int(ys.max() - ys.min()) + 1)
    return out


def font_damage(m, image) -> dict:
    """The dialog font (WINDOW.BIN section 1) in VRAM against the TIM on the disc `image`:
    {"image": words differing, "clut": words differing, "where": rectangle or None}."""
    return damage(read(m), _window_tims(str(image))[1])


def save_png(v: np.ndarray, path) -> Path:
    from PIL import Image
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb(v)).save(path)
    return path
