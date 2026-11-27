"""The camera block at the start of every movie frame (docs/FORMATS.md
"Movie camera").

Each frame's payload starts with 40 bytes, little endian:

    +0   3 x 3 s16  rotation, rows, 4096 = 1.0 (orthonormal, det +1)
    +18  s16        copy of row 2's z (as in the field camera, DAT section 4)
    +20  3 x s32    position (camera space, as in the field camera)
    +32  2 x s16    unknown: 0 in 31 of 43 camera movies; constant or slowly
                    changing in the rest (D_ROPEGO -26..76 / 0..92)
    +36  u16        zoom: the projection distance (field camera "zoom"),
                    constant within most movies (113-3678)
    +38  u16        flag: 0 or 1 in long runs. On OPENINGE it is 1 on exactly
                    the frames without a camera; on others it is 1 on spans
                    that keep a camera (JUNON 139-469). Meaning unverified.

The first 38 bytes are the field camera record (ff7-flat-wiki "Camera
Matrix"); the field draws its models over the movie with it (MVCAM, default
on). Frames with no camera are all zero apart from the flag. A few frames
(HWINDFLY 181-200, U_ROPEIN, ZMIND31) hold a placeholder: rotation all
0xFFFF, position 0x7FFFFFFF, zoom 0xFFFF.

    uv run python -m fs7.moviecam EARITHDD OPENINGE   # per shot: camera frames, motion
"""

from __future__ import annotations

import math
import struct
import sys
from dataclasses import dataclass

import numpy as np

SIZE = 40
PLACEHOLDER_ZOOM = 0xFFFF


@dataclass(frozen=True)
class Camera:
    rotation: tuple[tuple[int, ...], ...]   # 3 rows of 3 s16 (4096 = 1.0)
    dup: int
    position: tuple[int, int, int]
    unknown: tuple[int, int]
    zoom: int
    flag: int

    @classmethod
    def parse(cls, raw: bytes) -> "Camera":
        if len(raw) < SIZE:
            raise ValueError(f"camera block is {SIZE} bytes, got {len(raw)}")
        r = struct.unpack_from("<9h", raw, 0)
        dup, = struct.unpack_from("<h", raw, 18)
        pos = struct.unpack_from("<3i", raw, 20)
        unk = struct.unpack_from("<2h", raw, 32)
        zoom, flag = struct.unpack_from("<HH", raw, 36)
        return cls((r[0:3], r[3:6], r[6:9]), dup, pos, unk, zoom, flag)

    def pack(self) -> bytes:
        return (struct.pack("<9h", *[v for row in self.rotation for v in row]) + struct.pack("<h", self.dup)
                + struct.pack("<3i", *self.position) + struct.pack("<2h", *self.unknown)
                + struct.pack("<HH", self.zoom, self.flag))

    @property
    def present(self) -> bool:
        """Carries a camera: anything but the flag is set (the rule movie.camera_ranges uses)."""
        return any(self.pack()[:SIZE - 2])

    @property
    def placeholder(self) -> bool:
        return self.zoom == PLACEHOLDER_ZOOM and self.position[0] == 0x7FFFFFFF

    @property
    def matrix(self) -> np.ndarray:
        return np.array(self.rotation, float) / 4096

    def orthonormal(self, tolerance: float = 0.01) -> bool:
        m = self.matrix
        return bool(np.abs(m @ m.T - np.eye(3)).max() < tolerance and abs(np.linalg.det(m) - 1) < tolerance)


def track(movie) -> list[Camera]:
    """The camera block of every frame of a `fs7.movie.Movie`."""
    return [Camera.parse(movie.camera(f)) for f in movie.frames]


def angle(a: Camera, b: Camera) -> float:
    """Degrees the camera turns between two frames."""
    r = a.matrix.T @ b.matrix
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(r) - 1) / 2))))


def shot_motion(cams: list[Camera], first: int, last: int) -> dict:
    """What a shot's camera does: frames with a camera, how far it moves and
    turns from its first to its last camera frame, zoom range, flags."""
    used = [(i, c) for i, c in enumerate(cams[first:last + 1], first) if c.present and not c.placeholder]
    out = {"first": first, "last": last, "camera_frames": len(used),
           "placeholder_frames": sum(c.placeholder for c in cams[first:last + 1]),
           "flag1_frames": sum(c.flag == 1 for c in cams[first:last + 1])}
    if used:
        (i0, a), (i1, b) = used[0], used[-1]
        out.update(moves=round(math.dist(a.position, b.position)), turns=round(angle(a, b), 1),
                   zoom=sorted({c.zoom for _, c in used})[:4],
                   still=all(c.pack()[:36] == a.pack()[:36] for _, c in used))
    return out


def check(cams: list[Camera]) -> list[str]:
    """Frames whose block doesn't read as a camera (for replaced movies, which
    must copy the blocks unchanged: fs7.movie.Movie.rebuild does)."""
    out = []
    for i, c in enumerate(cams):
        if c.present and not c.placeholder and (not c.orthonormal() or c.dup != c.rotation[2][2]):
            out.append(f"frame {i}: rotation not orthonormal or z copy off")
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    from . import config
    from . import movie as mv
    from .disc import Disc
    p = argparse.ArgumentParser(prog="python -m fs7.moviecam", description=__doc__.split("\n\n")[0])
    p.add_argument("names", nargs="+")
    a = p.parse_args(argv)
    for name in (n.upper() for n in a.names):
        for disc in (1, 2, 3):
            if not config.base_bin(disc).exists():
                continue
            d = Disc.open(config.base_bin(disc))
            try:
                path = mv.find_path(d, name)
                if path is None:
                    continue
                m = mv.Movie.from_disc(d, path)
            finally:
                d.close()
            break
        else:
            print(f"{name}: not on any disc")
            continue
        cams = track(m)
        info = config.WORK / "movies" / name / "info.json"
        shots = json.loads(info.read_text())["shots"] if info.exists() else [
            {"shot": 1, "first": 0, "last": len(cams) - 1}]
        n = sum(c.present for c in cams)
        print(f"{name}: {len(cams)} frames, {n} with a camera; problems: {check(cams) or 'none'}")
        for s in shots:
            mo = shot_motion(cams, s["first"], s["last"])
            if mo["camera_frames"] or mo["placeholder_frames"]:
                print(f"  shot {s['shot']:2} f{s['first']}-{s['last']}: {mo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
