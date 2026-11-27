"""Cameras for previs: FF7's movie camera blocks and hand-keyed cameras, as
the matrices a Blender camera takes.

FF7's camera (docs/FORMATS.md "Movie camera", the field camera record) is a
GTE camera: a world point p (field units, z up) goes to camera space as
`c = R p + T` (R = the rotation rows / 4096, T = the position), with x right,
y down and z forward, and lands on the 320-pixel-wide picture at
`(160 + zoom * cx / cz, 112 + zoom * cy / cz)`. Checked by projecting a
field's walkmesh with the camera blocks of the movie it plays: JUNELE2's
elevator floor over JUNELEIN, whose last block is the field's own camera
(docs/FMV.md "Previs").

Blender's camera looks down its local -z with +y up, so its world matrix
has the columns (R[0], -R[1], -R[2]) and sits at -Rᵀ T. Field units become
metres by dividing by the spec's `field_scale` (512, the glTF exports' unit).
"""

from __future__ import annotations

import math

import numpy as np

from .. import moviecam
from .spec import Camera as CameraSpec
from .spec import camera_key_values, interpolate

WIDTH, HEIGHT = 320, 224          # the movie picture the zoom is measured on
CENTRE = (WIDTH / 2, HEIGHT / 2)


def ff7_to_blender(cam: moviecam.Camera, field_scale: float = 512.0) -> np.ndarray:
    """A camera block -> the 4×4 world matrix of a Blender camera (metres)."""
    r = cam.matrix
    t = np.array(cam.position, float)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = r[0], -r[1], -r[2]
    m[:3, 3] = -(r.T @ t) / field_scale
    return m


def look_at(position, target, roll: float = 0.0) -> np.ndarray:
    """A Blender camera world matrix at `position` looking at `target` (z up)."""
    p, t = np.asarray(position, float), np.asarray(target, float)
    fwd = t - p
    if np.linalg.norm(fwd) < 1e-9:
        raise ValueError("camera position and target are the same point")
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.999 else np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    if roll:
        c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll))
        right, up = c * right + s * up, -s * right + c * up
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, up, -fwd, p
    return m


def project(matrix: np.ndarray, zoom: float, points, size=(WIDTH, HEIGHT)) -> np.ndarray:
    """World points (metres) -> pixels (x, y, depth) on a picture of `size`
    for a Blender camera matrix and an FF7 zoom (pixels at 320 wide)."""
    pts = np.atleast_2d(np.asarray(points, float))
    inv = np.linalg.inv(matrix)
    c = pts @ inv[:3, :3].T + inv[:3, 3]           # Blender camera space: -z forward
    depth = -c[:, 2]
    k = size[0] / WIDTH
    with np.errstate(divide="ignore", invalid="ignore"):
        x = size[0] / 2 + k * zoom * c[:, 0] / depth
        y = size[1] / 2 - k * zoom * c[:, 1] / depth
    return np.stack([x, y, depth], axis=1)


def project_ff7(cam: moviecam.Camera, points) -> np.ndarray:
    """Field points straight through FF7's own formula (no Blender matrix):
    the reference `project` is tested against."""
    p = np.atleast_2d(np.asarray(points, float))
    c = p @ cam.matrix.T + np.array(cam.position, float)
    return np.stack([CENTRE[0] + cam.zoom * c[:, 0] / c[:, 2], CENTRE[1] + cam.zoom * c[:, 1] / c[:, 2], c[:, 2]],
                    axis=1)


def lens_mm(zoom: float, sensor_mm: float = 36.0) -> float:
    """Blender focal length (horizontal sensor fit) for an FF7 zoom."""
    return zoom * sensor_mm / WIDTH


def zoom_for_fov(fov_deg: float) -> float:
    """FF7 zoom for a horizontal field of view."""
    return (WIDTH / 2) / math.tan(math.radians(fov_deg) / 2)


def frames(spec_camera: CameraSpec, shot_frames, field_scale: float, blocks: list | None = None) -> list[dict]:
    """Per movie frame: {"frame", "matrix" (4×4 list), "zoom", "source"}.
    `blocks` is the movie's camera track (fs7.moviecam.track) for source =
    movie; frames whose block holds no camera keep the last good one."""
    out = []
    if spec_camera.source == "movie":
        if not blocks:
            raise ValueError("camera.source = movie, but the movie has no camera blocks")
        last = None
        for f in shot_frames:
            i = min(max(f + spec_camera.offset, 0), len(blocks) - 1)
            b = blocks[i]
            ok = b.present and not b.placeholder
            if ok:
                last = (ff7_to_blender(b, field_scale), float(b.zoom), b.flag)
            if last is None:
                raise ValueError(f"movie frame {f}: no camera block at or before it in the shot")
            out.append({"frame": f, "matrix": last[0].tolist(), "zoom": last[1], "flag": last[2],
                        "source": "movie" if ok else "held"})
        return out
    keys = camera_key_values(spec_camera.keys, spec_camera.zoom)
    for f in shot_frames:
        v = interpolate(keys, f, spec_camera.ease)
        out.append({"frame": f, "matrix": look_at(v[0:3], v[3:6], v[7]).tolist(), "zoom": v[6], "source": "keys"})
    return out
