"""Checking the renderer, the battle frame rate and the weapon pose against the emulator.

    uv run python -m fs7.preview.match [--slot 0] [--out DIR]

Cloud's battle model with its idle (slot 0) replaced by slot SLOT (0 keeps
his own 20-frame idle; 2 is a 45-frame swing that twirls the sword, whose angles
accumulate past five turns), the same model with the body's meshes removed
(the sword alone) and with every mesh removed (a clean plate), each run
through battle 300 with the MPs paralysed. Then:

* the frame rate: the screen updates every 4 vsyncs in battle, and the
  animation loops every 4 x its frame count (slot 0: 80 vsyncs, slot 2:
  180), so one animation frame per battle frame, 15 per second;
* the game's camera: the screen positions of the model's polygon corners
  are read from the game's own GPU packets in RAM (gouraud POLY_G3/G4,
  matched to the mesh by their corner colours) and a 3x4 projection is
  fitted to the body's (DLT, posed by our decode of the animation frame
  that fits best, ~0.25 px); the weapon's corners in the same packets are
  then compared with our weapon pose (~0.3 px in slot 0 and slot 2: the
  preview poses the sword as the game does);
* the look: renders with that camera, the animation phase taken from the
  silhouettes (each run its own: load times differ), drawn over the clean
  plate next to the emulator's frame, with the overlap (IoU) and mean
  colours, and the sword alone against the sword-only run (IoU, and the
  share of each within a pixel of the other: a thin blade is a pixel or two
  wide). Slot 0: model IoU ~0.85, rendered sword within a pixel of the
  game's ~0.96; slot 2: ~0.73 and ~0.92 (floor-shadow differences and
  blades seen end-on cost the rest).

Writes match.png and match.json to out/<branch>/preview/match/ (slot 0) or
match-slot<N>/.
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .. import config, lzss
from . import sheets

PARALYSIS = 1 << 25
WEAPON_SLOTS = 52             # party models: the first weapon animation slot (docs/FORMATS.md)
ACTORS = 0x800F83E0


def _images(slot: int) -> tuple[list[Path], int]:
    """Three copies of disc 1 with Cloud's slot `slot` (and its weapon slot)
    played as the idle: the whole model, the sword alone (body meshes
    removed) and a clean plate (every mesh removed)."""
    from ..battlemodel import BattleModel
    from ..disc import Disc
    from .ingame import clone, local_copy, try_dir
    base = local_copy(config.base_bin(1))
    out = []
    frames = 0
    for name, body_mesh, sword in (("match-swap", True, True), ("match-sword", False, True),
                                   ("match-plate", False, False)):
        img = clone(base, try_dir() / f"{name}.bin")
        d = Disc.open(img, writable=True)
        try:
            m = BattleModel.parse(lzss.decompress(d.read("ENEMY6/CLOUD.LZS")), "CLOUD")
            slots = m.animation_slots()
            body, weapon, _ = m.animations()
            frames = len(body[slot].frames)
            m.sections[slots[0]] = m.sections[slots[slot]]
            if slot in weapon:                # weapon slot k + 52 moves the sword during body slot k
                m.sections[slots[WEAPON_SLOTS]] = m.sections[slots[WEAPON_SLOTS + slot]]
            if not body_mesh:
                for b in m.skeleton.bones:
                    b.mesh = None
            if not sword:
                for w in m.weapons.values():
                    w.bones[0].mesh = None
            d.replace("ENEMY6/CLOUD.LZS", lzss.compress(m.encode()), "match")
            d.finish()
        finally:
            d.close()
        out.append(img)
    return out, frames


def _record(m, image: Path, start: int = 700, n: int = 600, rams: int = 0) -> tuple[np.ndarray, list]:
    """The screen for `n` vsyncs from `start` after the battle request, and
    `rams` copies of RAM spread over the same stretch."""
    from ..emu import ram as R
    m.load(image.with_suffix(".cue"))
    m.new_game()
    m.wait_field(116, 3000)
    m.run(60)
    for a, data in R.battle_request(300):
        m.poke(a, data)
    out, mem = [], []
    keep = set(start + np.linspace(0, n - 1, rams).astype(int)) if rams else set()
    for t in range(start + n):
        m.run(1)
        for k in (4, 5, 6):
            a = ACTORS + 0x68 * k
            if 0 < m.u32(a + 0x30) < 100000:
                m.poke(a, struct.pack("<I", m.u32(a) | PARALYSIS))     # the MPs don't act
        if t >= start:
            out.append(m.frame.copy())
        if t in keep:
            mem.append(m.ram().copy())
    return np.array(out), mem


def loop_period(frames: np.ndarray, box) -> tuple[int, int, float]:
    """(vsyncs between screen updates, loop length in vsyncs, residual)."""
    x0, y0, x1, y1 = box
    c = frames[:, y0:y1, x0:x1].astype(np.int16)
    upd = np.nonzero(np.abs(np.diff(c, axis=0)).max((1, 2, 3)) > 16)[0]
    step = int(np.bincount(np.diff(upd)).argmax()) if len(upd) > 1 else 1
    best = None
    for lag in range(8 * step, len(c) // 2, step):
        d = float(np.mean([np.abs(c[k] - c[k + lag]).mean() for k in range(0, len(c) - lag, step)]))
        if best is None or d < best[1]:
            best = (lag, d)
    return step, best[0], best[1]


# -- the game's own camera, from its GPU packets ------------------------------

def gpu_packets(ram: np.ndarray) -> list[tuple[int, tuple, list]]:
    """Gouraud polygon packets anywhere in RAM (POLY_G3 0x30/0x32 after a
    6-word tag, POLY_G4 0x38/0x3A after an 8-word one): (word index, the
    colour of each corner, the screen x, y of each corner)."""
    w = np.frombuffer(np.ascontiguousarray(ram).tobytes(), "<u4").astype(np.int64)
    out = []
    for size, code, corners in ((6, 0x30, 3), (8, 0x38, 4)):
        for i in np.nonzero(((w[:-9] >> 24) == size) & (((w[1:-8] >> 24) & 0xFE) == code))[0]:
            rgb = tuple((int(w[i + 1 + 2 * j]) & 0xFF, int(w[i + 1 + 2 * j]) >> 8 & 0xFF,
                         int(w[i + 1 + 2 * j]) >> 16 & 0xFF) for j in range(corners))
            xy = []
            for j in range(corners):
                v = int(w[i + 2 + 2 * j])
                x, y = v & 0xFFFF, v >> 16 & 0xFFFF
                xy.append((x - 0x10000 if x & 0x8000 else x, y - 0x10000 if y & 0x8000 else y))
            out.append((int(i), rgb, xy))
    out.sort()
    return out


def colour_table(bm, weapon_bone: int, weapon: int = 0) -> dict[tuple, tuple[int, list]]:
    """Gouraud polygons whose corner colours are unique in the model (body
    and weapon): colours -> (bone, corner positions in the bone's frame)."""
    seen: dict[tuple, list] = {}
    parts = [(i, b.mesh) for i, b in enumerate(bm.skeleton.bones) if b.mesh is not None]
    wl = bm.weapon_list()
    if wl:
        parts.append((weapon_bone, bm.weapons[wl[weapon]].bones[0].mesh))
    for bone, mesh in parts:
        for p in mesh.polys if mesh is not None else []:
            if p.kind[0] == "c":
                seen.setdefault(tuple(tuple(c[:3]) for c in p.rgb), []).append(
                    (bone, [mesh.vertices[v] for v in p.v]))
    return {k: v[0] for k, v in seen.items() if len(v) == 1}


def _dlt(x3: np.ndarray, x2: np.ndarray) -> np.ndarray:
    a = np.zeros((2 * len(x3), 12))
    h = np.c_[x3, np.ones(len(x3))]
    a[0::2, 0:4] = h
    a[1::2, 4:8] = h
    a[0::2, 8:] = -x2[:, :1] * h
    a[1::2, 8:] = -x2[:, 1:] * h
    return np.linalg.svd(a)[2][-1].reshape(3, 4)


def _reproject(p: np.ndarray, x3: np.ndarray) -> np.ndarray:
    h = np.c_[x3, np.ones(len(x3))] @ p.T
    return h[:, :2] / h[:, 2:3]


def packet_groups(packets: list, table: dict) -> list[list]:
    """The model's packets in RAM, split into one group per drawn frame (the
    game double-buffers its packets: a colour seen again starts the next)."""
    groups, cur, seen = [], [], set()
    for _, rgb, xy in packets:
        if rgb not in table:
            continue
        if rgb in seen:
            groups.append(cur)
            cur, seen = [], set()
        seen.add(rgb)
        bone, local = table[rgb]
        cur += [(bone, v, s) for v, s in zip(local, xy)]
    return groups + [cur]


def game_camera(model, poses: np.ndarray, rams: list, table: dict, log=print) -> tuple:
    """The battle camera as a 3x4 projection, fitted (DLT) to the screen
    positions of the body's polygon corners in the game's own GPU packets,
    posed by our decode of the animation frame that fits best. Then the
    weapon's corners in the same packets are compared with our weapon pose.
    Returns (MatrixCamera, report)."""
    from .raster import MatrixCamera
    wb = model.weapon_bone
    best, checks = None, []
    for ram in rams:
        for g in packet_groups(gpu_packets(ram), table):
            body = [(b, v, s) for b, v, s in g if b != wb]
            weap = [(b, v, s) for b, v, s in g if b == wb]
            if len(body) < 24:
                continue
            bones = np.array([b for b, _, _ in body])
            loc = np.array([[*v, 1.0] for _, v, _ in body])
            x2 = np.array([s for _, _, s in body], float)
            pts = np.einsum("fpij,pj->fpi", poses[:, bones], loc)[..., :3]
            fits = []
            for f in range(len(poses)):
                p = _dlt(pts[f], x2)
                fits.append((float(np.abs(_reproject(p, pts[f]) - x2).mean()), f, p))
            err, f, p = min(fits, key=lambda t: t[0])
            row = {"frame": f, "body_px": round(err, 2), "body_points": len(body)}
            if len(weap) >= 6:
                wl = np.array([[*v, 1.0] for _, v, _ in weap])
                w3 = (wl @ poses[f, wb].T)[:, :3]
                w2 = np.array([s for _, _, s in weap], float)
                row["weapon_px"] = round(float(np.abs(_reproject(p, w3) - w2).mean()), 2)
                row["weapon_points"] = len(weap)
            checks.append(row)
            if best is None or err < best[0]:
                best = (err, p)
    if best is None:
        raise RuntimeError("no packets of the model found in RAM")
    w = [c["weapon_px"] for c in checks if "weapon_px" in c]
    rep = {"body_px": round(float(np.median([c["body_px"] for c in checks])), 2), "drawn_frames": len(checks),
           "weapon_px": round(float(np.median(w)), 2) if w else None,
           "weapon_px_p90": round(float(np.percentile(w, 90)), 2) if w else None, "checks": checks}
    log(f"game camera from {len(checks)} drawn frames in RAM; mean corner error (median over the frames): "
        f"body {rep['body_px']} px, weapon {rep['weapon_px']} px (90% of frames within {rep['weapon_px_p90']})")
    return MatrixCamera(best[1]), rep


def _part(model, keep: np.ndarray):
    """The model with only the triangles in `keep` (e.g. the weapon alone)."""
    import copy
    from dataclasses import fields
    m = copy.copy(model)
    t = model.tris
    m.tris = type(t)(**{f.name: (getattr(t, f.name)[keep] if getattr(t, f.name) is not None else None)
                        for f in fields(t)})
    return m


def _phase(model, poses: np.ndarray, cam, sil: list, usable: list, nframes: int) -> tuple[int, float]:
    """The animation frame on screen at the first update: the best overlap
    with the emulator's silhouettes, the camera fixed (each run has its own:
    the load time differs with the file)."""
    from .render import draw
    probe = usable[::max(1, len(usable) // 8)][:8]
    masks = []
    for k in range(nframes):
        r = np.asarray(draw(model, poses[k], cam, floor=False, background=(255, 0, 255), dither=False,
                            lighting=False))
        masks.append(~((r[..., 0] == 255) & (r[..., 1] == 0) & (r[..., 2] == 255)))

    def score(ph):
        return float(np.mean([(masks[(ph + n) % nframes] & sil[n]).sum() / max(1, (masks[(ph + n) % nframes]
                                                                                  | sil[n]).sum())
                              for n in probe]))
    ph = max(range(nframes), key=score)
    return ph, score(ph)


def _silhouette(a: np.ndarray, plate: np.ndarray, u: int, step: int, menu: int, shadow: bool = False) -> np.ndarray:
    """What differs from the closest plate capture (same vsync phase).
    `shadow`: drop what only got darker, i.e. the floor shadow, which is
    drawn under the sword-only model differently from the empty one."""
    def diff(p):
        d = a[u].astype(np.int16) - p.astype(np.int16)
        m = np.abs(d).max(-1) > 20
        return m & ~(d < -10).all(-1) if shadow else m
    near = [plate[j] for j in range(max(0, u - 3 * step), min(len(plate), u + 3 * step + 1), step)]
    d = min((diff(p) for p in near), key=lambda x: int(x.sum()))
    d[menu:] = False
    return d


def _iou(x: np.ndarray, y: np.ndarray) -> float:
    return float((x & y).sum() / max(1, (x | y).sum()))


def _grow(m: np.ndarray) -> np.ndarray:
    """The mask grown by one pixel (3 x 3)."""
    g = m.copy()
    g[1:] |= m[:-1]
    g[:-1] |= m[1:]
    h = g.copy()
    h[:, 1:] |= g[:, :-1]
    h[:, :-1] |= g[:, 1:]
    return h


def _within_1px(x: np.ndarray, y: np.ndarray) -> float:
    """The share of x's pixels that lie within a pixel of y's."""
    return float((x & _grow(y)).sum() / max(1, x.sum()))


def run(slot: int = 0, out: Path | None = None, log=print) -> dict:
    from ..battlemodel import load as load_battle
    from ..disc import Disc
    from ..emu.boot import Machine
    from .render import draw
    from .sources import load
    t0 = time.time()
    (swap, sword, plate), nframes = _images(slot)
    m = Machine(swap.with_suffix(".cue"))
    try:
        a, rams = _record(m, swap, rams=6)
        w, _ = _record(m, sword)
        b, _ = _record(m, plate)
    finally:
        m.close()
    menu = 170                                              # the battle menu starts here
    ys, xs = np.nonzero((np.abs(a.astype(np.int16) - b.astype(np.int16)).max(-1) > 20)[:, :menu].any(0))
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    step, period, resid = loop_period(a, box)
    log(f"screen updates every {step} vsyncs; the {nframes}-frame animation loops every {period} vsyncs "
        f"({period / nframes:g} vsyncs per frame, {60 / (period / nframes):.2f} frames per second)")
    # one capture per screen update; the model's (and the sword's) silhouette against the plate
    upd = np.nonzero(np.abs(np.diff(a[:, :menu].astype(np.int16), axis=0)).max((1, 2, 3)) > 16)[0] + 1
    first = int(upd[0]) % step if len(upd) else 0
    updates = list(range(first, len(a), step))[:3 * nframes]
    sil = [_silhouette(a, b, u, step, menu) for u in updates]
    sil_w = [_silhouette(w, b, u, step, menu, shadow=True) for u in updates]
    usable = [n for n, s in enumerate(sil) if s.sum() > 20]
    model = load("battle", "CLOUD").model
    poses = model.poses(model.stats["slots"].index(slot))
    disc = Disc.open(config.base_bin(1))
    try:
        table = colour_table(load_battle(disc, "CLOUD"), model.weapon_bone)
    finally:
        disc.close()
    cam, packets = game_camera(model, poses, rams, table, log)
    phase, _ = _phase(model, poses, cam, sil, usable, nframes)
    blade = _part(model, model.tris.bone == model.weapon_bone)
    phase_w, _ = _phase(blade, poses, cam, sil_w, [n for n, s in enumerate(sil_w) if s.sum() > 20], nframes)
    log(f"animation frame {phase} on screen at the first update (sword-only run: {phase_w})")
    pics, rows = [], []
    for n in range(len(updates)):
        u = updates[n]
        k = (phase + n) % nframes
        img = draw(model, poses[k], cam, floor=False, background=(255, 0, 255))
        r = np.asarray(img)
        mask = ~((r[..., 0] == 255) & (r[..., 1] == 0) & (r[..., 2] == 255))
        rw = np.asarray(draw(blade, poses[(phase_w + n) % nframes], cam, floor=False, background=(255, 0, 255),
                             dither=False, lighting=False))
        wmask = ~((rw[..., 0] == 255) & (rw[..., 1] == 0) & (rw[..., 2] == 255))
        # the sword-only run's own frame, and the neighbouring frames (is a miss timing or pose?)
        kw = (phase_w + n) % nframes
        near = {}
        for dk in (-1, 1):
            rn = np.asarray(draw(blade, poses[(kw + dk) % nframes], cam, floor=False, background=(255, 0, 255),
                                 dither=False, lighting=False))
            near[dk] = _within_1px(~((rn[..., 0] == 255) & (rn[..., 1] == 0) & (rn[..., 2] == 255)), sil_w[n])
        row = {"update": n, "frame": k, "iou": round(_iou(mask, sil[n]), 3),
               "sword_iou": round(_iou(wmask, sil_w[n]), 3) if sil_w[n].sum() > 20 else None,
               "sword_on_game": round(_within_1px(wmask, sil_w[n]), 3) if sil_w[n].sum() > 20 else None,
               "game_on_sword": round(_within_1px(sil_w[n], wmask), 3) if sil_w[n].sum() > 20 else None,
               "sword_on_game_next_frames": {dk: round(v, 3) for dk, v in near.items()}
               if sil_w[n].sum() > 20 else None,
               "mean_rgb_emulator": [round(float(x)) for x in a[u][sil[n]].mean(0)] if sil[n].any() else None,
               "mean_rgb_render": [round(float(x)) for x in r[mask].mean(0)] if mask.any() else None}
        rows.append(row)
        if n % max(1, nframes // 9) or len(pics) >= 9:
            continue
        comp = np.asarray(Image.fromarray(b[u])).copy()        # the render over the clean plate
        comp[mask] = r[mask]
        crop = (max(0, box[0] - 8), max(0, box[1] - 8), min(320, box[2] + 8), min(menu, box[3] + 8))
        pics.append(sheets.beside(sheets.label(sheets.scaled(Image.fromarray(a[u]).crop(crop), 2),
                                               f"emulator, update {n}"),
                                  sheets.label(sheets.scaled(Image.fromarray(comp).crop(crop), 2),
                                               f"render, frame {k} (IoU {row['iou']:.2f}, sword "
                                               f"{row['sword_iou'] if row['sword_iou'] is not None else '-'})")))
    if out is None:
        from ..tasks import channel
        out = config.OUT / channel() / "preview" / ("match" if slot == 0 else f"match-slot{slot}")
    out.mkdir(parents=True, exist_ok=True)
    sheets.grid(pics, 3, pad=6).save(out / "match.png")
    sw = [r["sword_iou"] for r in rows if r["sword_iou"] is not None]
    sw1 = [r["sword_on_game"] for r in rows if r["sword_on_game"] is not None]
    sw2 = [r["game_on_sword"] for r in rows if r["game_on_sword"] is not None]
    rep = {"slot": slot, "frames": nframes, "vsyncs_per_update": step, "loop_vsyncs": period,
           "loop_residual": round(resid, 2), "fps": round(60 / (period / nframes), 2), "phase": phase,
           "phase_sword_run": phase_w,
           "camera": np.round(cam.p, 6).tolist(), "packets": packets, "box": box, "rows": rows,
           "mean_iou": round(float(np.mean([r["iou"] for r in rows])), 3),
           "mean_sword_iou": round(float(np.mean(sw)), 3) if sw else None,
           "sword_on_game": round(float(np.mean(sw1)), 3) if sw1 else None,
           "game_on_sword": round(float(np.mean(sw2)), 3) if sw2 else None, "seconds": round(time.time() - t0, 1)}
    (out / "match.json").write_text(json.dumps(rep, indent=1))
    for p_ in (swap, sword, plate):
        for q in (p_, p_.with_suffix(".cue")):
            q.unlink(missing_ok=True)
    log(f"mean IoU {rep['mean_iou']:.2f}; the sword alone: IoU {rep['mean_sword_iou']}, rendered sword "
        f"within a pixel of the game's {rep['sword_on_game']}, the game's within a pixel of ours "
        f"{rep['game_on_sword']}; over {len(rows)} updates; "
        f"{out}/match.png ({rep['seconds']} s)")
    return rep


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m fs7.preview.match", description=__doc__.split("\n\n")[0])
    p.add_argument("--slot", type=int, default=0)
    p.add_argument("--out")
    a = p.parse_args(argv)
    run(a.slot, Path(a.out) if a.out else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
