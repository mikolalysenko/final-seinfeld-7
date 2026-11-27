"""SAM 2 video masks for a clean plate (docs/FMV.md "Clean plates"; fs7.cine.clean runs this).

Runs in the clean env on the NAS ($FS7_NAS/cache/fs7-clean/env: torch, SAM 2), not in fs7's:

    env/bin/python tools/cine/sam_masks.py job.json

job.json: {"frames": dir of 00000.jpg..., "first": movie frame of 00000.jpg, "out": dir,
           "prompts": [{"frame": f, "box": [x0, y0, x1, y1]} | {"frame": f, "points": [[x, y], ...],
                        "labels": [1, 0, ...]}, ... each with an optional "id" (one per figure) and
                        "span": [first, last] (the movie frames the figure is in the picture)],
           "each": true (also out/each/<id>/NNNN.png, one mask per figure),
           "seeds": [{"id": i, "frame": f, "mask": png}, ...] (masks given on frames, as SAM 2's
                    mask prompts: fs7 re-tracks a window after a fix with the cached masks at its ends),
           "model": "small" | "base" | "tiny", "weights": dir with sam2.1_hiera_<model>.pt,
           "device": "mps" | "cpu" (default: mps when there is one; fs7 retries on the CPU when
           Metal fails, as it does on some multi-figure runs)}

Writes out/NNNN.png (movie frame numbers): 255 where any prompted figure is, propagated from
the prompted frames forward and back through every frame. SAM 2 only draws the mask: no
picture is made here.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODELS = {"tiny": ("sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"),
          "small": ("sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
          "base": ("sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt")}


def main(job_path: str) -> None:
    from sam2.build_sam import build_sam2_video_predictor
    job = json.loads(Path(job_path).read_text())
    cfg, ckpt = MODELS[job.get("model", "small")]
    device = job.get("device") or ("mps" if torch.backends.mps.is_available() else "cpu")
    predictor = build_sam2_video_predictor(f"configs/sam2.1/{cfg}", str(Path(job["weights"]) / ckpt), device=device)
    # SAM 2 stores its memories as bfloat16 and relies on CUDA's autocast to mix them with float32;
    # off CUDA the memory attention then fails ("mat1 and mat2 must have the same dtype"), so the
    # memories are turned back to float32 on the way in
    attend = predictor.memory_attention.forward

    def attend32(curr, memory, curr_pos=None, memory_pos=None, num_obj_ptr_tokens=0):
        f32 = lambda t: t.float() if torch.is_tensor(t) else [x.float() for x in t] if isinstance(t, list) else t
        return attend(f32(curr), f32(memory), f32(curr_pos), f32(memory_pos), num_obj_ptr_tokens)
    predictor.memory_attention.forward = attend32
    first = int(job["first"])
    n = len(list(Path(job["frames"]).glob("*.jpg")))
    out = Path(job["out"])
    union = {}
    with torch.inference_mode():
        state = predictor.init_state(video_path=job["frames"])
        for sd in job.get("seeds") or []:          # cached masks holding the tracking at a re-tracked window's ends
            m = np.asarray(Image.open(sd["mask"])) > 127
            predictor.add_new_mask(inference_state=state, frame_idx=int(sd["frame"]) - first, obj_id=int(sd["id"]), mask=m)
        for i, p in enumerate(job["prompts"]):
            idx = int(p["frame"]) - first
            if not 0 <= idx < n:
                raise SystemExit(f"prompt frame {p['frame']} outside f{first}-{first + n - 1}")
            kw = {}
            if p.get("box"):
                kw["box"] = np.array(p["box"], np.float32)
            if p.get("points"):
                kw["points"] = np.array(p["points"], np.float32)
                kw["labels"] = np.array(p.get("labels") or [1] * len(p["points"]), np.int32)
            predictor.add_new_points_or_box(inference_state=state, frame_idx=idx, obj_id=int(p.get("id", i + 1)), **kw)
        spans = {int(k): (int(v[0]) - first, int(v[1]) - first) for k, v in (job.get("spans") or {}).items()}
        # "span": [a, b] on any of a figure's prompts: it is only there then
        for i, p in enumerate(job["prompts"]):
            if p.get("span"):
                spans[int(p.get("id", i + 1))] = (int(p["span"][0]) - first, int(p["span"][1]) - first)
        for reverse in (False, True):
            for idx, ids, logits in predictor.propagate_in_video(state, reverse=reverse):
                for oid, lg in zip(ids, logits):
                    a, b = spans.get(int(oid), (0, n - 1))
                    if not a <= idx <= b:
                        continue
                    m = (lg > 0.0)[0].cpu().numpy()
                    union[idx] = union.get(idx, np.zeros_like(m)) | m
                    if job.get("each"):              # one mask per figure too, to see which one went astray
                        d = out / "each" / str(int(oid))
                        d.mkdir(parents=True, exist_ok=True)
                        Image.fromarray((m * 255).astype(np.uint8)).save(d / f"{first + idx:04d}.png")
    for idx in range(n):
        m = union.get(idx)
        img = np.zeros((224, 320), np.uint8) if m is None else (m * 255).astype(np.uint8)
        Image.fromarray(img).save(out / f"{first + idx:04d}.png")
    print(f"{n} frames, {len(job['prompts'])} prompts, device {device}")


if __name__ == "__main__":
    main(sys.argv[1])
