"""Image to textured 3D with Hunyuan3D-2 (runs inside the fs7-3d container on the Steam PC).

    python /w/gen.py NAME front.png [--left side.png --back back.png] [--steps 50] [--faces 60000]
-> /w/work/NAME/{shape.glb, textured.glb, input-*.png, info.json}
"""
import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import FaceReducer, FloaterRemover, DegenerateFaceRemover, Hunyuan3DDiTFlowMatchingPipeline
from hy3dgen.texgen import Hunyuan3DPaintPipeline

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("front")
ap.add_argument("--left")
ap.add_argument("--back")
ap.add_argument("--steps", type=int, default=50)
ap.add_argument("--octree", type=int, default=380)
ap.add_argument("--faces", type=int, default=60000)
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--no-texture", action="store_true")
a = ap.parse_args()

out = Path("/w/work") / a.name
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
rembg = BackgroundRemover()


def prep(p, tag):
    im = Image.open(p).convert("RGB")
    s = 1024 / max(im.size)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    im = rembg(im)
    im.save(out / f"input-{tag}.png")
    return im


front = prep(a.front, "front")
views = {"front": front}
if a.left:
    views["left"] = prep(a.left, "left")
if a.back:
    views["back"] = prep(a.back, "back")
gen = torch.manual_seed(a.seed)
if len(views) > 1:
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2mv", subfolder="hunyuan3d-dit-v2-mv")
    mesh = pipe(image=views, num_inference_steps=a.steps, octree_resolution=a.octree, generator=gen,
                output_type="trimesh")[0]
else:
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2")
    mesh = pipe(image=front, num_inference_steps=a.steps, octree_resolution=a.octree, generator=gen,
                output_type="trimesh")[0]
t_shape = time.time() - t0
mesh.export(out / "shape-raw.glb")
# floaters: keep the connected pieces with at least 1% of the faces (pymeshlab's remover can't
# read meshes in this build); reduction is left to Blender
parts = mesh.split(only_watertight=False)
if len(parts) > 1:
    import trimesh
    big = [p for p in parts if len(p.faces) >= 0.01 * len(mesh.faces)]
    mesh = trimesh.util.concatenate(big)
mesh.export(out / "shape.glb")
del pipe
torch.cuda.empty_cache()
info = {"name": a.name, "views": list(views), "steps": a.steps, "octree": a.octree, "faces": int(len(mesh.faces)),
        "seed": a.seed, "shape_s": round(t_shape, 1)}
if not a.no_texture:
    t1 = time.time()
    paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
    mesh = paint(mesh, image=front)
    mesh.export(out / "textured.glb")
    info["texture_s"] = round(time.time() - t1, 1)
info["total_s"] = round(time.time() - t0, 1)
(out / "info.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info))
