"""Several Qwen-Image-Edit-2509 edits with one model load (edit.py loads it per call: ~3 min).
    python /w/edit_batch.py jobs.json
jobs.json: [{"prompt": "...", "in": "a.png", "out": "b.png", "seed": 7, "scale": 1.0, "steps": 40,
             "negative": "..."}, ...]; paths relative to the jobs file."""
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from huggingface_hub import hf_hub_download
from diffusers import GGUFQuantizationConfig, QwenImageEditPlusPipeline, QwenImageTransformer2DModel
from transformers import BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

jobs_path = Path(sys.argv[1])
jobs = json.loads(jobs_path.read_text())
REPO = "Qwen/Qwen-Image-Edit-2509"
NEG = "props, staff, box, envelope, holding objects, blurry, deformed hands, extra fingers"
gguf = hf_hub_download("QuantStack/Qwen-Image-Edit-2509-GGUF", "Qwen-Image-Edit-2509-Q4_K_M.gguf")
transformer = QwenImageTransformer2DModel.from_single_file(
    gguf, quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16), torch_dtype=torch.bfloat16,
    config=REPO, subfolder="transformer")
text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    REPO, subfolder="text_encoder", quantization_config=BitsAndBytesConfig(load_in_8bit=True), torch_dtype=torch.bfloat16,
    device_map="cuda")
pipe = QwenImageEditPlusPipeline.from_pretrained(REPO, transformer=transformer, text_encoder=text_encoder,
                                                 torch_dtype=torch.bfloat16)
pipe.to("cuda")
for j in jobs:
    out = jobs_path.parent / j["out"]
    if out.exists() and not j.get("force"):
        print("have", out, flush=True)
        continue
    src = Image.open(jobs_path.parent / j["in"]).convert("RGB")
    s = float(j.get("scale", 1.0))
    if s != 1.0:
        src = src.resize((round(src.width * s), round(src.height * s)), Image.LANCZOS)
    img = pipe(image=[src], prompt=j["prompt"], negative_prompt=j.get("negative", NEG),
               num_inference_steps=int(j.get("steps", 40)), true_cfg_scale=4.0,
               generator=torch.manual_seed(int(j.get("seed", 7)))).images[0]
    img.save(out)
    print("saved", out, img.size, flush=True)
