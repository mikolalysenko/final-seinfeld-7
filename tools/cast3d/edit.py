"""Edit a reference image with Qwen-Image-Edit-2509 inside fs7-3d: the transformer from a GGUF
Q4_K_M file (13 GB, loads without a RAM spike), the text encoder in 8-bit (4-bit breaks it: noise).
    python /w/edit.py "prompt" in.png out.png [in2.png out2.png ...] [--steps 40] [--seed 7] [--scale 3]"""
import argparse
import torch
from PIL import Image
from huggingface_hub import hf_hub_download
from diffusers import (GGUFQuantizationConfig, QwenImageEditPlusPipeline, QwenImageTransformer2DModel)
from transformers import BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

ap = argparse.ArgumentParser()
ap.add_argument("prompt"); ap.add_argument("pairs", nargs="+", help="in.png out.png ...")
ap.add_argument("--scale", type=float, default=1.0, help="upscale small inputs first")
ap.add_argument("--steps", type=int, default=40); ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--negative", default="props, staff, box, envelope, holding objects, blurry, deformed hands, extra fingers")
a = ap.parse_args()
REPO = "Qwen/Qwen-Image-Edit-2509"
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
for src_path, out_path in zip(a.pairs[0::2], a.pairs[1::2]):
    src = Image.open(src_path).convert("RGB")
    if a.scale != 1.0:
        src = src.resize((round(src.width * a.scale), round(src.height * a.scale)), Image.LANCZOS)
    img = pipe(image=[src], prompt=a.prompt, negative_prompt=a.negative, num_inference_steps=a.steps,
               true_cfg_scale=4.0, generator=torch.manual_seed(a.seed)).images[0]
    img.save(out_path)
    print("saved", out_path, img.size, flush=True)
