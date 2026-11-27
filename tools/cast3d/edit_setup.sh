#!/bin/bash
# inside fs7-3d: a second venv for image editing (Qwen-Image-Edit-2509, 4-bit)
set -e
[ -d /w/venv-edit ] || python3 -m venv /w/venv-edit
. /w/venv-edit/bin/activate
pip install -q --upgrade pip wheel
pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -q "diffusers>=0.36" "transformers>=4.57" accelerate bitsandbytes sentencepiece safetensors pillow huggingface_hub
python -c "import diffusers, transformers; print(diffusers.__version__, transformers.__version__); from diffusers import QwenImageEditPlusPipeline"
huggingface-cli download Qwen/Qwen-Image-Edit-2509 > /dev/null 2>&1 || hf download Qwen/Qwen-Image-Edit-2509 > /dev/null
echo EDIT-SETUP-DONE
