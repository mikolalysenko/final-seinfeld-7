#!/bin/bash
# runs inside the fs7-3d container (Ubuntu 22.04, CUDA 12.8 devel), /w = ~/fs7-3d on the Steam PC
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3-venv python3-dev git libgl1 libglib2.0-0 libsm6 libxrender1 libxext6 ninja-build > /dev/null
[ -d /w/venv ] || python3 -m venv /w/venv
. /w/venv/bin/activate
pip install -q --upgrade pip wheel setuptools
pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
[ -d /w/src/Hunyuan3D-2 ] || git clone -q https://github.com/Tencent/Hunyuan3D-2 /w/src/Hunyuan3D-2
cd /w/src/Hunyuan3D-2
pip install -q -r requirements.txt
pip install -q -e .
export TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=8
(cd hy3dgen/texgen/custom_rasterizer && pip install -q --no-build-isolation .)
(cd hy3dgen/texgen/differentiable_renderer && pip install -q --no-build-isolation .)
python -c "import torch, custom_rasterizer; print('torch', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
echo SETUP-DONE
