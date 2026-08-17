#!/bin/bash
# gpt2-moe M1: 环境搭建（venv 继承系统 torch，只装纯 Python 包）
set -x
VENV=/root/shared-nvme/venv-moe
INDEX=https://pypi.tuna.tsinghua.edu.cn/simple

python3 -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"

python -m pip install -q --disable-pip-version-check -i "$INDEX" --upgrade pip

# 核心包分开装，避免单包失败导致整体失败
python -m pip install -q --disable-pip-version-check -i "$INDEX" \
    transformers tiktoken datasets accelerate einops

echo "===== core versions ====="
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "import transformers; print('transformers', transformers.__version__)"
python -c "import tiktoken, datasets, accelerate, einops; print('tiktoken', tiktoken.__version__); print('datasets', datasets.__version__); print('accelerate', accelerate.__version__); print('einops', einops.__version__)"

# lm-eval-harness 单独装（M4 用）；清华源没有就试默认源
echo "===== lm-eval install (best effort) ====="
python -m pip install -q --disable-pip-version-check -i "$INDEX" lm-eval-harness \
  || python -m pip install -q --disable-pip-version-check lm-eval-harness \
  || echo "lm-eval-harness install failed (will handle later)"

python -c "import lm_eval; print('lm_eval', lm_eval.__version__)" 2>&1 || echo "lm_eval not importable yet"

echo "===== done ====="
