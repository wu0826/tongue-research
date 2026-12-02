#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if ! git lfs version >/dev/null 2>&1; then
    echo 'Git LFS is required to retrieve the four selected checkpoints.' >&2
    exit 1
fi
git lfs install --local --skip-repo
git lfs pull --include='checkpoints/*.pt' --exclude=''

if [[ ! -x .venv-codex/bin/python ]]; then
    if command -v python3.11 >/dev/null && python3.11 -m venv .venv-codex; then
        :
    elif command -v uv >/dev/null; then
        uv venv --allow-existing --python 3.11 --seed .venv-codex
    else
        echo 'Install Python 3.11 with venv support, or install uv to provision Python 3.11.' >&2
        exit 1
    fi
fi

python=.venv-codex/bin/python
"$python" -m pip install --index-url https://download.pytorch.org/whl/cpu \
    torch==2.4.0+cpu torchvision==0.19.0+cpu
"$python" -m pip install --index-url https://pypi.org/simple -r requirements-codex-cloud.txt
"$python" -m pip check

for model in convnext_tiny vit_b_16 resnet50 efficientnet_v2_s; do
    "$python" -B scripts/predict_selected.py --verify-only --device cpu --model "$model"
done
