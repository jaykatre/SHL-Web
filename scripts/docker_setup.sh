#!/bin/sh
# Image build steps for ./Dockerfile. Run from the project root inside the image.
set -eu

# Dependencies: the same requirements.txt as Streamlit Cloud and Render. No PyTorch:
# models run on ONNX Runtime. uv instead of pip: much faster, and pip's resolver once
# backtracked for minutes on this project's ML dependencies before giving up.
pip install uv
uv pip install --system -r requirements.txt

# Bake models and the index into the image, so a cold start only reads from disk.
mkdir -p artifacts
cp eval/llm_cache.json artifacts/llm_cache.json
python scripts/build_index.py
python -c "
from shl_rec.api import build_recommender
from shl_rec.config import get_settings
print('reranker ready:', build_recommender(get_settings()).reranker.name)
"
