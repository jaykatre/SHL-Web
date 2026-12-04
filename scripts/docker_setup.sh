#!/bin/sh
# Image build steps, shared by ./Dockerfile and deploy/hf-space/Dockerfile so the two
# images can't drift apart. Run from the project root inside the image.
set -eu

# Dependencies: the same requirements.txt as Streamlit Cloud (CPU-only PyTorch via the
# extra index). uv, not pip: pip's resolver backtracked for minutes through old
# transformers/tokenizers releases and gave up. unsafe-best-match lets uv pick each
# package's best version across PyPI and the PyTorch index (both trusted); otherwise
# stale copies on the PyTorch index (e.g. requests 2.28) make it unsatisfiable.
pip install uv
uv pip install --system --index-strategy unsafe-best-match -r requirements.txt

# Bake models and the index into the image, so a cold start only reads from disk.
mkdir -p artifacts
cp eval/llm_cache.json artifacts/llm_cache.json
python scripts/build_index.py
python -c "
from shl_rec.config import get_settings
from shl_rec.rerank import load_reranker
s = get_settings()
print('reranker ready:', load_reranker(s.reranker_model, s.reranker_backend, s.reranker_onnx_file).name)
"
