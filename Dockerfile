# SHL Assessment Recommender: Streamlit UI on port 7860 (Hugging Face Spaces convention).
#
# Models are downloaded and the index is built at *build* time, so a cold start
# only loads files from disk instead of downloading ~200 MB on the first request.

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false

# Hugging Face Spaces runs containers as uid 1000.
RUN useradd -m -u 1000 user
WORKDIR /app

# Dependencies first, so code changes don't invalidate this (slow) layer.
# Same requirements.txt as Streamlit Cloud (CPU-only PyTorch via the extra index).
# uv, not pip: pip's resolver backtracked for minutes through old transformers and
# tokenizers releases and then gave up. unsafe-best-match lets uv pick each package's
# best version across PyPI and the PyTorch index (both trusted here); otherwise stale
# copies on the PyTorch index (e.g. requests 2.28) make the requirements unsatisfiable.
# SHL_PROJECT_ROOT: the package is installed into site-packages, and data/ lives in /app.
ENV SHL_PROJECT_ROOT=/app
COPY pyproject.toml README.md requirements.txt ./
COPY src ./src
RUN pip install uv \
 && uv pip install --system --index-strategy unsafe-best-match -r requirements.txt

COPY data ./data
COPY scripts ./scripts
COPY ui ./ui
COPY eval/llm_cache.json ./artifacts/llm_cache.json

# Bake models and the index into the image (see the note at the top).
RUN python scripts/build_index.py \
 && python -c "from shl_rec.config import get_settings as g; from shl_rec.rerank import load_reranker as l; s=g(); r=l(s.reranker_model, s.reranker_backend, s.reranker_onnx_file); print('reranker ready:', r.name)" \
 && chown -R user:user /app

USER user
EXPOSE 7860
HEALTHCHECK --interval=60s --timeout=10s --start-period=120s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/_stcore/health')"
CMD ["streamlit", "run", "ui/streamlit_app.py", \
     "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
