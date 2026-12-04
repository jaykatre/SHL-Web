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
# CPU-only PyTorch: the CUDA build is ~2 GB larger and there is no GPU here.
# Editable install (-e): config.PROJECT_ROOT is derived from the package's file
# location, so the code must stay at /app/src rather than move into site-packages.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -e ".[ui]"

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
