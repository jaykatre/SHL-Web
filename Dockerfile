# SHL Assessment Recommender. One image, two modes (port 7860, the Hugging Face convention):
#   docker run -p 7860:7860 shl-rec                # Streamlit UI
#   docker run -p 7860:7860 -e APP=api shl-rec     # FastAPI: /docs, /recommend, /health
# Add -e GEMINI_API_KEY=... for the LLM features. deploy/hf-space/ builds the same image
# from a git clone instead of a local checkout.

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false \
    SHL_PROJECT_ROOT=/app \
    APP=ui

# Hugging Face Spaces runs containers as uid 1000.
RUN useradd -m -u 1000 user
WORKDIR /app

COPY . .
RUN sh scripts/docker_setup.sh && chown -R user:user /app

USER user
EXPOSE 7860
HEALTHCHECK --interval=60s --timeout=10s --start-period=120s CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:7860' + ('/health' if os.environ.get('APP') == 'api' else '/_stcore/health'))"
CMD ["sh", "scripts/docker_start.sh"]
