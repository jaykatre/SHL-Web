# Hugging Face Space: the public API. Builds the same image as the repo's Dockerfile,
# from a git clone of the repo (the Space itself holds only this file and README.md).
# To deploy new code: Space settings -> "Factory rebuild" (a normal restart reuses the clone).

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false \
    SHL_PROJECT_ROOT=/app \
    APP=api

RUN apt-get update && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -u 1000 user

ARG REPO=https://github.com/jaykatre/SHL-Web
ARG REF=main
RUN git clone --depth 1 --branch "$REF" "$REPO" /app
WORKDIR /app
RUN sh scripts/docker_setup.sh && chown -R user:user /app

USER user
EXPOSE 7860
CMD ["sh", "scripts/docker_start.sh"]
