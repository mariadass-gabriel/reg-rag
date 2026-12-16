# Cloud Run runs amd64: build with --platform linux/amd64 for deployment.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

FROM base AS deps
RUN python -m venv /opt/venv
RUN /opt/venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY docker/requirements.txt /tmp/requirements.txt
RUN /opt/venv/bin/pip install -r /tmp/requirements.txt

FROM deps AS models
ARG EMBED_MODEL=intfloat/multilingual-e5-base
ARG RERANK_MODEL=BAAI/bge-reranker-v2-m3
# BAKE_MODELS=0 leaves the folder empty: the models are then downloaded at startup.
ARG BAKE_MODELS=1
ENV HF_HOME=/hf
RUN mkdir -p /hf && if [ "$BAKE_MODELS" = "1" ]; then /opt/venv/bin/python -c "\
from huggingface_hub import snapshot_download as s; \
p = ['*.json', '*.safetensors', '*.txt', 'tokenizer*', '*.model']; \
s('${EMBED_MODEL}', allow_patterns=p); s('${RERANK_MODEL}', allow_patterns=p)"; fi

FROM base
ARG BAKE_MODELS=1
RUN useradd --create-home --uid 10001 app
COPY --from=deps /opt/venv /opt/venv
COPY --from=models --chown=app /hf /home/app/hf
ENV PATH=/opt/venv/bin:$PATH \
    HF_HOME=/home/app/hf \
    HF_HUB_OFFLINE=$BAKE_MODELS \
    REGRAG_ROOT=/app \
    PYTHONPATH=/app/src

WORKDIR /app
COPY src ./src
COPY data/processed ./data/processed
COPY data/index ./data/index

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s CMD \
    python -c "import os, urllib.request as u; \
u.urlopen('http://localhost:' + os.environ.get('PORT', '8000') + '/health')"
# Cloud Run injects $PORT; default to 8000 elsewhere.
CMD ["sh", "-c", "exec uvicorn regrag.api.app:default_app --factory --host 0.0.0.0 \
--port ${PORT:-8000}"]
