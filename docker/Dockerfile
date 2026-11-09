FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/app/hf \
    REGRAG_ROOT=/app \
    PYTHONPATH=/app/src

RUN useradd --create-home app && mkdir /app && chown app /app
WORKDIR /app

RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

USER app
ARG EMBED_MODEL=intfloat/multilingual-e5-base
ARG RERANK_MODEL=BAAI/bge-reranker-v2-m3
RUN python -c "from huggingface_hub import snapshot_download as s; \
    p = ['*.json', '*.safetensors', '*.txt', 'tokenizer*', '*.model']; \
    s('${EMBED_MODEL}', allow_patterns=p); s('${RERANK_MODEL}', allow_patterns=p)"

COPY --chown=app src ./src
COPY --chown=app data/processed ./data/processed
COPY --chown=app data/index ./data/index

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s CMD \
    python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "regrag.api.app:default_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8000"]
