# ---------- GraphRAG backend (FastAPI) ----------
FROM python:3.13-slim

# uv: fast Python package manager (same tool used for local development)
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    FASTEMBED_CACHE_PATH=/models

# Run as a normal (non-root) user. All data lives in PostgreSQL, not in this container.
RUN useradd -m app \
    && mkdir -p /app /models /opt/venv && chown -R app:app /app /models /opt/venv

WORKDIR /app
USER app

# 1) dependencies first (cached unless pyproject/uv.lock change)
COPY --chown=app:app pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) download the embedding model at build time, so the first upload isn't slow
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

# 3) application code
COPY --chown=app:app app ./app
COPY --chown=app:app sample_docs ./sample_docs

# Hosts such as Render tell the app which port to use through $PORT; locally it is 8000.
ENV PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=5 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/api/health')" || exit 1

# One worker on purpose: the knowledge graph and the ingestion queue live in this process.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
