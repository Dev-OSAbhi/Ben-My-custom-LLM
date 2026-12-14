# CPU Backend Dockerfile for cloud PaaS deployment (e.g., Azure Container Apps)
# Build context: repository root
FROM python:3.11-slim

ARG ARTIFACTS_URL=https://github.com/Dev-OSAbhi/Ben-My-custom-LLM/releases/download/v1.0.0-artifacts/artifacts.tar.gz

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    DEVICE=cpu \
    DTYPE=float32 \
    ARTIFACTS_DIR=/app/artifacts \
    MODEL_REGISTRY_PATH=/app/artifacts/model_registry.json

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt ./backend/requirements.txt
RUN python -m pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r backend/requirements.txt greenlet

COPY models ./models
COPY backend ./backend

RUN curl -fsSL "$ARTIFACTS_URL" | tar -xz -C /app \
    && test -f /app/artifacts/model_registry.json \
    && test -f /app/artifacts/gpt-base/model.pt

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
  CMD curl -fsS http://localhost:8000/api/live || exit 1

CMD ["sh", "-c", "alembic -c backend/alembic.ini upgrade head && uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips='*'"]
