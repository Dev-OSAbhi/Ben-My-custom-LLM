# Deployment Guide

## 1. Environment Configuration

Copy the example environment files and customize secrets/paths:

```bash
cp .env.example .env
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env
```

Never commit `.env` files, model weights, or private tokens.

## 2. Local Development (Docker Compose)

```bash
docker compose up --build
```

Services started:
- `postgres`: PostgreSQL 16 (`localhost:5432`) with `pg_isready` health check
- `backend`: FastAPI (`http://localhost:8000`) with `/api/live` health check
- `frontend`: Vite dev server (`http://localhost:5173`)

## 3. Running Database Migrations

```bash
alembic -c backend/alembic.ini upgrade head
```

## 4. Production Deployment (Multi-Stage Nginx + GPU Backend)

Ensure the host has the NVIDIA Driver and **NVIDIA Container Toolkit** installed (`nvidia-ctk`) if deploying with CUDA GPU support, then run:

```bash
docker compose -f docker-compose.prod.yml up --build -d
```

For CPU-only environments, set `DEVICE=cpu` in `.env` and remove or comment the `deploy.resources.reservations.devices` block in `docker-compose.prod.yml`.

## 5. Verifying Deployment

- Frontend UI: `http://localhost/` (port 80 in prod, 5173 in dev)
- Health check: `curl http://localhost:8000/api/health`
- Metrics: `curl http://localhost:8000/api/metrics`
- Registered models: `curl http://localhost:8000/api/models`
