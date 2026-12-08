# LLM Studio API Reference

Interactive OpenAPI/Swagger documentation is served automatically by FastAPI when the backend is running:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`
- **OpenAPI JSON**: `http://localhost:8000/openapi.json`

## Authentication & Rate Limiting

- **JWT Auth (optional)**: Set `ENABLE_AUTH=true` and `JWT_SECRET=<secret>` to require `Authorization: Bearer <token>` on all `/api/*` endpoints except `/api/health`, `/api/ready`, `/api/live`, and `/api/auth/token`.
- **Rate Limiting**: Sliding-window rate limiter backed by the `rate_limits` database table (with in-memory fallback). Returns `X-RateLimit-Limit` and `X-RateLimit-Remaining` headers and HTTP `429` with `Retry-After` when exceeded.
- **Request Tracking**: Every response includes `X-Request-ID` and `X-Response-Time`.

## Endpoints

### Health & Observability

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Checks database connectivity, artifacts directory, GPU availability, and loaded models |
| `GET` | `/api/ready` | Returns `ready: true` when DB is reachable and at least one active model is registered |
| `GET` | `/api/live` | Process liveness probe |
| `GET` | `/api/metrics` | System CPU/RAM/disk, CUDA memory, loaded models, and request counters |

### Authentication

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/auth/token` | Exchange `{"username", "password"}` for a signed HS256 JWT |
| `GET` | `/api/auth/me` | Inspect current JWT claims |

### Models

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/models` | List registered checkpoints (`?active_only=true`) |
| `GET` | `/api/models/{model_id}` | Detailed metadata + runtime loaded/device/parameter count |
| `POST` | `/api/models/{model_id}/load` | Preload checkpoint onto configured device (LRU evicts idle models if at capacity) |
| `POST` | `/api/models/{model_id}/unload` | Unload an idle model from memory |
| `GET` | `/api/models/{model_id}/status` | Check whether `model_id` is currently loaded |

### Chat & Cancellation

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/chat` | Non-streaming generation returning `ChatResponse` |
| `POST` | `/api/chat/stream` | SSE streaming generation (`event: token`, `event: done`, `event: error`) |
| `POST` | `/api/chat/cancel/{generation_id}` | Cancel an active generation |
| `POST` | `/api/generations/{generation_id}/cancel` | REST alias to cancel an active generation |

#### SSE Stream Contract

```text
event: token
data: {"text": "Binary", "generation_id": "...", "conversation_id": "..."}

event: done
data: {"generation_id": "...", "conversation_id": "...", "finish_reason": "stop", "prompt_tokens": 18, "completion_tokens": 24, "is_final": true}
```

### Conversations

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/conversations` | Create conversation (`{"title", "model_key"}`) |
| `GET` | `/api/conversations` | Paginated conversation list with `message_count` |
| `GET` | `/api/conversations/{id}` | Conversation detail (`?include_messages=true`) |
| `PATCH` | `/api/conversations/{id}` | Rename conversation |
| `DELETE` | `/api/conversations/{id}` | Delete conversation and cascade delete messages |
| `GET` | `/api/conversations/{id}/messages` | Paginated message list |
