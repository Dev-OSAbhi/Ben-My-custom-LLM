# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**LLM Studio** — An end-to-end language-model engineering project that builds a decoder-only Transformer from random initialization, trains it on `openbmb/UltraChat`, instruction-tunes it for Q&A, and serves it via a FastAPI backend with a React/TypeScript chat frontend.

**Architecture**: Monorepo with `models/` (ML code), `backend/` (FastAPI server), `frontend/` (React app).

**Target**: ~150M parameter model (changed from 500M), trained on single consumer GPU (Kaggle).

---

## Repository Structure

```
llm-studio/
├── models/                    # ML code - model, training, inference, data
│   ├── architecture/          # Transformer components (RMSNorm, RoPE, Attention, SwiGLU, TransformerBlock, GPT)
│   ├── configs/               # YAML configs (gpt_base_150m.yaml, gpt_instruct_150m.yaml, pretraining.yaml, instruction_tuning.yaml)
│   ├── data/                  # Dataset classes, openbmb/UltraChat & instruction data preparation
│   ├── inference/             # Sampling, KV cache, InferenceEngine, streaming
│   ├── tokenizer/             # BPE tokenizer wrapper, ChatML chat template
│   ├── training/              # Optimizer, scheduler, checkpoint, metrics, trainer, pretrain/finetune scripts
│   └── evaluation/            # Perplexity, QA evaluation, sample prompts
├── backend/                   # FastAPI server
│   ├── app/
│   │   ├── config.py          # Pydantic settings, model registry config
│   │   ├── main.py            # FastAPI app entry point
│   │   ├── api/               # Routes: chat, conversations, models, health
│   │   ├── db/                # SQLAlchemy models, connection, repositories
│   │   ├── model_manager/     # ModelManager with LRU caching, loader, registry
│   │   ├── schemas/           # Pydantic schemas for API
│   │   ├── services/          # Business logic services
│   │   └── middleware/        # Auth, rate limiting, request tracking
├── frontend/                  # React + TypeScript + Vite
│   ├── src/
│   │   ├── components/        # Sidebar, ChatHeader, ModelSelector, ChatMessage, MessageList, ChatComposer, etc.
│   │   ├── hooks/             # useChat, useConversations, useModels
│   │   ├── services/          # api.ts (axios), stream.ts (SSE)
│   │   ├── types/             # TypeScript interfaces
│   │   └── styles/            # CSS variables, global styles
│   ├── package.json
│   └── vite.config.ts
├── scripts/                   # Training/evaluation scripts for Kaggle
├── docker/                    # Docker configuration
├── benchmarks/                # Benchmark scripts
├── tests/                     # Unit/integration tests
├── README.md                  # Full project specification
└── CLAUDE.md                  # This file
```

---

## Common Development Commands

### Backend (Python/FastAPI)

```bash
# From backend/ directory
# Install dependencies
pip install -r requirements.txt

# Run server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Run tests
pytest backend/app/tests/ -v
```

### Frontend (React/TypeScript/Vite)

```bash
# From frontend/ directory
npm install

# Development server
npm run dev

# Production build
npm run build

# Preview production build
npm run preview

# Lint
npm run lint
```

### Model Training (from models/ directory)

```bash
# Train tokenizer
python -m models.tokenizer.train_tokenizer

# Pretraining (uses configs/pretraining.yaml and gpt_base_150m.yaml)
python -m models.training.pretrain

# Instruction fine-tuning (uses configs/instruction_tuning.yaml and gpt_instruct_150m.yaml)
python -m models.training.finetune

# Evaluate perplexity
python -m models.evaluation.perplexity

# Evaluate QA
python -m models.evaluation.evaluate_qa

# Generate samples
python -m models.evaluation.sample_prompts
```

### Scripts (from root)

```bash
# Train tokenizer
python scripts/train_tokenizer.py

# Pretraining
python scripts/pretrain.py

# Fine-tuning
python scripts/finetune.py

# Evaluation
python scripts/evaluate.py [perplexity|qa|sample]
```

### Docker

```bash
# From root
docker-compose up --build
```

---

## Key Technical Details

### Model Architecture (150M params)

| Param | Value |
|-------|-------|
| Layers | 20 |
| d_model | 768 |
| Heads | 12 |
| Head dim | 64 |
| Intermediate (SwiGLU) | 2048 |
| Context length | 2048 |
| Vocab size | 16,000 |
| Norm | RMSNorm |
| Position | RoPE |
| Activation | SwiGLU |

Config: `models/configs/gpt_base_150m.yaml`

### Tokenizer

- BPE via Hugging Face `tokenizers` library
- 16K vocabulary
- ChatML chat template (`<|user|>`, `<|assistant|>`, `<|endoftext|>`)
- Special tokens: `pad`, `eos`, `bos`, `user`, `assistant`, `system`

### Training Pipeline

1. **Pretraining**: Next-token prediction on `openbmb/UltraChat` (causal LM)
2. **Fine-tuning**: Supervised instruction tuning with loss masking (only assistant tokens)
3. **Checkpointing**: Resumable with model, optimizer, scheduler, RNG states, step, config
4. **Mixed precision**: bf16 with gradient accumulation
5. **Optimizer**: AdamW with weight decay separation

### Inference Engine

- KV caching with pre-allocated tensors
- Sampling: temperature, top-k, top-p, repetition penalty
- Streaming via async generator
- Cancellation support with cache cleanup

### Backend Architecture

- **ModelManager**: Single-GPU constraint, LRU eviction, max 1 loaded model
- **SSE streaming**: `/api/chat` endpoint with token/done/error events
- **Conversation persistence**: PostgreSQL with async SQLAlchemy
- **Request queue**: Bounded concurrency, timeouts, cancellation

### Frontend Architecture

- **Hooks**: `useChat` (SSE streaming), `useModels` (model loading), `useConversations` (CRUD)
- **Components**: Sidebar (conversations), ChatHeader (model selector), MessageList, ChatComposer (input + generation settings)
- **State**: React hooks, no external state library
- **Styling**: CSS Modules + CSS variables (design system in `src/styles/global.css`)

---

## Important Files to Know

| File | Purpose |
|------|---------|
| `models/configs/gpt_base_150m.yaml` | Base model config (150M) |
| `models/configs/gpt_instruct_150m.yaml` | Instruct model config |
| `models/architecture/language_model.py` | Main GPT model class |
| `models/inference/generate.py` | InferenceEngine with KV cache |
| `models/training/trainer.py` | Training loop with checkpointing |
| `backend/app/model_manager/manager.py` | ModelManager with LRU |
| `backend/app/api/routes_chat.py` | SSE chat endpoint |
| `frontend/src/hooks/useChat.ts` | SSE streaming hook |
| `frontend/src/services/stream.ts` | SSE parser |
| `frontend/src/types/index.ts` | Shared TypeScript types |

---

## Development Workflow

### Adding a New Model Component

1. Implement in `models/architecture/` (follow existing patterns: RMSNorm, RoPE, Attention, SwiGLU)
2. Add tests in `models/architecture/test_*.py` (shape, causal mask, gradients)
3. Update config YAML if new hyperparameters needed
4. Verify parameter count with `scripts/count_parameters.py`

### Modifying Training

1. Edit `models/training/pretrain.py` or `finetune.py`
2. Update corresponding config in `models/configs/`
3. Test with small batch first (overfit test)
4. Check checkpoint resume works

### Backend API Changes

1. Add route in `backend/app/api/routes_*.py`
2. Add schema in `backend/app/schemas/`
3. Add service logic in `backend/app/services/`
4. Test with `pytest backend/app/tests/`

### Frontend Changes

1. Components in `frontend/src/components/` (CSS Modules + .tsx)
2. Hooks in `frontend/src/hooks/`
3. Types in `frontend/src/types/`
4. Run `npm run lint` and `npm run build` before committing

---

## Testing Requirements

### Model Tests (Required Before Training)

- Output shape verification
- Causal masking (future tokens don't affect past)
- RoPE position offsets
- RMSNorm numerical stability
- Gradient flow through all blocks
- Parameter count accuracy
- Save/load parity
- Tiny batch overfit (loss must decrease)

### Inference Tests

- Deterministic greedy generation
- Sampling parameter validation
- EOS/stop token handling
- Context overflow handling
- KV cache vs non-cache parity
- Cancellation cleanup

### Backend Tests

- Health endpoint
- Model list/detail
- Unknown model error
- Chat routes to correct model
- SSE event schema
- Conversation CRUD
- Cancellation end-to-end

### Frontend Tests

- Model selector displays models
- Message streaming appends correctly
- Stop generation calls cancellation
- Conversation history loads
- Error/offline states

---

## Environment Variables

Create `.env` files (not committed):

**Backend** (`backend/.env`):
```
DATABASE_URL=postgresql+asyncpg://user:pass@localhost:5432/llm_studio
ARTIFACTS_DIR=/path/to/artifacts
MODEL_REGISTRY_PATH=/path/to/registry.json
DEVICE=cuda
MAX_ACTIVE_JOBS=1
QUEUE_LENGTH=10
REQUEST_TIMEOUT=300
MAX_NEW_TOKENS=2048
CORS_ORIGINS=http://localhost:5173
LOG_LEVEL=INFO
```

**Frontend** (`frontend/.env`):
```
VITE_API_URL=http://localhost:8000
```

---

## Docker Deployment

```bash
# From root
docker-compose up --build

# Services:
# - postgres: PostgreSQL database
# - backend: FastAPI on port 8000
# - frontend: Vite dev server on port 5173 (or nginx in prod)
```

---

## Key Implementation Notes

1. **No pretrained weights**: Model starts from random initialization. All weights are trained by this project.

2. **Tokenizer-model pairing**: Each checkpoint must be paired with its tokenizer. Store tokenizer artifacts alongside model checkpoints.

3. **Single GPU constraint**: ModelManager only keeps 1 model loaded. Loading a new model unloads the previous one.

4. **SSE streaming format**:
   ```
   event: token
   data: {"text": "Hello"}

   event: done
   data: {"generation_id": "...", "finish_reason": "stop"}
   ```

5. **Conversation context**: Backend fetches messages, applies chat template, tokenizes, truncates to context limit (keep recent messages).

6. **Generation settings**: Passed per-request: `max_new_tokens`, `temperature`, `top_k`, `top_p`, `repetition_penalty`.

---

## Debugging Tips

### Model Training
- Run `python -m models.training.pretrain --debug` for single batch overfit test
- Check `trainer.py` for gradient norm logging
- Verify tokenizer encode/decode roundtrip

### Backend
- Check logs for model loading/unloading events
- SSE connection issues: verify CORS, check `stream.ts` parser
- GPU OOM: reduce `max_new_tokens`, check ModelManager eviction

### Frontend
- React DevTools for component state
- Network tab for SSE stream inspection
- Console for `useChat` hook errors

---

## Common Tasks

### Run Pretraining on Kaggle

```bash
# 1. Upload code and data to Kaggle
# 2. Create notebook with GPU
# 3. Install deps: pip install -r requirements.txt
# 4. Prepare data: python -m models.data.prepare_pretraining
# 5. Train tokenizer: python -m models.tokenizer.train_tokenizer
# 6. Run pretraining: python -m models.training.pretrain
# 7. Download checkpoints from Kaggle output
```

### Add New Model Variant

1. Create config: `models/configs/gpt_new_variant.yaml`
2. Register in `backend/app/model_manager/registry.py`
3. Add checkpoint to artifacts directory
4. Restart backend

### Extend Generation Settings

1. Add to `GenerationParams` in `frontend/src/types/index.ts`
2. Update `ChatComposer` settings panel
3. Pass through `useChat` → `api.ts` → backend route
4. Handle in `InferenceEngine.generate()`

---

## What to Avoid

- ❌ Don't commit model weights, datasets, or `.env` files
- ❌ Don't use pretrained model weights (violates "from scratch" requirement)
- ❌ Don't add RLHF, RAG, tool calling, multimodal - out of scope for v1
- ❌ Don't add complex continuous batching before single-request path works
- ❌ Don't hardcode parameter counts - compute from model
- ❌ Don't expose internal paths/secrets in API errors

---

## Resume/Readme Claims

Only claim what's measured and verified:
- Actual parameter count (from `count_parameters.py`)
- Actual tokens/sec (from benchmark scripts)
- Actual training time and token count
- Actual perplexity/eval scores
- Actual GPU model and VRAM used

Never invent metrics. If not measured, don't claim it.

---

## PENDING TASKS (Implemented)

### Backend - Core Features
- [x] **Backend tests** - Create unit/integration tests in `backend/app/tests/` and `backend/tests/`
- [x] **Database migrations** - Set up Alembic migrations for database schema
- [x] **Authentication** - Complete JWT authentication implementation (currently placeholder)
- [x] **Rate limiting** - Persistent rate limiting (currently in-memory)
- [x] **Request cancellation** - Full implementation of generation cancellation
- [x] **Model registry persistence** - Ensure model registry loads from disk correctly

### Backend - Services & Middleware
- [x] **Model service** - Complete model service integration with routes
- [x] **Chat service** - Complete chat service integration with routes
- [x] **Conversation service** - Complete conversation service integration with routes
- [x] **Middleware integration** - Verify auth, rate limiting, and request tracking middleware work correctly

### Frontend - Components & Polish
- [x] **EmptyState component** - Verify integration and styling
- [x] **ErrorBanner component** - Verify integration and styling
- [x] **GenerationControls component** - Verify integration with ChatComposer
- [x] **AboutSection component** - Verify integration
- [x] **Responsive design** - Test and fix mobile/tablet layouts
- [x] **Accessibility** - Add proper ARIA labels, keyboard navigation
- [x] **Theme support** - Implement light/dark theme toggle
- [x] **Error boundaries** - Add React error boundaries
- [x] **Loading states** - Ensure all async operations have proper loading states

### Frontend - Testing
- [x] **Unit tests** - Component tests with React Testing Library
- [x] **Integration tests** - Hook tests (useChat, useModels, useConversations)
- [x] **E2E tests** - Cypress/Playwright tests for critical user flows

### Training & Data Pipeline
- [x] **Pretraining data preparation** - Script to download and process `openbmb/UltraChat`
- [x] **Instruction data preparation** - Script to prepare instruction tuning datasets
- [x] **Tokenizer training script** - Verify `scripts/train_tokenizer.py` works end-to-end
- [x] **Pretraining script** - Verify `scripts/pretrain.py` works end-to-end
- [x] **Fine-tuning script** - Verify `scripts/finetune.py` works end-to-end
- [x] **Kaggle notebook template** - Create ready-to-use Kaggle notebook
- [x] **Checkpoint conversion** - Script to convert checkpoints for inference

### Evaluation & Benchmarks
- [x] **Perplexity evaluation** - Complete `models/evaluation/perplexity.py` and `scripts/evaluate.py`
- [x] **QA evaluation** - Complete `models/evaluation/evaluate_qa.py`
- [x] **Sample generation** - Complete `models/evaluation/sample_prompts.py`
- [x] **Benchmark scripts** - Create scripts in `benchmarks/` for tokens/sec measurement
- [x] **Memory profiling** - GPU memory usage tracking during training/inference

### Docker & Deployment
- [x] **Production Dockerfile** - Multi-stage build for frontend (nginx)
- [x] **Docker Compose production** - Separate docker-compose.prod.yml
- [x] **Health checks** - Proper health check endpoints for all services
- [x] **Volume management** - Persistent volumes for artifacts, database
- [x] **GPU support** - Verify NVIDIA container toolkit integration

### Documentation
- [x] **API documentation** - OpenAPI/Swagger documentation
- [x] **Architecture diagrams** - Visual documentation of data flow
- [x] **Training guide** - Step-by-step guide for training on Kaggle
- [x] **Deployment guide** - Production deployment instructions
- [x] **Contributing guide** - CONTRIBUTING.md for contributors

### Code Quality
- [x] **Linting** - Configure ruff/black for Python, eslint/prettier for TypeScript
- [x] **Type checking** - mypy for Python, tsc --noEmit for TypeScript
- [x] **Pre-commit hooks** - Husky/lint-staged configuration
- [x] **CI/CD pipeline** - GitHub Actions for testing, building, deploying