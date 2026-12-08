# LLM Studio System Architecture

## 1. End-to-End Platform Overview

```mermaid
flowchart TD
    User[Browser / React + TypeScript] -->|HTTP + SSE| Proxy[Vite Dev / Nginx Prod]
    Proxy -->|/api/*| API[FastAPI Backend]
    API --> MW[RequestTracking -> RateLimit -> JWT Auth]
    MW --> Services[ModelService / ChatService / ConversationService]
    Services --> DB[(PostgreSQL / SQLite)]
    Services --> MM[ModelManager: Single-GPU LRU]
    MM --> Reg[(model_registry.json)]
    MM --> Engine[InferenceEngine + KV Cache]
    Engine --> Model[Decoder-Only GPT Transformer]
```

## 2. Decoder-Only Transformer Forward Pass (~150M Config)

- **Layers**: 20 pre-norm Transformer blocks
- **Hidden size (`d_model`)**: 768
- **Attention heads**: 12 (`head_dim = 64`) with RoPE & causal masking
- **MLP**: SwiGLU (`intermediate_size = 2048`)
- **Normalization**: RMSNorm
- **Embeddings**: 16,000 BPE vocabulary, weight-tied with LM head (`153,877,248` exact parameters)

```mermaid
flowchart LR
    IDs[Input IDs: B x T] --> Emb[TokenEmbedding]
    Emb --> B1[Block 1..20: x + Attn(RMSNorm(x)), x + SwiGLU(RMSNorm(x))]
    B1 --> Norm[Final RMSNorm]
    Norm --> Head[Tied LM Head]
    Head --> Logits[Logits: B x T x 16000]
```

## 3. Chat Request & Cancellation Flow

```mermaid
sequenceDiagram
    participant UI as React UI
    participant API as FastAPI ChatService
    participant DB as PostgreSQL
    participant MM as ModelManager
    participant Inf as InferenceEngine

    UI->>API: POST /api/chat/stream
    API->>DB: Save user message & create streaming assistant row
    API->>MM: use_model(model_id) [pin in-flight]
    loop Autoregressive Decode
        API->>Inf: astream_generate(prompt, cancel_event)
        Inf-->>API: delta text token
        API-->>UI: event: token
    end
    alt Normal Completion
        API->>DB: Update assistant status=complete + token counts
        API-->>UI: event: done (finish_reason=stop)
    else Client Cancel
        UI->>API: POST /api/chat/cancel/{generation_id}
        API->>Inf: cancel_event.set()
        API->>DB: Persist partial text (status=cancelled)
        API-->>UI: event: done (finish_reason=cancelled)
    end
```
