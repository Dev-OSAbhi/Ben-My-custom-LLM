// Shared TypeScript definitions for LLM Studio frontend

export interface Model {
  model_id: string;
  display_name: string;
  description: string;
  architecture: string;
  parameter_count: number;
  checkpoint_path: string;
  tokenizer_path: string;
  context_length: number;
  dtype: string;
  training_stage: string;
  base_model_id: string | null;
  version: string;
  is_active: boolean;
  loaded: boolean;
  device: string;
  dtype_runtime: string;
}

export interface ModelListResponse {
  models: Model[];
  total: number;
}

export interface GenerationParams {
  max_new_tokens: number;
  temperature: number;
  top_k: number;
  top_p: number;
  repetition_penalty: number;
  stop_sequences?: string[];
}

export const DEFAULT_GENERATION_PARAMS: GenerationParams = {
  max_new_tokens: 256,
  temperature: 0.7,
  top_k: 50,
  top_p: 0.9,
  repetition_penalty: 1.0,
};

export interface ChatRequest {
  model: string;
  conversation_id?: string;
  message: string;
  generation?: GenerationParams;
  stream: boolean;
}

export interface ChatResponse {
  generation_id: string;
  conversation_id: string;
  message: string;
  model: string;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  generation_time_ms: number;
}

export interface ChatStreamChunk {
  text?: string;
  generation_id: string;
  conversation_id?: string;
  is_final?: boolean;
  finish_reason?: string;
  prompt_tokens?: number;
  completion_tokens?: number;
  error?: string;
}

export interface Conversation {
  id: string;
  title: string | null;
  model_key: string;
  model_id: string | null;
  created_at: string;
  updated_at: string;
  message_count: number;
  messages?: Message[];
}

export interface Message {
  id: string;
  conversation_id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  status: 'complete' | 'streaming' | 'cancelled' | 'failed';
  model_key: string | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  generation_time_ms: number | null;
  error_message: string | null;
  metadata: Record<string, unknown> | null;
  created_at: string;
}

export interface ConversationListResponse {
  conversations: Conversation[];
  total: number;
  limit: number;
  offset: number;
}

export interface HealthResponse {
  status: string;
  timestamp: number;
  version: string;
  checks: Record<string, unknown>;
}

export interface MetricsResponse {
  timestamp: number;
  system: {
    cpu_percent: number;
    memory: {
      total_gb: number;
      available_gb: number;
      used_percent: number;
    };
    disk: {
      total_gb: number;
      free_gb: number;
      used_percent: number;
    };
  };
  gpu: Record<string, unknown>;
  models: {
    loaded: string[];
    max_loaded: number;
  };
  requests: {
    total: number;
    success: number;
    failed: number;
    active: number;
    total_tokens: number;
    total_generation_time_ms: number;
    success_rate: number;
    avg_generation_time_ms: number;
  };
}

export interface CreateConversationRequest {
  title?: string;
  model_key: string;
}

export interface UpdateConversationRequest {
  title?: string;
}

export interface AuthUser {
  id: string;
  email?: string;
  name?: string;
  picture?: string;
}

export interface AuthMeResponse {
  authenticated: boolean;
  auth_enabled: boolean;
  user?: {
    sub?: string;
    email?: string;
    name?: string;
    picture?: string;
  };
}
