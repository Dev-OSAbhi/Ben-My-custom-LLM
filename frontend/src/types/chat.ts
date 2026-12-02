export type MessageRole = 'user' | 'assistant' | 'system';

export type MessageStatus = 'complete' | 'streaming' | 'cancelled' | 'failed';

export interface Message {
  id: string;
  conversation_id: string;
  role: MessageRole;
  content: string;
  status: MessageStatus;
  model_key?: string;
  prompt_tokens?: number;
  completion_tokens?: number;
  created_at: string;
}

export interface Conversation {
  id: string;
  title: string;
  model_key: string;
  created_at: string;
  updated_at: string;
  message_count?: number;
  last_message_preview?: string;
}

export interface GenerationConfig {
  max_new_tokens: number;
  temperature: number;
  top_k?: number;
  top_p?: number;
  repetition_penalty?: number;
  stop_tokens?: string[];
}

export interface ChatRequest {
  model: string;
  conversation_id?: string;
  message: string;
  generation: GenerationConfig;
}

export interface ChatResponse {
  generation_id: string;
  conversation_id: string;
  model: string;
}

export interface StreamEvent {
  event: 'token' | 'done' | 'error';
  data: {
    text?: string;
    generation_id?: string;
    finish_reason?: 'stop' | 'length' | 'cancelled' | 'error';
    error?: string;
  };
}

export interface GenerationDefaults {
  max_new_tokens: number;
  temperature: number;
  top_k: number;
  top_p: number;
}