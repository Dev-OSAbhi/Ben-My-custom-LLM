import type { Model, ModelListResponse } from '../types/model';
import type { Conversation, Message, ChatRequest, GenerationConfig, GenerationDefaults } from '../types/chat';

const API_BASE = '/api';

async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...options?.headers,
    },
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'Unknown error' }));
    throw new Error(error.detail || `HTTP ${response.status}`);
  }

  if (response.status === 204) {
    return {} as T;
  }

  return response.json();
}

export const api = {
  // Health
  health: () => fetchJson<{ status: string }>(`${API_BASE}/health`),

  // Models
  listModels: () => fetchJson<ModelListResponse>(`${API_BASE}/models`),
  getModel: (modelId: string) => fetchJson<Model>(`${API_BASE}/models/${modelId}`),

  // Conversations
  listConversations: () => fetchJson<Conversation[]>(`${API_BASE}/conversations`),
  getConversation: (id: string) => fetchJson<{ conversation: Conversation; messages: Message[] }>(`${API_BASE}/conversations/${id}`),
  createConversation: (title?: string, modelKey?: string) =>
    fetchJson<Conversation>(`${API_BASE}/conversations`, {
      method: 'POST',
      body: JSON.stringify({ title, model_key: modelKey }),
    }),
  deleteConversation: (id: string) =>
    fetchJson<void>(`${API_BASE}/conversations/${id}`, { method: 'DELETE' }),

  // Chat
  sendMessage: (request: ChatRequest) =>
    fetchJson<{ generation_id: string; conversation_id: string }>(`${API_BASE}/chat`, {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  // Cancellation
  cancelGeneration: (generationId: string) =>
    fetchJson<void>(`${API_BASE}/generations/${generationId}/cancel`, { method: 'POST' }),

  // Metrics
  getMetrics: () => fetchJson<any>(`${API_BASE}/metrics`),
};

export const defaultGenerationConfig: GenerationConfig = {
  max_new_tokens: 256,
  temperature: 0.7,
  top_k: 50,
  top_p: 0.9,
  repetition_penalty: 1.0,
};

export const generationDefaults: GenerationDefaults = {
  max_new_tokens: 256,
  temperature: 0.7,
  top_k: 50,
  top_p: 0.9,
};