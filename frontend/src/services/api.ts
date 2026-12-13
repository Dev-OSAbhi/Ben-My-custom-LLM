// API service for LLM Studio frontend

import axios, { AxiosError, AxiosInstance } from 'axios';
import type {
  AuthMeResponse,
  ChatRequest,
  ChatResponse,
  ChatStreamChunk,
  Conversation,
  ConversationListResponse,
  CreateConversationRequest,
  HealthResponse,
  Message,
  MetricsResponse,
  Model,
  ModelListResponse,
  UpdateConversationRequest,
} from '../types';

const API_BASE_URL = import.meta.env.VITE_API_URL
  ? `${import.meta.env.VITE_API_URL.replace(/\/+$/, '')}/api`
  : '/api';

function extractErrorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const detail = (error.response?.data as { detail?: string } | undefined)?.detail;
    if (detail) return detail;
    return error.message || 'Request failed';
  }
  if (error instanceof Error) return error.message;
  return 'Unexpected error';
}

class ApiService {
  private client: AxiosInstance;

  constructor() {
    this.client = axios.create({
      baseURL: API_BASE_URL,
      headers: {
        'Content-Type': 'application/json',
      },
      timeout: 120000,
    });

    this.client.interceptors.request.use(
      (config) => {
        const token = localStorage.getItem('auth_token');
        if (token) {
          config.headers.Authorization = `Bearer ${token}`;
        }
        return config;
      },
      (error) => Promise.reject(error)
    );

    this.client.interceptors.response.use(
      (response) => response,
      (error: AxiosError) => {
        if (error.response?.status === 401) {
          localStorage.removeItem('auth_token');
        }
        return Promise.reject(new Error(extractErrorMessage(error)));
      }
    );
  }

  // Models
  async getModels(activeOnly = true): Promise<ModelListResponse> {
    const response = await this.client.get<ModelListResponse>('/models', {
      params: { active_only: activeOnly },
    });
    return response.data;
  }

  async getModel(modelId: string): Promise<Model> {
    const response = await this.client.get<Model>(`/models/${modelId}`);
    return response.data;
  }

  async loadModel(modelId: string): Promise<{ status: string; model_id: string }> {
    const response = await this.client.post(`/models/${modelId}/load`);
    return response.data;
  }

  async unloadModel(modelId: string): Promise<{ status: string; model_id: string }> {
    const response = await this.client.post(`/models/${modelId}/unload`);
    return response.data;
  }

  async getModelStatus(
    modelId: string
  ): Promise<{ model_id: string; loaded: boolean; device: string; dtype: string }> {
    const response = await this.client.get(`/models/${modelId}/status`);
    return response.data;
  }

  // Chat
  async chat(request: ChatRequest): Promise<ChatResponse> {
    const response = await this.client.post<ChatResponse>('/chat', request);
    return response.data;
  }

  async chatStream(
    request: ChatRequest,
    onChunk: (chunk: ChatStreamChunk) => void,
    onError?: (error: Error) => void,
    onComplete?: (finalChunk?: ChatStreamChunk) => void,
    signal?: AbortSignal
  ): Promise<void> {
    try {
      const headers: Record<string, string> = {
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      };
      const token = localStorage.getItem('auth_token');
      if (token) {
        headers.Authorization = `Bearer ${token}`;
      }

      const response = await fetch(`${API_BASE_URL}/chat/stream`, {
        method: 'POST',
        headers,
        body: JSON.stringify(request),
        signal,
      });

      if (!response.ok) {
        if (response.status === 401) {
          localStorage.removeItem('auth_token');
        }
        let message = `Request failed (${response.status})`;
        try {
          const body = (await response.json()) as { detail?: string };
          if (body.detail) message = body.detail;
        } catch {
          // Use status-based message
        }
        throw new Error(message);
      }

      const reader = response.body?.getReader();
      if (!reader) throw new Error('Streaming response body unavailable');

      const decoder = new TextDecoder();
      let buffer = '';

      const processBlock = (block: string): boolean => {
        if (!block.trim()) return false;
        let eventName = 'message';
        const dataLines: string[] = [];

        for (const rawLine of block.split('\n')) {
          const line = rawLine.trimEnd();
          if (line.startsWith('event:')) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith('data:')) {
            dataLines.push(line.slice(5).trim());
          }
        }

        if (dataLines.length === 0) return false;
        const dataStr = dataLines.join('\n');
        let parsed: ChatStreamChunk;
        try {
          parsed = JSON.parse(dataStr) as ChatStreamChunk;
        } catch {
          return false;
        }

        if (eventName === 'error' || parsed.error) {
          throw new Error(parsed.error || 'Generation failed');
        }

        if (eventName === 'done' || parsed.is_final) {
          onChunk({ ...parsed, is_final: true });
          onComplete?.({ ...parsed, is_final: true });
          return true;
        }

        onChunk(parsed);
        return false;
      };

      let reading = true;
      while (reading) {
        const { done, value } = await reader.read();
        if (done) {
          reading = false;
          break;
        }

        buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');
        const blocks = buffer.split('\n\n');
        buffer = blocks.pop() || '';

        for (const block of blocks) {
          const finished = processBlock(block);
          if (finished) return;
        }
      }

      if (buffer.trim()) {
        const finished = processBlock(buffer);
        if (finished) return;
      }

      onComplete?.();
    } catch (error) {
      const err = error instanceof Error ? error : new Error('Streaming failed');
      onError?.(err);
      throw err;
    }
  }

  async cancelGeneration(
    generationId: string
  ): Promise<{ status: string; generation_id: string }> {
    const response = await this.client.post(`/chat/cancel/${generationId}`);
    return response.data;
  }

  // Conversations
  async getConversations(
    limit = 50,
    offset = 0,
    modelKey?: string
  ): Promise<ConversationListResponse> {
    const response = await this.client.get<ConversationListResponse>('/conversations', {
      params: { limit, offset, model_key: modelKey },
    });
    return response.data;
  }

  async getConversation(
    conversationId: string,
    includeMessages = false
  ): Promise<Conversation> {
    const response = await this.client.get<Conversation>(`/conversations/${conversationId}`, {
      params: { include_messages: includeMessages },
    });
    return response.data;
  }

  async createConversation(request: CreateConversationRequest): Promise<Conversation> {
    const response = await this.client.post<Conversation>('/conversations', request);
    return response.data;
  }

  async updateConversation(
    conversationId: string,
    request: UpdateConversationRequest
  ): Promise<Conversation> {
    const response = await this.client.patch<Conversation>(
      `/conversations/${conversationId}`,
      request
    );
    return response.data;
  }

  async deleteConversation(
    conversationId: string
  ): Promise<{ status: string; conversation_id: string }> {
    const response = await this.client.delete(`/conversations/${conversationId}`);
    return response.data;
  }

  async getConversationMessages(
    conversationId: string,
    limit = 100,
    offset = 0
  ): Promise<Message[]> {
    const response = await this.client.get<Message[]>(
      `/conversations/${conversationId}/messages`,
      { params: { limit, offset } }
    );
    return response.data;
  }

  // Auth
  getAuthToken(): string | null {
    return localStorage.getItem('auth_token');
  }

  setAuthToken(token: string): void {
    localStorage.setItem('auth_token', token);
  }

  clearAuthToken(): void {
    localStorage.removeItem('auth_token');
  }

  getGoogleLoginUrl(): string {
    return `${API_BASE_URL}/auth/google/login`;
  }

  async getAuthMe(): Promise<AuthMeResponse> {
    const response = await this.client.get<AuthMeResponse>('/auth/me');
    return response.data;
  }

  // Health & Metrics
  async getHealth(): Promise<HealthResponse> {
    const response = await this.client.get<HealthResponse>('/health');
    return response.data;
  }

  async getMetrics(): Promise<MetricsResponse> {
    const response = await this.client.get<MetricsResponse>('/metrics');
    return response.data;
  }

  async getReadiness(): Promise<{ ready: boolean; reason?: string }> {
    const response = await this.client.get('/ready');
    return response.data;
  }

  async getLiveness(): Promise<{ alive: boolean }> {
    const response = await this.client.get('/live');
    return response.data;
  }
}

export const api = new ApiService();

export function parseSSELine(line: string): { event?: string; data?: unknown } | null {
  if (!line.startsWith('data: ')) return null;
  try {
    const data = JSON.parse(line.slice(6));
    return { data };
  } catch {
    return null;
  }
}
