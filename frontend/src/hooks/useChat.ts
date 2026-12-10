// Chat hook for managing active conversation messages, streaming, and cancellation

import { useState, useCallback, useRef, useEffect } from 'react';
import { api } from '../services/api';
import { DEFAULT_GENERATION_PARAMS } from '../types';
import type { ChatRequest, GenerationParams, Message } from '../types';

export interface UseChatOptions {
  model: string;
  conversationId?: string;
  onConversationCreate?: (conversationId: string) => void;
  onMessageComplete?: (message: Message) => void;
}

export interface UseChatReturn {
  messages: Message[];
  isGenerating: boolean;
  isLoadingMessages: boolean;
  error: Error | null;
  sendMessage: (content: string, generationParams?: Partial<GenerationParams>) => Promise<void>;
  cancelGeneration: () => void;
  clearError: () => void;
  setMessages: (messages: Message[]) => void;
  conversationId: string | undefined;
}

export function useChat({
  model,
  conversationId: initialConversationId,
  onConversationCreate,
  onMessageComplete,
}: UseChatOptions): UseChatReturn {
  const [messages, setMessages] = useState<Message[]>([]);
  const [isGenerating, setIsGenerating] = useState(false);
  const [isLoadingMessages, setIsLoadingMessages] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const [conversationId, setConversationId] = useState<string | undefined>(initialConversationId);

  const abortControllerRef = useRef<AbortController | null>(null);
  const currentGenerationIdRef = useRef<string | null>(null);
  const skipNextLoadRef = useRef(false);

  // Keep internal conversationId synchronized when parent selects a conversation or resets to new chat
  useEffect(() => {
    setConversationId(initialConversationId);
  }, [initialConversationId]);

  const clearError = useCallback(() => {
    setError(null);
  }, []);

  const cancelGeneration = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    if (currentGenerationIdRef.current) {
      api.cancelGeneration(currentGenerationIdRef.current).catch(() => {});
    }
    setIsGenerating(false);
  }, []);

  const sendMessage = useCallback(
    async (content: string, generationParams?: Partial<GenerationParams>) => {
      if (isGenerating || !content.trim() || !model) return;

      setError(null);
      setIsGenerating(true);

      const activeConvId = conversationId;
      const userMessage: Message = {
        id: crypto.randomUUID(),
        conversation_id: activeConvId || '',
        role: 'user',
        content: content.trim(),
        status: 'complete',
        model_key: model,
        prompt_tokens: null,
        completion_tokens: null,
        total_tokens: null,
        generation_time_ms: null,
        error_message: null,
        metadata: null,
        created_at: new Date().toISOString(),
      };

      const assistantMessage: Message = {
        id: crypto.randomUUID(),
        conversation_id: activeConvId || '',
        role: 'assistant',
        content: '',
        status: 'streaming',
        model_key: model,
        prompt_tokens: null,
        completion_tokens: null,
        total_tokens: null,
        generation_time_ms: null,
        error_message: null,
        metadata: null,
        created_at: new Date().toISOString(),
      };

      setMessages((prev) => [...prev, userMessage, assistantMessage]);

      abortControllerRef.current = new AbortController();
      let fullResponse = '';
      let resolvedConversationId = activeConvId;

      try {
        const request: ChatRequest = {
          model,
          conversation_id: activeConvId,
          message: content.trim(),
          generation: {
            ...DEFAULT_GENERATION_PARAMS,
            ...generationParams,
          },
          stream: true,
        };

        await api.chatStream(
          request,
          (chunk) => {
            if (chunk.generation_id) {
              currentGenerationIdRef.current = chunk.generation_id;
            }
            if (!resolvedConversationId && chunk.conversation_id) {
              resolvedConversationId = chunk.conversation_id;
              skipNextLoadRef.current = true;
              setConversationId(chunk.conversation_id);
              onConversationCreate?.(chunk.conversation_id);
            }
            if (chunk.text) {
              fullResponse += chunk.text;
              setMessages((prev) =>
                prev.map((msg) =>
                  msg.id === assistantMessage.id
                    ? {
                        ...msg,
                        conversation_id: resolvedConversationId || msg.conversation_id,
                        content: fullResponse,
                      }
                    : msg
                )
              );
            }
          },
          undefined,
          (finalChunk) => {
            const finalStatus =
              finalChunk?.finish_reason === 'cancelled' ? 'cancelled' : 'complete';
            const completed: Message = {
              ...assistantMessage,
              conversation_id: resolvedConversationId || '',
              content: fullResponse,
              status: finalStatus,
              prompt_tokens: finalChunk?.prompt_tokens ?? null,
              completion_tokens: finalChunk?.completion_tokens ?? null,
              total_tokens:
                finalChunk?.prompt_tokens != null && finalChunk?.completion_tokens != null
                  ? finalChunk.prompt_tokens + finalChunk.completion_tokens
                  : null,
            };

            setMessages((prev) =>
              prev.map((msg) => (msg.id === assistantMessage.id ? completed : msg))
            );
            onMessageComplete?.(completed);
          },
          abortControllerRef.current.signal
        );
      } catch (err) {
        if (err instanceof Error && err.name === 'AbortError') {
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === assistantMessage.id
                ? { ...msg, content: fullResponse, status: 'cancelled' }
                : msg
            )
          );
        } else {
          const message = err instanceof Error ? err.message : 'Generation failed';
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === assistantMessage.id
                ? { ...msg, content: fullResponse, status: 'failed', error_message: message }
                : msg
            )
          );
          setError(err instanceof Error ? err : new Error(message));
        }
      } finally {
        setIsGenerating(false);
        abortControllerRef.current = null;
        currentGenerationIdRef.current = null;
      }
    },
    [model, conversationId, isGenerating, onConversationCreate, onMessageComplete]
  );

  // Load conversation messages when switching to an existing conversation
  useEffect(() => {
    if (!conversationId) {
      setMessages([]);
      return;
    }
    if (skipNextLoadRef.current) {
      skipNextLoadRef.current = false;
      return;
    }

    let cancelled = false;
    setIsLoadingMessages(true);
    api
      .getConversation(conversationId, true)
      .then((conv) => {
        if (!cancelled) {
          setMessages(conv.messages || []);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err : new Error('Failed to load conversation'));
        }
      })
      .finally(() => {
        if (!cancelled) {
          setIsLoadingMessages(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [conversationId]);

  return {
    messages,
    isGenerating,
    isLoadingMessages,
    error,
    sendMessage,
    cancelGeneration,
    clearError,
    setMessages,
    conversationId,
  };
}
