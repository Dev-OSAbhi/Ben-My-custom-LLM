// Conversations hook for managing conversation list and CRUD

import { useState, useEffect, useCallback } from 'react';
import { api } from '../services/api';
import type {
  Conversation,
  CreateConversationRequest,
  UpdateConversationRequest,
} from '../types';

interface UseConversationsOptions {
  modelKey?: string;
  autoLoad?: boolean;
}

export interface UseConversationsReturn {
  conversations: Conversation[];
  loading: boolean;
  error: Error | null;
  total: number;
  limit: number;
  offset: number;
  loadMore: () => Promise<void>;
  createConversation: (request: CreateConversationRequest) => Promise<Conversation>;
  updateConversation: (id: string, request: UpdateConversationRequest) => Promise<Conversation>;
  deleteConversation: (id: string) => Promise<void>;
  refresh: () => Promise<void>;
  clearError: () => void;
  hasMore: boolean;
}

export function useConversations({
  modelKey,
  autoLoad = true,
}: UseConversationsOptions = {}): UseConversationsReturn {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const [total, setTotal] = useState(0);
  const [limit] = useState(50);
  const [offset, setOffset] = useState(0);

  const clearError = useCallback(() => setError(null), []);

  const fetchConversations = useCallback(
    async (targetOffset = 0, append = false) => {
      try {
        setLoading(true);
        setError(null);

        const response = await api.getConversations(limit, targetOffset, modelKey);
        if (append) {
          setConversations((prev) => [...prev, ...response.conversations]);
          setOffset(targetOffset + response.conversations.length);
        } else {
          setConversations(response.conversations);
          setOffset(response.conversations.length);
        }
        setTotal(response.total);
      } catch (err) {
        setError(err instanceof Error ? err : new Error('Failed to load conversations'));
      } finally {
        setLoading(false);
      }
    },
    [modelKey, limit]
  );

  const loadMore = useCallback(async () => {
    if (loading || conversations.length >= total) return;
    await fetchConversations(offset, true);
  }, [fetchConversations, loading, conversations.length, total, offset]);

  const createConversation = useCallback(
    async (request: CreateConversationRequest): Promise<Conversation> => {
      try {
        const conversation = await api.createConversation(request);
        setConversations((prev) => [conversation, ...prev]);
        setTotal((prev) => prev + 1);
        return conversation;
      } catch (err) {
        const errorObj = err instanceof Error ? err : new Error('Failed to create conversation');
        setError(errorObj);
        throw errorObj;
      }
    },
    []
  );

  const updateConversation = useCallback(
    async (id: string, request: UpdateConversationRequest): Promise<Conversation> => {
      try {
        const conversation = await api.updateConversation(id, request);
        setConversations((prev) => prev.map((c) => (c.id === id ? conversation : c)));
        return conversation;
      } catch (err) {
        const errorObj = err instanceof Error ? err : new Error('Failed to update conversation');
        setError(errorObj);
        throw errorObj;
      }
    },
    []
  );

  const deleteConversation = useCallback(async (id: string): Promise<void> => {
    try {
      await api.deleteConversation(id);
      setConversations((prev) => prev.filter((c) => c.id !== id));
      setTotal((prev) => Math.max(0, prev - 1));
    } catch (err) {
      const errorObj = err instanceof Error ? err : new Error('Failed to delete conversation');
      setError(errorObj);
      throw errorObj;
    }
  }, []);

  const refresh = useCallback(async () => {
    await fetchConversations(0, false);
  }, [fetchConversations]);

  useEffect(() => {
    if (autoLoad) {
      fetchConversations(0, false);
    } else {
      setConversations([]);
      setTotal(0);
      setOffset(0);
      setError(null);
      setLoading(false);
    }
  }, [fetchConversations, autoLoad]);

  return {
    conversations,
    loading,
    error,
    total,
    limit,
    offset,
    loadMore,
    createConversation,
    updateConversation,
    deleteConversation,
    refresh,
    clearError,
    hasMore: conversations.length < total,
  };
}
