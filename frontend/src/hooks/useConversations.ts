import { useState, useEffect, useCallback } from 'react';
import { api } from '../services/api';
import type { Conversation, Message } from '../types/chat';
import { mockConversations, mockMessages } from '../data/mock';

export function useConversations() {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const fetchConversations = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const data = await api.listConversations();
      setConversations(data);
    } catch (err) {
      // Fall back to mock data when backend is not available
      console.warn('Backend unavailable, using mock conversations:', err);
      setConversations(mockConversations);
      setError(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchConversations();
  }, [fetchConversations]);

  const createConversation = useCallback(async (title?: string, modelKey?: string) => {
    try {
      const conversation = await api.createConversation(title, modelKey);
      setConversations((prev) => [conversation, ...prev]);
      return conversation;
    } catch (err) {
      // Fallback: create a mock conversation locally
      console.warn('Backend unavailable, creating mock conversation:', err);
      const newConversation: Conversation = {
        id: `conv-${Date.now()}`,
        title: title || 'New conversation',
        model_key: modelKey || 'gpt-instruct',
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
        message_count: 0,
      };
      setConversations((prev) => [newConversation, ...prev]);
      return newConversation;
    }
  }, []);

  const deleteConversation = useCallback(async (id: string) => {
    try {
      await api.deleteConversation(id);
    } catch (err) {
      console.warn('Backend unavailable, deleting locally:', err);
    }
    setConversations((prev) => prev.filter((c) => c.id !== id));
  }, []);

  return {
    conversations,
    loading,
    error,
    refetch: fetchConversations,
    createConversation,
    deleteConversation,
  };
}

export function useConversation(id: string | null) {
  const [conversation, setConversation] = useState<Conversation | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchConversation = useCallback(async () => {
    if (!id) return;
    try {
      setLoading(true);
      setError(null);
      const data = await api.getConversation(id);
      setConversation(data.conversation);
      setMessages(data.messages);
    } catch (err) {
      // Fall back to mock data
      console.warn('Backend unavailable, using mock conversation:', err);
      const mockConv = mockConversations.find((c) => c.id === id);
      if (mockConv) {
        setConversation(mockConv);
        setMessages(mockMessages[id] || []);
      }
      setError(null);
    } finally {
      setLoading(false);
    }
  }, [id]);

  useEffect(() => {
    fetchConversation();
  }, [fetchConversation]);

  const addMessage = useCallback((message: Message) => {
    setMessages((prev) => [...prev, message]);
  }, []);

  const updateMessage = useCallback((id: string, updates: Partial<Message>) => {
    setMessages((prev) =>
      prev.map((m) => (m.id === id ? { ...m, ...updates } : m))
    );
  }, []);

  const replaceMessage = useCallback((id: string, message: Message) => {
    setMessages((prev) => prev.map((m) => (m.id === id ? message : m)));
  }, []);

  return {
    conversation,
    messages,
    loading,
    error,
    refetch: fetchConversation,
    addMessage,
    updateMessage,
    replaceMessage,
  };
}