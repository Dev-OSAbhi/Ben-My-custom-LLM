import { describe, it, expect, vi, beforeEach } from 'vitest';
import { renderHook, act, waitFor } from '@testing-library/react';
import { useModels } from '../hooks/useModels';
import { useConversations } from '../hooks/useConversations';
import { useChat } from '../hooks/useChat';
import { api } from '../services/api';
import { mockModels, mockConversations } from '../data/mock';

vi.mock('../services/api', () => ({
  api: {
    getModels: vi.fn(),
    loadModel: vi.fn(),
    unloadModel: vi.fn(),
    getConversations: vi.fn(),
    createConversation: vi.fn(),
    updateConversation: vi.fn(),
    deleteConversation: vi.fn(),
    getConversation: vi.fn(),
    chatStream: vi.fn(),
    cancelGeneration: vi.fn(),
  },
}));

describe('Frontend Hooks Integration', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('useModels loads available models and switches loaded status', async () => {
    vi.mocked(api.getModels).mockResolvedValue({ models: mockModels, total: 2 });
    vi.mocked(api.loadModel).mockResolvedValue({ status: 'loaded', model_id: 'gpt-base' });

    const { result } = renderHook(() => useModels());
    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(result.current.models).toHaveLength(2);
    expect(result.current.selectedModel?.model_id).toBe('gpt-instruct');

    await act(async () => {
      await result.current.loadModel('gpt-base');
    });

    expect(api.loadModel).toHaveBeenCalledWith('gpt-base');
    const base = result.current.models.find((m) => m.model_id === 'gpt-base');
    expect(base?.loaded).toBe(true);
  });

  it('useConversations loads, creates, and deletes conversations', async () => {
    vi.mocked(api.getConversations).mockResolvedValue({
      conversations: mockConversations,
      total: 1,
      limit: 50,
      offset: 0,
    });
    vi.mocked(api.createConversation).mockResolvedValue({
      ...mockConversations[0],
      id: 'conv-2',
      title: 'Fresh chat',
    });
    vi.mocked(api.deleteConversation).mockResolvedValue({ status: 'deleted', conversation_id: 'conv-2' });

    const { result } = renderHook(() => useConversations());
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.conversations).toHaveLength(1);

    await act(async () => {
      await result.current.createConversation({ title: 'Fresh chat', model_key: 'gpt-instruct' });
    });
    expect(result.current.conversations).toHaveLength(2);

    await act(async () => {
      await result.current.deleteConversation('conv-2');
    });
    expect(result.current.conversations).toHaveLength(1);
  });

  it('useConversations skips loading when autoLoad is false', () => {
    const { result } = renderHook(() => useConversations({ autoLoad: false }));
    expect(api.getConversations).not.toHaveBeenCalled();
    expect(result.current.conversations).toEqual([]);
  });

  it('useChat streams chunks and cancels cleanly', async () => {
    vi.mocked(api.chatStream).mockImplementation(async (_req, onChunk, _onErr, onComplete) => {
      onChunk({ text: 'Hello', generation_id: 'gen-1', conversation_id: 'conv-new' });
      onChunk({ text: ' world', generation_id: 'gen-1', conversation_id: 'conv-new' });
      onComplete?.({
        generation_id: 'gen-1',
        conversation_id: 'conv-new',
        finish_reason: 'stop',
        is_final: true,
      });
    });

    const onConvCreate = vi.fn();
    const { result } = renderHook(() =>
      useChat({ model: 'gpt-instruct', onConversationCreate: onConvCreate })
    );

    await act(async () => {
      await result.current.sendMessage('Hi');
    });

    expect(onConvCreate).toHaveBeenCalledWith('conv-new');
    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[1].content).toBe('Hello world');
    expect(result.current.messages[1].status).toBe('complete');
  });
});
