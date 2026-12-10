import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import App from '../App';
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

describe('App End-to-End Flow', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(api.getModels).mockResolvedValue({ models: mockModels, total: 2 });
    vi.mocked(api.getConversations).mockResolvedValue({
      conversations: mockConversations,
      total: 1,
      limit: 50,
      offset: 0,
    });
    vi.mocked(api.loadModel).mockResolvedValue({ status: 'loaded', model_id: 'gpt-base' });
    vi.mocked(api.unloadModel).mockResolvedValue({ status: 'unloaded', model_id: 'gpt-instruct' });
  });

  it('renders original home hero and streams a response into chat view', async () => {
    vi.mocked(api.chatStream).mockImplementation(async (_req, onChunk, _onErr, onComplete) => {
      onChunk({ text: 'Binary search ', generation_id: 'gen-9', conversation_id: 'conv-9' });
      onChunk({ text: 'runs in O(log n).', generation_id: 'gen-9', conversation_id: 'conv-9' });
      onComplete?.({
        generation_id: 'gen-9',
        conversation_id: 'conv-9',
        finish_reason: 'stop',
        is_final: true,
        prompt_tokens: 10,
        completion_tokens: 6,
      });
    });

    render(<App />);

    await waitFor(() => expect(screen.getByText('What can I help with?')).toBeInTheDocument());
    expect(screen.getByText('GPT Instruct (150M)')).toBeInTheDocument();

    const input = screen.getByLabelText('Message input');
    fireEvent.change(input, { target: { value: 'What is binary search?' } });
    fireEvent.click(screen.getByLabelText('Send message'));

    await waitFor(() =>
      expect(screen.getByText('Binary search runs in O(log n).')).toBeInTheDocument()
    );
  });
});
