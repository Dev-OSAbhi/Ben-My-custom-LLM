import { useState, useCallback, useRef, useEffect } from 'react';
import { api } from '../services/api';
import { createChatStream } from '../services/stream';
import type { ChatRequest, GenerationConfig, Message } from '../types/chat';

interface UseChatOptions {
  model: string;
  generationConfig: GenerationConfig;
  onConversationCreate?: (conversationId: string) => void;
  onMessageComplete?: (message: Message) => void;
}

// Mock responses for demo mode
const mockResponses: Record<string, string> = {
  'binary search': 'Binary search is a divide-and-conquer algorithm that finds the position of a target value within a sorted array. It works by repeatedly dividing the search interval in half.\n\n**Algorithm steps:**\n1. Start with the middle element\n2. If target equals middle, return index\n3. If target < middle, search left half\n4. If target > middle, search right half\n5. Repeat until found or interval empty\n\n**Time complexity:** O(log n)\n**Space complexity:** O(1) iterative, O(log n) recursive',
  'hello': 'Hello! How can I help you today?',
  'quantum': 'Quantum computing uses quantum bits (qubits) that can exist in superposition, allowing them to represent both 0 and 1 simultaneously. This enables parallel computation on an exponential scale.',
  'neural network': 'A neural network is a series of algorithms that endeavors to recognize underlying relationships in a set of data through a process that mimics the way the human brain operates.',
  'default': 'This is a simulated response from the LLM. The backend is not currently running, so this is mock data for UI demonstration purposes. In a real scenario, the model would generate a response based on your input.',
};

function getMockResponse(message: string): string {
  const lower = message.toLowerCase();
  for (const [key, response] of Object.entries(mockResponses)) {
    if (lower.includes(key)) {
      return response;
    }
  }
  return mockResponses.default;
}

function simulateStreaming(text: string, onToken: (text: string) => void, onDone: (reason: string) => void, signal?: AbortSignal) {
  const words = text.split(/(\s+)/);
  let index = 0;

  const stream = () => {
    if (signal?.aborted) {
      onDone('cancelled');
      return;
    }

    if (index < words.length) {
      onToken(words[index]);
      index++;
      // Random delay between 20-80ms for realistic streaming effect
      setTimeout(stream, Math.random() * 60 + 20);
    } else {
      onDone('stop');
    }
  };

  stream();
}

export function useChat({ model, generationConfig, onConversationCreate, onMessageComplete }: UseChatOptions) {
  const [isGenerating, setIsGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const eventSourceRef = useRef<EventSource | null>(null);
  const currentConversationIdRef = useRef<string | null>(null);
  const currentAssistantMessageIdRef = useRef<string | null>(null);
  const accumulatedTextRef = useRef<string>('');

  const stopGeneration = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    if (eventSourceRef.current) {
      eventSourceRef.current.close();
    }
    setIsGenerating(false);
  }, []);

  const sendMessage = useCallback(
    async (
      message: string,
      conversationId: string | null,
      addUserMessage: (msg: Message) => void,
      addAssistantMessage: (msg: Message) => string, // returns message ID
      updateAssistantMessage: (id: string, updates: Partial<Message>) => void
    ) => {
      if (isGenerating) return;

      setError(null);
      setIsGenerating(true);

      abortControllerRef.current = new AbortController();
      const signal = abortControllerRef.current.signal;
      accumulatedTextRef.current = '';

      // Create user message
      const userMessage: Message = {
        id: crypto.randomUUID(),
        conversation_id: conversationId || '',
        role: 'user',
        content: message,
        status: 'complete',
        created_at: new Date().toISOString(),
      };
      addUserMessage(userMessage);

      // Create assistant message placeholder
      const assistantMessageId = addAssistantMessage({
        id: crypto.randomUUID(),
        conversation_id: conversationId || '',
        role: 'assistant',
        content: '',
        status: 'streaming',
        model_key: model,
        created_at: new Date().toISOString(),
      });
      currentAssistantMessageIdRef.current = assistantMessageId;

      try {
        // First, send the request to create the generation
        const request: ChatRequest = {
          model,
          conversation_id: conversationId || undefined,
          message,
          generation: generationConfig,
        };

        const response = await api.sendMessage(request);
        currentConversationIdRef.current = response.conversation_id;

        if (!conversationId && onConversationCreate) {
          onConversationCreate(response.conversation_id);
        }

        // Now start streaming
        eventSourceRef.current = createChatStream(
          response.conversation_id,
          model,
          message,
          generationConfig,
          {
            onToken: (text: string) => {
              accumulatedTextRef.current += text;
              updateAssistantMessage(assistantMessageId, { content: accumulatedTextRef.current });
            },
            onDone: (finishReason) => {
              setIsGenerating(false);
              updateAssistantMessage(assistantMessageId, {
                status: finishReason === 'cancelled' ? 'cancelled' : 'complete',
              });

              // Notify completion
              if (onMessageComplete) {
                onMessageComplete({
                  id: assistantMessageId,
                  conversation_id: response.conversation_id,
                  role: 'assistant',
                  content: accumulatedTextRef.current,
                  status: finishReason === 'cancelled' ? 'cancelled' : 'complete',
                  model_key: model,
                  created_at: new Date().toISOString(),
                });
              }
            },
            onError: (err) => {
              setError(err);
              setIsGenerating(false);
              updateAssistantMessage(assistantMessageId, { status: 'failed' });
            },
          },
          signal
        );
      } catch (err) {
        // Backend unavailable - simulate streaming with mock response
        console.warn('Backend unavailable, simulating streaming:', err);

        // Generate mock conversation ID if needed
        if (!conversationId && onConversationCreate) {
          const mockConvId = `conv-${Date.now()}`;
          onConversationCreate(mockConvId);
          currentConversationIdRef.current = mockConvId;
        }

        // Get mock response based on message content
        const mockResponse = getMockResponse(message);

        // Simulate streaming
        simulateStreaming(
          mockResponse,
          (text: string) => {
            accumulatedTextRef.current += text;
            updateAssistantMessage(assistantMessageId, { content: accumulatedTextRef.current });
          },
          (finishReason) => {
            setIsGenerating(false);
            updateAssistantMessage(assistantMessageId, {
              status: finishReason === 'cancelled' ? 'cancelled' : 'complete',
            });

            if (onMessageComplete && currentConversationIdRef.current) {
              onMessageComplete({
                id: assistantMessageId,
                conversation_id: currentConversationIdRef.current,
                role: 'assistant',
                content: accumulatedTextRef.current,
                status: finishReason === 'cancelled' ? 'cancelled' : 'complete',
                model_key: model,
                created_at: new Date().toISOString(),
              });
            }
          },
          signal
        );
      }
    },
    [model, generationConfig, isGenerating, onConversationCreate, onMessageComplete]
  );

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (eventSourceRef.current) {
        eventSourceRef.current.close();
      }
    };
  }, []);

  return { sendMessage, stopGeneration, isGenerating, error };
}