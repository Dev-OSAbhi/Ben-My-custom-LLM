import type { ChatStreamChunk, GenerationParams } from '../types';

export interface StreamCallbacks {
  onToken?: (text: string) => void;
  onDone?: (finishReason: string) => void;
  onError?: (error: string) => void;
}

export function createEventSource(
  url: string,
  callbacks: StreamCallbacks,
  signal?: AbortSignal
): EventSource {
  const eventSource = new EventSource(url);

  eventSource.addEventListener('token', (event) => {
    try {
      const data = JSON.parse((event as MessageEvent).data) as ChatStreamChunk;
      if (data.text) {
        callbacks.onToken?.(data.text);
      }
    } catch {
      // Ignore parse errors
    }
  });

  eventSource.addEventListener('done', (event) => {
    try {
      const data = JSON.parse((event as MessageEvent).data) as ChatStreamChunk;
      callbacks.onDone?.(data.finish_reason || 'stop');
    } catch {
      callbacks.onDone?.('stop');
    }
    eventSource.close();
  });

  eventSource.addEventListener('error', (event) => {
    if (event instanceof MessageEvent) {
      try {
        const data = JSON.parse(event.data) as ChatStreamChunk;
        callbacks.onError?.(data.error || 'Stream error');
      } catch {
        callbacks.onError?.('Stream error');
      }
    } else {
      callbacks.onError?.('Connection error');
    }
    eventSource.close();
  });

  if (signal) {
    signal.addEventListener('abort', () => {
      eventSource.close();
    });
  }

  return eventSource;
}

export function createChatStream(
  conversationId: string | undefined,
  model: string,
  message: string,
  generationConfig: Partial<GenerationParams>,
  callbacks: StreamCallbacks,
  signal?: AbortSignal
): EventSource {
  const params = new URLSearchParams({
    model,
    message,
    ...(conversationId && { conversation_id: conversationId }),
    generation: JSON.stringify(generationConfig),
  });

  return createEventSource(`/api/chat/stream?${params.toString()}`, callbacks, signal);
}
