import { useRef, useEffect, useImperativeHandle, forwardRef } from 'react';
import type { Message } from '../../types/chat';
import { ChatMessage } from '../ChatMessage/ChatMessage';
import styles from './MessageList.module.css';

interface MessageListProps {
  messages: Message[];
  streamingMessageId?: string | null;
}

interface MessageListRef {
  scrollToBottom: (smooth?: boolean) => void;
  scrollToMessage: (messageId: string) => void;
}

export const MessageList = forwardRef<MessageListRef, MessageListProps>(({ messages, streamingMessageId }, ref) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = (smooth = true) => {
    messagesEndRef.current?.scrollIntoView({ behavior: smooth ? 'smooth' : 'auto' });
  };

  const scrollToMessage = (messageId: string) => {
    const element = containerRef.current?.querySelector(`[data-message-id="${messageId}"]`);
    element?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  };

  useImperativeHandle(ref, () => ({
    scrollToBottom,
    scrollToMessage,
  }));

  // Auto-scroll to bottom when new messages arrive or streaming updates
  useEffect(() => {
    if (messages.length > 0 || streamingMessageId) {
      scrollToBottom(false);
    }
  }, [messages.length, streamingMessageId]);

  if (messages.length === 0) {
    return null;
  }

  return (
    <div ref={containerRef} className={styles.container} role="log" aria-live="polite" aria-label="Conversation">
      {messages.map((message) => (
        <div key={message.id} data-message-id={message.id} className={styles.messageWrapper}>
          <ChatMessage
            message={message}
            isStreaming={message.id === streamingMessageId}
          />
        </div>
      ))}
      <div ref={messagesEndRef} />
    </div>
  );
});

MessageList.displayName = 'MessageList';