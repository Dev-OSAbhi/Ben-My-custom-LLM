import { useRef, useEffect, useImperativeHandle, forwardRef } from 'react';
import type { Message } from '../../types';
import { ChatMessage } from '../ChatMessage/ChatMessage';
import styles from './MessageList.module.css';

interface MessageListProps {
  messages: Message[];
  streamingMessageId?: string | null;
  onRegenerate?: (messageId: string) => void;
}

export interface MessageListRef {
  scrollToBottom: (smooth?: boolean) => void;
  scrollToMessage: (messageId: string) => void;
}

export const MessageList = forwardRef<MessageListRef, MessageListProps>(
  ({ messages, streamingMessageId, onRegenerate }, ref) => {
    const containerRef = useRef<HTMLDivElement>(null);
    const messagesEndRef = useRef<HTMLDivElement>(null);

    const scrollToBottom = (smooth = true) => {
      messagesEndRef.current?.scrollIntoView?.({ behavior: smooth ? 'smooth' : 'auto' });
    };

    const scrollToMessage = (messageId: string) => {
      const element = containerRef.current?.querySelector(`[data-message-id="${messageId}"]`);
      element?.scrollIntoView?.({ behavior: 'smooth', block: 'center' });
    };

    useImperativeHandle(ref, () => ({
      scrollToBottom,
      scrollToMessage,
    }));

    const lastContentLength =
      messages.length > 0 ? messages[messages.length - 1].content.length : 0;

    useEffect(() => {
      if (messages.length > 0 || streamingMessageId) {
        scrollToBottom(false);
      }
    }, [messages.length, lastContentLength, streamingMessageId]);

    if (messages.length === 0) {
      return null;
    }

    return (
      <div
        ref={containerRef}
        className={styles.container}
        role="log"
        aria-live="polite"
        aria-label="Conversation"
      >
        {messages.map((message) => (
          <div key={message.id} data-message-id={message.id} className={styles.messageWrapper}>
            <ChatMessage
              message={message}
              isStreaming={message.id === streamingMessageId}
              onRegenerate={onRegenerate}
            />
          </div>
        ))}
        <div ref={messagesEndRef} />
      </div>
    );
  }
);

MessageList.displayName = 'MessageList';
