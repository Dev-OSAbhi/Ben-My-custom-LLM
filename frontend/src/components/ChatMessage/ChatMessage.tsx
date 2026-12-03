import { useMemo } from 'react';
import type { Message } from '../../types/chat';
import styles from './ChatMessage.module.css';

interface ChatMessageProps {
  message: Message;
  isStreaming?: boolean;
}

export function ChatMessage({ message, isStreaming }: ChatMessageProps) {
  const isUser = message.role === 'user';

  const formattedContent = useMemo(() => {
    // Simple markdown-like formatting for code blocks and inline code
    return message.content
      .replace(/```(\w+)?\n([\s\S]*?)```/g, '<pre><code>$2</code></pre>')
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      .replace(/\*(.+?)\*/g, '<em>$1</em>')
      .replace(/\n/g, '<br>');
  }, [message.content]);

  const statusIndicator = useMemo(() => {
    if (message.status === 'streaming' || isStreaming) {
      return (
        <span className={`${styles.statusDot} ${styles.streaming}`} aria-label="Generating" />
      );
    }
    if (message.status === 'failed') {
      return (
        <span className={`${styles.statusDot} ${styles.failed}`} aria-label="Failed" />
      );
    }
    if (message.status === 'cancelled') {
      return (
        <span className={`${styles.statusDot} ${styles.cancelled}`} aria-label="Cancelled" />
      );
    }
    return null;
  }, [message.status, isStreaming]);

  return (
    <div className={`${styles.message} ${isUser ? styles.user : styles.assistant}`}>
      <div className={styles.messageHeader}>
        <span className={styles.role}>
          {isUser ? 'You' : 'Assistant'}
        </span>
        {message.model_key && !isUser && (
          <span className={styles.modelTag}>{message.model_key}</span>
        )}
        {statusIndicator}
      </div>
      <div
        className={styles.messageContent}
        dangerouslySetInnerHTML={{ __html: formattedContent }}
      />
    </div>
  );
}