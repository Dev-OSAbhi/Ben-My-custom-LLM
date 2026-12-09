import { useMemo, useState } from 'react';
import { Copy, Check, RotateCcw } from 'lucide-react';
import type { Message } from '../../types';
import { formatSafeMarkdown } from '../../utils/markdown';
import styles from './ChatMessage.module.css';

interface ChatMessageProps {
  message: Message;
  isStreaming?: boolean;
  onRegenerate?: (messageId: string) => void;
}

export function ChatMessage({ message, isStreaming, onRegenerate }: ChatMessageProps) {
  const isUser = message.role === 'user';
  const [copied, setCopied] = useState(false);

  const formattedContent = useMemo(
    () => formatSafeMarkdown(message.content),
    [message.content]
  );

  const statusIndicator = useMemo(() => {
    if (message.status === 'streaming' || isStreaming) {
      return (
        <span className={`${styles.statusDot} ${styles.streaming}`} aria-label="Generating" />
      );
    }
    if (message.status === 'failed') {
      return <span className={`${styles.statusDot} ${styles.failed}`} aria-label="Failed" />;
    }
    if (message.status === 'cancelled') {
      return (
        <span className={`${styles.statusDot} ${styles.cancelled}`} aria-label="Cancelled" />
      );
    }
    return null;
  }, [message.status, isStreaming]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard?.writeText?.(message.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  return (
    <div className={`${styles.message} ${isUser ? styles.user : styles.assistant}`}>
      <div className={styles.messageHeader}>
        <span className={styles.role}>{isUser ? 'You' : 'Assistant'}</span>
        {message.model_key && !isUser && (
          <span className={styles.modelTag}>{message.model_key}</span>
        )}
        {statusIndicator}
      </div>

      <div
        className={styles.messageContent}
        dangerouslySetInnerHTML={{ __html: formattedContent }}
      />

      {!isUser && message.status !== 'streaming' && !isStreaming && (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            marginTop: '4px',
            color: 'var(--fg-muted)',
            fontSize: '12px',
          }}
        >
          <button
            type="button"
            onClick={handleCopy}
            aria-label={copied ? 'Copied message' : 'Copy message'}
            title={copied ? 'Copied' : 'Copy'}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '4px',
              padding: '3px 6px',
              borderRadius: '6px',
              color: copied ? 'var(--success)' : 'var(--fg-muted)',
            }}
          >
            {copied ? <Check size={13} /> : <Copy size={13} />}
          </button>
          {onRegenerate && (
            <button
              type="button"
              onClick={() => onRegenerate(message.id)}
              aria-label="Regenerate response"
              title="Regenerate"
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '4px',
                padding: '3px 6px',
                borderRadius: '6px',
                color: 'var(--fg-muted)',
              }}
            >
              <RotateCcw size={13} />
            </button>
          )}
          {message.completion_tokens != null && (
            <span style={{ fontFamily: 'var(--font-ui)', fontSize: '11px' }}>
              {message.completion_tokens} tok
            </span>
          )}
        </div>
      )}
    </div>
  );
}
