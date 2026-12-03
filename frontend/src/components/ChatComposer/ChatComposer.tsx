import { useRef, useState, useEffect, useCallback } from 'react';
import styles from './ChatComposer.module.css';

interface ChatComposerProps {
  onSend: (message: string) => void;
  onStop: () => void;
  isGenerating: boolean;
  disabled?: boolean;
  placeholder?: string;
  variant?: 'hero' | 'docked';
}

export function ChatComposer({
  onSend,
  onStop,
  isGenerating,
  disabled,
  placeholder = 'Ask anything',
  variant = 'docked',
}: ChatComposerProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const [value, setValue] = useState('');

  const adjustHeight = useCallback(() => {
    if (textareaRef.current) {
      const textarea = textareaRef.current;
      textarea.style.height = 'auto';
      const maxHeight = variant === 'hero' ? 200 : 180;
      const newHeight = Math.min(textarea.scrollHeight, maxHeight);
      textarea.style.height = `${newHeight}px`;
    }
  }, [variant]);

  useEffect(() => {
    adjustHeight();
  }, [value, adjustHeight]);

  const handleChange = (event: React.ChangeEvent<HTMLTextAreaElement>) => {
    setValue(event.target.value);
  };

  const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      if (value.trim() && !isGenerating && !disabled) {
        onSend(value.trim());
        setValue('');
      }
    }
  };

  const handleSubmit = () => {
    if (value.trim() && !isGenerating && !disabled) {
      onSend(value.trim());
      setValue('');
    }
  };

  return (
    <div className={`${styles.wrapper} ${variant === 'hero' ? styles.heroWrapper : styles.dockedWrapper}`}>
      <div className={`${styles.card} ${variant === 'hero' ? styles.heroCard : ''}`}>
        <div className={styles.inputWrapper}>
          <textarea
            ref={textareaRef}
            className={styles.textarea}
            value={value}
            onChange={handleChange}
            onKeyDown={handleKeyDown}
            placeholder={placeholder}
            disabled={disabled}
            rows={1}
            aria-label="Message input"
          />
        </div>

        <div className={styles.toolbar}>
          <div className={styles.toolbarLeft}>
            <span className={styles.hint}>
              Enter to send · Shift+Enter for new line
            </span>
          </div>

          <div className={styles.toolbarRight}>
            {isGenerating ? (
              <button
                type="button"
                className={`${styles.circleButton} ${styles.stopButton}`}
                onClick={onStop}
                aria-label="Stop generation"
                title="Stop generation"
              >
                <svg viewBox="0 0 24 24" fill="currentColor">
                  <rect x="7" y="7" width="10" height="10" rx="2" />
                </svg>
              </button>
            ) : (
              <button
                type="button"
                className={`${styles.circleButton} ${styles.sendButton}`}
                onClick={handleSubmit}
                disabled={!value.trim() || disabled}
                aria-label="Send message"
                title="Send message"
              >
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                  <line x1="12" y1="19" x2="12" y2="5" />
                  <polyline points="5 12 12 5 19 12" />
                </svg>
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
