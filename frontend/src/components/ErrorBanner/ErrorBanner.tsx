import type { ReactNode } from 'react';
import styles from './ErrorBanner.module.css';

interface ErrorBannerProps {
  message: string;
  onDismiss: () => void;
  children?: ReactNode;
}

export function ErrorBanner({ message, onDismiss, children }: ErrorBannerProps) {
  return (
    <div className={styles['error-banner']} role="alert">
      <div className={styles['error-banner-content']}>
        <svg
          className={styles['error-icon']}
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          aria-hidden="true"
        >
          <circle cx="12" cy="12" r="10" />
          <line x1="12" y1="8" x2="12" y2="12" />
          <line x1="12" y1="16" x2="12.01" y2="16" />
        </svg>
        <span className={styles['error-message']}>{message}</span>
        {children && <span className={styles['error-details']}>{children}</span>}
      </div>
      <button
        type="button"
        className={styles['error-dismiss']}
        onClick={onDismiss}
        aria-label="Dismiss error"
      >
        <svg
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          aria-hidden="true"
        >
          <line x1="18" y1="6" x2="6" y2="18" />
          <line x1="6" y1="6" x2="18" y2="18" />
        </svg>
      </button>
    </div>
  );
}
