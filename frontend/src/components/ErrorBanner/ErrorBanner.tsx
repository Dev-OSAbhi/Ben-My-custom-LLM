import type { ReactNode } from 'react';

interface ErrorBannerProps {
  message: string;
  onDismiss: () => void;
  children?: ReactNode;
}

export function ErrorBanner({ message, onDismiss, children }: ErrorBannerProps) {
  return (
    <div className="error-banner" role="alert">
      <div className="error-banner-content">
        <svg className="error-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
          <circle cx="12" cy="12" r="10" />
          <line x1="12" y1="8" x2="12" y2="12" />
          <line x1="12" y1="16" x2="12.01" y2="16" />
        </svg>
        <span className="error-message">{message}</span>
        {children && <span className="error-details">{children}</span>}
      </div>
      <button className="error-dismiss" onClick={onDismiss} aria-label="Dismiss error">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
          <line x1="18" y1="6" x2="6" y2="18" />
          <line x1="6" y1="6" x2="18" y2="18" />
        </svg>
      </button>
    </div>
  );
}