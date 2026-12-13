import React from 'react';
import type { Conversation } from '../../types';
import { EmptyState } from '../EmptyState/EmptyState';
import styles from './Sidebar.module.css';

interface SidebarProps {
  conversations: Conversation[];
  activeConversationId: string | null;
  onSelectConversation: (id: string) => void;
  onNewConversation: () => void;
  onDeleteConversation: (id: string, event: React.MouseEvent) => void;
  loading?: boolean;
  isCollapsed?: boolean;
  onToggleCollapse?: () => void;
  isAuthenticated?: boolean;
}

export function BrandMark({ className }: { className?: string }) {
  return (
    <svg
      className={className}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2.2"
      strokeLinecap="round"
      aria-hidden="true"
    >
      <line x1="4" y1="10" x2="4" y2="14" />
      <line x1="8" y1="7" x2="8" y2="17" />
      <line x1="12" y1="4" x2="12" y2="20" />
      <line x1="16" y1="7" x2="16" y2="17" />
      <line x1="20" y1="10" x2="20" y2="14" />
    </svg>
  );
}

export function Sidebar({
  conversations,
  activeConversationId,
  onSelectConversation,
  onNewConversation,
  onDeleteConversation,
  loading,
  isCollapsed = false,
  onToggleCollapse,
  isAuthenticated = true,
}: SidebarProps) {
  const getTitle = (conversation: Conversation) => {
    return conversation.title || 'New conversation';
  };

  return (
    <aside
      className={`${styles.sidebar} ${isCollapsed ? styles.collapsed : ''}`}
      aria-label="Conversations"
    >
      <div className={styles.brandBar}>
        {isCollapsed ? (
          <button
            type="button"
            className={styles.collapsedBrandButton}
            onClick={onToggleCollapse}
            aria-label="Open sidebar"
            title="Open sidebar"
          >
            <BrandMark className={styles.brandIcon} />
          </button>
        ) : (
          <>
            <div className={styles.brand}>
              <BrandMark className={styles.brandIcon} />
              <span className={styles.brandName}>Ben</span>
            </div>
            {onToggleCollapse && (
              <button
                type="button"
                className={styles.collapseButton}
                onClick={onToggleCollapse}
                aria-label="Close sidebar"
                title="Close sidebar"
              >
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.75"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <rect x="3" y="4" width="18" height="16" rx="3" />
                  <line x1="9" y1="4" x2="9" y2="20" />
                </svg>
              </button>
            )}
          </>
        )}
      </div>

      <div className={styles.actionsSection}>
        <button
          type="button"
          className={styles.navAction}
          onClick={onNewConversation}
          disabled={!isAuthenticated}
          aria-label="New chat"
          title={isAuthenticated ? 'New chat' : 'Sign in with Google to start a new chat'}
        >
          <svg
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
          >
            <line x1="12" y1="5" x2="12" y2="19" />
            <line x1="5" y1="12" x2="19" y2="12" />
          </svg>
          <span className={styles.navActionLabel}>New chat</span>
        </button>
      </div>

      <div className={styles.bodyContent}>
        <div className={styles.historyHeader}>
          <svg
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
          </svg>
          <span>Chats History</span>
        </div>

        <nav className={styles.list} aria-label="Conversation history">
          {!isAuthenticated ? (
            <div className={styles.emptyWrapper}>
              <EmptyState
                title="Sign in required"
                description="Sign in with Google to view your chats"
              />
            </div>
          ) : loading ? (
            <div className={styles.loading} aria-busy="true">
              <div className={styles.loadingItem} />
              <div className={styles.loadingItem} />
              <div className={styles.loadingItem} />
            </div>
          ) : conversations.length === 0 ? (
            <div className={styles.emptyWrapper}>
              <EmptyState title="No chats yet" description="Start a new chat to begin" />
            </div>
          ) : (
            <ul className={styles.conversationList} role="list">
              {conversations.map((conversation) => {
                const isActive = activeConversationId === conversation.id;
                return (
                  <li key={conversation.id} className={styles.listItem}>
                    <div
                      role="button"
                      tabIndex={0}
                      className={`${styles.conversationButton} ${isActive ? styles.active : ''}`}
                      onClick={() => onSelectConversation(conversation.id)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          onSelectConversation(conversation.id);
                        }
                      }}
                      aria-current={isActive ? 'page' : undefined}
                    >
                      <span
                        className={styles.conversationTitle}
                        title={conversation.title ?? undefined}
                      >
                        {getTitle(conversation)}
                      </span>
                      <button
                        type="button"
                        className={styles.deleteButton}
                        onClick={(e) => {
                          e.stopPropagation();
                          onDeleteConversation(conversation.id, e);
                        }}
                        aria-label={`Delete ${getTitle(conversation)}`}
                        title="Delete chat"
                      >
                        <svg
                          viewBox="0 0 24 24"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth="1.8"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        >
                          <polyline points="3 6 5 6 21 6" />
                          <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
                        </svg>
                      </button>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </nav>

        <div className={styles.footer}>
          <div className={styles.version}>LLM Studio · v1.0.0</div>
        </div>
      </div>
    </aside>
  );
}
