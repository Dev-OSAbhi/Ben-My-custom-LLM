import { useState, useCallback, useRef, useEffect } from 'react';
import { X } from 'lucide-react';
import { useAuth } from './hooks/useAuth';
import { useModels } from './hooks/useModels';
import { useConversations } from './hooks/useConversations';
import { useChat } from './hooks/useChat';
import { useTheme } from './hooks/useTheme';
import { Sidebar } from './components/Sidebar/Sidebar';
import { ChatHeader } from './components/ChatHeader/ChatHeader';
import { MessageList, type MessageListRef } from './components/MessageList/MessageList';
import { ChatComposer } from './components/ChatComposer/ChatComposer';
import { ErrorBanner } from './components/ErrorBanner/ErrorBanner';
import { AboutSection } from './components/AboutSection/AboutSection';
import { GenerationControls } from './components/GenerationControls/GenerationControls';
import { DEFAULT_GENERATION_PARAMS, type GenerationParams } from './types';
import styles from './App.module.css';

export function App() {
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>('');
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth <= 768 : false
  );
  const [showSettingsModal, setShowSettingsModal] = useState(false);
  const [generationParams, setGenerationParams] = useState<GenerationParams>(
    DEFAULT_GENERATION_PARAMS
  );

  const messageListRef = useRef<MessageListRef>(null);
  const { theme, toggleTheme } = useTheme();

  const {
    user,
    isAuthenticated,
    loading: authLoading,
    error: authError,
    signInWithGoogle,
    signOut,
    clearError: clearAuthError,
  } = useAuth();

  const {
    models,
    loading: modelsLoading,
    switchingModelId,
    error: modelsError,
    loadModel,
    unloadModel,
    clearError: clearModelsError,
  } = useModels();

  const {
    conversations,
    loading: conversationsLoading,
    error: conversationsError,
    deleteConversation,
    refresh: refetchConversations,
    clearError: clearConversationsError,
  } = useConversations({ autoLoad: isAuthenticated });

  useEffect(() => {
    if (!selectedModelId && models.length > 0) {
      const preferred = models.find((m) => m.is_active) || models[0];
      setSelectedModelId(preferred.model_id);
    }
  }, [models, selectedModelId]);

  const activeConv = activeConversationId
    ? conversations.find((c) => c.id === activeConversationId)
    : undefined;
  const effectiveModelId =
    (activeConversationId ? activeConv?.model_key : selectedModelId) ||
    selectedModelId ||
    models[0]?.model_id ||
    '';

  const handleConversationCreate = useCallback(
    (newConversationId: string) => {
      setActiveConversationId(newConversationId);
      refetchConversations();
    },
    [refetchConversations]
  );

  const handleMessageComplete = useCallback(() => {
    refetchConversations();
  }, [refetchConversations]);

  const {
    messages,
    isGenerating,
    isLoadingMessages,
    error: chatError,
    sendMessage,
    cancelGeneration,
    clearError: clearChatError,
    setMessages,
  } = useChat({
    model: effectiveModelId,
    conversationId: activeConversationId ?? undefined,
    onConversationCreate: handleConversationCreate,
    onMessageComplete: handleMessageComplete,
  });

  useEffect(() => {
    const mediaQuery = window.matchMedia?.('(max-width: 768px)');
    if (!mediaQuery) return;
    const handleResize = (event: MediaQueryListEvent) => {
      setIsSidebarCollapsed(event.matches);
    };
    mediaQuery.addEventListener('change', handleResize);
    return () => mediaQuery.removeEventListener('change', handleResize);
  }, []);

  useEffect(() => {
    if (!showSettingsModal) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setShowSettingsModal(false);
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [showSettingsModal]);

  const handleModelSelect = useCallback(
    async (modelId: string) => {
      if (modelId === selectedModelId) return;
      const previousModel = models.find((m) => m.model_id === selectedModelId);
      setSelectedModelId(modelId);
      try {
        if (previousModel?.loaded) {
          await unloadModel(previousModel.model_id).catch(() => {});
        }
        await loadModel(modelId);
      } catch {
        // Error surfaced in ErrorBanner
      }
    },
    [selectedModelId, models, unloadModel, loadModel]
  );

  const handleNewConversation = useCallback(() => {
    if (!isAuthenticated) return;
    setActiveConversationId(null);
    if (window.innerWidth <= 768) {
      setIsSidebarCollapsed(true);
    }
  }, [isAuthenticated]);

  const handleSelectConversation = useCallback(
    (id: string) => {
      if (!isAuthenticated) return;
      setActiveConversationId(id);
      if (window.innerWidth <= 768) {
        setIsSidebarCollapsed(true);
      }
    },
    [isAuthenticated]
  );

  const handleDeleteConversation = useCallback(
    async (id: string, event: React.MouseEvent) => {
      event.stopPropagation();
      if (!isAuthenticated) return;
      await deleteConversation(id);
      if (activeConversationId === id) {
        setActiveConversationId(null);
      }
    },
    [isAuthenticated, activeConversationId, deleteConversation]
  );

  const handleSendMessage = useCallback(
    async (message: string) => {
      if (!isAuthenticated || !effectiveModelId) return;
      await sendMessage(message, generationParams);
    },
    [isAuthenticated, effectiveModelId, sendMessage, generationParams]
  );

  const handleRegenerate = useCallback(
    async (messageId: string) => {
      if (!isAuthenticated || !effectiveModelId || isGenerating) return;
      const idx = messages.findIndex((m) => m.id === messageId);
      if (idx <= 0) return;
      for (let i = idx - 1; i >= 0; i--) {
        if (messages[i].role === 'user') {
          await sendMessage(messages[i].content, generationParams);
          return;
        }
      }
    },
    [isAuthenticated, effectiveModelId, isGenerating, messages, sendMessage, generationParams]
  );

  const handleSignOut = useCallback(() => {
    signOut();
    setActiveConversationId(null);
    setMessages([]);
  }, [signOut, setMessages]);

  const globalError =
    authError?.message || modelsError?.message || chatError?.message || conversationsError?.message || null;
  const dismissGlobalError = useCallback(() => {
    clearAuthError();
    clearModelsError();
    clearChatError();
    clearConversationsError();
  }, [clearAuthError, clearModelsError, clearChatError, clearConversationsError]);

  const showHomeScreen =
    !isAuthenticated ||
    !activeConversationId ||
    (messages.length === 0 && !isGenerating && !isLoadingMessages);
  const lastAssistant = [...messages].reverse().find((m) => m.role === 'assistant');

  if (modelsLoading && models.length === 0) {
    return (
      <div className={styles.loadingScreen}>
        <div className={styles.loadingSpinner} />
        <p>Loading models...</p>
      </div>
    );
  }

  return (
    <div className={styles.app}>
      {globalError && (
        <div className={styles.errorContainer}>
          <ErrorBanner message={globalError} onDismiss={dismissGlobalError} />
        </div>
      )}

      <div className={styles.layout}>
        {!isSidebarCollapsed && (
          <div
            className={styles.mobileBackdrop}
            onClick={() => setIsSidebarCollapsed(true)}
            aria-hidden="true"
          />
        )}

        <Sidebar
          conversations={isAuthenticated ? conversations : []}
          activeConversationId={isAuthenticated ? activeConversationId : null}
          onSelectConversation={handleSelectConversation}
          onNewConversation={handleNewConversation}
          onDeleteConversation={handleDeleteConversation}
          loading={conversationsLoading}
          isCollapsed={isSidebarCollapsed}
          onToggleCollapse={() => setIsSidebarCollapsed((prev) => !prev)}
          isAuthenticated={isAuthenticated}
        />

        <main className={styles.main}>
          <ChatHeader
            models={models}
            selectedModelId={effectiveModelId}
            onModelSelect={handleModelSelect}
            disabled={isGenerating}
            switchingModelId={switchingModelId}
            onOpenSidebar={() => setIsSidebarCollapsed(false)}
            onOpenSettings={() => setShowSettingsModal(true)}
            onToggleTheme={toggleTheme}
            theme={theme}
            isAuthenticated={isAuthenticated}
            user={user}
            authLoading={authLoading}
            onSignInWithGoogle={signInWithGoogle}
            onSignOut={handleSignOut}
          />

          {showHomeScreen ? (
            <div className={styles.homeContainer}>
              <div className={styles.homeHeroStage}>
                <div className={styles.homeInner}>
                  <h1 className={styles.heroTitle}>What can I help with?</h1>

                  <ChatComposer
                    variant="hero"
                    onSend={handleSendMessage}
                    onStop={cancelGeneration}
                    isGenerating={isGenerating}
                    disabled={!isAuthenticated || models.length === 0}
                    placeholder={
                      !isAuthenticated ? 'Sign in with Google to start chatting' : 'Ask anything'
                    }
                  />

                  {!isAuthenticated && (
                    <p className={styles.authNotice}>
                      Sign in with Google in the top right to send messages and view your chat history.
                    </p>
                  )}
                </div>
              </div>

              <AboutSection />
            </div>
          ) : (
            <>
              <div className={styles.chatArea}>
                {isLoadingMessages && messages.length === 0 ? (
                  <div className={styles.loadingScreen}>
                    <div className={styles.loadingSpinner} />
                    <p>Loading conversation...</p>
                  </div>
                ) : (
                  <MessageList
                    ref={messageListRef}
                    messages={messages}
                    streamingMessageId={
                      isGenerating ? messages.find((m) => m.status === 'streaming')?.id : null
                    }
                    onRegenerate={handleRegenerate}
                  />
                )}
              </div>

              <ChatComposer
                variant="docked"
                onSend={handleSendMessage}
                onStop={cancelGeneration}
                isGenerating={isGenerating}
                disabled={!isAuthenticated || models.length === 0}
                placeholder={
                  !isAuthenticated ? 'Sign in with Google to start chatting' : 'Ask anything'
                }
              />
            </>
          )}
        </main>
      </div>

      {showSettingsModal && (
        <div
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(0, 0, 0, 0.55)',
            backdropFilter: 'blur(4px)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 70,
            padding: '16px',
          }}
          onClick={() => setShowSettingsModal(false)}
          role="presentation"
        >
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="generation-settings-title"
            onClick={(e) => e.stopPropagation()}
            style={{
              width: '100%',
              maxWidth: '420px',
              background: 'var(--bg-card)',
              border: '1px solid var(--border)',
              borderRadius: 'var(--radius-lg)',
              boxShadow: 'var(--shadow-lg)',
              padding: '16px',
            }}
          >
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                marginBottom: '12px',
              }}
            >
              <h2
                id="generation-settings-title"
                style={{ fontSize: '15px', fontWeight: 600, color: 'var(--fg)' }}
              >
                Generation Settings
              </h2>
              <button
                type="button"
                onClick={() => setShowSettingsModal(false)}
                aria-label="Close generation settings"
                style={{
                  width: '28px',
                  height: '28px',
                  borderRadius: 'var(--radius-sm)',
                  display: 'inline-flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  color: 'var(--fg-muted)',
                }}
              >
                <X size={16} />
              </button>
            </div>
            <GenerationControls
              config={generationParams}
              onConfigChange={(partial) =>
                setGenerationParams((prev) => ({ ...prev, ...partial }))
              }
              promptTokens={lastAssistant?.prompt_tokens ?? undefined}
              completionTokens={lastAssistant?.completion_tokens ?? undefined}
              isGenerating={isGenerating}
            />
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
