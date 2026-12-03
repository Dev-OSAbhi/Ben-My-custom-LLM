import { useState, useCallback, useRef, useEffect } from 'react';
import { useModels } from './hooks/useModels';
import { useConversations, useConversation } from './hooks/useConversations';
import { useChat } from './hooks/useChat';
import { Sidebar } from './components/Sidebar/Sidebar';
import { ChatHeader } from './components/ChatHeader/ChatHeader';
import { MessageList } from './components/MessageList/MessageList';
import { ChatComposer } from './components/ChatComposer/ChatComposer';
import { ErrorBanner } from './components/ErrorBanner/ErrorBanner';
import { AboutSection } from './components/AboutSection/AboutSection';
import { defaultGenerationConfig } from './services/api';
import styles from './App.module.css';

function App() {
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>('');
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth <= 768 : false
  );
  const [globalError, setGlobalError] = useState<string | null>(null);

  const messageListRef = useRef<any>(null);
  const pendingUserMessageRef = useRef<string | null>(null);

  const { models, loading: modelsLoading, error: modelsError } = useModels();
  const {
    conversations,
    loading: conversationsLoading,
    refetch: refetchConversations,
    createConversation,
    deleteConversation,
  } = useConversations();
  const {
    conversation,
    messages,
    loading: conversationLoading,
    addMessage,
    updateMessage,
  } = useConversation(activeConversationId);

  // Initialize selected model once models load
  useEffect(() => {
    if (!selectedModelId && models.length > 0) {
      const preferred = models.find((m) => m.is_active) || models[0];
      setSelectedModelId(preferred.model_id);
    }
  }, [models, selectedModelId]);

  const effectiveModelId =
    (activeConversationId ? conversation?.model_key : selectedModelId) ||
    selectedModelId ||
    models[0]?.model_id ||
    '';

  const { sendMessage, stopGeneration, isGenerating, error: chatError } = useChat({
    model: effectiveModelId,
    generationConfig: defaultGenerationConfig,
    onConversationCreate: (newConversationId) => {
      setActiveConversationId(newConversationId);
      refetchConversations();
    },
  });

  useEffect(() => {
    if (modelsError) setGlobalError(modelsError);
    else if (chatError) setGlobalError(chatError);
    else setGlobalError(null);
  }, [modelsError, chatError]);

  useEffect(() => {
    const mediaQuery = window.matchMedia('(max-width: 768px)');
    const handleResize = (event: MediaQueryListEvent) => {
      setIsSidebarCollapsed(event.matches);
    };
    mediaQuery.addEventListener('change', handleResize);
    return () => mediaQuery.removeEventListener('change', handleResize);
  }, []);

  const handleModelSelect = useCallback((modelId: string) => {
    setSelectedModelId(modelId);
  }, []);

  const handleNewConversation = useCallback(() => {
    pendingUserMessageRef.current = null;
    setActiveConversationId(null);
    if (window.innerWidth <= 768) {
      setIsSidebarCollapsed(true);
    }
  }, []);

  const handleSelectConversation = useCallback((id: string) => {
    setActiveConversationId(id);
    pendingUserMessageRef.current = null;
    if (window.innerWidth <= 768) {
      setIsSidebarCollapsed(true);
    }
  }, []);

  const handleDeleteConversation = useCallback(
    async (id: string, event: React.MouseEvent) => {
      event.stopPropagation();
      await deleteConversation(id);
      if (activeConversationId === id) {
        setActiveConversationId(null);
      }
    },
    [activeConversationId, deleteConversation]
  );

  const handleSendMessage = useCallback(
    async (message: string) => {
      if (!activeConversationId) {
        const title = message.length > 48 ? `${message.slice(0, 48).trim()}...` : message;
        pendingUserMessageRef.current = message;
        const newConversation = await createConversation(title, effectiveModelId);
        setActiveConversationId(newConversation.id);
        return;
      }

      sendMessage(
        message,
        activeConversationId,
        addMessage,
        (msg) => {
          addMessage(msg);
          return msg.id;
        },
        updateMessage
      );
    },
    [activeConversationId, createConversation, effectiveModelId, sendMessage, addMessage, updateMessage]
  );

  useEffect(() => {
    if (pendingUserMessageRef.current && activeConversationId && !conversationLoading) {
      const message = pendingUserMessageRef.current;
      pendingUserMessageRef.current = null;
      sendMessage(
        message,
        activeConversationId,
        addMessage,
        (msg) => {
          addMessage(msg);
          return msg.id;
        },
        updateMessage
      );
    }
  }, [activeConversationId, conversationLoading, sendMessage, addMessage, updateMessage]);

  const handleStopGeneration = useCallback(() => {
    stopGeneration();
  }, [stopGeneration]);

  const showHomeScreen = !activeConversationId || (messages.length === 0 && !isGenerating);

  if (modelsLoading) {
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
          <ErrorBanner message={globalError} onDismiss={() => setGlobalError(null)} />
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
          conversations={conversations}
          activeConversationId={activeConversationId}
          onSelectConversation={handleSelectConversation}
          onNewConversation={handleNewConversation}
          onDeleteConversation={handleDeleteConversation}
          loading={conversationsLoading}
          isCollapsed={isSidebarCollapsed}
          onToggleCollapse={() => setIsSidebarCollapsed((prev) => !prev)}
        />

        <main className={styles.main}>
          <ChatHeader
            models={models}
            selectedModelId={effectiveModelId}
            onModelSelect={handleModelSelect}
            disabled={isGenerating}
            onOpenSidebar={() => setIsSidebarCollapsed(false)}
          />

          {showHomeScreen ? (
            <div className={styles.homeContainer}>
              <div className={styles.homeHeroStage}>
                <div className={styles.homeInner}>
                  <h1 className={styles.heroTitle}>What can I help with?</h1>

                  <ChatComposer
                    variant="hero"
                    onSend={handleSendMessage}
                    onStop={handleStopGeneration}
                    isGenerating={isGenerating}
                    disabled={models.length === 0}
                    placeholder="Ask anything"
                  />
                </div>
              </div>

              <AboutSection />
            </div>
          ) : (
            <>
              <div className={styles.chatArea}>
                <MessageList
                  ref={messageListRef}
                  messages={messages}
                  streamingMessageId={isGenerating ? messages.find((m) => m.status === 'streaming')?.id : null}
                />
              </div>

              <ChatComposer
                variant="docked"
                onSend={handleSendMessage}
                onStop={handleStopGeneration}
                isGenerating={isGenerating}
                disabled={models.length === 0}
                placeholder="Ask anything"
              />
            </>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
