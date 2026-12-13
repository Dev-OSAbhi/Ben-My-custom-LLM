import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import {
  EmptyState,
  ErrorBanner,
  ErrorBoundary,
  ChatHeader,
  ModelSelector,
  Sidebar,
  ChatMessage,
  ChatComposer,
} from '../components';
import { mockModels, mockConversations, mockMessages } from '../data/mock';

describe('Frontend Components', () => {
  it('renders EmptyState with optional action', () => {
    const onAction = vi.fn();
    render(
      <EmptyState
        title="No chats yet"
        description="Start a new chat to begin"
        actionLabel="New chat"
        onAction={onAction}
      />
    );
    expect(screen.getByText('No chats yet')).toBeInTheDocument();
    fireEvent.click(screen.getByText('New chat'));
    expect(onAction).toHaveBeenCalledTimes(1);
  });

  it('renders ErrorBanner and triggers dismiss', () => {
    const onDismiss = vi.fn();
    render(<ErrorBanner message="Model load failed" onDismiss={onDismiss} />);
    expect(screen.getByRole('alert')).toHaveTextContent('Model load failed');
    fireEvent.click(screen.getByLabelText('Dismiss error'));
    expect(onDismiss).toHaveBeenCalledTimes(1);
  });

  it('ErrorBoundary catches render errors', () => {
    const spy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const Broken = () => {
      throw new Error('Boom');
    };
    render(
      <ErrorBoundary>
        <Broken />
      </ErrorBoundary>
    );
    expect(screen.getByRole('alert')).toHaveTextContent('Boom');
    spy.mockRestore();
  });

  it('ChatHeader renders ModelSelector, settings, theme toggle, and Google sign-in/user menu', () => {
    const onSettings = vi.fn();
    const onTheme = vi.fn();
    const onGoogle = vi.fn();
    const onSignOut = vi.fn();
    const { rerender } = render(
      <ChatHeader
        models={mockModels}
        selectedModelId="gpt-instruct"
        onModelSelect={vi.fn()}
        onOpenSettings={onSettings}
        onToggleTheme={onTheme}
        theme="dark"
        isAuthenticated={false}
        onSignInWithGoogle={onGoogle}
      />
    );
    expect(screen.getByText('GPT Instruct (150M)')).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText('Generation settings'));
    expect(onSettings).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByLabelText('Switch to light theme'));
    expect(onTheme).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByLabelText('Sign in with Google'));
    expect(onGoogle).toHaveBeenCalledTimes(1);

    rerender(
      <ChatHeader
        models={mockModels}
        selectedModelId="gpt-instruct"
        onModelSelect={vi.fn()}
        isAuthenticated={true}
        user={{ id: 'u1', name: 'Abhinav', email: 'a@example.com' }}
        onSignOut={onSignOut}
      />
    );
    expect(screen.getByText('Abhinav')).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText('Sign out'));
    expect(onSignOut).toHaveBeenCalledTimes(1);
  });

  it('ModelSelector opens dropdown and selects model', () => {
    const onSelect = vi.fn();
    render(
      <ModelSelector
        models={mockModels}
        selectedModelId="gpt-instruct"
        onSelect={onSelect}
        placement="down"
      />
    );
    fireEvent.click(screen.getByLabelText('Select model'));
    expect(screen.getByRole('listbox')).toBeInTheDocument();
    fireEvent.click(screen.getByText('GPT Base (150M)'));
    expect(onSelect).toHaveBeenCalledWith('gpt-base');
  });

  it('Sidebar lists conversations and supports new chat and delete', () => {
    const onSelect = vi.fn();
    const onDelete = vi.fn();
    const onNew = vi.fn();
    render(
      <Sidebar
        conversations={mockConversations}
        activeConversationId="conv-1"
        onSelectConversation={onSelect}
        onNewConversation={onNew}
        onDeleteConversation={onDelete}
      />
    );
    expect(screen.getByText('Binary search explanation')).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText('New chat'));
    expect(onNew).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByLabelText('Delete Binary search explanation'));
    expect(onDelete).toHaveBeenCalledTimes(1);
  });

  it('Sidebar hides conversations and disables new chat when unauthenticated', () => {
    render(
      <Sidebar
        conversations={mockConversations}
        activeConversationId="conv-1"
        onSelectConversation={vi.fn()}
        onNewConversation={vi.fn()}
        onDeleteConversation={vi.fn()}
        isAuthenticated={false}
      />
    );
    expect(screen.queryByText('Binary search explanation')).toBeNull();
    expect(screen.getByText('Sign in required')).toBeInTheDocument();
    expect(screen.getByLabelText('New chat')).toBeDisabled();
  });

  it('ChatMessage escapes HTML (XSS protection) and exposes regenerate', () => {
    const onRegenerate = vi.fn();
    const unsafeMsg = {
      ...mockMessages['conv-1'][1],
      content: 'Safe **bold** <script>alert("xss")</script>',
    };
    const { container } = render(
      <ChatMessage message={unsafeMsg} onRegenerate={onRegenerate} />
    );
    expect(container.querySelector('script')).toBeNull();
    expect(container.innerHTML).toContain('&lt;script&gt;');
    fireEvent.click(screen.getByLabelText('Regenerate response'));
    expect(onRegenerate).toHaveBeenCalledWith(unsafeMsg.id);
  });

  it('ChatComposer sends messages and shows Stop button while generating', () => {
    const onSend = vi.fn();
    const onStop = vi.fn();
    const { rerender } = render(
      <ChatComposer onSend={onSend} onStop={onStop} isGenerating={false} variant="hero" />
    );
    const input = screen.getByLabelText('Message input');
    fireEvent.change(input, { target: { value: 'Hello Transformer' } });
    fireEvent.click(screen.getByLabelText('Send message'));
    expect(onSend).toHaveBeenCalledWith('Hello Transformer');

    rerender(<ChatComposer onSend={onSend} onStop={onStop} isGenerating={true} variant="docked" />);
    const stopBtn = screen.getByLabelText('Stop generation');
    fireEvent.click(stopBtn);
    expect(onStop).toHaveBeenCalledTimes(1);
  });
});
