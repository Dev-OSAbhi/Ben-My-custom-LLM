// Auth hook for Google OAuth + JWT session management

import { useState, useEffect, useCallback } from 'react';
import { api } from '../services/api';
import type { AuthUser } from '../types';

export interface UseAuthReturn {
  user: AuthUser | null;
  isAuthenticated: boolean;
  loading: boolean;
  error: Error | null;
  signInWithGoogle: () => Promise<void>;
  signOut: () => void;
  clearError: () => void;
}

export function useAuth(): UseAuthReturn {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<Error | null>(null);

  const clearError = useCallback(() => setError(null), []);

  useEffect(() => {
    let active = true;

    const bootstrapSession = async () => {
      try {
        if (typeof window !== 'undefined') {
          const searchParams = new URLSearchParams(window.location.search);
          const hashParams = new URLSearchParams(window.location.hash.replace(/^#/, ''));
          const callbackToken = hashParams.get('token') || searchParams.get('token');
          const callbackError = hashParams.get('auth_error') || searchParams.get('auth_error');

          if (callbackError) {
            setError(new Error(callbackError));
          }
          if (callbackToken) {
            api.setAuthToken(callbackToken);
          }
          if (callbackToken || callbackError) {
            window.history.replaceState({}, document.title, window.location.pathname);
          }
        }

        const token = api.getAuthToken?.();
        if (!token) {
          if (active) {
            setUser(null);
            setLoading(false);
          }
          return;
        }

        const me = await api.getAuthMe();
        if (!active) return;

        if (me.authenticated && me.user) {
          setUser({
            id: me.user.sub || 'user',
            email: me.user.email,
            name: me.user.name,
            picture: me.user.picture,
          });
        } else {
          api.clearAuthToken?.();
          setUser(null);
        }
      } catch (err) {
        api.clearAuthToken?.();
        if (active) {
          setUser(null);
          setError(err instanceof Error ? err : new Error('Session validation failed'));
        }
      } finally {
        if (active) {
          setLoading(false);
        }
      }
    };

    bootstrapSession();
    return () => {
      active = false;
    };
  }, []);

  const signInWithGoogle = useCallback(async () => {
    setError(null);
    const loginUrl = api.getGoogleLoginUrl?.() || '/api/auth/google/login';
    try {
      const probe = await fetch(loginUrl, { method: 'GET', redirect: 'manual' });
      if (probe.type === 'opaqueredirect' || probe.status === 200 || (probe.status >= 300 && probe.status < 400)) {
        window.location.assign(loginUrl);
        return;
      }
      let message = 'Google OAuth backend sign-in is not configured yet.';
      try {
        const body = (await probe.json()) as { detail?: string };
        if (body.detail && probe.status !== 404) {
          message = body.detail;
        }
      } catch {
        // Keep helpful default message when /api/auth/google/login isn't wired yet
      }
      setError(new Error(message));
    } catch {
      setError(new Error('Unable to reach Google OAuth sign-in service.'));
    }
  }, []);

  const signOut = useCallback(() => {
    api.clearAuthToken?.();
    setUser(null);
    setError(null);
  }, []);

  return {
    user,
    isAuthenticated: user !== null,
    loading,
    error,
    signInWithGoogle,
    signOut,
    clearError,
  };
}
