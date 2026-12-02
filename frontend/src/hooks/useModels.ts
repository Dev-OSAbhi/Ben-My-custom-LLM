import { useState, useEffect, useCallback } from 'react';
import { api } from '../services/api';
import type { Model } from '../types/model';
import { mockModels } from '../data/mock';

export function useModels() {
  const [models, setModels] = useState<Model[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const fetchModels = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const response = await api.listModels();
      setModels(response.models);
    } catch (err) {
      // Fall back to mock data when backend is not available
      console.warn('Backend unavailable, using mock models:', err);
      setModels(mockModels);
      setError(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchModels();
  }, [fetchModels]);

  return { models, loading, error, refetch: fetchModels };
}