// Models hook for managing model state and single-GPU loading lifecycle

import { useState, useEffect, useCallback } from 'react';
import { api } from '../services/api';
import type { Model } from '../types';

export interface UseModelsReturn {
  models: Model[];
  loading: boolean;
  switchingModelId: string | null;
  error: Error | null;
  selectedModel: Model | null;
  selectModel: (modelId: string) => void;
  loadModel: (modelId: string) => Promise<void>;
  unloadModel: (modelId: string) => Promise<void>;
  refreshModels: () => Promise<void>;
  clearError: () => void;
}

interface UseModelsOptions {
  autoLoad?: boolean;
}

export function useModels(
  initialModelId?: string,
  options: UseModelsOptions = {}
): UseModelsReturn {
  const autoLoad = options.autoLoad ?? true;
  const [models, setModels] = useState<Model[]>([]);
  const [loading, setLoading] = useState(autoLoad);
  const [switchingModelId, setSwitchingModelId] = useState<string | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [selectedModel, setSelectedModel] = useState<Model | null>(null);

  const clearError = useCallback(() => setError(null), []);

  const fetchModels = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const response = await api.getModels();
      setModels(response.models);

      if (response.models.length > 0) {
        setSelectedModel((prev) => {
          if (prev && response.models.some((m) => m.model_id === prev.model_id)) {
            return response.models.find((m) => m.model_id === prev.model_id) || prev;
          }
          if (initialModelId) {
            return response.models.find((m) => m.model_id === initialModelId) || response.models[0];
          }
          return response.models[0];
        });
      }
    } catch (err) {
      setError(err instanceof Error ? err : new Error('Failed to load models'));
    } finally {
      setLoading(false);
    }
  }, [initialModelId]);

  const selectModel = useCallback(
    (modelId: string) => {
      const model = models.find((m) => m.model_id === modelId);
      if (model) {
        setSelectedModel(model);
      }
    },
    [models]
  );

  const loadModel = useCallback(
    async (modelId: string) => {
      try {
        setSwitchingModelId(modelId);
        setError(null);
        await api.loadModel(modelId);
        setModels((prev) =>
          prev.map((m) => ({
            ...m,
            loaded: m.model_id === modelId,
          }))
        );
        setSelectedModel((prev) => {
          const target = models.find((m) => m.model_id === modelId) || prev;
          return target ? { ...target, loaded: true } : null;
        });
      } catch (err) {
        const errorObj = err instanceof Error ? err : new Error('Failed to load model');
        setError(errorObj);
        throw errorObj;
      } finally {
        setSwitchingModelId(null);
      }
    },
    [models]
  );

  const unloadModel = useCallback(async (modelId: string) => {
    try {
      setSwitchingModelId(modelId);
      setError(null);
      await api.unloadModel(modelId);
      setModels((prev) =>
        prev.map((m) => (m.model_id === modelId ? { ...m, loaded: false } : m))
      );
      setSelectedModel((prev) =>
        prev && prev.model_id === modelId ? { ...prev, loaded: false } : prev
      );
    } catch (err) {
      const errorObj = err instanceof Error ? err : new Error('Failed to unload model');
      setError(errorObj);
      throw errorObj;
    } finally {
      setSwitchingModelId(null);
    }
  }, []);

  const refreshModels = useCallback(async () => {
    await fetchModels();
  }, [fetchModels]);

  useEffect(() => {
    if (autoLoad) {
      fetchModels();
    } else {
      setModels([]);
      setSelectedModel(null);
      setError(null);
      setLoading(false);
    }
  }, [fetchModels, autoLoad]);

  return {
    models,
    loading,
    switchingModelId,
    error,
    selectedModel,
    selectModel,
    loadModel,
    unloadModel,
    refreshModels,
    clearError,
  };
}
