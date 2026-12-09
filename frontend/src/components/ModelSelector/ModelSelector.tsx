import { useState, useRef, useEffect } from 'react';
import type { Model } from '../../types';
import styles from './ModelSelector.module.css';

interface ModelSelectorProps {
  models: Model[];
  selectedModelId: string;
  onSelect: (modelId: string) => void;
  disabled?: boolean;
  switchingModelId?: string | null;
  placement?: 'up' | 'down';
}

export function ModelSelector({
  models,
  selectedModelId,
  onSelect,
  disabled,
  switchingModelId = null,
  placement = 'up',
}: ModelSelectorProps) {
  const [isOpen, setIsOpen] = useState(false);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const dropdownRef = useRef<HTMLDivElement>(null);

  const selectedModel = models.find((m) => m.model_id === selectedModelId);

  useEffect(() => {
    function handleClickOutside(event: MouseEvent) {
      if (triggerRef.current?.contains(event.target as Node)) return;
      if (dropdownRef.current?.contains(event.target as Node)) return;
      setIsOpen(false);
    }

    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const handleKeyDown = (event: React.KeyboardEvent) => {
    switch (event.key) {
      case 'Escape':
        setIsOpen(false);
        triggerRef.current?.focus();
        break;
      case 'ArrowDown': {
        event.preventDefault();
        if (!isOpen) {
          setIsOpen(true);
          setHoveredId(selectedModelId || models[0]?.model_id || null);
        } else if (models.length > 0) {
          const idx = models.findIndex((m) => m.model_id === hoveredId);
          const nextIdx = (idx + 1) % models.length;
          setHoveredId(models[nextIdx].model_id);
        }
        break;
      }
      case 'ArrowUp': {
        event.preventDefault();
        if (isOpen && models.length > 0) {
          const idx = models.findIndex((m) => m.model_id === hoveredId);
          const prevIdx = (idx - 1 + models.length) % models.length;
          setHoveredId(models[prevIdx].model_id);
        }
        break;
      }
      case 'Enter':
      case ' ':
        if (isOpen && hoveredId) {
          event.preventDefault();
          onSelect(hoveredId);
          setIsOpen(false);
        }
        break;
    }
  };

  const handleOptionKeyDown = (event: React.KeyboardEvent, modelId: string) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      onSelect(modelId);
      setIsOpen(false);
    }
  };

  if (models.length === 0) {
    return (
      <button type="button" className={`${styles.trigger} ${styles.empty}`} disabled>
        <span className={styles.placeholder}>No models</span>
      </button>
    );
  }

  return (
    <div className={styles.container} onKeyDown={handleKeyDown}>
      <button
        ref={triggerRef}
        type="button"
        className={`${styles.trigger} ${isOpen ? styles.open : ''} ${disabled ? styles.disabled : ''}`}
        onClick={() => !disabled && setIsOpen((prev) => !prev)}
        disabled={disabled}
        aria-haspopup="listbox"
        aria-expanded={isOpen}
        aria-label="Select model"
      >
        <span className={styles.modelInfo}>
          <span className={styles.modelName}>
            {switchingModelId
              ? 'Loading model...'
              : selectedModel?.display_name || 'Select model'}
          </span>
        </span>
        <svg
          className={`${styles.chevron} ${isOpen ? styles.rotated : ''}`}
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <polyline points="6 9 12 15 18 9" />
        </svg>
      </button>

      {isOpen && (
        <div
          ref={dropdownRef}
          className={`${styles.dropdown} ${placement === 'down' ? styles.dropdownDown : ''}`}
          role="listbox"
          aria-label="Available models"
        >
          {models.map((model) => (
            <button
              key={model.model_id}
              type="button"
              className={`${styles.option} ${model.model_id === selectedModelId ? styles.selected : ''} ${model.model_id === hoveredId ? styles.hovered : ''} ${!model.is_active ? styles.unavailable : ''}`}
              onClick={() => {
                if (model.is_active) {
                  onSelect(model.model_id);
                  setIsOpen(false);
                }
              }}
              onKeyDown={(e) => handleOptionKeyDown(e, model.model_id)}
              onMouseEnter={() => setHoveredId(model.model_id)}
              onMouseLeave={() => setHoveredId(null)}
              disabled={!model.is_active}
              role="option"
              aria-selected={model.model_id === selectedModelId}
            >
              <div className={styles.optionContent}>
                <span className={styles.optionName}>{model.display_name}</span>
                {model.parameter_count > 1e6 && (
                  <span className={styles.optionParamCount}>
                    {(model.parameter_count / 1e6).toFixed(0)}M params ·{' '}
                    {model.training_stage === 'instruction_tuned' ? 'Instruct' : 'Base'}
                    {model.loaded ? ' · Loaded' : ''}
                  </span>
                )}
              </div>
              {model.model_id === selectedModelId && (
                <svg
                  className={styles.checkIcon}
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <polyline points="20 6 9 17 4 12" />
                </svg>
              )}
              {!model.is_active && <span className={styles.unavailableLabel}>Unavailable</span>}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
