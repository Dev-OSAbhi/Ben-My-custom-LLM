import type { GenerationParams } from '../../types';
import styles from './GenerationControls.module.css';

interface GenerationControlsProps {
  config: GenerationParams;
  onConfigChange: (config: Partial<GenerationParams>) => void;
  promptTokens?: number;
  completionTokens?: number;
  isGenerating?: boolean;
}

export function GenerationControls({
  config,
  onConfigChange,
  promptTokens,
  completionTokens,
  isGenerating,
}: GenerationControlsProps) {
  return (
    <div className={styles.container}>
      <div className={styles.section}>
        <h3 className={styles.sectionTitle}>Generation Parameters</h3>
        <div className={styles.controls}>
          <div className={styles.control}>
            <label htmlFor="gc-temperature" className={styles.label}>
              Temperature
            </label>
            <div className={styles.sliderWrapper}>
              <input
                type="range"
                id="gc-temperature"
                className={styles.slider}
                min="0"
                max="2"
                step="0.1"
                value={config.temperature}
                onChange={(e) => onConfigChange({ temperature: parseFloat(e.target.value) })}
                disabled={isGenerating}
              />
              <span className={styles.sliderValue}>{config.temperature.toFixed(1)}</span>
            </div>
          </div>

          <div className={styles.control}>
            <label htmlFor="gc-maxTokens" className={styles.label}>
              Max new tokens
            </label>
            <div className={styles.sliderWrapper}>
              <input
                type="range"
                id="gc-maxTokens"
                className={styles.slider}
                min="16"
                max="2048"
                step="16"
                value={config.max_new_tokens}
                onChange={(e) =>
                  onConfigChange({ max_new_tokens: parseInt(e.target.value, 10) || 256 })
                }
                disabled={isGenerating}
              />
              <span className={styles.sliderValue}>{config.max_new_tokens}</span>
            </div>
          </div>

          <div className={styles.control}>
            <label htmlFor="gc-topP" className={styles.label}>
              Top-p
            </label>
            <div className={styles.sliderWrapper}>
              <input
                type="range"
                id="gc-topP"
                className={styles.slider}
                min="0.05"
                max="1"
                step="0.05"
                value={config.top_p}
                onChange={(e) => onConfigChange({ top_p: parseFloat(e.target.value) })}
                disabled={isGenerating}
              />
              <span className={styles.sliderValue}>{config.top_p.toFixed(2)}</span>
            </div>
          </div>

          <div className={styles.control}>
            <label htmlFor="gc-topK" className={styles.label}>
              Top-k
            </label>
            <div className={styles.sliderWrapper}>
              <input
                type="range"
                id="gc-topK"
                className={styles.slider}
                min="0"
                max="100"
                step="1"
                value={config.top_k}
                onChange={(e) => onConfigChange({ top_k: parseInt(e.target.value, 10) || 0 })}
                disabled={isGenerating}
              />
              <span className={styles.sliderValue}>{config.top_k}</span>
            </div>
          </div>

          <div className={styles.control}>
            <label htmlFor="gc-repPenalty" className={styles.label}>
              Repetition penalty
            </label>
            <div className={styles.sliderWrapper}>
              <input
                type="range"
                id="gc-repPenalty"
                className={styles.slider}
                min="1"
                max="2"
                step="0.05"
                value={config.repetition_penalty}
                onChange={(e) =>
                  onConfigChange({ repetition_penalty: parseFloat(e.target.value) })
                }
                disabled={isGenerating}
              />
              <span className={styles.sliderValue}>{config.repetition_penalty.toFixed(2)}</span>
            </div>
          </div>
        </div>
      </div>

      {(promptTokens !== undefined || completionTokens !== undefined) && (
        <div className={styles.section}>
          <h3 className={styles.sectionTitle}>Last Response Tokens</h3>
          <div className={styles.tokenStats}>
            {promptTokens !== undefined && (
              <div className={styles.tokenStat}>
                <span className={styles.tokenLabel}>Prompt</span>
                <span className={styles.tokenValue}>{promptTokens}</span>
              </div>
            )}
            {completionTokens !== undefined && (
              <div className={styles.tokenStat}>
                <span className={styles.tokenLabel}>Completion</span>
                <span className={styles.tokenValue}>{completionTokens}</span>
              </div>
            )}
            {promptTokens !== undefined && completionTokens !== undefined && (
              <div className={styles.tokenStat}>
                <span className={styles.tokenLabel}>Total</span>
                <span className={styles.tokenValue}>{promptTokens + completionTokens}</span>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
