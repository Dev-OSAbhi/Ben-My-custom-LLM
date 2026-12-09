import { SlidersHorizontal, Sun, Moon } from 'lucide-react';
import type { Model } from '../../types';
import { ModelSelector } from '../ModelSelector/ModelSelector';
import { BrandMark } from '../Sidebar/Sidebar';
import styles from './ChatHeader.module.css';

interface ChatHeaderProps {
  models: Model[];
  selectedModelId: string;
  onModelSelect: (modelId: string) => void;
  disabled?: boolean;
  switchingModelId?: string | null;
  onOpenSidebar?: () => void;
  onOpenSettings?: () => void;
  onToggleTheme?: () => void;
  theme?: 'dark' | 'light';
}

export function ChatHeader({
  models,
  selectedModelId,
  onModelSelect,
  disabled,
  switchingModelId,
  onOpenSidebar,
  onOpenSettings,
  onToggleTheme,
  theme = 'dark',
}: ChatHeaderProps) {
  return (
    <header className={styles.header}>
      <div className={styles.left}>
        {onOpenSidebar && (
          <button
            type="button"
            className={`${styles.iconButton} ${styles.mobileSidebarButton}`}
            onClick={onOpenSidebar}
            aria-label="Open sidebar"
            title="Open sidebar"
          >
            <BrandMark />
          </button>
        )}
        <ModelSelector
          models={models}
          selectedModelId={selectedModelId}
          onSelect={onModelSelect}
          disabled={disabled}
          switchingModelId={switchingModelId}
          placement="down"
        />
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
        {onOpenSettings && (
          <button
            type="button"
            className={styles.iconButton}
            onClick={onOpenSettings}
            aria-label="Generation settings"
            title="Generation settings"
          >
            <SlidersHorizontal size={16} />
          </button>
        )}
        {onToggleTheme && (
          <button
            type="button"
            className={styles.iconButton}
            onClick={onToggleTheme}
            aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
            title={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
          >
            {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
          </button>
        )}
      </div>
    </header>
  );
}
