import type { Model } from '../../types/model';
import { ModelSelector } from '../ModelSelector/ModelSelector';
import { BrandMark } from '../Sidebar/Sidebar';
import styles from './ChatHeader.module.css';

interface ChatHeaderProps {
  models: Model[];
  selectedModelId: string;
  onModelSelect: (modelId: string) => void;
  disabled?: boolean;
  onOpenSidebar?: () => void;
}

export function ChatHeader({
  models,
  selectedModelId,
  onModelSelect,
  disabled,
  onOpenSidebar,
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
          placement="down"
        />
      </div>
    </header>
  );
}
