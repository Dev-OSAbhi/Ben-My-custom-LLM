import type { Model } from '../../types/model';
import { ModelSelector } from '../ModelSelector/ModelSelector';
import styles from './ChatHeader.module.css';

interface ChatHeaderProps {
  models: Model[];
  selectedModelId: string;
  onModelSelect: (modelId: string) => void;
  disabled?: boolean;
}

export function ChatHeader({
  models,
  selectedModelId,
  onModelSelect,
  disabled,
}: ChatHeaderProps) {
  return (
    <header className={styles.header}>
      <div className={styles.left}>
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
