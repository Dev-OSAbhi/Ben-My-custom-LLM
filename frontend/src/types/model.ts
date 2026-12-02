export interface Model {
  model_id: string;
  display_name: string;
  description: string;
  architecture: string;
  parameter_count: number;
  checkpoint_path: string;
  tokenizer_path: string;
  context_length: number;
  dtype: string;
  training_stage: 'base' | 'instruction_tuned';
  base_model_id?: string;
  version: string;
  is_active: boolean;
  status?: 'loaded' | 'loading' | 'unavailable';
}

export interface ModelListResponse {
  models: Model[];
}

export interface ModelDetailResponse extends Model {
  created_at: string;
}