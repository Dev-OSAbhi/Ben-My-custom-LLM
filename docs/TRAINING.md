# Training Guide (Local & Kaggle GPU)

## 1. Prerequisites

```bash
pip install -r models/requirements.txt
python scripts/count_parameters.py --config models/configs/gpt_base_150m.yaml
pytest tests/ -v
```

Verify a tiny model can overfit a synthetic batch before starting any full run:

```bash
python scripts/pretrain.py --debug --output-dir /tmp/debug_base
```

## 2. Prepare Pretraining Data & Train BPE Tokenizer

From local text/JSONL files:

```bash
python scripts/prepare_pretraining.py \
  --input-path path/to/corpus_dir \
  --output-dir data \
  --vocab-size 16000 \
  --block-size 2048 \
  --tokenizer-dir artifacts/tokenizer
```

Or from a Hugging Face Wikipedia slice (e.g., on Kaggle):

```bash
python scripts/prepare_pretraining.py \
  --output-dir data \
  --language en \
  --date 20231101 \
  --max-samples 50000 \
  --vocab-size 16000 \
  --block-size 2048 \
  --tokenizer-dir artifacts/tokenizer
```

Documents are cleaned, deduplicated by SHA-256 hash, and split into `train` / `val` / `test` **before** tokenizer training so evaluation splits never leak into vocabulary merges.

## 3. Pretrain Base Model (`gpt-base`)

```bash
python scripts/pretrain.py \
  --config models/configs/pretraining.yaml \
  --model-config models/configs/gpt_base_150m.yaml \
  --data-dir data \
  --tokenizer-dir artifacts/tokenizer \
  --output-dir artifacts/gpt-base
```

To resume an interrupted run:

```bash
python scripts/pretrain.py --resume artifacts/gpt-base/checkpoint_latest.pt
```

## 4. Instruction Fine-Tuning (`gpt-instruct`)

Prepare ChatML instruction examples (`instruct_train.jsonl`, `instruct_val.jsonl`):

```bash
python scripts/prepare_instruction.py \
  --output-dir data \
  --num-synthetic 1000
```

Run supervised fine-tuning with assistant-only loss masking:

```bash
python scripts/finetune.py \
  --config models/configs/instruction_tuning.yaml \
  --model-config models/configs/gpt_instruct_150m.yaml \
  --data-dir data \
  --tokenizer-dir artifacts/tokenizer \
  --base-model artifacts/gpt-base/model.pt \
  --output-dir artifacts/gpt-instruct
```

## 5. Evaluate & Export Serving Artifacts

```bash
python scripts/evaluate.py perplexity --model-path artifacts/gpt-base/model.pt --data-dir data
python scripts/evaluate.py qa --model-path artifacts/gpt-instruct/model.pt --tokenizer-path artifacts/tokenizer
python scripts/evaluate.py sample --model-path artifacts/gpt-instruct/model.pt --tokenizer-path artifacts/tokenizer
```

Strip optimizer state and register checkpoints into `artifacts/model_registry.json`:

```bash
python scripts/convert_checkpoint.py \
  --input artifacts/gpt-base/checkpoint_best.pt \
  --output artifacts/gpt-base/model.pt \
  --model-id gpt-base \
  --training-stage pretrained

python scripts/convert_checkpoint.py \
  --input artifacts/gpt-instruct/checkpoint_best.pt \
  --output artifacts/gpt-instruct/model.pt \
  --model-id gpt-instruct \
  --training-stage instruction_tuned \
  --base-model-id gpt-base
```

For Kaggle execution, use the ready-to-run template notebook at [scripts/kaggle_train.ipynb](../scripts/kaggle_train.ipynb).
