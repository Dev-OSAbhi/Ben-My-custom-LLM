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

## 2. Prepare Pretraining Data (`openbmb/UltraChat`) & Train BPE Tokenizer

From `openbmb/UltraChat` on Hugging Face (streaming slice for local or Kaggle GPU):

```bash
python scripts/prepare_pretraining.py \
  --output-dir data \
  --dataset openbmb/UltraChat \
  --split train \
  --max-samples 50000 \
  --vocab-size 16000 \
  --block-size 2048 \
  --tokenizer-dir artifacts/tokenizer
```

Or from local text/JSONL files:

```bash
python scripts/prepare_pretraining.py \
  --input-path path/to/corpus_dir \
  --output-dir data \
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

Prepare multi-turn ChatML instruction examples (`instruct_train.jsonl`, `instruct_val.jsonl`) from a disjoint `openbmb/UltraChat` slice (skipping the pretraining examples via `--offset`):

```bash
python scripts/prepare_instruction.py \
  --output-dir data \
  --dataset openbmb/UltraChat \
  --split train \
  --offset 50000 \
  --max-samples 10000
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

## 6. Run Local Scripts on a Kaggle GPU (From Your Laptop)

Kaggle does not expose a direct remote PyTorch device or built-in SSH server, so the cleanest way to run local scripts on Kaggle's free GPU is the official Kaggle CLI (`kaggle kernels push`) via [scripts/run_on_kaggle.py](../scripts/run_on_kaggle.py):

1. Create an API token from **Kaggle → Account → Settings → API → Create New Token** (gives a `KGAT_...` token or `kaggle.json`) and save it locally:
   ```bash
   mkdir -p ~/.kaggle
   printf '%s\n' "KGAT_your_token_here" > ~/.kaggle/access_token
   chmod 600 ~/.kaggle/access_token
   ```
   *(Alternatively, set `export KAGGLE_API_TOKEN="KGAT_your_token_here"`, or save legacy `kaggle.json` to `~/.kaggle/kaggle.json`.)*
2. Verify everything works on a Kaggle GPU with a fast debug run (bundles your local `models/`, `scripts/`, and `tests/` and executes on Kaggle `NvidiaTeslaT4`):
   ```bash
   python scripts/run_on_kaggle.py --stage debug --accelerator NvidiaTeslaT4 --wait
   ```
3. Run `openbmb/UltraChat` prep + 150M base pretraining (`7,000` steps ≈ `918M` tokens, ~15–20 hours on Kaggle T4 across two ~9h sessions using checkpoint resume) + evaluation + checkpoint export:
   ```bash
   python scripts/run_on_kaggle.py \
     --stage all \
     --accelerator NvidiaTeslaT4 \
     --max-pretrain-samples 500000 \
     --wait
   ```
   *(If a single Kaggle session hits its 9–12h limit, download `checkpoint_latest.pt` or run `--stage custom --command "python scripts/pretrain.py --resume artifacts/gpt-base/checkpoint_latest.pt"` to finish remaining steps.)*
4. Or run any custom command from your laptop on Kaggle GPU:
   ```bash
   python scripts/run_on_kaggle.py --stage custom --command "python scripts/pretrain.py --debug" --wait
   ```

For manual notebook execution in Kaggle's web UI, you can also import [scripts/kaggle_train.ipynb](../scripts/kaggle_train.ipynb).
