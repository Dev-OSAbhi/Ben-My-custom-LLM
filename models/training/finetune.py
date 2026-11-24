#!/usr/bin/env python3
"""Instruction fine-tuning entrypoint for GPT model."""

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from models.architecture import ModelConfig
from models.data import InstructionDataset, create_dataloader
from models.tokenizer import Tokenizer
from models.training import Trainer, TrainingConfig
from models.training.pretrain import _build_training_kwargs, _SyntheticBatchDataset


def run_debug_finetune(output_dir: str, log_dir: str, seed: int = 42):
    """Run a tiny synthetic instruction-tuning sanity check."""
    print("Running finetune --debug sanity check...")
    model_cfg = ModelConfig(
        name="gpt_instruct_debug_tiny",
        vocab_size=256,
        context_length=64,
        n_layers=2,
        d_model=64,
        n_heads=4,
        head_dim=16,
        intermediate_size=128,
    )
    ds = _SyntheticBatchDataset(vocab_size=model_cfg.vocab_size, seq_len=32, num_samples=8)
    loader = create_dataloader(ds, batch_size=2, shuffle=False, num_workers=0, pin_memory=False, drop_last=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = TrainingConfig(
        model_config=model_cfg,
        batch_size=2,
        gradient_accumulation_steps=1,
        max_steps=15,
        learning_rate=1e-3,
        min_lr=1e-4,
        warmup_steps=2,
        precision="bf16" if device == "cuda" else "fp32",
        dtype="bfloat16" if device == "cuda" else "float32",
        device=device,
        eval_interval=5,
        eval_steps=2,
        log_interval=5,
        save_interval=15,
        save_dir=output_dir,
        log_dir=log_dir,
        seed=seed,
        train_dataloader=loader,
        val_dataloader=loader,
    )
    trainer = Trainer(cfg)
    trainer.train()
    trainer.model.save_inference_model(str(Path(output_dir) / "model.pt"))


def main():
    parser = argparse.ArgumentParser(description="Fine-tune GPT model on instruction data")
    parser.add_argument("--config", type=str, default="models/configs/instruction_tuning.yaml", help="Finetune YAML")
    parser.add_argument("--model-config", type=str, default="models/configs/gpt_instruct_150m.yaml", help="Model YAML")
    parser.add_argument("--base-checkpoint", "--base-model", dest="base_checkpoint", type=str, default="artifacts/gpt-base/model.pt", help="Base model checkpoint")
    parser.add_argument("--data-dir", type=str, default="data", help="Instruction data directory")
    parser.add_argument("--train-data", type=str, default=None, help="Explicit instruct_train.jsonl path")
    parser.add_argument("--val-data", type=str, default=None, help="Explicit instruct_val.jsonl path")
    parser.add_argument("--tokenizer", "--tokenizer-dir", dest="tokenizer_dir", type=str, default="artifacts/tokenizer", help="Tokenizer path")
    parser.add_argument("--output-dir", type=str, default="artifacts/gpt-instruct", help="Output directory")
    parser.add_argument("--log-dir", type=str, default="logs/finetune", help="Log directory")
    parser.add_argument("--resume", type=str, default=None, help="Resume fine-tuning checkpoint")
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda or cpu)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--debug", action="store_true", help="Run tiny debug fine-tuning check")
    args = parser.parse_args()

    if args.debug:
        run_debug_finetune(args.output_dir, args.log_dir, seed=args.seed)
        return

    with open(args.config, "r") as f:
        train_yaml = yaml.safe_load(f) or {}

    with open(args.model_config, "r") as f:
        model_yaml = yaml.safe_load(f) or {}

    model_config = ModelConfig.from_yaml(args.model_config)
    training_kwargs = _build_training_kwargs(train_yaml, model_yaml)
    training_kwargs["save_dir"] = args.output_dir
    training_kwargs["log_dir"] = args.log_dir
    training_kwargs["seed"] = args.seed
    if args.device:
        training_kwargs["device"] = args.device

    tokenizer = Tokenizer.from_pretrained(args.tokenizer_dir)
    data_cfg = train_yaml.get("data", {})
    chat_template = data_cfg.get("chat_template", "chatml")
    mask_user = train_yaml.get("training", {}).get("loss_masking", "assistant_only") == "assistant_only"

    train_path = args.train_data or str(Path(args.data_dir) / "instruct_train.jsonl")
    val_path = args.val_data or str(Path(args.data_dir) / "instruct_val.jsonl")

    train_dataset = InstructionDataset(
        data_path=train_path,
        tokenizer=tokenizer,
        max_length=model_config.context_length,
        chat_template=chat_template,
        mask_user=mask_user,
    )
    val_dataset = InstructionDataset(
        data_path=val_path,
        tokenizer=tokenizer,
        max_length=model_config.context_length,
        chat_template=chat_template,
        mask_user=mask_user,
    )

    num_workers = int(model_yaml.get("training", {}).get("dataloader_num_workers", 2))
    pin_memory = torch.cuda.is_available()
    batch_size = int(training_kwargs.get("batch_size", 2))

    train_dataloader = create_dataloader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=True,
    )
    val_dataloader = create_dataloader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=False,
    )

    config = TrainingConfig(
        model_config=model_config,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        **training_kwargs,
    )
    trainer = Trainer(config)

    if args.resume:
        trainer.load_checkpoint(args.resume)
    elif Path(args.base_checkpoint).exists():
        print(f"Initializing weights from base checkpoint: {args.base_checkpoint}")
        ckpt = torch.load(args.base_checkpoint, map_location=trainer.device, weights_only=False)
        state = ckpt["model"] if "model" in ckpt else ckpt
        trainer.model.load_state_dict(state, strict=True)
        trainer.step = 0
        trainer.epoch = 0
        trainer.best_val_loss = float("inf")
    else:
        raise FileNotFoundError(f"Base checkpoint not found: {args.base_checkpoint}")

    trainer.train()

    inference_path = Path(args.output_dir) / "model.pt"
    trainer.model.save_inference_model(str(inference_path))
    print(f"Saved lightweight inference artifact to {inference_path}")


if __name__ == "__main__":
    main()
