#!/usr/bin/env python3
"""Pretraining entrypoint for GPT model."""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

import torch
import yaml
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from models.architecture import ModelConfig
from models.data import PretrainingDataset, create_dataloader
from models.training import Trainer, TrainingConfig


class _SyntheticBatchDataset(Dataset):
    """Tiny deterministic dataset used for --debug single-batch overfit checks."""

    def __init__(self, vocab_size: int, seq_len: int, num_samples: int = 16):
        g = torch.Generator().manual_seed(42)
        pattern = torch.randint(0, vocab_size, (seq_len + 1,), generator=g)
        self.samples = [pattern.clone() for _ in range(num_samples)]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        seq = self.samples[idx]
        return {"input_ids": seq[:-1], "labels": seq[1:]}


def _build_training_kwargs(
    train_yaml: Dict[str, Any],
    model_yaml: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge pretraining YAML and model-config training section into TrainingConfig kwargs."""
    merged: Dict[str, Any] = {}
    merged.update(model_yaml.get("training", {}))
    merged.update(train_yaml.get("training", {}))

    opt = train_yaml.get("optimizer", {})
    if "lr" in opt:
        merged["learning_rate"] = float(opt["lr"])
    if "min_lr" in opt:
        merged["min_lr"] = float(opt["min_lr"])
    if "weight_decay" in opt:
        merged["weight_decay"] = float(opt["weight_decay"])
    if "betas" in opt:
        merged["betas"] = tuple(opt["betas"])
    if "eps" in opt:
        merged["eps"] = float(opt["eps"])
    if "name" in opt:
        merged["optimizer"] = opt["name"]

    sched = train_yaml.get("scheduler", {})
    if "name" in sched:
        merged["scheduler"] = sched["name"]
    if "warmup_steps" in sched:
        merged["warmup_steps"] = int(sched["warmup_steps"])
    if "max_steps" in sched:
        merged["max_steps"] = int(sched["max_steps"])

    ev = train_yaml.get("eval", {})
    if "interval" in ev:
        merged["eval_interval"] = int(ev["interval"])
    if "steps" in ev:
        merged["eval_steps"] = int(ev["steps"])

    log_cfg = train_yaml.get("logging", {})
    if "interval" in log_cfg:
        merged["log_interval"] = int(log_cfg["interval"])
    if "log_dir" in log_cfg:
        merged["log_dir"] = log_cfg["log_dir"]

    ckpt = train_yaml.get("checkpoint", {})
    if "interval" in ckpt:
        merged["save_interval"] = int(ckpt["interval"])
    if "keep_last_n" in ckpt:
        merged["keep_last_n"] = int(ckpt["keep_last_n"])
    if "keep_best_n" in ckpt:
        merged["keep_best_n"] = int(ckpt["keep_best_n"])
    if "save_dir" in ckpt:
        merged["save_dir"] = ckpt["save_dir"]

    sys_cfg = train_yaml.get("system", {})
    for key in ("device", "dtype", "tf32", "cudnn_benchmark"):
        if key in sys_cfg:
            merged[key] = sys_cfg[key]

    valid_fields = set(TrainingConfig.__dataclass_fields__.keys())
    filtered = {k: v for k, v in merged.items() if k in valid_fields}
    # Normalize numeric types that YAML might parse as strings (e.g. 3e-4)
    for float_key in ("learning_rate", "min_lr", "weight_decay", "eps", "grad_clip"):
        if float_key in filtered and filtered[float_key] is not None:
            filtered[float_key] = float(filtered[float_key])
    return filtered


def run_debug_overfit(output_dir: str, log_dir: str, seed: int = 42):
    """Run a fast synthetic single-batch overfit sanity test."""
    print("Running pretraining --debug sanity check (tiny model overfit)...")
    model_cfg = ModelConfig(
        name="gpt_debug_tiny",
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
        max_steps=25,
        learning_rate=3e-3,
        min_lr=1e-4,
        warmup_steps=3,
        precision="bf16" if device == "cuda" else "fp32",
        dtype="bfloat16" if device == "cuda" else "float32",
        device=device,
        eval_interval=10,
        eval_steps=2,
        log_interval=5,
        save_interval=25,
        save_dir=output_dir,
        log_dir=log_dir,
        seed=seed,
        train_dataloader=loader,
        val_dataloader=loader,
    )
    trainer = Trainer(cfg)
    trainer.train()
    first_loss = trainer.metrics.step_metrics[0].train_loss
    last_loss = trainer.metrics.step_metrics[-1].train_loss
    print(f"Debug overfit loss: {first_loss:.4f} -> {last_loss:.4f}")
    trainer.model.save_inference_model(str(Path(output_dir) / "model.pt"))


def main():
    parser = argparse.ArgumentParser(description="Pretrain GPT model")
    parser.add_argument("--config", type=str, default="models/configs/pretraining.yaml", help="Pretraining YAML")
    parser.add_argument("--model-config", type=str, default="models/configs/gpt_base_150m.yaml", help="Model config YAML")
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory containing train.bin / val.bin")
    parser.add_argument("--train-data", type=str, default=None, help="Explicit train .bin path")
    parser.add_argument("--val-data", type=str, default=None, help="Explicit val .bin path")
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer", help="Tokenizer directory")
    parser.add_argument("--output-dir", type=str, default="artifacts/gpt-base", help="Output checkpoint directory")
    parser.add_argument("--log-dir", type=str, default="logs/pretrain", help="Log directory")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda or cpu)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--debug", action="store_true", help="Run tiny single-batch overfit sanity test")
    args = parser.parse_args()

    if args.debug:
        run_debug_overfit(args.output_dir, args.log_dir, seed=args.seed)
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

    train_path = args.train_data or str(Path(args.data_dir) / "train.bin")
    val_path = args.val_data or str(Path(args.data_dir) / "val.bin")

    print(f"Loading pretraining datasets from {train_path} and {val_path}...")
    train_dataset = PretrainingDataset(train_path, block_size=model_config.context_length, split="train")
    val_dataset = PretrainingDataset(val_path, block_size=model_config.context_length, split="val")

    num_workers = int(model_yaml.get("training", {}).get("dataloader_num_workers", 2))
    pin_memory = torch.cuda.is_available()
    batch_size = int(training_kwargs.get("batch_size", 4))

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

    trainer.train()

    inference_path = Path(args.output_dir) / "model.pt"
    trainer.model.save_inference_model(str(inference_path))
    print(f"Saved lightweight inference artifact to {inference_path}")


if __name__ == "__main__":
    main()
