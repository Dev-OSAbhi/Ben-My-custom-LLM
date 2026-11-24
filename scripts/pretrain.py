#!/usr/bin/env python
"""Pretraining script for LLM Studio."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.training.pretrain import main as pretrain_main


def main():
    parser = argparse.ArgumentParser(description="Pretrain model on corpus")
    parser.add_argument("--config", type=str, default="models/configs/pretraining.yaml", help="Pretraining config")
    parser.add_argument("--model-config", type=str, default="models/configs/gpt_base_150m.yaml", help="Model config")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing train.bin and val.bin")
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer", help="Tokenizer directory")
    parser.add_argument("--output-dir", type=str, default="artifacts/gpt-base", help="Output checkpoint directory")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda or cpu)")
    parser.add_argument("--debug", action="store_true", help="Run in debug mode (tiny batch overfit)")
    args = parser.parse_args()

    sys.argv = [
        "pretrain",
        "--config", args.config,
        "--model-config", args.model_config,
        "--data-dir", args.data_dir,
        "--tokenizer-dir", args.tokenizer_dir,
        "--output-dir", args.output_dir,
    ]
    if args.resume:
        sys.argv.extend(["--resume", args.resume])
    if args.device:
        sys.argv.extend(["--device", args.device])
    if args.debug:
        sys.argv.append("--debug")

    pretrain_main()


if __name__ == "__main__":
    main()
