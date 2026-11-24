#!/usr/bin/env python
"""Fine-tuning script for LLM Studio."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.training.finetune import main as finetune_main


def main():
    parser = argparse.ArgumentParser(description="Fine-tune model on instruction data")
    parser.add_argument("--config", type=str, default="models/configs/instruction_tuning.yaml", help="Instruction tuning config")
    parser.add_argument("--model-config", type=str, default="models/configs/gpt_instruct_150m.yaml", help="Model config")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing instruct_train.jsonl and instruct_val.jsonl")
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer", help="Tokenizer directory")
    parser.add_argument("--base-model", type=str, default="artifacts/gpt-base/model.pt", help="Base model checkpoint")
    parser.add_argument("--output-dir", type=str, default="artifacts/gpt-instruct", help="Output checkpoint directory")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda or cpu)")
    parser.add_argument("--debug", action="store_true", help="Run in debug mode (tiny sanity test)")
    args = parser.parse_args()

    sys.argv = [
        "finetune",
        "--config", args.config,
        "--model-config", args.model_config,
        "--data-dir", args.data_dir,
        "--tokenizer-dir", args.tokenizer_dir,
        "--base-checkpoint", args.base_model,
        "--output-dir", args.output_dir,
    ]
    if args.resume:
        sys.argv.extend(["--resume", args.resume])
    if args.device:
        sys.argv.extend(["--device", args.device])
    if args.debug:
        sys.argv.append("--debug")

    finetune_main()


if __name__ == "__main__":
    main()
