#!/usr/bin/env python
"""Evaluation script for LLM Studio."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.evaluation.evaluate_qa import main as qa_main
from models.evaluation.perplexity import main as perplexity_main
from models.evaluation.sample_prompts import main as sample_main


def main():
    parser = argparse.ArgumentParser(description="Evaluate model")
    parser.add_argument(
        "task",
        choices=["perplexity", "qa", "sample"],
        help="Evaluation task",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="artifacts/gpt-instruct/model.pt",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default="artifacts/tokenizer",
        help="Path to tokenizer",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="models/configs/gpt_instruct_150m.yaml",
        help="Path to model config",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/eval",
        help="Directory containing evaluation data",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=1000,
        help="Maximum number of samples to evaluate",
    )
    args = parser.parse_args()

    import sys
    if args.task == "perplexity":
        sys.argv = [
            "perplexity",
            "--model-path", args.model_path,
            "--tokenizer-path", args.tokenizer_path,
            "--config", args.config,
            "--data-dir", args.data_dir,
            "--output-dir", args.output_dir,
            "--batch-size", str(args.batch_size),
            "--max-samples", str(args.max_samples),
        ]
        perplexity_main()
    elif args.task == "qa":
        sys.argv = [
            "qa",
            "--model-path", args.model_path,
            "--tokenizer-path", args.tokenizer_path,
            "--config", args.config,
            "--data-dir", args.data_dir,
            "--output-dir", args.output_dir,
            "--batch-size", str(args.batch_size),
            "--max-samples", str(args.max_samples),
        ]
        qa_main()
    elif args.task == "sample":
        sys.argv = [
            "sample",
            "--model-path", args.model_path,
            "--tokenizer-path", args.tokenizer_path,
            "--config", args.config,
            "--output-dir", args.output_dir,
        ]
        sample_main()


if __name__ == "__main__":
    main()
