#!/usr/bin/env python
"""Train BPE tokenizer on openbmb/UltraChat or local corpus data."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.tokenizer.train_tokenizer import train_tokenizer


def main():
    parser = argparse.ArgumentParser(description="Train BPE tokenizer")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/pretraining",
        help="Directory containing training data",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/tokenizer",
        help="Output directory for tokenizer",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=16000,
        help="Vocabulary size",
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=2,
        help="Minimum frequency for tokens",
    )
    args = parser.parse_args()

    train_tokenizer(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )


if __name__ == "__main__":
    main()
