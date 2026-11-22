#!/usr/bin/env python
"""Prepare instruction fine-tuning data in ChatML JSONL format."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.data.prepare_instruction import main

if __name__ == "__main__":
    main()
