#!/usr/bin/env python
"""Prepare pretraining corpus (openbmb/UltraChat or local files) and train/val/test splits."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.data.prepare_pretraining import main

if __name__ == "__main__":
    main()
