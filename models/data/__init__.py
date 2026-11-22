"""Data module for pretraining and instruction tuning."""

from .dataset import (
    PretrainingDataset,
    PretrainingIterableDataset,
    InstructionDataset,
    PackedDataset,
    create_dataloader,
)
from .prepare_pretraining import (
    download_wikipedia,
    extract_text_from_wikipedia,
    train_tokenizer,
    tokenize_and_save,
    split_train_val,
    prepare_instruction_data,
)
from .prepare_instruction import (
    create_synthetic_qa,
    load_existing_qa,
    format_for_training,
    split_data,
)

__all__ = [
    # Datasets
    "PretrainingDataset",
    "PretrainingIterableDataset",
    "InstructionDataset",
    "PackedDataset",
    "create_dataloader",
    # Pretraining prep
    "download_wikipedia",
    "extract_text_from_wikipedia",
    "train_tokenizer",
    "tokenize_and_save",
    "split_train_val",
    "prepare_instruction_data",
    # Instruction prep
    "create_synthetic_qa",
    "load_existing_qa",
    "format_for_training",
    "split_data",
]