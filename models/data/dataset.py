"""Dataset classes for pretraining and instruction tuning."""

import os
import json
import torch
from torch.utils.data import Dataset, IterableDataset
from typing import List, Optional, Iterator, Dict, Any
import numpy as np
from pathlib import Path


class PretrainingDataset(Dataset):
    """
    Dataset for pretraining (next-token prediction).

    Loads tokenized data from memory-mapped binary files for efficiency.
    """

    def __init__(
        self,
        data_path: str,
        block_size: int,
        split: str = "train",
    ):
        """
        Args:
            data_path: Path to .bin file (memory-mapped token array)
            block_size: Sequence length (context length)
            split: "train" or "val"
        """
        self.data_path = data_path
        self.block_size = block_size
        self.split = split

        # Load memory-mapped array
        self.data = np.memmap(data_path, dtype=np.uint16, mode="r")
        self.data_len = len(self.data)

        # Calculate number of samples
        # Each sample is block_size tokens, targets are shifted by 1
        self.num_samples = (self.data_len - 1) // block_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Get block of tokens
        start = idx * self.block_size
        end = start + self.block_size + 1  # +1 for target shift

        if end > self.data_len:
            # Wrap around or pad (shouldn't happen with proper indexing)
            chunk = np.zeros(self.block_size + 1, dtype=np.uint16)
            valid_len = self.data_len - start
            chunk[:valid_len] = self.data[start:]
        else:
            chunk = self.data[start:end]

        # Input and target (shifted by 1)
        x = torch.from_numpy(chunk[:-1].astype(np.int64))
        y = torch.from_numpy(chunk[1:].astype(np.int64))

        return {"input_ids": x, "labels": y}


class PretrainingIterableDataset(IterableDataset):
    """
    Iterable dataset for pretraining (streaming).

    Useful for very large datasets that don't fit in memory.
    """

    def __init__(
        self,
        data_paths: List[str],
        block_size: int,
        buffer_size: int = 10000,
        seed: int = 42,
    ):
        """
        Args:
            data_paths: List of paths to .bin files
            block_size: Sequence length
            buffer_size: Shuffle buffer size
            seed: Random seed
        """
        self.data_paths = data_paths
        self.block_size = block_size
        self.buffer_size = buffer_size
        self.seed = seed

        # Load all data arrays
        self.data_arrays = [
            np.memmap(p, dtype=np.uint16, mode="r") for p in data_paths
        ]
        self.total_tokens = sum(len(arr) for arr in self.data_arrays)

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        # Simple implementation: iterate through files sequentially
        # For true shuffling, would need a more complex buffer
        np.random.seed(self.seed)

        for arr in self.data_arrays:
            data_len = len(arr)
            num_blocks = (data_len - 1) // self.block_size

            # Create shuffled indices
            indices = np.random.permutation(num_blocks)

            for idx in indices:
                start = idx * self.block_size
                end = start + self.block_size + 1

                chunk = arr[start:end]

                x = torch.from_numpy(chunk[:-1].astype(np.int64))
                y = torch.from_numpy(chunk[1:].astype(np.int64))

                yield {"input_ids": x, "labels": y}


class InstructionDataset(Dataset):
    """
    Dataset for instruction fine-tuning.

    Loads formatted conversations from JSONL files.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_length: int = 2048,
        chat_template: str = "chatml",
        mask_user: bool = True,
        add_eos: bool = True,
    ):
        """
        Args:
            data_path: Path to JSONL file with conversations
            tokenizer: Tokenizer instance
            max_length: Maximum sequence length
            chat_template: Chat template name
            mask_user: Whether to mask user tokens in loss
            add_eos: Whether to add EOS token
        """
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.chat_template = chat_template
        self.mask_user = mask_user
        self.add_eos = add_eos

        # Load data
        self.examples = self._load_data()

    def _load_data(self) -> List[Dict[str, Any]]:
        """Load examples from JSONL file."""
        examples = []
        with open(self.data_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ex = json.loads(line)
                    examples.append(ex)
                except json.JSONDecodeError:
                    continue
        return examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        example = self.examples[idx]

        # Format conversation
        if "messages" in example:
            # Chat format: {"messages": [{"role": "...", "content": "..."}, ...]}
            messages = example["messages"]
        elif "conversations" in example:
            # Alternative format
            messages = example["conversations"]
        elif "text" in example:
            # Raw text
            text = example["text"]
            return self._tokenize_text(text)
        else:
            raise ValueError(f"Unknown example format: {example.keys()}")

        # Apply chat template
        from models.tokenizer import apply_chat_template
        text = apply_chat_template(
            messages,
            template=self.chat_template,
            add_generation_prompt=False,
        )

        # Tokenize
        return self._tokenize_text(text)

    def _tokenize_text(self, text: str) -> Dict[str, torch.Tensor]:
        """Tokenize text and create shifted next-token labels with optional masking."""
        ids = self.tokenizer.encode(
            text,
            add_special_tokens=False,
            return_tensors=None,
        )
        full_ids = torch.tensor(ids, dtype=torch.long)

        # Keep up to max_length + 1 tokens so input_ids and shifted labels have length max_length
        if len(full_ids) > self.max_length + 1:
            full_ids = full_ids[: self.max_length + 1]

        raw_labels = full_ids.clone()
        if self.mask_user and self.chat_template == "chatml":
            raw_labels = self._mask_user_tokens(full_ids, raw_labels)

        # Shift by 1 for causal next-token prediction
        if len(full_ids) < 2:
            pad_id = self.tokenizer.pad_token_id
            full_ids = torch.cat([full_ids, torch.full((2 - len(full_ids),), pad_id, dtype=torch.long)])
            raw_labels = torch.cat([raw_labels, torch.full((2 - len(raw_labels),), -100, dtype=torch.long)])

        input_ids = full_ids[:-1]
        labels = raw_labels[1:]

        # Pad to max_length
        if len(input_ids) < self.max_length:
            pad_len = self.max_length - len(input_ids)
            input_ids = torch.cat([
                input_ids,
                torch.full((pad_len,), self.tokenizer.pad_token_id, dtype=torch.long),
            ])
            labels = torch.cat([
                labels,
                torch.full((pad_len,), -100, dtype=torch.long),
            ])

        return {
            "input_ids": input_ids,
            "labels": labels,
        }

    def _mask_user_tokens(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Mask system and user message tokens in labels for CHATML format.

        Only assistant response content and its closing <|endoftext|> token
        contribute to the cross-entropy loss.
        """
        system_token_id = self.tokenizer.system_token_id
        user_token_id = self.tokenizer.user_token_id
        assistant_token_id = self.tokenizer.assistant_token_id
        end_token_id = self.tokenizer.eos_token_id

        masked_labels = labels.clone()
        in_assistant_response = False

        for i, token_id in enumerate(input_ids.tolist()):
            if token_id in (system_token_id, user_token_id):
                in_assistant_response = False
                masked_labels[i] = -100
            elif token_id == assistant_token_id:
                # Mask the <|assistant|> header token itself; unmasked tokens start right after it
                masked_labels[i] = -100
                in_assistant_response = True
            elif token_id == end_token_id:
                if not in_assistant_response:
                    masked_labels[i] = -100
                # Keep assistant's closing <|endoftext|> unmasked so model learns to stop
                in_assistant_response = False
            elif not in_assistant_response:
                masked_labels[i] = -100

        return masked_labels


class PackedDataset(Dataset):
    """
    Packed dataset that concatenates multiple documents.

    Efficiently packs sequences to maximize GPU utilization.
    """

    def __init__(
        self,
        data_paths: List[str],
        block_size: int,
        eos_token_id: int,
    ):
        self.data_paths = data_paths
        self.block_size = block_size
        self.eos_token_id = eos_token_id

        # Load and concatenate all data
        chunks: List[np.memmap] = []
        for path in data_paths:
            arr = np.memmap(path, dtype=np.uint16, mode="r")
            chunks.append(arr)

        self.data: np.ndarray = np.concatenate(chunks)
        self.data_len = len(self.data)

        # Add EOS tokens between documents (already in data)
        self.num_samples = (self.data_len - 1) // block_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start = idx * self.block_size
        end = start + self.block_size + 1

        chunk = self.data[start:end]

        x = torch.from_numpy(chunk[:-1].astype(np.int64))
        y = torch.from_numpy(chunk[1:].astype(np.int64))

        return {"input_ids": x, "labels": y}


def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = True,
    **kwargs,
) -> torch.utils.data.DataLoader:
    """Create a DataLoader with standard settings."""
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        **kwargs,
    )