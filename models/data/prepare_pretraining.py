"""Data preparation for pretraining on openbmb/UltraChat or raw text corpora."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

try:
    from datasets import Dataset, load_dataset
    HF_DATASETS_AVAILABLE = True
except ImportError:
    HF_DATASETS_AVAILABLE = False


def _format_ultrachat_turns(turns: object) -> str:
    """Join multi-turn UltraChat dialogue list into a clean document string."""
    if not isinstance(turns, list):
        return ""
    cleaned_turns = [str(turn).strip() for turn in turns if turn is not None and str(turn).strip()]
    return "\n\n".join(cleaned_turns)


def download_ultrachat(
    output_dir: str,
    dataset_name: str = "openbmb/UltraChat",
    split: str = "train",
    max_samples: Optional[int] = None,
    offset: int = 0,
) -> str:
    """Download openbmb/UltraChat (or a streamed slice) and save it to disk."""
    if not HF_DATASETS_AVAILABLE:
        raise ImportError("datasets library required. Install with: pip install datasets")

    safe_name = dataset_name.replace("/", "_")
    output_path = Path(output_dir) / f"{safe_name}_{split}"
    output_path.mkdir(parents=True, exist_ok=True)
    saved_path = output_path / "dataset"

    if max_samples is not None or offset > 0:
        print(
            f"Streaming {dataset_name} (split={split}, offset={offset}, max_samples={max_samples})..."
        )
        stream = load_dataset(dataset_name, split=split, streaming=True)
        if offset > 0:
            stream = stream.skip(offset)
        if max_samples is not None:
            stream = stream.take(max_samples)
        records = list(stream)
        dataset = Dataset.from_list(records)
    else:
        print(f"Downloading {dataset_name} (split={split})...")
        dataset = load_dataset(
            dataset_name,
            split=split,
            cache_dir=str(output_path / "cache"),
        )

    dataset.save_to_disk(str(saved_path))
    return str(saved_path)


def extract_text_from_ultrachat(dataset_path: str) -> Iterator[str]:
    """Yield dialogue documents from a saved openbmb/UltraChat Hugging Face dataset."""
    if not HF_DATASETS_AVAILABLE:
        raise ImportError("datasets library required")

    dataset = Dataset.load_from_disk(dataset_path)
    for example in dataset:
        text = ""
        if "data" in example and example["data"]:
            text = _format_ultrachat_turns(example["data"])
        elif "messages" in example and example["messages"]:
            turns = [
                m.get("content", "")
                for m in example["messages"]
                if isinstance(m, dict) and m.get("content")
            ]
            text = _format_ultrachat_turns(turns)
        elif "text" in example and example["text"]:
            text = str(example["text"])

        if text and len(text.strip()) > 100:
            yield text


def extract_text_from_files(input_path: Path) -> Iterator[str]:
    """Yield cleaned documents from a local .txt/.jsonl file or directory."""
    if input_path.is_file():
        files = [input_path]
    else:
        files = sorted(p for p in input_path.rglob("*") if p.is_file() and p.suffix in {".txt", ".jsonl"})

    for fp in files:
        if fp.suffix == ".txt":
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            for doc in content.split("\n\n"):
                if doc.strip():
                    yield doc
        elif fp.suffix == ".jsonl":
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    text = obj.get("text") or obj.get("content") or ""
                    if text:
                        yield str(text)


def clean_text(text: str) -> str:
    """Normalize whitespace and strip non-printable control characters."""
    text = " ".join(text.split())
    text = "".join(c for c in text if c == "\n" or c == "\t" or ord(c) >= 32)
    return text.strip()


def filter_text(text: str, min_length: int = 100, max_length: int = 100000) -> bool:
    """Filter text by character length."""
    return min_length <= len(text) <= max_length


def deduplicate_texts(texts: Iterator[str], min_length: int = 100, max_length: int = 100000) -> List[str]:
    """Clean, filter, and exact-deduplicate documents before splitting."""
    seen_hashes = set()
    unique_docs: List[str] = []
    for raw in texts:
        cleaned = clean_text(raw)
        if not filter_text(cleaned, min_length=min_length, max_length=max_length):
            continue
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        if digest not in seen_hashes:
            seen_hashes.add(digest)
            unique_docs.append(cleaned)
    return unique_docs


def split_documents(
    docs: List[str],
    val_ratio: float = 0.01,
    test_ratio: float = 0.01,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """Split documents deterministically into train/val/test without leakage."""
    rng = random.Random(seed)
    shuffled = list(docs)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_test = max(1, int(n * test_ratio)) if n >= 10 and test_ratio > 0 else 0
    n_val = max(1, int(n * val_ratio)) if n >= 3 and val_ratio > 0 else 0
    if n_val + n_test >= n:
        n_test = 0
        n_val = min(1, max(0, n - 1))

    test_docs = shuffled[:n_test]
    val_docs = shuffled[n_test : n_test + n_val]
    train_docs = shuffled[n_test + n_val :]
    return train_docs, val_docs, test_docs


def _append_tokens(tokens: List[int], output_path: str):
    """Append uint16 tokens to a binary file in O(chunk) time."""
    if not tokens:
        return
    arr = np.asarray(tokens, dtype=np.uint16)
    with open(output_path, "ab") as f:
        arr.tofile(f)


def _count_tokens(file_path: str) -> int:
    """Count uint16 tokens in binary file."""
    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        return 0
    arr = np.memmap(file_path, dtype=np.uint16, mode="r")
    return len(arr)


def tokenize_and_save(
    texts: Iterator[str],
    tokenizer_path: str,
    output_path: str,
    block_size: int = 2048,
    chunk_size: int = 1000,
    min_length: int = 100,
    max_length: int = 100000,
    apply_filter: bool = True,
) -> Tuple[int, int]:
    """Tokenize documents with EOS boundaries and write a uint16 .bin file."""
    from models.tokenizer import Tokenizer

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if os.path.exists(output_path):
        os.remove(output_path)

    tokenizer = Tokenizer.from_pretrained(tokenizer_path)
    eos_id = tokenizer.eos_token_id

    buffer: List[int] = []
    num_docs = 0

    for text in tqdm(texts, desc=f"Tokenizing -> {Path(output_path).name}"):
        cleaned = clean_text(text)
        if apply_filter and not filter_text(cleaned, min_length=min_length, max_length=max_length):
            continue

        tokens = tokenizer.encode(cleaned, add_special_tokens=False)
        tokens.append(eos_id)
        buffer.extend(tokens)
        num_docs += 1

        if len(buffer) >= chunk_size * block_size:
            _append_tokens(buffer, output_path)
            buffer.clear()

    if buffer:
        _append_tokens(buffer, output_path)

    total_tokens = _count_tokens(output_path)
    print(f"Saved {total_tokens:,} tokens from {num_docs} documents to {output_path}")
    return total_tokens, num_docs


def prepare_pretraining_corpus(
    docs: List[str],
    output_dir: Path,
    tokenizer_path: Optional[Path] = None,
    vocab_size: int = 16000,
    block_size: int = 2048,
    val_ratio: float = 0.01,
    test_ratio: float = 0.01,
    seed: int = 42,
    min_length: int = 100,
    source_name: str = "local",
) -> Dict[str, object]:
    """End-to-end leakage-free pretraining data preparation pipeline."""
    from models.tokenizer.train_tokenizer import train_tokenizer

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    unique_docs = deduplicate_texts(iter(docs), min_length=min_length)
    train_docs, val_docs, test_docs = split_documents(
        unique_docs, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )

    tok_dir = Path(tokenizer_path) if tokenizer_path else output_dir / "tokenizer"
    if not (tok_dir / "tokenizer.json").exists():
        # Fit tokenizer ONLY on training partition to prevent evaluation leakage
        train_tokenizer(
            texts=iter(train_docs),
            output_dir=tok_dir,
            vocab_size=vocab_size,
            show_progress=False,
        )

    train_bin = output_dir / "train.bin"
    val_bin = output_dir / "val.bin"
    test_bin = output_dir / "test.bin"

    train_tokens, n_train = tokenize_and_save(
        iter(train_docs), str(tok_dir), str(train_bin), block_size=block_size, apply_filter=False
    )
    val_tokens, n_val = tokenize_and_save(
        iter(val_docs), str(tok_dir), str(val_bin), block_size=block_size, apply_filter=False
    )
    test_tokens, n_test = (0, 0)
    if test_docs:
        test_tokens, n_test = tokenize_and_save(
            iter(test_docs), str(tok_dir), str(test_bin), block_size=block_size, apply_filter=False
        )

    metadata = {
        "source": source_name,
        "seed": seed,
        "block_size": block_size,
        "vocab_size": vocab_size,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "documents": {"train": n_train, "val": n_val, "test": n_test, "total_unique": len(unique_docs)},
        "tokens": {"train": train_tokens, "val": val_tokens, "test": test_tokens},
        "paths": {
            "train": str(train_bin),
            "val": str(val_bin),
            "test": str(test_bin) if test_docs else None,
            "tokenizer": str(tok_dir),
        },
    }
    with open(output_dir / "dataset_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def train_tokenizer(
    texts: Iterator[str],
    output_dir: str,
    vocab_size: int = 16000,
    min_frequency: int = 2,
    special_tokens: Optional[List[str]] = None,
) -> str:
    """Train BPE tokenizer on text iterator and return output directory."""
    from models.tokenizer.train_tokenizer import train_tokenizer as _train_tok

    _train_tok(
        texts=texts,
        output_dir=Path(output_dir),
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
    )
    return output_dir


def split_train_val(
    input_path: str,
    train_path: str,
    val_path: str,
    val_ratio: float = 0.01,
    seed: int = 42,
):
    """Split a tokenized .bin file into train and val .bin files."""
    rng = np.random.default_rng(seed)
    data = np.memmap(input_path, dtype=np.uint16, mode="r")
    total_tokens = len(data)
    val_tokens = max(1, int(total_tokens * val_ratio)) if total_tokens > 1 else 0
    offset = int(rng.integers(0, max(1, total_tokens - val_tokens))) if total_tokens > val_tokens else 0
    val_start = offset
    val_end = min(total_tokens, offset + val_tokens)

    train_data = np.concatenate([data[:val_start], data[val_end:]])
    val_data = np.array(data[val_start:val_end], dtype=np.uint16)

    train_fp = np.memmap(train_path, dtype=np.uint16, mode="w+", shape=train_data.shape)
    train_fp[:] = train_data[:]
    train_fp.flush()

    val_fp = np.memmap(val_path, dtype=np.uint16, mode="w+", shape=val_data.shape)
    val_fp[:] = val_data[:]
    val_fp.flush()


def prepare_instruction_data(
    input_path: str,
    output_path: str,
    tokenizer_path: str,
    chat_template: str = "chatml",
    max_length: int = 2048,
):
    """Compatibility wrapper for formatting instruction JSONL files."""
    from models.data.prepare_instruction import format_for_training, load_existing_qa

    examples = load_existing_qa(input_path)
    format_for_training(examples, output_path, chat_template=chat_template)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare pretraining data from openbmb/UltraChat or local text"
    )
    parser.add_argument("--output-dir", type=str, default="data", help="Output directory")
    parser.add_argument("--input-path", type=str, default=None, help="Optional local .txt/.jsonl file or dir")
    parser.add_argument("--dataset", type=str, default="openbmb/UltraChat", help="Hugging Face dataset name")
    parser.add_argument("--split", type=str, default="train", help="Dataset split")
    parser.add_argument("--max-samples", type=int, default=None, help="Max dialogues to download")
    parser.add_argument("--offset", type=int, default=0, help="Number of initial examples to skip")
    parser.add_argument("--vocab-size", type=int, default=16000, help="Tokenizer vocab size")
    parser.add_argument("--block-size", type=int, default=2048, help="Sequence length")
    parser.add_argument("--val-ratio", type=float, default=0.01, help="Validation split ratio")
    parser.add_argument("--test-ratio", type=float, default=0.01, help="Test split ratio")
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer", help="Tokenizer output/load dir")
    parser.add_argument("--min-length", type=int, default=100, help="Minimum document length in chars")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--skip-download", action="store_true", help="Skip dataset download and load saved disk copy")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if args.input_path:
        docs = list(extract_text_from_files(Path(args.input_path)))
        source_name = f"local:{args.input_path}"
    else:
        safe_name = args.dataset.replace("/", "_")
        ds_dir = output_dir / f"{safe_name}_{args.split}"
        if not args.skip_download:
            dataset_path = download_ultrachat(
                str(output_dir),
                dataset_name=args.dataset,
                split=args.split,
                max_samples=args.max_samples,
                offset=args.offset,
            )
        else:
            dataset_path = str(ds_dir / "dataset")
        docs = list(extract_text_from_ultrachat(dataset_path))
        source_name = f"{args.dataset}:{args.split}"

    meta = prepare_pretraining_corpus(
        docs=docs,
        output_dir=output_dir,
        tokenizer_path=Path(args.tokenizer_dir),
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        min_length=args.min_length,
        source_name=source_name,
    )
    print("Pretraining data preparation complete:", json.dumps(meta["tokens"], indent=2))


if __name__ == "__main__":
    main()
