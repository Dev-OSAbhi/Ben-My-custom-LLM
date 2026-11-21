"""Train a project-specific BPE tokenizer from text or JSONL files."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterator, List, Optional

from models.tokenizer.tokenizer import Tokenizer, TokenizerConfig


def iter_texts_from_dir(data_dir: Path) -> Iterator[str]:
    """Yield text documents from .txt and .jsonl files inside data_dir."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    files = sorted(
        [p for p in data_dir.rglob("*") if p.is_file() and p.suffix in {".txt", ".jsonl", ".json"}]
    )
    if not files:
        raise FileNotFoundError(f"No .txt or .jsonl files found in {data_dir}")

    for file_path in files:
        if file_path.suffix == ".txt":
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        yield line
        elif file_path.suffix == ".jsonl":
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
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
        elif file_path.suffix == ".json":
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                data = json.load(f)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, str) and item.strip():
                        yield item
                    elif isinstance(item, dict) and item.get("text"):
                        yield str(item["text"])


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def train_tokenizer(
    data_dir: Optional[Path] = None,
    output_dir: Path = Path("artifacts/tokenizer"),
    vocab_size: int = 16000,
    min_frequency: int = 2,
    special_tokens: Optional[List[str]] = None,
    texts: Optional[Iterator[str]] = None,
    show_progress: bool = True,
) -> Tokenizer:
    """Train and save a BPE tokenizer with metadata and checksum."""
    output_dir = Path(output_dir)
    if texts is None:
        if data_dir is None:
            raise ValueError("Either data_dir or texts must be provided")
        texts = iter_texts_from_dir(Path(data_dir))

    config = TokenizerConfig(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
    )
    tokenizer = Tokenizer(config)
    tokenizer.train(
        texts,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        show_progress=show_progress,
    )
    tokenizer.save(output_dir)

    tokenizer_json = output_dir / "tokenizer.json"
    metadata = {
        "vocab_size_target": vocab_size,
        "vocab_size_actual": len(tokenizer),
        "min_frequency": min_frequency,
        "special_tokens": tokenizer.special_tokens,
        "checksum_sha256": _sha256_file(tokenizer_json) if tokenizer_json.exists() else None,
        "source_data_dir": str(data_dir) if data_dir else None,
    }
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Tokenizer saved to {output_dir} (vocab_size={len(tokenizer)})")
    return tokenizer


def main():
    parser = argparse.ArgumentParser(description="Train project BPE tokenizer")
    parser.add_argument("--data-dir", type=str, default="data/pretraining", help="Training text directory")
    parser.add_argument("--output-dir", type=str, default="artifacts/tokenizer", help="Output tokenizer directory")
    parser.add_argument("--vocab-size", type=int, default=16000, help="Target vocabulary size")
    parser.add_argument("--min-frequency", type=int, default=2, help="Minimum merge frequency")
    parser.add_argument("--quiet", action="store_true", help="Disable progress bar")
    args = parser.parse_args()

    train_tokenizer(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        show_progress=not args.quiet,
    )


if __name__ == "__main__":
    main()
