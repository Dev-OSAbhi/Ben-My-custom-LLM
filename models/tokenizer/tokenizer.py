"""Tokenizer wrapper for Hugging Face tokenizers."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, List, Literal, Optional, Union, overload

if TYPE_CHECKING:
    import torch

from tokenizers import Tokenizer as HFTokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer


@dataclass
class TokenizerConfig:
    """Configuration for the tokenizer."""
    vocab_size: int = 16000
    min_frequency: int = 2
    special_tokens: Optional[List[str]] = None
    max_token_length: int = 0  # 0 = no limit

    def __post_init__(self):
        if self.special_tokens is None:
            self.special_tokens = [
                "<|endoftext|>",
                "<|user|>",
                "<|assistant|>",
                "<|system|>",
                "<|pad|>",
            ]


class Tokenizer:
    """
    Wrapper around Hugging Face's fast tokenizer.

    Provides a consistent interface for encoding/decoding text
    with special token handling for chat templates.
    """

    def __init__(self, config: Optional[TokenizerConfig] = None):
        self.config = config or TokenizerConfig()
        self._tokenizer: Optional[HFTokenizer] = None
        self._special_token_ids: Dict[str, int] = {}

    @property
    def vocab_size(self) -> int:
        return self.config.vocab_size

    @property
    def special_tokens(self) -> List[str]:
        return self.config.special_tokens or []

    def _require_tokenizer(self) -> HFTokenizer:
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer has not been trained or loaded yet.")
        return self._tokenizer

    def train(
        self,
        texts: Iterable[str],
        vocab_size: Optional[int] = None,
        min_frequency: Optional[int] = None,
        special_tokens: Optional[List[str]] = None,
        show_progress: bool = True,
    ) -> "Tokenizer":
        """
        Train a BPE tokenizer on the given texts.

        Args:
            texts: List of text strings to train on
            vocab_size: Vocabulary size (overrides config)
            min_frequency: Minimum frequency for merges
            special_tokens: Special tokens to include
            show_progress: Whether to show training progress

        Returns:
            Self for chaining
        """
        vocab_size = vocab_size or self.config.vocab_size
        min_frequency = min_frequency or self.config.min_frequency
        special_tokens = special_tokens or self.config.special_tokens

        # Initialize BPE tokenizer
        tokenizer = HFTokenizer(BPE(unk_token="<|endoftext|>"))

        # Pre-tokenizer: byte-level BPE
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)

        # Decoder
        tokenizer.decoder = ByteLevelDecoder()

        # Trainer
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
            show_progress=show_progress,
            initial_alphabet=ByteLevel.alphabet(),
        )

        # Train
        tokenizer.train_from_iterator(texts, trainer=trainer)

        # Post-processor for chat templates
        tokenizer.post_processor = TemplateProcessing(
            single="$A <|endoftext|>",
            pair="$A <|endoftext|> $B <|endoftext|>",
            special_tokens=[
                ("<|endoftext|>", self._get_token_id(tokenizer, "<|endoftext|>")),
            ],
        )

        self._tokenizer = tokenizer
        self._update_special_token_ids()

        return self

    def _get_token_id(self, tokenizer: HFTokenizer, token: str) -> int:
        """Get token ID, adding if necessary."""
        token_id = tokenizer.token_to_id(token)
        if token_id is None:
            # This shouldn't happen if special_tokens are in trainer
            token_id = tokenizer.get_vocab_size()
            tokenizer.add_special_tokens([token])
        return token_id

    def _update_special_token_ids(self):
        """Update special token ID mapping."""
        tok = self._require_tokenizer()
        self._special_token_ids = {}
        for token in self.special_tokens:
            token_id = tok.token_to_id(token)
            if token_id is not None:
                self._special_token_ids[token] = token_id

    def save(self, path: Union[str, Path]):
        """Save tokenizer to directory."""
        tok = self._require_tokenizer()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save tokenizer model
        tok.save(str(path / "tokenizer.json"))

        # Save config
        config_path = path / "tokenizer_config.json"
        with open(config_path, "w") as f:
            json.dump(asdict(self.config), f, indent=2)

        # Save special tokens map
        special_tokens_map = {
            "pad_token": "<|pad|>",
            "eos_token": "<|endoftext|>",
            "bos_token": "<|endoftext|>",
            "unk_token": "<|endoftext|>",
            "user_token": "<|user|>",
            "assistant_token": "<|assistant|>",
            "system_token": "<|system|>",
        }
        with open(path / "special_tokens_map.json", "w") as f:
            json.dump(special_tokens_map, f, indent=2)

    @classmethod
    def from_pretrained(cls, path: Union[str, Path]) -> "Tokenizer":
        """Load tokenizer from directory."""
        path = Path(path)

        # Load config
        config_path = path / "tokenizer_config.json"
        if config_path.exists():
            with open(config_path) as f:
                config_dict = json.load(f)
            config = TokenizerConfig(**config_dict)
        else:
            config = TokenizerConfig()

        tokenizer = cls(config)
        tokenizer._tokenizer = HFTokenizer.from_file(str(path / "tokenizer.json"))
        tokenizer._update_special_token_ids()

        return tokenizer

    @overload
    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_tensors: None = None,
    ) -> List[int]: ...

    @overload
    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_tensors: Literal["pt"] = ...,
    ) -> "torch.Tensor": ...

    @overload
    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_tensors: Optional[str] = None,
    ) -> Union[List[int], "torch.Tensor"]: ...

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_tensors: Optional[str] = None,
    ) -> Union[List[int], "torch.Tensor"]:
        """
        Encode text to token IDs.

        Args:
            text: Input text
            add_special_tokens: Whether to add special tokens
            return_tensors: "pt" for PyTorch tensor, None for list

        Returns:
            List of token IDs or tensor
        """
        import torch

        tok = self._require_tokenizer()
        encoding = tok.encode(text, add_special_tokens=add_special_tokens)
        ids = encoding.ids

        if return_tensors == "pt":
            return torch.tensor(ids, dtype=torch.long)
        return ids

    def encode_batch(
        self,
        texts: List[str],
        add_special_tokens: bool = True,
        padding: bool = True,
        truncation: bool = True,
        max_length: Optional[int] = None,
        return_tensors: Optional[str] = None,
    ) -> Union[List[List[int]], "torch.Tensor"]:
        """
        Encode a batch of texts.

        Args:
            texts: List of input texts
            add_special_tokens: Whether to add special tokens
            padding: Whether to pad to max length
            truncation: Whether to truncate to max length
            max_length: Maximum sequence length
            return_tensors: "pt" for PyTorch tensor

        Returns:
            Batch of token IDs
        """
        import torch

        tok = self._require_tokenizer()
        # Enable padding and truncation
        if padding or truncation:
            tok.enable_padding(
                pad_id=self.pad_token_id,
                pad_token="<|pad|>",
                length=max_length,
            )
            if truncation:
                tok.enable_truncation(max_length=max_length or self.config.max_token_length)

        encodings = tok.encode_batch(texts, add_special_tokens=add_special_tokens)
        ids = [e.ids for e in encodings]

        if return_tensors == "pt":
            return torch.tensor(ids, dtype=torch.long)
        return ids

    def decode(
        self,
        token_ids: Union[List[int], "torch.Tensor"],
        skip_special_tokens: bool = True,
    ) -> str:
        """
        Decode token IDs to text.

        Args:
            token_ids: List or tensor of token IDs
            skip_special_tokens: Whether to skip special tokens

        Returns:
            Decoded text
        """
        import torch

        tok = self._require_tokenizer()
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()

        return tok.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def decode_batch(
        self,
        batch_ids: Union[List[List[int]], "torch.Tensor"],
        skip_special_tokens: bool = True,
    ) -> List[str]:
        """Decode a batch of token IDs."""
        import torch

        tok = self._require_tokenizer()
        if isinstance(batch_ids, torch.Tensor):
            batch_ids = batch_ids.tolist()

        return tok.decode_batch(batch_ids, skip_special_tokens=skip_special_tokens)

    # Special token properties
    @property
    def pad_token_id(self) -> int:
        return self._special_token_ids.get("<|pad|>", 0)

    @property
    def eos_token_id(self) -> int:
        return self._special_token_ids.get("<|endoftext|>", 0)

    @property
    def bos_token_id(self) -> int:
        return self._special_token_ids.get("<|endoftext|>", 0)

    @property
    def unk_token_id(self) -> int:
        return self._special_token_ids.get("<|endoftext|>", 0)

    @property
    def user_token_id(self) -> int:
        return self._special_token_ids.get("<|user|>", 0)

    @property
    def assistant_token_id(self) -> int:
        return self._special_token_ids.get("<|assistant|>", 0)

    @property
    def system_token_id(self) -> int:
        return self._special_token_ids.get("<|system|>", 0)

    def get_vocab(self) -> Dict[str, int]:
        """Get vocabulary mapping."""
        return self._require_tokenizer().get_vocab()

    def id_to_token(self, token_id: int) -> Optional[str]:
        """Convert token ID to token string."""
        return self._require_tokenizer().id_to_token(token_id)

    def token_to_id(self, token: str) -> Optional[int]:
        """Convert token string to token ID."""
        return self._require_tokenizer().token_to_id(token)

    def __len__(self) -> int:
        return self._require_tokenizer().get_vocab_size()

    def __call__(
        self,
        text: Union[str, List[str]],
        **kwargs,
    ) -> Union[List[int], List[List[int]], "torch.Tensor"]:
        """Convenience call method."""
        if isinstance(text, str):
            return self.encode(text, **kwargs)
        return self.encode_batch(text, **kwargs)
