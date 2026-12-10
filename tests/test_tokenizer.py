"""Tokenizer and data pipeline unit tests."""

import json
from pathlib import Path

from models.data.dataset import InstructionDataset
from models.tokenizer import ChatTemplate, Tokenizer, TokenizerConfig, apply_chat_template

CORPUS = [
    "Binary search divides a sorted array in half at each step.",
    "Transformers use self-attention to process sequences in parallel.",
    "Python is widely used for machine learning and backend services.",
    "Rotary positional embeddings encode relative token positions.",
] * 10


def train_tiny_tokenizer(save_dir: Path) -> Tokenizer:
    cfg = TokenizerConfig(vocab_size=320, min_frequency=1)
    tok = Tokenizer(cfg)
    tok.train(CORPUS, show_progress=False)
    tok.save(save_dir)
    return tok


def test_tokenizer_train_roundtrip_and_reload(tmp_path: Path):
    tok_dir = tmp_path / "tokenizer"
    tok = train_tiny_tokenizer(tok_dir)

    assert len(tok) <= 320
    assert tok.eos_token_id != tok.user_token_id
    assert tok.assistant_token_id != tok.pad_token_id

    sample = "Binary search in Python"
    ids = tok.encode(sample, add_special_tokens=False)
    decoded = tok.decode(ids, skip_special_tokens=True)
    assert decoded == sample

    reloaded = Tokenizer.from_pretrained(tok_dir)
    assert reloaded.encode(sample, add_special_tokens=False) == ids
    assert reloaded.decode(ids) == decoded

    batch_ids = reloaded.encode_batch(
        ["Binary search", "Python"],
        add_special_tokens=False,
        padding=True,
        truncation=True,
        max_length=16,
        return_tensors="pt",
    )
    assert batch_ids.shape == (2, 16)


def test_chat_template_and_instruction_loss_masking(tmp_path: Path):
    tok_dir = tmp_path / "tokenizer"
    tok = train_tiny_tokenizer(tok_dir)

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "What is binary search?"},
        {"role": "assistant", "content": "A fast search algorithm."},
    ]
    formatted = apply_chat_template(messages, template=ChatTemplate.CHATML, add_generation_prompt=False)
    assert "<|system|>" in formatted
    assert "<|user|>" in formatted
    assert "<|assistant|>" in formatted

    data_file = tmp_path / "instruct.jsonl"
    data_file.write_text(json.dumps({"messages": messages}) + "\n")

    ds = InstructionDataset(
        data_path=str(data_file),
        tokenizer=tok,
        max_length=64,
        chat_template="chatml",
        mask_user=True,
    )
    sample = ds[0]
    input_ids = sample["input_ids"]
    labels = sample["labels"]

    assert input_ids.shape == (64,)
    assert labels.shape == (64,)

    # Prompt tokens before assistant content must be masked with -100
    assistant_positions = (input_ids == tok.assistant_token_id).nonzero(as_tuple=True)[0]
    assert len(assistant_positions) == 1
    assistant_pos = assistant_positions[0].item()

    # Everything predicted BEFORE the assistant header token should be masked
    assert (labels[:assistant_pos] == -100).all()

    # Assistant content tokens right after <|assistant|> should NOT be masked
    unmasked_after = (labels[assistant_pos:] != -100).sum().item()
    assert unmasked_after > 0
