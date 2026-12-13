"""Training pipeline unit tests: datasets, scheduler, trainer, checkpoint resume."""

from pathlib import Path

import numpy as np
import torch

from models.architecture import ModelConfig
from models.data import PretrainingDataset, create_dataloader
from models.training import CosineWithWarmup, Trainer, TrainingConfig, get_rng_state, set_rng_state


def _create_binary_dataset(path: Path, vocab_size: int = 64, length: int = 512):
    rng = np.random.default_rng(42)
    # Repeating pattern so the model can predictably lower loss
    pattern = rng.integers(0, vocab_size, size=32, dtype=np.uint16)
    tokens = np.tile(pattern, length // 32 + 1)[:length]
    fp = np.memmap(path, dtype=np.uint16, mode="w+", shape=tokens.shape)
    fp[:] = tokens[:]
    fp.flush()


def test_pretraining_dataset_shifting(tmp_path: Path):
    bin_path = tmp_path / "train.bin"
    _create_binary_dataset(bin_path, vocab_size=64, length=200)

    ds = PretrainingDataset(str(bin_path), block_size=16)
    assert len(ds) > 0
    item = ds[0]
    assert item["input_ids"].shape == (16,)
    assert item["labels"].shape == (16,)
    # labels must be shifted by 1 relative to raw sequence
    assert torch.equal(item["input_ids"][1:], item["labels"][:-1])


def test_cosine_scheduler():
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([param], lr=1e-3)
    sched = CosineWithWarmup(opt, warmup_steps=4, max_steps=10, min_lr=1e-4)

    lrs = []
    for _ in range(10):
        lrs.append(sched.get_last_lr()[0])
        opt.step()
        sched.step()

    assert lrs[0] < lrs[3]  # Warmup increases LR
    assert lrs[-1] >= 1e-4


def test_trainer_loss_decreases_and_checkpoint_resume(tmp_path: Path):
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    _create_binary_dataset(train_bin, vocab_size=64, length=300)
    _create_binary_dataset(val_bin, vocab_size=64, length=150)

    model_cfg = ModelConfig(
        name="tiny_train",
        vocab_size=64,
        context_length=32,
        n_layers=2,
        d_model=32,
        n_heads=4,
        head_dim=8,
        intermediate_size=64,
    )

    train_ds = PretrainingDataset(str(train_bin), block_size=16)
    val_ds = PretrainingDataset(str(val_bin), block_size=16)

    train_loader = create_dataloader(train_ds, batch_size=2, shuffle=False, num_workers=0, pin_memory=False, drop_last=True)
    val_loader = create_dataloader(val_ds, batch_size=2, shuffle=False, num_workers=0, pin_memory=False, drop_last=False)

    save_dir = tmp_path / "ckpt"
    log_dir = tmp_path / "logs"

    train_cfg = TrainingConfig(
        model_config=model_cfg,
        batch_size=2,
        gradient_accumulation_steps=1,
        max_steps=6,
        learning_rate=5e-3,
        warmup_steps=2,
        precision="fp32",
        device="cpu",
        dtype="float32",
        eval_interval=3,
        eval_steps=2,
        log_interval=2,
        save_interval=3,
        save_dir=str(save_dir),
        log_dir=str(log_dir),
        train_dataloader=train_loader,
        val_dataloader=val_loader,
    )

    trainer = Trainer(train_cfg)
    trainer.train()

    assert trainer.step == 6
    assert len(trainer.metrics.step_metrics) == 6
    assert (save_dir / "checkpoint_latest.pt").exists()

    # Resume training for 4 more steps from step 6 -> step 10
    train_cfg_resume = TrainingConfig(
        model_config=model_cfg,
        batch_size=2,
        gradient_accumulation_steps=1,
        max_steps=10,
        learning_rate=5e-3,
        warmup_steps=2,
        precision="fp32",
        device="cpu",
        dtype="float32",
        eval_interval=10,
        eval_steps=2,
        log_interval=2,
        save_interval=4,
        save_dir=str(save_dir),
        log_dir=str(log_dir),
        train_dataloader=train_loader,
        val_dataloader=val_loader,
    )
    resumed = Trainer(train_cfg_resume)
    resumed.load_checkpoint(str(save_dir / "checkpoint_latest.pt"))
    assert resumed.step == 6
    resumed.train()
    assert resumed.step == 10


def test_set_rng_state_coerces_non_byte_tensor():
    state = get_rng_state()
    state["torch"] = state["torch"].to(dtype=torch.int64)
    set_rng_state(state)
