"""Main training loop for pretraining and fine-tuning."""

from dataclasses import dataclass
from typing import Dict, Optional, cast

import torch
from torch.utils.data import DataLoader

from models.architecture import GPT, ModelConfig

from .checkpoint import CheckpointManager, get_rng_state, set_rng_state
from .metrics import MetricsTracker, compute_grad_norm
from .optimizer import OptimizerWrapper, create_optimizer
from .scheduler import create_scheduler


@dataclass
class TrainingConfig:
    """Training configuration."""
    # Model
    model_config: ModelConfig

    # Training
    batch_size: int = 4
    gradient_accumulation_steps: int = 16
    max_steps: int = 100000
    max_epochs: Optional[int] = None

    # Optimization
    optimizer: str = "adamw"
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    eps: float = 1e-8
    grad_clip: float = 1.0

    # Scheduler
    scheduler: str = "cosine"
    warmup_steps: int = 2000

    # Precision
    precision: str = "bf16"  # fp32, fp16, bf16
    compile: bool = False
    activation_checkpointing: bool = False

    # Evaluation
    eval_interval: int = 1000
    eval_steps: int = 100

    # Logging
    log_interval: int = 10
    log_dir: str = "logs"

    # Checkpointing
    save_interval: int = 5000
    save_dir: str = "artifacts"
    keep_last_n: int = 3
    keep_best_n: int = 1

    # System
    seed: int = 42
    device: str = "cuda"
    dtype: str = "bfloat16"
    tf32: bool = True
    cudnn_benchmark: bool = True

    # Data
    train_dataloader: Optional[DataLoader] = None
    val_dataloader: Optional[DataLoader] = None


class Trainer:
    """
    Main trainer class for pretraining and fine-tuning.

    Handles the complete training loop with:
    - Mixed precision training
    - Gradient accumulation
    - Checkpointing
    - Evaluation
    - Logging
    """

    def __init__(self, config: TrainingConfig):
        self.config = config
        requested_device = config.device
        if requested_device == "cuda" and not torch.cuda.is_available():
            requested_device = "cpu"
        self.device = torch.device(requested_device)

        if self.device.type == "cpu" and config.precision in ("fp16", "bf16"):
            self.dtype = torch.float32
            self.use_amp = False
        else:
            self.dtype = getattr(torch, config.dtype, torch.float32)
            self.use_amp = config.precision in ("fp16", "bf16") and self.device.type == "cuda"

        # Set seeds
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)

        # Enable TF32
        if config.tf32 and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        if config.cudnn_benchmark and torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True

        # Initialize model
        self.model = GPT(config.model_config).to(self.device)

        # Compile if requested
        if config.compile and hasattr(torch, "compile"):
            self.model = cast(GPT, torch.compile(self.model))

        # Activation checkpointing
        if config.activation_checkpointing:
            self._enable_activation_checkpointing()

        # Setup precision
        self.scaler = (
            torch.amp.GradScaler("cuda")
            if self.use_amp and config.precision == "fp16"
            else None
        )

        # Optimizer and scheduler
        raw_optimizer = create_optimizer(
            self.model,
            optimizer_name=config.optimizer,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=config.betas,
            eps=config.eps,
        )
        self.optimizer = OptimizerWrapper(raw_optimizer, grad_clip=config.grad_clip)

        self.scheduler = create_scheduler(
            self.optimizer.optimizer,
            scheduler_name=config.scheduler,
            max_steps=config.max_steps,
            warmup_steps=config.warmup_steps,
            min_lr=config.min_lr,
        )

        # Checkpoint manager
        self.checkpoint_manager = CheckpointManager(
            save_dir=config.save_dir,
            keep_last_n=config.keep_last_n,
            keep_best_n=config.keep_best_n,
        )

        # Metrics tracker
        self.metrics = MetricsTracker(
            log_dir=config.log_dir,
            log_interval=config.log_interval,
        )

        # State
        self.step = 0
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.tokens_processed = 0

        # Data
        self.train_dataloader = config.train_dataloader
        self.val_dataloader = config.val_dataloader

    def _enable_activation_checkpointing(self):
        """Enable gradient checkpointing for memory efficiency."""
        from torch.utils.checkpoint import checkpoint

        def checkpoint_wrapper(module):
            def forward(*args, **kwargs):
                return checkpoint(module.forward, *args, **kwargs, use_reentrant=False)
            return forward

        for block in self.model.blocks:
            block.forward = checkpoint_wrapper(block)

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single training step."""
        self.model.train()

        input_ids = batch["input_ids"].to(self.device)
        labels = batch["labels"].to(self.device)

        # Forward pass with mixed precision
        if self.use_amp:
            with torch.amp.autocast(device_type=self.device.type, dtype=self.dtype):
                loss, _ = self.model.compute_loss(input_ids, labels=labels)
        else:
            loss, _ = self.model.compute_loss(input_ids, labels=labels)

        # Scale loss for gradient accumulation
        loss = loss / self.config.gradient_accumulation_steps

        # Backward pass
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        return {"loss": loss.item() * self.config.gradient_accumulation_steps}

    def optimizer_step(self):
        """Perform optimizer step with gradient clipping."""
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer.optimizer)
            self.optimizer.step()
            self.scaler.update()
        else:
            self.optimizer.step()

        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()

    @torch.no_grad()
    def evaluate(self, num_steps: Optional[int] = None) -> float:
        """Evaluate on validation set."""
        if self.val_dataloader is None:
            return float("inf")

        self.model.eval()
        total_loss = 0.0
        total_tokens = 0

        num_steps = num_steps or self.config.eval_steps

        for i, batch in enumerate(self.val_dataloader):
            if i >= num_steps:
                break

            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)

            if self.use_amp:
                with torch.amp.autocast(device_type=self.device.type, dtype=self.dtype):
                    loss, _ = self.model.compute_loss(input_ids, labels=labels)
            else:
                loss, _ = self.model.compute_loss(input_ids, labels=labels)

            # Weight by number of tokens
            num_tokens = (labels != -100).sum().item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

        avg_loss = total_loss / max(total_tokens, 1)
        return avg_loss

    def save_checkpoint(self, is_best: bool = False):
        """Save training checkpoint."""
        rng_state = get_rng_state()

        config_dict = self.config.model_config.to_dict()
        config_dict.update({
            "training": {
                "batch_size": self.config.batch_size,
                "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
                "learning_rate": self.config.learning_rate,
                "weight_decay": self.config.weight_decay,
            }
        })

        self.checkpoint_manager.save(
            model=self.model,
            optimizer=self.optimizer.optimizer,
            scheduler=self.scheduler,
            step=self.step,
            epoch=self.epoch,
            metrics={"val_loss": self.best_val_loss} if is_best else {},
            config=config_dict,
            rng_state=rng_state,
            is_best=is_best,
        )

    def load_checkpoint(self, path: str):
        """Load training checkpoint."""
        checkpoint = self.checkpoint_manager.load(
            path,
            model=self.model,
            optimizer=self.optimizer.optimizer,
            scheduler=self.scheduler,
            device=self.device,
        )

        self.step = checkpoint.get("step", 0)
        self.epoch = checkpoint.get("epoch", 0)
        self.best_val_loss = checkpoint.get("metrics", {}).get("val_loss", float("inf"))
        if hasattr(self.scheduler, "max_steps"):
            setattr(self.scheduler, "max_steps", self.config.max_steps)

        if "rng_state" in checkpoint:
            set_rng_state(checkpoint["rng_state"])

        print(f"Loaded checkpoint from step {self.step}")

    def train(self):
        """Main training loop."""
        print(f"Starting training for {self.config.max_steps} steps")
        print(f"Model parameters: {self.model.num_parameters():,}")
        print(f"Device: {self.device}, Precision: {self.config.precision}")

        # Resume from latest if exists and not already loaded via load_checkpoint()
        latest = self.checkpoint_manager.get_latest_path()
        if latest and self.step == 0:
            print(f"Resuming from {latest}")
            self.load_checkpoint(str(latest))

        self.model.train()
        accum_steps = 0

        while self.step < self.config.max_steps:
            self.epoch = self.step / len(self.train_dataloader) if self.train_dataloader else 0

            for batch in self.train_dataloader:
                if self.step >= self.config.max_steps:
                    break

                # Start step timing
                batch_size = batch["input_ids"].size(0)
                seq_len = batch["input_ids"].size(1)
                self.metrics.start_step(batch_size, seq_len)
                self.tokens_processed += batch_size * seq_len

                # Training step
                step_output = self.train_step(batch)
                loss = step_output["loss"]
                accum_steps += 1

                # Optimizer step
                if accum_steps >= self.config.gradient_accumulation_steps:
                    # Compute grad norm before clipping
                    grad_norm = compute_grad_norm(self.model)

                    self.optimizer_step()
                    accum_steps = 0
                    self.step += 1

                    # Get learning rate
                    lr = self.scheduler.get_last_lr()[0]

                    # End step and log
                    metrics = self.metrics.end_step(
                        step=self.step,
                        epoch=self.epoch,
                        loss=loss,
                        learning_rate=lr,
                        grad_norm=grad_norm,
                    )

                    # Console logging
                    if self.step % self.config.log_interval == 0:
                        self.metrics.log(metrics)

                    # Evaluation
                    if self.step % self.config.eval_interval == 0:
                        val_loss = self.evaluate()
                        val_metrics = self.metrics.log_validation(self.step, self.epoch, val_loss)
                        self.metrics.log(val_metrics)

                        # Check if best
                        is_best = val_loss < self.best_val_loss
                        if is_best:
                            self.best_val_loss = val_loss

                        # Save checkpoint
                        self.save_checkpoint(is_best=is_best)

                    # Regular checkpointing
                    elif self.step % self.config.save_interval == 0:
                        self.save_checkpoint(is_best=False)

                    self.model.train()

        # Final evaluation and save
        val_loss = self.evaluate()
        is_best = val_loss < self.best_val_loss
        if is_best:
            self.best_val_loss = val_loss
        self.save_checkpoint(is_best=is_best)

        # Save metrics summary
        self.metrics.save_summary()

        print("Training complete!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")

    def get_model_for_inference(self) -> GPT:
        """Get model in eval mode for inference."""
        self.model.eval()
        return self.model


def create_trainer_from_config(config_path: str) -> Trainer:
    """Create trainer from YAML config file."""
    import yaml

    with open(config_path, "r") as f:
        config_dict = yaml.safe_load(f)

    # Parse model config
    model_config = ModelConfig.from_yaml(config_dict.get("model", {}).get("config_path", ""))
    if "model" in config_dict:
        model_dict = config_dict["model"]
        model_dict.pop("config_path", None)
        for key, value in model_dict.items():
            if hasattr(model_config, key):
                setattr(model_config, key, value)

    # Parse training config
    training_dict = config_dict.get("training", {})

    # Create full config
    config = TrainingConfig(
        model_config=model_config,
        **training_dict,
    )

    return Trainer(config)
