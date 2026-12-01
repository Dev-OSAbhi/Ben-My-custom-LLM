"""Shared pytest fixtures for backend API unit and integration tests."""

from pathlib import Path

import pytest_asyncio
import torch
from httpx import ASGITransport, AsyncClient

from backend.app.api.routes_health import reset_request_stats
from backend.app.config import settings
from backend.app.db.connection import DatabaseManager, set_db_manager
from backend.app.main import app
from backend.app.model_manager.manager import ModelManager, set_model_manager
from backend.app.model_manager.registry import ModelMetadata, reset_registry
from backend.app.services.chat_service import reset_generation_state
from models.architecture import GPT, ModelConfig
from models.tokenizer import Tokenizer, TokenizerConfig


@pytest_asyncio.fixture
async def test_env(tmp_path: Path):
    """Provision isolated SQLite DB, tiny real checkpoints, and model registry."""
    db_path = tmp_path / "test.db"
    db = DatabaseManager(f"sqlite+aiosqlite:///{db_path}")
    await db.create_tables()
    set_db_manager(db)

    artifacts_dir = tmp_path / "artifacts"
    tok_dir = artifacts_dir / "tokenizer"
    tok = Tokenizer(TokenizerConfig(vocab_size=320, min_frequency=1))
    tok.train(
        ["Binary search finds elements in sorted arrays quickly. Python FastAPI serves models."] * 10,
        show_progress=False,
    )
    tok.save(tok_dir)

    base_dir = artifacts_dir / "gpt-base"
    instruct_dir = artifacts_dir / "gpt-instruct"
    base_dir.mkdir(parents=True, exist_ok=True)
    instruct_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(1)
    base_cfg = ModelConfig(
        name="gpt_base_tiny",
        vocab_size=len(tok),
        context_length=64,
        n_layers=2,
        d_model=32,
        n_heads=4,
        head_dim=8,
        intermediate_size=64,
    )
    base_model = GPT(base_cfg)
    base_model.save_inference_model(str(base_dir / "model.pt"))

    torch.manual_seed(2)
    instruct_model = GPT(base_cfg)
    instruct_model.save_inference_model(str(instruct_dir / "model.pt"))

    reg_path = artifacts_dir / "model_registry.json"
    orig_artifacts = settings.artifacts_dir
    orig_reg = settings.model_registry_path
    orig_auth = settings.enable_auth
    orig_rl_req = settings.rate_limit_requests

    settings.artifacts_dir = str(artifacts_dir)
    settings.model_registry_path = str(reg_path)
    settings.enable_auth = False
    settings.rate_limit_requests = 100

    reset_registry(reg_path)
    from backend.app.model_manager.registry import get_registry

    registry = get_registry()
    registry.register(
        ModelMetadata(
            model_id="gpt-base",
            display_name="GPT Base (Tiny)",
            description="Base model",
            architecture="decoder_transformer",
            parameter_count=base_model.num_parameters(),
            checkpoint_path=str(base_dir / "model.pt"),
            tokenizer_path=str(tok_dir),
            context_length=64,
            dtype="float32",
            training_stage="pretrained",
        )
    )
    registry.register(
        ModelMetadata(
            model_id="gpt-instruct",
            display_name="GPT Instruct (Tiny)",
            description="Instruct model",
            architecture="decoder_transformer",
            parameter_count=instruct_model.num_parameters(),
            checkpoint_path=str(instruct_dir / "model.pt"),
            tokenizer_path=str(tok_dir),
            context_length=64,
            dtype="float32",
            training_stage="instruction_tuned",
            base_model_id="gpt-base",
        )
    )

    manager = ModelManager(device=torch.device("cpu"), dtype=torch.float32, max_loaded_models=1)
    set_model_manager(manager)
    reset_generation_state()
    reset_request_stats()

    yield {
        "db": db,
        "registry_path": reg_path,
        "artifacts_dir": artifacts_dir,
        "manager": manager,
    }

    await manager.clear_cache()
    set_model_manager(None)
    reset_registry(None)
    reset_generation_state()
    await db.close()
    set_db_manager(None)
    settings.artifacts_dir = orig_artifacts
    settings.model_registry_path = orig_reg
    settings.enable_auth = orig_auth
    settings.rate_limit_requests = orig_rl_req


@pytest_asyncio.fixture
async def client(test_env):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
