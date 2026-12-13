"""Tests verifying no canned fallback API responses are served when artifacts are missing."""

from pathlib import Path

import pytest
import torch
from httpx import ASGITransport, AsyncClient

from backend.app.config import settings
from backend.app.db.connection import DatabaseManager, init_db, set_db_manager
from backend.app.main import app
from backend.app.model_manager.manager import (
    ModelManager,
    init_model_manager,
    set_model_manager,
)
from backend.app.model_manager.registry import ModelMetadata, get_registry, reset_registry
from backend.app.services.chat_service import reset_generation_state


@pytest.mark.asyncio
async def test_missing_artifacts_return_errors_without_fallback(tmp_path: Path):
    """When artifacts are missing, API returns explicit 404/503 errors rather than demo fallbacks."""
    empty_artifacts = tmp_path / "empty_artifacts"
    empty_artifacts.mkdir(parents=True, exist_ok=True)
    reg_path = empty_artifacts / "model_registry.json"
    db_path = tmp_path / "no_fallback_test.db"

    orig_artifacts = settings.artifacts_dir
    orig_reg = settings.model_registry_path
    orig_auth = settings.enable_auth

    try:
        db = DatabaseManager(f"sqlite+aiosqlite:///{db_path}")
        await db.create_tables()
        set_db_manager(db)

        settings.artifacts_dir = str(empty_artifacts)
        settings.model_registry_path = str(reg_path)
        settings.enable_auth = False

        reset_registry(reg_path)
        set_model_manager(
            ModelManager(device=torch.device("cpu"), dtype=torch.float32, max_loaded_models=1)
        )
        reset_generation_state()
        await init_model_manager()

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            r_models = await client.get("/api/models")
            assert r_models.status_code == 200
            assert r_models.json()["total"] == 0
            assert r_models.json()["models"] == []

            r_load_missing = await client.post("/api/models/gpt-base/load")
            assert r_load_missing.status_code == 404

            r_chat_missing = await client.post(
                "/api/chat",
                json={"model": "gpt-base", "message": "Hello!", "stream": False},
            )
            assert r_chat_missing.status_code == 404

            # Registering metadata with missing checkpoint/tokenizer files must fail with 503
            get_registry().register(
                ModelMetadata(
                    model_id="gpt-base",
                    display_name="GPT Base (150M)",
                    description="Base model",
                    architecture="decoder_transformer",
                    parameter_count=153877248,
                    checkpoint_path=str(empty_artifacts / "gpt-base" / "model.pt"),
                    tokenizer_path=str(empty_artifacts / "tokenizer"),
                    context_length=2048,
                    dtype="float16",
                    training_stage="pretrained",
                )
            )
            assert (await client.post("/api/models/gpt-base/load")).status_code == 503
            r_chat_unavail = await client.post(
                "/api/chat",
                json={"model": "gpt-base", "message": "Hello!", "stream": False},
            )
            assert r_chat_unavail.status_code == 503
            r_stream_unavail = await client.post(
                "/api/chat/stream",
                json={"model": "gpt-base", "message": "Hello!", "stream": True},
            )
            assert r_stream_unavail.status_code == 503

        await db.close()
    finally:
        set_model_manager(None)
        reset_registry(None)
        reset_generation_state()
        set_db_manager(None)
        settings.artifacts_dir = orig_artifacts
        settings.model_registry_path = orig_reg
        settings.enable_auth = orig_auth


@pytest.mark.asyncio
async def test_init_db_falls_back_to_sqlite_when_primary_unreachable(tmp_path: Path):
    """If configured primary DB is unreachable in dev, init_db falls back cleanly to SQLite."""
    orig_fallback_flag = settings.fallback_to_sqlite
    orig_sqlite_url = settings.sqlite_fallback_url
    sqlite_file = tmp_path / "fallback_sub" / "dev.db"

    try:
        # Unreachable TCP port on localhost
        set_db_manager(
            DatabaseManager("postgresql+asyncpg://user:pass@127.0.0.1:1/nonexistent_db")
        )
        settings.fallback_to_sqlite = True
        settings.sqlite_fallback_url = f"sqlite+aiosqlite:///{sqlite_file}"

        await init_db()
        assert sqlite_file.exists()

        from backend.app.db.connection import get_db_manager

        active_db = get_db_manager()
        assert active_db.database_url.startswith("sqlite+aiosqlite:///")
        await active_db.close()
    finally:
        set_db_manager(None)
        settings.fallback_to_sqlite = orig_fallback_flag
        settings.sqlite_fallback_url = orig_sqlite_url
