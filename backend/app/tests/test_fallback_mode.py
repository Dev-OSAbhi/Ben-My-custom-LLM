"""Tests for untrained/fallback mode so backend + frontend run smoothly without checkpoints or Postgres."""

import json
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
from backend.app.model_manager.registry import reset_registry
from backend.app.services.chat_service import reset_generation_state


def _parse_sse(raw_text: str) -> list[dict]:
    normalized = raw_text.replace("\r\n", "\n")
    events = []
    for block in normalized.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if data_lines:
            events.append({"event": event_name, "data": json.loads("\n".join(data_lines))})
    return events


@pytest.mark.asyncio
async def test_untrained_fallback_end_to_end(tmp_path: Path):
    """When artifacts & registry are empty, fallback models power health, models, chat, and SSE."""
    empty_artifacts = tmp_path / "empty_artifacts"
    empty_artifacts.mkdir(parents=True, exist_ok=True)
    reg_path = empty_artifacts / "model_registry.json"
    db_path = tmp_path / "fallback_test.db"

    orig_artifacts = settings.artifacts_dir
    orig_reg = settings.model_registry_path
    orig_fallback_models = settings.enable_fallback_models
    orig_auth = settings.enable_auth

    try:
        db = DatabaseManager(f"sqlite+aiosqlite:///{db_path}")
        await db.create_tables()
        set_db_manager(db)

        settings.artifacts_dir = str(empty_artifacts)
        settings.model_registry_path = str(reg_path)
        settings.enable_fallback_models = True
        settings.enable_auth = False

        reset_registry(reg_path)
        set_model_manager(
            ModelManager(device=torch.device("cpu"), dtype=torch.float32, max_loaded_models=1)
        )
        reset_generation_state()
        await init_model_manager()

        # In-memory fallback must not pollute model_registry.json on disk
        assert not reg_path.exists()

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            r_ready = await client.get("/api/ready")
            assert r_ready.status_code == 200
            assert r_ready.json()["ready"] is True

            r_models = await client.get("/api/models")
            assert r_models.status_code == 200
            model_ids = {m["model_id"] for m in r_models.json()["models"]}
            assert model_ids == {"gpt-instruct", "gpt-base"}

            # Load & switch models cleanly via LRU cache
            assert (await client.post("/api/models/gpt-instruct/load")).status_code == 200
            assert (await client.post("/api/models/gpt-base/load")).status_code == 200
            assert (await client.get("/api/models/gpt-base/status")).json()["loaded"] is True
            assert (await client.get("/api/models/gpt-instruct/status")).json()["loaded"] is False

            r_health = await client.get("/api/health")
            assert r_health.status_code == 200
            assert r_health.json()["checks"]["model_manager"]["fallback_active"] is True

            # Non-streaming chat works even when optional `generation` is omitted
            r_chat = await client.post(
                "/api/chat",
                json={"model": "gpt-instruct", "message": "Hello Ben!", "stream": False},
            )
            assert r_chat.status_code == 200
            chat_data = r_chat.json()
            assert "Demo Fallback Mode" in chat_data["message"]
            conv_id = chat_data["conversation_id"]

            # Streaming SSE chat works on existing conversation
            r_stream = await client.post(
                "/api/chat/stream",
                json={
                    "model": "gpt-base",
                    "conversation_id": conv_id,
                    "message": "Show a python example",
                    "stream": True,
                },
            )
            assert r_stream.status_code == 200
            events = _parse_sse(r_stream.text)
            assert any(e["event"] == "token" for e in events)
            assert events[-1]["event"] == "done"
            assert events[-1]["data"]["finish_reason"] == "stop"

            r_conv = await client.get(f"/api/conversations/{conv_id}?include_messages=true")
            assert r_conv.status_code == 200
            assert len(r_conv.json()["messages"]) == 4

        await db.close()
    finally:
        set_model_manager(None)
        reset_registry(None)
        reset_generation_state()
        set_db_manager(None)
        settings.artifacts_dir = orig_artifacts
        settings.model_registry_path = orig_reg
        settings.enable_fallback_models = orig_fallback_models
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
