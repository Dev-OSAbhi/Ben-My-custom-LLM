"""Tests for auth, persistent rate limiting, request tracking middleware, and Alembic migrations."""

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from backend.app.config import settings


@pytest.mark.asyncio
async def test_request_tracking_and_auth_middleware(client):
    # Request tracking headers
    r = await client.get("/api/models")
    assert r.status_code == 200
    assert "X-Request-ID" in r.headers
    assert "X-Response-Time" in r.headers

    # Enable JWT auth
    settings.enable_auth = True
    try:
        # Health remains public
        r_health = await client.get("/api/health")
        assert r_health.status_code == 200

        # Protected endpoint rejects missing token
        r_unauth = await client.get("/api/models")
        assert r_unauth.status_code == 401

        # Issue token via /api/auth/token
        r_tok = await client.post(
            "/api/auth/token",
            json={
                "username": settings.auth_demo_username,
                "password": settings.auth_demo_password,
            },
        )
        assert r_tok.status_code == 200
        token = r_tok.json()["access_token"]

        r_auth = await client.get("/api/models", headers={"Authorization": f"Bearer {token}"})
        assert r_auth.status_code == 200

        r_me = await client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert r_me.status_code == 200
        assert r_me.json()["authenticated"] is True
        assert r_me.json()["user"]["sub"] == settings.auth_demo_username
    finally:
        settings.enable_auth = False


@pytest.mark.asyncio
async def test_persistent_rate_limiting(client):
    # Test RateLimitRepository + middleware headers
    r1 = await client.get("/api/models")
    assert r1.status_code == 200
    assert "X-RateLimit-Limit" in r1.headers
    assert "X-RateLimit-Remaining" in r1.headers

    # Check persistent entries were written to SQLite rate_limits table
    from sqlalchemy import func, select

    from backend.app.db.connection import get_db_manager
    from backend.app.db.models import RateLimitEntry

    async with get_db_manager().session() as session:
        count = (await session.execute(select(func.count(RateLimitEntry.id)))).scalar_one()
        assert count >= 1


def test_alembic_upgrade_and_downgrade(tmp_path: Path):
    db_file = tmp_path / "alembic_test.db"
    cfg = Config("backend/alembic.ini")
    cfg.set_main_option("sqlalchemy.url", f"sqlite+aiosqlite:///{db_file}")

    command.upgrade(cfg, "head")

    sync_engine = create_engine(f"sqlite:///{db_file}")
    inspector = inspect(sync_engine)
    tables = set(inspector.get_table_names())
    assert {"models", "conversations", "messages", "rate_limits", "alembic_version"}.issubset(tables)
    sync_engine.dispose()

    command.downgrade(cfg, "base")
    sync_engine = create_engine(f"sqlite:///{db_file}")
    inspector = inspect(sync_engine)
    tables_after = set(inspector.get_table_names())
    assert "conversations" not in tables_after
    sync_engine.dispose()
