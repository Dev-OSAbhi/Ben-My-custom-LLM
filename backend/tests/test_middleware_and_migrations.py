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
    assert {"users", "models", "conversations", "messages", "rate_limits", "alembic_version"}.issubset(
        tables
    )
    conv_cols = {c["name"] for c in inspector.get_columns("conversations")}
    assert "user_id" in conv_cols
    user_cols = {c["name"] for c in inspector.get_columns("users")}
    assert {"id", "google_sub", "email", "name", "picture", "role", "is_active"}.issubset(user_cols)
    sync_engine.dispose()

    command.downgrade(cfg, "base")
    sync_engine = create_engine(f"sqlite:///{db_file}")
    inspector = inspect(sync_engine)
    tables_after = set(inspector.get_table_names())
    assert "conversations" not in tables_after
    assert "users" not in tables_after
    sync_engine.dispose()


@pytest.mark.asyncio
async def test_user_scoped_conversation_repository_isolation(tmp_path: Path):
    from backend.app.db import (
        Conversation,
        ConversationRepository,
        DatabaseManager,
        User,
        UserRepository,
    )

    db_file = tmp_path / "user_scope_test.db"
    db = DatabaseManager(f"sqlite+aiosqlite:///{db_file}")
    await db.create_tables()

    try:
        async with db.session() as session:
            user_repo = UserRepository(session)
            conv_repo = ConversationRepository(session)

            alice = await user_repo.create(
                User(google_sub="google-sub-alice", email="alice@example.com", name="Alice")
            )
            bob = await user_repo.create(
                User(google_sub="google-sub-bob", email="bob@example.com", name="Bob")
            )

            c_alice = await conv_repo.create(
                Conversation(user_id=alice.id, title="Alice chat", model_key="gpt-base")
            )
            c_bob = await conv_repo.create(
                Conversation(user_id=bob.id, title="Bob chat", model_key="gpt-base")
            )

            alice_list = list(await conv_repo.list(user_id=alice.id))
            bob_list = list(await conv_repo.list(user_id=bob.id))
            assert [c.id for c in alice_list] == [c_alice.id]
            assert [c.id for c in bob_list] == [c_bob.id]
            assert await conv_repo.count(user_id=alice.id) == 1
            assert await conv_repo.get_by_id(c_bob.id, user_id=alice.id) is None
            assert await conv_repo.delete(c_bob.id, user_id=alice.id) is False
            assert await conv_repo.delete(c_alice.id, user_id=alice.id) is True
    finally:
        await db.close()
