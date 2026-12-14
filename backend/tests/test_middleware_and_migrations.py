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


@pytest.mark.asyncio
async def test_google_oauth_jwt_and_endpoint_user_ownership(client, monkeypatch):
    import urllib.parse

    import httpx

    from backend.app.api import routes_auth

    orig_client_id = settings.google_client_id
    orig_client_secret = settings.google_client_secret
    orig_redirect = settings.google_redirect_uri
    orig_frontend = settings.frontend_url
    orig_auth = settings.enable_auth

    settings.google_client_id = "test-google-client-id"
    settings.google_client_secret = "test-google-client-secret"
    settings.google_redirect_uri = "http://localhost:8000/api/auth/google/callback"
    settings.frontend_url = "http://localhost:5173"
    settings.enable_auth = True

    active_google_profile = {
        "sub": "google-sub-1",
        "email": "alice@example.com",
        "email_verified": True,
        "name": "Alice",
        "picture": "https://example.com/alice.png",
    }

    class FakeResponse:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def json(self) -> dict:
            return self._payload

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, data=None, **kwargs):
            assert url == routes_auth.GOOGLE_TOKEN_URL
            return FakeResponse(200, {"access_token": "google-access-tok"})

        async def get(self, url: str, headers=None, params=None, **kwargs):
            if url == routes_auth.GOOGLE_USERINFO_URL:
                return FakeResponse(200, dict(active_google_profile))
            if url == routes_auth.GOOGLE_TOKENINFO_URL:
                return FakeResponse(
                    200,
                    {**active_google_profile, "aud": settings.google_client_id},
                )
            raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(routes_auth.httpx, "AsyncClient", FakeAsyncClient)
    # Silence httpx unused import check while confirming httpx was imported
    assert httpx is not None

    try:
        # 1. Unauthenticated access to conversations & chat is rejected
        assert (await client.get("/api/conversations")).status_code == 401
        assert (
            await client.post(
                "/api/chat",
                json={"model": "gpt-base", "message": "Hi", "stream": False},
            )
        ).status_code == 401

        # 2. Invalid OAuth state redirects with error
        r_bad_cb = await client.get(
            "/api/auth/google/callback",
            params={"code": "fake-code", "state": "tampered"},
            follow_redirects=False,
        )
        assert r_bad_cb.status_code == 302
        assert "#auth_error=" in r_bad_cb.headers["location"]

        # 3. Alice completes Google OAuth redirect flow
        r_login = await client.get("/api/auth/google/login", follow_redirects=False)
        assert r_login.status_code == 302
        parsed_google = urllib.parse.urlparse(r_login.headers["location"])
        assert parsed_google.netloc == "accounts.google.com"
        state = urllib.parse.parse_qs(parsed_google.query)["state"][0]

        r_cb = await client.get(
            "/api/auth/google/callback",
            params={"code": "alice-code", "state": state},
            follow_redirects=False,
        )
        assert r_cb.status_code == 302
        redirect_loc = r_cb.headers["location"]
        assert redirect_loc.startswith("http://localhost:5173/#token=")
        alice_jwt = urllib.parse.unquote(redirect_loc.split("#token=", 1)[1])

        # Verify /api/auth/me returns Alice's JWT claims
        r_me = await client.get("/api/auth/me", headers={"Authorization": f"Bearer {alice_jwt}"})
        assert r_me.status_code == 200
        assert r_me.json()["authenticated"] is True
        assert r_me.json()["user"]["email"] == "alice@example.com"

        # 4. Bob exchanges a Google ID token via POST /api/auth/google
        active_google_profile = {
            "sub": "google-sub-2",
            "email": "bob@example.com",
            "email_verified": True,
            "name": "Bob",
            "picture": "https://example.com/bob.png",
        }
        r_bob = await client.post("/api/auth/google", json={"id_token": "bob-id-token"})
        assert r_bob.status_code == 200
        bob_jwt = r_bob.json()["access_token"]

        alice_headers = {"Authorization": f"Bearer {alice_jwt}"}
        bob_headers = {"Authorization": f"Bearer {bob_jwt}"}

        # 5. Alice chats and creates a conversation; Bob creates a different conversation
        r_alice_chat = await client.post(
            "/api/chat",
            headers=alice_headers,
            json={
                "model": "gpt-base",
                "message": "Binary search is",
                "stream": False,
                "generation": {"max_new_tokens": 4, "temperature": 0.0, "top_k": 0, "top_p": 1.0},
            },
        )
        assert r_alice_chat.status_code == 200
        alice_conv_id = r_alice_chat.json()["conversation_id"]

        r_bob_conv = await client.post(
            "/api/conversations",
            headers=bob_headers,
            json={"title": "Bob private chat", "model_key": "gpt-base"},
        )
        assert r_bob_conv.status_code == 200
        bob_conv_id = r_bob_conv.json()["id"]

        # 6. Strict per-user list and cross-user isolation on conversation & chat endpoints
        alice_list = (await client.get("/api/conversations", headers=alice_headers)).json()
        assert [c["id"] for c in alice_list["conversations"]] == [alice_conv_id]

        bob_list = (await client.get("/api/conversations", headers=bob_headers)).json()
        assert [c["id"] for c in bob_list["conversations"]] == [bob_conv_id]

        assert (await client.get(f"/api/conversations/{alice_conv_id}", headers=bob_headers)).status_code == 404
        assert (
            await client.patch(
                f"/api/conversations/{alice_conv_id}",
                headers=bob_headers,
                json={"title": "Hijacked"},
            )
        ).status_code == 404
        assert (await client.delete(f"/api/conversations/{alice_conv_id}", headers=bob_headers)).status_code == 404
        assert (
            await client.get(f"/api/conversations/{alice_conv_id}/messages", headers=bob_headers)
        ).status_code == 404
        assert (
            await client.post(
                "/api/chat",
                headers=bob_headers,
                json={
                    "model": "gpt-base",
                    "conversation_id": alice_conv_id,
                    "message": "Read Alice context",
                    "stream": False,
                },
            )
        ).status_code == 404
        assert (
            await client.post(
                "/api/chat/stream",
                headers=bob_headers,
                json={
                    "model": "gpt-base",
                    "conversation_id": alice_conv_id,
                    "message": "Read Alice context",
                    "stream": True,
                },
            )
        ).status_code == 404
    finally:
        settings.google_client_id = orig_client_id
        settings.google_client_secret = orig_client_secret
        settings.google_redirect_uri = orig_redirect
        settings.frontend_url = orig_frontend
        settings.enable_auth = orig_auth


def test_normalize_async_url_for_neon_and_hosted_postgres():
    from sqlalchemy.dialects.postgresql.asyncpg import PGDialect_asyncpg
    from sqlalchemy.engine import make_url

    from backend.app.db.connection import _normalize_async_url

    neon_url = (
        "postgresql://neondb_owner:secret@ep-cool-rain-123.us-east-2.aws.neon.tech/"
        "neondb?sslmode=require&channel_binding=require"
    )
    normalized = _normalize_async_url(neon_url)
    assert normalized == (
        "postgresql+asyncpg://neondb_owner:secret@ep-cool-rain-123.us-east-2.aws.neon.tech/"
        "neondb?ssl=require"
    )

    _, connect_kwargs = PGDialect_asyncpg().create_connect_args(make_url(normalized))
    assert connect_kwargs["ssl"] == "require"
    assert "sslmode" not in connect_kwargs
    assert "channel_binding" not in connect_kwargs

    aiven_url = "postgres://avnadmin:pass@pg-host.aivencloud.com:12345/defaultdb?sslmode=require"
    assert _normalize_async_url(aiven_url) == (
        "postgresql+asyncpg://avnadmin:pass@pg-host.aivencloud.com:12345/defaultdb?ssl=require"
    )


def test_alembic_ini_defers_to_settings_database_url():
    cfg = Config("backend/alembic.ini")
    assert not cfg.get_main_option("sqlalchemy.url")


def test_settings_parses_plain_and_json_cors_origins(tmp_path: Path, monkeypatch):
    from pydantic_settings import DotEnvSettingsSource

    from backend.app.config import Settings

    plain_env = tmp_path / "plain.env"
    plain_env.write_text("CORS_ORIGINS=https://ben-my-custom-llm.vercel.app,http://localhost:5173\n")
    plain_data = DotEnvSettingsSource(Settings, env_file=plain_env)()
    assert Settings.model_validate(plain_data).cors_origins == [
        "https://ben-my-custom-llm.vercel.app",
        "http://localhost:5173",
    ]

    json_env = tmp_path / "json.env"
    json_env.write_text('CORS_ORIGINS=["https://ben-my-custom-llm.vercel.app"]\n')
    json_data = DotEnvSettingsSource(Settings, env_file=json_env)()
    assert Settings.model_validate(json_data).cors_origins == [
        "https://ben-my-custom-llm.vercel.app"
    ]

    monkeypatch.setenv("CORS_ORIGINS", "https://ben-my-custom-llm.vercel.app")
    assert Settings().cors_origins == ["https://ben-my-custom-llm.vercel.app"]
