"""Database connection and session management."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from backend.app.config import settings
from backend.app.db.models import Base

logger = logging.getLogger(__name__)


def _normalize_async_url(url: str) -> str:
    url = url.strip()
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+asyncpg://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
    elif url.startswith("sqlite://") and "+aiosqlite" not in url:
        return url.replace("sqlite://", "sqlite+aiosqlite://", 1)

    if url.startswith("postgresql+asyncpg://"):
        parts = urlsplit(url)
        if parts.query:
            params = parse_qsl(parts.query, keep_blank_values=True)
            has_ssl = any(k == "ssl" for k, _ in params)
            cleaned: list[tuple[str, str]] = []
            for key, value in params:
                if key == "sslmode":
                    if not has_ssl and value:
                        cleaned.append(("ssl", value))
                        has_ssl = True
                    continue
                if key == "channel_binding":
                    continue
                cleaned.append((key, value))
            url = urlunsplit(
                (parts.scheme, parts.netloc, parts.path, urlencode(cleaned), parts.fragment)
            )
    return url


class DatabaseManager:
    """Manages database connections and sessions."""

    def __init__(self, database_url: Optional[str] = None):
        self.database_url = _normalize_async_url(database_url or settings.database_url)
        self._engine: Optional[AsyncEngine] = None
        self._session_factory: Optional[async_sessionmaker[AsyncSession]] = None

    @property
    def engine(self) -> AsyncEngine:
        if self._engine is None:
            is_sqlite = self.database_url.startswith("sqlite")
            kwargs: dict = {"echo": settings.debug}
            if is_sqlite:
                kwargs["poolclass"] = NullPool
                kwargs["connect_args"] = {"check_same_thread": False}
            else:
                kwargs["pool_size"] = settings.database_pool_size
                kwargs["max_overflow"] = settings.database_max_overflow
                kwargs["pool_pre_ping"] = True
            self._engine = create_async_engine(self.database_url, **kwargs)
        return self._engine

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        if self._session_factory is None:
            self._session_factory = async_sessionmaker(
                self.engine,
                class_=AsyncSession,
                expire_on_commit=False,
                autoflush=False,
            )
        return self._session_factory

    @staticmethod
    def _ensure_sqlite_schema(sync_conn) -> None:
        inspector = inspect(sync_conn)
        if "conversations" in inspector.get_table_names():
            cols = {col["name"] for col in inspector.get_columns("conversations")}
            if "user_id" not in cols:
                sync_conn.execute(
                    text(
                        "ALTER TABLE conversations ADD COLUMN user_id CHAR(32) REFERENCES users(id) ON DELETE CASCADE"
                    )
                )
                sync_conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_conversations_user_id ON conversations (user_id)"
                    )
                )
                sync_conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_conversations_user_updated ON conversations (user_id, updated_at)"
                    )
                )

    async def create_tables(self):
        """Create all tables."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            if conn.dialect.name == "sqlite":
                await conn.run_sync(self._ensure_sqlite_schema)

    async def drop_tables(self):
        """Drop all tables."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)

    @asynccontextmanager
    async def session(self) -> AsyncGenerator[AsyncSession, None]:
        """Get a database session."""
        async with self.session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise
            finally:
                await session.close()

    async def close(self):
        """Close database connections."""
        if self._engine:
            await self._engine.dispose()
            self._engine = None
            self._session_factory = None


_db_manager: Optional[DatabaseManager] = None


def get_db_manager() -> DatabaseManager:
    """Get or create global database manager."""
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
    return _db_manager


def set_db_manager(manager: Optional[DatabaseManager]):
    """Override global database manager (useful for tests)."""
    global _db_manager
    _db_manager = manager


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency for database session."""
    db = get_db_manager()
    async with db.session() as session:
        yield session


async def init_db():
    """Initialize database on startup, falling back to local SQLite if primary DB is unreachable."""
    db = get_db_manager()
    try:
        await db.create_tables()
    except Exception as exc:
        if db.database_url.startswith("sqlite") or not settings.fallback_to_sqlite:
            raise
        logger.warning(
            "Primary database (%s) unavailable (%s); falling back to SQLite at %s",
            db.database_url,
            exc,
            settings.sqlite_fallback_url,
        )
        await db.close()
        sqlite_url = _normalize_async_url(settings.sqlite_fallback_url)
        db_file_part = sqlite_url.split("///", 1)[-1]
        if db_file_part and db_file_part != ":memory:":
            Path(db_file_part).parent.mkdir(parents=True, exist_ok=True)
        fallback_db = DatabaseManager(sqlite_url)
        await fallback_db.create_tables()
        set_db_manager(fallback_db)


async def close_db():
    """Close database on shutdown."""
    db = get_db_manager()
    await db.close()
