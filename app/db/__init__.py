"""Database configuration and connection management."""
import re
from typing import AsyncGenerator
import asyncpg
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.config import get_settings


async def ensure_database_exists(database_url: str | None = None) -> bool:
    """
    Ensure the target PostgreSQL database exists.
    If it doesn't exist, connect to the default 'postgres' database and create it.
    """
    url = database_url or get_settings().database_url
    if not url:
        return False

    # Convert sqlalchemy driver prefix for asyncpg
    clean_url = url
    if clean_url.startswith("postgresql+asyncpg://"):
        clean_url = "postgresql://" + clean_url[len("postgresql+asyncpg://"):]
    elif clean_url.startswith("postgresql+psycopg2://"):
        clean_url = "postgresql://" + clean_url[len("postgresql+psycopg2://"):]

    if not clean_url.startswith("postgresql://") and not clean_url.startswith("postgres://"):
        return False

    try:
        # Extract target database name from URL
        # E.g. postgresql://user:pass@host:port/dbname
        match = re.search(r"^(postgres(?:ql)?://[^/]+/)([^?]+)(.*)$", clean_url)
        if not match:
            return False

        base_dsn, target_db, query_params = match.groups()
        if target_db.lower() in ("postgres", "template1"):
            return True

        maintenance_dsn = f"{base_dsn}postgres{query_params}"
        conn = await asyncpg.connect(dsn=maintenance_dsn, timeout=5.0)
        try:
            exists = await conn.fetchval(
                "SELECT 1 FROM pg_database WHERE datname = $1", target_db
            )
            if not exists:
                # Sanitize database name before DDL
                safe_db_name = re.sub(r"[^a-zA-Z0-9_]", "", target_db)
                if safe_db_name:
                    await conn.execute(f'CREATE DATABASE "{safe_db_name}"')
                    print(f"Auto-created PostgreSQL database '{safe_db_name}' successfully")
            return True
        finally:
            await conn.close()
    except Exception as e:
        # If connection fails or credentials aren't ready, let fallback handling continue
        print(f"Database availability check: {e}")
        return False


class Database:
    """Database connection manager."""

    def __init__(self, database_url: str | None = None):
        """Initialize database connection."""
        settings = get_settings()
        self.database_url = database_url or settings.database_url
        self._engine: AsyncEngine | None = None
        self._session_factory: sessionmaker | None = None

    @property
    def engine(self) -> AsyncEngine:
        """Get or create async engine."""
        if self._engine is None:
            self._engine = create_async_engine(
                self.database_url,
                echo=get_settings().debug,
                pool_pre_ping=True,
                pool_size=10,
                max_overflow=20,
            )
        return self._engine

    @property
    def session_factory(self) -> sessionmaker:
        """Get or create session factory."""
        if self._session_factory is None:
            self._session_factory = sessionmaker(
                self.engine,
                class_=AsyncSession,
                expire_on_commit=False,
            )
        return self._session_factory

    async def get_session(self) -> AsyncGenerator[AsyncSession, None]:
        """Get async database session."""
        async with self.session_factory() as session:
            yield session

    async def close(self) -> None:
        """Close database connections."""
        if self._engine:
            await self._engine.dispose()
            self._engine = None


# Global database instance
_database: Database | None = None


def get_database() -> Database:
    """Get or create database instance."""
    global _database
    if _database is None:
        _database = Database()
    return _database


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency for database session."""
    db = get_database()
    async for session in db.get_session():
        yield session