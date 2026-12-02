"""PostgreSQL integration test conftest.

Re-exports the postgres_client fixture from tests.postgres_conftest so it is
available to all tests under tests/postgres/ without modifying existing files.
The shared fixture is already restricted to approved local test databases
(localhost/127.0.0.1 only; remote/cloud hosts rejected by the validator).
Also provides a JWT test configuration fixture so token creation and
verification in the PostgreSQL auth tests use the same explicit test
configuration as the SQLite auth tests.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from ml_project.api.dependencies import get_api_session
from ml_project.api.main import app
from tests.postgres_conftest import (
    PROJECT_ROOT,
    TEST_DATABASE_URL_ENV,
    _assert_test_database_identity,
    _validate_test_database_url,
    postgres_client,
)

TEST_JWT_SECRET = "test-only-secret-key-with-at-least-32-bytes"
TEST_JWT_ISSUER = "test-auth-api"
TEST_JWT_AUDIENCE = "test-clients"

__all__ = ["jwt_test_configuration", "postgres_client"]


@pytest.fixture(scope="session", autouse=True)
def migrated_postgres_test_database() -> Iterator[None]:
    """Verify the isolated database, apply real migrations, and restore env."""
    url = _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))
    previous_database_url = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = url
    engine = create_engine(url, pool_pre_ping=True)
    try:
        with engine.connect() as connection:
            _assert_test_database_identity(connection, url)

        config = Config(str(PROJECT_ROOT / "alembic.ini"))
        config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
        command.upgrade(config, "head")

        expected_heads = set(ScriptDirectory.from_config(config).get_heads())
        with engine.connect() as connection:
            _assert_test_database_identity(connection, url)
            schema = inspect(connection)
            if not schema.has_table("alembic_version"):
                raise RuntimeError("Alembic did not create its version table.")
            actual_heads = set(
                connection.execute(text("SELECT version_num FROM alembic_version")).scalars()
            )
            if actual_heads != expected_heads:
                raise RuntimeError("The test database schema is not at the Alembic head.")
            required_tables = {
                "users",
                "workspaces",
                "workspace_members",
                "jobs",
                "candidates",
                "job_candidates",
                "match_results",
                "shortlists",
                "evaluation_labels",
                "evaluation_notes",
                "refresh_sessions",
                "audit_logs",
            }
            missing_tables = required_tables - set(schema.get_table_names(schema="public"))
            if missing_tables:
                raise RuntimeError(
                    "Alembic completed but required test schema tables are missing: "
                    + ", ".join(sorted(missing_tables))
                )

        yield
    finally:
        engine.dispose()
        if previous_database_url is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = previous_database_url


@pytest.fixture
def jwt_test_configuration(monkeypatch: pytest.MonkeyPatch):
    """Configure JWT signing/verification to use explicit test values.

    The application signs access tokens using get_jwt_settings(), which reads
    JWT_SECRET_KEY / JWT_ISSUER / JWT_AUDIENCE from the environment (loaded
    from .env) on every call. Without this fixture the PostgreSQL client signs
    tokens with the real .env secret while tests decode them with
    TEST_JWT_SECRET, raising jwt.InvalidSignatureError. This fixture mirrors
    tests/test_auth_api.py by overriding the environment so the same explicit
    test configuration is used to create and verify tokens.
    """
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_JWT_SECRET)
    monkeypatch.setenv("JWT_ISSUER", TEST_JWT_ISSUER)
    monkeypatch.setenv("JWT_AUDIENCE", TEST_JWT_AUDIENCE)
    yield


@pytest.fixture
def postgres_concurrency_client() -> Iterator[tuple[TestClient, sessionmaker[Session]]]:
    """Provide independent PostgreSQL sessions for concurrent API requests.

    Strictly restricted to the approved local test database.
    Unlike postgres_client, requests commit through independent connections.
    """
    url = _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))

    engine = create_engine(
        url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=0,
    )
    previous_overrides = app.dependency_overrides.copy()
    try:
        with engine.connect() as connection:
            _assert_test_database_identity(connection, url)

        session_factory = sessionmaker(
            bind=engine,
            expire_on_commit=False,
        )

        def override_session() -> Iterator[Session]:
            with session_factory() as session:
                yield session

        app.dependency_overrides[get_api_session] = override_session
        with TestClient(app) as client:
            yield client, session_factory
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)
        engine.dispose()
