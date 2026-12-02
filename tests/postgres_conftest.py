"""PostgreSQL integration test fixtures.

Provides a dedicated PostgreSQL test database fixture with transaction-level
isolation. Existing SQLite fixtures and tests in tests/conftest.py are
preserved unchanged.

To use:
    Set TEST_DATABASE_URL in the ignored root .env.test file, then run:
    python -m pytest tests/postgres -q
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from ipaddress import ip_address
from pathlib import Path

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from ml_project.api.dependencies import get_api_session
from ml_project.api.main import app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env.test", override=False)

TEST_DATABASE_URL_ENV = "TEST_DATABASE_URL"
PROTECTED_DATABASE_NAME = "recruitment_db"
ALLOWED_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1"})
ALLOWED_TEST_DATABASE_NAMES = frozenset({"apex_recruit_test_local"})


def _validate_test_database_url(url: str | None) -> str:
    """Validate TEST_DATABASE_URL is set and safe for testing.

    Raises RuntimeError if the URL is missing, is not a PostgreSQL URL,
    does not target localhost, targets the protected application database,
    or names a database outside the approved local test databases.
    Error messages never include credentials or full connection strings.
    """
    if not url:
        raise RuntimeError(
            f"{TEST_DATABASE_URL_ENV} is not set. "
            "Set it in the ignored root .env.test file to the dedicated local "
            "PostgreSQL test database URL."
        )

    if not url.startswith("postgresql+"):
        scheme = url.split("://")[0] if "://" in url else url
        raise RuntimeError(
            f"{TEST_DATABASE_URL_ENV} must be a PostgreSQL URL "
            f"(postgresql+...), got scheme: {scheme}"
        )

    try:
        parsed = make_url(url)
    except Exception:  # noqa: BLE001 - intentional broad catch for URL parsing safety
        raise RuntimeError(
            f"{TEST_DATABASE_URL_ENV} could not be parsed as a SQLAlchemy URL."
        ) from None

    host = parsed.host
    if not host or host not in ALLOWED_LOCAL_HOSTS:
        raise RuntimeError(
            f"{TEST_DATABASE_URL_ENV} must target a local PostgreSQL server "
            f"({' or '.join(sorted(ALLOWED_LOCAL_HOSTS))}); remote hosts are not allowed."
        )

    database_name = parsed.database
    if database_name == PROTECTED_DATABASE_NAME:
        raise RuntimeError(
            f"{TEST_DATABASE_URL_ENV} targets the protected database "
            f"'{PROTECTED_DATABASE_NAME}'. Use a dedicated test database instead."
        )

    if not database_name or database_name not in ALLOWED_TEST_DATABASE_NAMES:
        raise RuntimeError(
            f"{TEST_DATABASE_URL_ENV} must name an approved local test database "
            f"({' or '.join(sorted(ALLOWED_TEST_DATABASE_NAMES))}); "
            f"got: {database_name!r}"
        )

    return url


def _assert_test_database_identity(connection: Connection, url: str) -> None:
    """Reject local proxies or URLs that resolve to an unexpected database."""
    parsed = make_url(url)
    try:
        database, username, address, port = connection.execute(
            text(
                "SELECT current_database(), current_user, "
                "inet_server_addr()::text, inet_server_port()"
            )
        ).one()
    except SQLAlchemyError:
        raise RuntimeError(
            f"Could not verify the server identity for {TEST_DATABASE_URL_ENV}."
        ) from None

    try:
        loopback = address is not None and ip_address(address.split("/", 1)[0]).is_loopback
    except ValueError:
        loopback = False

    if (
        database != parsed.database
        or username != parsed.username
        or not loopback
        or port != (parsed.port or 5432)
    ):
        raise RuntimeError(
            f"{TEST_DATABASE_URL_ENV} did not connect to its expected local test database."
        )


@pytest.fixture
def postgres_client() -> Iterator[tuple[TestClient, sessionmaker]]:
    """Provide a FastAPI TestClient connected to a PostgreSQL test database.

    The fixture:
    - Requires TEST_DATABASE_URL environment variable
    - Validates it targets an approved local test database only
      (localhost/127.0.0.1, not the protected application database)
    - Creates a SQLAlchemy engine and connection
    - Begins an outer transaction for test isolation
    - Overrides get_api_session with a session factory using savepoints
      so application-level commits do not persist test data
    - Rolls back the outer transaction and disposes the engine on teardown

    Database identity is checked before each test connection is used.
    """
    url = _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))

    engine = create_engine(url, pool_pre_ping=True)
    connection = engine.connect()
    try:
        _assert_test_database_identity(connection, url)
        connection.rollback()
        transaction = connection.begin()
        session_factory = sessionmaker(
            bind=connection,
            expire_on_commit=False,
            join_transaction_mode="create_savepoint",
        )

        def override_session() -> Iterator[Session]:
            session = session_factory()
            try:
                yield session
            finally:
                session.close()

        previous_overrides = app.dependency_overrides.copy()
        app.dependency_overrides[get_api_session] = override_session
        try:
            with TestClient(app) as client:
                yield client, session_factory
        finally:
            app.dependency_overrides.clear()
            app.dependency_overrides.update(previous_overrides)
            transaction.rollback()
    finally:
        connection.close()
        engine.dispose()
