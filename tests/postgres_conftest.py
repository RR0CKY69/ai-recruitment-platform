"""PostgreSQL integration test fixtures.

Provides a dedicated PostgreSQL test database fixture with transaction-level
isolation. Existing SQLite fixtures and tests in tests/conftest.py are
preserved unchanged.

To use:
    export TEST_DATABASE_URL="postgresql+psycopg://user:pass@localhost:5432/recruitment_test_db"
    python -m pytest tests/test_auth_api.py -q
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from ml_project.api.dependencies import get_api_session
from ml_project.api.main import app

TEST_DATABASE_URL_ENV = "TEST_DATABASE_URL"
PROTECTED_DATABASE_NAME = "recruitment_db"
ALLOWED_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1"})
ALLOWED_TEST_DATABASE_NAMES = frozenset({"apex_recruit_test", "recruitment_test_db"})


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
            "Set it to a dedicated local PostgreSQL test database URL "
            "(e.g. postgresql+psycopg://user:pass@localhost:5432/recruitment_test_db)."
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


def _database_name_from_url(url: str) -> str | None:
    """Extract the database name from a SQLAlchemy database URL."""
    try:
        parsed = make_url(url)
    except Exception:  # noqa: BLE001 - intentional broad catch for URL parsing safety
        return None
    return parsed.database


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

    Does not create or drop databases, does not run migrations, and does not
    execute destructive SQL.
    """
    url = _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))

    engine = create_engine(url, pool_pre_ping=True)
    connection = engine.connect()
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
        connection.close()
        engine.dispose()


def test_validate_test_database_url_missing(monkeypatch):
    """Missing TEST_DATABASE_URL raises a safe error without connecting."""
    monkeypatch.delenv(TEST_DATABASE_URL_ENV, raising=False)
    with pytest.raises(RuntimeError, match="is not set"):
        _validate_test_database_url(None)


def test_validate_test_database_url_protected_db(monkeypatch):
    """URL targeting recruitment_db raises a safe error without connecting."""
    monkeypatch.setenv(
        TEST_DATABASE_URL_ENV,
        "postgresql+psycopg://user:pass@localhost:5432/recruitment_db",
    )
    with pytest.raises(RuntimeError, match="protected database"):
        _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))


def test_validate_test_database_url_similar_name_rejected(monkeypatch):
    """Database name recruitment_db_backup is rejected (approved names only)."""
    monkeypatch.setenv(
        TEST_DATABASE_URL_ENV,
        "postgresql+psycopg://user:pass@localhost:5432/recruitment_db_backup",
    )
    with pytest.raises(RuntimeError, match="approved local test database"):
        _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))


def test_validate_test_database_url_remote_host_rejected(monkeypatch):
    """Remote hosts (including cloud endpoints) are rejected without connecting."""
    for url in (
        "postgresql+psycopg://user:pass@db.example.com:5432/apex_recruit_test",
        "postgresql+psycopg://user:pass@ep-cool-lab-123456.us-east-2.aws.neon.tech/apex_recruit_test",
        "postgresql+psycopg://user:pass@192.168.1.50:5432/apex_recruit_test",
    ):
        monkeypatch.setenv(TEST_DATABASE_URL_ENV, url)
        with pytest.raises(RuntimeError, match="local PostgreSQL server"):
            _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))


def test_validate_test_database_url_missing_host_rejected(monkeypatch):
    """URLs without an explicit host are rejected without connecting."""
    monkeypatch.setenv(
        TEST_DATABASE_URL_ENV,
        "postgresql+psycopg:///apex_recruit_test",
    )
    with pytest.raises(RuntimeError, match="local PostgreSQL server"):
        _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))


def test_validate_test_database_url_error_messages_have_no_credentials(monkeypatch):
    """Validator error messages never contain the password or full URL."""
    secret = "super-secret-password"
    for url in (
        f"postgresql+psycopg://user:{secret}@db.example.com:5432/apex_recruit_test",
        f"postgresql+psycopg://user:{secret}@localhost:5432/recruitment_db",
        f"postgresql+psycopg://user:{secret}@localhost:5432/not_approved_db",
    ):
        monkeypatch.setenv(TEST_DATABASE_URL_ENV, url)
        with pytest.raises(RuntimeError) as exc_info:
            _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))
        message = str(exc_info.value)
        assert secret not in message
        assert "user:" not in message
        assert url not in message


def test_validate_test_database_url_password_contains_protected_name(monkeypatch):
    """recruitment_db in the password is accepted when the database name differs."""
    monkeypatch.setenv(
        TEST_DATABASE_URL_ENV,
        "postgresql+psycopg://user:recruitment_db_secret@localhost:5432/apex_recruit_test",
    )
    result = _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))
    assert result == "postgresql+psycopg://user:recruitment_db_secret@localhost:5432/apex_recruit_test"


def test_validate_test_database_url_query_contains_protected_name(monkeypatch):
    """recruitment_db in a query parameter is accepted when the database name differs."""
    monkeypatch.setenv(
        TEST_DATABASE_URL_ENV,
        "postgresql+psycopg://user:pass@localhost:5432/apex_recruit_test?options=recruitment_db",
    )
    result = _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))
    assert result == "postgresql+psycopg://user:pass@localhost:5432/apex_recruit_test?options=recruitment_db"


def test_validate_test_database_url_non_postgresql(monkeypatch):
    """Non-PostgreSQL URL raises a safe error without connecting."""
    monkeypatch.setenv(TEST_DATABASE_URL_ENV, "sqlite+pysqlite:///:memory:")
    with pytest.raises(RuntimeError, match="PostgreSQL URL"):
        _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))


def test_validate_test_database_url_valid(monkeypatch):
    """Approved local test database URLs pass validation."""
    for database_name in sorted(ALLOWED_TEST_DATABASE_NAMES):
        url = f"postgresql+psycopg://user:pass@localhost:5432/{database_name}"
        monkeypatch.setenv(TEST_DATABASE_URL_ENV, url)
        result = _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))
        assert result == url


def test_validate_test_database_url_valid_127_0_0_1(monkeypatch):
    """The 127.0.0.1 loopback address is accepted like localhost."""
    url = "postgresql+psycopg://user:pass@127.0.0.1:1234/apex_recruit_test"
    monkeypatch.setenv(TEST_DATABASE_URL_ENV, url)
    result = _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))
    assert result == url
