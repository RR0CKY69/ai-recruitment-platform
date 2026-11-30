"""Tests for central DATABASE_URL normalization (B1).

The project installs psycopg 3 only. Any PostgreSQL URL form must therefore be
mapped to ``postgresql+psycopg`` at the single central layer, preserving
credentials, query parameters and connection options. SQLite must be untouched.
"""

from __future__ import annotations

import pytest
from sqlalchemy.engine import make_url

from ml_project.config import (
    PSYCOPG3_DRIVER,
    get_database_url,
    normalize_database_url,
)
from ml_project.database import create_database_engine

# ---------------------------------------------------------------------------
# B1: normalize_database_url - every supported PostgreSQL form
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "postgresql://user:secret@localhost:5432/app",
        "postgres://user:secret@localhost:5432/app",
        "postgresql+psycopg2://user:secret@localhost:5432/app",
        "postgresql+psycopg://user:secret@localhost:5432/app",
    ],
)
def test_all_postgres_forms_normalize_to_psycopg3(raw: str) -> None:
    normalized = normalize_database_url(raw)
    assert make_url(normalized).drivername == PSYCOPG3_DRIVER


def test_credentials_host_port_and_database_are_preserved() -> None:
    raw = "postgresql://app_user:s3cr3t@db.example.com:6543/recruitment"
    parsed = make_url(normalize_database_url(raw))

    assert parsed.username == "app_user"
    assert parsed.password == "s3cr3t"
    assert parsed.host == "db.example.com"
    assert parsed.port == 6543
    assert parsed.database == "recruitment"


def test_neon_style_query_parameters_are_preserved() -> None:
    raw = (
        "postgresql://owner:pw@ep-example.c-2.ap-southeast-1.aws.neon.tech/neondb"
        "?sslmode=require&channel_binding=require&connect_timeout=10"
    )
    parsed = make_url(normalize_database_url(raw))

    assert parsed.drivername == PSYCOPG3_DRIVER
    assert dict(parsed.query) == {
        "sslmode": "require",
        "channel_binding": "require",
        "connect_timeout": "10",
    }


def test_percent_encoded_password_is_preserved() -> None:
    raw = "postgresql://u:p%40ss%3Aword@localhost/app"
    parsed = make_url(normalize_database_url(raw))

    assert parsed.drivername == PSYCOPG3_DRIVER
    assert parsed.password == "p@ss:word"


def test_already_normalized_url_is_unchanged() -> None:
    raw = "postgresql+psycopg://u:p@localhost/app?sslmode=require"
    assert normalize_database_url(raw) == raw


@pytest.mark.parametrize(
    "raw",
    [
        "sqlite+pysqlite:///:memory:",
        "sqlite+pysqlite:///relative.db",
        "sqlite:///C:/data/app.db",
    ],
)
def test_sqlite_urls_are_untouched(raw: str) -> None:
    assert normalize_database_url(raw) == raw


def test_non_string_values_pass_through() -> None:
    assert normalize_database_url("") == ""


# ---------------------------------------------------------------------------
# B1: get_database_url and engine construction use the same normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "postgresql://user:secret@localhost/app?sslmode=require",
        "postgres://user:secret@localhost/app",
        "postgresql+psycopg2://user:secret@localhost/app",
    ],
)
def test_get_database_url_normalizes_environment_value(monkeypatch, raw: str) -> None:
    monkeypatch.setenv("DATABASE_URL", raw)
    normalized = get_database_url()

    assert make_url(normalized).drivername == PSYCOPG3_DRIVER
    # Query options survive the round trip through config.
    assert dict(make_url(normalized).query).get("sslmode") == (
        "require" if "sslmode" in raw else None
    )


def test_get_database_url_keeps_sqlite(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite+pysqlite:///:memory:")
    assert get_database_url() == "sqlite+pysqlite:///:memory:"


def test_explicit_engine_url_normalizes_bare_postgres(monkeypatch) -> None:
    """create_database_engine(url) must not require psycopg2 to be installed."""

    # No connection is opened; only URL resolution is exercised.
    engine = create_database_engine("postgresql://user:secret@localhost/app?sslmode=require")
    try:
        assert engine.dialect.driver == "psycopg"
        assert engine.dialect.name == "postgresql"
    finally:
        engine.dispose()


def test_alembic_environment_shares_the_single_normalization(monkeypatch) -> None:
    """migrations/env.py must not carry its own duplicate normalization."""

    from pathlib import Path

    source = Path("migrations/env.py").read_text(encoding="utf-8")
    assert "normalize_database_url" not in source or "get_database_url" in source
    assert 'url.set(drivername="postgresql+psycopg")' not in source
    # It relies on the central helper instead.
    assert "from ml_project.config import get_database_url" in source

    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost/app")
    assert make_url(get_database_url()).drivername == PSYCOPG3_DRIVER


def test_psycopg2_is_not_required() -> None:
    """Guard: the project ships psycopg 3; normalization must not rely on v2."""

    url = normalize_database_url("postgresql://u:p@localhost/app")
    assert make_url(url).drivername == "postgresql+psycopg"
    assert "psycopg2" not in url
