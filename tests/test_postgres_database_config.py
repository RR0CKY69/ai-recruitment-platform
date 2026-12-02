from __future__ import annotations

import os

import pytest

from tests.postgres_conftest import (
    ALLOWED_TEST_DATABASE_NAMES,
    TEST_DATABASE_URL_ENV,
    _validate_test_database_url,
)


def test_missing_test_database_url_fails_without_connecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(TEST_DATABASE_URL_ENV, raising=False)
    with pytest.raises(RuntimeError, match="is not set"):
        _validate_test_database_url(None)


def test_protected_database_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "postgresql+psycopg://user:pass@localhost:5432/recruitment_db"
    monkeypatch.setenv(TEST_DATABASE_URL_ENV, url)
    with pytest.raises(RuntimeError, match="protected database"):
        _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))


def test_similar_database_name_is_not_approved(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "postgresql+psycopg://user:pass@localhost:5432/recruitment_db_backup"
    monkeypatch.setenv(TEST_DATABASE_URL_ENV, url)
    with pytest.raises(RuntimeError, match="approved local test database"):
        _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))


@pytest.mark.parametrize(
    "host",
    [
        "db.example.com",
        "ep-cool-lab-123456.us-east-2.aws.neon.tech",
        "192.168.1.50",
    ],
)
def test_nonlocal_hosts_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
    host: str,
) -> None:
    url = f"postgresql+psycopg://user:pass@{host}:5432/apex_recruit_test_local"
    monkeypatch.setenv(TEST_DATABASE_URL_ENV, url)
    with pytest.raises(RuntimeError, match="local PostgreSQL server"):
        _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))


def test_url_without_host_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "postgresql+psycopg:///apex_recruit_test_local"
    monkeypatch.setenv(TEST_DATABASE_URL_ENV, url)
    with pytest.raises(RuntimeError, match="local PostgreSQL server"):
        _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))


def test_validation_errors_do_not_expose_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "private-test-password"
    urls = (
        f"postgresql+psycopg://user:{secret}@db.example.com:5432/apex_recruit_test_local",
        f"postgresql+psycopg://user:{secret}@localhost:5432/recruitment_db",
        f"postgresql+psycopg://user:{secret}@localhost:5432/not_approved_db",
    )
    for url in urls:
        monkeypatch.setenv(TEST_DATABASE_URL_ENV, url)
        with pytest.raises(RuntimeError) as exc_info:
            _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))
        message = str(exc_info.value)
        assert secret not in message
        assert "user:" not in message
        assert url not in message


def test_protected_name_in_password_is_not_a_database_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "postgresql+psycopg://user:recruitment_db_secret@localhost:5432/apex_recruit_test_local"
    monkeypatch.setenv(TEST_DATABASE_URL_ENV, url)
    assert _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV)) == url


def test_protected_name_in_query_is_not_a_database_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = (
        "postgresql+psycopg://user:pass@localhost:5432/"
        "apex_recruit_test_local?options=recruitment_db"
    )
    monkeypatch.setenv(TEST_DATABASE_URL_ENV, url)
    assert _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV)) == url


def test_non_postgresql_url_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(TEST_DATABASE_URL_ENV, "sqlite+pysqlite:///:memory:")
    with pytest.raises(RuntimeError, match="PostgreSQL URL"):
        _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV))


def test_approved_local_database_name_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for database_name in ALLOWED_TEST_DATABASE_NAMES:
        url = f"postgresql+psycopg://user:pass@localhost:5432/{database_name}"
        monkeypatch.setenv(TEST_DATABASE_URL_ENV, url)
        assert _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV)) == url


def test_ipv4_loopback_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "postgresql+psycopg://user:pass@127.0.0.1:1234/apex_recruit_test_local"
    monkeypatch.setenv(TEST_DATABASE_URL_ENV, url)
    assert _validate_test_database_url(os.getenv(TEST_DATABASE_URL_ENV)) == url
