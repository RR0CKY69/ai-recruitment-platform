"""Tests for artifact storage configuration (B3).

Covers local mode, Tigris mode, credential separation, and clear failures
when required Tigris configuration is missing.
"""

from __future__ import annotations

import pytest

from ml_project import config


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", lambda *_args, **_kwargs: None)


def _set_env(monkeypatch, **values):
    for key, value in values.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)


def _base_tigris_env():
    return {
        "ML_ARTIFACT_STORAGE_BACKEND": "tigris",
        "ML_ARTIFACT_BUCKET": "apex-recruit-ml-artifacts",
        "ML_ARTIFACT_ENDPOINT_URL": "https://t3.storage.dev",
        "ML_ARTIFACT_REGION": "auto",
        "ML_ARTIFACT_READ_ACCESS_KEY_ID": "read-key",
        "ML_ARTIFACT_READ_SECRET_ACCESS_KEY": "read-secret",
        "ML_ARTIFACT_WRITE_ACCESS_KEY_ID": "write-key",
        "ML_ARTIFACT_WRITE_SECRET_ACCESS_KEY": "write-secret",
    }


def test_local_mode_requires_no_storage_credentials(monkeypatch):
    _set_env(
        monkeypatch,
        ML_ARTIFACT_STORAGE_BACKEND="local",
        ML_ARTIFACT_BUCKET=None,
        ML_ARTIFACT_ENDPOINT_URL=None,
        ML_ARTIFACT_REGION=None,
        ML_ARTIFACT_WRITE_ACCESS_KEY_ID=None,
        ML_ARTIFACT_WRITE_SECRET_ACCESS_KEY=None,
        ML_ARTIFACT_READ_ACCESS_KEY_ID=None,
        ML_ARTIFACT_READ_SECRET_ACCESS_KEY=None,
    )
    settings = config.get_artifact_storage_settings()
    assert settings.is_local
    assert settings.backend == "local"
    assert settings.bucket is None


def test_default_backend_is_local(monkeypatch):
    _set_env(
        monkeypatch,
        ML_ARTIFACT_STORAGE_BACKEND=None,
        ML_ARTIFACT_BUCKET=None,
        ML_ARTIFACT_ENDPOINT_URL=None,
        ML_ARTIFACT_REGION=None,
        ML_ARTIFACT_WRITE_ACCESS_KEY_ID=None,
        ML_ARTIFACT_WRITE_SECRET_ACCESS_KEY=None,
        ML_ARTIFACT_READ_ACCESS_KEY_ID=None,
        ML_ARTIFACT_READ_SECRET_ACCESS_KEY=None,
    )
    settings = config.get_artifact_storage_settings()
    assert settings.is_local


def test_tigris_mode_requires_bucket_endpoint_region(monkeypatch):
    env = _base_tigris_env()
    _set_env(monkeypatch, **env)
    settings = config.get_artifact_storage_settings()
    assert settings.is_tigris
    assert settings.bucket == "apex-recruit-ml-artifacts"
    assert settings.endpoint_url == "https://t3.storage.dev"
    assert settings.region == "auto"
    assert settings.read_access_key_id == "read-key"
    assert settings.read_secret_access_key == "read-secret"
    assert settings.write_access_key_id == "write-key"
    assert settings.write_secret_access_key == "write-secret"


def test_tigris_init_with_write_credentials_only(monkeypatch):
    # Training/upload initialization must not require ReadOnly credentials.
    env = _base_tigris_env()
    _set_env(
        monkeypatch,
        **{
            **env,
            "ML_ARTIFACT_READ_ACCESS_KEY_ID": None,
            "ML_ARTIFACT_READ_SECRET_ACCESS_KEY": None,
        },
    )
    settings = config.get_artifact_storage_settings()
    assert settings.is_tigris
    assert settings.write_access_key_id == "write-key"
    assert settings.write_secret_access_key == "write-secret"
    assert settings.read_access_key_id is None
    assert settings.read_secret_access_key is None


def test_tigris_missing_bucket_rejected(monkeypatch):
    env = _base_tigris_env()
    _set_env(monkeypatch, **{**env, "ML_ARTIFACT_BUCKET": None})
    with pytest.raises(RuntimeError, match="ML_ARTIFACT_BUCKET"):
        config.get_artifact_storage_settings()


def test_tigris_missing_endpoint_rejected(monkeypatch):
    env = _base_tigris_env()
    _set_env(monkeypatch, **{**env, "ML_ARTIFACT_ENDPOINT_URL": None})
    with pytest.raises(RuntimeError, match="ML_ARTIFACT_ENDPOINT_URL"):
        config.get_artifact_storage_settings()


def test_tigris_missing_region_rejected(monkeypatch):
    env = _base_tigris_env()
    _set_env(monkeypatch, **{**env, "ML_ARTIFACT_REGION": None})
    with pytest.raises(RuntimeError, match="ML_ARTIFACT_REGION"):
        config.get_artifact_storage_settings()


def test_tigris_invalid_backend_rejected(monkeypatch):
    _set_env(monkeypatch, ML_ARTIFACT_STORAGE_BACKEND="s3")
    with pytest.raises(RuntimeError, match="ML_ARTIFACT_STORAGE_BACKEND must be one of"):
        config.get_artifact_storage_settings()


def test_separate_read_and_write_credentials(monkeypatch):
    env = _base_tigris_env()
    _set_env(monkeypatch, **env)
    settings = config.get_artifact_storage_settings()
    assert settings.read_access_key_id != settings.write_access_key_id
    assert settings.read_secret_access_key != settings.write_secret_access_key


def test_effective_settings_falls_back_to_local_in_development(monkeypatch):
    # Tigris configured but missing required bucket/endpoint/region:
    # development falls back to local instead of failing hard.
    _set_env(
        monkeypatch,
        ML_ARTIFACT_STORAGE_BACKEND="tigris",
        ML_ARTIFACT_BUCKET=None,
        ML_ARTIFACT_ENDPOINT_URL=None,
        ML_ARTIFACT_REGION=None,
        ML_ARTIFACT_WRITE_ACCESS_KEY_ID="write-key",
        ML_ARTIFACT_WRITE_SECRET_ACCESS_KEY="write-secret",
        ML_ARTIFACT_READ_ACCESS_KEY_ID="read-key",
        ML_ARTIFACT_READ_SECRET_ACCESS_KEY="read-secret",
    )
    settings, note = config.get_effective_artifact_storage_settings()
    assert settings.is_local
    assert note is not None
    assert "misconfigured" in note
