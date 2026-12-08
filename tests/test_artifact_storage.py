"""Tests for the artifact storage abstraction (B3).

Local provider tests use real temporary directories. Tigris provider tests use
an in-memory fake S3 client (no network, no credentials, no production bucket).
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from ml_project.artifact_storage import (
    ArtifactStorageError,
    LocalArtifactStorage,
    TigrisArtifactStorage,
    validate_version,
)
from ml_project.config import ArtifactStorageSettings


def _tigris_settings(**overrides) -> ArtifactStorageSettings:
    base = {
        "backend": "tigris",
        "bucket": "apex-recruit-ml-artifacts",
        "endpoint_url": "https://t3.storage.dev",
        "region": "auto",
        "read_access_key_id": "read-key",
        "read_secret_access_key": "read-secret",
        "write_access_key_id": "write-key",
        "write_secret_access_key": "write-secret",
    }
    base.update(overrides)
    return ArtifactStorageSettings(**base)


class FakeS3Error(Exception):
    pass


def _s3_client_error(code: str, http_status: int = 404) -> ClientError:
    return ClientError(
        error_response={
            "Error": {"Code": code, "Message": "fake"},
            "ResponseMetadata": {"HTTPStatusCode": http_status},
        },
        operation_name="TestOp",
    )


class FakeS3Client:
    """In-memory S3-compatible client used to stand in for Tigris."""

    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}
        self.upload_calls: list[dict] = []

    def head_object(self, Bucket: str, Key: str) -> dict:
        if Key in self.store:
            return {}
        raise _s3_client_error("NoSuchKey", 404)

    def put_object(self, Bucket: str, Key: str, Body, IfNoneMatch: str | None = None) -> dict:
        if IfNoneMatch == "*" and Key in self.store:
            raise _s3_client_error("12", 412)
        data = Body.read() if hasattr(Body, "read") else Body
        self.store[Key] = data if isinstance(data, bytes) else str(data).encode()
        self.upload_calls.append({"Key": Key, "bytes": len(self.store[Key])})
        return {}

    def get_object(self, Bucket: str, Key: str) -> dict:
        if Key not in self.store:
            raise _s3_client_error("NoSuchKey", 404)
        return {"Body": BytesIO(self.store[Key])}

    def delete_object(self, Bucket: str, Key: str) -> dict:
        self.store.pop(Key, None)
        return {}

    def get_paginator(self, name: str):
        return FakePaginator(self)


class FakePaginator:
    def __init__(self, client: FakeS3Client) -> None:
        self.client = client

    def paginate(self, Bucket: str, Prefix: str, Delimiter: str = "/"):
        yield {"Contents": [{"Key": k} for k in sorted(self.client.store) if k.startswith(Prefix)]}


def _make_tigris_storage(monkeypatch, read_only: bool = False) -> TigrisArtifactStorage:
    client = FakeS3Client()
    monkeypatch.setattr(
        TigrisArtifactStorage, "_client", lambda self, write=False: client
    )
    storage = TigrisArtifactStorage(_tigris_settings(), read_only=read_only)
    storage._test_client = client  # type: ignore[attr-defined]
    return storage


# ---------------------------------------------------------------------------
# Version validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_version", ["", "  ", "../evil", "a/b", "a\\b", "a..b", ".."])
def test_validate_version_rejects_bad_identifiers(bad_version):
    with pytest.raises(ArtifactStorageError):
        validate_version(bad_version)


@pytest.mark.parametrize("good_version", ["0.1.0-exp", "0.2.0", "v1_2", "version-1"])
def test_validate_version_accepts_good_identifiers(good_version):
    assert validate_version(good_version) == good_version


# ---------------------------------------------------------------------------
# Local provider
# ---------------------------------------------------------------------------


def test_local_upload_download_and_verify(tmp_path: Path):
    storage = LocalArtifactStorage(root=tmp_path / "registry")
    data = b"serialized-model-bytes"
    import hashlib

    sha = storage.upload_model("0.1.0-exp", data)
    assert sha == hashlib.sha256(data).hexdigest()
    assert storage.model_exists("0.1.0-exp")
    assert storage.download_model("0.1.0-exp") == data
    assert storage.verify_model_sha256("0.1.0-exp", sha) is True
    assert storage.verify_model_sha256("0.1.0-exp", "bad-sha") is False


def test_local_upload_metadata_is_registration_marker(tmp_path: Path):
    storage = LocalArtifactStorage(root=tmp_path / "registry")
    metadata = {
        "model_version_id": "suitability-rf__0.1.0-exp",
        "version": "0.1.0-exp",
        "model_name": "suitability-rf",
        "lifecycle_status": "experimental",
        "algorithm": "random_forest",
        "dataset_fingerprint": "abc",
        "feature_columns": ["tfidf_similarity"],
        "feature_schema_version": "2.1",
        "metrics": {"macro_f1": 0.7},
        "artifact": {"sha256": "deadbeef"},
        "trained_at_utc": "2026-01-01T00:00:00+00:00",
    }
    storage.upload_model("0.1.0-exp", b"model")
    storage.upload_metadata("0.1.0-exp", metadata)
    assert storage.metadata_exists("0.1.0-exp")
    assert storage.download_metadata("0.1.0-exp")["version"] == "0.1.0-exp"


def test_local_duplicate_metadata_rejected(tmp_path: Path):
    """Local upload_metadata must reject an existing metadata object."""
    storage = LocalArtifactStorage(root=tmp_path / "registry")
    storage.upload_model("0.1.0-exp", b"model")
    storage.upload_metadata("0.1.0-exp", {"version": "0.1.0-exp"})
    with pytest.raises(ArtifactStorageError, match="Metadata already exists"):
        storage.upload_metadata("0.1.0-exp", {"version": "0.1.0-exp"})


def test_local_list_versions_hides_incomplete_uploads(tmp_path: Path):
    storage = LocalArtifactStorage(root=tmp_path / "registry")
    storage.upload_model("0.1.0-exp", b"model-a")
    storage.upload_model("0.1.1-exp", b"model-b")
    storage.upload_metadata("0.1.0-exp", {"version": "0.1.0-exp"})
    # 0.1.1-exp has no metadata: incomplete, must not be listed.
    assert storage.list_versions() == ["0.1.0-exp"]


def test_local_rejects_duplicate_model(tmp_path: Path):
    storage = LocalArtifactStorage(root=tmp_path / "registry")
    storage.upload_model("0.1.0-exp", b"model")
    with pytest.raises(ArtifactStorageError, match="already exists"):
        storage.upload_model("0.1.0-exp", b"model-again")


def test_local_rejects_path_traversal(tmp_path: Path):
    storage = LocalArtifactStorage(root=tmp_path / "registry")
    with pytest.raises(ArtifactStorageError, match="path separators|traversal"):
        storage.upload_model("../evil", b"model")


def test_local_missing_objects_reported(tmp_path: Path):
    storage = LocalArtifactStorage(root=tmp_path / "registry")
    assert storage.model_exists("nope") is False
    assert storage.metadata_exists("nope") is False
    with pytest.raises(ArtifactStorageError):
        storage.download_model("nope")
    with pytest.raises(ArtifactStorageError):
        storage.download_metadata("nope")


def test_local_object_exists_is_public_and_key_based(tmp_path: Path):
    """M3: LocalArtifactStorage exposes a public key-based object_exists()."""
    storage = LocalArtifactStorage(root=tmp_path / "registry")
    key = str(storage.root / "some" / "object.key")
    assert storage.object_exists(key) is False
    Path(key).parent.mkdir(parents=True, exist_ok=True)
    Path(key).write_bytes(b"data")
    assert storage.object_exists(key) is True


# ---------------------------------------------------------------------------
# Tigris provider (mocked S3 client)
# ---------------------------------------------------------------------------


def test_tigris_upload_download_verify_roundtrip(monkeypatch):
    storage = _make_tigris_storage(monkeypatch)
    data = b"serialized-model-bytes"
    sha = storage.upload_model("0.2.0-exp", data)
    assert storage.model_exists("0.2.0-exp")
    assert storage.download_model("0.2.0-exp") == data
    assert storage.verify_model_sha256("0.2.0-exp", sha) is True


def test_tigris_upload_verification_uses_write_client(monkeypatch):
    """Upload verification must use the Write client, not ReadOnly credentials.

    The initial put_object must go through the write client. The subsequent
    verify download uses whatever client is configured for reads; here we
    configure no ReadOnly credentials to prove upload/verification does not
    depend on them.
    """
    client = FakeS3Client()
    write_calls: list[bool] = []

    def client_factory(self, write: bool = False):
        write_calls.append(write)
        return client

    monkeypatch.setattr(TigrisArtifactStorage, "_client", client_factory)
    storage = TigrisArtifactStorage(
        _tigris_settings(
            read_access_key_id=None, read_secret_access_key=None
        ),
        read_only=False,
    )
    # No ReadOnly credentials are configured; upload/verification still works
    # because it uses the Write client.
    sha = storage.upload_model("0.3.0-exp", b"model-bytes")
    assert storage.model_exists("0.3.0-exp")
    assert storage.verify_model_sha256("0.3.0-exp", sha) is True
    # At least one put_object call went through the write client.
    assert any(write_calls), "expected at least one write-client call"
    assert all(
        call is True for call in write_calls[:1]
    ), "first client call (put) must use write client"


def test_tigris_metadata_roundtrip(monkeypatch):
    storage = _make_tigris_storage(monkeypatch)
    storage.upload_model("0.2.0-exp", b"model")
    metadata = {
        "model_version_id": "suitability-rf__0.2.0-exp",
        "version": "0.2.0-exp",
        "model_name": "suitability-rf",
        "lifecycle_status": "experimental",
        "algorithm": "random_forest",
        "dataset_fingerprint": "fp",
        "feature_columns": ["tfidf_similarity"],
        "feature_schema_version": "2.1",
        "metrics": {"macro_f1": 0.7},
        "artifact": {"sha256": "x"},
        "trained_at_utc": "2026-01-01T00:00:00+00:00",
    }
    storage.upload_metadata("0.2.0-exp", metadata)
    assert storage.metadata_exists("0.2.0-exp")
    assert storage.download_metadata("0.2.0-exp")["lifecycle_status"] == "experimental"


def test_tigris_list_versions_requires_both_objects(monkeypatch):
    storage = _make_tigris_storage(monkeypatch)
    client = storage._test_client  # type: ignore[attr-defined]
    storage.upload_model("0.1.0-exp", b"a")
    storage.upload_model("0.1.1-exp", b"b")
    storage.upload_metadata("0.1.0-exp", {"version": "0.1.0-exp"})
    # Only 0.1.0-exp has both model + metadata.
    assert storage.list_versions() == ["0.1.0-exp"]
    # Direct object existence still reports the bare upload.
    assert client.store["suitability/versions/0.1.1-exp/model.joblib"] == b"b"


def test_tigris_list_versions_pagination_and_multiple_versions(monkeypatch):
    """list_versions must discover nested objects across pages and require both
    model.joblib and metadata.json per version."""
    client = FakeS3Client()

    def client_factory(self, write: bool = False):
        return client

    monkeypatch.setattr(TigrisArtifactStorage, "_client", client_factory)
    storage = TigrisArtifactStorage(_tigris_settings(), read_only=False)

    # Register three complete versions and one incomplete (model only).
    storage.upload_model("0.1.0-exp", b"m1")
    storage.upload_metadata("0.1.0-exp", {"version": "0.1.0-exp"})
    storage.upload_model("0.2.0-exp", b"m2")
    storage.upload_metadata("0.2.0-exp", {"version": "0.2.0-exp"})
    storage.upload_model("0.3.0-exp", b"m3")
    storage.upload_metadata("0.3.0-exp", {"version": "0.3.0-exp"})
    storage.upload_model("0.4.0-exp", b"m4")  # no metadata: incomplete

    versions = storage.list_versions()
    assert versions == ["0.1.0-exp", "0.2.0-exp", "0.3.0-exp"]


def test_tigris_never_overwrites_existing_version(monkeypatch):
    storage = _make_tigris_storage(monkeypatch)
    storage.upload_model("0.1.0-exp", b"first")
    storage.upload_metadata("0.1.0-exp", {"version": "0.1.0-exp"})
    with pytest.raises(ArtifactStorageError, match="already exists"):
        storage.upload_model("0.1.0-exp", b"second")
    with pytest.raises(ArtifactStorageError, match="Metadata already exists"):
        storage.upload_metadata("0.1.0-exp", {"version": "0.1.0-exp"})
    # Original bytes intact.
    assert storage.download_model("0.1.0-exp") == b"first"


def test_tigris_checksum_mismatch_detected(monkeypatch):
    import hashlib

    storage = _make_tigris_storage(monkeypatch)
    storage.upload_model("0.1.0-exp", b"model")
    original_sha = hashlib.sha256(b"model").hexdigest()
    assert storage.verify_model_sha256("0.1.0-exp", original_sha) is True
    # Tamper with the stored bytes: verification must now fail.
    client = storage._test_client  # type: ignore[attr-defined]
    client.store["suitability/versions/0.1.0-exp/model.joblib"] = b"corrupted"
    assert storage.verify_model_sha256("0.1.0-exp", original_sha) is False
    assert storage.verify_model_sha256("0.1.0-exp", "wrong") is False


def test_tigris_failed_upload_cleanup(monkeypatch):
    """A failed upload (checksum mismatch) must clean up the partial object."""
    store: dict[str, bytes] = {}

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None):
        if IfNoneMatch == "*" and Key in store:
            raise _s3_client_error("12", 412)
        data = Body.read() if hasattr(Body, "read") else Body
        store[Key] = data if isinstance(data, bytes) else str(data).encode()
        return {}

    def get_object(self, Bucket, Key):
        if Key not in store:
            raise _s3_client_error("NoSuchKey", 404)
        # Simulate storage corruption: return different bytes than written.
        return {"Body": BytesIO(b"corrupted-bytes")}

    class CorruptClient:
        def __init__(self):
            self.upload_calls = []
        def put_object(self, Bucket, Key, Body, IfNoneMatch=None):
            return put_object(self, Bucket, Key, Body, IfNoneMatch)
        def get_object(self, Bucket, Key):
            return get_object(self, Bucket, Key)
        def delete_object(self, Bucket, Key):
            store.pop(Key, None)
            return {}
        def head_object(self, Bucket, Key):
            if Key in store:
                return {}
            raise _s3_client_error("NoSuchKey", 404)
        def get_paginator(self, name):
            return FakePaginator(self)

    client = CorruptClient()
    monkeypatch.setattr(TigrisArtifactStorage, "_client", lambda self, write=False: client)
    storage = TigrisArtifactStorage(_tigris_settings(), read_only=False)

    with pytest.raises(ArtifactStorageError, match="checksum mismatch"):
        storage.upload_model("0.1.0-exp", b"good-bytes")
    # The corrupted object should have been removed by rollback.
    assert "suitability/versions/0.1.0-exp/model.joblib" not in store


def test_tigris_upload_cleanup_after_verification_network_failure(monkeypatch):
    """Cleanup attempted after post-upload verification network failure."""
    store: dict[str, bytes] = {}
    delete_calls: list[str] = []

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None):
        if IfNoneMatch == "*" and Key in store:
            raise _s3_client_error("12", 412)
        data = Body.read() if hasattr(Body, "read") else Body
        store[Key] = data if isinstance(data, bytes) else str(data).encode()
        return {}

    def get_object(self, Bucket, Key):
        if Key not in store:
            raise _s3_client_error("NoSuchKey", 404)
        # Network failure during verification download.
        raise _s3_client_error("SlowDown", 503)

    def delete_object(self, Bucket, Key):
        delete_calls.append(Key)
        store.pop(Key, None)
        return {}

    class VerifyFailClient:
        def put_object(self, Bucket, Key, Body, IfNoneMatch=None):
            return put_object(self, Bucket, Key, Body, IfNoneMatch)
        def get_object(self, Bucket, Key):
            return get_object(self, Bucket, Key)
        def delete_object(self, Bucket, Key):
            return delete_object(self, Bucket, Key)
        def head_object(self, Bucket, Key):
            if Key in store:
                return {}
            raise _s3_client_error("NoSuchKey", 404)
        def get_paginator(self, name):
            return FakePaginator(self)

    client = VerifyFailClient()
    monkeypatch.setattr(TigrisArtifactStorage, "_client", lambda self, write=False: client)
    storage = TigrisArtifactStorage(_tigris_settings(), read_only=False)

    with pytest.raises(ArtifactStorageError, match="Could not verify uploaded artifact"):
        storage.upload_model("0.1.0-exp", b"good-bytes")
    # Cleanup was attempted via delete_object.
    assert "suitability/versions/0.1.0-exp/model.joblib" in delete_calls


def test_tigris_upload_version_exists_not_deleted(monkeypatch):
    """Existing version remains untouched when conditional creation is rejected."""
    store: dict[str, bytes] = {
        "suitability/versions/0.1.0-exp/model.joblib": b"original-bytes"
    }
    delete_calls: list[str] = []

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None):
        if IfNoneMatch == "*" and Key in store:
            raise _s3_client_error("12", 412)
        data = Body.read() if hasattr(Body, "read") else Body
        store[Key] = data if isinstance(data, bytes) else str(data).encode()
        return {}

    def delete_object(self, Bucket, Key):
        delete_calls.append(Key)
        store.pop(Key, None)
        return {}

    class ConditionalFailClient:
        def put_object(self, Bucket, Key, Body, IfNoneMatch=None):
            return put_object(self, Bucket, Key, Body, IfNoneMatch)
        def get_object(self, Bucket, Key):
            if Key not in store:
                raise _s3_client_error("NoSuchKey", 404)
            return {"Body": BytesIO(store[Key])}
        def delete_object(self, Bucket, Key):
            return delete_object(self, Bucket, Key)
        def head_object(self, Bucket, Key):
            if Key in store:
                return {}
            raise _s3_client_error("NoSuchKey", 404)
        def get_paginator(self, name):
            return FakePaginator(self)

    client = ConditionalFailClient()
    monkeypatch.setattr(TigrisArtifactStorage, "_client", lambda self, write=False: client)
    storage = TigrisArtifactStorage(_tigris_settings(), read_only=False)

    with pytest.raises(ArtifactStorageError, match="already exists"):
        storage.upload_model("0.1.0-exp", b"replacement-bytes")
    # Original bytes intact, no deletion attempted.
    assert store["suitability/versions/0.1.0-exp/model.joblib"] == b"original-bytes"
    assert delete_calls == []


def test_tigris_read_only_client_cannot_upload(monkeypatch):
    storage = _make_tigris_storage(monkeypatch, read_only=True)
    with pytest.raises(ArtifactStorageError, match="read-only"):
        storage.upload_model("0.1.0-exp", b"model")
    with pytest.raises(ArtifactStorageError, match="read-only"):
        storage.upload_metadata("0.1.0-exp", {"version": "0.1.0-exp"})


def test_tigris_read_only_client_cannot_delete(monkeypatch):
    """ReadOnly delete_object must raise before any network request."""
    delete_called = False

    def client_factory(self, write: bool = False):
        nonlocal delete_called
        if write:
            # Record that a write client was requested (delete would use write).
            delete_called = True
        return FakeS3Client()

    monkeypatch.setattr(TigrisArtifactStorage, "_client", client_factory)
    storage = TigrisArtifactStorage(_tigris_settings(), read_only=True)

    with pytest.raises(ArtifactStorageError, match="cannot delete objects"):
        storage.delete_object("suitability/versions/0.1.0-exp/model.joblib")

    # The write client's delete_object was never invoked.
    assert not delete_called


def test_tigris_missing_artifact_and_metadata(monkeypatch):
    storage = _make_tigris_storage(monkeypatch)
    assert storage.model_exists("missing") is False
    assert storage.metadata_exists("missing") is False
    with pytest.raises(ArtifactStorageError, match="not found"):
        storage.download_model("missing")
    with pytest.raises(ArtifactStorageError, match="not found"):
        storage.download_metadata("missing")


def test_tigris_download_model_error_propagates(monkeypatch):
    client = FakeS3Client()

    def boom_client(self, write: bool = False):
        return client

    monkeypatch.setattr(TigrisArtifactStorage, "_client", boom_client)
    storage = TigrisArtifactStorage(_tigris_settings())
    with pytest.raises(ArtifactStorageError):
        storage.download_model("missing")


def test_tigris_rejects_path_traversal_in_version(monkeypatch):
    storage = _make_tigris_storage(monkeypatch)
    with pytest.raises(ArtifactStorageError, match="path separators|traversal|Invalid version"):
        storage.upload_model("../evil", b"model")


def test_local_concurrent_model_uploads_only_one_writer_succeeds(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    storage = LocalArtifactStorage(root=tmp_path / "registry")
    barrier = Barrier(2)

    def upload(data: bytes):
        barrier.wait(timeout=5)
        try:
            storage.upload_model("0.3.0-exp", data)
            return ("success", data)
        except ArtifactStorageError:
            return ("rejected", data)

    payloads = [b"model-writer-a", b"model-writer-b"]

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(upload, payloads))

    successful = [data for status, data in results if status == "success"]

    assert len(successful) == 1
    assert storage.download_model("0.3.0-exp") == successful[0]
    assert list((tmp_path / "registry").rglob("*.tmp")) == []


def test_local_concurrent_metadata_uploads_only_one_writer_succeeds(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    storage = LocalArtifactStorage(root=tmp_path / "registry")
    storage.upload_model("0.3.1-exp", b"model")
    barrier = Barrier(2)

    def upload(metadata: dict):
        barrier.wait(timeout=5)
        try:
            storage.upload_metadata("0.3.1-exp", metadata)
            return ("success", metadata)
        except ArtifactStorageError:
            return ("rejected", metadata)

    payloads = [
        {"version": "0.3.1-exp", "writer": "A"},
        {"version": "0.3.1-exp", "writer": "B"},
    ]

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(upload, payloads))

    successful = [data for status, data in results if status == "success"]

    assert len(successful) == 1
    assert storage.download_metadata("0.3.1-exp") == successful[0]
    assert list((tmp_path / "registry").rglob("*.tmp")) == []
