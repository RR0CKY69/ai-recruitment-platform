"""Provider-independent artifact storage for ML model artifacts.

Supports a local filesystem provider (preserves the existing local behaviour,
unchanged) and a Tigris S3-compatible provider (B3). Training, registration,
readiness, and inference are written against this abstraction so they do not
depend on the underlying storage backend.

Object layout (immutable, versioned):

    suitability/versions/{version}/model.joblib
    suitability/versions/{version}/metadata.json

A version is considered *registered* only when both objects exist. Metadata is
the registration completion marker: incomplete uploads (artifact without
metadata) are hidden from version listings.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml_project.config import (
    ARTIFACT_OBJECT_PREFIX,
    ArtifactStorageSettings,
    get_artifact_storage_settings,
)

#: A version identifier may not be empty and may not contain path separators
#: or traversal sequences, so it can never escape the versions directory or
#: collide with object-key structure.
_VERSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_version(version: str) -> str:
    """Validate a model version identifier.

    Rejects empty values, path separators (``/``, ``\\``), traversal
    sequences (``..``), and any identifier that would not match the safe
    version pattern. Returns the validated version.
    """
    if not version or not isinstance(version, str):
        raise ArtifactStorageError("Version identifier must not be empty.")
    if "/" in version or "\\" in version:
        raise ArtifactStorageError(
            f"Version identifier must not contain path separators: {version!r}"
        )
    if ".." in version:
        raise ArtifactStorageError(
            f"Version identifier must not contain traversal sequences: {version!r}"
        )
    if not _VERSION_ID_PATTERN.fullmatch(version):
        raise ArtifactStorageError(
            f"Invalid version identifier: {version!r}. Use only "
            "alphanumeric characters, dots, underscores, and hyphens, "
            "starting with an alphanumeric character."
        )
    return version


class ArtifactStorageError(RuntimeError):
    """Base error for artifact storage operations."""


class IncompleteRegistrationError(ArtifactStorageError):
    """Raised when a version has an artifact but no metadata (or vice versa)."""


@dataclass(frozen=True)
class ArtifactLocation:
    version: str
    model_key: str
    metadata_key: str


def registered_artifact_location(
    workspace_id: str,
    model_name: str,
    version: str,
) -> ArtifactLocation:
    """Return immutable, workspace- and model-namespaced registry object keys."""
    scope = validate_version(workspace_id)
    name = validate_version(model_name)
    safe_version = validate_version(version)
    prefix = f"{ARTIFACT_OBJECT_PREFIX}/registry/{scope}/{name}/{safe_version}"
    return ArtifactLocation(
        version=safe_version,
        model_key=f"{prefix}/model.joblib",
        metadata_key=f"{prefix}/metadata.json",
    )


class ArtifactStorage(ABC):
    """Abstract artifact store: upload/download/verify/list model artifacts."""

    @abstractmethod
    def location_for(self, version: str) -> ArtifactLocation:
        """Return the object keys for ``version``."""

    @abstractmethod
    def model_exists(self, version: str) -> bool:
        """True if the model artifact object exists."""

    @abstractmethod
    def metadata_exists(self, version: str) -> bool:
        """True if the metadata object exists."""

    @abstractmethod
    def upload_model(self, version: str, data: bytes) -> str:
        """Upload model artifact bytes."""

    @abstractmethod
    def download_model(self, version: str) -> bytes:
        """Download the model artifact bytes."""

    @abstractmethod
    def upload_metadata(self, version: str, metadata: dict[str, Any]) -> None:
        """Upload model metadata."""

    @abstractmethod
    def download_metadata(self, version: str) -> dict[str, Any]:
        """Download the metadata object."""

    @abstractmethod
    def verify_model_sha256(self, version: str, expected_sha: str) -> bool:
        """True if the downloaded artifact SHA-256 matches ``expected_sha``."""

    @abstractmethod
    def list_versions(self) -> list[str]:
        """Versions that have BOTH model and metadata (complete registrations)."""

    @abstractmethod
    def delete_object(self, key: str) -> None:
        """Delete one object (used to roll back failed/partial uploads)."""

    @abstractmethod
    def object_exists(self, key: str) -> bool:
        """True if the object at ``key`` exists, without downloading it."""

    def upload_model_at(self, key: str, data: bytes) -> str:
        raise NotImplementedError

    def download_model_at(self, key: str) -> bytes:
        raise NotImplementedError

    def upload_metadata_at(self, key: str, metadata: dict[str, Any]) -> None:
        raise NotImplementedError

    def download_metadata_at(self, key: str) -> dict[str, Any]:
        raise NotImplementedError

    def verify_model_sha256_at(self, key: str, expected_sha: str) -> bool:
        return hashlib.sha256(self.download_model_at(key)).hexdigest() == expected_sha


# ---------------------------------------------------------------------------
# Local filesystem provider
# ---------------------------------------------------------------------------


class LocalArtifactStorage(ArtifactStorage):
    """Filesystem provider. Default root is the model registry root.

    Existing flat-layout files under ``models/registry/metadata/`` and
    ``models/registry/artifacts/`` are preserved and never touched; new local
    storage writes use the versioned ``suitability/versions/{version}/``
    structure alongside them.
    """

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        from ml_project.model_registry import default_registry_root

        self.root = Path(root) if root is not None else default_registry_root()
        self.root.mkdir(parents=True, exist_ok=True)

    def location_for(self, version: str) -> ArtifactLocation:
        validate_version(version)
        version_dir = self.root / ARTIFACT_OBJECT_PREFIX / "versions" / version
        return ArtifactLocation(
            version=version,
            model_key=str(version_dir / "model.joblib"),
            metadata_key=str(version_dir / "metadata.json"),
        )

    def _read_bytes(self, key: str) -> bytes:
        path = Path(key)
        if not path.is_file():
            raise ArtifactStorageError(f"Object not found: {key}")
        return path.read_bytes()

    def model_exists(self, version: str) -> bool:
        return Path(self.location_for(version).model_key).is_file()

    def metadata_exists(self, version: str) -> bool:
        return Path(self.location_for(version).metadata_key).is_file()

    def _write_create_only(
        self, path: Path, data: bytes, error_message: str
    ) -> None:
        """Atomically create a file without overwriting an existing one."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{path.name}.",
                suffix=".tmp",
                dir=path.parent,
                delete=False,
            ) as temp_file:
                temp_path = Path(temp_file.name)
                temp_file.write(data)
                temp_file.flush()
                os.fsync(temp_file.fileno())

            # Atomic hard-link creation fails if the destination already exists.
            os.link(temp_path, path)

        except FileExistsError as error:
            raise ArtifactStorageError(error_message) from error
        except OSError as error:
            raise ArtifactStorageError(
                f"Could not safely create artifact file {path}: {error}"
            ) from error
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def upload_model(self, version: str, data: bytes) -> str:
        location = self.location_for(version)
        return self.upload_model_at(location.model_key, data)

    def upload_model_at(self, key: str, data: bytes) -> str:
        path = self.root / key
        self._write_create_only(
            path,
            data,
            f"Model artifact already exists: {key}",
        )
        return hashlib.sha256(data).hexdigest()

    def download_model(self, version: str) -> bytes:
        return self._read_bytes(self.location_for(version).model_key)

    def download_model_at(self, key: str) -> bytes:
        return self._read_bytes(str(self.root / key))

    def upload_metadata(self, version: str, metadata: dict[str, Any]) -> None:
        location = self.location_for(version)
        self.upload_metadata_at(location.metadata_key, metadata)

    def upload_metadata_at(self, key: str, metadata: dict[str, Any]) -> None:
        path = self.root / key
        data = json.dumps(metadata, indent=2, sort_keys=True).encode("utf-8")
        self._write_create_only(path, data, f"Metadata already exists: {key}")

    def download_metadata(self, version: str) -> dict[str, Any]:
        return json.loads(self._read_bytes(self.location_for(version).metadata_key))

    def download_metadata_at(self, key: str) -> dict[str, Any]:
        return json.loads(self._read_bytes(str(self.root / key)))

    def verify_model_sha256(self, version: str, expected_sha: str) -> bool:
        data = self.download_model(version)
        return hashlib.sha256(data).hexdigest() == expected_sha

    def list_versions(self) -> list[str]:
        versions: set[str] = set()
        base = self.root / ARTIFACT_OBJECT_PREFIX / "versions"
        if base.is_dir():
            for version_dir in sorted(base.iterdir()):
                if not version_dir.is_dir():
                    continue
                if (
                    version_dir / "model.joblib"
                ).is_file() and (version_dir / "metadata.json").is_file():
                    versions.add(version_dir.name)
        return sorted(versions)

    def delete_object(self, key: str) -> None:
        path = Path(key)
        if path.is_file():
            path.unlink()

    def object_exists(self, key: str) -> bool:
        return Path(key).is_file()


# ---------------------------------------------------------------------------
# Tigris S3-compatible provider
# ---------------------------------------------------------------------------


class TigrisArtifactStorage(ArtifactStorage):
    """Tigris S3-compatible object storage.

    Separate ReadWrite credentials are used for uploads (training) and
    ReadOnly credentials for downloads/listing (production inference). Secrets
    come exclusively from the environment via
    :func:`ml_project.config.get_artifact_storage_settings`; they are never
    hardcoded or logged.
    """

    def __init__(
        self,
        settings: ArtifactStorageSettings | None = None,
        *,
        read_only: bool = False,
    ) -> None:
        import boto3
        from botocore.config import Config
        from botocore.exceptions import BotoCoreError, ClientError

        self._boto3 = boto3
        self._ClientError = ClientError
        self._BotoCoreError = BotoCoreError
        self._BotoConfig = Config
        settings = settings or get_artifact_storage_settings()
        if not settings.is_tigris:
            raise ArtifactStorageError(
                "TigrisArtifactStorage requires ML_ARTIFACT_STORAGE_BACKEND=tigris."
            )
        self.bucket = settings.bucket
        self.endpoint_url = settings.endpoint_url
        self.region = settings.region
        self._read_key = settings.read_access_key_id
        self._read_secret = settings.read_secret_access_key
        self._write_key = settings.write_access_key_id
        self._write_secret = settings.write_secret_access_key
        self.connect_timeout_seconds = settings.connect_timeout_seconds
        self.read_timeout_seconds = settings.read_timeout_seconds
        self.max_attempts = settings.max_attempts
        self._read_only = read_only
        self._clients: dict[tuple[bool, str | None], Any] = {}

    def _client(self, write: bool = False):
        if write and self._read_only:
            raise ArtifactStorageError(
                "A read-only Tigris client cannot upload objects."
            )
        key = self._write_key if write else self._read_key
        secret = self._write_secret if write else self._read_secret
        if not key or not secret:
            raise ArtifactStorageError(
                "Tigris credentials are not configured for this operation."
            )
        cache_key = (bool(write), key)
        client = self._clients.get(cache_key)
        if client is None:
            client = self._boto3.client(
                "s3",
                endpoint_url=self.endpoint_url,
                region_name=self.region,
                aws_access_key_id=key,
                aws_secret_access_key=secret,
                config=self._BotoConfig(
                    connect_timeout=self.connect_timeout_seconds,
                    read_timeout=self.read_timeout_seconds,
                    retries={
                        "max_attempts": self.max_attempts,
                        "mode": "standard",
                    },
                ),
            )
            self._clients[cache_key] = client
        return client

    def location_for(self, version: str) -> ArtifactLocation:
        validate_version(version)
        return ArtifactLocation(
            version=version,
            model_key=f"{ARTIFACT_OBJECT_PREFIX}/versions/{version}/model.joblib",
            metadata_key=f"{ARTIFACT_OBJECT_PREFIX}/versions/{version}/metadata.json",
        )

    def _status_code(self, error: Any) -> int:
        return int(
            getattr(error, "response", {}).get("ResponseMetadata", {}).get(
                "HTTPStatusCode", 0
            )
        )

    def _error_code(self, error: Any) -> str:
        return str(getattr(error, "response", {}).get("Error", {}).get("Code", ""))

    def _object_exists(self, key: str, *, read_only: bool = True) -> bool:
        try:
            self._client(write=not read_only).head_object(
                Bucket=self.bucket, Key=key
            )
            return True
        except self._ClientError as error:
            code = self._error_code(error)
            http = self._status_code(error)
            if code in {"404", "NoSuchKey"} or http == 404:
                return False
            raise ArtifactStorageError(
                f"Tigris storage unavailable while checking {key}: {error}"
            ) from error

    def model_exists(self, version: str) -> bool:
        return self._object_exists(self.location_for(version).model_key, read_only=True)

    def metadata_exists(self, version: str) -> bool:
        return self._object_exists(
            self.location_for(version).metadata_key, read_only=True
        )

    def upload_model(self, version: str, data: bytes) -> str:
        if self._read_only:
            raise ArtifactStorageError(
                "A read-only Tigris client cannot upload objects."
            )
        if not self._write_key or not self._write_secret:
            raise ArtifactStorageError(
                "Tigris ReadWrite credentials are required to upload artifacts."
            )
        location = self.location_for(version)
        # Conditional creation: only store when the object does not already
        # exist, so a version can never be silently overwritten.
        try:
            self._client(write=True).put_object(
                Bucket=self.bucket,
                Key=location.model_key,
                Body=data,
                IfNoneMatch="*",
            )
        except self._ClientError as error:
            code = self._error_code(error)
            http = self._status_code(error)
            if code in {"12", "PreconditionFailed"} or http == 412:
                raise ArtifactStorageError(
                    f"Model version already exists: {version}"
                ) from error
            raise ArtifactStorageError(
                f"Failed to upload model artifact for {version}: {error}"
            ) from error
        actual = hashlib.sha256(data).hexdigest()

        try:
            response = self._client(write=True).get_object(
                Bucket=self.bucket,
                Key=location.model_key,
            )
            uploaded_data = response["Body"].read()
            verified_sha = hashlib.sha256(uploaded_data).hexdigest()
        except (self._ClientError, self._BotoCoreError) as error:
            # Attempt cleanup, but never let a cleanup failure mask the
            # original upload-verification failure. Report both clearly.
            cleanup_error: str | None = None
            try:
                self.delete_object(location.model_key)
            except ArtifactStorageError as cleanup_err:
                cleanup_error = str(cleanup_err)
            message = f"Could not verify uploaded artifact for {version}: {error}"
            if cleanup_error:
                message += f"; cleanup also failed: {cleanup_error}"
            raise ArtifactStorageError(message) from error

        if verified_sha != actual:
            cleanup_error: str | None = None
            try:
                self.delete_object(location.model_key)
            except ArtifactStorageError as cleanup_err:
                cleanup_error = str(cleanup_err)
            message = f"Artifact checksum mismatch after upload for {version}."
            if cleanup_error:
                message += f" Cleanup also failed: {cleanup_error}"
            raise ArtifactStorageError(message)

        return actual

    def upload_model_at(self, key: str, data: bytes) -> str:
        if self._read_only:
            raise ArtifactStorageError("A read-only Tigris client cannot upload objects.")
        if not self._write_key or not self._write_secret:
            raise ArtifactStorageError(
                "Tigris ReadWrite credentials are required to upload artifacts."
            )
        try:
            self._client(write=True).put_object(
                Bucket=self.bucket,
                Key=key,
                Body=data,
                IfNoneMatch="*",
            )
            response = self._client(write=True).get_object(Bucket=self.bucket, Key=key)
            actual = hashlib.sha256(data).hexdigest()
            stored = hashlib.sha256(response["Body"].read()).hexdigest()
        except self._ClientError as error:
            code = self._error_code(error)
            http = self._status_code(error)
            if code in {"12", "PreconditionFailed"} or http == 412:
                raise ArtifactStorageError(f"Model artifact already exists: {key}") from error
            raise ArtifactStorageError("Tigris registry artifact upload failed.") from error
        if stored != actual:
            raise ArtifactStorageError("Tigris registry artifact checksum verification failed.")
        return actual

    def download_model(self, version: str) -> bytes:
        location = self.location_for(version)
        try:
            response = self._client(write=False).get_object(
                Bucket=self.bucket, Key=location.model_key
            )
        except self._ClientError as error:
            code = self._error_code(error)
            http = self._status_code(error)
            if code in {"404", "NoSuchKey"} or http == 404:
                raise ArtifactStorageError(f"Model artifact not found: {version}") from error
            raise ArtifactStorageError(
                f"Tigris unavailable while downloading {version}: {error}"
            ) from error
        return response["Body"].read()

    def download_model_at(self, key: str) -> bytes:
        try:
            response = self._client(write=False).get_object(
                Bucket=self.bucket, Key=key
            )
        except self._ClientError as error:
            code = self._error_code(error)
            http = self._status_code(error)
            if code in {"404", "NoSuchKey"} or http == 404:
                raise ArtifactStorageError(f"Model artifact not found: {key}") from error
            raise ArtifactStorageError("Tigris registry artifact download failed.") from error
        return response["Body"].read()

    def upload_metadata(self, version: str, metadata: dict[str, Any]) -> None:
        if self._read_only:
            raise ArtifactStorageError(
                "A read-only Tigris client cannot upload objects."
            )
        if not self._write_key or not self._write_secret:
            raise ArtifactStorageError(
                "Tigris ReadWrite credentials are required to upload metadata."
            )
        location = self.location_for(version)
        body = json.dumps(metadata, indent=2, sort_keys=True).encode("utf-8")
        try:
            self._client(write=True).put_object(
                Bucket=self.bucket,
                Key=location.metadata_key,
                Body=body,
                IfNoneMatch="*",
            )
        except self._ClientError as error:
            code = self._error_code(error)
            http = self._status_code(error)
            if code in {"12", "PreconditionFailed"} or http == 412:
                raise ArtifactStorageError(
                    f"Metadata already exists for version: {version}"
                ) from error
            raise ArtifactStorageError(
                f"Failed to upload metadata for {version}: {error}"
            ) from error

    def upload_metadata_at(self, key: str, metadata: dict[str, Any]) -> None:
        if self._read_only:
            raise ArtifactStorageError("A read-only Tigris client cannot upload objects.")
        if not self._write_key or not self._write_secret:
            raise ArtifactStorageError(
                "Tigris ReadWrite credentials are required to upload metadata."
            )
        body = json.dumps(metadata, indent=2, sort_keys=True).encode("utf-8")
        try:
            self._client(write=True).put_object(
                Bucket=self.bucket, Key=key, Body=body, IfNoneMatch="*"
            )
        except self._ClientError as error:
            code = self._error_code(error)
            http = self._status_code(error)
            if code in {"12", "PreconditionFailed"} or http == 412:
                raise ArtifactStorageError(f"Metadata already exists: {key}") from error
            raise ArtifactStorageError("Tigris registry metadata upload failed.") from error

    def download_metadata(self, version: str) -> dict[str, Any]:
        location = self.location_for(version)
        try:
            response = self._client(write=False).get_object(
                Bucket=self.bucket, Key=location.metadata_key
            )
        except self._ClientError as error:
            code = self._error_code(error)
            http = self._status_code(error)
            if code in {"404", "NoSuchKey"} or http == 404:
                raise ArtifactStorageError(f"Metadata not found: {version}") from error
            raise ArtifactStorageError(
                f"Tigris unavailable while downloading metadata for {version}: {error}"
            ) from error
        return json.loads(response["Body"].read().decode("utf-8"))

    def download_metadata_at(self, key: str) -> dict[str, Any]:
        try:
            response = self._client(write=False).get_object(
                Bucket=self.bucket, Key=key
            )
        except self._ClientError as error:
            code = self._error_code(error)
            http = self._status_code(error)
            if code in {"404", "NoSuchKey"} or http == 404:
                raise ArtifactStorageError(f"Metadata not found: {key}") from error
            raise ArtifactStorageError("Tigris registry metadata download failed.") from error
        return json.loads(response["Body"].read().decode("utf-8"))

    def verify_model_sha256(self, version: str, expected_sha: str) -> bool:
        data = self.download_model(version)
        return hashlib.sha256(data).hexdigest() == expected_sha

    def list_versions(self) -> list[str]:
        """Versions whose model and metadata objects are both present.

        Lists every object under the versions prefix (no delimiter) so that
        each nested object key is discovered across paginated pages, then
        returns only versions that have both ``model.joblib`` and
        ``metadata.json``.
        """
        try:
            paginator = self._client(write=False).get_paginator("list_objects_v2")
        except self._ClientError as error:
            raise ArtifactStorageError(
                f"Tigris unavailable while listing versions: {error}"
            ) from error
        prefix = f"{ARTIFACT_OBJECT_PREFIX}/versions/"
        model_versions: set[str] = set()
        metadata_versions: set[str] = set()
        try:
            for page in paginator.paginate(
                Bucket=self.bucket, Prefix=prefix
            ):
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    if key.endswith("/model.joblib"):
                        version = key[len(prefix) : -len("/model.joblib")]
                        model_versions.add(version)
                    elif key.endswith("/metadata.json"):
                        version = key[len(prefix) : -len("/metadata.json")]
                        metadata_versions.add(version)
        except self._ClientError as error:
            raise ArtifactStorageError(
                f"Tigris unavailable while listing versions: {error}"
            ) from error
        return sorted(model_versions & metadata_versions)

    def delete_object(self, key: str) -> None:
        if self._read_only:
            raise ArtifactStorageError(
                "A read-only Tigris client cannot delete objects."
            )
        try:
            self._client(write=True).delete_object(Bucket=self.bucket, Key=key)
        except (self._ClientError, self._BotoCoreError) as error:
            raise ArtifactStorageError(f"Failed to delete {key}: {error}") from error

    def object_exists(self, key: str) -> bool:
        return self._object_exists(key, read_only=True)


def get_artifact_storage(
    settings: ArtifactStorageSettings | None = None, *, read_only: bool = False
) -> ArtifactStorage:
    """Return the storage provider configured by the environment."""
    settings = settings or get_artifact_storage_settings()
    if settings.is_local:
        return LocalArtifactStorage()
    return TigrisArtifactStorage(settings, read_only=read_only)
