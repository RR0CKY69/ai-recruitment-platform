"""Mirror completed local registrations into the shared PostgreSQL registry.

The worker trains with the existing local filesystem registry (``ModelRegistry``)
so its behaviour is unchanged, then calls :func:`sync_local_registration_to_shared`
to make the result discoverable by the **API process**, which runs in a separate
runtime with its own (non-shared) filesystem.

Sequence (each step is individually crash-safe):

1. Real artifacts are put in immutable, workspace/model/version-namespaced
   Tigris keys (``registered_artifact_location``). A key per model type+version
   prevents cross-model artifact collisions.
2. The artifact is uploaded with create-only semantics and read back to verify
   its SHA-256.
3. The metadata/completion marker is uploaded and verified.
4. The authoritative PostgreSQL row is committed (``training_attempts``-linked,
   idempotent on ``(job, version)``) and only then is the training job marked
   successful by the caller.

Nothing here promotes a model: every new registration is ``experimental`` with
``is_active_inference = False`` until an explicit promotion.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from ml_project.models import RegisteredModel, TrainingJob

logger = logging.getLogger("ml_project.training.shared_registry")

_CHECKSUM_PATTERN = re.compile(r"^[a-fA-F0-9]{64}$")


class SharedRegistryError(RuntimeError):
    """Raised when a registration cannot be mirrored to the shared registry."""


@dataclass(frozen=True)
class SharedRegistration:
    """Result of mirroring one completed model into the shared registry."""

    model_name: str
    version: str
    record_id: UUID
    artifact_key: str
    artifact_sha256: str
    already_registered: bool


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_tigris() -> bool:
    try:
        from ml_project.config import get_artifact_storage_settings

        return get_artifact_storage_settings().is_tigris
    except RuntimeError:
        return False


def _existing_record(
    session: Session, *, workspace_id: UUID, model_name: str, version: str
) -> RegisteredModel | None:
    return session.scalar(
        select(RegisteredModel).where(
            RegisteredModel.workspace_id == workspace_id,
            RegisteredModel.model_name == model_name,
            RegisteredModel.version == version,
        )
    )


def sync_local_registration_to_shared(
    session: Session,
    *,
    workspace_id: UUID,
    job: TrainingJob,
    model_name: str,
    version: str,
    local_registry_root: Path,
    attempt_id: UUID | None = None,
    metadata_path: Path | None = None,
    artifact_path: Path | None = None,
) -> SharedRegistration:
    """Upload artifacts, verify them, and commit the authoritative registry row.

    ``session`` is the worker's session; the caller owns the commit so the
    registry row and the job's ``succeeded`` transition can be made durable
    together *after* the artifacts have been uploaded and verified.

    Idempotent: re-running for the same ``(workspace, model_name, version)``
    returns the existing record without re-uploading when its checksum matches.
    """
    from ml_project.artifact_storage import (
        ArtifactStorageError,
        get_artifact_storage,
        registered_artifact_location,
        validate_version,
    )

    validate_version(model_name)
    validate_version(version)

    # 1. The artifact bytes come from the local filesystem registry the worker
    #    just wrote (flat layout ``artifacts/{name}__{version}.joblib``).
    metadata_file = metadata_path or (
        local_registry_root / "metadata" / f"{model_name}__{version}.json"
    )
    artifact_file = artifact_path or (
        local_registry_root / "artifacts" / f"{model_name}__{version}.joblib"
    )
    if not artifact_file.is_file():
        raise SharedRegistryError(
            f"Local artifact missing for {model_name} {version}; cannot register."
        )
    if not metadata_file.is_file():
        raise SharedRegistryError(
            f"Local metadata missing for {model_name} {version}; registration is incomplete."
        )
    try:
        artifact_bytes = artifact_file.read_bytes()
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SharedRegistryError(
            f"Could not read local registration for {model_name} {version}: {error}"
        ) from error

    expected_sha = metadata.get("artifact", {}).get("sha256") or _sha256(artifact_bytes)
    actual_sha = _sha256(artifact_bytes)
    if expected_sha != actual_sha:
        raise SharedRegistryError(
            f"Local artifact checksum mismatch for {model_name} {version}: "
            "metadata does not describe the artifact bytes."
        )
    if not _CHECKSUM_PATTERN.fullmatch(actual_sha):
        raise SharedRegistryError("Artifact SHA-256 is malformed.")

    region_metadata = dict(metadata)
    region_metadata.update(
        {
            "model_name": model_name,
            "version": version,
            "artifact_sha256": actual_sha,
            "training_job_id": str(job.id),
            "training_attempt_id": str(attempt_id) if attempt_id else
            (str(job.active_attempt_id) if job.active_attempt_id else None),
        }
    )

    existing = _existing_record(
        session, workspace_id=workspace_id, model_name=model_name, version=version
    )
    if existing is not None and existing.registration_status == "registered":
        if existing.artifact_sha256 != actual_sha:
            raise SharedRegistryError(
                f"Version {model_name} {version} is already registered with a "
                "different artifact; successful artifacts are never overwritten."
            )
        return SharedRegistration(
            model_name=model_name,
            version=version,
            record_id=existing.id,
            artifact_key=existing.artifact_key or "",
            artifact_sha256=existing.artifact_sha256 or actual_sha,
            already_registered=True,
        )

    if not _is_tigris():
        # No shared object store: commit metadata-only so the API at least sees
        # the registration; inference will report artifact-unavailable.
        logger.warning(
            "training.shared_registry_no_object_store model=%s version=%s",
            model_name,
            version,
        )
        return _commit_registry_row(
            session,
            workspace_id=workspace_id,
            job=job,
            model_name=model_name,
            version=version,
            metadata=region_metadata,
            artifact_key=None,
            artifact_sha256=actual_sha,
            attempt_id=attempt_id,
            existing=existing,
        )

    storage = get_artifact_storage(read_only=False)
    location = registered_artifact_location(str(workspace_id), model_name, version)

    # 2. Upload the artifact with create-only semantics, tolerating a previous
    #    partial attempt that uploaded but crashed before recording.
    try:
        storage.upload_model_at(location.model_key, artifact_bytes)
    except ArtifactStorageError as error:
        if "already exists" not in str(error):
            raise SharedRegistryError(
                f"Artifact upload failed for {model_name} {version}: {error}"
            ) from error
        # A prior attempt uploaded the bytes. Never overwrite: verify instead.
        try:
            stored = storage.download_model_at(location.model_key)
        except ArtifactStorageError as download_error:
            raise SharedRegistryError(
                f"Artifact exists but could not be read back for {model_name} "
                f"{version}: {download_error}"
            ) from download_error
        if _sha256(stored) != actual_sha:
            raise SharedRegistryError(
                f"Artifact already exists for {model_name} {version} with a "
                "different checksum; refusing to overwrite a successful artifact."
            )

    # 3. Read back and verify the artifact checksum in object storage.
    try:
        if not storage.verify_model_sha256_at(location.model_key, actual_sha):
            raise SharedRegistryError(
                f"Artifact checksum verification failed in object storage for "
                f"{model_name} {version}."
            )
    except ArtifactStorageError as error:
        raise SharedRegistryError(
            f"Artifact verification failed for {model_name} {version}: {error}"
        ) from error

    # 4. Upload + verify the metadata/completion marker (only after the artifact
    #    is durable, so an incomplete registration is never exposed as complete).
    try:
        storage.upload_metadata_at(location.metadata_key, region_metadata)
    except ArtifactStorageError as error:
        if "already exists" not in str(error):
            raise SharedRegistryError(
                f"Metadata upload failed for {model_name} {version}: {error}"
            ) from error
    try:
        stored_metadata = storage.download_metadata_at(location.metadata_key)
    except ArtifactStorageError as error:
        raise SharedRegistryError(
            f"Metadata could not be read back for {model_name} {version}: {error}"
        ) from error
    if stored_metadata.get("artifact_sha256") != actual_sha:
        raise SharedRegistryError(
            f"Metadata verification failed for {model_name} {version}: checksum marker mismatch."
        )

    return _commit_registry_row(
        session,
        workspace_id=workspace_id,
        job=job,
        model_name=model_name,
        version=version,
        metadata=region_metadata,
        artifact_key=location.model_key,
        artifact_sha256=actual_sha,
        attempt_id=attempt_id,
        existing=existing,
    )


def _commit_registry_row(
    session: Session,
    *,
    workspace_id: UUID,
    job: TrainingJob,
    model_name: str,
    version: str,
    metadata: dict[str, Any],
    artifact_key: str | None,
    artifact_sha256: str,
    attempt_id: UUID | None,
    existing: RegisteredModel | None,
) -> SharedRegistration:
    """Upsert the authoritative PostgreSQL registry row (no commit here)."""
    from ml_project.registered_model_registry import (
        complete_model_registration,
        reserve_model_version,
    )

    record = existing
    if record is None:
        # A reservation may already exist from the atomic claim; reuse it,
        # otherwise reserve a new one so the version is owned from the start.
        record = _existing_record(
            session, workspace_id=workspace_id, model_name=model_name, version=version
        )
        if record is None:
            record = reserve_model_version(session, job)
    if record.version != version:
        # The claim reserved a different version (e.g. a retry renamed it). Use
        # the actual trained version to keep metadata and artifact consistent.
        record.version = version
    record.training_job_id = job.id
    registration_metadata = dict(metadata)
    registration_metadata.setdefault("training_attempt_id", str(attempt_id) if attempt_id else None)
    complete_model_registration(
        session,
        workspace_id=workspace_id,
        model_name=model_name,
        version=version,
        metadata=registration_metadata,
        artifact_key=artifact_key or "",
        artifact_sha256=artifact_sha256,
    )
    if artifact_key is None:
        record.last_error_type = "ArtifactNotUploaded"
    session.flush()
    return SharedRegistration(
        model_name=model_name,
        version=version,
        record_id=record.id,
        artifact_key=artifact_key or "",
        artifact_sha256=artifact_sha256,
        already_registered=False,
    )
