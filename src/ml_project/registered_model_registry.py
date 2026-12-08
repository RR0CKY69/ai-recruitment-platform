"""Shared PostgreSQL metadata for durable, immutable model artifacts.

Current API boundary (L3): the shared registry is **write-side (worker) plus
suitability-inference read-side only**. The worker mirrors each completed
training run into ``registered_models`` via
:func:`sync_local_registration_to_shared`, and suitability inference reads the
workspace's shared registration first (:func:`_load_model_from_shared_registry`
in ``ml_project.capabilities.suitability``).

There are **no list/promote read endpoints** for the shared registry yet:
``list_registered_models``, ``get_active_model`` and
``promote_model_for_inference`` exist as library functions but are not wired
into any API route. Model promotion therefore remains a manual/operator action
until read endpoints are added. All registrations are written as
``experimental`` with ``is_active_inference = False`` and are never
auto-promoted.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from ml_project.models import RegisteredModel, TrainingJob, Workspace

_MODEL_NAMES = {
    "suitability": "suitability-rf",
    "ranking": "candidate-ranking",
    "segmentation": "candidate-segmentation",
}
_VERSION_PATTERN = re.compile(r"^(\d+)\.(\d+)\.(\d+)-exp$")
_BASE_VERSIONS = {
    "suitability-rf": (0, 1, 0),
    "candidate-ranking": (0, 1, 0),
    "candidate-segmentation": (1, 0, 0),
}


class RegisteredModelError(RuntimeError):
    """Raised when shared model metadata or its artifact is invalid."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def model_name_for_type(model_type: str) -> str:
    try:
        return _MODEL_NAMES[model_type]
    except KeyError as error:
        raise ValueError(f"Unsupported training model type: {model_type!r}") from error


def reserve_model_version(session: Session, job: TrainingJob) -> RegisteredModel:
    """Reserve a workspace-scoped model version while holding its workspace lock."""
    model_name = model_name_for_type(job.model_type)
    session.execute(
        select(Workspace.id)
        .where(Workspace.id == job.workspace_id)
        .with_for_update()
    ).scalar_one()

    records = list(
        session.scalars(
            select(RegisteredModel).where(
                RegisteredModel.workspace_id == job.workspace_id,
                RegisteredModel.model_name == model_name,
            )
        ).all()
    )
    existing_versions = {record.version for record in records}
    numeric = [
        tuple(int(part) for part in match.groups())
        for version in existing_versions
        if (match := _VERSION_PATTERN.fullmatch(version))
    ]
    major, minor, patch = (
        max(numeric) if numeric else _BASE_VERSIONS[model_name]
    )
    if numeric:
        patch += 1
    version = f"{major}.{minor}.{patch}-exp"
    while version in existing_versions:
        patch += 1
        version = f"{major}.{minor}.{patch}-exp"

    record = RegisteredModel(
        workspace_id=job.workspace_id,
        training_job_id=job.id,
        model_name=model_name,
        version=version,
        registration_status="pending",
        lifecycle_status="experimental",
        metadata_json={},
    )
    session.add(record)
    session.flush()
    return record


def get_registered_model(
    session: Session,
    workspace_id: UUID,
    model_name: str,
    version: str,
) -> RegisteredModel | None:
    return session.scalar(
        select(RegisteredModel).where(
            RegisteredModel.workspace_id == workspace_id,
            RegisteredModel.model_name == model_name,
            RegisteredModel.version == version,
        )
    )


def list_registered_models(
    session: Session,
    workspace_id: UUID,
    *,
    model_name: str | None = None,
    include_incomplete: bool = False,
) -> list[RegisteredModel]:
    statement = select(RegisteredModel).where(
        RegisteredModel.workspace_id == workspace_id
    )
    if model_name is not None:
        statement = statement.where(RegisteredModel.model_name == model_name)
    if not include_incomplete:
        statement = statement.where(RegisteredModel.registration_status == "registered")
    return list(
        session.scalars(
            statement.order_by(
                RegisteredModel.registered_at.desc().nullslast(),
                RegisteredModel.id.desc(),
            )
        ).all()
    )


def get_active_model(
    session: Session,
    workspace_id: UUID,
    model_name: str,
) -> RegisteredModel | None:
    return session.scalar(
        select(RegisteredModel).where(
            RegisteredModel.workspace_id == workspace_id,
            RegisteredModel.model_name == model_name,
            RegisteredModel.registration_status == "registered",
            RegisteredModel.lifecycle_status == "approved",
            RegisteredModel.is_active_inference.is_(True),
        )
    )


def complete_model_registration(
    session: Session,
    *,
    workspace_id: UUID,
    model_name: str,
    version: str,
    metadata: dict[str, Any],
    artifact_key: str,
    artifact_sha256: str,
) -> RegisteredModel:
    record = get_registered_model(session, workspace_id, model_name, version)
    if record is None or record.registration_status != "pending":
        raise RegisteredModelError("Reserved model version is not available for registration.")
    if not re.fullmatch(r"[a-fA-F0-9]{64}", artifact_sha256):
        raise RegisteredModelError("Artifact SHA-256 is malformed.")
    record.algorithm = str(metadata.get("algorithm") or "unknown")
    record.metadata_json = dict(metadata)
    record.artifact_key = artifact_key
    record.artifact_sha256 = artifact_sha256.lower()
    record.lifecycle_status = "experimental"
    record.registration_status = "registered"
    record.registered_at = _utc_now()
    record.last_error_type = None
    session.flush()
    return record


def fail_model_registration(
    session: Session,
    *,
    workspace_id: UUID,
    model_name: str,
    version: str | None,
    error_type: str,
) -> None:
    if version is None:
        return
    session.execute(
        update(RegisteredModel)
        .where(
            RegisteredModel.workspace_id == workspace_id,
            RegisteredModel.model_name == model_name,
            RegisteredModel.version == version,
            RegisteredModel.registration_status == "pending",
        )
        .values(
            registration_status="failed",
            last_error_type=error_type[:200],
            updated_at=_utc_now(),
        )
    )
    session.flush()


def promote_model_for_inference(
    session: Session,
    *,
    workspace_id: UUID,
    model_name: str,
    version: str,
    note: str,
) -> RegisteredModel:
    record = get_registered_model(session, workspace_id, model_name, version)
    if record is None or record.registration_status != "registered":
        raise RegisteredModelError("Only a completely registered model can be promoted.")
    if record.lifecycle_status == "rejected":
        raise RegisteredModelError("A rejected model cannot be promoted.")

    now = _utc_now().isoformat()
    metadata = dict(record.metadata_json or {})
    history = list(metadata.get("status_history") or [])
    if record.lifecycle_status == "experimental":
        history.append(
            {"status": "candidate", "changed_at_utc": now, "note": note}
        )
        record.lifecycle_status = "candidate"
    if record.lifecycle_status == "candidate":
        history.append({"status": "approved", "changed_at_utc": now, "note": note})
        record.lifecycle_status = "approved"
    metadata["lifecycle_status"] = record.lifecycle_status
    metadata["status_history"] = history
    record.metadata_json = metadata

    session.execute(
        update(RegisteredModel)
        .where(
            RegisteredModel.workspace_id == workspace_id,
            RegisteredModel.model_name == model_name,
            RegisteredModel.is_active_inference.is_(True),
        )
        .values(is_active_inference=False, updated_at=_utc_now())
    )
    record.is_active_inference = True
    record.updated_at = _utc_now()
    session.flush()
    return record
