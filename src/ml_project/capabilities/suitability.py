"""Capability 1 — candidate suitability prediction (experimental RandomForest).

The estimator is loaded exclusively through the verified filesystem registry:
artifact SHA-256, feature schema, and frozen-schema compatibility are checked
before use. Predictions are out-of-sample *relative to training folds only in
the recorded cross-validation*; for live pairs the score comes from a model
fitted on all current training rows, so it is decision support, not proof.

No database writes. Probabilities are uncalibrated and are labelled as such.
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sqlalchemy import select
from sqlalchemy.exc import NoSuchTableError, ProgrammingError
from sqlalchemy.orm import Session

from ml_project.capabilities.status import CapabilityUnavailable
from ml_project.config import get_effective_artifact_storage_settings, get_environment
from ml_project.feature_extraction import FEATURE_COLUMNS, extract_pair_features, pool_tfidf_scores
from ml_project.model_registry import ModelRegistry, ModelVersionID, RegistryError
from ml_project.models import Candidate, Job, JobRequirement

CAPABILITY_KEY = "suitability"
MODEL_NAME = "suitability-rf"
MODEL_VERSION = "0.1.634-exp"

CLASS_LABELS: dict[int, str] = {
    0: "Not suitable",
    1: "Partially suitable",
    2: "Suitable",
}

_model_cache: dict[str, tuple[int, int, Any, dict[str, Any]]] = {}
_probe_cache: dict[str, tuple[int, int, dict[str, Any]]] = {}

#: Caches for storage-backed (Tigris) inference. Keyed by model version.
_storage_model_cache: dict[str, tuple[str, Any, dict[str, Any]]] = {}

#: Cache for models discovered through the shared PostgreSQL registry. Keyed by
#: the registered model id; the stored checksum invalidates it when the record
#: changes (re-registration, promotion, or a corrected artifact).
_shared_model_cache: dict[str, tuple[str, Any, dict[str, Any]]] = {}

#: Distributions are additionally "tagged" so multiple training runs at the same
#: ``X.Y.Z-exp`` version never collide. The build metadata (after ``+``) is
#: ignored by ``packaging.version.Version`` for ordering but is part of the key.
_VERSION_TAG_PATTERN = re.compile(r"^(\d+)\.(\d+)\.(\d+)-exp(?:-ws([0-9a-f]+))?$")

_ACCEPTABLE_LIFECYCLE = {"experimental", "candidate", "approved"}


def _storage_settings() -> Any:
    """Resolve artifact storage settings.

    Non-production falls back to local filesystem mode when Tigris is
    misconfigured (so local development and tests keep working); production
    Tigris inference requires ReadOnly credentials and never falls back to
    local storage.
    """
    try:
        settings, _note = get_effective_artifact_storage_settings()
    except RuntimeError as error:
        raise CapabilityUnavailable(
            CAPABILITY_KEY, f"artifact storage is misconfigured: {error}"
        ) from error
    if (
        settings.is_tigris
        and get_environment() == "production"
        and not (settings.read_access_key_id and settings.read_secret_access_key)
    ):
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            "Production Tigris inference requires ReadOnly artifact credentials "
            "(ML_ARTIFACT_READ_ACCESS_KEY_ID / ML_ARTIFACT_READ_SECRET_ACCESS_KEY).",
        )
    return settings


def _load_model_from_storage(settings: Any) -> tuple[Any, dict[str, Any]]:
    """Load and verify the serving suitability model from Tigris storage."""
    from ml_project.artifact_storage import ArtifactStorageError, get_artifact_storage

    storage = get_artifact_storage(settings, read_only=True)
    model_id = model_version_id()
    version = model_id.version

    try:
        metadata = storage.download_metadata(version)
    except ArtifactStorageError as error:
        raise CapabilityUnavailable(
            CAPABILITY_KEY, f"could not read suitability metadata: {error}"
        ) from error
    lifecycle = metadata.get("lifecycle_status")
    if lifecycle == "rejected":
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"registered suitability snapshot {model_id.metadata_id} is rejected",
        )
    if lifecycle not in _ACCEPTABLE_LIFECYCLE:
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"registered suitability snapshot has invalid lifecycle status {lifecycle!r}",
        )
    expected_sha = (metadata.get("artifact") or {}).get("sha256")
    if not expected_sha:
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"no artifact checksum registered for {model_id.metadata_id}",
        )
    try:
        if not storage.verify_model_sha256(version, expected_sha):
            raise CapabilityUnavailable(
                CAPABILITY_KEY,
                f"registered suitability artifact failed checksum verification: {model_id.metadata_id}",
            )
    except ArtifactStorageError as error:
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"registered suitability artifact checksum verification failed: {error}",
        ) from error
    columns = metadata.get("feature_columns")
    if not isinstance(columns, list):
        raise CapabilityUnavailable(
            CAPABILITY_KEY, "registered suitability metadata has no feature schema"
        )
    unknown = set(columns) - set(FEATURE_COLUMNS)
    if unknown:
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"registered suitability metadata uses unknown features: {sorted(unknown)}",
        )
    cached = _storage_model_cache.get(version)
    if cached is not None and cached[0] == expected_sha:
        return cached[1], cached[2]
    try:
        data = storage.download_model(version)
    except ArtifactStorageError as error:
        raise CapabilityUnavailable(
            CAPABILITY_KEY, f"could not download suitability artifact: {error}"
        ) from error
    try:
        estimator = joblib.load(io.BytesIO(data))
    except Exception as error:  # pragma: no cover - corrupted artifact
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"registered suitability artifact could not be deserialized: {error}",
        ) from error
    if not hasattr(estimator, "predict"):
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"Registered artifact for {model_id.metadata_id} is not a fitted estimator.",
        )
    _storage_model_cache[version] = (expected_sha, estimator, metadata)
    return estimator, metadata


def _probe_model_from_storage(settings: Any) -> dict[str, Any]:
    """Check Tigris storage readiness without deserializing the estimator."""
    from ml_project.artifact_storage import ArtifactStorageError, get_artifact_storage

    storage = get_artifact_storage(settings, read_only=True)
    model_id = model_version_id()
    version = model_id.version

    try:
        if not storage.metadata_exists(version):
            raise CapabilityUnavailable(
                CAPABILITY_KEY,
                f"no registered suitability metadata for {model_id.metadata_id} in Tigris storage; register a snapshot first",
            )
    except ArtifactStorageError as error:
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"could not check suitability metadata existence: {error}",
        ) from error
    try:
        metadata = storage.download_metadata(version)
    except ArtifactStorageError as error:
        raise CapabilityUnavailable(
            CAPABILITY_KEY, f"could not read suitability metadata: {error}"
        ) from error
    lifecycle = metadata.get("lifecycle_status")
    if lifecycle == "rejected":
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"registered suitability snapshot {model_id.metadata_id} is rejected",
        )
    if lifecycle not in _ACCEPTABLE_LIFECYCLE:
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"registered suitability snapshot has invalid lifecycle status {lifecycle!r}",
        )
    expected_sha = (metadata.get("artifact") or {}).get("sha256")
    if not expected_sha:
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"no artifact checksum registered for {model_id.metadata_id}",
        )
    try:
        if not storage.verify_model_sha256(version, expected_sha):
            raise CapabilityUnavailable(
                CAPABILITY_KEY,
                f"registered suitability artifact failed checksum verification: {model_id.metadata_id}",
            )
    except ArtifactStorageError as error:
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"registered suitability artifact checksum verification failed: {error}",
        ) from error
    columns = metadata.get("feature_columns")
    if not isinstance(columns, list):
        raise CapabilityUnavailable(
            CAPABILITY_KEY, "registered suitability metadata has no feature schema"
        )
    unknown = set(columns) - set(FEATURE_COLUMNS)
    if unknown:
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"registered suitability metadata uses unknown features: {sorted(unknown)}",
        )
    return metadata


def model_version_id() -> ModelVersionID:
    return ModelVersionID(MODEL_NAME, MODEL_VERSION)


def shared_registry_version(workspace_id: Any) -> str:
    """Return a workspace-tagged version so runs never collide across tenants.

    Each workspace's training history is independent; a shared ``0.1.2-exp``
    would make two workspaces' artifacts and registry rows overwrite each other.
    The ``-ws<hash>`` suffix is part of the version pre-release segment, so the
    pinned experimental version stays unchanged and the identifier remains
    safe for object keys and file names.
    """
    tag = hashlib.sha256(str(workspace_id).encode("utf-8")).hexdigest()[:12]
    return f"{MODEL_VERSION}-ws{tag}"


def _shared_registry_discovery_enabled() -> bool:
    """Discovery is enabled for callers that pass a live database session.

    The shared registry only becomes authoritative once the deployment has the
    shared tables (migration ``d6e7f8a9b0c1``). Resilience to a missing
    ``registered_models`` table is handled at query time in
    :func:`_load_model_from_shared_registry`, which falls back to the local /
    Tigris pinned model instead of raising. On SQLite (unit tests) there is no
    shared worker process, so the local filesystem model stays authoritative
    and behaviour is unchanged.
    """
    return True


def _load_model_from_shared_registry(
    session: Session, workspace_id: Any
) -> tuple[Any, dict[str, Any], str] | None:
    """Discover this workspace's latest verified suitability model.

    Resolution order is explicit and never automatic:

    1. an explicitly promoted, active inference model (``approved``), else
    2. the newest fully registered snapshot (training does **not** promote --
       an experimental model becomes servable for this workspace but never
       silently replaces an approved one elsewhere),

    A ``rejected`` model is never loaded. Every candidate is checksum-verified
    against its stored SHA-256 before deserialization, and its feature schema is
    validated, so a corrupted or incompatible artifact yields a clear
    capability-unavailable state instead of a wrong prediction.

    Returns ``(estimator, metadata, version)`` or ``None`` when the workspace has
    no usable shared registration.
    """
    if session is None or not _shared_registry_discovery_enabled():
        return None
    try:
        from sqlalchemy import select as _select

        from ml_project.models import RegisteredModel
    except ImportError:  # pragma: no cover - models always import
        return None
    from ml_project.config import get_environment

    statements = []
    if get_environment() == "production":
        statements.append(
            _select(RegisteredModel).where(
                RegisteredModel.workspace_id == workspace_id,
                RegisteredModel.model_name == MODEL_NAME,
                RegisteredModel.registration_status == "registered",
                RegisteredModel.lifecycle_status.in_({"approved", "experimental", "candidate"}),
                RegisteredModel.lifecycle_status != "rejected",
                RegisteredModel.is_active_inference.is_(True),
            )
        )
    statements.append(
        _select(RegisteredModel)
        .where(
            RegisteredModel.workspace_id == workspace_id,
            RegisteredModel.model_name == MODEL_NAME,
            RegisteredModel.registration_status == "registered",
            RegisteredModel.lifecycle_status.in_({"approved", "experimental", "candidate"}),
        )
        .order_by(RegisteredModel.registered_at.desc().nullslast(), RegisteredModel.id.desc())
    )
    record = None
    for statement in statements:
        try:
            record = session.scalar(statement.limit(1))
        except NoSuchTableError:
            # The shared registry tables have not been applied to this
            # database yet (migration d6e7f8a9b0c1 is pending). Do not 500
            # inference: fall through to the local / Tigris pinned model so
            # suitability keeps working while the rollout completes.
            return None
        except ProgrammingError as error:
            # PostgreSQL reports a missing relation as ProgrammingError
            # (wrapping psycopg.errors.UndefinedTable), rather than
            # NoSuchTableError. Clear the failed transaction before using the
            # pinned fallback; this path is read-only and does not discard
            # application writes.
            original_error = getattr(error, "orig", None)
            sqlstate = getattr(original_error, "sqlstate", None)
            if sqlstate != "42P01":
                raise
            session.rollback()
            return None
        if record is not None:
            break
    if record is None:
        return None

    expected_sha = record.artifact_sha256
    if not expected_sha:
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"shared registration {record.model_name} {record.version} has no artifact checksum",
        )
    cache_key = f"{record.id}:{record.version}:{expected_sha}"
    cached = _shared_model_cache.get(str(record.id))
    if cached is not None and cached[0] == cache_key:
        return cached[1], cached[2], record.version

    settings = _storage_settings()
    if not settings.is_tigris:
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            "a shared registration exists but no shared artifact store is configured",
        )
    from ml_project.artifact_storage import ArtifactStorageError, get_artifact_storage

    storage = get_artifact_storage(settings, read_only=True)
    artifact_key = record.artifact_key
    if not artifact_key:
        raise CapabilityUnavailable(
            CAPABILITY_KEY, f"shared registration {record.version} has no artifact key"
        )
    try:
        if not storage.verify_model_sha256_at(artifact_key, expected_sha):
            raise CapabilityUnavailable(
                CAPABILITY_KEY,
                f"shared artifact for {record.version} failed checksum verification",
            )
        data = storage.download_model_at(artifact_key)
        metadata = storage.download_metadata_at(
            artifact_key.rsplit("/", 1)[0] + "/metadata.json"
        )
    except ArtifactStorageError as error:
        raise CapabilityUnavailable(
            CAPABILITY_KEY, f"shared artifact for {record.version} is unavailable: {error}"
        ) from error
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"shared artifact for {record.version} changed after download",
        )
    columns = metadata.get("feature_columns")
    if not isinstance(columns, list) or set(columns) - set(FEATURE_COLUMNS):
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"shared registration {record.version} has an incompatible feature schema",
        )
    try:
        estimator = joblib.load(io.BytesIO(data))
    except Exception as error:
        raise CapabilityUnavailable(
            CAPABILITY_KEY, f"shared artifact for {record.version} could not be deserialized: {error}"
        ) from error
    if not hasattr(estimator, "predict"):
        raise CapabilityUnavailable(
            CAPABILITY_KEY, f"shared artifact for {record.version} is not a fitted estimator"
        )
    metadata = {**metadata, "model_version_id": f"{MODEL_NAME}__{record.version}"}
    metadata.setdefault("lifecycle_status", record.lifecycle_status)
    _shared_model_cache[str(record.id)] = (cache_key, estimator, metadata)
    return estimator, metadata, record.version


def invalidate_shared_cache() -> None:
    """Drop discovered-model caches after a registry state change."""
    _shared_model_cache.clear()
    _storage_model_cache.clear()
    _model_cache.clear()
    _probe_cache.clear()


def _load_model(
    registry_root: Path | None, session: Session | None = None, workspace_id: Any = None
) -> tuple[Any, dict[str, Any]]:
    """Load the serving suitability estimator for ``workspace_id``.

    Resolution order (inference path):

    1. The workspace's shared PostgreSQL registry registration
       (:func:`_load_model_from_shared_registry`) when a session and workspace
       are supplied and the shared tables exist. A shared registration takes
       precedence over the pinned version. Integrity failures raise
       :class:`CapabilityUnavailable` rather than falling back to a stale local
       model.
    2. Tigris storage (:func:`_load_model_from_storage`) when
       ``ML_ARTIFACT_STORAGE_BACKEND=tigris``.
    3. The local filesystem registry pinned at :data:`MODEL_VERSION`.

    Readiness / probe (:func:`probe_model`, used by the catalog and readiness
    endpoints) does **not** consult the shared PostgreSQL registry; it probes
    only Tigris or the local pinned model. Therefore readiness and inference
    can legitimately disagree while a shared registration exists for a workspace
    but the local pinned artifact differs. This is intentional: the shared
    registry is write-side (worker) plus suitability-inference read-side until
    the registry is fully wired into every capability. See
    ``ml_project.registered_model_registry`` for the current API boundary, which
    has no list/promote read endpoints yet (see L3).
    """
    if session is not None and workspace_id is not None:
        # A shared registration for this workspace takes precedence over the
        # fixed version. Integrity failures propagate as CapabilityUnavailable
        # rather than silently falling back to a possibly stale local model.
        discovered = _load_model_from_shared_registry(session, workspace_id)
        if discovered is not None:
            estimator, metadata, _version = discovered
            return estimator, metadata
    settings = _storage_settings()
    if settings.is_tigris:
        return _load_model_from_storage(settings)
    # Local filesystem mode: existing behaviour, unchanged.
    registry = ModelRegistry(registry_root)
    model_id = model_version_id()
    metadata = probe_model(registry_root)
    artifact = registry.artifact_path(model_id)
    stamp = artifact.stat().st_mtime_ns
    metadata_stamp = registry.metadata_path(model_id).stat().st_mtime_ns
    key = str(artifact.resolve())
    cached = _model_cache.get(key)
    if cached is not None and cached[:2] == (stamp, metadata_stamp):
        return cached[2], cached[3]
    try:
        estimator, metadata = registry.load_registered_model(model_id)
    except RegistryError as error:
        raise CapabilityUnavailable(
            CAPABILITY_KEY, f"registered suitability artifact failed verification: {error}"
        ) from error
    _model_cache[key] = (stamp, metadata_stamp, estimator, metadata)
    return estimator, metadata


def probe_model(registry_root: Path | None = None) -> dict[str, Any]:
    """Check registry readiness without deserializing the estimator.

    Probe path (readiness / catalog only): probes Tigris storage or the local
    pinned model at :data:`MODEL_VERSION`. It does **not**
    consult the shared PostgreSQL registry, unlike the inference path in
    :func:`_load_model`. Readiness and inference can therefore legitimately
    disagree while a shared registration exists for a workspace but the local
    pinned artifact differs; this is documented in :func:`_load_model`.
    """
    settings = _storage_settings()
    if settings.is_tigris:
        return _probe_model_from_storage(settings)
    # Local filesystem mode: existing behaviour, unchanged.
    registry = ModelRegistry(registry_root)
    model_id = model_version_id()
    metadata_path = registry.metadata_path(model_id)
    artifact_path = registry.artifact_path(model_id)
    if not metadata_path.is_file():
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"no registered suitability metadata at {metadata_path}; register a snapshot first",
        )
    try:
        metadata_stamp = metadata_path.stat().st_mtime_ns
        artifact_stamp = artifact_path.stat().st_mtime_ns if artifact_path.exists() else -1
    except OSError as error:
        raise CapabilityUnavailable(
            CAPABILITY_KEY, f"could not inspect the registered suitability snapshot: {error}"
        ) from error
    key = str(metadata_path.resolve())
    cached = _probe_cache.get(key)
    if cached is not None and cached[:2] == (artifact_stamp, metadata_stamp):
        return cached[2]
    try:
        metadata = registry.get_model_metadata(model_id)
    except (OSError, ValueError, TypeError) as error:
        raise CapabilityUnavailable(
            CAPABILITY_KEY, f"could not read registered suitability metadata: {error}"
        ) from error
    lifecycle = metadata.get("lifecycle_status")
    if lifecycle == "rejected":
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"registered suitability snapshot {model_id.metadata_id} is rejected",
        )
    if lifecycle not in {"experimental", "candidate", "approved"}:
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"registered suitability snapshot has invalid lifecycle status {lifecycle!r}",
        )
    try:
        registry.verify_model_artifact(model_id)
    except RegistryError as error:
        raise CapabilityUnavailable(
            CAPABILITY_KEY, f"registered suitability artifact failed verification: {error}"
        ) from error
    columns = metadata.get("feature_columns")
    if not isinstance(columns, list):
        raise CapabilityUnavailable(
            CAPABILITY_KEY, "registered suitability metadata has no feature schema"
        )
    unknown = set(columns) - set(FEATURE_COLUMNS)
    if unknown:
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"registered suitability metadata uses unknown features: {sorted(unknown)}",
        )
    _probe_cache[key] = (artifact_stamp, metadata_stamp, metadata)
    return metadata


def _required_skills(session: Session, job_id: Any) -> list[str]:
    rows = session.scalars(
        select(JobRequirement).where(
            JobRequirement.job_id == job_id,
            JobRequirement.requirement_type == "REQUIRED_SKILL",
        )
    ).all()
    return [row.description for row in rows if row.description]


def _probabilities(estimator: Any, row: pd.DataFrame) -> dict[str, float]:
    if not hasattr(estimator, "predict_proba"):
        return {}
    values = estimator.predict_proba(row)[0]
    return {
        CLASS_LABELS[int(cls)]: float(prob)
        for cls, prob in zip(estimator.classes_, values, strict=True)
    }


def predict_job_suitability(
    session: Session,
    job: Job,
    candidates: list[Candidate],
    *,
    registry_root: Path | None = None,
) -> dict[str, Any]:
    """Predict suitability for the job's explicitly assigned candidates.

    ``candidates`` must already be workspace- and job-scoped by the caller.
    The TF-IDF feature uses one fit over this pool, matching production
    matching and the corrected training pipeline.
    """
    if not candidates:
        raise CapabilityUnavailable(CAPABILITY_KEY, "no assigned candidates for this job")

    estimator, metadata = _load_model(registry_root, session, job.workspace_id)
    feature_columns = list(metadata["feature_columns"])
    required = _required_skills(session, job.id)
    pool_scores = pool_tfidf_scores(job, candidates)

    rows: list[dict[str, float | None]] = []
    for candidate in candidates:
        rows.append(
            extract_pair_features(
                job,
                candidate,
                required,
                tfidf_similarity=pool_scores.get(str(candidate.id), 0.0),
                include_explanation=True,
            )
        )
    frame = pd.DataFrame(rows)[feature_columns]

    predictions = estimator.predict(frame)
    probabilities = getattr(estimator, "predict_proba", None)
    proba_matrix = estimator.predict_proba(frame) if probabilities is not None else None

    results: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        row = rows[index]
        label_index = int(predictions[index])
        proba: dict[str, float] = {}
        if proba_matrix is not None:
            proba = {
                CLASS_LABELS[int(cls)]: float(value)
                for cls, value in zip(estimator.classes_, proba_matrix[index], strict=True)
            }
        expected = (
            sum(int(cls) * value for cls, value in zip(estimator.classes_, proba_matrix[index]))
            if proba_matrix is not None
            else float(label_index)
        )
        results.append(
            {
                "candidate_id": str(candidate.id),
                "candidate_name": candidate.full_name,
                "predicted_label": label_index,
                "predicted_class": CLASS_LABELS[label_index],
                "class_probabilities": proba,
                "expected_relevance": expected,
                "max_probability": max(proba.values()) if proba else None,
                "signals": {
                    "matched_skills": row.get("matched_skills", []),
                    "missing_skills": row.get("missing_skills", []),
                    "skill_coverage_percent": float(row["skill_coverage_percent"]),
                    "experience_gap": row["experience_gap"],
                    "experience_unknown": bool(row["experience_unknown"]),
                    "tfidf_similarity": float(row["tfidf_similarity"]),
                    "location_compatibility": row.get(
                        "location_compatibility", "Unknown"
                    ),
                },
                "rationale": [
                    (
                        "Matched skills: "
                        + ", ".join(row.get("matched_skills", []))
                        if row.get("matched_skills")
                        else "No required skills matched."
                    ),
                    (
                        "Missing skills: "
                        + ", ".join(row.get("missing_skills", []))
                        if row.get("missing_skills")
                        else "No required skills are missing."
                    ),
                    (
                        "Experience gap: unknown."
                        if row["experience_unknown"]
                        else f"Experience gap: {float(row['experience_gap']):g} years."
                    ),
                    f"Location compatibility: {row.get('location_compatibility', 'Unknown')}.",
                ],
            }
        )

    results.sort(key=lambda item: (-item["expected_relevance"], item["candidate_name"].casefold()))

    metrics = metadata.get("metrics", {})
    return {
        "capability": CAPABILITY_KEY,
        "state": "experimental",
        "model_version_id": metadata["model_version_id"],
        "algorithm": metadata["algorithm"],
        "lifecycle_status": metadata["lifecycle_status"],
        "dataset_fingerprint": metadata["dataset_fingerprint"],
        "feature_schema_version": metadata["feature_schema_version"],
        "feature_columns": feature_columns,
        "validation_strategy": metadata["validation_strategy"],
        "fold_count": metadata["fold_count"],
        "cross_validation_metrics": metrics,
        "artifact_sha256": (metadata.get("artifact") or {}).get("sha256"),
        "predictions": results,
        "class_labels": CLASS_LABELS,
        "uncalibrated_probabilities": True,
        "human_review_required": True,
        "warnings": [
            (
                f"Experimental model: trained on {metadata.get('extra', {}).get('rows_fitted')} "
                f"pairs across {metadata.get('extra', {}).get('jobs_in_training')} job groups."
            ),
            "Probabilities are uncalibrated and must not be read as hiring probabilities.",
            "Predictions support human review; they never reject or hire a candidate.",
        ],
    }
