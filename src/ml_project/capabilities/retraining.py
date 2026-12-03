"""Explicit, operator-initiated suitability retraining support.

Training is deliberately separate from inference and from data refresh: no
request path fits a model, and adding jobs, candidates, or assignments never
triggers an automatic retrain. A retrain always writes a *new* registry
version and never overwrites or deletes the previously registered snapshot,
so a failed run cannot replace the last successful model.

This module only reports the execution gate and produces a new snapshot; it
does not promote a model in the lifecycle and it does not change inference
behaviour.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ml_project.capabilities import suitability
from ml_project.feature_extraction import TrainingDataset, build_training_dataset
from ml_project.model_registry import (
    ModelRegistry,
    ModelVersionID,
    RegistryError,
    create_experimental_snapshot,
)
from ml_project.models import JobCandidate
from ml_project.training_harness import dataset_fingerprint, run_experiment

#: Execution floors, not quality or promotion gates. GroupKFold needs at least
#: two job groups with validation rows, and a multi-class model needs at least
#: two observed relevance levels to be meaningful.
MIN_TRAINING_PAIRS = 10
MIN_TRAINING_JOB_GROUPS = 2
MIN_RELEVANCE_LEVELS = 2

RETRAIN_COMMAND = "python scripts/retrain_suitability.py --workspace-id <workspace_uuid>"

#: Blocker text used both before submission (API readiness) and during execution
#: (worker), so the two paths report the identical deterministic condition.
SUITABILITY_FINGERPRINT_UNCHANGED = (
    "The eligible dataset fingerprint has not changed since the last successful run."
)

_VERSION_PATTERN = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-[A-Za-z0-9._-]+)?$")


class RetrainingNotEligible(RuntimeError):
    """Raised when the current dataset cannot be trained on yet."""

    def __init__(self, blockers: list[str]) -> None:
        self.blockers = blockers
        super().__init__("; ".join(blockers))


def training_eligibility(dataset: TrainingDataset) -> dict[str, Any]:
    """Describe whether the current eligible dataset can be trained on."""
    pairs = len(dataset.target)
    job_groups = int(dataset.job_group.nunique())
    relevance_levels = sorted({int(value) for value in dataset.target})
    blockers: list[str] = []
    if pairs < MIN_TRAINING_PAIRS:
        blockers.append(
            f"needs at least {MIN_TRAINING_PAIRS} eligible pairs; dataset has {pairs}"
        )
    if job_groups < MIN_TRAINING_JOB_GROUPS:
        blockers.append(
            f"needs at least {MIN_TRAINING_JOB_GROUPS} job groups; dataset has {job_groups}"
        )
    if len(relevance_levels) < MIN_RELEVANCE_LEVELS:
        blockers.append(
            f"needs at least {MIN_RELEVANCE_LEVELS} relevance levels; "
            f"dataset has {relevance_levels}"
        )
    return {
        "eligible": not blockers,
        "pairs": pairs,
        "job_groups": job_groups,
        "relevance_levels": relevance_levels,
        "minimums": {
            "pairs": MIN_TRAINING_PAIRS,
            "job_groups": MIN_TRAINING_JOB_GROUPS,
            "relevance_levels": MIN_RELEVANCE_LEVELS,
        },
        "blockers": blockers,
    }


def next_version(registry: ModelRegistry, model_name: str = suitability.MODEL_NAME) -> str:
    """Return the next free ``X.Y.Z-exp`` version for ``model_name``."""
    numeric: list[tuple[int, int, int]] = []
    existing: set[str] = set()
    for record in registry.list_models():
        if record.get("model_name") != model_name:
            continue
        version = str(record.get("version") or "")
        existing.add(version)
        match = _VERSION_PATTERN.fullmatch(version)
        if match:
            numeric.append(tuple(int(part) for part in match.groups()))
    if not numeric:
        return "0.1.0-exp"
    major, minor, patch = max(numeric)
    candidate = f"{major}.{minor}.{patch + 1}-exp"
    while candidate in existing:  # defensive: never hand out a registered id
        patch += 1
        candidate = f"{major}.{minor}.{patch + 1}-exp"
    return candidate


def suitability_fingerprints(
    dataset: TrainingDataset, *, workspace_id: Any | None = None
) -> tuple[str, str]:
    """Return ``(workspace_scoped, legacy)`` fingerprints for ``dataset``.

    The workspace-scoped value is what the worker computes at execution time.
    The legacy value (no workspace scope) is also returned so snapshots
    registered before workspace scoping are still recognized as unchanged.
    """
    return (
        dataset_fingerprint(dataset, workspace_id=workspace_id),
        dataset_fingerprint(dataset),
    )


def retrain_suitability(
    session: Session,
    *,
    workspace_id: Any | None = None,
    registry_root: Path | None = None,
    experiment_id: str | None = None,
    seed: int = 42,
    reports_dir: Path | None = None,
    version: str | None = None,
) -> dict[str, Any]:
    """Fit and register a new experimental snapshot, preserving prior ones."""
    if workspace_id is None:
        raise RetrainingNotEligible(
            ["A workspace_id is required; cross-workspace training is not allowed."]
        )
    dataset = build_training_dataset(session, workspace_id=workspace_id)
    eligibility = training_eligibility(dataset)
    if not eligibility["eligible"]:
        raise RetrainingNotEligible(eligibility["blockers"])

    pair_ids = [UUID(str(value)) for value in dataset.pair_id]
    candidate_count = int(
        session.scalar(
            select(func.count(func.distinct(JobCandidate.candidate_id))).where(
                JobCandidate.workspace_id == workspace_id,
                JobCandidate.id.in_(pair_ids),
            )
        )
        or 0
    )
    existing = latest_successful_snapshot(registry_root, workspace_id=workspace_id)
    fingerprint, legacy_fingerprint = suitability_fingerprints(
        dataset, workspace_id=workspace_id
    )
    if existing and existing.get("dataset_fingerprint") in {
        fingerprint,
        legacy_fingerprint,
    }:
        raise RetrainingNotEligible([SUITABILITY_FINGERPRINT_UNCHANGED])

    registry = ModelRegistry(registry_root)
    model_version = version or next_version(registry)
    model_id = ModelVersionID(suitability.MODEL_NAME, model_version)
    run_id = experiment_id or f"retrain_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"

    results = run_experiment(
        dataset,
        model_names=("random_forest",),
        seed=seed,
        experiment_id=run_id,
        output_dir=reports_dir,
        workspace_id=workspace_id,
    )
    experiment = results["random_forest"]
    aggregate = experiment.aggregate
    per_class = aggregate.get("per_class", {})

    metadata = create_experimental_snapshot(
        registry,
        model_id,
        dataset,
        algorithm="random_forest",
        seed=seed,
        experiment_id=run_id,
        workspace_id=str(workspace_id) if workspace_id is not None else None,
        hyperparameters={"n_estimators": 200, "n_jobs": 1, "random_state": seed},
        macro_f1=aggregate["macro_f1"]["mean"],
        balanced_accuracy=aggregate["balanced_accuracy"]["mean"],
        per_class_metrics={
            label: {
                "precision": values["precision"]["mean"],
                "recall": values["recall"]["mean"],
                "f1": values["f1"]["mean"],
            }
            for label, values in per_class.items()
        },
        candidates_in_training=candidate_count,
    )
    verification = registry.verify_model_artifact(model_id)
    registry.load_registered_model(model_id)
    return {
        "model_version_id": metadata["model_version_id"],
        "dataset_fingerprint": metadata["dataset_fingerprint"],
        "lifecycle_status": metadata["lifecycle_status"],
        "artifact_sha256": verification["sha256"],
        "eligibility": eligibility,
    }


def latest_successful_snapshot(
    registry_root: Path | None = None,
    model_name: str = suitability.MODEL_NAME,
    *,
    workspace_id: Any | None = None,
) -> dict[str, Any] | None:
    """Return the newest *verified* non-rejected snapshot with training counts.

    "Latest successful training run" means the most recently trained snapshot
    whose registered artifact is still present and whose SHA-256 matches its
    metadata. A run that wrote metadata but failed to produce a loadable
    artifact is ignored, so the last genuinely successful model is reported.

    The snapshot the API currently serves predictions from (the fixed
    :data:`suitability.MODEL_VERSION`) is reported separately under
    ``active_inference_model`` so its own training counts are never conflated
    with a newer, not-yet-promoted experimental run.
    """
    registry = ModelRegistry(registry_root)
    candidates = [
        record
        for record in registry.list_models()
        if record.get("model_name") == model_name
        and record.get("lifecycle_status") != "rejected"
        and (record.get("extra") or {}).get("rows_fitted") is not None
        and (
            workspace_id is None
            or (record.get("extra") or {}).get("workspace_id") == str(workspace_id)
        )
    ]
    verified: list[dict[str, Any]] = []
    for record in candidates:
        try:
            model_id = ModelVersionID(model_name, str(record.get("version")))
            registry.verify_model_artifact(model_id)
        except (RegistryError, ValueError):
            continue
        verified.append(record)
    if not verified:
        return None

    def _counts(record: dict[str, Any]) -> dict[str, Any]:
        extra = record.get("extra") or {}
        return {
            "model_version_id": record.get("model_version_id"),
            "version": record.get("version"),
            "lifecycle_status": record.get("lifecycle_status"),
            "trained_at_utc": record.get("trained_at_utc"),
            "registered_at_utc": record.get("registered_at_utc"),
            "rows_fitted": extra.get("rows_fitted"),
            "jobs_in_training": extra.get("jobs_in_training"),
            "candidates_in_training": extra.get("candidates_in_training"),
            "dataset_fingerprint": record.get("dataset_fingerprint"),
            "metrics": record.get("metrics", {}),
            "experiment_id": record.get("experiment_id"),
            "is_active_inference_model": str(record.get("version"))
            == suitability.MODEL_VERSION,
        }

    ordered = sorted(
        verified,
        key=lambda record: str(
            record.get("trained_at_utc") or record.get("registered_at_utc") or ""
        ),
        reverse=True,
    )
    latest = ordered[0]
    snapshot = _counts(latest)
    snapshot["active_inference_model"] = next(
        (
            _counts(record)
            for record in ordered
            if str(record.get("version")) == suitability.MODEL_VERSION
        ),
        None,
    )
    snapshot["other_snapshots"] = [
        _counts(record) for record in ordered[1:]
    ]
    return snapshot
