"""Capability catalog: one honest readiness view across all five modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from ml_project.capabilities import segmentation, semantic, suitability, time_to_hire
from ml_project.capabilities.ranking import ranking_readiness
from ml_project.capabilities.retraining import (
    RETRAIN_COMMAND,
    latest_successful_snapshot,
    training_eligibility,
)
from ml_project.capabilities.status import (
    CapabilityState,
    CapabilityStatus,
    CapabilityUnavailable,
)
from ml_project.config import get_effective_artifact_storage_settings, is_durable_training_available
from ml_project.feature_extraction import build_training_dataset
from ml_project.model_registry import ModelRegistry, ModelVersionID
from ml_project.models import Candidate, EvaluationLabel, Job, JobCandidate

try:  # artifact storage is optional; local mode does not require boto3
    from ml_project.artifact_storage import ArtifactStorageError, get_artifact_storage
except ImportError:  # pragma: no cover - import-time fallback
    ArtifactStorageError = RuntimeError  # type: ignore[assignment,misc]

    def get_artifact_storage(*_args, **_kwargs):  # type: ignore[no-redef]
        raise RuntimeError("artifact storage module is unavailable")


from ml_project.training_harness import dataset_fingerprint

CAPABILITY_KEYS = (
    "suitability",
    "ranking",
    "segmentation",
    "semantic_matching",
    "time_to_hire",
)


def _suitability_status(registry_root: Path | None) -> tuple[CapabilityStatus, dict[str, Any]]:
    model_id = ModelVersionID(suitability.MODEL_NAME, suitability.MODEL_VERSION)
    registry_info: dict[str, Any] = {"model_version_id": model_id.metadata_id}

    try:
        settings, storage_note = get_effective_artifact_storage_settings()
    except RuntimeError as error:
        # Production Tigris misconfiguration: surface clearly, do not fall back
        # to a potentially stale local model.
        status = CapabilityStatus(
            key=suitability.CAPABILITY_KEY,
            name="Suitability Prediction",
            purpose="Estimate whether an assigned candidate suits a job.",
            method="RandomForestClassifier (12 frozen features)",
            state=CapabilityState.UNAVAILABLE_INTEGRITY,
            trained=False,
            evaluated=False,
            integration="blocked: artifact storage misconfigured",
            limitations=[f"artifact storage is misconfigured: {error}"],
            details={"error": str(error), "registry": registry_info},
        )
        return status, registry_info
    if storage_note:
        registry_info["storage_note"] = storage_note

    if settings.is_tigris:
        return _suitability_status_tigris(settings, model_id, registry_info)

    # Local filesystem mode: existing behaviour, unchanged.
    registry = ModelRegistry(registry_root)
    if registry.metadata_path(model_id).is_file():
        metadata = registry.get_model_metadata(model_id)
        registry_info.update(
            {
                "lifecycle_status": metadata.get("lifecycle_status"),
                "model_name": metadata.get("model_name"),
                "version": metadata.get("version"),
                "dataset_fingerprint": metadata.get("dataset_fingerprint"),
                "metrics": metadata.get("metrics", {}),
                "algorithm": metadata.get("algorithm"),
                "trained_at_utc": metadata.get("trained_at_utc"),
                "registered_at_utc": metadata.get("registered_at_utc"),
                "experiment_id": metadata.get("experiment_id"),
                "feature_schema_version": metadata.get("feature_schema_version"),
                "feature_columns": metadata.get("feature_columns", []),
                "validation_strategy": metadata.get("validation_strategy"),
                "fold_count": metadata.get("fold_count"),
                "rows_fitted": (metadata.get("extra") or {}).get("rows_fitted"),
                "jobs_in_training": (metadata.get("extra") or {}).get("jobs_in_training"),
                "storage_backend": "local",
                "artifact_provisioned": registry.artifact_path(model_id).is_file(),
                "artifact_loadable": False,
            }
        )
        try:
            suitability.probe_model(registry_root)
            registry_info["artifact_loadable"] = True
            integrity = "verified"
        except CapabilityUnavailable as error:
            integrity = f"failed: {error}"
            registry_info["fingerprint_verified"] = integrity
            lifecycle = metadata.get("lifecycle_status")
            if lifecycle == "rejected":
                reason = "Registered suitability snapshot is rejected and cannot be used."
            elif not registry_info["artifact_provisioned"]:
                reason = "Registered suitability artifact is not provisioned."
            else:
                reason = "Registered suitability artifact failed its registry checks."
            return (
                CapabilityStatus(
                    key=suitability.CAPABILITY_KEY,
                    name="Suitability Prediction",
                    purpose="Estimate whether an assigned candidate suits a job.",
                    method="RandomForestClassifier (12 frozen features)",
                    state=CapabilityState.UNAVAILABLE_INTEGRITY,
                    trained=False,
                    evaluated=bool(metadata.get("metrics")),
                    integration="blocked until the registered artifact is repaired",
                    limitations=[reason],
                    details={"error": str(error), "registry": registry_info},
                ),
                registry_info,
            )
        registry_info["fingerprint_verified"] = integrity
        rows_fitted = registry_info["rows_fitted"]
        jobs_in_training = registry_info["jobs_in_training"]
        status = CapabilityStatus(
            key=suitability.CAPABILITY_KEY,
            name="Suitability Prediction",
            purpose="Estimate whether an assigned candidate suits a job.",
            method="RandomForestClassifier (12 frozen features, experimental snapshot)",
            state=CapabilityState.EXPERIMENTAL,
            trained=True,
            evaluated=bool(metadata.get("metrics")),
            integration="job-scoped on-demand predictions",
            limitations=[
                (
                    f"Model {registry_info.get('version')} was trained on {rows_fitted} "
                    f"pairs across {jobs_in_training} job groups. These are the counts "
                    f"frozen at training time, not the current dataset "
                    f"(see dataset.eligible_pairs / dataset.eligible_jobs)."
                )
                if rows_fitted is not None and jobs_in_training is not None
                else (
                    "The training snapshot size of the deployed model version is not "
                    "recorded; current eligible dataset size is available under dataset."
                ),
                "Probabilities are uncalibrated.",
                "Requires human review; never a hiring decision.",
            ],
            details={"registry": registry_info},
        )
        return status, registry_info

    status = CapabilityStatus(
        key=suitability.CAPABILITY_KEY,
        name="Suitability Prediction",
        purpose="Estimate whether an assigned candidate suits a job.",
        method="RandomForestClassifier (12 frozen features)",
        state=CapabilityState.NOT_TRAINED,
        trained=False,
        evaluated=False,
        integration="unavailable until a snapshot is registered",
        limitations=["No registered suitability snapshot found."],
    )
    return status, registry_info


def _suitability_status_tigris(
    settings: Any, model_id: ModelVersionID, registry_info: dict[str, Any]
) -> tuple[CapabilityStatus, dict[str, Any]]:
    """Suitability readiness when artifacts live in Tigris object storage."""
    from ml_project.artifact_storage import get_artifact_storage

    storage = get_artifact_storage(settings, read_only=True)
    version = model_id.version
    registry_info["storage_backend"] = "tigris"
    registry_info["bucket"] = settings.bucket

    metadata_available = False
    artifact_available = False
    try:
        metadata_available = storage.metadata_exists(version)
        artifact_available = storage.model_exists(version)
    except ArtifactStorageError as error:
        registry_info["storage_error"] = str(error)
        status = CapabilityStatus(
            key=suitability.CAPABILITY_KEY,
            name="Suitability Prediction",
            purpose="Estimate whether an assigned candidate suits a job.",
            method="RandomForestClassifier (12 frozen features)",
            state=CapabilityState.UNAVAILABLE_INTEGRITY,
            trained=False,
            evaluated=False,
            integration="blocked: Tigris storage unavailable",
            limitations=[f"Tigris storage is unavailable: {error}"],
            details={"registry": registry_info},
        )
        return status, registry_info
    registry_info["metadata_available"] = metadata_available
    registry_info["artifact_available"] = artifact_available

    if not metadata_available:
        status = CapabilityStatus(
            key=suitability.CAPABILITY_KEY,
            name="Suitability Prediction",
            purpose="Estimate whether an assigned candidate suits a job.",
            method="RandomForestClassifier (12 frozen features)",
            state=CapabilityState.NOT_TRAINED,
            trained=False,
            evaluated=False,
            integration="unavailable until a snapshot is registered in Tigris",
            limitations=[f"No registered suitability metadata for {model_id.metadata_id} in Tigris storage."],
            details={"registry": registry_info},
        )
        return status, registry_info

    try:
        metadata = storage.download_metadata(version)
    except ArtifactStorageError as error:
        registry_info["storage_error"] = str(error)
        status = CapabilityStatus(
            key=suitability.CAPABILITY_KEY,
            name="Suitability Prediction",
            purpose="Estimate whether an assigned candidate suits a job.",
            method="RandomForestClassifier (12 frozen features)",
            state=CapabilityState.UNAVAILABLE_INTEGRITY,
            trained=False,
            evaluated=False,
            integration="blocked: could not read Tigris metadata",
            limitations=[f"could not read suitability metadata from Tigris: {error}"],
            details={"registry": registry_info},
        )
        return status, registry_info

    registry_info.update(
        {
            "lifecycle_status": metadata.get("lifecycle_status"),
            "model_name": metadata.get("model_name"),
            "version": metadata.get("version"),
            "dataset_fingerprint": metadata.get("dataset_fingerprint"),
            "metrics": metadata.get("metrics", {}),
            "algorithm": metadata.get("algorithm"),
            "trained_at_utc": metadata.get("trained_at_utc"),
            "registered_at_utc": metadata.get("registered_at_utc"),
            "experiment_id": metadata.get("experiment_id"),
            "feature_schema_version": metadata.get("feature_schema_version"),
            "feature_columns": metadata.get("feature_columns", []),
            "validation_strategy": metadata.get("validation_strategy"),
            "fold_count": metadata.get("fold_count"),
            "rows_fitted": (metadata.get("extra") or {}).get("rows_fitted"),
            "jobs_in_training": (metadata.get("extra") or {}).get("jobs_in_training"),
        }
    )
    lifecycle = metadata.get("lifecycle_status")
    if lifecycle == "rejected":
        status = CapabilityStatus(
            key=suitability.CAPABILITY_KEY,
            name="Suitability Prediction",
            purpose="Estimate whether an assigned candidate suits a job.",
            method="RandomForestClassifier (12 frozen features)",
            state=CapabilityState.UNAVAILABLE_INTEGRITY,
            trained=False,
            evaluated=bool(metadata.get("metrics")),
            integration="blocked until the registered artifact is repaired",
            limitations=[f"Registered suitability snapshot {model_id.metadata_id} is rejected."],
            details={"registry": registry_info},
        )
        return status, registry_info
    if lifecycle not in {"experimental", "candidate", "approved"}:
        status = CapabilityStatus(
            key=suitability.CAPABILITY_KEY,
            name="Suitability Prediction",
            purpose="Estimate whether an assigned candidate suits a job.",
            method="RandomForestClassifier (12 frozen features)",
            state=CapabilityState.UNAVAILABLE_INTEGRITY,
            trained=False,
            evaluated=bool(metadata.get("metrics")),
            integration="blocked until the registered artifact is repaired",
            limitations=[f"registered suitability snapshot has invalid lifecycle status {lifecycle!r}"],
            details={"registry": registry_info},
        )
        return status, registry_info

    expected_sha = (metadata.get("artifact") or {}).get("sha256")
    loadable = False
    try:
        loadable = bool(expected_sha) and storage.verify_model_sha256(version, expected_sha)
    except ArtifactStorageError as error:
        registry_info["storage_error"] = str(error)
    registry_info["artifact_provisioned"] = artifact_available
    registry_info["artifact_loadable"] = loadable
    registry_info["fingerprint_verified"] = "verified" if loadable else "failed: checksum invalid or storage error"

    rows_fitted = registry_info["rows_fitted"]
    jobs_in_training = registry_info["jobs_in_training"]
    if loadable:
        status = CapabilityStatus(
            key=suitability.CAPABILITY_KEY,
            name="Suitability Prediction",
            purpose="Estimate whether an assigned candidate suits a job.",
            method="RandomForestClassifier (12 frozen features, experimental snapshot)",
            state=CapabilityState.EXPERIMENTAL,
            trained=True,
            evaluated=bool(metadata.get("metrics")),
            integration="job-scoped on-demand predictions (Tigris)",
            limitations=[
                (
                    f"Model {registry_info.get('version')} was trained on {rows_fitted} "
                    f"pairs across {jobs_in_training} job groups. These are the counts "
                    f"frozen at training time, not the current dataset "
                    f"(see dataset.eligible_pairs / dataset.eligible_jobs)."
                )
                if rows_fitted is not None and jobs_in_training is not None
                else (
                    "The training snapshot size of the deployed model version is not "
                    "recorded; current eligible dataset size is available under dataset."
                ),
                "Probabilities are uncalibrated.",
                "Requires human review; never a hiring decision.",
            ],
            details={"registry": registry_info},
        )
    else:
        status = CapabilityStatus(
            key=suitability.CAPABILITY_KEY,
            name="Suitability Prediction",
            purpose="Estimate whether an assigned candidate suits a job.",
            method="RandomForestClassifier (12 frozen features)",
            state=CapabilityState.UNAVAILABLE_INTEGRITY,
            trained=False,
            evaluated=bool(metadata.get("metrics")),
            integration="blocked until the registered artifact passes checksum verification",
            limitations=[
                f"Registered suitability artifact for {model_id.metadata_id} failed checksum verification in Tigris."
            ],
            details={"registry": registry_info},
        )
    return status, registry_info


def _dataset_availability(
    session: Session, workspace_id: Any, registry_root: Path | None
) -> dict[str, Any]:
    """Report current training-data availability next to the last trained snapshot.

    Two different things are reported and must never be conflated:

    - ``current``: what the database holds *right now* — stored jobs, stored
      associations, active associations, and the pairs/jobs the next explicit
      retrain would actually fit (active associations with a REVIEWED label
      that pass the cohort/conflict gates).
    - ``last_successful_training``: the historical snapshot the active model was
      fitted on. Those counts are frozen at training time and do not move when
      new jobs or candidates are added, which is expected: training is explicit.

    ``pairs_pending_next_training`` and ``dataset_changed_since_last_training``
    link the two so the UI can show that eligible data has grown since the last
    run. Removed associations and their stored labels are reported separately so
    the effect of removal on the dataset is visible.
    """
    stored_jobs = (
        session.scalar(
            select(func.count()).select_from(Job).where(Job.workspace_id == workspace_id)
        )
        or 0
    )
    stored_pairs = (
        session.scalar(
            select(func.count())
            .select_from(JobCandidate)
            .where(JobCandidate.workspace_id == workspace_id)
        )
        or 0
    )
    active_pairs = (
        session.scalar(
            select(func.count())
            .select_from(JobCandidate)
            .where(
                JobCandidate.workspace_id == workspace_id,
                JobCandidate.removed_at.is_(None),
            )
        )
        or 0
    )
    reviewed_active_pairs = (
        session.scalar(
            select(func.count(func.distinct(EvaluationLabel.job_candidate_id)))
            .select_from(EvaluationLabel)
            .join(JobCandidate, EvaluationLabel.job_candidate_id == JobCandidate.id)
            .where(
                JobCandidate.workspace_id == workspace_id,
                JobCandidate.removed_at.is_(None),
                func.upper(EvaluationLabel.review_status) == "REVIEWED",
            )
        )
        or 0
    )
    removed_pairs = int(stored_pairs) - int(active_pairs)

    dataset = build_training_dataset(session, workspace_id=workspace_id)
    fingerprint = dataset_fingerprint(dataset, workspace_id=workspace_id)
    legacy_fingerprint = dataset_fingerprint(dataset)
    eligible_pairs = len(dataset.target)
    eligible_jobs = int(dataset.job_group.nunique())
    eligible_job_ids = sorted(str(value) for value in dataset.job_group.unique())
    distribution = {
        str(label): int(count)
        for label, count in dataset.target.value_counts().sort_index().items()
    }
    eligibility = training_eligibility(dataset)

    snapshot = latest_successful_snapshot(registry_root, workspace_id=workspace_id)
    snapshot_rows = snapshot.get("rows_fitted") if snapshot else None
    snapshot_jobs = snapshot.get("jobs_in_training") if snapshot else None
    trained_pair_ids: set[str] | None = None
    if snapshot and snapshot.get("version"):
        model_id = ModelVersionID(suitability.MODEL_NAME, str(snapshot["version"]))
        metadata_path = ModelRegistry(registry_root).metadata_path(model_id)
        if metadata_path.is_file():
            metadata = ModelRegistry(registry_root).get_model_metadata(model_id)
            recorded_ids = (metadata.get("extra") or {}).get("training_pair_ids")
            if isinstance(recorded_ids, list) and all(isinstance(item, str) for item in recorded_ids):
                trained_pair_ids = set(recorded_ids)
    newly_eligible_pairs = (
        len({str(value) for value in dataset.pair_id} - trained_pair_ids)
        if trained_pair_ids is not None
        else None
    )
    pending_pairs = newly_eligible_pairs
    changed = bool(
        snapshot
        and snapshot.get("dataset_fingerprint")
        and snapshot.get("dataset_fingerprint") not in {fingerprint, legacy_fingerprint}
    )
    training_blockers = list(eligibility["blockers"])
    if snapshot and not changed:
        training_blockers.append(
            "The eligible dataset has not changed since the last successful training run."
        )
    training_blockers.append(
        "Durable training is unavailable: deployment has no persistent training-job store or background worker."
    )
    durable = is_durable_training_available()
    return {
        "workspace_id": str(workspace_id),
        "has_successful_training": snapshot is not None,
        "current": {
            "stored_jobs": int(stored_jobs),
            "stored_pairs": int(stored_pairs),
            "active_pairs": int(active_pairs),
            "removed_pairs": int(removed_pairs),
            "reviewed_active_pairs": int(reviewed_active_pairs),
            "eligible_jobs": eligible_jobs,
            "eligible_pairs": eligible_pairs,
            "ineligible_active_pairs": max(0, int(active_pairs) - eligible_pairs),
            "eligible_job_ids": eligible_job_ids,
            "label_distribution": distribution,
            "dataset_fingerprint": fingerprint,
        },
        "eligibility": eligibility,
        "last_successful_training": snapshot,
        "pairs_pending_next_training": pending_pairs,
        "eligible_pairs_since_last_training": pending_pairs,
        "newly_eligible_pairs": newly_eligible_pairs,
        "new_data_comparable": trained_pair_ids is not None,
        "dataset_changed_since_last_training": changed,
        "comparison": {
            "available_jobs": int(stored_jobs),
            "eligible_training_jobs": eligible_jobs,
            "last_training_jobs": snapshot_jobs,
            "available_pairs": int(active_pairs),
            "eligible_training_pairs": eligible_pairs,
            "last_training_pairs": snapshot_rows,
            "note": (
                "Current availability is measured now; the last-training counts "
                "are the frozen snapshot of the last successful explicit run."
            ),
        },
        "durable_training": durable,
        "retraining": {
            "available": durable and eligibility["eligible"],
            "is_automatic": False,
            "command": RETRAIN_COMMAND,
            "note": (
                "Durable training jobs are submitted asynchronously and tracked in "
                "PostgreSQL; a background worker runs training and records results."
                if durable
                else (
                    "The legacy endpoint runs synchronously and records no durable job status. "
                    "A configured background worker and persistent job store are required "
                    "before this can be offered as production training."
                )
            ),
            "blockers": [
                blocker
                for blocker in training_blockers
                if not (
                    durable
                    and ("background worker" in blocker or "Durable training is unavailable" in blocker)
                )
            ],
            "training_supported": durable,
            "durable_tracking": durable,
        },
    }


def _candidate_count_for_pairs(
    session: Session, workspace_id: Any, pair_ids: list[str]
) -> int:
    if not pair_ids:
        return 0
    valid_ids = [UUID(pair_id) for pair_id in pair_ids]
    return int(
        session.scalar(
            select(func.count(func.distinct(JobCandidate.candidate_id))).where(
                JobCandidate.workspace_id == workspace_id,
                JobCandidate.id.in_(valid_ids),
                JobCandidate.removed_at.is_(None),
            )
        )
        or 0
    )


def _supervised_training_readiness(
    session: Session,
    workspace_id: Any,
    dataset: Any,
    *,
    minimums: dict[str, int],
    reason: str,
) -> dict[str, Any]:
    pairs = len(dataset.target)
    jobs = int(dataset.job_group.nunique())
    candidates = _candidate_count_for_pairs(
        session, workspace_id, [str(value) for value in dataset.pair_id]
    )
    blockers = list(reason and [reason] or [])
    if pairs < minimums["pairs"]:
        blockers.append(f"Needs {minimums['pairs'] - pairs} more eligible reviewed pairs.")
    if jobs < minimums["jobs"]:
        blockers.append(f"Needs {minimums['jobs'] - jobs} more eligible jobs.")
    levels = sorted({int(value) for value in dataset.target})
    if len(levels) < minimums["relevance_levels"]:
        blockers.append(
            f"Needs {minimums['relevance_levels'] - len(levels)} more relevance level(s)."
        )
    return {
        "eligible": not blockers,
        "eligible_jobs": jobs,
        "required_jobs": minimums["jobs"],
        "eligible_candidates": candidates,
        "required_candidates": 0,
        "eligible_pairs": pairs,
        "required_pairs": minimums["pairs"],
        "additional_jobs_required": max(0, minimums["jobs"] - jobs),
        "additional_candidates_required": 0,
        "additional_pairs_required": max(0, minimums["pairs"] - pairs),
        "relevance_levels": levels,
        "required_relevance_levels": minimums["relevance_levels"],
        "dataset_fingerprint": dataset_fingerprint(dataset, workspace_id=workspace_id),
        "blockers": blockers,
        "reason": "; ".join(blockers) if blockers else "Dataset meets the model-specific training gate.",
    }


def build_catalog(
    session: Session, workspace_id: Any, registry_root: Path | None = None
) -> dict[str, Any]:
    """Assemble measured readiness for all capabilities in one workspace."""
    suitability_status, registry_info = _suitability_status(registry_root)
    dataset_info = _dataset_availability(session, workspace_id, registry_root)
    supervised_dataset = build_training_dataset(session, workspace_id=workspace_id)
    suitability_eligibility = training_eligibility(supervised_dataset)
    suitability_readiness = _supervised_training_readiness(
        session,
        workspace_id,
        supervised_dataset,
        minimums={
            "pairs": suitability_eligibility["minimums"]["pairs"],
            "jobs": suitability_eligibility["minimums"]["job_groups"],
            "relevance_levels": suitability_eligibility["minimums"]["relevance_levels"],
        },
        reason="",
    )
    suitability_snapshot = dataset_info["last_successful_training"] or {}
    suitability_readiness["previously_used"] = {
        "jobs": suitability_snapshot.get("jobs_in_training"),
        "candidates": suitability_snapshot.get("candidates_in_training"),
        "pairs": suitability_snapshot.get("rows_fitted"),
        "dataset_fingerprint": suitability_snapshot.get("dataset_fingerprint"),
    }
    suitability_readiness["changed_since_training"] = bool(
        suitability_snapshot.get("dataset_fingerprint")
        and suitability_snapshot["dataset_fingerprint"]
        not in {
            suitability_readiness["dataset_fingerprint"],
            dataset_fingerprint(supervised_dataset),
        }
    )
    suitability_readiness["newly_eligible_pairs"] = dataset_info["newly_eligible_pairs"]
    suitability_readiness["new_data_comparable"] = dataset_info["new_data_comparable"]
    unchanged = bool(
        suitability_snapshot.get("dataset_fingerprint")
        and suitability_snapshot["dataset_fingerprint"]
        in {
            suitability_readiness["dataset_fingerprint"],
            dataset_fingerprint(supervised_dataset),
        }
    )
    if unchanged:
        suitability_readiness["blockers"].append(
            "The eligible dataset has not changed since the last successful training run."
        )
    suitability_readiness["reason"] = "; ".join(suitability_readiness["blockers"]) or (
        "Dataset meets the suitability training gate."
    )
    durable = is_durable_training_available()
    suitability_readiness["can_train_now"] = (
        durable and suitability_readiness["eligible"] and not suitability_readiness["blockers"]
    )
    suitability_readiness["training_supported"] = durable
    suitability_readiness["durable_tracking"] = durable
    suitability_readiness["training_unavailable_reason"] = (
        None
        if durable
        else (
            "Training is synchronous and has no persistent job store or worker; "
            "durable training is disabled until deployment infrastructure is configured."
        )
    )
    suitability_status.details["training_readiness"] = suitability_readiness
    last_training = dataset_info["last_successful_training"] or {}
    active_model = last_training.get("active_inference_model") or {}
    registry_info["dataset"] = {
        "eligible_pairs": dataset_info["current"]["eligible_pairs"],
        "eligible_jobs": dataset_info["current"]["eligible_jobs"],
        "matches_last_training": not dataset_info["dataset_changed_since_last_training"],
        # Historical counts: the last successful run and the model serving now.
        "last_training_run_pairs": last_training.get("rows_fitted"),
        "last_training_run_jobs": last_training.get("jobs_in_training"),
        "last_training_run_version": last_training.get("version"),
        "serving_model_pairs": active_model.get("rows_fitted"),
        "serving_model_jobs": active_model.get("jobs_in_training"),
        "serving_model_version": active_model.get("version"),
        "third_party_hardcoded_counts": False,
    }

    ranking = ranking_readiness(session, workspace_id=workspace_id)
    ranking_dataset = build_training_dataset(session, workspace_id=workspace_id)
    ranking_minimum_jobs = int(ranking["minimum_total_job_groups"])
    ranking_candidates = _candidate_count_for_pairs(
        session, workspace_id, [str(value) for value in ranking_dataset.pair_id]
    )
    ranking_training_blockers = (
        [] if ranking["feasible_now"] else [ranking["reason"]]
    )
    durable = is_durable_training_available()
    ranking_snapshot = latest_successful_snapshot(
        registry_root, model_name="candidate-ranking", workspace_id=workspace_id
    )
    ranking["training_readiness"] = {
        "eligible": bool(ranking["feasible_now"]),
        "eligible_jobs": int(ranking["dataset"]["jobs"]),
        "required_jobs": ranking_minimum_jobs,
        "eligible_candidates": ranking_candidates,
        "required_candidates": 0,
        "eligible_pairs": int(ranking["dataset"]["rows"]),
        "required_pairs": int(ranking["required_total_pairs"]),
        "additional_jobs_required": int(ranking["jobs_needed"]),
        "additional_candidates_required": 0,
        "additional_pairs_required": int(ranking["additional_pairs_required"]),
        "dataset_fingerprint": ranking["dataset"]["fingerprint"],
        "blockers": ranking_training_blockers,
        "reason": ranking["reason"],
        "can_train_now": durable and bool(ranking["feasible_now"]) and not ranking_training_blockers,
        "training_supported": durable,
        "training_unavailable_reason": (
            None
            if durable
            else "Ranking has no registered model trainer or durable training-job worker."
        ),
        "previously_used": {"jobs": None, "candidates": None, "pairs": None, "dataset_fingerprint": None},
        "newly_eligible_pairs": None,
    }
    ranking_status = CapabilityStatus(
        key="ranking",
        name="Candidate Ranking",
        purpose="Order candidates for a job by learned relevance.",
        method="Learning-to-rank contract over per-pair relevance scores (not trained)",
        state=CapabilityState.AVAILABLE
        if ranking_snapshot
        else CapabilityState(ranking["state"]),
        trained=ranking_snapshot is not None,
        evaluated=ranking_snapshot is not None,
        integration="registered ranking model + job-scoped inference"
        if ranking_snapshot
        else "readiness + evaluation harness only",
        limitations=[
            "No validation fold holds 3+ fully labeled multi-level jobs."
            if not ranking["feasible_now"]
            else "Training-data gate is satisfied; no ranking model is registered.",
            "TF-IDF ordering remains the operational ranking.",
        ],
        details={
            "feasible_now": ranking["feasible_now"],
            "gate": ranking["gate"],
            "folds": ranking["folds"],
            "metrics_contract": ranking["metrics_contract"],
            "reason": ranking["reason"],
            "training_readiness": ranking["training_readiness"],
        },
    )

    candidate_profiles = list(
        session.scalars(
            select(Candidate)
            .options(selectinload(Candidate.skills))
            .where(Candidate.workspace_id == workspace_id)
        ).all()
    )
    segmentation_readiness = segmentation.training_readiness(
        candidate_profiles, workspace_id=workspace_id
    )
    segmentation_ready = segmentation_readiness["eligible"]
    segmentation_snapshot = latest_successful_snapshot(
        registry_root,
        model_name=segmentation.SEGMENTATION_MODEL_NAME,
        workspace_id=workspace_id,
    )
    segmentation_status = CapabilityStatus(
        key="segmentation",
        name="Candidate Segmentation",
        purpose="Group candidates by non-sensitive profile structure.",
        method="K-Means on standardized experience/skills/profile-completeness features",
        state=CapabilityState.AVAILABLE
        if segmentation_snapshot
        else CapabilityState.EXPERIMENTAL
        if segmentation_ready
        else CapabilityState.BLOCKED_INSUFFICIENT_DATA,
        trained=segmentation_snapshot is not None,
        evaluated=segmentation_snapshot is not None,
        integration="registered persisted K-Means + workspace inference"
        if segmentation_snapshot
        else "on-demand workspace clustering",
        limitations=[
            "Segments are descriptive, never suitability labels.",
            "Small samples give unstable silhouettes.",
        ],
        details={
            "workspace_candidates": len(candidate_profiles),
            "min_candidates": segmentation.MIN_CANDIDATES,
            "features": segmentation.SEGMENTATION_FEATURES,
            "training_readiness": {
                **segmentation_readiness,
                "can_train_now": durable and segmentation_readiness["eligible"] and not segmentation_readiness["blockers"],
                "training_supported": durable,
                "additional_jobs_required": 0,
                "additional_candidates_required": max(
                    0, segmentation.MIN_CANDIDATES - segmentation_readiness["eligible_candidates"]
                ),
                "additional_pairs_required": 0,
                "training_unavailable_reason": (
                    None
                    if durable
                    else (
                        "Segmentation can run on demand but has no persisted K-Means trainer "
                        "or durable training-job worker."
                    )
                ),
                "previously_used": {"jobs": None, "candidates": None, "pairs": None, "dataset_fingerprint": None},
                "newly_eligible_pairs": None,
            },
        },
    )

    semantic_info = semantic.status()
    semantic_status = CapabilityStatus(
        key="semantic_matching",
        name="Semantic Resume Matching",
        purpose="Compare job text and candidate profiles by meaning.",
        method=f"Sentence Transformers ({semantic.DEFAULT_MODEL})",
        state=CapabilityState(semantic_info["state"]),
        trained=False,
        evaluated=semantic_info["evaluated"],
        integration="comparison harness; TF-IDF remains the production baseline",
        limitations=[
            "Embedding dependency is not installed."
            if not semantic_info["dependency_available"]
            else "Embedding model weights are not provisioned locally."
            if not semantic_info["model_weights_available"]
            else "Similarity has not been evaluated against human relevance labels.",
            "TF-IDF remains the production baseline.",
        ],
        details=semantic_info,
    )

    tth = time_to_hire.readiness(session, workspace_id=workspace_id)
    tth_analytics = time_to_hire.analytics(session, workspace_id=workspace_id)
    tth_status = CapabilityStatus(
        key="time_to_hire",
        name="Time-to-Hire Prediction",
        purpose="Estimate days from job opening to fill.",
        method="RandomForestRegressor (contract only, untrained)",
        state=CapabilityState.BLOCKED_INSUFFICIENT_DATA,
        trained=False,
        evaluated=False,
        integration="data contract and readiness assessment only",
        limitations=[
            "Descriptive lifecycle analytics are available where immutable events exist.",
            "Prediction remains unavailable until sufficient reliable history exists.",
        ],
        details={
            "target_definition": tth["target_definition"],
            "observed": tth["observed"],
            "blockers": tth["blockers"],
            "metrics_contract": tth["metrics_contract"],
            "analytics_state": tth_analytics["state"],
            "analytics_metrics": tth_analytics["metrics"],
            "analytics_coverage": tth_analytics["coverage"],
            "analytics_blockers": tth_analytics["blockers"],
        },
    )

    return {
        "workspace_id": str(workspace_id),
        "baseline": {
            "name": "TF-IDF + cosine similarity",
            "status": "production baseline (unchanged)",
            "module": "ml_project.matching.match_candidates",
        },
        "capabilities": [
            status.to_dict()
            for status in (
                suitability_status,
                ranking_status,
                segmentation_status,
                semantic_status,
                tth_status,
            )
        ],
        "registry": registry_info,
        "dataset": dataset_info,
    }
