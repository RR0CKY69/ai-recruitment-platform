"""Capability catalog: one honest readiness view across all five modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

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
from ml_project.feature_extraction import build_training_dataset
from ml_project.model_registry import ModelRegistry, ModelVersionID
from ml_project.models import Candidate, EvaluationLabel, Job, JobCandidate
from ml_project.training_harness import dataset_fingerprint

CAPABILITY_KEYS = (
    "suitability",
    "ranking",
    "segmentation",
    "semantic_matching",
    "time_to_hire",
)


def _suitability_status(registry_root: Path | None) -> tuple[CapabilityStatus, dict[str, Any]]:
    registry = ModelRegistry(registry_root)
    model_id = ModelVersionID(suitability.MODEL_NAME, suitability.MODEL_VERSION)
    registry_info: dict[str, Any] = {"model_version_id": model_id.metadata_id}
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
    fingerprint = dataset_fingerprint(dataset)
    eligible_pairs = int(len(dataset.target))
    eligible_jobs = int(dataset.job_group.nunique())
    eligible_job_ids = sorted(str(value) for value in dataset.job_group.unique())
    distribution = {
        str(label): int(count)
        for label, count in dataset.target.value_counts().sort_index().items()
    }
    eligibility = training_eligibility(dataset)

    snapshot = latest_successful_snapshot(registry_root)
    snapshot_rows = snapshot.get("rows_fitted") if snapshot else None
    snapshot_jobs = snapshot.get("jobs_in_training") if snapshot else None
    pending_pairs = (
        max(0, eligible_pairs - int(snapshot_rows))
        if snapshot_rows is not None
        else None
    )
    changed = bool(
        snapshot
        and snapshot.get("dataset_fingerprint")
        and snapshot.get("dataset_fingerprint") != fingerprint
    )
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
        "retraining": {
            "available": bool(eligibility["eligible"]),
            "is_automatic": False,
            "command": RETRAIN_COMMAND,
            "note": (
                "Retraining is explicit and operator-run. It registers a new "
                "experimental snapshot and never overwrites the last successful model. "
                "New eligible records are picked up by the next run automatically."
            ),
            "blockers": eligibility["blockers"],
        },
    }


def build_catalog(
    session: Session, workspace_id: Any, registry_root: Path | None = None
) -> dict[str, Any]:
    """Assemble measured readiness for all capabilities in one workspace."""
    suitability_status, registry_info = _suitability_status(registry_root)
    dataset_info = _dataset_availability(session, workspace_id, registry_root)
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
    ranking_status = CapabilityStatus(
        key="ranking",
        name="Candidate Ranking",
        purpose="Order candidates for a job by learned relevance.",
        method="Learning-to-rank contract over per-pair relevance scores (not trained)",
        state=CapabilityState(ranking["state"]),
        trained=False,
        evaluated=False,
        integration="readiness + evaluation harness only",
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
        },
    )

    candidate_count = (
        session.scalar(
            select(func.count()).select_from(Candidate).where(Candidate.workspace_id == workspace_id)
        )
        or 0
    )
    segmentation_ready = candidate_count >= segmentation.MIN_CANDIDATES
    segmentation_status = CapabilityStatus(
        key="segmentation",
        name="Candidate Segmentation",
        purpose="Group candidates by non-sensitive profile structure.",
        method="K-Means on standardized experience/skills/profile-completeness features",
        state=CapabilityState.EXPERIMENTAL
        if segmentation_ready
        else CapabilityState.BLOCKED_INSUFFICIENT_DATA,
        trained=False,
        evaluated=False,
        integration="on-demand workspace clustering",
        limitations=[
            "Segments are descriptive, never suitability labels.",
            "Small samples give unstable silhouettes.",
        ],
        details={
            "workspace_candidates": int(candidate_count),
            "min_candidates": segmentation.MIN_CANDIDATES,
            "features": segmentation.SEGMENTATION_FEATURES,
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
