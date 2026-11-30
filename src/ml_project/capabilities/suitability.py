"""Capability 1 — candidate suitability prediction (experimental RandomForest).

The estimator is loaded exclusively through the verified filesystem registry:
artifact SHA-256, feature schema, and frozen-schema compatibility are checked
before use. Predictions are out-of-sample *relative to training folds only in
the recorded cross-validation*; for live pairs the score comes from a model
fitted on all current training rows, so it is decision support, not proof.

No database writes. Probabilities are uncalibrated and are labelled as such.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from ml_project.capabilities.status import CapabilityUnavailable
from ml_project.feature_extraction import FEATURE_COLUMNS, extract_pair_features, pool_tfidf_scores
from ml_project.model_registry import ModelRegistry, ModelVersionID, RegistryError
from ml_project.models import Candidate, Job, JobRequirement

CAPABILITY_KEY = "suitability"
MODEL_NAME = "suitability-rf"
MODEL_VERSION = "0.1.1-exp"

CLASS_LABELS: dict[int, str] = {
    0: "Not suitable",
    1: "Partially suitable",
    2: "Suitable",
}

_model_cache: dict[str, tuple[int, int, Any, dict[str, Any]]] = {}
_probe_cache: dict[str, tuple[int, int, dict[str, Any]]] = {}


def model_version_id() -> ModelVersionID:
    return ModelVersionID(MODEL_NAME, MODEL_VERSION)


def _load_model(registry_root: Path | None) -> tuple[Any, dict[str, Any]]:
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
    """Check registry readiness without deserializing the estimator."""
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

    estimator, metadata = _load_model(registry_root)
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
