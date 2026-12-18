"""Capability 3 — candidate segmentation (K-Means over non-sensitive structure).

Segments describe profile *shape* only: experience level, skill breadth,
skill depth, and profile completeness. Names, emails, locations, education,
and every identifier are excluded, so a segment can never be read as a
protected-attribute proxy. Cluster membership is explicitly not a hiring
signal and is never converted into a suitability label.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from sqlalchemy import select

from ml_project.artifact_storage import get_artifact_storage
from ml_project.capabilities.status import CapabilityUnavailable
from ml_project.model_registry import (
    ModelRegistry,
    ModelVersionID,
    RegistryError,
    default_registry_root,
)
from ml_project.models import Candidate
from ml_project.training_harness import EXPERIMENTS_DIR

if TYPE_CHECKING:  # pragma: no cover - typing only
    from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

CAPABILITY_KEY = "segmentation"
MIN_CANDIDATES = 12
MIN_ROWS_PER_CLUSTER = 2
MAX_CLUSTERS = 6
RANDOM_STATE = 42
SEGMENTATION_MODEL_NAME = "candidate-segmentation"
SEGMENTATION_MODEL_VERSION = "1.0.0-exp"

#: Feature contract: non-sensitive profile structure only.
SEGMENTATION_FEATURES: list[dict[str, str]] = [
    {
        "name": "experience_years",
        "description": "Self-reported total years of experience",
        "rationale": "Professional seniority only; no protected attributes",
    },
    {
        "name": "skills_count",
        "description": "Number of listed skills",
        "rationale": "Skill breadth from the candidate's own skill list",
    },
    {
        "name": "avg_skill_years",
        "description": "Mean years per listed skill (dropped when entirely unknown)",
        "rationale": "Skill depth; missing values are imputed inside the model",
    },
    {
        "name": "summary_length",
        "description": "Character count of the professional summary",
        "rationale": "Profile completeness only; text content is not used",
    },
    {
        "name": "title_token_count",
        "description": "Token count of the current job title",
        "rationale": "Role granularity only; the title text is not scored",
    },
]
_FEATURE_NAMES = [feature["name"] for feature in SEGMENTATION_FEATURES]


def _raw_rows(candidates: list[Candidate]) -> np.ndarray:
    rows = []
    for candidate in candidates:
        skills = [skill for skill in (candidate.skills or []) if skill.name]
        years = [skill.years_experience for skill in skills if skill.years_experience is not None]
        rows.append(
            [
                float(candidate.experience_years) if candidate.experience_years is not None else np.nan,
                float(len(skills)),
                float(np.mean(years)) if years else np.nan,
                float(len(candidate.summary or "")),
                float(len((candidate.current_title or "").split())),
            ]
        )
    return np.asarray(rows, dtype=float)


def training_readiness(
    candidates: list[Candidate], *, workspace_id: Any | None = None
) -> dict[str, Any]:
    """Measure clustering readiness from usable non-sensitive profile data."""
    scoped_candidates = [
        candidate
        for candidate in candidates
        if workspace_id is None or str(candidate.workspace_id) == str(workspace_id)
    ]
    eligible = sorted(
        _usable_candidates(scoped_candidates), key=lambda candidate: str(candidate.id)
    )
    matrix, _ = _select_columns(_raw_rows(eligible)) if eligible else (
        np.empty((0, 0), dtype=float),
        [],
    )
    if matrix.size:
        matrix = _impute(matrix)
        distinct_profiles = int(np.unique(matrix, axis=0).shape[0])
    else:
        distinct_profiles = 0
    fingerprint = None
    if workspace_id is not None:
        payload = {
            "workspace_id": str(workspace_id),
            "candidate_ids": sorted(str(candidate.id) for candidate in eligible),
            "features": matrix.round(10).tolist() if matrix.size else [],
        }
        fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
    blockers = []
    if len(eligible) < MIN_CANDIDATES:
        blockers.append(
            f"Needs at least {MIN_CANDIDATES} usable workspace profiles; found {len(eligible)}."
        )
    if distinct_profiles < 2:
        blockers.append("At least two distinct profile feature vectors are required.")
    return {
        "capability": CAPABILITY_KEY,
        "eligible": not blockers,
        "eligible_candidates": len(eligible),
        "required_candidates": MIN_CANDIDATES,
        "distinct_profiles": distinct_profiles,
        "eligible_jobs": 0,
        "required_jobs": 0,
        "eligible_pairs": 0,
        "required_pairs": 0,
        "dataset_fingerprint": fingerprint,
        "blockers": blockers,
        "reason": "; ".join(blockers) if blockers else "Candidate population meets K-Means requirements.",
    }


def _usable_candidates(candidates: list[Candidate]) -> list[Candidate]:
    return [
        candidate
        for candidate in candidates
        if candidate.experience_years is not None
        or any(skill.name for skill in (candidate.skills or []))
        or bool((candidate.summary or "").strip())
        or bool((candidate.current_title or "").strip())
    ]


def _select_columns(matrix: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Drop features that are entirely unobserved in this workspace."""
    keep = [index for index in range(matrix.shape[1]) if not np.all(np.isnan(matrix[:, index]))]
    return matrix[:, keep], [_FEATURE_NAMES[index] for index in keep]


def _impute(matrix: np.ndarray) -> np.ndarray:
    filled = matrix.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        medians = np.nanmedian(filled, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    rows, columns = np.where(np.isnan(filled))
    filled[rows, columns] = medians[columns]
    return filled


def _min_cluster_size(labels: np.ndarray) -> int:
    values, counts = np.unique(labels, return_counts=True)
    return int(counts.min()) if len(values) else 0


def _fit_labels(matrix: np.ndarray, n_clusters: int) -> np.ndarray:
    scaler = StandardScaler().fit(matrix)
    scaled = scaler.transform(matrix)
    return KMeans(
        n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10
    ).fit_predict(scaled)


def _segment_label(profile: dict[str, float]) -> str:
    """Describe a cluster using only its observed profile characteristics."""
    experience = profile.get("experience_years", 0.0)
    if experience >= 7:
        level = "Senior"
    elif experience >= 3:
        level = "Mid-Level"
    else:
        level = "Junior"

    skills = profile.get("skills_count", 0.0)
    if skills >= 5:
        breadth = "Broad Skills"
    elif skills >= 2:
        breadth = "Specialized Skills"
    else:
        breadth = "Developing Skills"
    return f"{level} · {breadth}"


def choose_cluster_count(matrix: np.ndarray) -> tuple[int, float | None]:
    """Select k by silhouette score, skipping degenerate clusterings."""
    n_samples = len(matrix)
    upper = min(MAX_CLUSTERS, max(2, n_samples // 6))
    best_k, best_score = 2, None
    scaled = StandardScaler().fit_transform(matrix)
    for k in range(2, upper + 1):
        labels = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit_predict(scaled)
        if len(set(labels)) < 2 or _min_cluster_size(labels) < MIN_ROWS_PER_CLUSTER:
            continue
        score = float(silhouette_score(scaled, labels))
        if best_score is None or score > best_score:
            best_k, best_score = k, score
    return best_k, best_score


def segment_candidates(
    candidates: list[Candidate], *, n_clusters: int | None = None
) -> dict[str, Any]:
    """Cluster candidates by profile structure; read-only and non-sensitive."""
    readiness = training_readiness(candidates)
    if not readiness["eligible"]:
        raise CapabilityUnavailable(CAPABILITY_KEY, readiness["reason"])
    candidates = sorted(_usable_candidates(candidates), key=lambda candidate: str(candidate.id))
    selected, used_features = _select_columns(_raw_rows(candidates))
    matrix = _impute(selected)

    silhouette: float | None = None
    if n_clusters is None:
        n_clusters, silhouette = choose_cluster_count(matrix)
    else:
        n_clusters = max(2, min(n_clusters, len(candidates) // MIN_ROWS_PER_CLUSTER))
    labels: np.ndarray | None = None
    selected_k = n_clusters
    for candidate_k in range(n_clusters, 1, -1):
        probe = _fit_labels(matrix, candidate_k)
        if _min_cluster_size(probe) >= MIN_ROWS_PER_CLUSTER:
            labels = probe
            selected_k = candidate_k
            break
    if labels is None:
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            "could not produce final assignments with at least "
            f"{MIN_ROWS_PER_CLUSTER} candidates in every segment",
        )
    n_clusters = selected_k
    scaled = StandardScaler().fit_transform(matrix)
    if len(set(labels)) >= 2:
        silhouette = float(silhouette_score(scaled, labels))

    assignments = []
    profiles: dict[int, list[int]] = {}
    for candidate, label in zip(candidates, labels, strict=True):
        segment = int(label)
        profiles.setdefault(segment, []).append(len(assignments))
        assignments.append(
            {
                "candidate_id": str(candidate.id),
                "candidate_name": candidate.full_name,
                "segment": segment,
            }
        )

    raw_profiles = {
        segment: {
            name: round(float(value), 2)
            for name, value in zip(used_features, matrix[indices].mean(axis=0), strict=True)
        }
        for segment, indices in profiles.items()
    }
    ordered_segments = sorted(
        profiles,
        key=lambda segment: (
            -raw_profiles[segment].get("experience_years", 0.0),
            -raw_profiles[segment].get("skills_count", 0.0),
            -raw_profiles[segment].get("summary_length", 0.0),
            segment,
        ),
    )
    segment_numbers = {segment: index for index, segment in enumerate(ordered_segments)}
    for assignment in assignments:
        assignment["segment"] = segment_numbers[assignment["segment"]]
        assignment["segment_label"] = _segment_label(
            raw_profiles[ordered_segments[assignment["segment"]]]
        )

    segments = []
    for segment in ordered_segments:
        stable_segment = segment_numbers[segment]
        indices = profiles[segment]
        segments.append(
            {
                "segment": stable_segment,
                "size": len(indices),
                "label": _segment_label(raw_profiles[segment]),
                "profiles": raw_profiles[segment],
                "candidate_ids": [str(candidates[index].id) for index in indices],
                "candidate_names": [candidates[index].full_name for index in indices],
            }
        )

    return {
        "capability": CAPABILITY_KEY,
        "state": "experimental",
        "n_candidates": len(candidates),
        "n_clusters": n_clusters,
        "silhouette_score": silhouette,
        "features": [f for f in SEGMENTATION_FEATURES if f["name"] in used_features],
        "segments": segments,
        "assignments": assignments,
        "excluded_attributes": [
            "name",
            "email",
            "location",
            "education",
            "candidate_id (identifier, returned only for display)",
            "all evaluation labels and pipeline stages",
        ],
        "stability_note": (
            "Segments are recomputed from the current candidate population. "
            "Segment identifiers are not permanent, and membership may change "
            "when the candidate population changes."
        ),
        "warnings": [
            "Segments describe profile structure only and are not suitability or hiring signals.",
            f"Silhouette scores on {len(candidates)} candidates are indicative, not conclusive.",
        ],
    }


def _next_segmentation_version(registry: ModelRegistry) -> str:
    pattern = re.compile(r"^(\d+)\.(\d+)\.(\d+)-exp$")
    versions = []
    for record in registry.list_models():
        if record.get("model_name") == SEGMENTATION_MODEL_NAME:
            match = pattern.match(str(record.get("version", "")))
            if match:
                versions.append(tuple(int(value) for value in match.groups()))
    if not versions:
        return "1.0.0-exp"
    major, minor, patch = max(versions)
    return f"{major}.{minor}.{patch + 1}-exp"


def train_segmentation_snapshot(
    candidates: list[Candidate],
    *,
    workspace_id: Any,
    registry_root: Any | None = None,
) -> dict[str, Any]:
    """Fit and register a persisted K-Means snapshot for a workspace."""
    readiness = training_readiness(candidates, workspace_id=workspace_id)
    if not readiness["eligible"]:
        raise CapabilityUnavailable(CAPABILITY_KEY, readiness["reason"])

    eligible = sorted(_usable_candidates(candidates), key=lambda candidate: str(candidate.id))
    selected, used_features = _select_columns(_raw_rows(eligible))
    matrix = _impute(selected)
    n_clusters, silhouette = choose_cluster_count(matrix)
    scaler = StandardScaler().fit(matrix)
    scaled = scaler.transform(matrix)
    kmeans = KMeans(
        n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10
    ).fit(scaled)

    serialized = io.BytesIO()
    joblib.dump(
        {
            "kmeans": kmeans,
            "scaler": scaler,
            "used_features": used_features,
            "n_clusters": n_clusters,
        },
        serialized,
    )

    registry = ModelRegistry(
        registry_root if registry_root is not None else default_registry_root()
    )
    version = _next_segmentation_version(registry)
    model_id = ModelVersionID(SEGMENTATION_MODEL_NAME, version)
    metadata = registry.register_model(
        model_id,
        algorithm="kmeans",
        experiment_id=f"segmentation_{workspace_id}",
        dataset_fingerprint=readiness["dataset_fingerprint"],
        feature_schema_version="1.0",
        feature_columns=used_features,
        excluded_features=[
            name for name in _FEATURE_NAMES if name not in used_features
        ],
        random_seed=RANDOM_STATE,
        hyperparameters={"n_clusters": n_clusters, "n_init": 10},
        validation_strategy="silhouette score with a minimum cluster-size gate",
        fold_count=0,
        macro_f1=0.0,
        balanced_accuracy=0.0,
        per_class_metrics={},
        artifact_bytes=serialized.getvalue(),
        extra={
            "snapshot_fitted_on": "complete usable workspace candidate population",
            "rows_fitted": len(eligible),
            "candidates_in_training": len(eligible),
            "workspace_id": str(workspace_id),
            "n_clusters": n_clusters,
            "silhouette_score": silhouette,
        },
    )

    # ---- Segmentation experiment report (reproducible evaluation) ----
    # Multi-seed stability analysis: re-run K-Means with different random
    # seeds and measure label assignment stability via Adjusted Rand Index.
    stability_seeds = [RANDOM_STATE, 123, 456, 789, 1011]
    stability_scores: list[float] = []
    base_labels = kmeans.labels_
    for seed in stability_seeds:
        if seed == RANDOM_STATE:
            stability_scores.append(1.0)  # base seed matches itself
            continue
        probe_kmeans = KMeans(
            n_clusters=n_clusters, random_state=seed, n_init=10
        ).fit(scaled)
        stability_scores.append(
            float(adjusted_rand_score(base_labels, probe_kmeans.labels_))
        )
    mean_stability = float(np.mean(stability_scores)) if stability_scores else 0.0

    # Cluster sizes and percentages
    cluster_sizes = [int(size) for size in np.unique(base_labels, return_counts=True)[1]]
    total = len(eligible)
    cluster_percentages = [round(size / total * 100, 2) for size in cluster_sizes]
    imbalance_ratio = (
        round(max(cluster_sizes) / min(cluster_sizes), 2)
        if min(cluster_sizes) > 0
        else float("inf")
    )

    # Cluster feature profiles (mean of each used feature per cluster)
    feature_profiles: list[dict[str, Any]] = []
    for cluster_id in range(n_clusters):
        cluster_mask = base_labels == cluster_id
        cluster_matrix = matrix[cluster_mask]
        profile: dict[str, Any] = {
            "cluster": cluster_id,
            "size": int(cluster_mask.sum()),
            "percentage": round(cluster_mask.sum() / total * 100, 2),
        }
        for feat_idx, feat_name in enumerate(used_features):
            profile[feat_name] = round(float(cluster_matrix[:, feat_idx].mean()), 2)
        feature_profiles.append(profile)

    # Additional cluster validity metrics (mathematically valid when n_clusters >= 2)
    calinski_harabasz = None
    davies_bouldin = None
    if n_clusters >= 2 and total > n_clusters:
        try:
            calinski_harabasz = float(
                calinski_harabasz_score(matrix, base_labels)
            )
        except ValueError:
            calinski_harabasz = None
        try:
            davies_bouldin = float(davies_bouldin_score(matrix, base_labels))
        except ValueError:
            davies_bouldin = None

    report = {
        "experiment_id": f"segmentation_{workspace_id}",
        "model_name": SEGMENTATION_MODEL_NAME,
        "model_version": version,
        "model_version_id": model_id.metadata_id,
        "algorithm": "kmeans",
        "workspace_id": str(workspace_id),
        "dataset_fingerprint": readiness["dataset_fingerprint"],
        "trained_at_utc": metadata["trained_at_utc"],
        "n_candidates": total,
        "n_clusters": n_clusters,
        "silhouette_score": silhouette,
        "calinski_harabasz_score": calinski_harabasz,
        "davies_bouldin_score": davies_bouldin,
        "cluster_imbalance_ratio": imbalance_ratio,
        "stability": {
            "seeds_tested": stability_seeds,
            "adjusted_rand_index_scores": stability_scores,
            "mean_adjusted_rand_index": mean_stability,
        },
        "cluster_profiles": feature_profiles,
        "cluster_distribution": [
            {"cluster": i, "size": cluster_sizes[i], "percentage": cluster_percentages[i]}
            for i in range(n_clusters)
        ],
        "excluded_attributes": [
            "name",
            "email",
            "location",
            "education",
            "candidate_id (identifier, returned only for display)",
            "all evaluation labels and pipeline stages",
        ],
        "warnings": [
            "Segments describe profile structure only and are not suitability or hiring signals.",
            f"Silhouette score on {total} candidates is indicative, not conclusive.",
        ],
    }

    # Write experiment report to reports/experiments/ (no overwrite of registry artifact).
    try:
        report_dir = EXPERIMENTS_DIR
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = (
            report_dir
            / f"segmentation_{datetime.now(UTC):%Y%m%d_%H%M%S}_{readiness['dataset_fingerprint'][:8]}.json"
        )
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
    except (OSError, TypeError, ValueError) as error:
        # Report writing is best-effort; the model registration is the durable
        # result, so a failed report must not fail the training run.
        logger.warning(
            "segmentation.report_write_failed error_type=%s error=%s",
            type(error).__name__,
            error,
        )

    return {
        "model_name": SEGMENTATION_MODEL_NAME,
        "model_version": version,
        "model_version_id": model_id.metadata_id,
        "dataset_fingerprint": readiness["dataset_fingerprint"],
        "n_candidates": len(eligible),
        "n_clusters": n_clusters,
        "silhouette_score": silhouette,
        "metadata": metadata,
        "evaluation_report": report,
    }


def evaluate_segmentation_snapshot(
    session: Session,
    *,
    workspace_id: Any,
    registry_root: Any | None = None,
    output_dir: Any | None = None,
) -> dict[str, Any]:
    """Read-only evaluation of an existing registered segmentation snapshot.

    Loads the most recent registered candidate-segmentation model for the
    workspace, evaluates it against the current candidate dataset, and writes
    a report to a local file. Does NOT fit, register, or modify any model.

    Parameters
    ----------
    session : Session
        Read-only SQLAlchemy session connected to the production database.
    workspace_id : Any
        Workspace identifier (e.g. Kinetic Hire UUID).
    registry_root : Any, optional
        Registry root directory. Defaults to ``default_registry_root()``.
    output_dir : Any, optional
        Output directory for the evaluation report. Defaults to
        ``reports/experiments/``.

    Returns
    -------
    dict
        Evaluation report with cluster sizes, percentages, feature profiles,
        silhouette score, Calinski-Harabasz score, Davies-Bouldin score, and
        multi-seed Adjusted Rand Index stability.
    """
    from ml_project.config import get_artifact_storage_settings

    registry = ModelRegistry(
        registry_root if registry_root is not None else default_registry_root()
    )

    # Load the exact version 1.0.0-exp for this workspace.
    # Do NOT select the latest registered version implicitly.
    records = [
        record
        for record in registry.list_models()
        if record.get("model_name") == SEGMENTATION_MODEL_NAME
        and record.get("version") == SEGMENTATION_MODEL_VERSION
        and record.get("lifecycle_status") != "rejected"
        and (record.get("extra") or {}).get("workspace_id") == str(workspace_id)
        and str(record.get("version")) == "1.0.0-exp"
    ]
    settings = get_artifact_storage_settings()
    if not records and settings.is_tigris:
        storage = get_artifact_storage(settings, read_only=True)
        metadata = storage.download_metadata(SEGMENTATION_MODEL_VERSION)
        if (
            metadata.get("model_name") == SEGMENTATION_MODEL_NAME
            and metadata.get("version") == SEGMENTATION_MODEL_VERSION
            and (metadata.get("extra") or {}).get("workspace_id") == str(workspace_id)
        ):
            records = [{
                **metadata,
                "model_name": SEGMENTATION_MODEL_NAME,
                "version": SEGMENTATION_MODEL_VERSION,
                "model_version_id": f"{SEGMENTATION_MODEL_NAME}__{SEGMENTATION_MODEL_VERSION}",
                "dataset_fingerprint": metadata.get("dataset_fingerprint"),
            }]
    if not records:
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            (
                f"No registered segmentation model version 1.0.0-exp found for "
                f"workspace {workspace_id}."
            ),
        )
    record = records[0]
    model_id = ModelVersionID(SEGMENTATION_MODEL_NAME, str(record["version"]))

    # Load the registered model bundle (read-only; no fitting).
    bundle, metadata = registry.load_registered_model(model_id)
    kmeans = bundle["kmeans"]
    scaler = bundle["scaler"]
    used_features = bundle["used_features"]
    n_clusters = bundle["n_clusters"]

    # Load candidates for this workspace from the database (read-only).
    candidates = list(
        session.scalars(
            select(Candidate).where(Candidate.workspace_id == workspace_id)
        ).all()
    )
    eligible = sorted(_usable_candidates(candidates), key=lambda candidate: str(candidate.id))

    # Build feature matrix using the same features as training.
    selected, _ = _select_columns(_raw_rows(eligible))
    matrix = _impute(selected)

    # Verify feature alignment with the trained model.
    if selected.shape[1] != len(used_features):
        raise CapabilityUnavailable(
            CAPABILITY_KEY,
            f"Feature dimension mismatch: trained model expects "
            f"{len(used_features)} features, dataset provides "
            f"{selected.shape[1]}.",
        )

    # Predict cluster assignments using the loaded model (no re-fitting).
    scaled = scaler.transform(matrix)
    labels = kmeans.predict(scaled)
    total = len(eligible)

    # Cluster sizes and percentages.
    _, cluster_sizes = np.unique(labels, return_counts=True)
    cluster_sizes = [int(s) for s in cluster_sizes]
    cluster_percentages = [round(s / total * 100, 2) for s in cluster_sizes]
    imbalance_ratio = (
        round(max(cluster_sizes) / min(cluster_sizes), 2)
        if min(cluster_sizes) > 0
        else float("inf")
    )

    # Cluster feature profiles.
    feature_profiles = []
    for cluster_id in range(n_clusters):
        cluster_mask = labels == cluster_id
        cluster_matrix = matrix[cluster_mask]
        profile: dict[str, Any] = {
            "cluster": int(cluster_id),
            "size": int(cluster_mask.sum()),
            "percentage": round(cluster_mask.sum() / total * 100, 2),
        }
        for feat_idx, feat_name in enumerate(used_features):
            profile[feat_name] = round(float(cluster_matrix[:, feat_idx].mean()), 2)
        feature_profiles.append(profile)

    # Cluster validity metrics (mathematically valid when n_clusters >= 2).
    silhouette = None
    calinski_harabasz = None
    davies_bouldin = None
    if n_clusters >= 2 and total > n_clusters:
        try:
            silhouette = float(silhouette_score(matrix, labels))
        except ValueError:
            silhouette = None
        try:
            calinski_harabasz = float(calinski_harabasz_score(matrix, labels))
        except ValueError:
            calinski_harabasz = None
        try:
            davies_bouldin = float(davies_bouldin_score(matrix, labels))
        except ValueError:
            davies_bouldin = None

    # ---- SUPPLEMENTARY STABILITY ANALYSIS (NOT part of registered model eval) ----
    # Temporary K-Means models are fitted IN MEMORY only. They are NOT registered,
    # saved, promoted, or used to replace the registered model. These results are
    # supplementary stability analysis, NOT an evaluation of the registered model's
    # training history.
    stability_seeds = [RANDOM_STATE, 123, 456, 789, 1011]
    stability_scores = []
    for seed in stability_seeds:
        if seed == RANDOM_STATE:
            stability_scores.append(1.0)
            continue
        probe_kmeans = KMeans(
            n_clusters=n_clusters, random_state=seed, n_init=10
        ).fit(scaled)
        stability_scores.append(
            float(adjusted_rand_score(labels, probe_kmeans.labels_))
        )
    mean_stability = float(np.mean(stability_scores)) if stability_scores else 0.0

    report = {
        "evaluation_type": "read_only_segmentation_evaluation",
        "model_name": SEGMENTATION_MODEL_NAME,
        "model_version": str(record["version"]),
        "model_version_id": model_id.metadata_id,
        "workspace_id": str(workspace_id),
        "dataset_fingerprint": metadata.get("dataset_fingerprint"),
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "n_candidates": total,
        "n_clusters": n_clusters,
        "silhouette_score": silhouette,
        "calinski_harabasz_score": calinski_harabasz,
        "davies_bouldin_score": davies_bouldin,
        "cluster_imbalance_ratio": imbalance_ratio,
        "stability": {
            "seeds_tested": stability_seeds,
            "adjusted_rand_index_scores": stability_scores,
            "mean_adjusted_rand_index": mean_stability,
            "note": "Supplementary stability analysis using temporary in-memory "
            "K-Means models. NOT part of the registered model's training history "
            "or evaluation. Temporary models are NOT registered or saved.",
        },
        "cluster_profiles": feature_profiles,
        "cluster_distribution": [
            {
                "cluster": int(i),
                "size": cluster_sizes[i],
                "percentage": cluster_percentages[i],
            }
            for i in range(n_clusters)
        ],
        "excluded_attributes": [
            "name",
            "email",
            "location",
            "education",
            "candidate_id (identifier, returned only for display)",
            "all evaluation labels and pipeline stages",
        ],
        "limitations": [
            "Evaluation is read-only; no model was fit or registered.",
            (
                "Silhouette, Calinski-Harabasz, and Davies-Bouldin scores require "
                "n_clusters >= 2 and n_samples > n_clusters."
            ),
            (
                "Adjusted Rand Index stability compares cluster assignments across "
                "random seeds; lower values indicate less stable clusterings. Stability "
                "results use temporary in-memory K-Means models and are supplementary "
                "analysis, NOT part of the registered model's training history."
            ),
        ],
        "warnings": [
            (
                "Segments describe profile structure only and are not suitability "
                "or hiring signals."
            ),
            "Clustering quality scores are indicative, not conclusive.",
            (
                "Stability analysis uses temporary in-memory models and does not "
                "evaluate the registered model's training history."
            ),
        ],
    }

    # Write report to a local file (does not modify any artifact or metadata).
    report_dir = Path(output_dir) if output_dir is not None else EXPERIMENTS_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = (
        report_dir
        / f"segmentation_evaluation_{workspace_id}_"
        f"{datetime.now(UTC):%Y%m%d_%H%M%S}.json"
    )
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )

    return {
        "model_name": SEGMENTATION_MODEL_NAME,
        "model_version": str(record["version"]),
        "model_version_id": model_id.metadata_id,
        "workspace_id": str(workspace_id),
        "n_candidates": total,
        "n_clusters": n_clusters,
        "silhouette_score": silhouette,
        "evaluation_report": report,
        "report_path": str(report_path),
    }


def predict_registered_segmentation(
    candidates: list[Candidate],
    *,
    workspace_id: Any,
    registry_root: Any | None = None,
) -> dict[str, Any] | None:
    """Assign candidates using the latest verified workspace segmentation snapshot."""
    from ml_project.config import get_artifact_storage_settings

    settings = get_artifact_storage_settings()
    registry = ModelRegistry(
        registry_root if registry_root is not None else default_registry_root()
    )
    records = [
        record
        for record in registry.list_models()
        if record.get("model_name") == SEGMENTATION_MODEL_NAME
        and record.get("lifecycle_status") != "rejected"
        and (record.get("extra") or {}).get("workspace_id") == str(workspace_id)
    ]
    if not records:
        return None
    record = max(records, key=lambda item: str(item.get("registered_at_utc", "")))
    model_id = ModelVersionID(SEGMENTATION_MODEL_NAME, str(record["version"]))
    if settings.is_tigris:
        from ml_project.artifact_storage import ArtifactStorageError, get_artifact_storage
        try:
            storage = get_artifact_storage(settings, read_only=True)
            data = storage.download_model(str(record["version"]))
            bundle = joblib.load(io.BytesIO(data))
            metadata = storage.download_metadata(str(record["version"]))
            if not storage.verify_model_sha256(
                str(record["version"]),
                (metadata.get("artifact") or {}).get("sha256", ""),
            ):
                raise CapabilityUnavailable(CAPABILITY_KEY, "segmentation artifact checksum mismatch")
        except ArtifactStorageError as error:
            raise CapabilityUnavailable(CAPABILITY_KEY, f"segmentation model unavailable: {error}") from error
    else:
        try:
            bundle, metadata = registry.load_registered_model(model_id)
        except RegistryError as error:
            raise CapabilityUnavailable(CAPABILITY_KEY, f"segmentation model unavailable: {error}") from error

    eligible = sorted(_usable_candidates(candidates), key=lambda candidate: str(candidate.id))
    used_features = list(bundle["used_features"])
    name_to_index = {name: index for index, name in enumerate(_FEATURE_NAMES)}
    indices = [name_to_index[name] for name in used_features]
    matrix = _raw_rows(eligible)[:, indices]
    matrix = _impute(matrix)
    labels = bundle["kmeans"].predict(bundle["scaler"].transform(matrix))
    assignments = [
        {"candidate_id": str(candidate.id), "candidate_name": candidate.full_name, "segment": int(label)}
        for candidate, label in zip(eligible, labels, strict=True)
    ]
    return {
        "capability": CAPABILITY_KEY,
        "state": "experimental",
        "model_version_id": record["model_version_id"],
        "model_version": str(record["version"]),
        "dataset_fingerprint": record["dataset_fingerprint"],
        "artifact_sha256": (metadata.get("artifact") or {}).get("sha256"),
        "n_candidates": len(eligible),
        "n_clusters": int(bundle["n_clusters"]),
        "assignments": assignments,
        "warnings": [
            "Segments describe profile structure only and are not suitability or hiring signals."
        ],
    }
