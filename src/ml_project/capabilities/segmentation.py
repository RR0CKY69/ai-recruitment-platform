"""Capability 3 — candidate segmentation (K-Means over non-sensitive structure).

Segments describe profile *shape* only: experience level, skill breadth,
skill depth, and profile completeness. Names, emails, locations, education,
and every identifier are excluded, so a segment can never be read as a
protected-attribute proxy. Cluster membership is explicitly not a hiring
signal and is never converted into a suitability label.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from ml_project.capabilities.status import CapabilityUnavailable
from ml_project.models import Candidate

CAPABILITY_KEY = "segmentation"
MIN_CANDIDATES = 12
MIN_ROWS_PER_CLUSTER = 2
MAX_CLUSTERS = 6
RANDOM_STATE = 42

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
    scaled = StandardScaler().fit_transform(matrix)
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
