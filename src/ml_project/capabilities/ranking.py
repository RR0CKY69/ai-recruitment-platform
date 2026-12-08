"""Capability 2 — candidate ranking (experimental regression ranker + harness).

The registered experimental snapshot is a pointwise
``RandomForestRegressor``. It is deliberately separate from the unchanged
TF-IDF baseline and from suitability classification:

- defines the reusable ranking contract over per-pair relevance scores,
- reuses the existing ``evaluation`` metrics (NDCG@5, P@5, R@10),
- computes a measured, per-fold readiness assessment against the real
  training dataset,

The readiness calculation remains available for future retraining, but normal
inference uses the exact registered ``1.0.2-exp`` artifact.
"""

from __future__ import annotations

import io
from typing import Any

import joblib
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ml_project.capabilities.status import CapabilityUnavailable
from ml_project.artifact_storage import get_artifact_storage
from ml_project.capabilities.suitability import CLASS_LABELS
from ml_project.config import get_artifact_storage_settings
from ml_project.evaluation import evaluate_job_ranking
from ml_project.feature_extraction import build_training_dataset
from ml_project.model_registry import (
    ModelRegistry,
    ModelVersionID,
    RegistryError,
    default_registry_root,
)
from ml_project.models import JobCandidate
from ml_project.training_harness import dataset_fingerprint, make_folds

CAPABILITY_KEY = "ranking"

#: Documented, frozen readiness gate for a job-group-safe learned ranker.
MIN_JOBS_PER_FOLD = 3
MIN_GRADED_PAIRS_PER_JOB = 3
MIN_GRADED_LEVELS_PER_JOB = 2
MIN_TOTAL_JOB_GROUPS = MIN_JOBS_PER_FOLD * 5


def rank_pairs(scored_pairs: list[dict[str, Any]], k: int | None = None) -> list[dict[str, Any]]:
    """Order per-pair relevance scores into a deterministic ranking.

    ``scored_pairs`` items must contain ``candidate_id`` and
    ``expected_relevance`` (0..2 scale). Ties break on candidate ID so the
    ordering is reproducible.
    """
    ranked = sorted(
        scored_pairs,
        key=lambda item: (-float(item["expected_relevance"]), str(item["candidate_id"])),
    )
    return ranked[:k] if k is not None else ranked


def evaluate_ranked_job(
    ranked_candidate_ids: list[str], labels: dict[str, int]
) -> dict[str, Any]:
    """Score one ranked job with the shared NDCG@5 / P@5 / R@10 implementations."""
    import pandas as pd

    frame = pd.DataFrame(
        [
            {"candidate_id": candidate_id, "relevance_label": labels[candidate_id]}
            for candidate_id in labels
        ]
    )
    return evaluate_job_ranking(ranked_candidate_ids, frame)


RANKING_MODEL_NAME = "candidate-ranking"
RANKING_MODEL_VERSION = "1.0.2-exp"


def predict_trained_job_ranking(
        session: Session,
        job: Any,
        candidates: list[Any],
        *,
        registry_root: Any | None = None,
) -> dict[str, Any] | None:
        """Load and apply the latest workspace-registered ranking model.

        Returns ``None`` when no verified ranking snapshot exists.  This function
        never falls back to suitability heuristics; callers can retain heuristic
        ranking explicitly only as a separate fallback.
        """
        registry = ModelRegistry(
            registry_root if registry_root is not None else default_registry_root()
        )
        settings = get_artifact_storage_settings()
        records = [
            record
            for record in registry.list_models()
            if record.get("model_name") == RANKING_MODEL_NAME
            and record.get("version") == RANKING_MODEL_VERSION
            and record.get("lifecycle_status") != "rejected"
            and (record.get("extra") or {}).get("workspace_id") == str(job.workspace_id)
        ]
        if not records and settings.is_tigris:
            metadata = get_artifact_storage(settings, read_only=True).download_metadata(
                RANKING_MODEL_VERSION
            )
            if (
                metadata.get("model_name") == RANKING_MODEL_NAME
                and metadata.get("version") == RANKING_MODEL_VERSION
                and (metadata.get("extra") or {}).get("workspace_id") == str(job.workspace_id)
            ):
                records = [{
                    **metadata,
                    "model_name": RANKING_MODEL_NAME,
                    "version": RANKING_MODEL_VERSION,
                    "model_version_id": f"{RANKING_MODEL_NAME}__{RANKING_MODEL_VERSION}",
                    "dataset_fingerprint": metadata.get("dataset_fingerprint"),
                }]
        if not records:
            return None
        record = max(records, key=lambda item: str(item.get("registered_at_utc", "")))
        model_id = ModelVersionID(RANKING_MODEL_NAME, str(record["version"]))

        if settings.is_tigris:
            from ml_project.artifact_storage import get_artifact_storage
            storage = get_artifact_storage(settings, read_only=True)
            data = storage.download_model(str(record["version"]))
            estimator = joblib.load(io.BytesIO(data))
            metadata = storage.download_metadata(str(record["version"]))
            expected_sha = (metadata.get("artifact") or {}).get("sha256")
            if not expected_sha or not storage.verify_model_sha256(str(record["version"]), expected_sha):
                raise CapabilityUnavailable(CAPABILITY_KEY, "ranking artifact checksum mismatch")
        else:
            try:
                estimator, metadata = registry.load_registered_model(model_id)
            except RegistryError as error:
                raise CapabilityUnavailable(CAPABILITY_KEY, f"ranking model unavailable: {error}") from error

        dataset = build_training_dataset(session, workspace_id=job.workspace_id)
        candidate_ids = {str(candidate.id) for candidate in candidates}
        associations = session.scalars(
            select(JobCandidate).where(
                JobCandidate.workspace_id == job.workspace_id,
                JobCandidate.job_id == job.id,
                JobCandidate.removed_at.is_(None),
            )
        ).all()
        pair_to_candidate = {
            str(association.id): str(association.candidate_id)
            for association in associations
            if str(association.candidate_id) in candidate_ids
        }

        rows = []
        ids = []
        names = {}
        candidate_by_id = {str(candidate.id): candidate for candidate in candidates}
        for index, pair_id in enumerate(dataset.pair_id):
            pair = str(pair_id)
            if str(dataset.job_group.iloc[index]) != str(job.id):
                continue
            candidate_id = pair_to_candidate.get(pair)
            if candidate_id is None:
                continue
            rows.append(dataset.features.iloc[[index]])
            ids.append(candidate_id)
            names[candidate_id] = getattr(candidate_by_id[candidate_id], "full_name", None)
        if not rows:
            raise CapabilityUnavailable(CAPABILITY_KEY, "no job-specific ranking features available")

        import pandas as pd
        frame = pd.concat(rows, axis=0)
        # Continuous regression scores directly from RandomForestRegressor.
        # This is a pointwise regression ranking model: the regressor was
        # trained on continuous expected-relevance targets (reviewed labels
        # as floats), not on discrete class probabilities.
        if estimator.__class__.__name__ != "RandomForestRegressor":
            raise CapabilityUnavailable(
                CAPABILITY_KEY,
                f"registered ranking artifact is {estimator.__class__.__name__}, expected RandomForestRegressor",
            )
        scores = estimator.predict(frame)
        entries = [
            {
                "candidate_id": candidate_id,
                "candidate_name": names[candidate_id],
                "score": float(score),
            }
            for candidate_id, score in zip(ids, scores, strict=True)
        ]
        entries.sort(key=lambda item: (-item["score"], item["candidate_id"]))
        return {
            "model_type": "ranking",
            "model_kind": "trained",
            "model_version_id": record["model_version_id"],
            "model_version": str(record["version"]),
            "dataset_fingerprint": record["dataset_fingerprint"],
            "artifact_sha256": (metadata.get("artifact") or {}).get("sha256"),
            "metrics": record.get("metrics", {}),
            "entries": [
                {
                    "rank": index + 1,
                    "candidate_id": entry["candidate_id"],
                    "candidate_name": entry["candidate_name"],
                    "predicted_class": None,
                    "expected_relevance": entry["score"],
                    "explanation_components": {},
                    "rationale": [
                        "Ordered by a registered, workspace-trained ranking model.",
                        "Pointwise regression scores are decision support and require human review.",
                    ],
                    "tie_break_explanation": "Candidate ID ascending breaks equal scores.",
                }
                for index, entry in enumerate(entries)
            ],
        }


def ranking_readiness(session: Session, workspace_id: Any | None = None) -> dict[str, Any]:
    """Measure whether a job-group-safe learned ranker is trainable right now."""
    dataset = build_training_dataset(session, workspace_id=workspace_id)
    job_count = int(dataset.job_group.nunique())
    folds = make_folds(dataset) if job_count >= 2 else []
    per_job: dict[str, dict[str, Any]] = {}
    for group, label in zip(dataset.job_group, dataset.target, strict=True):
        entry = per_job.setdefault(str(group), {"pairs": 0, "levels": set()})
        entry["pairs"] += 1
        entry["levels"].add(int(label))

    fold_assessment = []
    for index, (_train_idx, valid_idx) in enumerate(folds):
        jobs = [str(group) for group in dataset.job_group.iloc[valid_idx].unique()]
        graded_jobs = [
            job for job in jobs if per_job[job]["pairs"] >= MIN_GRADED_PAIRS_PER_JOB
        ]
        multi_level_jobs = [
            job for job in jobs if len(per_job[job]["levels"]) >= MIN_GRADED_LEVELS_PER_JOB
        ]
        fold_assessment.append(
            {
                "fold": index,
                "validation_jobs": len(jobs),
                "jobs_with_enough_pairs": len(graded_jobs),
                "jobs_with_multiple_levels": len(multi_level_jobs),
                "meets_gate": len(jobs) >= MIN_JOBS_PER_FOLD
                and len(graded_jobs) >= MIN_JOBS_PER_FOLD
                and len(multi_level_jobs) >= MIN_JOBS_PER_FOLD,
            }
        )

    feasible = bool(fold_assessment) and all(fold["meets_gate"] for fold in fold_assessment)
    per_job_readiness: dict[str, dict[str, Any]] = {}
    for job, data in sorted(per_job.items()):
        missing_pairs = max(0, MIN_GRADED_PAIRS_PER_JOB - data["pairs"])
        missing_levels = max(0, MIN_GRADED_LEVELS_PER_JOB - len(data["levels"]))
        gaps: list[str] = []
        if missing_pairs:
            gaps.append(f"needs {missing_pairs} more fully labeled pair(s)")
        if missing_levels:
            gaps.append(f"needs {missing_levels} more relevance level(s)")
        per_job_readiness[job] = {
            "pairs": data["pairs"],
            "graded_levels": sorted(data["levels"]),
            "ready": not gaps,
            "gaps": gaps,
        }
    folds_passing = sum(bool(fold["meets_gate"]) for fold in fold_assessment)
    jobs_needed = max(0, MIN_TOTAL_JOB_GROUPS - job_count)
    additional_coverage_pairs = sum(
        max(
            0,
            MIN_GRADED_PAIRS_PER_JOB - data["pairs"],
            int(len(data["levels"]) < MIN_GRADED_LEVELS_PER_JOB),
        )
        for data in per_job.values()
    )
    additional_pairs = additional_coverage_pairs + jobs_needed * MIN_GRADED_PAIRS_PER_JOB
    return {
        "capability": CAPABILITY_KEY,
        "state": "not_trained" if not feasible else "trainable",
        "feasible_now": feasible,
        "gate": {
            "min_jobs_per_fold": MIN_JOBS_PER_FOLD,
            "min_graded_pairs_per_job": MIN_GRADED_PAIRS_PER_JOB,
            "min_graded_levels_per_job": MIN_GRADED_LEVELS_PER_JOB,
            "validation": "GroupKFold by job UUID (identical folds to Phase 2.2/2.3)",
        },
        "dataset": {
            "rows": len(dataset.target),
            "jobs": job_count,
            "fingerprint": dataset_fingerprint(dataset, workspace_id=workspace_id),
        },
        "additional_pairs_required": additional_pairs,
        "required_total_pairs": len(dataset.target) + additional_pairs,
        "jobs": per_job_readiness,
        "folds": fold_assessment,
        "folds_passing": folds_passing,
        "folds_required": len(fold_assessment),
        "jobs_needed": jobs_needed,
        "minimum_total_job_groups": MIN_TOTAL_JOB_GROUPS,
        "metrics_contract": ["ndcg_at_5", "precision_at_5", "recall_at_10"],
        "reason": (
            (
                "At least two job groups are required to build a GroupKFold validation split."
                if job_count < 2
                else (
                    f"{folds_passing}/{len(fold_assessment)} validation folds pass; "
                    f"{jobs_needed} additional job group(s) are needed for the "
                    f"{MIN_TOTAL_JOB_GROUPS}-job minimum, plus per-job label coverage gaps."
                )
            )
            if not feasible
            else "Dataset satisfies the job-group-safe ranking gate."
        ),
    }

def rank_by_expected_relevance(
    predictions: list[dict[str, Any]], k: int | None = None
) -> list[dict[str, Any]]:
    """Convert suitability predictions into a ranking (only if the model exists).

    This is a *heuristic ordering of experimental scores*, explicitly not a
    trained learning-to-rank model.
    """
    if not predictions:
        raise CapabilityUnavailable(CAPABILITY_KEY, "no predictions supplied for ranking")
    ranked = rank_pairs(predictions, k=k)
    return [
        {
            "rank": position + 1,
            "candidate_id": item["candidate_id"],
            "candidate_name": item.get("candidate_name"),
            "predicted_class": CLASS_LABELS.get(int(item.get("predicted_label", -1))),
            "expected_relevance": float(item["expected_relevance"]),
            "explanation_components": {
                key: item[key]
                for key in (
                    "tfidf_similarity",
                    "skill_coverage_percent",
                    "matched_skills_count",
                    "missing_skills_count",
                    "experience_gap",
                    "experience_unknown",
                    "experience_meets_minimum",
                    "location_compatibility_code",
                    "title_similarity",
                    "summary_job_overlap",
                )
                if key in item
            },
            "rationale": [
                "Ordered by expected relevance from the experimental suitability model.",
                (
                    f"TF-IDF similarity: {float(item['tfidf_similarity']):.3f}."
                    if "tfidf_similarity" in item
                    else "TF-IDF similarity is unavailable."
                ),
                (
                    f"Skill coverage: {float(item['skill_coverage_percent']):.1f}%."
                    if "skill_coverage_percent" in item
                    else "Skill coverage is unavailable."
                ),
                (
                    "Experience: unknown."
                    if item.get("experience_unknown")
                    else f"Experience gap: {float(item.get('experience_gap', 0)):g} years."
                ),
            ],
            "tie_break_explanation": (
                "Ties in expected relevance are broken by ascending candidate ID "
                "for deterministic ordering."
            ),
        }
        for position, item in enumerate(ranked)
    ]
