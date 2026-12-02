"""Capability 2 — candidate ranking (learning-to-rank readiness + harness).

Ranking is *not trained* today: with 8 job groups and 3-12 graded pairs per
job, no validation fold holds enough fully labeled, multi-level jobs to
produce a stable NDCG@5. Rather than fabricate a ranker, this module:

- defines the reusable ranking contract over per-pair relevance scores,
- reuses the existing ``evaluation`` metrics (NDCG@5, P@5, R@10),
- computes a measured, per-fold readiness assessment against the real
  training dataset,

so a learned ranker can be plugged in once the data gate is met.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from ml_project.capabilities.status import CapabilityUnavailable
from ml_project.capabilities.suitability import CLASS_LABELS
from ml_project.evaluation import evaluate_job_ranking
from ml_project.feature_extraction import build_training_dataset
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
        [{"candidate_id": cid, "relevance_label": labels[cid]} for cid in labels]
    )
    return evaluate_job_ranking(ranked_candidate_ids, frame)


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
