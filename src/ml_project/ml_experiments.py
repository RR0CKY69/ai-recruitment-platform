"""Verified ML experiment metadata (workspace-scoped, read-only display).

These are the measured results of the Candidate Ranking / Suitability /
Segmentation experiments run against genuine reviewed labels. They are stored
here as *tracked metadata* because the underlying binary model artifacts live
under the gitignored ``reports/experiments/`` directory and are therefore not
available to the deployed runtime.

This module intentionally contains only measured values recorded from actual
training runs — no fabricated metrics, no synthetic history. It never loads a
model, never trains, and never reads or writes the database.

The experiment results below belong to the Kinetic Hire workspace only.
Other workspaces receive an explicit "not available" response.
"""

from __future__ import annotations

from typing import Any

KINETIC_HIRE_SLUG = "kinetic-hire"

DATASET_FINGERPRINT = (
    "efbc335dd3d7e33a481f4dc624384249d72da059e7c5e77f714f597729b7f430"
)

_EXPERIMENT_ID = "kinetic_hire_submission_2026"

_SUITABILITY: dict[str, Any] = {
    "capability": "suitability",
    "name": "Suitability Prediction",
    "status": "trained",
    "lifecycle": "experimental",
    "deployed": False,
    "algorithm": "RandomForestClassifier",
    "model_version": "suitability-rf__0.1.2-submission-20261130_221914",
    "dataset": {
        "reviewed_pairs": 70,
        "job_groups": 18,
        "relevance_levels": 3,
        "fingerprint": DATASET_FINGERPRINT,
    },
    "metrics": {
        "macro_f1": 0.8246,
        "balanced_accuracy": 0.8303,
    },
    "notes": [
        "Experimental snapshot; saved to an isolated experimental registry, not the production serving registry.",
        "Not deployed. The production serving model is unchanged.",
    ],
}

_RANKING: dict[str, Any] = {
    "capability": "ranking",
    "name": "Candidate Ranking",
    "status": "trained",
    "lifecycle": "experimental",
    "deployed": False,
    "experiment_leader": "RandomForestClassifier",
    "leader_is_production_approved": False,
    "dataset": {
        "reviewed_pairs": 70,
        "job_groups": 18,
        "validation_folds": 5,
        "evaluation_coverage": 1.0,
        "fingerprint": DATASET_FINGERPRINT,
    },
    "algorithms": [
        {
            "name": "RandomForestClassifier",
            "ndcg_at_5": 0.9850,
            "precision_at_5": 0.3500,
            "recall_at_10": 1.0000,
            "macro_f1": 0.8246,
            "balanced_accuracy": 0.8303,
            "evaluation_coverage": 1.0,
        },
        {
            "name": "HistGradientBoostingClassifier",
            "ndcg_at_5": 0.9596,
            "precision_at_5": 0.3500,
            "recall_at_10": 1.0000,
            "macro_f1": 0.7018,
            "balanced_accuracy": 0.7059,
            "evaluation_coverage": 1.0,
        },
    ],
    "notes": [
        "Recall@10 = 1.0 is non-discriminative: every job has at most five candidates, so the top-10 ranking contains the entire candidate pool.",
        "Random Forest is the current experimental leader, not production-approved.",
    ],
}

_SEGMENTATION: dict[str, Any] = {
    "capability": "segmentation",
    "name": "Candidate Segmentation",
    "status": "fitted",
    "lifecycle": "experimental",
    "deployed": False,
    "algorithm": "KMeans",
    "model_version": None,
    "metrics": {
        "n_clusters": 2,
        "candidates_analyzed": 69,
        "silhouette_score": 0.4834,
        "cluster_distribution": [5, 64],
    },
    "notes": [
        "KMeans is fitted on demand; there is no persisted production segmentation model (demonstration result only).",
        "Clusters describe profile structure only and must not be used as hiring decisions.",
    ],
}

_KINETIC_HIRE_EXPERIMENTS = [_SUITABILITY, _RANKING, _SEGMENTATION]


def get_model_experiments(workspace_slug: str) -> dict[str, Any]:
    """Return verified experiment metadata for a workspace slug.

    Only the Kinetic Hire workspace has recorded experiment results. Every
    other workspace receives an explicit ``available: false`` payload so the
    dashboard never shows another workspace's experiments.
    """
    if workspace_slug == KINETIC_HIRE_SLUG:
        return {
            "available": True,
            "experiment_id": _EXPERIMENT_ID,
            "workspace_slug": workspace_slug,
            "artifact_availability": "metadata-only (binary artifacts remain local)",
            "experiments": _KINETIC_HIRE_EXPERIMENTS,
        }
    return {
        "available": False,
        "experiment_id": None,
        "workspace_slug": workspace_slug,
        "artifact_availability": "none",
        "experiments": [],
    }
