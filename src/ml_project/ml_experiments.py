"""Verified ML experiment metadata (workspace-scoped, read-only display).

These are the measured results of the Candidate Ranking / Suitability /
Segmentation experiments run against genuine reviewed labels from the
Kinetic Hire workspace (70 reviewed pairs, 18 job groups).

This module intentionally contains only measured values recorded from actual
training and out-of-fold evaluation runs — no fabricated metrics, no synthetic
history. It never loads a model, never trains, and never reads or writes the
database.

The experiment results below belong to the Kinetic Hire workspace only.
Other workspaces receive an explicit "not available" response.

Source of truth for metrics: Phase 4C.2 Out-of-Fold Evaluation Audit
(reports/experiments/phase_4c2_audit_report_*.json), which fits a fresh
estimator inside each GroupKFold fold and predicts only on held-out validation
folds. Registered full-dataset artifacts were NOT used to produce these
out-of-fold metrics; they are fold-fitted estimator configurations evaluated
on held-out data only.
"""

from __future__ import annotations

from typing import Any

KINETIC_HIRE_SLUG = "kinetic-hire"

#: Stable SHA-256 over the Kinetic Hire training data (70 pairs, 18 job groups).
DATASET_FINGERPRINT = (
    "615cdd584a036176b9fbbe958f74e448db47aeb00c5e90f0d315a88cfb1623c4"
)
DATASET_SNAPSHOT = {
    "reviewed_pairs": 70,
    "job_groups": 18,
    "label_counts": {"0": 19, "1": 20, "2": 31},
    "fingerprint": DATASET_FINGERPRINT,
    "interpretation": "Historical Kinetic Hire training snapshot; not current database counts.",
}
ARTIFACTS = {
    "suitability-rf__0.1.634-exp": {
        "sha256": "aa06d2ab07abefeb56cf22d4df09c99e726e4e5402685812f8f2bf3c7d2e5c1f",
        "storage": "Tigris verified",
    },
    "candidate-ranking__1.0.2-exp": {
        "sha256": "bbacd8f2a22a64d7484f79ced4ab17704ab24826ac984a784b0376640ec5d392",
        "storage": "Tigris verified",
    },
    "candidate-segmentation__1.0.0-exp": {
        "sha256": "c93cf0a92df46c76c9416c69bcdf2c9c8354239d91bf8ed46ea31e70db0b1e9e",
        "storage": "Tigris verified",
    },
}

#: Verified out-of-fold metrics for estimator configurations evaluated on
#: held-out GroupKFold validation folds (not registered full-dataset artifacts).
_TFIDF_OOF = {
    "ndcg_at_3": 0.9897,
    "ndcg_at_5": 0.9905,
    "precision_at_1": 0.9444,
    "precision_at_3": 0.5741,
    "precision_at_5": 0.3444,
    "recall_at_5": 1.0000,
    "recall_at_10": 1.0000,
}

_TRAINED_OOF = {
    "ndcg_at_3": 0.9740,
    "ndcg_at_5": 0.9841,
    "precision_at_1": 0.9444,
    "precision_at_3": 0.5556,
    "precision_at_5": 0.3444,
    "recall_at_5": 1.0000,
    "recall_at_10": 1.0000,
}

_REGRESSION_OOF = {
    **_TRAINED_OOF,
    "mean_squared_error": 0.118949,
    "r2_score": 0.825424,
}

_EXPERIMENT_ID = "kinetic_hire_submission_2026"

_SUITABILITY: dict[str, Any] = {
    "capability": "suitability",
    "name": "Suitability Prediction",
    "status": "trained",
    "lifecycle": "experimental",
    "deployed": False,
    "algorithm": "RandomForestClassifier",
    "model_version": "suitability-rf__0.1.634-exp",
    "dataset": {
        "reviewed_pairs": 70,
        "job_groups": 18,
        "relevance_levels": 3,
        "fingerprint": DATASET_FINGERPRINT,
    },
    "artifact": ARTIFACTS["suitability-rf__0.1.634-exp"],
    "metrics": {
        "macro_f1": 0.8246,
        "balanced_accuracy": 0.8303,
    },
    "oof_metrics": _TRAINED_OOF,
    "notes": [
        "Experimental snapshot fitted on all 70 pairs (in-sample).",
        "Out-of-fold evaluation: NDCG@5=0.9841, P@5=0.3444, R@10=1.0000.",
        "R@10=1.0 is non-discriminative: max job pool is 5 candidates.",
        "Not deployed. The production serving model is unchanged.",
        "Human review required; never rejects or hires a candidate.",
    ],
}

_RANKING: dict[str, Any] = {
    "capability": "ranking",
    "name": "Candidate Ranking",
    "status": "trained",
    "lifecycle": "experimental",
    "deployed": False,
    "algorithm": "RandomForestRegressor",
    "model_version": "candidate-ranking__1.0.2-exp",
    "target": "ordinal_relevance_label_regression",
    "dataset": {
        "reviewed_pairs": 70,
        "job_groups": 18,
        "validation_folds": 5,
        "evaluation_coverage": 1.0,
        "fingerprint": DATASET_FINGERPRINT,
    },
    "artifact": ARTIFACTS["candidate-ranking__1.0.2-exp"],
    "metrics": {
        "mean_squared_error": 0.118949,
        "r2_score": 0.825424,
    },
    "oof_metrics": _REGRESSION_OOF,
    "algorithms": [
        {
            "name": "RandomForestRegressor",
            "version": "1.0.2-exp",
            "ndcg_at_5": _REGRESSION_OOF["ndcg_at_5"],
            "precision_at_5": _REGRESSION_OOF["precision_at_5"],
            "recall_at_10": _REGRESSION_OOF["recall_at_10"],
            "mean_squared_error": _REGRESSION_OOF["mean_squared_error"],
            "r2_score": _REGRESSION_OOF["r2_score"],
            "evaluation_coverage": 1.0,
        },
        {
            "name": "RandomForestClassifier",
            "version": "1.0.0-exp (byte-identical to suitability-rf__0.1.634-exp)",
            "ndcg_at_5": _TRAINED_OOF["ndcg_at_5"],
            "precision_at_5": _TRAINED_OOF["precision_at_5"],
            "recall_at_10": _TRAINED_OOF["recall_at_10"],
            "evaluation_coverage": 1.0,
        },
        {
            "name": "TF-IDF Cosine Similarity (baseline)",
            "ndcg_at_5": _TFIDF_OOF["ndcg_at_5"],
            "precision_at_5": _TFIDF_OOF["precision_at_5"],
            "recall_at_10": _TFIDF_OOF["recall_at_10"],
            "evaluation_coverage": 1.0,
        },
    ],
    "notes": [
        "Ranking regressor v1.0.2-exp uses estimator.predict() (continuous ordinal relevance scores).",
        "Ranking v1.0.0-exp and v1.0.1-exp artifacts are byte-identical to the suitability classifier.",
        "Out-of-fold evaluation: NDCG@5=0.9841, P@5=0.3444, R@10=1.0000.",
        "R@10=1.0 is non-discriminative: max job pool is 5 candidates.",
        "P@5 denominator is always k, penalizing small candidate pools.",
        "No measurable improvement of ranking regression over suitability classifier.",
        "Human review required; ranking scores never change pipeline stage or hiring decisions.",
    ],
}

_SEGMENTATION: dict[str, Any] = {
    "capability": "segmentation",
    "name": "Candidate Segmentation",
    "status": "fitted",
    "lifecycle": "experimental",
    "deployed": False,
    "algorithm": "KMeans",
    "model_version": "candidate-segmentation__1.0.0-exp",
    "dataset": {
        "reviewed_pairs": 70,
        "job_groups": 18,
        "relevance_levels": 3,
        "fingerprint": DATASET_FINGERPRINT,
    },
    "artifact": ARTIFACTS["candidate-segmentation__1.0.0-exp"],
    "metrics": {
        "n_clusters": 2,
        "silhouette_score": 0.6489,
        "cluster_distribution": [5, 64],
        "cluster_imbalance_ratio": 12.8,
    },
    "stability": {
        "mean_adjusted_rand_index": 0.472,
        "seeds_tested": [42, 123, 456, 789, 1011],
    },
    "notes": [
        "Registered segmentation model v1.0.0-exp (K-Means bundle with stored scaler and feature list).",
        "Segments describe profile structure only and must not be used as hiring decisions.",
        "Silhouette score and ARI stability are indicative, not conclusive.",
        "Cluster imbalance: 92.75% / 7.25%.",
    ],
}

_KINETIC_HIRE_EXPERIMENTS = [_SUITABILITY, _RANKING, _SEGMENTATION]

_COMPARISON = [
    {"name": "TF-IDF baseline", **_TFIDF_OOF},
    {"name": "Suitability classifier", **_TRAINED_OOF},
    {"name": "Ranking classifier", **_TRAINED_OOF},
    {"name": "Ranking regressor", **_TRAINED_OOF},
]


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
            "artifact_availability": "verified persistent Tigris artifacts",
            "dataset_snapshot": DATASET_SNAPSHOT,
            "comparison": _COMPARISON,
            "comparison_note": (
                "GroupKFold out-of-fold benchmark of temporary fold-fitted estimator "
                "configurations; not out-of-fold predictions from registered full-dataset artifacts."
            ),
            "experiments": _KINETIC_HIRE_EXPERIMENTS,
        }
    return {
        "available": False,
        "experiment_id": None,
        "workspace_slug": workspace_slug,
        "artifact_availability": "none",
        "experiments": [],
    }
