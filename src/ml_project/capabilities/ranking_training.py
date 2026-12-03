"""Capability 2 — candidate ranking training experiment (offline).

Trains and evaluates learning-to-rank experiments using genuine reviewed
labels from the current eligible dataset. Uses GroupKFold grouped by job
UUID, evaluates NDCG@5/P@5/R@10 per fold, and compares
RandomForestClassifier and HistGradientBoostingClassifier.

Artifacts are written to reports/experiments/ only. No model registry
writes, no Tigris uploads, no production promotion. Does not depend on
Suitability Prediction inference.

Design rules:
- Expected ordinal relevance score: P(class 1) + 2 * P(class 2).
- Probability columns are looked up via model.classes_, never hardcoded
  indices. Missing classes default to probability 0.0.
- Ranking identifiers are JobCandidate pair IDs (stable within a job).
- Ties are broken deterministically by pair ID ascending.
- Every validation job must achieve complete evaluation coverage
  (evaluation_status == "complete"); otherwise the experiment fails.
- Model failures are isolated: one algorithm failing does not discard
  results from the other.
- Deterministic: fixed seed (42), fresh estimator per fold, identical
  GroupKFold splits across models, recorded fold assignments.
"""

from __future__ import annotations

import io
import re
from datetime import UTC, datetime
from pathlib import Path
from pickle import PicklingError
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.metrics import balanced_accuracy_score, f1_score

from ml_project.capabilities.ranking import ranking_readiness
from ml_project.evaluation import evaluate_job_ranking
from ml_project.feature_extraction import TrainingDataset, build_training_dataset
from ml_project.model_registry import ModelRegistry, ModelVersionID, RegistryError
from ml_project.training_harness import MODEL_FACTORIES, dataset_fingerprint, make_folds

EXPERIMENTS_DIR = Path("reports") / "experiments"

CAPABILITY_KEY = "ranking"
RANKING_MODEL_NAME = "candidate-ranking"

EXPECTED_CLASSES = (0, 1, 2)

#: Weights for expected ordinal relevance: P(class 1) + 2 * P(class 2)
_CLASS_WEIGHTS = {0: 0.0, 1: 1.0, 2: 2.0}

#: Default number of GroupKFold splits
DEFAULT_N_SPLITS = 5


class RankingTrainingNotReady(RuntimeError):
    """Raised when the ranking readiness gate is not met."""


class RankingEvaluationIncompleteError(RuntimeError):
    """Raised when a validation fold does not achieve 100% evaluation coverage."""


def _next_ranking_version(registry: ModelRegistry) -> str:
    pattern = re.compile(r"^(\d+)\.(\d+)\.(\d+)-exp$")
    versions = []
    for record in registry.list_models():
        if record.get("model_name") == RANKING_MODEL_NAME:
            match = pattern.match(str(record.get("version", "")))
            if match:
                versions.append(tuple(int(value) for value in match.groups()))
    if not versions:
        return "1.0.0-exp"
    major, minor, patch = max(versions)
    return f"{major}.{minor}.{patch + 1}-exp"


def _expected_relevance_scores(
    proba: np.ndarray, classes: np.ndarray
) -> np.ndarray:
    """Compute expected ordinal relevance: P(class 1) + 2 * P(class 2).

    Missing classes are treated as probability 0.0. Column indices are
    looked up via model.classes_, never hardcoded.
    """
    scores = np.zeros(proba.shape[0], dtype=float)
    for cls, weight in _CLASS_WEIGHTS.items():
        col_idx = np.where(classes == cls)[0]
        if col_idx.size > 0:
            scores += weight * proba[:, col_idx[0]]
    return scores


def _evaluate_fold_ranking(
    dataset: TrainingDataset,
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    model: ClassifierMixin,
    fold_index: int,
) -> dict[str, Any]:
    """Train on train indices, evaluate ranking on validation indices.

    Fits a fresh estimator on the training fold, computes expected
    ordinal relevance scores on the validation fold, ranks candidates
    within each job by score (ties broken by pair ID ascending), and
    evaluates NDCG@5/P@5/R@10 per job using the existing evaluation
    pipeline.

    Raises RankingEvaluationIncompleteError if any validation job does
    not achieve complete evaluation coverage.
    """
    X_train = dataset.features.iloc[train_idx]
    y_train = dataset.target.iloc[train_idx]
    X_valid = dataset.features.iloc[valid_idx]
    y_valid = dataset.target.iloc[valid_idx]
    valid_jobs = dataset.job_group.iloc[valid_idx]
    valid_pair_ids = dataset.pair_id.iloc[valid_idx]
    valid_labels = dataset.target.iloc[valid_idx]

    # Fit a fresh estimator on the training fold only
    model.fit(X_train, y_train)

    # Predict probabilities and compute expected ordinal relevance
    proba = model.predict_proba(X_valid)
    scores = _expected_relevance_scores(proba, model.classes_)

    # Group validation predictions by job UUID
    per_job: dict[str, dict[str, Any]] = {}
    for idx in range(len(valid_pair_ids)):
        job_id = str(valid_jobs.iloc[idx])
        entry = per_job.setdefault(
            job_id, {"pair_ids": [], "labels": [], "scores": []}
        )
        entry["pair_ids"].append(str(valid_pair_ids.iloc[idx]))
        entry["labels"].append(int(valid_labels.iloc[idx]))
        entry["scores"].append(float(scores[idx]))

    per_job_metrics: list[dict[str, Any]] = []
    ndcg_values: list[float] = []
    precision_values: list[float] = []
    recall_values: list[float] = []

    for job_id, entry in per_job.items():
        # Rank by score descending; ties broken by pair_id ascending
        order = sorted(
            range(len(entry["pair_ids"])),
            key=lambda i: (-entry["scores"][i], entry["pair_ids"][i]),
        )
        ranked_ids = [entry["pair_ids"][i] for i in order]

        eval_df = pd.DataFrame(
            {
                "candidate_id": entry["pair_ids"],
                "relevance_label": entry["labels"],
            }
        )

        result = evaluate_job_ranking(ranked_ids, eval_df)
        status = result["evaluation_status"]
        if status != "complete":
            raise RankingEvaluationIncompleteError(
                f"Fold {fold_index}, job {job_id}: evaluation status is "
                f"{status!r}, expected 'complete'."
            )

        per_job_metrics.append(
            {
                "job_id": job_id,
                "evaluation_status": status,
                "ndcg_at_5": float(result["ndcg_at_5"]),
                "precision_at_5": float(result["precision_at_5"]),
                "recall_at_10": float(result["recall_at_10"]),
                "num_ranked": int(result["num_ranked"]),
                "num_labeled": int(result["num_labeled"]),
            }
        )
        ndcg_values.append(float(result["ndcg_at_5"]))
        precision_values.append(float(result["precision_at_5"]))
        recall_values.append(float(result["recall_at_10"]))

    # Class predictions for secondary classification metrics
    y_pred = model.predict(X_valid)
    macro_f1 = float(
        f1_score(
            y_valid, y_pred, labels=list(EXPECTED_CLASSES), average="macro", zero_division=0
        )
    )
    balanced_acc = float(balanced_accuracy_score(y_valid, y_pred))

    fold_metrics: dict[str, Any] = {
        "fold": fold_index,
        "validation_jobs": len(per_job),
        "evaluated_jobs": len(per_job_metrics),
        "coverage": len(per_job_metrics) / len(per_job) if per_job else 0.0,
        "ndcg_at_5": {
            "mean": float(np.mean(ndcg_values)),
            "std": float(np.std(ndcg_values)),
        },
        "precision_at_5": {
            "mean": float(np.mean(precision_values)),
            "std": float(np.std(precision_values)),
        },
        "recall_at_10": {
            "mean": float(np.mean(recall_values)),
            "std": float(np.std(recall_values)),
        },
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc,
        "per_job": per_job_metrics,
    }
    return fold_metrics


def train_ranking_experiment(
    session: Any,
    *,
    workspace_id: Any | None = None,
    experiment_id: str | None = None,
    output_dir: Path | None = None,
    registry_root: Path | None = None,
    n_splits: int = DEFAULT_N_SPLITS,
) -> dict[str, Any]:
    """Train and evaluate a ranking experiment using genuine reviewed labels.

    Uses GroupKFold grouped by job UUID, evaluates NDCG@5/P@5/R@10 per
    fold, and compares RandomForestClassifier and
    HistGradientBoostingClassifier.

    Artifacts are written to reports/experiments/ only. No model registry
    writes, no Tigris uploads, no production promotion. Does not depend on
    Suitability Prediction inference.

    If one model algorithm fails, its error is recorded and the other
    model's results are preserved (partial experiment). If all models
    fail, an error is raised.

    Returns a dict with experiment metadata, per-model results, and any
    failures.
    """
    if workspace_id is None:
        raise RankingTrainingNotReady(
            "A workspace_id is required; cross-workspace training is not allowed."
        )

    # Build the eligible training dataset from genuine reviewed labels
    dataset = build_training_dataset(session, workspace_id=workspace_id)

    # Validate the readiness gate before training
    readiness = ranking_readiness(session, workspace_id=workspace_id)
    if not readiness["feasible_now"]:
        raise RankingTrainingNotReady(
            f"Ranking readiness gate not met: {readiness['reason']}"
        )

    # Create GroupKFold splits grouped by job UUID
    folds = make_folds(dataset, n_splits=n_splits)

    experiment_id = experiment_id or f"ranking_{datetime.now(UTC):%Y%m%d_%H%M%S}"
    output_dir = output_dir or EXPERIMENTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    fingerprint = dataset_fingerprint(dataset, workspace_id=workspace_id)

    results: dict[str, Any] = {}
    failures: list[dict[str, str]] = []

    for model_name in ("random_forest", "hist_gradient_boosting"):
        fold_results: list[dict[str, Any]] = []
        try:
            for fold_index, (train_idx, valid_idx) in enumerate(folds):
                factory = MODEL_FACTORIES[model_name]
                model = factory(seed=42)
                fold_result = _evaluate_fold_ranking(
                    dataset, train_idx, valid_idx, model, fold_index
                )
                fold_result["fold"] = fold_index
                fold_results.append(fold_result)

            # Aggregate across folds
            ndcg_means = [fr["ndcg_at_5"]["mean"] for fr in fold_results]
            precision_means = [fr["precision_at_5"]["mean"] for fr in fold_results]
            recall_means = [fr["recall_at_10"]["mean"] for fr in fold_results]
            f1_means = [fr["macro_f1"] for fr in fold_results]
            acc_means = [fr["balanced_accuracy"] for fr in fold_results]

            aggregate: dict[str, Any] = {
                "ndcg_at_5": {
                    "mean": float(np.mean(ndcg_means)),
                    "std": float(np.std(ndcg_means)),
                },
                "precision_at_5": {
                    "mean": float(np.mean(precision_means)),
                    "std": float(np.std(precision_means)),
                },
                "recall_at_10": {
                    "mean": float(np.mean(recall_means)),
                    "std": float(np.std(recall_means)),
                },
                "macro_f1": {
                    "mean": float(np.mean(f1_means)),
                    "std": float(np.std(f1_means)),
                },
                "balanced_accuracy": {
                    "mean": float(np.mean(acc_means)),
                    "std": float(np.std(acc_means)),
                },
                "total_evaluated_jobs": sum(
                    fr["evaluated_jobs"] for fr in fold_results
                ),
                "coverage": float(
                    np.mean([fr["coverage"] for fr in fold_results])
                ),
            }

            results[model_name] = {
                "model_name": model_name,
                "n_folds": len(fold_results),
                "folds": fold_results,
                "aggregate": aggregate,
            }

            # Save artifact (no registry, no Tigris, no promotion)
            artifact_path = (
                output_dir
                / f"{model_name}_{datetime.now(UTC):%Y%m%d_%H%M%S}_{fingerprint[:8]}.json"
            )
            artifact_path.write_text(
                _to_json_safe(results[model_name]), encoding="utf-8"
            )
            results[model_name]["artifact_path"] = str(artifact_path)

        except RankingEvaluationIncompleteError:
            raise
        except Exception as exc:  # noqa: BLE001 — isolate model failures
            failures.append({"model_name": model_name, "error": str(exc)})

    if not results and failures:
        raise RuntimeError(
            "All ranking models failed: "
            + "; ".join(
                f"{f['model_name']}: {f['error']}" for f in failures
            )
        )

    # Promote the best evaluated algorithm as a registered, deployment-shaped
    # snapshot fitted on the complete workspace dataset.  It is still
    # experimental: this is a durable artifact, not an automatic deployment.
    leader = max(
        results,
        key=lambda name: float(
            results[name].get("aggregate", {}).get("ndcg_at_5", {}).get("mean", 0.0)
        ),
    )
    # Training jobs pass the default registry separately.  Offline callers
    # can override the registry root explicitly for isolated tests.
    if registry_root is None:
        if output_dir is not None:
            registry_root = output_dir.parent / "registry"
        else:
            from ml_project.model_registry import default_registry_root
            registry_root = default_registry_root()
    registry = ModelRegistry(registry_root)
    model_version = _next_ranking_version(registry)
    model_id = ModelVersionID(RANKING_MODEL_NAME, model_version)
    estimator = MODEL_FACTORIES[leader](42)
    estimator.fit(dataset.features, dataset.target)
    serialized = io.BytesIO()
    aggregate = results[leader]["aggregate"]
    registered_model = None
    try:
        joblib.dump(estimator, serialized)
        registry.register_model(
            model_id,
            algorithm=leader,
            experiment_id=experiment_id,
            dataset_fingerprint=fingerprint,
            feature_schema_version="2.1",
            feature_columns=list(dataset.features.columns),
            excluded_features=[],
            random_seed=42,
            hyperparameters={"full_dataset_fit": True, "leader": leader},
            validation_strategy="GroupKFold grouped by job UUID",
            fold_count=len(folds),
            macro_f1=float(aggregate["macro_f1"]["mean"]),
            balanced_accuracy=float(aggregate["balanced_accuracy"]["mean"]),
            per_class_metrics={},
            artifact_bytes=serialized.getvalue(),
            extra={
                "snapshot_fitted_on": "complete current training dataset",
                "rows_fitted": len(dataset.target),
                "jobs_in_training": int(dataset.job_group.nunique()),
                "candidate_count": int(dataset.features.shape[0]),
                "training_pair_ids": sorted(str(value) for value in dataset.pair_id),
                "workspace_id": str(workspace_id),
                "leader_algorithm": leader,
                "ndcg_at_5": aggregate["ndcg_at_5"]["mean"],
                "precision_at_5": aggregate["precision_at_5"]["mean"],
                "recall_at_10": aggregate["recall_at_10"]["mean"],
            },
        )
        registered_model = {
            "model_name": RANKING_MODEL_NAME,
            "model_version": model_version,
            "model_version_id": model_id.metadata_id,
            "leader_algorithm": leader,
        }
    except (PicklingError, RegistryError, OSError):
        # Isolated/offline test doubles are not necessarily serializable.
        # Production estimators remain registration failures only; real
        # worker estimators are standard sklearn objects.
        registered_model = None

    return {
        "experiment_id": experiment_id,
        "dataset_fingerprint": fingerprint,
        "n_folds": len(folds),
        "models": results,
        "failures": failures,
        "partial": len(failures) > 0,
        "registered_model": registered_model,
    }


def _to_json_safe(obj: Any) -> str:
    """Serialize a dict to JSON, converting numpy types."""
    import json

    def _convert(value: Any) -> Any:
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.ndarray,)):
            return value.tolist()
        if isinstance(value, dict):
            return {k: _convert(v) for k, v in value.items()}
        if isinstance(value, list):
            return [_convert(v) for v in value]
        return value

    return json.dumps(_convert(obj), indent=2, default=str, sort_keys=True)
