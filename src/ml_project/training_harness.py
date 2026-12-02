"""Phase 2.2 — group-aware supervised training harness.

Three-class candidate-suitability training with job-level GroupKFold
validation. Consumes the Phase 2.1 ``TrainingDataset`` directly; the
canonical CSV is never a training source.

Design rules:
- ``job_group`` (job UUID) is used ONLY for fold assignment — never a
  feature. ``pair_id`` and provenance are audit columns only.
- No job may appear in both train and validation within a fold; verified
  explicitly at every fold.
- Preprocessing is fitted inside each training fold only.
- No silent fallback to random pair-level splitting: insufficient groups or
  missing-class folds are reported, never hidden.
- Artifacts are written to ``reports/experiments/`` (experimental store),
  never to the production model path.
- No database writes: the harness reads via ``feature_extraction`` only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold

from ml_project.feature_extraction import FEATURE_COLUMNS, TrainingDataset

CLASSES = [0, 1, 2]
CLASS_NAMES = {0: "not_relevant", 1: "partially_relevant", 2: "fully_relevant"}
EXPERIMENTS_DIR = Path("reports") / "experiments"

# Phase 2.3 — feature groups defined from the actual frozen feature schema.
FEATURE_GROUPS: dict[str, list[str]] = {
    "tfidf": ["tfidf_similarity"],
    "skill": [
        "skill_coverage_percent",
        "matched_skills_count",
        "missing_skills_count",
        "required_skills_count",
        "candidate_skills_count",
    ],
    "experience": [
        "experience_gap",
        "experience_meets_minimum",
        "experience_unknown",
    ],
    "location": ["location_compatibility_code"],
    "text_similarity": ["title_similarity", "summary_job_overlap"],
}


def validate_feature_subset(subset: list[str]) -> list[str]:
    """Validate an ablation feature subset against the frozen schema.

    Raises on unknown columns or an empty subset; returns the subset in
    FEATURE_COLUMNS order for deterministic frame construction.
    """
    if not subset:
        raise ValueError("Feature subset is empty; an ablation needs at least one feature.")
    unknown = sorted(set(subset) - set(FEATURE_COLUMNS))
    if unknown:
        raise ValueError(
            f"Unknown feature column(s): {unknown}. Valid columns: {list(FEATURE_COLUMNS)}"
        )
    # Preserve canonical order; duplicates are an error, not a silent dedupe.
    ordered = [c for c in FEATURE_COLUMNS if c in set(subset)]
    if len(ordered) != len(subset):
        raise ValueError("Feature subset contains duplicate columns.")
    return ordered


def apply_feature_subset(dataset: TrainingDataset, subset: list[str]) -> TrainingDataset:
    """Return a new TrainingDataset restricted to the validated subset.

    Identity/target/provenance columns are untouched; only ``features``
    columns are dropped. The subset is validated first (fails clearly on
    empty/unknown/duplicate columns).
    """
    ordered = validate_feature_subset(subset)
    return TrainingDataset(
        features=dataset.features[ordered].copy(),
        target=dataset.target,
        job_group=dataset.job_group,
        pair_id=dataset.pair_id,
        label_source=dataset.label_source,
        reconciliation_status=dataset.reconciliation_status,
        subset=True,
    )

MODEL_FACTORIES: dict[str, Any] = {
    "random_forest": lambda seed: RandomForestClassifier(
        n_estimators=200, random_state=seed, n_jobs=1
    ),
    "hist_gradient_boosting": lambda seed: HistGradientBoostingClassifier(
        random_state=seed
    ),
}

DEFAULT_SEED = 42


def dataset_fingerprint(
    dataset: TrainingDataset, *, workspace_id: Any | None = None
) -> str:
    """Stable SHA-256 over the training data, optionally scoped to a workspace."""
    payload: dict[str, Any] = {
        "feature_columns": list(dataset.features.columns),
        "pair_ids": list(dataset.pair_id),
        "targets": [int(t) for t in dataset.target],
        "job_groups": list(dataset.job_group),
        "features": dataset.features.round(10).to_dict(orient="records"),
    }
    if workspace_id is not None:
        payload["workspace_id"] = str(workspace_id)
    serialized = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def make_folds(dataset: TrainingDataset, n_splits: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Job-group-aware folds; never falls back to pair-level splitting.

    Raises when the group count cannot support the requested number of folds.
    Every fold's job isolation is verified before returning.
    """
    n_groups = int(dataset.job_group.nunique())
    if n_splits is None:
        n_splits = min(5, n_groups)
    if n_splits < 2:
        raise ValueError(
            f"GroupKFold requires at least 2 folds; only {n_groups} job group(s) available."
        )
    if n_splits > n_groups:
        raise ValueError(
            f"Requested {n_splits} folds exceeds the {n_groups} available job groups; "
            "reduce n_splits or collect more jobs."
        )

    splitter = GroupKFold(n_splits=n_splits)
    folds = list(
        splitter.split(dataset.features, dataset.target, groups=dataset.job_group)
    )
    group_values = np.asarray(dataset.job_group)
    for fold_index, (train_idx, valid_idx) in enumerate(folds):
        train_jobs = set(group_values[train_idx])
        valid_jobs = set(group_values[valid_idx])
        overlap = train_jobs & valid_jobs
        if overlap:
            raise RuntimeError(
                f"Fold {fold_index} leaks job groups across train/validation: {sorted(overlap)}."
            )
    return folds


def _fold_class_support(y_valid: pd.Series) -> dict[int, int]:
    counts = y_valid.value_counts().to_dict()
    return {cls: int(counts.get(cls, 0)) for cls in CLASSES}


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, zero_division=0
    )
    precision = np.asarray(precision, dtype=float)
    recall = np.asarray(recall, dtype=float)
    f1 = np.asarray(f1, dtype=float)
    support = np.asarray(support, dtype=float)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "per_class": {
            str(cls): {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, cls in enumerate(CLASSES)
        },
        "confusion_matrix": {
            "labels": CLASSES,
            "matrix": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist(),
        },
    }


def _aggregate_fold_metrics(fold_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    def mean_std(key: str) -> dict[str, float]:
        values = np.asarray([float(fm[key]) for fm in fold_metrics], dtype=float)
        return {"mean": float(values.mean()), "std": float(values.std())}

    aggregate: dict[str, Any] = {
        "macro_f1": mean_std("macro_f1"),
        "balanced_accuracy": mean_std("balanced_accuracy"),
        "folds": len(fold_metrics),
    }
    per_class: dict[str, dict[str, dict[str, float]]] = {}
    for cls in CLASSES:
        per_class[str(cls)] = {
            "precision": mean_std(f"precision_{cls}"),
            "recall": mean_std(f"recall_{cls}"),
            "f1": mean_std(f"f1_{cls}"),
        }
    aggregate["per_class"] = per_class
    return aggregate


@dataclass
class ExperimentResult:
    """Full artifact for one experiment: config, folds, metrics, provenance."""

    config: dict[str, Any]
    dataset_fingerprint: str
    dataset_summary: dict[str, Any]
    fold_assignments: list[dict[str, Any]]
    fold_metrics: list[dict[str, Any]]
    aggregate: dict[str, Any]
    aggregate_confusion_matrix: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    trained_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    feature_schema_version: str = "2.1"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str, sort_keys=True)


def run_experiment(
    dataset: TrainingDataset,
    *,
    model_names: tuple[str, ...] = ("random_forest", "hist_gradient_boosting"),
    seed: int = DEFAULT_SEED,
    n_splits: int | None = None,
    output_dir: Path | None = None,
    experiment_id: str | None = None,
    workspace_id: Any | None = None,
    feature_subset: list[str] | None = None,
    excluded_features: list[str] | None = None,
) -> dict[str, ExperimentResult]:
    """Run group-aware cross-validation for each model; write experiment artifacts.

    No database writes and no production model files are touched; artifacts
    go to ``reports/experiments/`` by default.

    Phase 2.3 additions (backward-compatible): ``experiment_id`` and
    ``feature_subset``/``excluded_features`` metadata are recorded in each
    artifact config. When ``feature_subset`` is given, the dataset is first
    restricted via :func:`apply_feature_subset` (validated; fails clearly on
    empty/unknown columns). Fold assignments are computed from the original
    full dataset so every configuration shares identical GroupKFold splits.
    """
    is_subset = bool(feature_subset is not None or getattr(dataset, "subset", False))
    if not is_subset and set(dataset.features.columns) != set(FEATURE_COLUMNS):
        raise ValueError("Feature frame does not match the frozen FEATURE_COLUMNS schema.")
    # Phase 2.3: restrict to the validated subset BEFORE fold computation so
    # that folds are identical to the baseline run (same groups, same sizes).
    if feature_subset is not None:
        ordered = validate_feature_subset(feature_subset)
        dataset = apply_feature_subset(dataset, ordered)
    n_groups = int(dataset.job_group.nunique())
    if n_groups < 2:
        raise ValueError(
            f"GroupKFold needs >= 2 job groups; dataset has {n_groups}. "
            "Collect more jobs before training."
        )
    folds = make_folds(dataset, n_splits=n_splits)

    # Reject unusable folds before fitting any model.
    for fold_index, (train_idx, valid_idx) in enumerate(folds):
        if len(train_idx) < 2:
            raise ValueError(
                f"Fold {fold_index} has only {len(train_idx)} training row(s). "
                "At least 2 training rows are required. Collect more labeled pairs."
            )
        if len(valid_idx) < 1:
            raise ValueError(
                f"Fold {fold_index} has no validation rows."
            )

    fingerprint = dataset_fingerprint(dataset, workspace_id=workspace_id)
    config = {
        "seed": seed,
        "n_splits": len(folds),
        "models": list(model_names),
        "feature_columns": list(FEATURE_COLUMNS),
        "validation": "GroupKFold grouped by job UUID (no pair-level splitting)",
        "resampling": "none (class-imbalance strategies deferred; would be fold-internal only)",
        "experiment_id": experiment_id,
        "feature_subset": list(dataset.features.columns),
        "excluded_features": sorted(set(FEATURE_COLUMNS) - set(dataset.features.columns))
        if excluded_features is None
        else sorted(set(excluded_features)),
    }
    summary = {
        "rows": int(len(dataset.target)),
        "jobs": n_groups,
        "label_distribution": {
            str(k): int(v) for k, v in dataset.target.value_counts().sort_index().items()
        },
        "dataset_fingerprint": fingerprint,
    }

    results: dict[str, ExperimentResult] = {}
    output_dir = output_dir or EXPERIMENTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    for model_name in model_names:
        factory = MODEL_FACTORIES.get(model_name)
        if factory is None:
            raise ValueError(f"Unknown model name: {model_name!r}")

        fold_assignments: list[dict[str, Any]] = []
        fold_metrics: list[dict[str, Any]] = []
        warnings: list[str] = []
        oof_true: list[int] = []
        oof_pred: list[int] = []

        for fold_index, (train_idx, valid_idx) in enumerate(folds):
            x_train = dataset.features.iloc[train_idx]
            y_train = dataset.target.iloc[train_idx]
            x_valid = dataset.features.iloc[valid_idx]
            y_valid = dataset.target.iloc[valid_idx]

            # Verify job isolation again per fold (belt and braces).
            train_jobs = set(dataset.job_group.iloc[train_idx])
            valid_jobs = set(dataset.job_group.iloc[valid_idx])
            assert not (train_jobs & valid_jobs), f"fold {fold_index} job leak"

            support = _fold_class_support(y_valid)
            missing_classes = [cls for cls, n in support.items() if n == 0]
            if missing_classes:
                warnings.append(
                    f"Fold {fold_index} validation set is missing classes {missing_classes}; "
                    "per-class metrics for those classes are 0 by convention."
                )

            model = factory(seed)

            if model_name == "hist_gradient_boosting":
                # Select variable features using training-fold data only.
                usable_columns = [
                    column
                    for column in x_train.columns
                    if x_train[column].nunique(dropna=False) > 1
                ]

                if not usable_columns:
                    raise ValueError(
                        f"Fold {fold_index}: HistGradientBoosting has no "
                        "features with sufficient variation in the training fold."
                    )

                model.fit(x_train[usable_columns], y_train)
                predictions = model.predict(x_valid[usable_columns]).astype(int)
            else:
                model.fit(x_train, y_train)
                predictions = model.predict(x_valid).astype(int)
            oof_true.extend(int(t) for t in y_valid)
            oof_pred.extend(int(p) for p in predictions)

            metrics = _classification_metrics(
                np.asarray(y_valid), predictions
            )
            metrics["fold"] = fold_index
            metrics["train_size"] = int(len(train_idx))
            metrics["valid_size"] = int(len(valid_idx))
            metrics["valid_class_support"] = {str(k): v for k, v in support.items()}
            metrics["train_class_support"] = {
                str(k): int(v)
                for k, v in y_train.value_counts().to_dict().items()
            }
            fold_metrics.append(metrics)
            fold_assignments.append(
                {
                    "fold": fold_index,
                    "valid_job_groups": sorted(valid_jobs),
                    "train_job_groups_count": len(train_jobs),
                    "valid_pair_ids": list(dataset.pair_id.iloc[valid_idx]),
                }
            )

        # Per-class fold series for aggregation.
        for cls in CLASSES:
            for fm in fold_metrics:
                fm[f"precision_{cls}"] = fm["per_class"][str(cls)]["precision"]
                fm[f"recall_{cls}"] = fm["per_class"][str(cls)]["recall"]
                fm[f"f1_{cls}"] = fm["per_class"][str(cls)]["f1"]

        aggregate = _aggregate_fold_metrics(fold_metrics)
        aggregate_confusion = _classification_metrics(
            np.asarray(oof_true), np.asarray(oof_pred)
        )["confusion_matrix"]

        result = ExperimentResult(
            config=config,
            dataset_fingerprint=fingerprint,
            dataset_summary=summary,
            fold_assignments=fold_assignments,
            fold_metrics=fold_metrics,
            aggregate=aggregate,
            aggregate_confusion_matrix=aggregate_confusion,
            warnings=warnings,
        )
        results[model_name] = result

        artifact_path = output_dir / f"{model_name}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{fingerprint[:8]}.json"
        artifact_path.write_text(result.to_json(), encoding="utf-8")

    return results


def ranking_metrics_feasibility(dataset: TrainingDataset, n_splits: int) -> dict[str, Any]:
    """Honest assessment: can evaluation.py ranking metrics be computed fairly?

    NDCG/P@5/R@10 need per-job candidate rankings with complete labels. With
    out-of-fold predictions we get class labels per pair, but ``match_candidates``
    ranks by TF-IDF text similarity — an out-of-fold *model ranking* would
    require the model's probabilities within each held-out job, which the fold
    protocol does provide only if the fold's validation job contains multiple
    candidates with all three classes represented. This is rarely true at the
    current dataset size, so ranking metrics are deferred, not fabricated.
    """
    job_sizes = dataset.job_group.value_counts()
    return {
        "feasible_now": False,
        "reason": (
            "Ranking metrics need multiple labeled candidates per held-out job with "
            "complete graded labels; folds with a single validation job of few pairs "
            "cannot produce stable NDCG@5/P@5/R@10. Deferred to Phase 2.3+ when more "
            "labeled jobs exist."
        ),
        "pairs_per_job_min": int(job_sizes.min()),
        "pairs_per_job_max": int(job_sizes.max()),
        "protocol": "out-of-fold predicted class scores within each held-out job",
    }


# Phase 2.3 — experiment configurations.
ABLATION_EXPERIMENTS: dict[str, dict[str, Any]] = {
    "E0_baseline_all_features": {
        "description": "All 12 frozen features (baseline)",
        "feature_subset": None,  # full schema
    },
    "E1_tfidf_only": {"description": "TF-IDF similarity only", "feature_subset": FEATURE_GROUPS["tfidf"]},
    "E2_skill_only": {"description": "Skill-related features only", "feature_subset": FEATURE_GROUPS["skill"]},
    "E3_experience_only": {"description": "Experience-related features only", "feature_subset": FEATURE_GROUPS["experience"]},
    "E4_location_only": {"description": "Location compatibility only", "feature_subset": FEATURE_GROUPS["location"]},
    "E5_title_summary_only": {"description": "Title and summary similarity only", "feature_subset": FEATURE_GROUPS["text_similarity"]},
    "E6_all_except_tfidf": {
        "description": "All features except TF-IDF similarity",
        "feature_subset": [c for c in FEATURE_COLUMNS if c != "tfidf_similarity"],
    },
    "E7_all_except_skill": {
        "description": "All features except skill-related features",
        "feature_subset": [c for c in FEATURE_COLUMNS if c not in FEATURE_GROUPS["skill"]],
    },
}


def run_ablation_suite(
    dataset: TrainingDataset,
    *,
    experiment_ids: list[str] | None = None,
    model_names: tuple[str, ...] = ("random_forest", "hist_gradient_boosting"),
    seed: int = DEFAULT_SEED,
    n_splits: int | None = None,
    output_dir: Path | None = None,
) -> dict[str, dict[str, ExperimentResult]]:
    """Run the Phase 2.3 ablation suite with shared fold assignments.

    Every configuration uses the same GroupKFold splits (computed once from
    the full dataset) and the same seed. Artifacts carry experiment ID,
    feature subset, and excluded features. The baseline (E0) preserves the
    full 12-feature schema.
    """
    ids = experiment_ids or list(ABLATION_EXPERIMENTS)
    unknown = [e for e in ids if e not in ABLATION_EXPERIMENTS]
    if unknown:
        raise ValueError(f"Unknown experiment id(s): {unknown}. Known: {list(ABLATION_EXPERIMENTS)}")

    # Shared folds: computed once from the FULL dataset so all configurations
    # are evaluated on identical job-group assignments.
    shared_folds = make_folds(dataset, n_splits=n_splits)
    shared_assignments = [
        {
            "fold": i,
            "valid_job_groups": sorted(set(dataset.job_group.iloc[valid_idx])),
            "train_job_groups_count": int(dataset.job_group.iloc[train_idx].nunique()),
        }
        for i, (train_idx, valid_idx) in enumerate(shared_folds)
    ]

    output_dir = output_dir or EXPERIMENTS_DIR
    all_results: dict[str, dict[str, ExperimentResult]] = {}
    for experiment_id in ids:
        spec = ABLATION_EXPERIMENTS[experiment_id]
        subset = spec["feature_subset"]
        excluded = (
            [] if subset is None else sorted(set(FEATURE_COLUMNS) - set(subset))
        )
        results = run_experiment(
            dataset,
            model_names=model_names,
            seed=seed,
            n_splits=len(shared_folds),
            output_dir=output_dir,
            experiment_id=experiment_id,
            feature_subset=subset,
            excluded_features=excluded,
        )
        # Verify fold-assignment consistency across configurations.
        for model_name, result in results.items():
            for artifact_fold, shared_fold in zip(result.fold_assignments, shared_assignments):
                if artifact_fold["valid_job_groups"] != shared_fold["valid_job_groups"]:
                    raise RuntimeError(
                        f"Fold assignment drift in {experiment_id}/{model_name} fold {artifact_fold['fold']}"
                    )
        all_results[experiment_id] = results
    return all_results
