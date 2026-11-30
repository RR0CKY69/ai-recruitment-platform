"""Phase 2.2 corrected baseline rerun (read-only DB, new experiment directory)."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import text

from ml_project.database import get_default_session_factory
from ml_project.feature_extraction import FEATURE_COLUMNS, build_training_dataset
from ml_project.training_harness import (
    dataset_fingerprint,
    make_folds,
    ranking_metrics_feasibility,
    run_experiment,
)

EXPECTED_FINGERPRINT = "33dbf93b10bab7894870fa93cf42bb8fa281a65ca147214eac72b7c9c2ef4707"
EXPERIMENT_ID = "phase22_corrected_tfidf_20261126"
OUTPUT_DIR = Path("reports") / "experiments" / EXPERIMENT_ID


def main() -> int:
    session = get_default_session_factory()()
    try:
        session.execute(text("SET TRANSACTION READ ONLY"))
        dataset = build_training_dataset(session)
        fingerprint = dataset_fingerprint(dataset)
        print("rows:", len(dataset.target), "jobs:", dataset.job_group.nunique())
        print("fingerprint:", fingerprint)
        if fingerprint != EXPECTED_FINGERPRINT:
            print("Fingerprint mismatch; aborting without training.")
            return 2
        if list(dataset.features.columns) != list(FEATURE_COLUMNS):
            print("Feature schema mismatch; aborting.")
            return 2
        folds = make_folds(dataset)
        feasibility = ranking_metrics_feasibility(dataset, len(folds))
    finally:
        session.rollback()
        session.close()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = run_experiment(
        dataset,
        model_names=("random_forest", "hist_gradient_boosting"),
        seed=42,
        n_splits=5,
        output_dir=OUTPUT_DIR,
        experiment_id=EXPERIMENT_ID,
    )
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": results["random_forest"].dataset_summary,
        "ranking_metrics_feasibility": feasibility,
        "folds_validation_pairs": [list(dataset.pair_id.iloc[v]) for _, v in folds],
        "models": {
            name: {
                "config": result.config,
                "aggregate": result.aggregate,
                "aggregate_confusion_matrix": result.aggregate_confusion_matrix,
                "fold_metrics": result.fold_metrics,
                "warnings": result.warnings,
            }
            for name, result in results.items()
        },
    }
    (OUTPUT_DIR / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    for name, result in results.items():
        print(name, result.aggregate["macro_f1"], result.aggregate["balanced_accuracy"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
