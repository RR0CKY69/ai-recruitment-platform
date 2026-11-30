"""Corrected Phase 2.3 ablation runner (production-aligned per-job TF-IDF).

Verifies the corrected dataset fingerprint, then runs the unchanged E0-E7
ablation suite with shared folds. Writes only to a new experiment directory and
never overwrites ``reports/phase23_feature_ablation.json``.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import text

from ml_project.database import get_default_session_factory
from ml_project.feature_extraction import build_training_dataset
from ml_project.training_harness import dataset_fingerprint, make_folds, run_ablation_suite

EXPECTED_FINGERPRINT = "33dbf93b10bab7894870fa93cf42bb8fa281a65ca147214eac72b7c9c2ef4707"
EXPERIMENT_ID = "phase23_corrected_tfidf_20261126"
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
        folds = make_folds(dataset)
    finally:
        session.rollback()
        session.close()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = run_ablation_suite(dataset, output_dir=OUTPUT_DIR)
    report = {
        "experiment_id": EXPERIMENT_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": results["E0_baseline_all_features"]["random_forest"].dataset_summary,
        "folds_validation_pairs": [list(dataset.pair_id.iloc[v]) for _, v in folds],
        "experiments": {
            experiment_id: {
                "config": model_results["random_forest"].config,
                "aggregate": {m: r.aggregate for m, r in model_results.items()},
                "aggregate_confusion_matrix": {
                    m: r.aggregate_confusion_matrix for m, r in model_results.items()
                },
            }
            for experiment_id, model_results in results.items()
        },
    }
    (OUTPUT_DIR / "experiment_summary.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    for experiment_id, model_results in results.items():
        for model, result in model_results.items():
            f1 = result.aggregate["macro_f1"]
            print(f"{experiment_id:32s} {model:22s} {f1['mean']:.4f}+/-{f1['std']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
