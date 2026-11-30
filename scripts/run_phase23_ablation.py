"""Phase 2.3 — run the full feature-ablation suite on the live verified dataset (read-only DB)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

from ml_project.database import get_default_session_factory
from ml_project.feature_extraction import build_training_dataset
from ml_project.training_harness import run_ablation_suite


def main() -> int:
    session = get_default_session_factory()()
    try:
        dataset = build_training_dataset(session)
    finally:
        session.close()

    all_results = run_ablation_suite(dataset)  # E0..E7, both models, seed 42, 5 folds

    report = {
        "dataset": all_results["E0_baseline_all_features"]["random_forest"].dataset_summary,
        "experiments": {},
    }
    for experiment_id, model_results in all_results.items():
        report["experiments"][experiment_id] = {
            spec_key: spec_val
            for spec_key, spec_val in (
                ("config", model_results["random_forest"].config),
                ("aggregate", {m: r.aggregate for m, r in model_results.items()}),
                ("aggregate_confusion_matrix", {
                    m: r.aggregate_confusion_matrix for m, r in model_results.items()
                }),
                ("warnings", {m: r.warnings for m, r in model_results.items()}),
            )
        }
    out = Path("reports/phase23_feature_ablation.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Compact console summary.
    print("Dataset:", json.dumps(report["dataset"]))
    print(f"{'experiment':32s} {'model':22s} {'macroF1':>14s} {'balAcc':>14s}")
    for experiment_id, model_results in all_results.items():
        for model, r in model_results.items():
            f1 = r.aggregate["macro_f1"]
            ba = r.aggregate["balanced_accuracy"]
            print(
                f"{experiment_id:32s} {model:22s} "
                f"{f1['mean']:.3f}±{f1['std']:.3f} {ba['mean']:.3f}±{ba['std']:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
