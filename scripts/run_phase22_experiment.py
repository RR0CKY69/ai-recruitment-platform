"""Phase 2.2 preliminary experiment on the live verified dataset (read-only DB)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

from ml_project.feature_extraction import build_training_dataset
from ml_project.database import get_default_session_factory
from ml_project.training_harness import run_experiment, ranking_metrics_feasibility


def main() -> int:
    session = get_default_session_factory()()
    try:
        dataset = build_training_dataset(session)
    finally:
        session.close()

    results = run_experiment(dataset)  # both models, seed 42, min(5, 8) = 5 folds
    feasibility = ranking_metrics_feasibility(dataset, 5)

    print(json.dumps({
        "dataset": results["random_forest"].dataset_summary,
        "config": results["random_forest"].config,
        "ranking_metrics_feasibility": feasibility,
        "models": {
            name: {
                "aggregate": r.aggregate,
                "aggregate_confusion_matrix": r.aggregate_confusion_matrix,
                "warnings": r.warnings,
                "fold_macro_f1": [fm["macro_f1"] for fm in r.fold_metrics],
                "fold_valid_class_support": [fm["valid_class_support"] for fm in r.fold_metrics],
                "artifact": "reports/experiments/",
            }
            for name, r in results.items()
        },
    }, indent=2))
    Path("reports/phase22_preliminary_experiment.json").write_text(
        json.dumps({name: r.to_json() for name, r in results.items()}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
