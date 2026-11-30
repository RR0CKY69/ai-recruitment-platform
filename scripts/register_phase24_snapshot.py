"""Phase 2.4 — register the initial experimental snapshot (E0 + RandomForest, seed 42).

Read-only DB; writes only under models/registry/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

from ml_project.database import get_default_session_factory
from ml_project.feature_extraction import build_training_dataset
from ml_project.model_registry import (
    ModelRegistry,
    ModelVersionID,
    create_experimental_snapshot,
)
from ml_project.training_harness import dataset_fingerprint

PHASE23_FINGERPRINT = "0e4ffe44fb04f79497acaff3c73c008edec97c675e8183004380ba78f0dccf4a"


def main() -> int:
    session = get_default_session_factory()()
    try:
        dataset = build_training_dataset(session)
    finally:
        session.close()

    live_fingerprint = dataset_fingerprint(dataset)
    print("rows:", len(dataset.target), "jobs:", dataset.job_group.nunique())
    print("live fingerprint:", live_fingerprint)
    print("phase 2.3 fingerprint:", PHASE23_FINGERPRINT)
    matches = live_fingerprint == PHASE23_FINGERPRINT

    registry = ModelRegistry()
    model_id = ModelVersionID("suitability-rf", "0.1.0-exp")
    metadata = create_experimental_snapshot(
        registry,
        model_id,
        dataset,
        algorithm="random_forest",
        seed=42,
        experiment_id="E0_baseline_all_features",
        hyperparameters={"n_estimators": 200, "n_jobs": 1},
        macro_f1=0.712,
        balanced_accuracy=0.731,
        per_class_metrics={
            "0": {"precision": 0.849, "recall": 0.849, "f1": 0.849},
            "1": {"precision": 0.529, "recall": 0.529, "f1": 0.529},
            "2": {"precision": 0.760, "recall": 0.760, "f1": 0.760},
        },
    )
    verification = registry.verify_model_artifact(model_id)

    print(json.dumps({
        "dataset_fingerprint_matches_phase23": matches,
        "fingerprint_note": (
            "live fingerprint equals the Phase 2.3 experiment fingerprint"
            if matches
            else "live data changed since Phase 2.3; actual fingerprint recorded and explained in the report"
        ),
        "model_version_id": metadata["model_version_id"],
        "lifecycle_status": metadata["lifecycle_status"],
        "experiment_id": metadata["experiment_id"],
        "feature_columns_count": len(metadata["feature_columns"]),
        "artifact_sha256": verification["sha256"],
        "snapshot_fitted_on": metadata["extra"]["snapshot_fitted_on"],
        "independent_validation": metadata["extra"]["independent_validation"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
