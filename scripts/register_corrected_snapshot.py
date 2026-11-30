"""Register the corrected experimental suitability snapshot (0.1.1-exp).

Read-only DB; writes only under models/registry/. Refuses to overwrite an
existing version. Records the corrected dataset fingerprint and measured
cross-validation metrics from the Phase 2.2 corrected run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from sqlalchemy import text

from ml_project.database import get_default_session_factory
from ml_project.feature_extraction import build_training_dataset
from ml_project.model_registry import ModelRegistry, ModelVersionID, create_experimental_snapshot
from ml_project.training_harness import dataset_fingerprint

EXPERIMENT_ID = "phase22_corrected_tfidf_20261126"
SUMMARY = Path("reports") / "experiments" / EXPERIMENT_ID / "experiment_summary.json"


def main() -> int:
    if not SUMMARY.exists():
        print(f"Missing corrected baseline summary: {SUMMARY}")
        return 2
    report = json.loads(SUMMARY.read_text(encoding="utf-8"))
    rf = report["models"]["random_forest"]
    per_class = rf["aggregate"]["per_class"]

    session = get_default_session_factory()()
    try:
        session.execute(text("SET TRANSACTION READ ONLY"))
        dataset = build_training_dataset(session)
        fingerprint = dataset_fingerprint(dataset)
    finally:
        session.rollback()
        session.close()

    registry = ModelRegistry()
    model_id = ModelVersionID("suitability-rf", "0.1.1-exp")
    metadata = create_experimental_snapshot(
        registry,
        model_id,
        dataset,
        algorithm="random_forest",
        seed=42,
        experiment_id=EXPERIMENT_ID,
        hyperparameters={"n_estimators": 200, "n_jobs": 1, "random_state": 42},
        macro_f1=rf["aggregate"]["macro_f1"]["mean"],
        balanced_accuracy=rf["aggregate"]["balanced_accuracy"]["mean"],
        per_class_metrics={
            label: {
                "precision": values["precision"]["mean"],
                "recall": values["recall"]["mean"],
                "f1": values["f1"]["mean"],
            }
            for label, values in per_class.items()
        },
    )
    verification = registry.verify_model_artifact(model_id)
    registry.load_registered_model(model_id)

    print(json.dumps({
        "model_version_id": metadata["model_version_id"],
        "dataset_fingerprint": fingerprint,
        "lifecycle_status": metadata["lifecycle_status"],
        "artifact_sha256": verification["sha256"],
        "feature_columns": len(metadata["feature_columns"]),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
