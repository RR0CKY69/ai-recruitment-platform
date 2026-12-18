"""Phase 2.4 — experimental model registry tests."""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from ml_project.feature_extraction import FEATURE_COLUMNS, TrainingDataset
from ml_project.model_registry import (
    LIFECYCLE_STATUSES,
    ModelRegistry,
    ModelVersionID,
    RegistryError,
    create_experimental_snapshot,
)
from ml_project.training_harness import dataset_fingerprint


def _dataset(groups: int = 4) -> TrainingDataset:
    rows = []
    rng = np.random.RandomState(0)
    for i in range(groups):
        for label in (0, 1, 2):
            base = 0.15 * label
            vec = [round(base + rng.rand() * 0.1, 4) for _ in FEATURE_COLUMNS]
            rows.append((f"job-{i}", label, vec))
    features = pd.DataFrame(
        [dict(zip(FEATURE_COLUMNS, vec)) for _, _, vec in rows], columns=FEATURE_COLUMNS
    )
    return TrainingDataset(
        features=features,
        target=pd.Series([label for _, label, _ in rows], dtype="int64"),
        job_group=pd.Series([g for g, _, _ in rows], dtype="object"),
        pair_id=pd.Series([str(uuid4()) for _ in rows], dtype="object"),
        label_source=pd.Series(["database"] * len(rows), dtype="object"),
        reconciliation_status=pd.Series(["matched"] * len(rows), dtype="object"),
    )


def _artifact_bytes(dataset: TrainingDataset) -> bytes:
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(dataset.features, dataset.target)
    import io

    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    return buffer.getvalue()


def _registration_kwargs(dataset: TrainingDataset, **overrides):
    kwargs = {
        "algorithm": "random_forest",
        "experiment_id": "E0_baseline_all_features",
        "dataset_fingerprint": dataset_fingerprint(dataset),
        "feature_schema_version": "2.1",
        "feature_columns": list(FEATURE_COLUMNS),
        "excluded_features": [],
        "random_seed": 42,
        "hyperparameters": {"n_estimators": 200},
        "validation_strategy": "GroupKFold grouped by job UUID (5 folds)",
        "fold_count": 5,
        "macro_f1": 0.712,
        "balanced_accuracy": 0.731,
        "per_class_metrics": {
            "0": {"precision": 0.9, "recall": 0.8, "f1": 0.85},
            "1": {"precision": 0.5, "recall": 0.6, "f1": 0.55},
            "2": {"precision": 0.7, "recall": 0.7, "f1": 0.70},
        },
        "artifact_bytes": _artifact_bytes(dataset),
    }
    kwargs.update(overrides)
    return kwargs


def test_register_and_retrieve_metadata(tmp_path: Path):
    registry = ModelRegistry(root=tmp_path / "registry")
    mid = ModelVersionID("suitability-rf", "0.1.0-exp")
    metadata = registry.register_model(mid, **_registration_kwargs(_dataset()))
    assert metadata["lifecycle_status"] == "experimental"
    assert metadata["model_version_id"] == "suitability-rf__0.1.0-exp"
    assert metadata["experiment_id"] == "E0_baseline_all_features"
    assert metadata["feature_columns"] == list(FEATURE_COLUMNS)
    stored = registry.get_model_metadata(mid)
    assert stored["dataset_fingerprint"] == metadata["dataset_fingerprint"]
    assert stored["metrics"]["macro_f1"] == pytest.approx(0.712)


def test_unique_version_ids_enforced(tmp_path: Path):
    registry = ModelRegistry(root=tmp_path / "registry")
    mid = ModelVersionID("suitability-rf", "0.1.0-exp")
    registry.register_model(mid, **_registration_kwargs(_dataset()))
    with pytest.raises(RegistryError, match="already registered"):
        registry.register_model(mid, **_registration_kwargs(_dataset()))


def test_invalid_model_version_ids(tmp_path: Path):
    with pytest.raises(RegistryError, match="Invalid model name"):
        ModelVersionID("../evil", "1.0")
    with pytest.raises(RegistryError, match="Invalid model version"):
        ModelVersionID("suitability-rf", "bad version!")


def test_unknown_algorithm_rejected(tmp_path: Path):
    registry = ModelRegistry(root=tmp_path / "registry")
    with pytest.raises(RegistryError, match="Unknown algorithm"):
        registry.register_model(
            ModelVersionID("m", "1"), **_registration_kwargs(_dataset(), algorithm="xgboost")
        )


def test_artifact_hash_recorded_and_verified(tmp_path: Path):
    registry = ModelRegistry(root=tmp_path / "registry")
    dataset = _dataset()
    mid = ModelVersionID("m", "1")
    registry.register_model(mid, **_registration_kwargs(dataset))
    result = registry.verify_model_artifact(mid)
    assert result["verified"] is True
    artifact_path = tmp_path / "registry" / result["path"]
    assert hashlib.sha256(artifact_path.read_bytes()).hexdigest() == result["sha256"]


def test_corrupted_artifact_rejected(tmp_path: Path):
    registry = ModelRegistry(root=tmp_path / "registry")
    mid = ModelVersionID("m", "1")
    registry.register_model(mid, **_registration_kwargs(_dataset()))
    artifact_path = registry.artifact_path(mid)
    artifact_path.write_bytes(b"corrupted!")  # tamper
    with pytest.raises(RegistryError, match="corrupted"):
        registry.verify_model_artifact(mid)
    with pytest.raises(RegistryError, match="corrupted"):
        registry.load_registered_model(mid)


def test_missing_artifact_rejected(tmp_path: Path):
    registry = ModelRegistry(root=tmp_path / "registry")
    mid = ModelVersionID("m", "1")
    registry.register_model(mid, **_registration_kwargs(_dataset()))
    registry.artifact_path(mid).unlink()
    with pytest.raises(RegistryError, match="missing"):
        registry.verify_model_artifact(mid)
    with pytest.raises(RegistryError, match="missing"):
        registry.load_registered_model(mid)


def test_metadata_only_registration_has_no_artifact(tmp_path: Path):
    registry = ModelRegistry(root=tmp_path / "registry")
    mid = ModelVersionID("m", "1")
    registry.register_model(mid, **_registration_kwargs(_dataset(), artifact_bytes=None))
    metadata = registry.get_model_metadata(mid)
    assert metadata["artifact"]["path"] is None
    with pytest.raises(RegistryError, match="no registered artifact"):
        registry.verify_model_artifact(mid)


def test_feature_schema_compatibility(tmp_path: Path):
    registry = ModelRegistry(root=tmp_path / "registry")
    dataset = _dataset()
    mid = ModelVersionID("m", "1")
    registry.register_model(mid, **_registration_kwargs(dataset))
    # Matching expectation loads fine.
    estimator, metadata = registry.load_registered_model(
        mid, expected_feature_columns=list(FEATURE_COLUMNS)
    )
    assert hasattr(estimator, "predict")
    assert metadata["feature_columns"] == list(FEATURE_COLUMNS)
    # Mismatched expectation rejected.
    with pytest.raises(RegistryError, match="Feature schema mismatch"):
        registry.load_registered_model(mid, expected_feature_columns=["tfidf_similarity"])


def test_feature_subset_preserved_in_metadata(tmp_path: Path):
    registry = ModelRegistry(root=tmp_path / "registry")
    dataset = _dataset()
    subset = ["tfidf_similarity", "skill_coverage_percent"]
    mid = ModelVersionID("m", "1")
    registry.register_model(
        mid, **_registration_kwargs(
            dataset, feature_columns=subset, excluded_features=None
        )
    )
    metadata = registry.get_model_metadata(mid)
    assert metadata["feature_columns"] == subset
    assert metadata["excluded_features"] == sorted(set(FEATURE_COLUMNS) - set(subset))


def test_out_of_schema_feature_columns_rejected(tmp_path: Path):
    registry = ModelRegistry(root=tmp_path / "registry")
    with pytest.raises(RegistryError, match="outside the frozen schema"):
        registry.register_model(
            ModelVersionID("m", "1"),
            **_registration_kwargs(_dataset(), feature_columns=["made_up_feature"]),
        )


def test_lifecycle_transitions_and_history(tmp_path: Path):
    registry = ModelRegistry(root=tmp_path / "registry")
    mid = ModelVersionID("m", "1")
    registry.register_model(mid, **_registration_kwargs(_dataset()))
    registry.update_model_status(mid, "candidate", note="metrics reviewed")
    registry.update_model_status(mid, "approved", note="explicit approval")
    metadata = registry.get_model_metadata(mid)
    assert metadata["lifecycle_status"] == "approved"
    assert [entry["status"] for entry in metadata["status_history"]] == [
        "experimental", "candidate", "approved",
    ]
    assert all("changed_at_utc" in entry for entry in metadata["status_history"])


def test_invalid_lifecycle_transitions_rejected(tmp_path: Path):
    registry = ModelRegistry(root=tmp_path / "registry")
    mid = ModelVersionID("m", "1")
    registry.register_model(mid, **_registration_kwargs(_dataset()))
    with pytest.raises(RegistryError, match="Invalid lifecycle transition"):
        registry.update_model_status(mid, "approved")  # experimental -> approved invalid
    registry.update_model_status(mid, "rejected")
    with pytest.raises(RegistryError, match="terminal|Invalid lifecycle"):
        registry.update_model_status(mid, "candidate")  # rejected is terminal
    with pytest.raises(RegistryError, match="Unknown lifecycle status"):
        registry.update_model_status(mid, "deployed")
    # Same-status change is a no-op rejection.
    fresh = ModelVersionID("m", "2")
    registry.register_model(fresh, **_registration_kwargs(_dataset()))
    with pytest.raises(RegistryError, match="already"):
        registry.update_model_status(fresh, "experimental")


def test_rejected_models_cannot_be_loaded(tmp_path: Path):
    registry = ModelRegistry(root=tmp_path / "registry")
    model_id = ModelVersionID("m", "1")
    registry.register_model(model_id, **_registration_kwargs(_dataset()))
    registry.update_model_status(model_id, "rejected", note="test rejection")
    with pytest.raises(RegistryError, match="rejected"):
        registry.load_registered_model(model_id)


def test_list_models(tmp_path: Path):
    registry = ModelRegistry(root=tmp_path / "registry")
    registry.register_model(ModelVersionID("m", "1"), **_registration_kwargs(_dataset()))
    registry.register_model(ModelVersionID("m", "2"), **_registration_kwargs(_dataset()))
    listed = registry.list_models()
    assert len(listed) == 2
    assert {r["version"] for r in listed} == {"1", "2"}


def test_snapshot_reproducibility(tmp_path: Path):
    dataset = _dataset()
    registry_a = ModelRegistry(root=tmp_path / "reg_a")
    registry_b = ModelRegistry(root=tmp_path / "reg_b")
    meta_a = create_experimental_snapshot(
        registry_a, ModelVersionID("snap", "0.1"), dataset,
        algorithm="random_forest", seed=42, experiment_id="E0_baseline_all_features",
        hyperparameters={"n_estimators": 50},
    )
    meta_b = create_experimental_snapshot(
        registry_b, ModelVersionID("snap", "0.1"), dataset,
        algorithm="random_forest", seed=42, experiment_id="E0_baseline_all_features",
        hyperparameters={"n_estimators": 50},
    )
    # Same data + seed + params => identical artifact bytes.
    assert meta_a["artifact"]["sha256"] == meta_b["artifact"]["sha256"]
    est_a, _ = registry_a.load_registered_model(
        ModelVersionID("snap", "0.1"), expected_feature_columns=list(FEATURE_COLUMNS)
    )
    est_b, _ = registry_b.load_registered_model(
        ModelVersionID("snap", "0.1"), expected_feature_columns=list(FEATURE_COLUMNS)
    )
    sample = dataset.features.head(5)
    assert list(est_a.predict(sample)) == list(est_b.predict(sample))


def test_snapshot_records_methodology_and_experimental_status(tmp_path: Path):
    dataset = _dataset()
    registry = ModelRegistry(root=tmp_path / "registry")
    metadata = create_experimental_snapshot(
        registry, ModelVersionID("snap", "0.1"), dataset,
        algorithm="random_forest", seed=42, experiment_id="E0_baseline_all_features",
    )
    assert metadata["lifecycle_status"] == "experimental"
    assert metadata["extra"]["snapshot_fitted_on"] == "complete current training dataset"
    assert metadata["extra"]["independent_validation"] is False
    assert "NOT independent validation" in metadata["snapshot_methodology"]
    assert metadata["feature_columns"] == list(FEATURE_COLUMNS)
    # And the loaded artifact predicts.
    estimator, _ = registry.load_registered_model(ModelVersionID("snap", "0.1"))
    predictions = estimator.predict(dataset.features.head(3))
    assert len(predictions) == 3


def test_snapshot_preserves_feature_subset(tmp_path: Path):
    dataset = _dataset()
    registry = ModelRegistry(root=tmp_path / "registry")
    subset = ["tfidf_similarity", "title_similarity"]
    metadata = create_experimental_snapshot(
        registry, ModelVersionID("snap", "0.1"), dataset,
        algorithm="random_forest", seed=42, experiment_id="E1_tfidf_only",
        feature_columns=subset,
    )
    assert metadata["feature_columns"] == subset
    assert metadata["excluded_features"] == sorted(set(FEATURE_COLUMNS) - set(subset))
    estimator, _ = registry.load_registered_model(ModelVersionID("snap", "0.1"))
    assert estimator.n_features_in_ == len(subset)


def test_no_database_writes_during_registry_operations(tmp_path: Path):
    """Registry ops are filesystem-only; a DB session is untouched."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from sqlalchemy.pool import StaticPool

    from ml_project.models import Base, Job

    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    db = Session(engine, expire_on_commit=False)
    try:
        db.add(Job(workspace_id=uuid4(), title="T", status="OPEN"))
        db.commit()
        job_count = db.query(Job).count()

        dataset = _dataset()
        registry = ModelRegistry(root=tmp_path / "registry")
        create_experimental_snapshot(
            registry, ModelVersionID("snap", "0.1"), dataset,
            algorithm="random_forest", seed=42, experiment_id="E0_baseline_all_features",
        )
        registry.update_model_status(ModelVersionID("snap", "0.1"), "candidate")
        registry.verify_model_artifact(ModelVersionID("snap", "0.1"))
        registry.load_registered_model(ModelVersionID("snap", "0.1"))

        assert db.query(Job).count() == job_count  # no new rows
    finally:
        db.close()
        engine.dispose()


def test_registry_never_writes_production_paths(tmp_path: Path, monkeypatch):
    production_dir = tmp_path / "production_models"
    production_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    dataset = _dataset()
    registry = ModelRegistry(root=tmp_path / "models" / "registry")
    create_experimental_snapshot(
        registry, ModelVersionID("snap", "0.1"), dataset,
        algorithm="random_forest", seed=42, experiment_id="E0_baseline_all_features",
    )
    # Registry artifacts live under models/registry, never in the production dir.
    registry_files = [p for p in (tmp_path / "models" / "registry").rglob("*") if p.is_file()]
    assert registry_files
    assert list(production_dir.iterdir()) == []
    assert not (tmp_path / "models" / "trained_model.joblib").exists()


def test_load_rejects_arbitrary_unregistered_files(tmp_path: Path):
    registry = ModelRegistry(root=tmp_path / "registry")
    # A file dropped into the artifact dir without registration must not load.
    registry.ensure_dirs()
    rogue = registry.artifact_dir / "rogue.joblib"
    joblib.dump(RandomForestClassifier(), rogue)
    with pytest.raises(RegistryError, match="not registered"):
        registry.load_registered_model(ModelVersionID("rogue", "1"))


def test_lifecycle_statuses_constant():
    assert LIFECYCLE_STATUSES == ("experimental", "candidate", "approved", "rejected")
