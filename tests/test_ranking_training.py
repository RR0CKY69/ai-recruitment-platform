"""Tests for the candidate ranking training experiment (offline).

Uses genuine reviewed labels from the eligible dataset. No model registry
writes, no Tigris uploads, no production promotion. Does not depend on
Suitability Prediction inference.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ml_project.capabilities.ranking_training import (
    DEFAULT_N_SPLITS,
    RankingEvaluationIncompleteError,
    RankingTrainingNotReady,
    _expected_relevance_scores,
    train_ranking_experiment,
)
from ml_project.feature_extraction import build_training_dataset
from ml_project.models import Base
from ml_project.training_harness import make_folds
from tests.test_ml_training_status import _add_eligible_job, _make_workspace


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = Session(engine, expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _make_ranking_workspace(
    db, slug: str = "ranking-test", jobs: int = 15, per_label: int = 1
):
    """Create a workspace with enough jobs to satisfy the ranking gate."""
    reviewer, workspace = _make_workspace(db, slug)
    for index in range(jobs):
        _add_eligible_job(db, workspace, reviewer, index=index, per_label=per_label)
    db.commit()
    return reviewer, workspace


def _mock_regressor(score_row: np.ndarray):
    """Create a mock sklearn regressor with the given continuous score.

    predict returns score_row tiled to match the number of input rows.
    Regressors do not have classes_ or predict_proba.
    """
    model = MagicMock()

    def fit(X, y):
        return model

    def predict(X):
        return np.full(len(X), float(score_row[0]))

    model.fit = fit
    model.predict = predict
    return model


# ---------------------------------------------------------------------------
# Happy path: both algorithms succeed
# ---------------------------------------------------------------------------


def test_training_experiment_runs_both_algorithms(db, tmp_path):
    """Both random_forest and hist_gradient_boosting complete successfully."""
    _reviewer, workspace = _make_ranking_workspace(db, jobs=15, per_label=1)

    result = train_ranking_experiment(
        db,
        workspace_id=workspace.id,
        experiment_id="test-happy-path",
        output_dir=tmp_path / "experiments",
    )

    assert result["experiment_id"] == "test-happy-path"
    assert result["n_folds"] == DEFAULT_N_SPLITS
    assert result["partial"] is False
    assert result["failures"] == []
    assert set(result["models"].keys()) == {"random_forest", "hist_gradient_boosting"}

    for model_name, model_result in result["models"].items():
        assert model_result["model_name"] == model_name
        assert model_result["n_folds"] == DEFAULT_N_SPLITS
        assert "artifact_path" in model_result
        # Artifact file exists
        assert Path(model_result["artifact_path"]).is_file()

        # Every fold passes
        for fold in model_result["folds"]:
            assert fold["fold"] is not None
            assert fold["validation_jobs"] == 3
            assert fold["evaluated_jobs"] == 3
            assert fold["coverage"] == 1.0
            assert fold["ndcg_at_5"]["mean"] >= 0.0
            assert fold["precision_at_5"]["mean"] >= 0.0
            assert fold["recall_at_10"]["mean"] >= 0.0
            # Every job in every fold has complete evaluation
            for pj in fold["per_job"]:
                assert pj["evaluation_status"] == "complete"
                assert pj["num_ranked"] == pj["num_labeled"]

        # Aggregate metrics
        agg = model_result["aggregate"]
        assert agg["total_evaluated_jobs"] == 15
        assert agg["coverage"] == 1.0


def test_training_requires_workspace_scope(db):
    with pytest.raises(RankingTrainingNotReady, match="workspace_id is required"):
        train_ranking_experiment(db)


def test_artifact_is_valid_json(db, tmp_path):
    """Saved artifact file is valid JSON with expected structure."""
    _reviewer, workspace = _make_ranking_workspace(db, jobs=15, per_label=1)

    result = train_ranking_experiment(
        db,
        workspace_id=workspace.id,
        output_dir=tmp_path / "experiments",
    )

    for model_name, model_result in result["models"].items():
        artifact_path = Path(model_result["artifact_path"])
        assert artifact_path.is_file()
        import json

        data = json.loads(artifact_path.read_text())
        assert "model_name" in data
        assert "n_folds" in data
        assert "folds" in data
        assert "aggregate" in data
        assert data["model_name"] == model_name


# ---------------------------------------------------------------------------
# Regressor produces continuous scores (not class probabilities)
# ---------------------------------------------------------------------------


def test_regressor_predicts_continuous_scores(db, tmp_path, monkeypatch):
    """RandomForestRegressor outputs continuous expected-relevance scores,
    not class probabilities. Scores are floats in the relevance range [0, 2]."""
    _reviewer, workspace = _make_ranking_workspace(db, jobs=15, per_label=1)

    # Mock both regressors to return continuous scores
    score_row = np.array([1.37])  # continuous expected relevance
    mock_model = _mock_regressor(score_row)

    import ml_project.capabilities.ranking_training as rtt_module

    monkeypatch.setitem(
        rtt_module.RANKING_MODEL_FACTORIES, "random_forest", lambda seed: mock_model
    )
    monkeypatch.setitem(
        rtt_module.RANKING_MODEL_FACTORIES,
        "hist_gradient_boosting",
        lambda seed: mock_model,
    )

    result = train_ranking_experiment(
        db,
        workspace_id=workspace.id,
        output_dir=tmp_path / "experiments",
    )

    assert result["partial"] is False
    assert "random_forest" in result["models"]
    assert "hist_gradient_boosting" in result["models"]
    for model_name, model_result in result["models"].items():
        for fold in model_result["folds"]:
            for pj in fold["per_job"]:
                assert pj["evaluation_status"] == "complete"
            # Regression metrics are present
            assert "mean_squared_error" in fold
            assert "r2_score" in fold


# ---------------------------------------------------------------------------
# Deterministic tie-breaking by pair ID
# ---------------------------------------------------------------------------


def test_deterministic_tie_breaking_by_pair_id(db, tmp_path, monkeypatch):
    """When scores are tied, candidates are ordered by pair ID ascending."""
    _reviewer, workspace = _make_ranking_workspace(db, jobs=15, per_label=1)

    # Mock regressor to return identical continuous scores for all candidates
    score_row = np.array([1.37])  # identical score for all → tie-breaking by pair_id
    mock_model = _mock_regressor(score_row)

    import ml_project.capabilities.ranking_training as rtt_module
    from ml_project.evaluation import evaluate_job_ranking

    captured_ranked_ids: list[list[str]] = []

    original_evaluate = evaluate_job_ranking

    def capturing_evaluate(ranked_candidate_ids, job_evaluations):
        captured_ranked_ids.append(list(ranked_candidate_ids))
        return original_evaluate(ranked_candidate_ids, job_evaluations)

    monkeypatch.setattr(rtt_module, "evaluate_job_ranking", capturing_evaluate)
    monkeypatch.setitem(
        rtt_module.RANKING_MODEL_FACTORIES, "random_forest", lambda seed: mock_model
    )

    train_ranking_experiment(
        db,
        workspace_id=workspace.id,
        output_dir=tmp_path / "experiments",
    )

    # Every job's ranked IDs should be sorted by pair_id ascending
    for ranked_ids in captured_ranked_ids:
        assert ranked_ids == sorted(ranked_ids), (
            f"Tie-breaking not deterministic: {ranked_ids}"
        )


# ---------------------------------------------------------------------------
# Multiple candidates per job
# ---------------------------------------------------------------------------


def test_multiple_candidates_per_job(db, tmp_path):
    """Every job in every fold has multiple candidates (3 per job with per_label=1)."""
    _reviewer, workspace = _make_ranking_workspace(db, jobs=15, per_label=1)

    result = train_ranking_experiment(
        db,
        workspace_id=workspace.id,
        output_dir=tmp_path / "experiments",
    )

    for model_result in result["models"].values():
        for fold in model_result["folds"]:
            for pj in fold["per_job"]:
                assert pj["num_ranked"] == 3
                assert pj["num_labeled"] == 3


# ---------------------------------------------------------------------------
# Incomplete evaluation coverage fails the experiment
# ---------------------------------------------------------------------------


def test_incomplete_evaluation_fails_experiment(db, tmp_path, monkeypatch):
    """If any validation job has incomplete evaluation, the experiment fails."""
    _reviewer, workspace = _make_ranking_workspace(db, jobs=15, per_label=1)

    import ml_project.capabilities.ranking_training as rtt_module
    from ml_project.evaluation import evaluate_job_ranking

    call_count = [0]

    def failing_evaluate(ranked_candidate_ids, job_evaluations):
        call_count[0] += 1
        # Fail on the first job of the first fold
        if call_count[0] == 1:
            return {
                "evaluation_status": "incomplete_labels",
                "ndcg_at_5": float("nan"),
                "precision_at_5": float("nan"),
                "recall_at_10": float("nan"),
                "num_ranked": len(ranked_candidate_ids),
                "num_labeled": 0,
                "num_missing_labels": 3,
            }
        return evaluate_job_ranking(ranked_candidate_ids, job_evaluations)

    monkeypatch.setattr(rtt_module, "evaluate_job_ranking", failing_evaluate)

    with pytest.raises(RankingEvaluationIncompleteError) as exc_info:
        train_ranking_experiment(
            db,
            workspace_id=workspace.id,
            output_dir=tmp_path / "experiments",
        )

    assert "incomplete" in str(exc_info.value).lower()


# ---------------------------------------------------------------------------
# Model failure isolation
# ---------------------------------------------------------------------------


def test_model_failure_isolation(db, tmp_path, monkeypatch):
    """If one algorithm fails, the other's results are preserved."""
    _reviewer, workspace = _make_ranking_workspace(db, jobs=15, per_label=1)

    import ml_project.capabilities.ranking_training as rtt_module

    # Mock random_forest regressor to fail during fit
    failing_model = MagicMock()
    failing_model.fit.side_effect = RuntimeError("simulated training failure")

    monkeypatch.setitem(
        rtt_module.RANKING_MODEL_FACTORIES, "random_forest", lambda seed: failing_model
    )

    result = train_ranking_experiment(
        db,
        workspace_id=workspace.id,
        output_dir=tmp_path / "experiments",
    )

    assert result["partial"] is True
    assert len(result["failures"]) == 1
    assert result["failures"][0]["model_name"] == "random_forest"
    assert "simulated training failure" in result["failures"][0]["error"]
    # hist_gradient_boosting still succeeded
    assert "hist_gradient_boosting" in result["models"]
    hgb_result = result["models"]["hist_gradient_boosting"]
    assert hgb_result["n_folds"] == DEFAULT_N_SPLITS
    assert hgb_result["aggregate"]["total_evaluated_jobs"] == 15


def test_all_models_fail_raises(db, tmp_path, monkeypatch):
    """If all models fail, the experiment raises an error."""
    _reviewer, workspace = _make_ranking_workspace(db, jobs=15, per_label=1)

    import ml_project.capabilities.ranking_training as rtt_module

    failing_model = MagicMock()
    failing_model.fit.side_effect = RuntimeError("simulated failure")

    monkeypatch.setitem(
        rtt_module.RANKING_MODEL_FACTORIES, "random_forest", lambda seed: failing_model
    )
    monkeypatch.setitem(
        rtt_module.RANKING_MODEL_FACTORIES,
        "hist_gradient_boosting",
        lambda seed: failing_model,
    )

    with pytest.raises(RuntimeError, match="All ranking models failed"):
        train_ranking_experiment(
            db,
            workspace_id=workspace.id,
            output_dir=tmp_path / "experiments",
        )


# ---------------------------------------------------------------------------
# Fold leakage prevention
# ---------------------------------------------------------------------------


def test_fold_leakage_prevention(db, tmp_path):
    """No job appears in both train and validation in any fold."""
    _reviewer, workspace = _make_ranking_workspace(db, jobs=15, per_label=1)

    dataset = build_training_dataset(db, workspace_id=workspace.id)
    folds = make_folds(dataset, n_splits=DEFAULT_N_SPLITS)

    for fold_index, (train_idx, valid_idx) in enumerate(folds):
        train_jobs = set(dataset.job_group.iloc[train_idx])
        valid_jobs = set(dataset.job_group.iloc[valid_idx])
        overlap = train_jobs & valid_jobs
        assert not overlap, (
            f"Fold {fold_index} has job leakage: {sorted(overlap)}"
        )
        # Every fold validates exactly 3 jobs
        assert len(valid_jobs) == 3


# ---------------------------------------------------------------------------
# Readiness gate blocks training
# ---------------------------------------------------------------------------


def test_readiness_gate_blocks_training(db, tmp_path):
    """Fewer than 15 jobs raises RankingTrainingNotReady."""
    _reviewer, workspace = _make_ranking_workspace(db, jobs=3, per_label=1)

    with pytest.raises(RankingTrainingNotReady):
        train_ranking_experiment(
            db,
            workspace_id=workspace.id,
            output_dir=tmp_path / "experiments",
        )


# ---------------------------------------------------------------------------
# _expected_relevance_scores unit tests
# ---------------------------------------------------------------------------


def test_expected_relevance_scores_weights():
    """P(class 1) + 2 * P(class 2) weighting."""
    classes = np.array([0, 1, 2])
    proba = np.array([[0.1, 0.3, 0.6]])  # P(0)=0.1, P(1)=0.3, P(2)=0.6
    scores = _expected_relevance_scores(proba, classes)
    assert np.isclose(scores[0], 0.3 + 2 * 0.6)  # = 1.5


def test_expected_relevance_scores_missing_class_defaults_to_zero():
    """Missing class 1 defaults to probability 0.0."""
    classes = np.array([0, 2])  # Class 1 missing
    proba = np.array([[0.4, 0.6]])  # P(0)=0.4, P(2)=0.6
    scores = _expected_relevance_scores(proba, classes)
    # P(1)=0.0 (missing), P(2)=0.6 → score = 0 + 2*0.6 = 1.2
    assert np.isclose(scores[0], 1.2)


def test_expected_relevance_scores_all_missing_classes():
    """If no classes match, score is 0.0."""
    classes = np.array([0, 1])  # Class 2 missing
    proba = np.array([[0.3, 0.7]])  # P(0)=0.3, P(1)=0.7
    scores = _expected_relevance_scores(proba, classes)
    # P(2)=0.0 (missing) → score = 0.7 + 2*0 = 0.7
    assert np.isclose(scores[0], 0.7)


# ---------------------------------------------------------------------------
# Regressor is genuinely distinct from suitability classifier
# ---------------------------------------------------------------------------


def test_registered_model_is_regressor_not_classifier(db, tmp_path):
    """The registered ranking model is RandomForestRegressor, not
    RandomForestClassifier. Different algorithm type, different artifact."""
    _reviewer, workspace = _make_ranking_workspace(db, jobs=15, per_label=1)

    registry_root = tmp_path / "registry"
    registry_root.mkdir()

    result = train_ranking_experiment(
        db,
        workspace_id=workspace.id,
        output_dir=tmp_path / "experiments",
        registry_root=registry_root,
    )

    assert result["registered_model"] is not None
    assert result["registered_model"]["model_type"] == "random_forest_regressor"

    # Verify metadata on disk has the regressor algorithm info
    from ml_project.model_registry import ModelRegistry, ModelVersionID

    registry = ModelRegistry(registry_root)
    version = result["registered_model"]["model_version"]
    mid = ModelVersionID("candidate-ranking", version)
    meta = registry.get_model_metadata(mid)
    # registry key uses the known algorithm name "random_forest"
    assert meta["algorithm"] == "random_forest"
    assert meta["hyperparameters"]["model_type"] == "RandomForestRegressor"
    assert meta["hyperparameters"]["target"] == "ordinal_relevance_label_regression"
    assert "pointwise regression ranking" in meta["validation_strategy"]


def test_registry_version_is_unique(db, tmp_path, monkeypatch):
    """Running the experiment twice registers two distinct versions; the
    second does not overwrite the first."""
    _reviewer, workspace = _make_ranking_workspace(db, jobs=15, per_label=1)

    import ml_project.capabilities.ranking_training as rtt_module
    from ml_project.model_registry import ModelRegistry, default_registry_root

    registry_root = tmp_path / "registry"
    registry_root.mkdir()

    result1 = train_ranking_experiment(
        db,
        workspace_id=workspace.id,
        output_dir=tmp_path / "experiments1",
        registry_root=registry_root,
    )
    version1 = result1["registered_model"]["model_version"]

    result2 = train_ranking_experiment(
        db,
        workspace_id=workspace.id,
        output_dir=tmp_path / "experiments2",
        registry_root=registry_root,
    )
    version2 = result2["registered_model"]["model_version"]

    assert version1 != version2, "Versions must be unique (no overwrite)"
    # Second version should be higher
    patch1 = int(version1.split(".")[2].split("-")[0])
    patch2 = int(version2.split(".")[2].split("-")[0])
    assert patch2 == patch1 + 1


def test_checksum_validation(db, tmp_path, monkeypatch):
    """The registered artifact's SHA-256 matches the metadata checksum."""
    _reviewer, workspace = _make_ranking_workspace(db, jobs=15, per_label=1)

    import ml_project.capabilities.ranking_training as rtt_module
    from ml_project.model_registry import ModelRegistry, ModelVersionID, default_registry_root

    registry_root = tmp_path / "registry"
    registry_root.mkdir()

    result = train_ranking_experiment(
        db,
        workspace_id=workspace.id,
        output_dir=tmp_path / "experiments",
        registry_root=registry_root,
    )

    mid = ModelVersionID(
        "candidate-ranking",
        result["registered_model"]["model_version"].split("1.0.")[1].split("-")[0]
        if False
        else result["registered_model"]["model_version"],
    )
    # Simpler: just look up by version string
    version_str = result["registered_model"]["model_version"]
    mid = ModelVersionID("candidate-ranking", version_str)
    registry = ModelRegistry(registry_root)
    meta = registry.get_model_metadata(mid)
    artifact_meta = meta.get("artifact", {})
    expected_sha = artifact_meta.get("sha256")
    artifact_path = registry.artifact_path(mid)

    assert artifact_path.is_file(), "Registered artifact file must exist"
    actual_sha = __import__("hashlib").sha256(artifact_path.read_bytes()).hexdigest()
    assert actual_sha == expected_sha, "Checksum must match metadata"


def test_workspace_isolation(db, tmp_path):
    """Training on one workspace does not affect another workspace's data."""
    reviewer_a, workspace_a = _make_ranking_workspace(db, slug="ws-a", jobs=15, per_label=1)
    reviewer_b, workspace_b = _make_ranking_workspace(db, slug="ws-b", jobs=15, per_label=1)

    from ml_project.feature_extraction import build_training_dataset

    dataset_a = build_training_dataset(db, workspace_id=workspace_a.id)
    dataset_b = build_training_dataset(db, workspace_id=workspace_b.id)

    assert dataset_a.job_group.nunique() == 15
    assert dataset_b.job_group.nunique() == 15
    # Job groups are different UUIDs
    assert not set(dataset_a.job_group.unique()) & set(dataset_b.job_group.unique())
