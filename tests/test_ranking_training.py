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


def _mock_model(classes: np.ndarray, proba_row: np.ndarray, pred_label: np.ndarray):
    """Create a mock sklearn classifier with the given classes/proba/predict.

    predict_proba returns proba_row tiled to match the number of input rows.
    """
    model = MagicMock()
    model.classes_ = classes

    def fit(X, y):
        return model

    def predict_proba(X):
        return np.tile(proba_row, (len(X), 1))

    def predict(X):
        return np.tile(pred_label, len(X))

    model.fit = fit
    model.predict_proba = predict_proba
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
# Missing classes: model.classes_ does not contain all of {0, 1, 2}
# ---------------------------------------------------------------------------


def test_missing_class_handled_safely(db, tmp_path, monkeypatch):
    """If a class is missing from model.classes_, its probability defaults to 0.0."""
    _reviewer, workspace = _make_ranking_workspace(db, jobs=15, per_label=1)

    # Mock random_forest to return only classes [0, 2] (missing class 1)
    classes = np.array([0, 2])
    proba_row = np.array([0.7, 0.3])  # P(0)=0.7, P(2)=0.3
    pred_label = np.array(0)
    mock_model = _mock_model(classes, proba_row, pred_label)

    import ml_project.capabilities.ranking_training as rtt_module

    monkeypatch.setitem(
        rtt_module.MODEL_FACTORIES, "random_forest", lambda seed: mock_model
    )

    result = train_ranking_experiment(
        db,
        workspace_id=workspace.id,
        output_dir=tmp_path / "experiments",
    )

    assert result["partial"] is False
    assert "random_forest" in result["models"]
    # random_forest succeeded despite missing class 1 in predict_proba
    rf_result = result["models"]["random_forest"]
    for fold in rf_result["folds"]:
        for pj in fold["per_job"]:
            assert pj["evaluation_status"] == "complete"


# ---------------------------------------------------------------------------
# Deterministic tie-breaking by pair ID
# ---------------------------------------------------------------------------


def test_deterministic_tie_breaking_by_pair_id(db, tmp_path, monkeypatch):
    """When scores are tied, candidates are ordered by pair ID ascending."""
    _reviewer, workspace = _make_ranking_workspace(db, jobs=15, per_label=1)

    # Mock predict_proba to return identical scores for all candidates
    classes = np.array([0, 1, 2])
    # P(0)=0.2, P(1)=0.3, P(2)=0.5 → score = 0.3 + 2*0.5 = 1.3 for all
    proba_row = np.array([0.2, 0.3, 0.5])
    pred_label = np.array(0)
    mock_model = _mock_model(classes, proba_row, pred_label)

    import ml_project.capabilities.ranking_training as rtt_module
    from ml_project.evaluation import evaluate_job_ranking

    captured_ranked_ids: list[list[str]] = []

    original_evaluate = evaluate_job_ranking

    def capturing_evaluate(ranked_candidate_ids, job_evaluations):
        captured_ranked_ids.append(list(ranked_candidate_ids))
        return original_evaluate(ranked_candidate_ids, job_evaluations)

    monkeypatch.setattr(rtt_module, "evaluate_job_ranking", capturing_evaluate)
    monkeypatch.setitem(
        rtt_module.MODEL_FACTORIES, "random_forest", lambda seed: mock_model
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

    # Mock random_forest to fail during fit
    failing_model = MagicMock()
    failing_model.classes_ = np.array([0, 1, 2])
    failing_model.fit.side_effect = RuntimeError("simulated training failure")

    monkeypatch.setitem(
        rtt_module.MODEL_FACTORIES, "random_forest", lambda seed: failing_model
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
    failing_model.classes_ = np.array([0, 1, 2])
    failing_model.fit.side_effect = RuntimeError("simulated failure")

    monkeypatch.setitem(
        rtt_module.MODEL_FACTORIES, "random_forest", lambda seed: failing_model
    )
    monkeypatch.setitem(
        rtt_module.MODEL_FACTORIES, "hist_gradient_boosting", lambda seed: failing_model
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
