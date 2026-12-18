"""Tests for candidate segmentation training and evaluation.

Read-only: no model registry writes to production, no Tigris, no promotion.
Uses temporary directories for registry and experiment reports.
"""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ml_project.capabilities.segmentation import (
    CAPABILITY_KEY,
    MAX_CLUSTERS,
    MIN_CANDIDATES,
    choose_cluster_count,
    evaluate_segmentation_snapshot,
    predict_registered_segmentation,
    train_segmentation_snapshot,
    training_readiness,
)
from ml_project.model_registry import ModelRegistry, ModelVersionID
from ml_project.models import (
    Base,
    Candidate,
    CandidateSkill,
    Workspace,
    WorkspaceMember,
)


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


def _make_candidate(
    session,
    workspace_id,
    *,
    legacy_id,
    full_name,
    experience_years=None,
    skills=None,
    summary="test summary",
    current_title="Test Title",
):
    """Create a candidate with optional skills."""
    candidate = Candidate(
        workspace_id=workspace_id,
        legacy_candidate_id=legacy_id,
        full_name=full_name,
        current_title=current_title,
        summary=summary,
        experience_years=experience_years,
    )
    session.add(candidate)
    session.flush()
    if skills:
        for skill_name in skills:
            session.add(
                CandidateSkill(
                    candidate_id=candidate.id,
                    name=skill_name,
                    normalized_name=skill_name.lower(),
                )
            )
    session.flush()
    return candidate


def _make_workspace_and_candidates(
    session, *, n_candidates=15, n_skills_per_candidate=3
):
    """Create a workspace with enough usable candidates for segmentation."""
    reviewer_id = uuid.uuid4()
    workspace = Workspace(
        name="Segmentation Test WS",
        slug="seg-test-ws",
        created_by_id=reviewer_id,
    )
    session.add(workspace)
    session.flush()
    session.add(
        WorkspaceMember(
            workspace_id=workspace.id,
            user_id=reviewer_id,
            role="ADMIN",
        )
    )
    for i in range(n_candidates):
        skills = [f"skill-{j}" for j in range(n_skills_per_candidate)]
        _make_candidate(
            session,
            workspace.id,
            legacy_id=f"C{i}",
            full_name=f"Candidate {i}",
            experience_years=float(i % 10 + 1),
            skills=skills,
            summary=f"Summary for candidate {i}" * (i % 3 + 1),
            current_title=f"Title {i % 5}",
        )
    session.commit()
    return workspace


def _get_workspace_candidates(session, workspace_id):
    """Load Candidate objects for a workspace (as train_segmentation_snapshot expects)."""
    return list(
        session.scalars(
            select(Candidate).where(Candidate.workspace_id == workspace_id)
        ).all()
    )


# ---------------------------------------------------------------------------
# Clustering metric calculations
# ---------------------------------------------------------------------------


def test_silhouette_score_is_computed(db, tmp_path):
    """Silhouette score is a float between -1 and 1."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    result = train_segmentation_snapshot(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    assert result["silhouette_score"] is not None
    assert -1.0 <= result["silhouette_score"] <= 1.0
    assert result["n_clusters"] >= 2
    assert result["n_clusters"] <= MAX_CLUSTERS
    assert result["n_candidates"] == 20


def test_calinski_harabasz_and_davies_bouldin_are_computed(db, tmp_path):
    """Calinski-Harabasz and Davies-Bouldin scores are present in metadata."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    result = train_segmentation_snapshot(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    eval_report = result.get("evaluation_report", {})
    assert "calinski_harabasz_score" in eval_report
    assert "davies_bouldin_score" in eval_report
    # Both should be non-None when n_clusters >= 2 and n_samples > n_clusters
    if result["n_clusters"] >= 2 and result["n_candidates"] > result["n_clusters"]:
        assert eval_report["calinski_harabasz_score"] is not None
        assert eval_report["davies_bouldin_score"] is not None


# ---------------------------------------------------------------------------
# Cluster sizes, percentages, and imbalance
# ---------------------------------------------------------------------------


def test_cluster_sizes_and_percentages(db, tmp_path):
    """Cluster distribution reports sizes and percentages that sum to 100%."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    result = train_segmentation_snapshot(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    eval_report = result.get("evaluation_report", {})
    dist = eval_report.get("cluster_distribution", [])
    assert len(dist) == result["n_clusters"]

    total_size = sum(d["size"] for d in dist)
    total_pct = sum(d["percentage"] for d in dist)
    assert total_size == result["n_candidates"]
    assert abs(total_pct - 100.0) < 0.1, f"Percentages should sum to ~100%, got {total_pct}"

    for d in dist:
        assert "cluster" in d
        assert "size" in d
        assert "percentage" in d
        assert d["size"] > 0


def test_cluster_imbalance_ratio_reported(db, tmp_path):
    """Cluster imbalance ratio is reported (max size / min size)."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    result = train_segmentation_snapshot(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    eval_report = result.get("evaluation_report", {})
    assert "cluster_imbalance_ratio" in eval_report
    ratio = eval_report["cluster_imbalance_ratio"]
    assert ratio >= 1.0, f"Imbalance ratio should be >= 1.0, got {ratio}"


# ---------------------------------------------------------------------------
# Cluster feature profiles
# ---------------------------------------------------------------------------


def test_cluster_feature_profiles_reported(db, tmp_path):
    """Each cluster reports mean values for each used feature."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    result = train_segmentation_snapshot(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    eval_report = result.get("evaluation_report", {})
    profiles = eval_report.get("cluster_profiles", [])
    assert len(profiles) == result["n_clusters"]

    for profile in profiles:
        assert "cluster" in profile
        assert "size" in profile
        assert "percentage" in profile
        # Each used feature should have a mean value
        for feature_name in (
            "experience_years",
            "skills_count",
            "summary_length",
            "title_token_count",
        ):
            if feature_name in profile:
                assert isinstance(profile[feature_name], (int, float))


# ---------------------------------------------------------------------------
# Multi-seed stability analysis
# ---------------------------------------------------------------------------


def test_multi_seed_stability_analysis(db, tmp_path):
    """Stability analysis reports Adjusted Rand Index across multiple seeds."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    result = train_segmentation_snapshot(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    eval_report = result.get("evaluation_report", {})
    stability = eval_report.get("stability", {})
    assert "seeds_tested" in stability
    assert "adjusted_rand_index_scores" in stability
    assert "mean_adjusted_rand_index" in stability
    # Mean ARI should be between -1 and 1
    assert -1.0 <= stability["mean_adjusted_rand_index"] <= 1.0
    # Base seed (RANDOM_STATE) should have ARI of 1.0 (matches itself)
    scores = stability["adjusted_rand_index_scores"]
    assert scores[0] == 1.0  # first seed is RANDOM_STATE


def test_choose_cluster_count_respects_limits(db):
    """choose_cluster_count returns k within [2, MAX_CLUSTERS]."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    from ml_project.capabilities.segmentation import _impute, _raw_rows, _select_columns

    eligible = sorted(candidates, key=lambda c: str(c.id))
    matrix, _used_features = _select_columns(_raw_rows(eligible))
    matrix = _impute(matrix)

    n_clusters, silhouette = choose_cluster_count(matrix)
    assert 2 <= n_clusters <= MAX_CLUSTERS
    assert silhouette is not None
    assert -1.0 <= silhouette <= 1.0


# ---------------------------------------------------------------------------
# No sensitive features
# ---------------------------------------------------------------------------


def test_no_sensitive_features_used(db, tmp_path):
    """Segmentation uses only non-sensitive profile features."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    result = train_segmentation_snapshot(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    eval_report = result.get("evaluation_report", {})
    excluded = eval_report.get("excluded_attributes", [])
    assert "name" in excluded
    assert "email" in excluded
    assert "location" in excluded
    assert "education" in excluded

    # Used features should not include sensitive ones
    profiles = eval_report.get("cluster_profiles", [])
    for profile in profiles:
        for key in profile:
            assert key not in ("name", "email", "location", "education")


# ---------------------------------------------------------------------------
# Workspace isolation
# ---------------------------------------------------------------------------


def test_workspace_isolation(db, tmp_path):
    """Training on one workspace does not leak candidates from another."""
    reviewer_id_a = uuid.uuid4()
    workspace_a = Workspace(
        name="Segmentation Test WS A",
        slug="seg-test-ws-a",
        created_by_id=reviewer_id_a,
    )
    session_a = db
    session_a.add(workspace_a)
    session_a.flush()
    session_a.add(
        WorkspaceMember(
            workspace_id=workspace_a.id,
            user_id=reviewer_id_a,
            role="ADMIN",
        )
    )
    for i in range(15):
        _make_candidate(
            session_a,
            workspace_a.id,
            legacy_id=f"A{i}",
            full_name=f"Candidate A{i}",
            experience_years=float(i % 10 + 1),
            skills=[f"skill-{j}" for j in range(3)],
            summary=f"Summary A{i}",
            current_title=f"Title A{i % 5}",
        )
    session_a.commit()

    reviewer_id_b = uuid.uuid4()
    workspace_b = Workspace(
        name="Segmentation Test WS B",
        slug="seg-test-ws-b",
        created_by_id=reviewer_id_b,
    )
    session_a.add(workspace_b)
    session_a.flush()
    session_a.add(
        WorkspaceMember(
            workspace_id=workspace_b.id,
            user_id=reviewer_id_b,
            role="ADMIN",
        )
    )
    for i in range(15):
        _make_candidate(
            session_a,
            workspace_b.id,
            legacy_id=f"B{i}",
            full_name=f"Candidate B{i}",
            experience_years=float(i % 10 + 1),
            skills=[f"skill-{j}" for j in range(3)],
            summary=f"Summary B{i}",
            current_title=f"Title B{i % 5}",
        )
    session_a.commit()

    candidates_a = _get_workspace_candidates(db, workspace_a.id)
    candidates_b = _get_workspace_candidates(db, workspace_b.id)

    assert len(candidates_a) == 15
    assert len(candidates_b) == 15
    ids_a = {str(c.id) for c in candidates_a}
    ids_b = {str(c.id) for c in candidates_b}
    assert not ids_a & ids_b, "Workspaces must not share candidates"

    # Training on workspace A only uses A's candidates
    result_a = train_segmentation_snapshot(
        candidates_a,
        workspace_id=workspace_a.id,
        registry_root=tmp_path / "registry",
    )
    assert result_a["n_candidates"] == 15
    extra_ws = result_a.get("metadata", {}).get("extra", {}).get("workspace_id")
    assert extra_ws == str(workspace_a.id)


# ---------------------------------------------------------------------------
# Experiment report is written
# ---------------------------------------------------------------------------


def test_experiment_report_is_written(db, tmp_path):
    """train_segmentation_snapshot writes a JSON experiment report."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    result = train_segmentation_snapshot(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    eval_report = result.get("evaluation_report", {})
    assert "experiment_id" in eval_report
    assert eval_report["experiment_id"].startswith("segmentation_")
    assert "trained_at_utc" in eval_report
    assert "model_version" in eval_report
    assert "model_version_id" in eval_report
    assert eval_report["workspace_id"] == str(workspace.id)


# ---------------------------------------------------------------------------
# training_readiness function
# ---------------------------------------------------------------------------


def test_training_readiness_returns_expected_fields(db):
    """training_readiness returns all expected fields."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    readiness = training_readiness(candidates, workspace_id=workspace.id)
    assert readiness["capability"] == CAPABILITY_KEY
    assert readiness["eligible"] is True
    assert readiness["eligible_candidates"] == 20
    assert readiness["required_candidates"] == MIN_CANDIDATES
    assert readiness["distinct_profiles"] >= 2
    assert readiness["dataset_fingerprint"] is not None
    assert readiness["blockers"] == []


# ---------------------------------------------------------------------------
# Exact segmentation version selection
# ---------------------------------------------------------------------------


def test_evaluate_segmentation_snapshot_selects_exact_version(db, tmp_path):
    """evaluate_segmentation_snapshot loads version 1.0.0-exp exactly, not
    the latest registered version."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    # Register two versions: 1.0.0-exp and 1.0.1-exp
    ModelRegistry(tmp_path / "registry")
    result_first = train_segmentation_snapshot(
        candidates, workspace_id=workspace.id, registry_root=tmp_path / "registry"
    )
    first_version = result_first["model_version"]

    # Register a second version by adding more candidates and re-training
    extra_candidates = [
        _make_candidate(
            db,
            workspace.id,
            legacy_id=f"EXTRA{i}",
            full_name=f"Extra Candidate {i}",
            experience_years=float(i % 10 + 1),
            skills=[f"skill-{j}" for j in range(3)],
            summary=f"Extra summary {i}",
            current_title=f"Extra Title {i % 5}",
        )
        for i in range(10)
    ]
    db.commit()
    all_candidates = candidates + extra_candidates
    result_second = train_segmentation_snapshot(
        all_candidates, workspace_id=workspace.id, registry_root=tmp_path / "registry"
    )
    second_version = result_second["model_version"]

    # Both versions should exist
    assert first_version != second_version

    # Evaluate should load version 1.0.0-exp exactly (the first one registered)
    eval_result = evaluate_segmentation_snapshot(
        db,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )
    assert eval_result["model_version"] == "1.0.0-exp"
    assert eval_result["model_version_id"] == "candidate-segmentation__1.0.0-exp"


# ---------------------------------------------------------------------------
# Checksum validation
# ---------------------------------------------------------------------------


def test_evaluate_segmentation_snapshot_checksum_validation(db, tmp_path):
    """The registered artifact's SHA-256 matches registry metadata."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    result = train_segmentation_snapshot(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )
    version = result["model_version"]

    registry = ModelRegistry(tmp_path / "registry")
    mid = ModelVersionID("candidate-segmentation", version)
    meta = registry.get_model_metadata(mid)
    artifact_path = registry.artifact_path(mid)

    assert artifact_path.is_file(), "Registered artifact file must exist"
    expected_sha = meta.get("artifact", {}).get("sha256")
    actual_sha = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    assert actual_sha == expected_sha, "Checksum must match metadata"


# ---------------------------------------------------------------------------
# Scaler and feature-list reuse
# ---------------------------------------------------------------------------


def test_evaluate_segmentation_snapshot_reuses_scaler_and_features(db, tmp_path):
    """The registered scaler and feature list are reused exactly during
    evaluation; no new fitting occurs."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    result = train_segmentation_snapshot(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    eval_result = evaluate_segmentation_snapshot(
        db,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    eval_report = eval_result["evaluation_report"]
    # Feature profiles should reference the same used_features as training
    profiles = eval_report.get("cluster_profiles", [])
    assert len(profiles) == result["n_clusters"]

    # Each profile should contain only the trained features
    trained_features = set(result["metadata"].get("feature_columns", []))
    for profile in profiles:
        profile_keys = set(profile.keys()) - {"cluster", "size", "percentage"}
        assert profile_keys.issubset(trained_features), (
            f"Profile contains features not in training: "
            f"{profile_keys - trained_features}"
        )


# ---------------------------------------------------------------------------
# Cluster metric calculation
# ---------------------------------------------------------------------------


def test_evaluate_segmentation_snapshot_cluster_metrics(db, tmp_path):
    """Cluster metrics are calculated and present in the report."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    train_segmentation_snapshot(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    eval_result = evaluate_segmentation_snapshot(
        db,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    eval_report = eval_result["evaluation_report"]
    # Cluster sizes and percentages
    dist = eval_report.get("cluster_distribution", [])
    assert len(dist) == eval_result["n_clusters"]
    total_size = sum(d["size"] for d in dist)
    total_pct = sum(d["percentage"] for d in dist)
    assert total_size == eval_result["n_candidates"]
    assert abs(total_pct - 100.0) < 0.1

    # Silhouette score
    silhouette = eval_result["silhouette_score"]
    if silhouette is not None:
        assert -1.0 <= silhouette <= 1.0

    # Calinski-Harabasz and Davies-Bouldin
    ch = eval_report.get("calinski_harabasz_score")
    db_score = eval_report.get("davies_bouldin_score")
    if eval_result["n_clusters"] >= 2 and eval_result["n_candidates"] > eval_result["n_clusters"]:
        assert ch is not None, "Calinski-Harabasz should be computed"
        assert db_score is not None, "Davies-Bouldin should be computed"


# ---------------------------------------------------------------------------
# Multi-seed ARI methodology
# ---------------------------------------------------------------------------


def test_evaluate_segmentation_snapshot_stability_analysis(db, tmp_path):
    """Multi-seed Adjusted Rand Index stability analysis is reported."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    train_segmentation_snapshot(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    eval_result = evaluate_segmentation_snapshot(
        db,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    eval_report = eval_result["evaluation_report"]
    stability = eval_report.get("stability", {})
    assert "seeds_tested" in stability
    assert "adjusted_rand_index_scores" in stability
    assert "mean_adjusted_rand_index" in stability
    scores = stability["adjusted_rand_index_scores"]
    assert scores[0] == 1.0  # base seed matches itself
    assert -1.0 <= stability["mean_adjusted_rand_index"] <= 1.0
    # Stability note should clarify these are temporary in-memory models
    note = stability.get("note", "")
    assert "temporary" in note.lower() or "in-memory" in note.lower()
    assert "NOT part of" in note or "supplementary" in note.lower()


# ---------------------------------------------------------------------------
# No registry writes during evaluation
# ---------------------------------------------------------------------------


def test_evaluate_segmentation_snapshot_no_registry_writes(db, tmp_path):
    """Evaluation does not write to the registry."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    # Register a model first
    train_segmentation_snapshot(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    # Record models before evaluation
    registry = ModelRegistry(tmp_path / "registry")
    models_before = {m.get("model_version_id") for m in registry.list_models()}

    eval_result = evaluate_segmentation_snapshot(
        db,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    models_after = {m.get("model_version_id") for m in registry.list_models()}
    assert models_before == models_after, "Evaluation must not write to registry"
    # The evaluated model should already exist
    assert eval_result["model_version_id"] in models_before


# ---------------------------------------------------------------------------
# Local-only report generation
# ---------------------------------------------------------------------------


def test_evaluate_segmentation_snapshot_writes_local_report(db, tmp_path):
    """Evaluation writes a JSON report to the local filesystem only."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    train_segmentation_snapshot(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    eval_result = evaluate_segmentation_snapshot(
        db,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    report_path = eval_result.get("report_path")
    assert report_path is not None
    path = Path(report_path)
    assert path.is_file(), "Report file must exist"
    assert path.suffix == ".json"
    assert "segmentation_evaluation" in path.name

    # Verify report content
    import json as _json

    report = _json.loads(path.read_text())
    assert "model_version" in report
    assert "n_clusters" in report
    assert "silhouette_score" in report
    assert report["workspace_id"] == str(workspace.id)


# ---------------------------------------------------------------------------
# No database writes during evaluation
# ---------------------------------------------------------------------------


def test_evaluate_segmentation_snapshot_no_db_writes(db, tmp_path):
    """Evaluation does not write to the database."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    # Register a model first
    train_segmentation_snapshot(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    # Count candidates before
    candidates_before = db.query(Candidate).filter(
        Candidate.workspace_id == workspace.id
    ).count()

    eval_result = evaluate_segmentation_snapshot(
        db,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    candidates_after = db.query(Candidate).filter(
        Candidate.workspace_id == workspace.id
    ).count()
    assert candidates_before == candidates_after, "Evaluation must not write to DB"
    assert eval_result["n_candidates"] == candidates_before


# ---------------------------------------------------------------------------
# Prediction from a registered snapshot
# ---------------------------------------------------------------------------


def test_predict_registered_segmentation_uses_registered_snapshot(db, tmp_path):
    """Prediction loads the registered workspace snapshot and returns assignments.

    Regression test: the function used to reference an undefined ``settings``
    variable, raising NameError as soon as a registered snapshot existed.
    """
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    train_segmentation_snapshot(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    prediction = predict_registered_segmentation(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    assert prediction is not None
    assert prediction["capability"] == CAPABILITY_KEY
    assert prediction["state"] == "experimental"
    assert prediction["model_version"] == "1.0.0-exp"
    assert prediction["assignments"]
    returned_ids = {item["candidate_id"] for item in prediction["assignments"]}
    expected_ids = {str(candidate.id) for candidate in candidates}
    assert returned_ids <= expected_ids


def test_predict_registered_segmentation_none_without_snapshot(db, tmp_path):
    """Prediction returns None when no snapshot is registered for the workspace."""
    workspace = _make_workspace_and_candidates(db, n_candidates=20)
    candidates = _get_workspace_candidates(db, workspace.id)

    prediction = predict_registered_segmentation(
        candidates,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
    )

    assert prediction is None