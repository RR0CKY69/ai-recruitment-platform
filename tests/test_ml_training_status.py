"""Regression tests for the ML training dataset and model-status pipeline.

These cover the reported defect: after adding new jobs, candidates, and
assignments, the ML dashboard kept reporting frozen training counts ("8 jobs /
69 candidate-job pairs"). The tests prove that

- the *current* dataset picks up newly created eligible jobs and assignments,
- ineligible records stay excluded (no quality gate is weakened),
- workspace isolation is preserved,
- the reported dataset counts match the rows actually used for training,
- a successful retrain updates the metadata, and a failed run preserves the
  previous successful model and its metadata,
- the dashboard/catalog values come from the backend's current state, and
- removal of an assignment leaves the dataset without touching profiles.
"""

from __future__ import annotations

import json
from datetime import UTC
from pathlib import Path

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ml_project.capabilities import suitability
from ml_project.capabilities.catalog import _dataset_availability, build_catalog
from ml_project.capabilities.retraining import (
    MIN_TRAINING_JOB_GROUPS,
    MIN_TRAINING_PAIRS,
    RetrainingNotEligible,
    latest_successful_snapshot,
    retrain_suitability,
    training_eligibility,
)
from ml_project.feature_extraction import build_training_dataset
from ml_project.model_registry import ModelRegistry, ModelVersionID, create_experimental_snapshot
from ml_project.models import (
    Base,
    Candidate,
    CandidateSkill,
    EvaluationLabel,
    Job,
    JobCandidate,
    JobRequirement,
    User,
    Workspace,
    WorkspaceMember,
)
from ml_project.training_harness import dataset_fingerprint

# ---------------------------------------------------------------------------
# Fixtures / builders
# ---------------------------------------------------------------------------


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


def _make_workspace(session: Session, slug: str) -> tuple[User, Workspace]:
    user = User(
        email=f"{slug}@example.test",
        password_hash="p",
        full_name=f"Reviewer {slug}",
        is_active=True,
    )
    workspace = Workspace(name=slug, slug=slug)
    session.add_all([user, workspace])
    session.flush()
    session.add(WorkspaceMember(workspace_id=workspace.id, user_id=user.id, role="RECRUITER"))
    session.flush()
    return user, workspace


def _add_eligible_job(
    session: Session,
    workspace: Workspace,
    reviewer: User,
    *,
    index: int,
    per_label: int = 2,
    legacy: bool = True,
) -> Job:
    """Add one job with `per_label` reviewed pairs per relevance level (0/1/2)."""
    job = Job(
        workspace_id=workspace.id,
        legacy_job_id=f"J-{workspace.slug}-{index}" if legacy else None,
        title=f"Engineer {index}",
        description=f"Build python platforms number {index} with data pipelines",
        status="OPEN",
        minimum_experience_years=index % 4,
    )
    session.add(job)
    session.flush()
    session.add(
        JobRequirement(job_id=job.id, requirement_type="REQUIRED_SKILL", description="python")
    )
    for label in (0, 1, 2):
        for variant in range(per_label):
            candidate = Candidate(
                workspace_id=workspace.id,
                legacy_candidate_id=f"C-{workspace.slug}-{index}-{label}-{variant}"
                if legacy
                else None,
                full_name=f"Candidate {index}-{label}-{variant}",
                current_title=f"Engineer Level {label}",
                summary=f"Profile variant {label} with python data pipelines",
                experience_years=label + variant + 2,
                location="Remote",
            )
            session.add(candidate)
            session.flush()
            session.add(
                CandidateSkill(candidate_id=candidate.id, name="python", normalized_name="python")
            )
            _add_pair(session, workspace, job, candidate, reviewer, label=label)
    session.flush()
    return job


def _add_pair(
    session: Session,
    workspace: Workspace,
    job: Job,
    candidate: Candidate,
    reviewer: User,
    *,
    label: int | None,
    review_status: str = "REVIEWED",
) -> JobCandidate:
    association = JobCandidate(
        workspace_id=workspace.id, job_id=job.id, candidate_id=candidate.id
    )
    session.add(association)
    session.flush()
    if label is not None:
        session.add(
            EvaluationLabel(
                job_candidate_id=association.id,
                reviewer_id=reviewer.id,
                relevance_label=label,
                review_status=review_status,
            )
        )
        session.flush()
    return association


def _snapshot(
    db: Session, root: Path, dataset=None, version: str | None = None
) -> ModelRegistry:
    dataset = dataset if dataset is not None else build_training_dataset(db)
    workspace_ids = db.scalars(select(Workspace.id).limit(2)).all()
    workspace_id = workspace_ids[0] if len(workspace_ids) == 1 else None
    registry = ModelRegistry(root=root)
    create_experimental_snapshot(
        registry,
        ModelVersionID(suitability.MODEL_NAME, version or suitability.MODEL_VERSION),
        dataset,
        algorithm="random_forest",
        seed=42,
        experiment_id="test_snapshot",
        workspace_id=str(workspace_id) if workspace_id is not None else None,
        hyperparameters={"n_estimators": 10, "n_jobs": 1},
        macro_f1=0.5,
        balanced_accuracy=0.5,
    )
    return registry


def _seeded_workspace(db: Session, slug: str = "ml-status", jobs: int = 2):
    reviewer, workspace = _make_workspace(db, slug)
    for index in range(jobs):
        _add_eligible_job(db, workspace, reviewer, index=index)
    db.commit()
    return reviewer, workspace


def _facts(session: Session, workspace: Workspace) -> tuple[int, int, str]:
    dataset = build_training_dataset(session, workspace_id=workspace.id)
    return (
        len(dataset.target),
        int(dataset.job_group.nunique()),
        dataset_fingerprint(dataset, workspace_id=workspace.id),
    )


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------


def test_newly_created_eligible_job_is_recognized(db):
    """A job (and its reviewed pairs) created after the first build is picked up."""
    reviewer, workspace = _seeded_workspace(db)
    before = build_training_dataset(db, workspace_id=workspace.id)
    before_jobs = int(before.job_group.nunique())
    assert before_jobs == 2

    new_job = _add_eligible_job(db, workspace, reviewer, index=99)
    db.commit()

    after = build_training_dataset(db, workspace_id=workspace.id)
    assert int(after.job_group.nunique()) == before_jobs + 1
    assert str(new_job.id) in set(after.job_group)
    assert len(after.target) == len(before.target) + 6


def test_newly_created_candidate_job_assignment_is_recognized(db):
    """A newly reviewed assignment on an existing job enters the dataset."""
    reviewer, workspace = _seeded_workspace(db)
    job = db.scalar(select(Job).where(Job.workspace_id == workspace.id).limit(1))
    before = build_training_dataset(db, workspace_id=workspace.id)

    candidate = Candidate(
        workspace_id=workspace.id, full_name="Newly Reviewed", summary="python data pipelines"
    )
    db.add(candidate)
    db.flush()
    association = _add_pair(db, workspace, job, candidate, reviewer, label=2)
    db.commit()

    after = build_training_dataset(db, workspace_id=workspace.id)
    assert len(after.target) == len(before.target) + 1
    assert str(association.id) in set(after.pair_id)
    assert int(after.job_group.nunique()) == int(before.job_group.nunique())


def test_ineligible_records_remain_excluded(db):
    """Unreviewed, needs-review, and dashboard-test pairs never enter training."""
    from ml_project.dataset_cohorts import DASHBOARD_TEST_RECORDS

    reviewer, workspace = _seeded_workspace(db)
    job = db.scalar(select(Job).where(Job.workspace_id == workspace.id).limit(1))
    before = build_training_dataset(db, workspace_id=workspace.id)
    excluded_ids = set()

    unlabeled = Candidate(workspace_id=workspace.id, full_name="Unlabeled", summary="python")
    needs_review = Candidate(workspace_id=workspace.id, full_name="Pending", summary="python")
    db.add_all([unlabeled, needs_review])
    db.flush()
    excluded_ids.add(
        _add_pair(db, workspace, job, unlabeled, reviewer, label=None).id
    )
    excluded_ids.add(
        _add_pair(
            db,
            workspace,
            job,
            needs_review,
            reviewer,
            label=1,
            review_status="needs_human_review",
        ).id
    )

    # A dashboard-test candidate must never leak into the training frame.
    test_candidate_id = next(iter(DASHBOARD_TEST_RECORDS["candidates"]))
    test_candidate = Candidate(
        workspace_id=workspace.id,
        id=test_candidate_id,
        full_name="Dashboard Test Person",
        summary="python",
    )
    db.add(test_candidate)
    db.flush()
    excluded_ids.add(
        _add_pair(db, workspace, job, test_candidate, reviewer, label=2).id
    )
    db.commit()

    after = build_training_dataset(db, workspace_id=workspace.id)
    assert len(after.target) == len(before.target)
    assert excluded_ids.isdisjoint(set(after.pair_id))


def test_workspace_isolation_is_preserved(db):
    """One workspace's jobs, candidates, and pairs never leak into another's."""
    _reviewer_a, workspace_a = _seeded_workspace(db, slug="iso-a", jobs=2)
    _reviewer_b, workspace_b = _seeded_workspace(db, slug="iso-b", jobs=3)

    dataset_a = build_training_dataset(db, workspace_id=workspace_a.id)
    dataset_b = build_training_dataset(db, workspace_id=workspace_b.id)

    job_ids_a = {
        str(job_id)
        for job_id in db.scalars(select(Job.id).where(Job.workspace_id == workspace_a.id))
    }
    job_ids_b = {
        str(job_id)
        for job_id in db.scalars(select(Job.id).where(Job.workspace_id == workspace_b.id))
    }
    assert set(dataset_a.job_group) <= job_ids_a
    assert set(dataset_b.job_group) <= job_ids_b
    assert set(dataset_a.job_group).isdisjoint(set(dataset_b.job_group))
    assert len(dataset_a.target) == 12
    assert len(dataset_b.target) == 18


def test_removed_assignment_leaves_dataset_but_keeps_profile(db):
    """Removal drops the pair from the job dataset without deleting anything."""
    _reviewer, workspace = _seeded_workspace(db)
    before_pairs, before_jobs, _ = _facts(db, workspace)
    association = db.scalar(select(JobCandidate).where(JobCandidate.workspace_id == workspace.id))
    candidate_id = association.candidate_id
    from datetime import datetime

    association.removed_at = datetime.now(UTC)
    db.commit()

    after_pairs, after_jobs, _ = _facts(db, workspace)
    assert after_pairs == before_pairs - 1
    assert after_jobs == before_jobs
    assert db.get(Candidate, candidate_id) is not None
    label_still_stored = db.scalar(
        select(EvaluationLabel).where(EvaluationLabel.job_candidate_id == association.id)
    )
    assert label_still_stored is not None


# ---------------------------------------------------------------------------
# Status / dashboard values
# ---------------------------------------------------------------------------


def test_status_counts_match_rows_actually_used_for_training(db, tmp_path):
    """The reported eligible counts equal the rows a retrain would fit."""
    _reviewer, workspace = _seeded_workspace(db)
    registry_root = tmp_path / "registry"
    _snapshot(db, registry_root)

    dataset = build_training_dataset(db, workspace_id=workspace.id)
    info = _dataset_availability(db, workspace.id, registry_root)
    assert info["current"]["eligible_pairs"] == len(dataset.target)
    assert info["current"]["eligible_jobs"] == int(dataset.job_group.nunique())
    assert info["comparison"]["eligible_training_pairs"] == len(dataset.target)
    assert info["comparison"]["eligible_training_jobs"] == int(dataset.job_group.nunique())
    assert set(info["current"]["eligible_job_ids"]) == set(dataset.job_group)
    assert info["current"]["dataset_fingerprint"] == dataset_fingerprint(
        dataset, workspace_id=workspace.id
    )


def test_new_data_grows_current_counts_without_moving_training_snapshot(db, tmp_path):
    """Adding eligible data changes 'current' only; the snapshot stays frozen."""
    reviewer, workspace = _seeded_workspace(db)
    registry_root = tmp_path / "registry"
    _snapshot(db, registry_root)
    baseline = _dataset_availability(db, workspace.id, registry_root)
    trained_pairs = baseline["last_successful_training"]["rows_fitted"]
    trained_jobs = baseline["last_successful_training"]["jobs_in_training"]

    _add_eligible_job(db, workspace, reviewer, index=50)
    db.commit()

    updated = _dataset_availability(db, workspace.id, registry_root)
    assert updated["current"]["eligible_pairs"] == baseline["current"]["eligible_pairs"] + 6
    assert updated["current"]["eligible_jobs"] == baseline["current"]["eligible_jobs"] + 1
    # Historical training snapshot is history: untouched, and flagged as stale.
    assert updated["last_successful_training"]["rows_fitted"] == trained_pairs
    assert updated["last_successful_training"]["jobs_in_training"] == trained_jobs
    assert updated["dataset_changed_since_last_training"] is True
    assert updated["pairs_pending_next_training"] == 6
    assert updated["newly_eligible_pairs"] == 6
    assert updated["new_data_comparable"] is True
    assert updated["comparison"]["last_training_pairs"] == trained_pairs
    assert updated["comparison"]["last_training_jobs"] == trained_jobs
    assert updated["comparison"]["eligible_training_pairs"] == updated["current"]["eligible_pairs"]


def test_retraining_rejects_unchanged_dataset(db, tmp_path):
    _reviewer, workspace = _seeded_workspace(db)
    registry_root = tmp_path / "registry"
    _snapshot(db, registry_root)

    with pytest.raises(RetrainingNotEligible, match="has not changed"):
        retrain_suitability(
            db, workspace_id=workspace.id, registry_root=registry_root
        )


def test_retraining_requires_a_workspace_scope(db):
    with pytest.raises(RetrainingNotEligible, match="workspace_id is required"):
        retrain_suitability(db)


def test_catalog_dataset_section_reports_current_backend_state(db, tmp_path):
    import ml_project.model_registry as registry_module

    reviewer, workspace = _seeded_workspace(db)
    registry_root = tmp_path / "registry"
    _snapshot(db, registry_root)
    _add_eligible_job(db, workspace, reviewer, index=77)
    db.commit()

    original = registry_module.REGISTRY_DIR
    registry_module.REGISTRY_DIR = registry_root
    try:
        catalog = build_catalog(db, workspace.id, registry_root=registry_root)
    finally:
        registry_module.REGISTRY_DIR = original

    dataset_info = catalog["dataset"]
    expected_pairs, expected_jobs, expected_fingerprint = _facts(db, workspace)
    assert dataset_info["current"]["eligible_pairs"] == expected_pairs
    assert dataset_info["current"]["eligible_jobs"] == expected_jobs
    assert dataset_info["current"]["dataset_fingerprint"] == expected_fingerprint
    assert dataset_info["current"]["dataset_fingerprint"] != dataset_info[
        "last_successful_training"
    ]["dataset_fingerprint"]
    assert dataset_info["last_successful_training"]["rows_fitted"] < expected_pairs
    assert dataset_info["retraining"]["available"] is False
    assert dataset_info["retraining"]["training_supported"] is False
    assert dataset_info["retraining"]["is_automatic"] is False
    # Registry mirror agrees with the dataset section (no divergent counts).
    assert catalog["registry"]["dataset"]["eligible_pairs"] == expected_pairs
    assert catalog["registry"]["dataset"]["last_training_run_pairs"] == dataset_info[
        "last_successful_training"
    ]["rows_fitted"]
    assert catalog["registry"]["dataset"]["third_party_hardcoded_counts"] is False


def test_training_snapshot_metadata_is_workspace_scoped(db, tmp_path):
    _reviewer_a, workspace_a = _seeded_workspace(db, slug="scope-a")
    _reviewer_b, workspace_b = _seeded_workspace(db, slug="scope-b", jobs=3)
    dataset_a = build_training_dataset(db, workspace_id=workspace_a.id)
    registry_root = tmp_path / "registry"
    create_experimental_snapshot(
        ModelRegistry(root=registry_root),
        ModelVersionID(suitability.MODEL_NAME, suitability.MODEL_VERSION),
        dataset_a,
        algorithm="random_forest",
        seed=42,
        experiment_id="scope-a-training",
        workspace_id=str(workspace_a.id),
        hyperparameters={"n_estimators": 10, "n_jobs": 1},
        macro_f1=0.5,
        balanced_accuracy=0.5,
    )

    data_a = _dataset_availability(db, workspace_a.id, registry_root)
    data_b = _dataset_availability(db, workspace_b.id, registry_root)
    assert data_a["last_successful_training"]["experiment_id"] == "scope-a-training"
    assert data_b["last_successful_training"] is None
    assert data_b["has_successful_training"] is False


def test_retraining_uses_only_the_requested_workspace(db, tmp_path):
    _reviewer, workspace = _seeded_workspace(db, slug="retrain-scope")
    _seeded_workspace(db, slug="retrain-other", jobs=4)
    expected_pairs, expected_jobs, expected_fingerprint = _facts(db, workspace)
    before_counts = (
        db.scalar(select(func.count()).select_from(JobCandidate)),
        db.scalar(select(func.count()).select_from(EvaluationLabel)),
    )

    result = retrain_suitability(
        db,
        workspace_id=workspace.id,
        registry_root=tmp_path / "registry",
        reports_dir=tmp_path / "reports",
    )

    model_id = ModelVersionID(
        suitability.MODEL_NAME, result["model_version_id"].split("__")[1]
    )
    metadata = ModelRegistry(tmp_path / "registry").get_model_metadata(model_id)
    after_counts = (
        db.scalar(select(func.count()).select_from(JobCandidate)),
        db.scalar(select(func.count()).select_from(EvaluationLabel)),
    )
    assert result["eligibility"]["pairs"] == expected_pairs
    assert result["eligibility"]["job_groups"] == expected_jobs
    assert result["dataset_fingerprint"] == expected_fingerprint
    assert metadata["extra"]["workspace_id"] == str(workspace.id)
    assert after_counts == before_counts


def test_retraining_gate_still_requires_eligible_data(db):
    reviewer, workspace = _make_workspace(db, "gate")
    job = _add_eligible_job(db, workspace, reviewer, index=0)
    candidate = Candidate(workspace_id=workspace.id, full_name="Only", summary="python")
    db.add(candidate)
    db.flush()
    _add_pair(db, workspace, job, candidate, reviewer, label=None)
    db.commit()

    dataset = build_training_dataset(db, workspace_id=workspace.id)
    eligibility = training_eligibility(dataset)
    assert eligibility["eligible"] is False
    assert eligibility["minimums"] == {
        "pairs": MIN_TRAINING_PAIRS,
        "job_groups": MIN_TRAINING_JOB_GROUPS,
        "relevance_levels": 2,
    }
    with pytest.raises(RetrainingNotEligible):
        retrain_suitability(
            db, workspace_id=workspace.id, registry_root=Path("unused")
        )


# ---------------------------------------------------------------------------
# Retraining and metadata persistence
# ---------------------------------------------------------------------------


def test_successful_retrain_registers_new_version_with_new_counts(db, tmp_path):
    reviewer, workspace = _seeded_workspace(db)
    registry_root = tmp_path / "registry"
    _snapshot(db, registry_root)
    original = latest_successful_snapshot(registry_root)
    assert original["rows_fitted"] == 12

    _add_eligible_job(db, workspace, reviewer, index=5)
    db.commit()
    expected_pairs, expected_jobs, expected_fingerprint = _facts(db, workspace)

    result = retrain_suitability(
        db,
        workspace_id=workspace.id,
        registry_root=registry_root,
        experiment_id="retrain_test",
        reports_dir=tmp_path / "reports",
    )
    assert result["eligibility"]["eligible"] is True
    assert result["dataset_fingerprint"] == expected_fingerprint

    registry = ModelRegistry(registry_root)
    new_metadata = registry.get_model_metadata(
        ModelVersionID(suitability.MODEL_NAME, result["model_version_id"].split("__")[1])
    )
    assert new_metadata["extra"]["rows_fitted"] == expected_pairs
    assert new_metadata["extra"]["jobs_in_training"] == expected_jobs
    assert new_metadata["dataset_fingerprint"] == expected_fingerprint

    # The new run is reported as the latest successful training metadata and the
    # old snapshot is preserved (retraining never overwrites).
    updated = latest_successful_snapshot(registry_root)
    assert updated["rows_fitted"] == expected_pairs
    assert updated["jobs_in_training"] == expected_jobs
    assert updated["dataset_fingerprint"] == expected_fingerprint
    assert updated["metrics"]["macro_f1"] == new_metadata["metrics"]["macro_f1"]
    assert updated["is_active_inference_model"] is False
    assert updated["active_inference_model"]["version"] == suitability.MODEL_VERSION
    assert updated["active_inference_model"]["rows_fitted"] == 12
    assert registry.metadata_path(
        ModelVersionID(suitability.MODEL_NAME, suitability.MODEL_VERSION)
    ).is_file()


def test_failed_retrain_preserves_previous_successful_model(db, tmp_path, monkeypatch):
    reviewer, workspace = _seeded_workspace(db)
    registry_root = tmp_path / "registry"
    registry = _snapshot(db, registry_root)
    active_id = ModelVersionID(suitability.MODEL_NAME, suitability.MODEL_VERSION)
    before_metadata = json.loads(registry.metadata_path(active_id).read_text("utf-8"))
    before_artifact = registry.artifact_path(active_id).read_bytes()
    before_snapshot = latest_successful_snapshot(registry_root)
    _add_eligible_job(db, workspace, reviewer, index=50)
    db.commit()

    def _boom(*_args, **_kwargs):
        raise RuntimeError("training harness crashed")

    monkeypatch.setattr("ml_project.capabilities.retraining.run_experiment", _boom)
    with pytest.raises(RuntimeError, match="training harness crashed"):
        retrain_suitability(
            db,
            workspace_id=workspace.id,
            registry_root=registry_root,
            reports_dir=tmp_path / "reports",
        )

    after_metadata = json.loads(registry.metadata_path(active_id).read_text("utf-8"))
    assert after_metadata == before_metadata
    assert registry.artifact_path(active_id).read_bytes() == before_artifact
    assert latest_successful_snapshot(registry_root) == before_snapshot
    # No orphan registration was created for the failed run.
    assert [record["version"] for record in registry.list_models()] == [
        suitability.MODEL_VERSION
    ]


def test_ineligible_retrain_run_does_not_register_anything(db, tmp_path):
    _reviewer, workspace = _make_workspace(db, "empty-retrain")
    registry_root = tmp_path / "registry"
    ModelRegistry(registry_root).ensure_dirs()
    with pytest.raises(RetrainingNotEligible):
        retrain_suitability(db, workspace_id=workspace.id, registry_root=registry_root)
    assert ModelRegistry(registry_root).list_models() == []
    assert latest_successful_snapshot(registry_root) is None


def test_rejected_snapshot_is_never_reported_as_last_successful(db, tmp_path):
    _reviewer, _workspace = _seeded_workspace(db)
    registry_root = tmp_path / "registry"
    registry = _snapshot(db, registry_root)
    active_id = ModelVersionID(suitability.MODEL_NAME, suitability.MODEL_VERSION)
    registry.update_model_status(active_id, "rejected", note="quality gate failed")

    assert latest_successful_snapshot(registry_root) is None


def test_snapshot_with_corrupted_artifact_is_not_reported(db, tmp_path):
    _reviewer, _workspace = _seeded_workspace(db)
    registry_root = tmp_path / "registry"
    registry = _snapshot(db, registry_root)
    active_id = ModelVersionID(suitability.MODEL_NAME, suitability.MODEL_VERSION)
    registry.artifact_path(active_id).write_bytes(b"corrupted")

    assert latest_successful_snapshot(registry_root) is None
