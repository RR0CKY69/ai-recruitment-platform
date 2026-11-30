"""Phase 1.11 — canonical pair identity regression tests.

Proves that legacy-less associations are never collapsed into a single
`(None, None)` key, that UUID-native pairs remain individually identifiable,
and that all prior guarantees (conflict exclusion, dashboard-test handling,
original-dataset mappings, no duplicate exports) still hold.
"""

from __future__ import annotations

from uuid import UUID, uuid4

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ml_project.canonical_labels import (
    load_database_labels,
    reconcile,
)
from ml_project.cohort_metrics import cohort_metrics
from ml_project.dataset_cohorts import DASHBOARD_TEST_RECORDS
from ml_project.models import (
    Base,
    Candidate,
    EvaluationLabel,
    Job,
    JobCandidate,
    User,
    Workspace,
    WorkspaceMember,
)

TEST_JOB = UUID("21f410a9-487e-43dd-84f0-c99ac0b5e29f")
TEST_CANDIDATE = UUID("a6394dda-c6cf-4233-97b0-6d66423abbcf")
TEST_ASSOCIATION = UUID("07adbfcd-f3ed-4679-a33f-6470a0d98f5a")


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = Session(engine, expire_on_commit=False)
    yield session
    session.close()
    engine.dispose()


def _seed_workspace(session: Session, slug: str = "ws-one"):
    reviewer = User(
        email=f"{slug}-reviewer@example.test",
        password_hash="never-return-this",
        full_name="Reviewer One",
        is_active=True,
    )
    workspace = Workspace(name="WS", slug=slug)
    session.add_all([reviewer, workspace])
    session.flush()
    session.add(WorkspaceMember(workspace_id=workspace.id, user_id=reviewer.id, role="RECRUITER"))
    session.flush()
    return reviewer, workspace


def _label(db, association, reviewer, value):
    db.add(
        EvaluationLabel(
            job_candidate_id=association.id,
            reviewer_id=reviewer.id,
            relevance_label=value,
            review_status="REVIEWED",
        )
    )
    db.flush()


def _make_pair(db, workspace, legacy_job, legacy_candidate, value, reviewer,
               force_job_uuid=None, force_candidate_uuid=None):
    job = Job(
        id=force_job_uuid or uuid4(),
        workspace_id=workspace.id,
        legacy_job_id=legacy_job,
        title=f"Job {legacy_job or uuid4()}",
        status="OPEN",
    )
    candidate = Candidate(
        id=force_candidate_uuid or uuid4(),
        workspace_id=workspace.id,
        legacy_candidate_id=legacy_candidate,
        full_name=f"Candidate {legacy_candidate or uuid4()}",
    )
    db.add_all([job, candidate])
    db.flush()
    association = JobCandidate(
        workspace_id=workspace.id, job_id=job.id, candidate_id=candidate.id
    )
    db.add(association)
    db.flush()
    _label(db, association, reviewer, value)
    return association


def test_regression_two_legacy_less_pairs_never_merge(db):
    """Original (None, None) collision: two legacy-less pairs with different
    labels must produce two distinct canonical rows, never one merged row."""
    reviewer, workspace = _seed_workspace(db)
    _make_pair(db, workspace, None, None, 2, reviewer, force_job_uuid=TEST_JOB,
               force_candidate_uuid=TEST_CANDIDATE)
    other = _make_pair(db, workspace, None, None, 0, reviewer)
    db.commit()

    entries = load_database_labels(db)
    assert len(entries) == 2  # was 1 before the Phase 1.11 identity fix

    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.mkdtemp())
    pd.DataFrame(
        columns=["job_id", "candidate_id", "relevance_label", "label_review_status"]
    ).to_csv(tmp / "evaluation.csv", index=False)
    canonical, report = reconcile(tmp, db)
    assert len(canonical) == 2
    labels = sorted(canonical["relevance_label"])
    assert labels == [0, 2]  # each pair keeps its own label value
    assert report.conflicts == 0  # different labels on DIFFERENT pairs are not conflicts


def test_ten_legacy_less_associations_remain_ten_pairs(db):
    reviewer, workspace = _seed_workspace(db)
    values = [2, 1, 0, 2, 1, 0, 1, 0, 0, 2]
    for i, v in enumerate(values):
        _make_pair(db, workspace, None, None, v, reviewer)
    db.commit()

    entries = load_database_labels(db)
    assert len(entries) == 10
    assert all(not e["has_legacy_mapping"] for e in entries)

    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.mkdtemp())
    pd.DataFrame(
        columns=["job_id", "candidate_id", "relevance_label", "label_review_status"]
    ).to_csv(tmp / "evaluation.csv", index=False)
    canonical, report = reconcile(tmp, db)
    assert len(canonical) == 10
    assert report.unmapped_pairs == 10
    assert report.verified_labels == 10
    # Labels preserved individually, not averaged / first-sorted across a pile.
    assert sorted(canonical["relevance_label"]) == sorted(values)


def test_production_records_exported_with_uuid_keys(db):
    reviewer, workspace = _seed_workspace(db)
    prod = _make_pair(db, workspace, None, None, 1, reviewer)
    db.commit()
    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.mkdtemp())
    pd.DataFrame(
        columns=["job_id", "candidate_id", "relevance_label", "label_review_status"]
    ).to_csv(tmp / "evaluation.csv", index=False)
    canonical, report = reconcile(tmp, db)
    assert len(canonical) == 1
    row = canonical.iloc[0]
    assert row["job_id"] == str(prod.job_id)
    assert row["candidate_id"] == str(prod.candidate_id)
    assert row["relevance_label"] == 1
    assert row["label_source"] == "database"
    assert row["reconciliation_status"] == "unmapped"
    summary = __import__("ml_project.canonical_labels", fromlist=["export_canonical_dataset"]).export_canonical_dataset(
        canonical, tmp / "ml" / "canonical.csv"
    )
    assert summary["rows_exported"] == 1


def test_original_dataset_records_retain_legacy_mappings(db):
    reviewer, workspace = _seed_workspace(db)
    pair = _make_pair(db, workspace, "J001", "C001", 2, reviewer)
    db.commit()
    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.mkdtemp())
    pd.DataFrame(
        [
            {"job_id": "J001", "candidate_id": "C001", "relevance_label": 2,
             "label_review_status": "reviewed"},
        ]
    ).to_csv(tmp / "evaluation.csv", index=False)
    entries = load_database_labels(db)
    assert entries[0]["job_id"] == "J001"
    assert entries[0]["candidate_id"] == "C001"
    assert entries[0]["has_legacy_mapping"] is True
    canonical, report = reconcile(tmp, db)
    assert report.conflicts == 0
    assert report.matched_labels == 1
    assert canonical.iloc[0]["reconciliation_status"] == "matched"


def test_conflicted_legacy_pair_still_excluded(db):
    reviewer, workspace = _seed_workspace(db)
    _make_pair(db, workspace, "J005", "C012", 1, reviewer)
    db.commit()
    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.mkdtemp())
    pd.DataFrame(
        [
            {"job_id": "J005", "candidate_id": "C012", "relevance_label": 0,
             "label_review_status": "reviewed"},  # stale CSV -> conflict
        ]
    ).to_csv(tmp / "evaluation.csv", index=False)
    canonical, report = reconcile(tmp, db)
    assert report.conflicts == 1
    assert len(canonical) == 0


def test_no_duplicate_pairs_exported(db):
    reviewer, workspace = _seed_workspace(db)
    _make_pair(db, workspace, "J001", "C001", 2, reviewer)
    _make_pair(db, workspace, None, None, 1, reviewer)
    _make_pair(db, workspace, None, None, 0, reviewer)
    db.commit()
    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.mkdtemp())
    pd.DataFrame(
        columns=["job_id", "candidate_id", "relevance_label", "label_review_status"]
    ).to_csv(tmp / "evaluation.csv", index=False)
    canonical, report = reconcile(tmp, db)
    assert canonical.duplicated(["job_id", "candidate_id"]).sum() == 0
    assert len(canonical) == 3


def test_dashboard_test_exclusion_still_works(db):
    reviewer, workspace = _seed_workspace(db)
    _make_pair(db, workspace, None, None, 2, reviewer,
               force_job_uuid=TEST_JOB, force_candidate_uuid=TEST_CANDIDATE)
    prod = _make_pair(db, workspace, None, None, 1, reviewer)
    db.commit()
    assert TEST_ASSOCIATION is not None
    assert DASHBOARD_TEST_RECORDS["job_candidates"] == {TEST_ASSOCIATION}
    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.mkdtemp())
    pd.DataFrame(
        columns=["job_id", "candidate_id", "relevance_label", "label_review_status"]
    ).to_csv(tmp / "evaluation.csv", index=False)
    canonical, report = reconcile(tmp, db)
    result = cohort_metrics(canonical, report, db)
    assert result["cohorts"]["dashboard_test"]["unique_pairs"] == 1
    assert result["cohorts"]["production_collection"]["unique_pairs"] == 1
    assert result["test_pair_excluded_from_training"] is True
    # Training view drops exactly the test job.
    training = canonical[~canonical["job_id"].isin({str(TEST_JOB)})]
    assert len(training) == 1
    assert training.iloc[0]["job_id"] == str(prod.job_id)


def test_cohort_totals_reconcile_with_overall_totals(db, tmp_path):
    reviewer, workspace = _seed_workspace(db)
    job = Job(id=uuid4(), workspace_id=workspace.id, legacy_job_id="J001",
              title="Job J001", status="OPEN")
    db.add(job)
    c1 = Candidate(id=uuid4(), workspace_id=workspace.id, legacy_candidate_id="C001",
                   full_name="Candidate C001")
    c2 = Candidate(id=uuid4(), workspace_id=workspace.id, legacy_candidate_id="C002",
                   full_name="Candidate C002")
    db.add_all([c1, c2])
    db.flush()
    p1 = JobCandidate(workspace_id=workspace.id, job_id=job.id, candidate_id=c1.id)
    p2 = JobCandidate(workspace_id=workspace.id, job_id=job.id, candidate_id=c2.id)
    db.add_all([p1, p2])
    db.flush()
    _label(db, p1, reviewer, 2)
    _label(db, p2, reviewer, 0)
    _make_pair(db, workspace, None, None, 2, reviewer,
               force_job_uuid=TEST_JOB, force_candidate_uuid=TEST_CANDIDATE)
    _make_pair(db, workspace, None, None, 1, reviewer)
    db.commit()
    pd.DataFrame(
        [
            {"job_id": "J001", "candidate_id": "C001", "relevance_label": 2,
             "label_review_status": "reviewed"},
            {"job_id": "J001", "candidate_id": "C002", "relevance_label": 0,
             "label_review_status": "reviewed"},
        ]
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    canonical, report = reconcile(tmp_path, db)
    result = cohort_metrics(canonical, report, db)
    cohorts = result["cohorts"]

    total_pairs = sum(c["unique_pairs"] for c in cohorts.values())
    total_labels = sum(
        sum(c["label_distribution"].values()) for c in cohorts.values()
    )
    assert total_pairs == 4 == len(canonical)
    assert total_labels == 4 == report.verified_labels
    assert total_pairs == report.total_pairs
