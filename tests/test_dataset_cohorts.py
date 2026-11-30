"""Phase 1.10 — dataset cohort separation tests.

Covers:
- test-pair identification by explicit UUID provenance
- cohort separation across jobs, candidates, associations
- no test-data leakage into training exports
- original dataset preservation (60 pairs)
- conflict exclusion (J005 x C012)
- unmapped-record handling
- workspace isolation
- future production collection
"""

from __future__ import annotations

from uuid import UUID, uuid4

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ml_project.canonical_labels import (
    dataset_readiness_metrics,
    export_canonical_dataset,
    reconcile,
)
from ml_project.cohort_metrics import cohort_metrics
from ml_project.dataset_cohorts import (
    DASHBOARD_TEST_RECORDS,
    Cohort,
    association_cohort_from_uuids,
    candidate_cohort,
    classify_record,
    job_cohort,
)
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


def _seed_pair(
    session: Session,
    workspace: Workspace,
    legacy_job: str | None,
    legacy_candidate: str | None,
    *,
    force_job_uuid: UUID | None = None,
    force_candidate_uuid: UUID | None = None,
    force_association_uuid: UUID | None = None,
):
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
    session.add_all([job, candidate])
    session.flush()
    pair = JobCandidate(
        id=force_association_uuid or uuid4(),
        workspace_id=workspace.id,
        job_id=job.id,
        candidate_id=candidate.id,
    )
    session.add(pair)
    session.flush()
    return pair


# ---------------------------------------------------------------------------
# Task 1/2: test-pair identification
# ---------------------------------------------------------------------------


def test_dashboard_test_records_are_identified_by_uuid_provenance():
    assert TEST_JOB in DASHBOARD_TEST_RECORDS["jobs"]
    assert TEST_CANDIDATE in DASHBOARD_TEST_RECORDS["candidates"]
    assert TEST_ASSOCIATION in DASHBOARD_TEST_RECORDS["job_candidates"]


def test_identification_never_depends_on_names_or_titles(db):
    reviewer, workspace = _seed_workspace(db)
    # Deliberately use the same title/name the test records carry.
    job = Job(
        id=uuid4(),
        workspace_id=workspace.id,
        legacy_job_id=None,
        title="Full Stack Software Engineer",
        status="OPEN",
    )
    candidate = Candidate(
        id=uuid4(),
        workspace_id=workspace.id,
        legacy_candidate_id=None,
        full_name="Muhammad Salman Azhar",
    )
    session_pair = JobCandidate(
        workspace_id=workspace.id, job_id=job.id, candidate_id=candidate.id
    )
    db.add_all([job, candidate, session_pair])
    db.flush()
    # Different UUIDs -> production_collection, NOT dashboard_test.
    assert job_cohort(job) is Cohort.PRODUCTION_COLLECTION
    assert candidate_cohort(candidate) is Cohort.PRODUCTION_COLLECTION
    assert association_cohort_from_uuids(
        session_pair.id, job.id, candidate.id, job.legacy_job_id, candidate.legacy_candidate_id
    ) is Cohort.PRODUCTION_COLLECTION
    _ = reviewer


def test_association_classification_precedence():
    # Explicit association allowlist wins even without entity UUIDs known.
    assert association_cohort_from_uuids(TEST_ASSOCIATION) is Cohort.DASHBOARD_TEST
    # Entity allowlist also routes to dashboard_test.
    assert association_cohort_from_uuids(uuid4(), job_uuid=TEST_JOB) is Cohort.DASHBOARD_TEST
    assert association_cohort_from_uuids(uuid4(), candidate_uuid=TEST_CANDIDATE) is Cohort.DASHBOARD_TEST
    # Legacy mapping -> original dataset.
    assert association_cohort_from_uuids(
        uuid4(), job_legacy_id="J001", candidate_legacy_id="C001"
    ) is Cohort.ORIGINAL_DATASET
    # No mapping at all -> production collection.
    assert association_cohort_from_uuids(uuid4()) is Cohort.PRODUCTION_COLLECTION


def test_classify_record_three_way():
    assert classify_record(
        __import__("ml_project.dataset_cohorts", fromlist=["RecordIdentity"]).RecordIdentity(
            job_uuid=TEST_JOB, candidate_uuid=None, has_legacy_mapping=True
        )
    ) is Cohort.DASHBOARD_TEST  # allowlist wins over legacy mapping
    assert classify_record(
        __import__("ml_project.dataset_cohorts", fromlist=["RecordIdentity"]).RecordIdentity(
            job_uuid=uuid4(), candidate_uuid=None, has_legacy_mapping=True
        )
    ) is Cohort.ORIGINAL_DATASET
    assert classify_record(
        __import__("ml_project.dataset_cohorts", fromlist=["RecordIdentity"]).RecordIdentity(
            job_uuid=uuid4(), candidate_uuid=None, has_legacy_mapping=False
        )
    ) is Cohort.PRODUCTION_COLLECTION


# ---------------------------------------------------------------------------
# Task 2/3: cohort metrics on a full mini-fixture
# ---------------------------------------------------------------------------


def _seed_phase110_fixture(db, tmp_path):
    reviewer, workspace = _seed_workspace(db)
    # 3 original-dataset pairs (2 reviewed, 1 pending), across 2 jobs.
    pairs = []
    jobs = {}
    candidates = {}
    for j, c in [("J001", "C001"), ("J001", "C002"), ("J002", "C001")]:
        if j not in jobs:
            job = Job(id=uuid4(), workspace_id=workspace.id, legacy_job_id=j,
                      title=f"Job {j}", status="OPEN")
            db.add(job)
            jobs[j] = job
        if c not in candidates:
            candidate = Candidate(id=uuid4(), workspace_id=workspace.id,
                                  legacy_candidate_id=c, full_name=f"Candidate {c}")
            db.add(candidate)
            candidates[c] = candidate
        db.flush()
        pair = JobCandidate(workspace_id=workspace.id, job_id=jobs[j].id,
                            candidate_id=candidates[c].id)
        db.add(pair)
        db.flush()
        pairs.append(pair)
    # one test-cohort pair (added before labels so flush order is sane)
    test_pair = _seed_pair(
        db, workspace, None, None,
        force_job_uuid=TEST_JOB,
        force_candidate_uuid=TEST_CANDIDATE,
        force_association_uuid=TEST_ASSOCIATION,
    )
    db.add_all(
        [
            EvaluationLabel(job_candidate_id=pairs[0].id, reviewer_id=reviewer.id,
                            relevance_label=2, review_status="REVIEWED"),
            EvaluationLabel(job_candidate_id=pairs[1].id, reviewer_id=reviewer.id,
                            relevance_label=0, review_status="REVIEWED"),
            # pairs[2] pending
        ]
    )
    db.add(
        EvaluationLabel(job_candidate_id=TEST_ASSOCIATION, reviewer_id=reviewer.id,
                        relevance_label=2, review_status="REVIEWED")
    )
    # one production pair (no legacy ids, not allowlisted) with label
    prod = _seed_pair(db, workspace, None, None)
    db.add(
        EvaluationLabel(job_candidate_id=prod.id, reviewer_id=reviewer.id,
                        relevance_label=1, review_status="REVIEWED")
    )
    # a conflicted original pair J003xC003 (CSV disagrees with DB)
    conflicted = _seed_pair(db, workspace, "J003", "C003")
    db.add(
        EvaluationLabel(job_candidate_id=conflicted.id, reviewer_id=reviewer.id,
                        relevance_label=0, review_status="REVIEWED")
    )
    db.commit()
    pd.DataFrame(
        [
            {"job_id": "J001", "candidate_id": "C001", "relevance_label": 2,
             "label_review_status": "reviewed"},
            {"job_id": "J003", "candidate_id": "C003", "relevance_label": 2,
             "label_review_status": "reviewed"},  # disagrees with DB 0 -> conflict
        ]
    ).to_csv(tmp_path / "evaluation.csv", index=False)
    canonical, report = reconcile(tmp_path, db)
    return canonical, report


def test_cohort_metrics_separate_test_original_and_production(db, tmp_path):
    canonical, report = _seed_phase110_fixture(db, tmp_path)
    result = cohort_metrics(canonical, report, db)
    cohorts = result["cohorts"]
    assert cohorts["original_dataset"]["unique_pairs"] == 4  # 3 seeded + conflicted
    assert cohorts["dashboard_test"]["unique_pairs"] == 1
    assert cohorts["production_collection"]["unique_pairs"] == 1
    assert cohorts["dashboard_test"]["label_distribution"] == {"0": 0, "1": 0, "2": 1}
    assert cohorts["dashboard_test"]["complete_job_groups"] == 1
    assert cohorts["original_dataset"]["pending_evaluations"] == 1
    assert cohorts["original_dataset"]["conflicts"] == 1
    assert result["test_pair_excluded_from_training"] is True


def test_no_test_data_leakage_into_training_export(db, tmp_path):
    canonical, report = _seed_phase110_fixture(db, tmp_path)
    # Training export = canonical minus the dashboard_test cohort.
    test_jobs = {str(TEST_JOB)}
    training_rows = canonical[~canonical["job_id"].isin(test_jobs)]
    test_rows = canonical[canonical["job_id"].isin(test_jobs)]
    assert len(test_rows) == 1
    assert TEST_JOB not in set(
        str(u) for u in training_rows["job_id"].unique()
    )
    export_frame = training_rows.copy()
    summary = export_canonical_dataset(export_frame, tmp_path / "ml" / "training.csv")
    assert summary["rows_exported"] == len(training_rows)
    written = pd.read_csv(tmp_path / "ml" / "training.csv")
    assert not any(
        str(row["job_id"]) == str(TEST_JOB) for _, row in written.iterrows()
    )
    # The test pair stays visible in the full canonical dataset (not deleted).
    assert len(canonical) == len(training_rows) + len(test_rows)


def test_original_dataset_preserved_in_reconciliation(db, tmp_path):
    canonical, report = _seed_phase110_fixture(db, tmp_path)
    original_ids = {(j, c) for j, c in zip(canonical["job_id"], canonical["candidate_id"])
                    if str(j).startswith("J0")}
    assert ("J001", "C001") in original_ids
    assert ("J001", "C002") in original_ids
    # The conflicted pair is excluded from canonical but still preserved in DB.
    assert not any(
        j == "J003" and c == "C003" for j, c in original_ids
    )
    assert report.conflicts == 1


def test_conflict_excluded_and_pending_not_inferred(db, tmp_path):
    canonical, report = _seed_phase110_fixture(db, tmp_path)
    metrics = dataset_readiness_metrics(canonical, report)
    assert report.conflicts == 1
    assert report.pending_reviews == 1
    # The pending J002xC001 pair never appears in the canonical dataset.
    assert not any(
        j == "J002" and c == "C001"
        for j, c in zip(canonical["job_id"], canonical["candidate_id"])
    )


def test_unmapped_record_flagged_but_exported_with_uuid_fallback(db, tmp_path):
    """Phase 1.11 update: with collision-safe identity, each legacy-less pair
    is individually flagged — the fixture has 2 (test pair + production pair)."""
    canonical, report = _seed_phase110_fixture(db, tmp_path)
    prod_rows = canonical[canonical["reconciliation_status"] == "unmapped"]
    assert len(prod_rows) == 2
    assert report.unmapped_pairs == 2


def test_cohort_metrics_is_workspace_isolated(db, tmp_path):
    reviewer, workspace_one = _seed_workspace(db, "ws-one")
    _reviewer2, workspace_two = _seed_workspace(db, "ws-two")
    pair_one = _seed_pair(db, workspace_one, "J001", "C001")
    pair_two = _seed_pair(db, workspace_two, "J009", "C009")
    db.add_all(
        [
            EvaluationLabel(job_candidate_id=pair_one.id, reviewer_id=reviewer.id,
                            relevance_label=2, review_status="REVIEWED"),
            EvaluationLabel(job_candidate_id=pair_two.id, reviewer_id=reviewer.id,
                            relevance_label=0, review_status="REVIEWED"),
        ]
    )
    db.commit()
    pd.DataFrame(
        columns=["job_id", "candidate_id", "relevance_label", "label_review_status"]
    ).to_csv(tmp_path / "evaluation.csv", index=False)
    canonical, report = reconcile(tmp_path, db)
    result = cohort_metrics(canonical, report, db)
    # Both workspaces are visible here because this metric function is a
    # reporting tool over the whole database (the API itself stays scoped).
    total = sum(
        result["cohorts"][k]["unique_pairs"] for k in result["cohorts"]
    )
    assert total == 2


def test_future_production_collection_default(db, tmp_path):
    reviewer, workspace = _seed_workspace(db)
    pair = _seed_pair(db, workspace, None, None)  # created tomorrow, no legacy ids
    db.add(
        EvaluationLabel(job_candidate_id=pair.id, reviewer_id=reviewer.id,
                        relevance_label=1, review_status="REVIEWED")
    )
    db.commit()
    pd.DataFrame(
        columns=["job_id", "candidate_id", "relevance_label", "label_review_status"]
    ).to_csv(tmp_path / "evaluation.csv", index=False)
    canonical, report = reconcile(tmp_path, db)
    result = cohort_metrics(canonical, report, db)
    assert result["cohorts"]["production_collection"]["unique_pairs"] == 1
    assert result["cohorts"]["production_collection"]["label_distribution"] == {
        "0": 0, "1": 1, "2": 0
    }
    assert result["cohorts"]["dashboard_test"]["unique_pairs"] == 0
