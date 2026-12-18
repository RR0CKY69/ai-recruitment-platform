"""Tests for the canonical evaluation label pipeline (ML Phase 1.5)."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ml_project.api.dependencies import get_api_session, get_current_user
from ml_project.api.main import app
from ml_project.canonical_labels import (
    ReconciliationStatus,
    dataset_readiness_metrics,
    export_canonical_dataset,
    load_database_labels,
    load_legacy_csv_labels,
    reconcile,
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

PROJECT_DATA = Path(__file__).resolve().parents[1] / "data"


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
):
    job = Job(
        workspace_id=workspace.id,
        legacy_job_id=legacy_job,
        title=f"Job {legacy_job or uuid4()}",
        status="OPEN",
    )
    candidate = Candidate(
        workspace_id=workspace.id,
        legacy_candidate_id=legacy_candidate,
        full_name=f"Candidate {legacy_candidate or uuid4()}",
    )
    session.add_all([job, candidate])
    session.flush()
    pair = JobCandidate(workspace_id=workspace.id, job_id=job.id, candidate_id=candidate.id)
    session.add(pair)
    session.flush()
    return pair


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------


def test_load_legacy_csv_labels_returns_only_reviewed_rows():
    labels = load_legacy_csv_labels(PROJECT_DATA)
    assert len(labels) == 21
    assert set(labels.columns) == {"job_id", "candidate_id", "relevance_label"}
    assert set(labels["relevance_label"]).issubset({0, 1, 2})


def test_load_legacy_csv_labels_never_treats_missing_as_zero(tmp_path: Path):
    evaluations = pd.read_csv(PROJECT_DATA / "evaluation.csv")
    evaluations.to_csv(tmp_path / "evaluation.csv", index=False)
    labels = load_legacy_csv_labels(tmp_path)
    assert len(labels) == 21  # the 39 needs_human_review rows are excluded, not class 0


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------


def test_reconcile_matches_csv_labels_to_database_via_legacy_ids(db, tmp_path: Path):
    reviewer, workspace = _seed_workspace(db)
    pair = _seed_pair(db, workspace, "J001", "C001")
    db.add(
        EvaluationLabel(
            job_candidate_id=pair.id,
            reviewer_id=reviewer.id,
            relevance_label=2,
            review_status="REVIEWED",
        )
    )
    db.commit()
    pd.DataFrame(
        [
            {"job_id": "J001", "candidate_id": "C001", "relevance_label": 2,
             "label_review_status": "reviewed"},
            {"job_id": "J001", "candidate_id": "C002", "relevance_label": 0,
             "label_review_status": "needs_human_review"},
        ]
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    canonical, report = reconcile(tmp_path, db)

    assert report.verified_labels == 1
    assert report.matched_labels == 1
    assert report.conflicts == 0
    row = canonical.iloc[0]
    assert row["job_id"] == "J001"
    assert row["candidate_id"] == "C001"
    assert row["relevance_label"] == 2
    assert row["label_source"] == "database"
    assert row["reviewer_id"] == str(reviewer.id)
    assert row["reconciliation_status"] == ReconciliationStatus.MATCHED.value


def test_reconcile_flags_conflicting_labels(db, tmp_path: Path):
    reviewer, workspace = _seed_workspace(db)
    pair = _seed_pair(db, workspace, "J001", "C001")
    db.add(
        EvaluationLabel(
            job_candidate_id=pair.id,
            reviewer_id=reviewer.id,
            relevance_label=0,
            review_status="REVIEWED",
        )
    )
    db.commit()
    pd.DataFrame(
        [
            {"job_id": "J001", "candidate_id": "C001", "relevance_label": 2,
             "label_review_status": "reviewed"},
        ]
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    canonical, report = reconcile(tmp_path, db)

    assert report.conflicts == 1
    assert report.verified_labels == 0
    assert len(canonical) == 0
    conflict = report.issues[0]
    assert conflict.kind == "conflict"
    assert "CSV label 2 disagrees with DB label 0" in conflict.detail


def test_reconcile_flags_missing_mappings_without_inventing_labels(db, tmp_path: Path):
    _seed_workspace(db)
    pd.DataFrame(
        [
            {"job_id": "J999", "candidate_id": "C999", "relevance_label": 1,
             "label_review_status": "reviewed"},
        ]
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    _canonical, report = reconcile(tmp_path, db)

    assert report.unmapped_pairs == 1
    assert report.verified_labels == 0
    assert report.issues[0].kind == "unmapped"


def test_reconcile_counts_pending_reviews_and_never_infers_class_zero(db, tmp_path: Path):
    _reviewer, workspace = _seed_workspace(db)
    _seed_pair(db, workspace, "J001", "C001")  # association without any label
    pd.DataFrame(
        columns=["job_id", "candidate_id", "relevance_label", "label_review_status"]
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    canonical, report = reconcile(tmp_path, db)

    assert report.pending_reviews == 1
    assert report.verified_labels == 0
    assert len(canonical) == 0
    assert report.issues[0].kind == "unreviewed"


def test_reconcile_flags_entities_without_legacy_mapping(db, tmp_path: Path):
    reviewer, workspace = _seed_workspace(db)
    _seed_pair(db, workspace, None, None)  # real-world job/candidate without legacy IDs
    db.add(
        EvaluationLabel(
            job_candidate_id=db.query(JobCandidate).one().id,
            reviewer_id=reviewer.id,
            relevance_label=1,
            review_status="REVIEWED",
        )
    )
    db.commit()
    pd.DataFrame(
        columns=["job_id", "candidate_id", "relevance_label", "label_review_status"]
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    canonical, report = reconcile(tmp_path, db)

    assert report.verified_labels == 1
    assert report.unmapped_pairs == 1
    assert canonical.iloc[0]["reconciliation_status"] == ReconciliationStatus.UNMAPPED.value


def test_reconcile_is_workspace_isolated(db, tmp_path: Path):
    reviewer_one, workspace_one = _seed_workspace(db, "ws-one")
    _seed_workspace(db, "ws-two")
    pair_one = _seed_pair(db, workspace_one, "J001", "C001")
    db.add(
        EvaluationLabel(
            job_candidate_id=pair_one.id,
            reviewer_id=reviewer_one.id,
            relevance_label=2,
            review_status="REVIEWED",
        )
    )
    db.commit()
    empty = pd.DataFrame(columns=["job_id", "candidate_id", "relevance_label",
                                  "label_review_status"])
    empty.to_csv(tmp_path / "evaluation.csv", index=False)

    canonical, report = reconcile(tmp_path, db)

    # Only workspace-one's pair is visible in the canonical dataset.
    assert report.verified_labels == 1
    assert canonical.iloc[0]["relevance_label"] == 2


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _verified_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "job_id": "J001",
                "candidate_id": "C001",
                "relevance_label": 2,
                "review_status": "reviewed",
                "reviewer_id": str(uuid4()),
                "reviewed_at": "2026-11-05 03:20:49+05:00",
                "label_source": "database",
                "source_record_id": str(uuid4()),
                "reconciliation_status": "matched",
            }
        ]
    )


def test_export_writes_only_verified_unique_rows(tmp_path: Path):
    frame = _verified_frame()
    output = tmp_path / "ml" / "canonical_evaluation_labels.csv"
    summary = export_canonical_dataset(frame, output)
    assert summary["rows_exported"] == 1
    written = pd.read_csv(output)
    assert len(written) == 1
    assert written.iloc[0]["relevance_label"] == 2


@pytest.mark.parametrize("offset", [0])
def test_export_rejects_invalid_labels_and_duplicates(tmp_path: Path, offset):
    bad = _verified_frame()
    bad["relevance_label"] = 5
    with pytest.raises(ValueError):
        export_canonical_dataset(bad, tmp_path / f"bad_labels_{offset}.csv")
    duplicated = pd.concat([_verified_frame(), _verified_frame()], ignore_index=True)
    with pytest.raises(ValueError):
        export_canonical_dataset(duplicated, tmp_path / f"dup_labels_{offset}.csv")


def test_export_rejects_unreviewed_records(tmp_path: Path):
    frame = _verified_frame()
    frame["review_status"] = "needs_human_review"
    with pytest.raises(ValueError):
        export_canonical_dataset(frame, tmp_path / "unreviewed.csv")


# ---------------------------------------------------------------------------
# Review workflow API (progress endpoint)
# ---------------------------------------------------------------------------


@pytest.fixture
def progress_api(monkeypatch):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = Session(engine, expire_on_commit=False)
    reviewer = User(
        email="progress@example.test",
        password_hash="private",
        full_name="Progress Reviewer",
        is_active=True,
    )
    outsider = User(
        email="outsider@example.test",
        password_hash="private",
        full_name="Outsider",
        is_active=True,
    )
    workspace = Workspace(name="WS", slug="ws-progress")
    other = Workspace(name="Other", slug="ws-other")
    session.add_all([reviewer, outsider, workspace, other])
    session.flush()
    session.add_all(
        [
            WorkspaceMember(workspace_id=workspace.id, user_id=reviewer.id, role="RECRUITER"),
            WorkspaceMember(workspace_id=other.id, user_id=outsider.id, role="ADMIN"),
        ]
    )
    job = Job(workspace_id=workspace.id, legacy_job_id="J001", title="Job A", status="OPEN")
    session.add(job)
    session.flush()
    pairs = []
    for i in range(3):
        candidate = Candidate(
            workspace_id=workspace.id,
            legacy_candidate_id=f"C{i}",
            full_name=f"Candidate {i}",
        )
        session.add(candidate)
        session.flush()
        pairs.append(
            JobCandidate(workspace_id=workspace.id, job_id=job.id, candidate_id=candidate.id)
        )
    session.add_all(pairs)
    session.flush()
    # One of three pairs reviewed.
    session.add(
        EvaluationLabel(
            job_candidate_id=pairs[0].id,
            reviewer_id=reviewer.id,
            relevance_label=1,
            review_status="REVIEWED",
        )
    )
    session.commit()

    def session_dependency():
        yield session

    monkeypatch.setitem(app.dependency_overrides, get_api_session, session_dependency)
    monkeypatch.setitem(app.dependency_overrides, get_current_user, lambda: reviewer)
    yield TestClient(app), workspace, outsider, reviewer, session
    app.dependency_overrides.clear()
    session.close()
    engine.dispose()


def test_review_progress_counts_reviewed_and_pending(progress_api):
    client, workspace, _, _, _session = progress_api
    response = client.get(
        "/evaluations/progress", params={"workspace_id": str(workspace.id)}
    )
    assert response.status_code == 200
    entry = response.json()[0]
    assert entry["legacy_job_id"] == "J001"
    assert entry["total_pairs"] == 3
    assert entry["reviewed_pairs"] == 1
    assert entry["pending_pairs"] == 2
    assert entry["completion_percent"] == pytest.approx(33.33, abs=0.01)


def test_review_progress_requires_authentication_and_membership(progress_api):
    client, workspace, outsider, _reviewer, _session = progress_api
    app.dependency_overrides.pop(get_current_user, None)
    assert client.get(
        "/evaluations/progress", params={"workspace_id": str(workspace.id)}
    ).status_code == 401

    app.dependency_overrides[get_current_user] = lambda: outsider
    forbidden = client.get(
        "/evaluations/progress", params={"workspace_id": str(workspace.id)}
    )
    assert forbidden.status_code == 403


# ---------------------------------------------------------------------------
# Phase 1.6 — dataset readiness and unmapped-record visibility
# ---------------------------------------------------------------------------


def test_dataset_readiness_metrics_and_targets(tmp_path: Path, db):
    reviewer, workspace = _seed_workspace(db)
    reviewed = _seed_pair(db, workspace, "J001", "C001")
    _seed_pair(db, workspace, "J010", "C002")  # distinct job keeps IDs valid
    unmapped = _seed_pair(db, workspace, None, None)
    db.add_all(
        [
            EvaluationLabel(
                job_candidate_id=reviewed.id,
                reviewer_id=reviewer.id,
                relevance_label=2,
                review_status="REVIEWED",
            ),
            EvaluationLabel(
                job_candidate_id=unmapped.id,
                reviewer_id=reviewer.id,
                relevance_label=1,
                review_status="REVIEWED",
            ),
        ]
    )
    db.commit()
    pd.DataFrame(
        columns=["job_id", "candidate_id", "relevance_label", "label_review_status"]
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    canonical, report = reconcile(tmp_path, db)
    metrics = dataset_readiness_metrics(canonical, report)

    assert metrics["verified_pairs"] == 2
    assert metrics["label_distribution"] == {0: 0, 1: 1, 2: 1}
    assert metrics["jobs_represented"] == 2  # J001 + UUID fallback
    assert metrics["pending_reviews"] == 1  # the pending pair, counted once
    assert metrics["unmapped_records"] == 1
    assert metrics["conflicting_labels"] == 0
    assert metrics["duplicate_pairs"] == 0
    assert metrics["targets"]["verified_pairs"] == 300
    assert metrics["targets_met"]["verified_pairs"] is False
    assert metrics["targets_met"]["class2_examples"] is False
    assert "does not guarantee" in metrics["note"]


def test_dataset_readiness_endpoint_is_workspace_scoped(progress_api):
    client, workspace, outsider, _reviewer, _session = progress_api
    response = client.get(
        "/evaluations/readiness", params={"workspace_id": str(workspace.id)}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total_pairs"] == 3
    assert body["reviewed_pairs"] == 1
    assert body["pending_pairs"] == 2
    assert body["label_distribution"] == [
        {"label": 0, "count": 0},
        {"label": 1, "count": 1},
        {"label": 2, "count": 0},
    ]
    assert body["jobs_total"] == 1
    assert body["jobs_complete"] == 0
    assert len(body["jobs_incomplete"]) == 1
    assert body["duplicate_pairs"] == 0
    assert body["conflicts_total"] == 0
    assert body["conflict_free_verified_pairs"] == 1
    assert body["conflict_free_label_distribution"] == [
        {"label": 0, "count": 0},
        {"label": 1, "count": 1},
        {"label": 2, "count": 0},
    ]
    # outsider is not a member: forbidden
    app.dependency_overrides[get_current_user] = lambda: outsider
    assert client.get(
        "/evaluations/readiness", params={"workspace_id": str(workspace.id)}
    ).status_code == 403


def test_unmapped_records_visible_and_excluded_until_resolved(tmp_path: Path, db):
    reviewer, workspace = _seed_workspace(db)
    pair = _seed_pair(db, workspace, None, None)
    db.add(
        EvaluationLabel(
            job_candidate_id=pair.id,
            reviewer_id=reviewer.id,
            relevance_label=2,
            review_status="REVIEWED",
        )
    )
    db.commit()
    pd.DataFrame(
        columns=["job_id", "candidate_id", "relevance_label", "label_review_status"]
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    canonical, report = reconcile(tmp_path, db)

    # Verified label is exported (with UUID fallback) AND flagged as unmapped.
    assert report.unmapped_pairs == 1
    assert canonical.iloc[0]["reconciliation_status"] == "unmapped"
    # Confirming the legacy mapping changes the canonical key and clears the flag.
    job = db.query(Job).filter(Job.legacy_job_id.is_(None)).one()
    candidate = db.query(Candidate).filter(Candidate.legacy_candidate_id.is_(None)).one()
    job.legacy_job_id = "J001"
    candidate.legacy_candidate_id = "C001"
    db.commit()

    canonical_after, report_after = reconcile(tmp_path, db)
    assert report_after.unmapped_pairs == 0
    assert set(canonical_after["job_id"]) == {"J001"}
    assert set(canonical_after["reconciliation_status"]) == {"matched"}


def test_confirmed_legacy_mapping_prevents_duplicates_and_requires_admin(progress_api, monkeypatch):
    from fastapi import HTTPException

    from ml_project.api.routers.jobs_candidates import (
        confirm_candidate_legacy_id,
        confirm_job_legacy_id,
    )
    from ml_project.api.schemas import LegacyIdConfirmRequest

    _client, workspace, outsider, reviewer, session = progress_api
    # Locate the seeded job (J001) and first candidate via the session through the API row data.
    from ml_project.models import Candidate as CandidateModel
    from ml_project.models import Job as JobModel
    # Use the dependency override session directly.
    session = next(app.dependency_overrides[get_api_session]())

    # Elevate the reviewer to ADMIN for this governance test (legacy mapping is admin-only).
    from ml_project.models import WorkspaceMember as WSMember

    membership = (
        session.query(WSMember)
        .filter(WSMember.workspace_id == workspace.id, WSMember.user_id == reviewer.id)
        .one()
    )
    membership.role = "ADMIN"
    session.commit()

    job = session.query(JobModel).filter(JobModel.workspace_id == workspace.id).one()
    candidate = (
        session.query(CandidateModel).filter(CandidateModel.workspace_id == workspace.id).first()
    )

    # Admin (reviewer) may confirm a mapping.
    response = confirm_job_legacy_id(
        job.id,
        LegacyIdConfirmRequest(workspace_id=workspace.id, legacy_id="J002"),
        session,
        reviewer,
    )
    assert response.legacy_job_id == "J002"

    # A second job taking the same legacy ID is rejected.
    job2 = JobModel(workspace_id=workspace.id, title="Job B", status="OPEN")
    session.add(job2)
    session.flush()
    with pytest.raises(HTTPException) as conflict:
        confirm_job_legacy_id(
            job2.id,
            LegacyIdConfirmRequest(workspace_id=workspace.id, legacy_id="J002"),
            session,
            reviewer,
        )
    assert conflict.value.status_code == 409

    # Non-admin (RECRUITER outsider role is ADMIN in other workspace; make them member here)
    # Simplest check: outsider (not a member at all) is rejected via membership check.
    with pytest.raises(HTTPException) as forbidden:
        confirm_job_legacy_id(
            job.id,
            LegacyIdConfirmRequest(workspace_id=workspace.id, legacy_id="J003"),
            session,
            outsider,
        )
    assert forbidden.value.status_code == 403

    # Candidate endpoint mirrors the same guarantees.
    response = confirm_candidate_legacy_id(
        candidate.id,
        LegacyIdConfirmRequest(workspace_id=workspace.id, legacy_id="C099"),
        session,
        reviewer,
    )
    assert response.legacy_candidate_id == "C099"

    # Audit event recorded with confirmer identity.
    from ml_project.models import AuditLog

    events = (
        session.query(AuditLog)
        .filter(AuditLog.action.in_(["mapping.job_legacy_confirmed", "mapping.candidate_legacy_confirmed"]))
        .all()
    )
    assert {event.action for event in events} == {
        "mapping.job_legacy_confirmed",
        "mapping.candidate_legacy_confirmed",
    }
    assert all(event.actor_id == reviewer.id for event in events)


def test_no_synthetic_or_inferred_labels_in_export(tmp_path: Path, db):
    """Unreviewed pairs never appear in the canonical dataset, in any class."""
    _reviewer, workspace = _seed_workspace(db)
    _seed_pair(db, workspace, "J001", "C001")  # left unreviewed on purpose
    db.commit()
    pd.DataFrame(
        columns=["job_id", "candidate_id", "relevance_label", "label_review_status"]
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    canonical, report = reconcile(tmp_path, db)

    assert len(canonical) == 0
    assert report.pending_reviews == 1
    assert report.verified_labels == 0


# ---------------------------------------------------------------------------
# Phase 1.8 — integrity regression tests
# ---------------------------------------------------------------------------


def test_stale_csv_snapshot_after_db_label_update_becomes_conflict(db, tmp_path: Path):
    """Regression for the J005xC012 incident (2026-11-25).

    A reviewer legitimately updated their own DB label (audit-trailed); the
    legacy CSV still holds the pre-update value. Reconciliation must flag the
    disagreement as a conflict, exclude the pair from the canonical export,
    and record both values in the issue detail — never pick a winner silently.
    """
    reviewer, workspace = _seed_workspace(db)
    pair = _seed_pair(db, workspace, "J005", "C012")
    label = EvaluationLabel(
        job_candidate_id=pair.id,
        reviewer_id=reviewer.id,
        relevance_label=1,  # updated value in DB
        review_status="REVIEWED",
    )
    db.add(label)
    db.commit()
    pd.DataFrame(
        [
            {"job_id": "J005", "candidate_id": "C012", "relevance_label": 0,
             "label_review_status": "reviewed"},  # stale CSV snapshot
        ]
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    canonical, report = reconcile(tmp_path, db)

    assert report.conflicts == 1
    assert report.verified_labels == 0
    assert len(canonical) == 0
    issue = report.issues[0]
    assert (issue.kind, issue.job_id, issue.candidate_id) == ("conflict", "J005", "C012")
    assert "CSV label 0" in issue.detail and "DB label 1" in issue.detail


def test_unmapped_record_remains_flagged_without_admin_confirmation(db, tmp_path: Path):
    """No mapping audit event -> the pair stays unmapped; nothing is inferred."""
    reviewer, workspace = _seed_workspace(db)
    pair = _seed_pair(db, workspace, None, None)
    db.add(
        EvaluationLabel(
            job_candidate_id=pair.id,
            reviewer_id=reviewer.id,
            relevance_label=2,
            review_status="REVIEWED",
        )
    )
    db.commit()
    pd.DataFrame(
        columns=["job_id", "candidate_id", "relevance_label", "label_review_status"]
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    canonical, report = reconcile(tmp_path, db)

    # No admin mapping confirmed: still flagged...
    assert report.unmapped_pairs == 1
    assert canonical.iloc[0]["reconciliation_status"] == "unmapped"
    # ...and no mapping audit events exist to justify any automatic resolution.
    from ml_project.models import AuditLog

    assert db.query(AuditLog).filter(AuditLog.action.like("mapping.%")).count() == 0


def test_conflict_resolution_requires_no_label_guessing(db, tmp_path: Path):
    """A conflicted pair contributes zero rows to any export, in any class."""
    reviewer, workspace = _seed_workspace(db)
    pair = _seed_pair(db, workspace, "J001", "C001")
    db.add(
        EvaluationLabel(
            job_candidate_id=pair.id,
            reviewer_id=reviewer.id,
            relevance_label=2,
            review_status="REVIEWED",
        )
    )
    db.commit()
    pd.DataFrame(
        [
            {"job_id": "J001", "candidate_id": "C001", "relevance_label": 0,
             "label_review_status": "reviewed"},
        ]
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    canonical, report = reconcile(tmp_path, db)

    assert report.conflicts == 1
    with pytest.raises(ValueError):
        # An export built from the reconciliation result cannot silently
        # include the conflicted pair; the canonical frame excludes it.
        assert len(canonical) == 0
        export_canonical_dataset(canonical, tmp_path / "should_not_have_rows.csv")


# ---------------------------------------------------------------------------
# Phase 1.8.1 — growth-report counts vs canonical export consistency
# ---------------------------------------------------------------------------


def test_report_counts_equal_export_rows_when_exported_together(tmp_path: Path, db):
    """The growth report and a same-run export must agree exactly.

    Regression for the Phase 1.8.1 investigation: a stale CSV from an earlier
    run made the export look inconsistent with report counts. When export and
    report are produced in the same run (as the CLI --export does), the row
    count must equal verified_pairs minus zero — conflicts and pendings are
    excluded by reconcile() itself, not by the export.
    """
    reviewer, workspace = _seed_workspace(db)
    reviewed_pairs = [
        _seed_pair(db, workspace, "J001", "C001"),
        _seed_pair(db, workspace, "J002", "C003"),
    ]
    unmapped_pair = _seed_pair(db, workspace, None, None)
    conflicted_pair = _seed_pair(db, workspace, "J003", "C005")
    db.add_all(
        [
            EvaluationLabel(job_candidate_id=reviewed_pairs[0].id, reviewer_id=reviewer.id,
                            relevance_label=2, review_status="REVIEWED"),
            EvaluationLabel(job_candidate_id=reviewed_pairs[1].id, reviewer_id=reviewer.id,
                            relevance_label=1, review_status="REVIEWED"),
            EvaluationLabel(job_candidate_id=unmapped_pair.id, reviewer_id=reviewer.id,
                            relevance_label=0, review_status="REVIEWED"),
            EvaluationLabel(job_candidate_id=conflicted_pair.id, reviewer_id=reviewer.id,
                            relevance_label=0, review_status="REVIEWED"),
        ]
    )
    db.commit()
    # CSV disagrees on J003xC005 -> conflict; everything else agrees or is DB-only.
    pd.DataFrame(
        [
            {"job_id": "J001", "candidate_id": "C001", "relevance_label": 2,
             "label_review_status": "reviewed"},
            {"job_id": "J002", "candidate_id": "C003", "relevance_label": 1,
             "label_review_status": "reviewed"},
            {"job_id": "J003", "candidate_id": "C005", "relevance_label": 2,
             "label_review_status": "reviewed"},
        ]
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    canonical, report = reconcile(tmp_path, db)
    metrics = dataset_readiness_metrics(canonical, report)
    summary = export_canonical_dataset(canonical, tmp_path / "ml" / "canonical.csv")

    assert metrics["verified_pairs"] == summary["rows_exported"] == 3
    assert metrics["label_distribution"] == {0: 1, 1: 1, 2: 1}
    assert report.conflicts == 1 and report.pending_reviews == 0
    written = pd.read_csv(tmp_path / "ml" / "canonical.csv")
    assert set(written["reconciliation_status"]) == {"matched", "unmapped"}
    assert "conflict" not in set(written["reconciliation_status"])


def test_export_row_count_matches_independently_computed_eligible_pairs(tmp_path: Path, db):
    """Eligible = DB-labeled pairs + CSV-only labeled pairs − conflicts.

    Independently recomputed from raw sources, not from reconcile()'s output.
    """
    reviewer, workspace = _seed_workspace(db)
    pairs = [_seed_pair(db, workspace, f"J00{i}", f"C00{i}") for i in range(1, 4)]
    db.add_all(
        [
            EvaluationLabel(job_candidate_id=pairs[0].id, reviewer_id=reviewer.id,
                            relevance_label=2, review_status="REVIEWED"),
            EvaluationLabel(job_candidate_id=pairs[1].id, reviewer_id=reviewer.id,
                            relevance_label=0, review_status="REVIEWED"),
            # pairs[2] left unreviewed -> not eligible
        ]
    )
    db.commit()
    pd.DataFrame(
        [
            {"job_id": "J001", "candidate_id": "C001", "relevance_label": 2,
             "label_review_status": "reviewed"},
            {"job_id": "J002", "candidate_id": "C002", "relevance_label": 0,
             "label_review_status": "reviewed"},
            {"job_id": "J003", "candidate_id": "C003", "relevance_label": 1,
             "label_review_status": "reviewed"},  # CSV has a label, DB does not: eligible
        ]
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    canonical, report = reconcile(tmp_path, db)

    csv_only = load_legacy_csv_labels(tmp_path)
    db_labels = load_database_labels(tmp_path is not None and db)
    eligible = set(zip(csv_only["job_id"], csv_only["candidate_id"])) | {
        (e["job_id"], e["candidate_id"])
        for e in db_labels
        if e["labels"] and e["has_legacy_mapping"]
    }
    eligible -= {(i.job_id, i.candidate_id) for i in report.issues if i.kind == "conflict"}
    eligible -= {(i.job_id, i.candidate_id) for i in report.issues if i.kind == "unreviewed"}

    assert len(canonical) == len(eligible) == 3
    summary = export_canonical_dataset(canonical, tmp_path / "ml" / "out.csv")
    assert summary["rows_exported"] == 3


# ---------------------------------------------------------------------------
# Phase 1.9 — conflicted pairs never contribute to verified metrics
# ---------------------------------------------------------------------------


def test_conflicted_pair_never_in_verified_or_distribution(tmp_path: Path, db):
    """Regression guard for the Phase 1.9 metric investigation.

    A conflict must raise `conflicts` by exactly one while contributing zero
    rows to `verified_labels` and zero counts to the label distribution —
    regardless of which class the conflicting labels carry.
    """
    reviewer, workspace = _seed_workspace(db)
    clean = _seed_pair(db, workspace, "J001", "C001")
    conflicted = _seed_pair(db, workspace, "J005", "C012")
    db.add_all(
        [
            EvaluationLabel(job_candidate_id=clean.id, reviewer_id=reviewer.id,
                            relevance_label=2, review_status="REVIEWED"),
            EvaluationLabel(job_candidate_id=conflicted.id, reviewer_id=reviewer.id,
                            relevance_label=1, review_status="REVIEWED"),
        ]
    )
    db.commit()
    pd.DataFrame(
        [
            {"job_id": "J001", "candidate_id": "C001", "relevance_label": 2,
             "label_review_status": "reviewed"},
            {"job_id": "J005", "candidate_id": "C012", "relevance_label": 0,
             "label_review_status": "reviewed"},  # stale CSV value -> conflict
        ]
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    canonical, report = reconcile(tmp_path, db)
    metrics = dataset_readiness_metrics(canonical, report)

    assert report.conflicts == 1
    assert report.verified_labels == 1
    assert len(canonical) == 1
    assert metrics["label_distribution"] == {0: 0, 1: 0, 2: 1}
    # Neither label of the conflicted pair leaks into any class count.
    assert metrics["label_distribution"] != {0: 0, 1: 1, 2: 1}
    assert ((canonical["job_id"] == "J005") & (canonical["candidate_id"] == "C012")).sum() == 0


def test_conflict_excluded_even_when_db_label_equals_csv_class_counts(tmp_path: Path, db):
    """A conflict never contributes to distribution even if its DB label would
    otherwise align with the majority class."""
    reviewer, workspace = _seed_workspace(db)
    clean = _seed_pair(db, workspace, "J001", "C001")
    conflicted = _seed_pair(db, workspace, "J002", "C002")
    db.add_all(
        [
            EvaluationLabel(job_candidate_id=clean.id, reviewer_id=reviewer.id,
                            relevance_label=0, review_status="REVIEWED"),
            EvaluationLabel(job_candidate_id=conflicted.id, reviewer_id=reviewer.id,
                            relevance_label=0, review_status="REVIEWED"),
        ]
    )
    db.commit()
    pd.DataFrame(
        [
            {"job_id": "J001", "candidate_id": "C001", "relevance_label": 0,
             "label_review_status": "reviewed"},
            {"job_id": "J002", "candidate_id": "C002", "relevance_label": 2,
             "label_review_status": "reviewed"},
        ]
    ).to_csv(tmp_path / "evaluation.csv", index=False)

    canonical, report = reconcile(tmp_path, db)
    metrics = dataset_readiness_metrics(canonical, report)

    assert report.conflicts == 1
    assert metrics["verified_pairs"] == 1
    assert metrics["label_distribution"] == {0: 1, 1: 0, 2: 0}


# ---------------------------------------------------------------------------
# Phase 1.10 — dashboard/readiness consistency metrics
# ---------------------------------------------------------------------------


def test_readiness_distinguishes_reviewed_from_conflict_free(progress_api):
    """Two reviewers disagreeing on one pair: the pair counts as reviewed but
    never as conflict-free, and is surfaced as a workspace conflict issue."""
    client, workspace, _outsider, _reviewer, session = progress_api
    from ml_project.models import Candidate as CandidateModel

    # Dispute the SAME pair that is already reviewed (first association).
    first_pair = (
        session.query(JobCandidate)
        .join(CandidateModel, JobCandidate.candidate_id == CandidateModel.id)
        .filter(
            JobCandidate.workspace_id == workspace.id,
            CandidateModel.legacy_candidate_id == "C0",
        )
        .one()
    )
    from ml_project.models import User as UserModel

    other = UserModel(
        email="second-reviewer@example.test",
        password_hash="private",
        full_name="Second Reviewer",
        is_active=True,
    )
    session.add(other)
    session.flush()
    session.add(
        EvaluationLabel(
            job_candidate_id=first_pair.id,
            reviewer_id=other.id,
            relevance_label=0,  # disagrees with the existing label 1 on this pair
            review_status="REVIEWED",
        )
    )
    session.commit()

    response = client.get(
        "/evaluations/readiness", params={"workspace_id": str(workspace.id)}
    )
    assert response.status_code == 200
    body = response.json()
    # 3 pairs: 1 reviewed (disputed by two reviewers), 2 pending.
    assert body["reviewed_pairs"] == 1
    assert body["pending_pairs"] == 2
    assert body["conflicts_total"] == 1
    assert len(body["conflicts"]) == 1
    assert body["conflicts"][0]["kind"] == "conflict"
    assert "Reviewers disagree" in body["conflicts"][0]["detail"]
    # Conflict-free metrics exclude the disputed pair entirely.
    assert body["conflict_free_verified_pairs"] == 0
    assert body["conflict_free_label_distribution"] == [
        {"label": 0, "count": 0},
        {"label": 1, "count": 0},
        {"label": 2, "count": 0},
    ]
    # Raw reviewed distribution counts one row per label row, so the disputed
    # pair contributes to two classes — which is exactly why the conflict-free
    # view exists.
    assert body["label_distribution"] == [
        {"label": 0, "count": 1},
        {"label": 1, "count": 1},
        {"label": 2, "count": 0},
    ]
