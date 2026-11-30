from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ml_project.capabilities import time_to_hire
from ml_project.job_lifecycle import (
    fill_events,
    job_timeline,
    record_job_event,
    record_stage_transition,
    stage_durations,
)
from ml_project.models import (
    Base,
    Candidate,
    Job,
    JobCandidateStageEvent,
    JobLifecycleEvent,
    User,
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


@pytest.fixture
def seeded(db):
    user = User(
        email="lifecycle@example.test",
        password_hash="p",
        full_name="Lifecycle Reviewer",
        is_active=True,
    )
    workspace = Workspace(name="Lifecycle", slug="lifecycle")
    db.add_all([user, workspace])
    db.flush()
    db.add(WorkspaceMember(workspace_id=workspace.id, user_id=user.id, role="RECRUITER"))
    job = Job(
        workspace_id=workspace.id,
        title="Lifecycle Engineer",
        description="Track lifecycle events.",
        status="OPEN",
    )
    candidate = Candidate(
        workspace_id=workspace.id,
        full_name="Lifecycle Candidate",
        summary="Candidate profile.",
    )
    db.add_all([job, candidate])
    db.flush()
    return {"workspace": workspace, "jobs": [job], "candidates": [candidate]}


def test_lifecycle_helpers_are_idempotent_and_read_chronologically(db, seeded):
    job = seeded["jobs"][0]
    candidate = seeded["candidates"][0]
    first = datetime(2026, 1, 1, tzinfo=timezone.utc)
    second = first + timedelta(days=2)

    opened = record_job_event(
        db,
        workspace_id=seeded["workspace"].id,
        job_id=job.id,
        event_type="OPENED",
        occurred_at=first,
    )
    duplicate = record_job_event(
        db,
        workspace_id=seeded["workspace"].id,
        job_id=job.id,
        event_type="OPENED",
        occurred_at=first,
    )
    record_job_event(
        db,
        workspace_id=seeded["workspace"].id,
        job_id=job.id,
        event_type="FILLED",
        occurred_at=second,
    )
    record_stage_transition(
        db,
        workspace_id=seeded["workspace"].id,
        job_id=job.id,
        candidate_id=candidate.id,
        from_stage=None,
        to_stage="SOURCED",
        occurred_at=first,
    )
    record_stage_transition(
        db,
        workspace_id=seeded["workspace"].id,
        job_id=job.id,
        candidate_id=candidate.id,
        from_stage="SOURCED",
        to_stage="HIRED",
        occurred_at=second,
    )
    db.commit()

    assert opened.id == duplicate.id
    assert [event.event_type for event in job_timeline(
        db, workspace_id=seeded["workspace"].id, job_id=job.id
    )] == ["OPENED", "FILLED"]
    assert len(fill_events(db, workspace_id=seeded["workspace"].id, job_id=job.id)) == 1
    intervals = stage_durations(
        db,
        workspace_id=seeded["workspace"].id,
        job_id=job.id,
        candidate_id=candidate.id,
    )
    assert intervals[0]["from_stage"] == "SOURCED"
    assert intervals[0]["to_stage"] == "HIRED"
    assert intervals[0]["duration_seconds"] == 172800
    assert db.scalar(select(func.count()).select_from(JobLifecycleEvent)) == 2
    assert db.scalar(select(func.count()).select_from(JobCandidateStageEvent)) == 2


def test_rollback_removes_uncommitted_lifecycle_events(db, seeded):
    job = seeded["jobs"][0]
    record_job_event(
        db,
        workspace_id=seeded["workspace"].id,
        job_id=job.id,
        event_type="OPENED",
    )
    db.rollback()
    assert db.scalar(select(func.count()).select_from(JobLifecycleEvent)) == 0


def test_time_to_hire_readiness_uses_event_coverage(db, seeded):
    job = seeded["jobs"][0]
    record_job_event(
        db,
        workspace_id=seeded["workspace"].id,
        job_id=job.id,
        event_type="OPENED",
    )
    db.commit()

    readiness = time_to_hire.readiness(db, workspace_id=seeded["workspace"].id)

    assert readiness["observed"]["jobs_with_open_event"] == 1
    assert readiness["observed"]["jobs_with_fill_event"] == 0
    assert readiness["observed"]["jobs_with_complete_fill_history"] == 0
    assert readiness["state"] == "blocked_insufficient_data"
    assert readiness["feasible_now"] is False


def test_time_to_hire_analytics_reports_descriptive_history_only(db, seeded):
    job = seeded["jobs"][0]
    candidate = seeded["candidates"][0]
    second_job = Job(
        workspace_id=seeded["workspace"].id,
        title="Untracked Job",
        description="No lifecycle history.",
        status="OPEN",
    )
    db.add(second_job)
    db.flush()
    opened = datetime(2026, 1, 1, tzinfo=timezone.utc)
    filled = opened + timedelta(days=4)
    record_job_event(
        db,
        workspace_id=seeded["workspace"].id,
        job_id=job.id,
        event_type="OPENED",
        occurred_at=opened,
    )
    record_job_event(
        db,
        workspace_id=seeded["workspace"].id,
        job_id=job.id,
        event_type="FILLED",
        occurred_at=filled,
    )
    record_stage_transition(
        db,
        workspace_id=seeded["workspace"].id,
        job_id=job.id,
        candidate_id=candidate.id,
        from_stage=None,
        to_stage="SOURCED",
        occurred_at=opened,
    )
    record_stage_transition(
        db,
        workspace_id=seeded["workspace"].id,
        job_id=job.id,
        candidate_id=candidate.id,
        from_stage="SOURCED",
        to_stage="HIRED",
        occurred_at=opened + timedelta(days=2),
    )
    db.commit()

    result = time_to_hire.analytics(db, seeded["workspace"].id)

    assert result["state"] == "descriptive_only"
    assert result["prediction_available"] is False
    assert result["metrics"]["median_time_to_fill_days"] == 4.0
    assert result["metrics"]["mean_time_to_fill_days"] == 4.0
    assert result["metrics"]["filled_jobs_included"] == 1
    assert result["coverage"]["jobs_missing_open_event"] == 1
    assert result["coverage"]["jobs_missing_fill_event"] == 1
    assert result["metrics"]["stage_duration_distributions"][0]["median_days"] == 2.0
    assert any("Prediction remains unavailable" in blocker for blocker in result["blockers"])
