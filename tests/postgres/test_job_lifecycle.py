"""PostgreSQL integration coverage for immutable lifecycle event capture."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from ml_project.models import JobCandidateStageEvent, JobLifecycleEvent
from tests.postgres.test_jobs_candidates import _seed_records, _token


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_job_status_and_stage_events_persist_in_one_workspace(postgres_client):
    client, factory = postgres_client
    records = _seed_records(factory)
    token = _token(client, records["email"])
    headers = _headers(token)

    created = client.post(
        "/jobs",
        json={
            "workspace_id": str(records["workspace_a"]),
            "title": "Lifecycle Engineer",
            "description": "Track lifecycle events.",
            "required_skills": [],
            "status": "OPEN",
        },
        headers=headers,
    )
    assert created.status_code == 201
    job_id = created.json()["id"]

    on_hold = client.put(
        f"/jobs/{job_id}",
        json={
            "workspace_id": str(records["workspace_a"]),
            "title": "Lifecycle Engineer",
            "description": "Track lifecycle events.",
            "required_skills": [],
            "status": "ON_HOLD",
        },
        headers=headers,
    )
    reopened = client.put(
        f"/jobs/{job_id}",
        json={
            "workspace_id": str(records["workspace_a"]),
            "title": "Lifecycle Engineer",
            "description": "Track lifecycle events.",
            "required_skills": [],
            "status": "OPEN",
        },
        headers=headers,
    )
    assert on_hold.status_code == reopened.status_code == 200

    assigned = client.post(
        f"/jobs/{job_id}/candidates",
        json={
            "workspace_id": str(records["workspace_a"]),
            "candidate_id": str(records["candidate_a"]),
        },
        headers=headers,
    )
    assert assigned.status_code == 201
    staged = client.patch(
        f"/jobs/{job_id}/candidates/{records['candidate_a']}",
        params={"workspace_id": str(records["workspace_a"])},
        json={"stage": "HIRED"},
        headers=headers,
    )
    assert staged.status_code == 200

    with factory() as session:
        job_events = session.scalars(
            select(JobLifecycleEvent)
            .where(JobLifecycleEvent.job_id == job_id)
            .order_by(JobLifecycleEvent.occurred_at)
        ).all()
        stage_events = session.scalars(
            select(JobCandidateStageEvent)
            .where(JobCandidateStageEvent.job_id == job_id)
            .order_by(JobCandidateStageEvent.occurred_at)
        ).all()
        assert [event.event_type for event in job_events] == [
            "OPENED",
            "ON_HOLD",
            "REOPENED",
            "FILLED",
        ]
        assert [event.to_stage for event in stage_events] == ["SOURCED", "HIRED"]
        assert all(event.source == "live" for event in [*job_events, *stage_events])
        assert all(event.occurred_at.tzinfo is not None for event in [*job_events, *stage_events])


def test_event_foreign_keys_reject_cross_workspace_references(postgres_client):
    _client, factory = postgres_client
    records = _seed_records(factory)
    with pytest.raises(IntegrityError), factory.begin() as session:
        session.add(
            JobLifecycleEvent(
                workspace_id=records["workspace_a"],
                job_id=records["job_b"],
                event_type="OPENED",
                occurred_at=datetime.now(timezone.utc),
                source="live",
                event_metadata={},
            )
        )
        session.flush()
