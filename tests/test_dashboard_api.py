"""Integration coverage for the read-only workspace dashboard aggregate."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from ml_project.api.dependencies import get_api_session
from ml_project.api.main import app
from ml_project.job_lifecycle import record_job_event, record_stage_transition
from ml_project.models import (
    AuditLog,
    Base,
    Candidate,
    EvaluationLabel,
    Job,
    JobCandidate,
    User,
    Workspace,
    WorkspaceMember,
)
from ml_project.security import hash_password

PASSWORD = "Dashboard API test password"


@pytest.fixture
def dashboard_client(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "dashboard-api-test-secret-key-at-least-32-bytes")
    monkeypatch.setenv("JWT_ISSUER", "dashboard-api-test")
    monkeypatch.setenv("JWT_AUDIENCE", "dashboard-api-clients")
    monkeypatch.setattr("ml_project.config.load_dotenv", lambda *_args, **_kwargs: None)
    engine = create_engine(
        "sqlite+pysqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)

    def override_session():
        with factory() as session:
            yield session

    previous = app.dependency_overrides.copy()
    app.dependency_overrides[get_api_session] = override_session
    try:
        with TestClient(app) as client:
            yield client, factory
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)
        engine.dispose()


def _seed(factory):
    with factory.begin() as session:
        owner = User(
            email="owner@example.test",
            password_hash=hash_password(PASSWORD),
            full_name="Owner",
            is_active=True,
        )
        outsider = User(
            email="outsider@example.test",
            password_hash=hash_password(PASSWORD),
            full_name="Outsider",
            is_active=True,
        )
        workspace, other = Workspace(name="Dashboard", slug="dashboard"), Workspace(
            name="Other", slug="other"
        )
        session.add_all([owner, outsider, workspace, other])
        session.flush()
        session.add_all(
            [
                WorkspaceMember(workspace_id=workspace.id, user_id=owner.id, role="ADMIN"),
                WorkspaceMember(workspace_id=other.id, user_id=outsider.id, role="ADMIN"),
            ]
        )
        for index in range(2):
            job = Job(
                workspace_id=workspace.id,
                title=f"Role {index}",
                description="A role",
                status="OPEN" if index == 0 else "DRAFT",
            )
            candidate = Candidate(
                workspace_id=workspace.id,
                full_name=f"Candidate {index}",
                summary="Profile",
                current_title="Engineer",
            )
            session.add_all([job, candidate])
            session.flush()
            assignment = JobCandidate(
                workspace_id=workspace.id,
                job_id=job.id,
                candidate_id=candidate.id,
                stage="HIRED" if index == 0 else "SOURCED",
            )
            session.add(assignment)
            session.flush()
            session.add(
                EvaluationLabel(
                    job_candidate_id=assignment.id,
                    reviewer_id=owner.id,
                    relevance_label=2 if index == 0 else 0,
                    review_status="reviewed" if index == 0 else "needs_human_review",
                )
            )
        session.add(
            AuditLog(
                workspace_id=workspace.id,
                actor_id=owner.id,
                action="job.created",
                entity_type="job",
                created_at=datetime.now(timezone.utc),
            )
        )
        return workspace.id, owner.email, outsider.email


def _token(client, email):
    return client.post("/auth/login", json={"email": email, "password": PASSWORD}).json()[
        "access_token"
    ]


def _dashboard_response(client, token, workspace_id):
    return client.get(
        "/dashboard/overview",
        params={"workspace_id": str(workspace_id)},
        headers={"Authorization": f"Bearer {token}"},
    )


def test_dashboard_overview_uses_real_workspace_scoped_data(dashboard_client):
    client, factory = dashboard_client
    workspace_id, owner_email, outsider_email = _seed(factory)
    owner_token = _token(client, owner_email)

    response = client.get(
        "/dashboard/overview",
        params={"workspace_id": str(workspace_id)},
        headers={"Authorization": f"Bearer {owner_token}"},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["kpis"] == {
        "active_jobs": 1,
        "total_candidates": 2,
        "matches": 2,
        "reviewed": 1,
        "pending_review": 1,
    }
    assert [item["count"] for item in payload["candidates_per_job"]] == [1, 1]
    assert {item["stage"]: item["count"] for item in payload["pipeline"]}["HIRED"] == 1
    assert len(payload["activity"]) == 30
    assert payload["recent_activity"][0]["action"] == "job.created"
    assert len(payload["ai_capabilities"]) == 5

    # Workspace isolation: requesting an unknown workspace is rejected.
    other_workspace = "11111111-1111-1111-1111-111111111111"
    isolation = _dashboard_response(client, owner_token, other_workspace)
    assert isolation.status_code == 403

    outsider_token = _token(client, outsider_email)
    forbidden = _dashboard_response(client, outsider_token, workspace_id)
    assert forbidden.status_code == 403


def test_dashboard_overview_with_no_lifecycle_history(dashboard_client):
    """A workspace with zero lifecycle events must still return 200.

    Regression for the HTTP 500 failure: the Batch 7 AI-capability catalog
    queries the lifecycle event tables unconditionally; a database missing
    those tables made every dashboard request fail with
    psycopg.errors.UndefinedTable.
    """
    client, factory = dashboard_client
    workspace_id, owner_email, _ = _seed(factory)
    token = _token(client, owner_email)

    response = _dashboard_response(client, token, workspace_id)

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["kpis"]["active_jobs"] == 1
    tth = next(
        capability
        for capability in payload["ai_capabilities"]
        if capability["key"] == "time_to_hire"
    )
    assert tth["state"] == "blocked_insufficient_data"
    assert tth["details"]["analytics_state"] == "insufficient_history"
    assert tth["details"]["analytics_metrics"]["jobs_with_complete_history"] == 0


def test_dashboard_overview_with_lifecycle_events(dashboard_client):
    """Workspaces with OPENED/FILLED history keep the dashboard working and
    Time-to-Hire stays descriptive (median/mean only, never predictive)."""
    from datetime import datetime, timedelta

    client, factory = dashboard_client
    workspace_id, owner_email, _ = _seed(factory)
    token = _token(client, owner_email)
    opened_at = datetime.now(timezone.utc) - timedelta(days=10)
    filled_at = opened_at + timedelta(days=4)
    with factory.begin() as session:
        from sqlalchemy import select

        job = session.scalar(
            select(Job).where(Job.workspace_id == workspace_id, Job.title == "Role 0")
        )
        record_job_event(
            session,
            workspace_id=workspace_id,
            job_id=job.id,
            event_type="OPENED",
            occurred_at=opened_at,
        )
        record_job_event(
            session,
            workspace_id=workspace_id,
            job_id=job.id,
            event_type="FILLED",
            occurred_at=filled_at,
        )
        assignment = session.scalar(
            select(JobCandidate).where(JobCandidate.job_id == job.id)
        )
        record_stage_transition(
            session,
            workspace_id=workspace_id,
            job_id=job.id,
            candidate_id=assignment.candidate_id,
            from_stage=None,
            to_stage="SOURCED",
            occurred_at=opened_at,
        )

    response = _dashboard_response(client, token, workspace_id)

    assert response.status_code == 200, response.text
    payload = response.json()
    tth = next(
        capability
        for capability in payload["ai_capabilities"]
        if capability["key"] == "time_to_hire"
    )
    details = tth["details"]
    assert details["analytics_state"] == "descriptive_only"
    assert details["analytics_metrics"]["jobs_with_complete_history"] == 1
    assert details["analytics_metrics"]["median_time_to_fill_days"] == 4.0
    # Prediction stays blocked; analytics remain descriptive only.
    assert tth["state"] == "blocked_insufficient_data"
    assert any("unavailable" in limit.lower() for limit in tth["limitations"])
