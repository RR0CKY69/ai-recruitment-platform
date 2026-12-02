"""PostgreSQL integration tests for the training-job requeue endpoint."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import select

from ml_project.models import TrainingJob, TrainingOutbox

DURABLE_ENV = "ML_DURABLE_TRAINING_ENABLED"


def _seed_queued_job(factory) -> tuple[UUID, UUID, UUID]:
    """Insert a workspace-scoped job directly; returns (workspace, job, user)."""
    from tests.postgres.test_training_api import _add_user, _seed_workspace

    from uuid import uuid4

    suffix = uuid4().hex
    user = _add_user(factory, f"requeue-{suffix}@example.test")
    workspace = _seed_workspace(factory, user, f"requeue-ws-{suffix}")
    with factory.begin() as session:
        job = TrainingJob(
            workspace_id=workspace.id,
            requested_by_id=user.id,
            model_type="suitability",
            dataset_fingerprint="fp",
            training_config={"model_type": "suitability"},
            status="queued",
        )
        session.add(job)
        session.flush()
        job_id = job.id
    return workspace.id, job_id, user.id


def _auth(client, email):
    response = client.post(
        "/auth/login", json={"email": email, "password": "workspace-training-test-password"}
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_requeue_endpoint_accepts_queued_job(postgres_client, monkeypatch):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    workspace_id, job_id, user_id = _seed_queued_job(factory)
    with factory() as session:
        from ml_project.models import User

        email = session.get(User, user_id).email
    headers = _auth(client, email)

    response = client.post(
        f"/training/jobs/{job_id}/requeue",
        params={"workspace_id": str(workspace_id)},
        headers=headers,
    )
    assert response.status_code == 202, response.text
    assert response.json()["status"] == "queued"
    assert response.json()["job_id"] == str(job_id)


def test_requeue_endpoint_rejects_terminal_job(postgres_client, monkeypatch):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    workspace_id, job_id, user_id = _seed_queued_job(factory)
    with factory.begin() as session:
        job = session.get(TrainingJob, job_id)
        job.status = "succeeded"
    with factory() as session:
        from ml_project.models import User

        email = session.get(User, user_id).email
    headers = _auth(client, email)

    response = client.post(
        f"/training/jobs/{job_id}/requeue",
        params={"workspace_id": str(workspace_id)},
        headers=headers,
    )
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["status"] == "succeeded"


def test_requeue_endpoint_rejects_active_lease(postgres_client, monkeypatch):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    workspace_id, job_id, user_id = _seed_queued_job(factory)
    with factory.begin() as session:
        job = session.get(TrainingJob, job_id)
        from ml_project.training.repository import claim_training_job, refresh_heartbeat

        claimed = claim_training_job(session, job.id)
        assert claimed is not None
        refresh_heartbeat(session, claimed)
    with factory() as session:
        from ml_project.models import User

        email = session.get(User, user_id).email
    headers = _auth(client, email)

    response = client.post(
        f"/training/jobs/{job_id}/requeue",
        params={"workspace_id": str(workspace_id)},
        headers=headers,
    )
    assert response.status_code == 409, response.text


def test_requeue_endpoint_is_workspace_scoped(postgres_client, monkeypatch):
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    _workspace_id, job_id, _user_id = _seed_queued_job(factory)

    from tests.postgres.test_training_api import _add_user, _seed_workspace

    from uuid import uuid4

    other = _add_user(factory, f"requeue-other-{uuid4().hex}@example.test")
    other_ws = _seed_workspace(factory, other, f"requeue-other-ws-{uuid4().hex}", jobs=1)
    headers = _auth(client, other.email)

    response = client.post(
        f"/training/jobs/{job_id}/requeue",
        params={"workspace_id": str(other_ws.id)},
        headers=headers,
    )
    assert response.status_code == 404, response.text


def test_requeue_endpoint_recovers_expired_lease(postgres_client, monkeypatch):
    """A job whose worker died can be re-driven through the API."""
    monkeypatch.setenv(DURABLE_ENV, "true")
    client, factory = postgres_client
    workspace_id, job_id, user_id = _seed_queued_job(factory)

    with factory.begin() as session:
        from datetime import datetime, timedelta, timezone

        from ml_project.training.repository import claim_training_job

        claimed = claim_training_job(session, job_id)
        claimed.heartbeat_at = datetime.now(timezone.utc) - timedelta(hours=2)

    with factory() as session:
        from ml_project.models import User

        email = session.get(User, user_id).email
    headers = _auth(client, email)

    response = client.post(
        f"/training/jobs/{job_id}/requeue",
        params={"workspace_id": str(workspace_id)},
        headers=headers,
    )
    assert response.status_code == 202, response.text

    with factory() as session:
        job = session.get(TrainingJob, job_id)
        assert job.status == "queued"
        assert job.heartbeat_at is None
        requeue_rows = session.scalars(
            select(TrainingOutbox).where(
                TrainingOutbox.aggregate_id == job_id,
                TrainingOutbox.event_type == "job_requeued",
            )
        ).all()
        assert len(requeue_rows) == 1
