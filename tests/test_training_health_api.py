"""Tests for the protected durable-training health endpoint (``GET /training/health``).

The endpoint must never report a worker healthy merely because it is configured
or because a poll was *attempted*. These tests drive the real route through
FastAPI with an in-memory database and real signed bearer tokens.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from ml_project.api.dependencies import get_api_session
from ml_project.api.main import app
from ml_project.models import (
    Base,
    TrainingJob,
    TrainingOutbox,
    TrainingWorkerStatus,
    User,
    Workspace,
    WorkspaceMember,
)
from ml_project.security import create_access_token
from ml_project.config import ArtifactStorageSettings, get_effective_artifact_storage_settings
from ml_project.models import RegisteredModel
from ml_project.training.health import (
    QUEUED_JOB_SLA_SECONDS,
    WORKER_HEALTH_STALE_SECONDS,
    WORKER_RECORD_TTL_SECONDS,
    purge_stale_worker_records,
)


def _now():
    return datetime.now(UTC)


def _auth(user) -> dict[str, str]:
    token = create_access_token(user.id)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test-health-secret-key-with-32-bytes!")
    monkeypatch.setenv("JWT_ISSUER", "test-health")
    monkeypatch.setenv("JWT_AUDIENCE", "test-health-clients")
    monkeypatch.setenv("ML_DURABLE_TRAINING_ENABLED", "true")
    monkeypatch.delenv("ML_TRAINING_HEALTH_TOKEN", raising=False)

    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, expire_on_commit=False)()

    admin = User(email="admin@health.test", password_hash="p", full_name="A", is_active=True)
    recruiter = User(email="rec@health.test", password_hash="p", full_name="R", is_active=True)
    workspace = Workspace(name="Health WS", slug="health-ws")
    session.add_all([admin, recruiter, workspace])
    session.flush()
    session.add_all(
        [
            WorkspaceMember(workspace_id=workspace.id, user_id=admin.id, role="ADMIN"),
            WorkspaceMember(workspace_id=workspace.id, user_id=recruiter.id, role="RECRUITER"),
        ]
    )
    session.commit()

    def session_dependency():
        yield session

    app.dependency_overrides[get_api_session] = session_dependency
    try:
        with TestClient(app) as client:
            yield client, session, workspace, admin, recruiter
    finally:
        app.dependency_overrides.pop(get_api_session, None)
        session.close()
        engine.dispose()


def _worker(session, *, status, poll_age_seconds=None):
    now = _now()
    session.add(
        TrainingWorkerStatus(
            worker_id="w1",
            deployment_id=None,
            region="iad1",
            topic="training-jobs",
            consumer_group="ml-training-worker",
            status=status,
            last_heartbeat_at=now,
            last_poll_success_at=(
                None if poll_age_seconds is None else now - timedelta(seconds=poll_age_seconds)
            ),
            poll_error_count=0,
        )
    )
    session.commit()


def test_requires_authentication(api):
    client, *_ = api
    assert client.get("/training/health").status_code == 401


def test_requires_admin_or_operator(api):
    client, _session, _workspace, _admin, recruiter = api
    assert client.get("/training/health", headers=_auth(recruiter)).status_code == 403


def test_admin_is_authorized(api):
    client, _session, _workspace, admin, _recruiter = api
    assert client.get("/training/health", headers=_auth(admin)).status_code == 200


def test_operator_token_bypasses_user_role(api, monkeypatch):
    client, *_ = api
    monkeypatch.setenv("ML_TRAINING_HEALTH_TOKEN", "s3cret-operational")
    response = client.get(
        "/training/health", headers={"X-Health-Token": "s3cret-operational"}
    )
    assert response.status_code == 200
    # A wrong token is rejected, never silently downgraded.
    bad = client.get("/training/health", headers={"X-Health-Token": "nope"})
    assert bad.status_code == 403


def test_unavailable_when_no_worker_has_reported(api):
    client, _session, _workspace, admin, _ = api
    body = client.get("/training/health", headers=_auth(admin)).json()
    assert body["status"] == "unavailable"
    assert body["workers"] == []
    assert any("No worker" in reason for reason in body["reasons"])


def test_configured_but_never_polled_is_not_healthy(api):
    client, session, _workspace, admin, _ = api
    _worker(session, status="starting", poll_age_seconds=None)
    body = client.get("/training/health", headers=_auth(admin)).json()
    assert body["any_worker_healthy"] is False
    assert body["status"] == "degraded"
    assert body["workers"][0]["healthy"] is False


def test_failed_poll_attempt_is_not_healthy(api):
    client, session, _workspace, admin, _ = api
    _worker(session, status="degraded", poll_age_seconds=None)
    body = client.get("/training/health", headers=_auth(admin)).json()
    assert body["workers"][0]["healthy"] is False
    assert body["status"] == "degraded"


def test_recent_successful_poll_is_healthy(api):
    client, session, _workspace, admin, _ = api
    _worker(session, status="ready", poll_age_seconds=5)
    body = client.get("/training/health", headers=_auth(admin)).json()
    assert body["workers"][0]["healthy"] is True
    assert body["status"] == "healthy"


def test_stale_poll_is_degraded(api):
    client, session, _workspace, admin, _ = api
    _worker(session, status="ready", poll_age_seconds=WORKER_HEALTH_STALE_SECONDS + 60)
    body = client.get("/training/health", headers=_auth(admin)).json()
    assert body["workers"][0]["healthy"] is False
    assert body["status"] == "degraded"


def test_queued_job_over_sla_is_reported(api):
    client, session, workspace, admin, _ = api
    old = _now() - timedelta(seconds=QUEUED_JOB_SLA_SECONDS + 120)
    job = TrainingJob(
        workspace_id=workspace.id,
        requested_by_id=admin.id,
        model_type="suitability",
        dataset_fingerprint="fp",
        status="queued",
        created_at=old,
        updated_at=old,
    )
    session.add(job)
    session.flush()
    session.add(
        TrainingOutbox(
            aggregate_type="training_job",
            aggregate_id=job.id,
            event_type="job_submitted",
            topic="training-jobs",
            payload={"job_id": str(job.id)},
            idempotency_key=str(job.id),
            status="published",
            published_at=old,
        )
    )
    session.commit()
    _worker(session, status="ready", poll_age_seconds=5)

    body = client.get("/training/health", headers=_auth(admin)).json()
    assert body["queued_jobs"]["queued_over_sla"] == 1
    assert body["status"] == "degraded"
    assert any("SLA" in reason for reason in body["reasons"])


def test_pending_outbox_backlog_is_reported(api):
    client, session, workspace, admin, _ = api
    old = _now() - timedelta(hours=1)
    job = TrainingJob(
        workspace_id=workspace.id,
        requested_by_id=admin.id,
        model_type="suitability",
        dataset_fingerprint="fp",
        status="queued",
        created_at=_now(),
        updated_at=_now(),
    )
    session.add(job)
    session.flush()
    session.add(
        TrainingOutbox(
            aggregate_type="training_job",
            aggregate_id=job.id,
            event_type="job_submitted",
            topic="training-jobs",
            payload={"job_id": str(job.id)},
            idempotency_key=str(job.id),
            status="pending",
            created_at=old,
            updated_at=old,
        )
    )
    session.commit()
    _worker(session, status="ready", poll_age_seconds=5)

    body = client.get("/training/health", headers=_auth(admin)).json()
    assert body["outbox"]["pending_count"] == 1
    assert body["outbox"]["oldest_pending_age_seconds"] >= 3500


def test_health_never_exposes_secrets(api, monkeypatch):
    client, session, _workspace, admin, _ = api
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:super-secret@host/db")
    _worker(session, status="ready", poll_age_seconds=5)
    text = client.get("/training/health", headers=_auth(admin)).text
    assert "super-secret" not in text
    assert "postgresql://" not in text


# ---------------------------------------------------------------------------
# L4: worker health record lifecycle
# ---------------------------------------------------------------------------


def test_purge_stale_worker_records_removes_abandoned_rows(api):
    client, session, _workspace, _admin, _ = api
    now = _now()
    session.add(
        TrainingWorkerStatus(
            worker_id="stale-worker",
            deployment_id=None,
            region="iad1",
            topic="training-jobs",
            consumer_group="ml-training-worker",
            status="ready",
            last_heartbeat_at=now - timedelta(seconds=WORKER_RECORD_TTL_SECONDS + 1),
            poll_error_count=0,
        )
    )
    session.add(
        TrainingWorkerStatus(
            worker_id="fresh-worker",
            deployment_id=None,
            region="iad1",
            topic="training-jobs",
            consumer_group="ml-training-worker",
            status="ready",
            last_heartbeat_at=now,
            poll_error_count=0,
        )
    )
    session.commit()

    deleted = purge_stale_worker_records(session)
    session.commit()

    assert deleted == 1
    assert session.get(TrainingWorkerStatus, "stale-worker") is None
    assert session.get(TrainingWorkerStatus, "fresh-worker") is not None


def test_worker_health_response_purges_stale_records(api):
    """L4: the health report purges abandoned worker rows as a side effect."""
    client, session, _workspace, admin, _ = api
    now = _now()
    session.add(
        TrainingWorkerStatus(
            worker_id="to-be-purged",
            deployment_id=None,
            region="iad1",
            topic="training-jobs",
            consumer_group="ml-training-worker",
            status="ready",
            last_heartbeat_at=now - timedelta(seconds=WORKER_RECORD_TTL_SECONDS + 1),
            poll_error_count=0,
        )
    )
    session.commit()

    body = client.get("/training/health", headers=_auth(admin)).json()
    assert body["status"] in {"unavailable", "degraded"}
    assert session.get(TrainingWorkerStatus, "to-be-purged") is None


# ---------------------------------------------------------------------------
# M3: health artifact verification uses the public storage API, not private methods
# ---------------------------------------------------------------------------


class _FakeStorageForHealth:
    def __init__(self):
        self.object_exists_calls = []

    def object_exists(self, key: str) -> bool:
        self.object_exists_calls.append(key)
        return True

    def verify_model_sha256_at(self, key: str, expected_sha: str) -> bool:
        return True


def test_health_artifact_verification_uses_public_storage_api(api, monkeypatch):
    """M3: _verify_registry_artifacts calls public object_exists(), never the
    private _object_exists()."""
    client, session, workspace, admin, _ = api

    storage = _FakeStorageForHealth()
    monkeypatch.setattr(
        "ml_project.artifact_storage.get_artifact_storage",
        lambda settings, read_only=True: storage,
    )
    monkeypatch.setattr(
        "ml_project.config.get_effective_artifact_storage_settings",
        lambda: (
            type(
                "Settings",
                (),
                {"is_tigris": True},
            )(),
            None,
        ),
    )

    session.add(
        RegisteredModel(
            workspace_id=workspace.id,
            model_name="suitability-rf",
            version="0.1.1-exp",
            registration_status="registered",
            lifecycle_status="experimental",
            artifact_key="registry/ws/suitability-rf/0.1.1-exp/model.joblib",
            artifact_sha256="a" * 64,
        )
    )
    session.commit()

    from ml_project.training.health import training_health_report

    report = training_health_report(session, verify_artifacts=True)
    assert report["registry"]["artifact_verification"] == "ok"
    # The public method was used; the private one was not.
    assert storage.object_exists_calls
    assert all(not c.startswith("_") for c in storage.object_exists_calls)
