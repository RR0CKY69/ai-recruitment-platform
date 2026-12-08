"""Regression tests for durable queue recovery, outbox leasing and the shared registry.

These lock down the confirmed production defect (a ``queued`` job whose outbox
row is already ``published`` never producing a worker claim) and the hardening
around it. They use SQLite in-memory because they assert *logic*, not row
locking; the PostgreSQL suite proves the concurrency guarantees.
"""

from __future__ import annotations

import hashlib
import json

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from ml_project.models import (
    Base,
    RegisteredModel,
    TrainingJob,
    TrainingOutbox,
)
from ml_project.training.repository import (
    MAX_QUEUE_RECOVERY_ATTEMPTS,
    OUTBOX_EVENT_REQUEUED,
    JobNotRequeueable,
    bump_outbox_attempts,
    claim_pending_outbox,
    claim_training_job,
    create_training_job_and_outbox,
    mark_outbox_published,
    requeue_stranded_jobs,
    requeue_training_job,
)
from tests.test_training_jobs import _fingerprint, _seed_workspace


@pytest.fixture
def session():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    s = factory()
    try:
        yield s
    finally:
        s.close()
        engine.dispose()


def _queued_job_with_published_outbox(session):
    """Reproduce the production state: job queued, outbox already published."""
    user, workspace = _seed_workspace(session)
    job, entry = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=_fingerprint(session, workspace.id),
    )
    session.commit()
    # The API published it and recorded the message id; no worker ever claimed.
    mark_outbox_published(session, entry, message_id="msg-published")
    session.commit()
    return workspace, job, entry


# ---------------------------------------------------------------------------
# 1. The confirmed recovery defect
# ---------------------------------------------------------------------------


def test_requeue_of_queued_job_with_published_outbox_creates_new_pending_intent(session):
    """Returning the dead published row (old behaviour) left the job stranded."""
    workspace, job, published_entry = _queued_job_with_published_outbox(session)

    new_entry = requeue_training_job(session, job, reason="manual_requeue")
    session.commit()

    assert new_entry.id != published_entry.id
    assert new_entry.status == "pending"
    assert new_entry.event_type == OUTBOX_EVENT_REQUEUED
    assert new_entry.published_at is None

    job = session.get(TrainingJob, job.id)
    assert job.status == "queued"
    assert job.queue_recovery_attempts == 1
    assert job.queue_recovery_status == "recovering"
    assert job.queue_recovery_reason == "manual_requeue"
    assert job.last_queue_recovery_at is not None

    # The dead intent stays published; the new one is the only pending row.
    pending = session.scalars(
        select(TrainingOutbox).where(TrainingOutbox.status == "pending")
    ).all()
    assert [row.id for row in pending] == [new_entry.id]


def test_requeue_reuses_an_existing_pending_intent(session):
    """A job whose publication has not been attempted must not double-queue."""
    user, workspace = _seed_workspace(session)
    job, entry = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=_fingerprint(session, workspace.id),
    )
    session.commit()
    reused = requeue_training_job(session, job, reason="manual_requeue")
    session.commit()
    assert reused.id == entry.id
    assert reused.status == "pending"


def test_requeue_after_publish_cycles_are_distinct(session):
    """Each recovery of a stranded queued job yields exactly one fresh intent."""
    workspace, job, _ = _queued_job_with_published_outbox(session)
    first = requeue_training_job(session, job, reason="manual_requeue")
    session.commit()
    mark_outbox_published(session, first, message_id="msg-2")
    session.commit()
    second = requeue_training_job(session, job, reason="manual_requeue")
    session.commit()
    assert first.idempotency_key != second.idempotency_key
    assert session.get(TrainingJob, job.id).queue_recovery_attempts == 2


# ---------------------------------------------------------------------------
# 2. Stranded-job sweep
# ---------------------------------------------------------------------------


def test_stranded_sweep_requeues_published_but_unclaimed_job(session):
    workspace, job, _ = _queued_job_with_published_outbox(session)
    stranded = requeue_stranded_jobs(session, older_than_seconds=0)
    session.commit()
    assert [j.id for j in stranded] == [job.id]
    entry = session.scalar(
        select(TrainingOutbox).where(
            TrainingOutbox.aggregate_id == job.id,
            TrainingOutbox.status == "pending",
        )
    )
    assert entry is not None and entry.payload["reason"] == "stranded_queued"


def test_stranded_sweep_skips_jobs_with_pending_intent(session):
    user, workspace = _seed_workspace(session)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=_fingerprint(session, workspace.id),
    )
    session.commit()
    assert requeue_stranded_jobs(session, older_than_seconds=0) == []


def test_stranded_sweep_respects_backoff_window(session):
    workspace, job, publication = _queued_job_with_published_outbox(session)
    # A worker claimed nothing, but only a moment ago: not yet stranded.
    assert requeue_stranded_jobs(session, older_than_seconds=3600) == []


def test_stranded_sweep_exhausts_after_bounded_attempts(session):
    workspace, job, _ = _queued_job_with_published_outbox(session)
    row = session.get(TrainingJob, job.id)
    row.queue_recovery_attempts = MAX_QUEUE_RECOVERY_ATTEMPTS
    session.commit()

    stranded = requeue_stranded_jobs(session, older_than_seconds=0)
    session.commit()
    assert stranded == []
    row = session.get(TrainingJob, job.id)
    assert row.queue_recovery_status == "exhausted"
    assert "operator action" in row.queue_recovery_reason
    # An exhausted job cannot be silently requeued again.
    with pytest.raises(JobNotRequeueable):
        requeue_training_job(session, row, reason="manual_requeue")


def test_stranded_sweep_ignores_terminal_and_archived_jobs(session):
    workspace, job, _ = _queued_job_with_published_outbox(session)
    row = session.get(TrainingJob, job.id)
    row.status = "cancelled"
    session.commit()
    assert requeue_stranded_jobs(session, older_than_seconds=0) == []


# ---------------------------------------------------------------------------
# 3. Outbox leasing / bounded backoff / idempotent publication
# ---------------------------------------------------------------------------


def test_claim_pending_outbox_leases_due_rows(session):
    user, workspace = _seed_workspace(session)
    job, entry = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=_fingerprint(session, workspace.id),
    )
    session.commit()
    claimed = claim_pending_outbox(session, limit=10)
    session.commit()
    assert [item.id for item in claimed] == [entry.id]
    assert session.get(TrainingOutbox, entry.id).publication_lease_token is not None


def test_mark_outbox_published_is_idempotent(session):
    user, workspace = _seed_workspace(session)
    job, entry = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=_fingerprint(session, workspace.id),
    )
    session.commit()
    assert mark_outbox_published(session, entry, message_id="m1") is True
    session.commit()
    assert mark_outbox_published(session, entry, message_id="m2") is False
    session.commit()
    stored = session.get(TrainingOutbox, entry.id)
    assert stored.message_id == "m1"
    assert stored.attempts == 1


def test_outbox_failure_backs_off_then_fails(session):
    user, workspace = _seed_workspace(session)
    job, entry = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=_fingerprint(session, workspace.id),
    )
    session.commit()
    bump_outbox_attempts(session, entry, error="boom", max_attempts=2)
    session.commit()
    stored = session.get(TrainingOutbox, entry.id)
    assert stored.status == "pending"
    assert stored.next_attempt_at is not None

    bump_outbox_attempts(session, stored, error="boom again", max_attempts=2)
    session.commit()
    stored = session.get(TrainingOutbox, entry.id)
    assert stored.status == "failed"
    # The job is flagged for an operator instead of silently stalling.
    assert session.get(TrainingJob, job.id).queue_recovery_status == "exhausted"


def test_outbox_with_future_next_attempt_is_not_leased(session):
    user, workspace = _seed_workspace(session)
    job, entry = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=_fingerprint(session, workspace.id),
    )
    session.commit()
    bump_outbox_attempts(session, entry, error="transient", max_attempts=10)
    session.commit()
    assert claim_pending_outbox(session, limit=10) == []


# ---------------------------------------------------------------------------
# 4. Shared registry writer
# ---------------------------------------------------------------------------


@pytest.fixture
def local_registry(tmp_path):
    """Write a flat-layout registration the way the worker's trainer does."""
    root = tmp_path / "registry"
    (root / "artifacts").mkdir(parents=True)
    (root / "metadata").mkdir(parents=True)
    payload = b"model-bytes-for-testing"
    sha = hashlib.sha256(payload).hexdigest()
    name, version = "suitability-rf", "0.1.2-exp-wsabc123def45"
    (root / "artifacts" / f"{name}__{version}.joblib").write_bytes(payload)
    metadata = {
        "model_name": name,
        "version": version,
        "artifact": {"sha256": sha},
        "feature_columns": ["skill_coverage_percent"],
        "algorithm": "random_forest",
        "dataset_fingerprint": "fp",
        "metrics": {"macro_f1": 0.5},
    }
    (root / "metadata" / f"{name}__{version}.json").write_text(json.dumps(metadata))
    return root, name, version, sha


def test_shared_registry_commits_metadata_only_without_object_store(
    session, local_registry, monkeypatch
):
    from ml_project.training import shared_registry

    monkeypatch.setattr(shared_registry, "_is_tigris", lambda: False)
    root, name, version, sha = local_registry
    user, workspace = _seed_workspace(session)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=_fingerprint(session, workspace.id),
    )
    session.commit()

    result = shared_registry.sync_local_registration_to_shared(
        session,
        workspace_id=workspace.id,
        job=job,
        model_name=name,
        version=version,
        local_registry_root=root,
    )
    session.commit()

    record = session.get(RegisteredModel, result.record_id)
    assert record.registration_status == "registered"
    assert record.lifecycle_status == "experimental"  # NOT auto-promoted
    assert record.is_active_inference is False
    assert record.artifact_sha256 == sha
    assert record.last_error_type == "ArtifactNotUploaded"
    assert record.training_job_id == job.id


def test_shared_registry_is_idempotent(session, local_registry, monkeypatch):
    from ml_project.training import shared_registry

    monkeypatch.setattr(shared_registry, "_is_tigris", lambda: False)
    root, name, version, _sha = local_registry
    user, workspace = _seed_workspace(session)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=_fingerprint(session, workspace.id),
    )
    session.commit()
    kwargs = dict(
        workspace_id=workspace.id,
        job=job,
        model_name=name,
        version=version,
        local_registry_root=root,
    )
    first = shared_registry.sync_local_registration_to_shared(session, **kwargs)
    session.commit()
    second = shared_registry.sync_local_registration_to_shared(session, **kwargs)
    session.commit()
    assert first.record_id == second.record_id
    assert second.already_registered is True
    count = len(session.scalars(select(RegisteredModel)).all())
    assert count == 1


def test_shared_registry_rejects_artifact_checksum_mismatch(session, local_registry, monkeypatch):
    from ml_project.training import shared_registry

    monkeypatch.setattr(shared_registry, "_is_tigris", lambda: False)
    root, name, version, _sha = local_registry
    # Corrupt the metadata checksum without touching the bytes.
    metadata_path = root / "metadata" / f"{name}__{version}.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["artifact"]["sha256"] = "0" * 64
    metadata_path.write_text(json.dumps(metadata))

    user, workspace = _seed_workspace(session)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=_fingerprint(session, workspace.id),
    )
    session.commit()
    with pytest.raises(shared_registry.SharedRegistryError, match="checksum mismatch"):
        shared_registry.sync_local_registration_to_shared(
            session,
            workspace_id=workspace.id,
            job=job,
            model_name=name,
            version=version,
            local_registry_root=root,
        )


def test_shared_registry_missing_artifact_fails(session, local_registry, monkeypatch):
    from ml_project.training import shared_registry

    monkeypatch.setattr(shared_registry, "_is_tigris", lambda: False)
    root, name, version, _sha = local_registry
    (root / "artifacts" / f"{name}__{version}.joblib").unlink()
    user, workspace = _seed_workspace(session)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=_fingerprint(session, workspace.id),
    )
    session.commit()
    with pytest.raises(shared_registry.SharedRegistryError, match="artifact missing"):
        shared_registry.sync_local_registration_to_shared(
            session,
            workspace_id=workspace.id,
            job=job,
            model_name=name,
            version=version,
            local_registry_root=root,
        )


def test_shared_registry_namespaced_keys_never_collide():
    from ml_project.artifact_storage import registered_artifact_location

    a = registered_artifact_location("ws-1", "suitability-rf", "0.1.2-exp")
    b = registered_artifact_location("ws-1", "candidate-ranking", "0.1.2-exp")
    c = registered_artifact_location("ws-2", "suitability-rf", "0.1.2-exp")
    keys = {a.model_key, b.model_key, c.model_key}
    assert len(keys) == 3
    assert "suitability-rf" in a.model_key and "candidate-ranking" in b.model_key
    assert "ws-1" in a.model_key and "ws-2" in c.model_key


# ---------------------------------------------------------------------------
# 5. Shared registry already holds the version with a different artifact
# ---------------------------------------------------------------------------


def test_shared_registry_never_overwrites_registered_artifact(session, local_registry, monkeypatch):
    from ml_project.training import shared_registry

    monkeypatch.setattr(shared_registry, "_is_tigris", lambda: False)
    root, name, version, _sha = local_registry
    user, workspace = _seed_workspace(session)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=_fingerprint(session, workspace.id),
    )
    session.commit()
    shared_registry.sync_local_registration_to_shared(
        session,
        workspace_id=workspace.id,
        job=job,
        model_name=name,
        version=version,
        local_registry_root=root,
    )
    session.commit()

    # Someone rewrites the local artifact under the same version.
    corrupted = b"tampered"
    (root / "artifacts" / f"{name}__{version}.joblib").write_bytes(corrupted)
    # Keep the metadata checksum consistent with the new (tampered) bytes so the
    # integrity failure comes from the *shared registry*, not the local read.
    metadata_path = root / "metadata" / f"{name}__{version}.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["artifact"]["sha256"] = hashlib.sha256(corrupted).hexdigest()
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(shared_registry.SharedRegistryError, match="never overwritten"):
        shared_registry.sync_local_registration_to_shared(
            session,
            workspace_id=workspace.id,
            job=job,
            model_name=name,
            version=version,
            local_registry_root=root,
        )
