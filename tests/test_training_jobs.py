"""Durable training-job tests (repository, outbox, worker).

Uses SQLite in-memory databases so these run without PostgreSQL. Durable
training is activated by setting ``ML_DURABLE_TRAINING_ENABLED=true`` where
the API readiness gate is exercised.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from ml_project.feature_extraction import build_training_dataset
from ml_project.models import (
    Base,
    Candidate,
    CandidateSkill,
    EvaluationLabel,
    Job,
    JobCandidate,
    JobRequirement,
    TrainingOutbox,
    User,
    Workspace,
    WorkspaceMember,
)
from ml_project.training import outbox
from ml_project.training.repository import (
    TrainingJobNotFound,
    archive_training_jobs,
    cancel_training_job,
    claim_training_job,
    complete_training_job,
    create_training_job_and_outbox,
    fail_training_job,
    get_training_job,
    is_lease_expired,
    list_pending_outbox,
    list_training_jobs,
    mark_outbox_published,
    recover_expired_lease_jobs,
    refresh_heartbeat,
)
from ml_project.training.worker import DEFAULT_MAX_RETRIES, process_message, run_training
from ml_project.training_harness import dataset_fingerprint

DURABLE_ENV = "ML_DURABLE_TRAINING_ENABLED"


def _utc_now():
    return datetime.now(UTC)


def _make_engine():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return engine


def _seed_workspace(session, slug="ws-train", jobs=2):
    user = User(
        email=f"{slug}@example.test",
        password_hash="p",
        full_name=f"Reviewer {slug}",
        is_active=True,
    )
    workspace = Workspace(name=slug, slug=slug)
    session.add_all([user, workspace])
    session.flush()
    session.add(
        WorkspaceMember(workspace_id=workspace.id, user_id=user.id, role="ADMIN")
    )
    for index in range(jobs):
        job = Job(
            workspace_id=workspace.id,
            legacy_job_id=f"J-{slug}-{index}",
            title=f"Job {index}",
            description="Build python platforms with data pipelines",
            status="OPEN",
            minimum_experience_years=index % 4,
        )
        session.add(job)
        session.flush()
        session.add(
            JobRequirement(
                job_id=job.id,
                requirement_type="REQUIRED_SKILL",
                description="python",
            )
        )
        for label in (0, 1, 2):
            for variant in range(2):
                candidate = Candidate(
                    workspace_id=workspace.id,
                    legacy_candidate_id=f"C-{slug}-{index}-{label}-{variant}",
                    full_name=f"Candidate {index}-{label}-{variant}",
                    current_title=f"Engineer Level {label}",
                    summary="Profile with python data pipelines",
                    experience_years=label + variant + 2,
                    location="Remote",
                )
                session.add(candidate)
                session.flush()
                session.add(
                    CandidateSkill(
                        candidate_id=candidate.id,
                        name="python",
                        normalized_name="python",
                    )
                )
                association = JobCandidate(
                    workspace_id=workspace.id,
                    job_id=job.id,
                    candidate_id=candidate.id,
                )
                session.add(association)
                session.flush()
                session.add(
                    EvaluationLabel(
                        job_candidate_id=association.id,
                        reviewer_id=user.id,
                        relevance_label=label,
                        review_status="REVIEWED",
                    )
                )
    session.commit()
    return user, workspace


def _fingerprint(session, workspace_id):
    dataset = build_training_dataset(session, workspace_id=workspace_id)
    return dataset_fingerprint(dataset, workspace_id=workspace_id)


@pytest.fixture
def session():
    engine = _make_engine()
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    s = factory()
    try:
        yield s
    finally:
        s.close()
        engine.dispose()


# ---------------------------------------------------------------------------
# Repository
# ---------------------------------------------------------------------------


def test_create_get_and_list_training_job(session):
    user, workspace = _seed_workspace(session)
    fp = _fingerprint(session, workspace.id)
    job, entry = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
        training_config={"seed": 42},
    )
    session.commit()

    assert job.status == "queued"
    assert job.model_type == "suitability"
    assert job.workspace_id == workspace.id
    assert entry.status == "pending"
    assert entry.aggregate_id == job.id

    fetched = get_training_job(session, job.id, workspace.id)
    assert fetched.id == job.id
    assert fetched.status == "queued"

    jobs = list_training_jobs(session, workspace.id)
    assert len(jobs) == 1
    assert jobs[0].id == job.id


def test_training_job_workspace_isolation(session):
    user_a, workspace_a = _seed_workspace(session, slug="iso-a")
    _seed_workspace(session, slug="iso-b", jobs=1)
    fp = _fingerprint(session, workspace_a.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace_a.id,
        requested_by_id=user_a.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()

    assert list_training_jobs(session, workspace_a.id) == [job]

    # Not visible in the other workspace.
    other_ws = session.query(Workspace).filter(Workspace.slug == "iso-b").one()
    assert list_training_jobs(session, other_ws.id) == []

    # get_training_job raises for a foreign workspace.
    with pytest.raises(TrainingJobNotFound):
        get_training_job(session, job.id, other_ws.id)


def test_archive_training_history_preserves_data_and_never_touches_running_or_succeeded(session):
    user, workspace = _seed_workspace(session)
    fingerprint = _fingerprint(session, workspace.id)
    jobs = {}
    entries = {}
    for name in ("queued", "failed", "running", "succeeded"):
        job, entry = create_training_job_and_outbox(
            session,
            workspace_id=workspace.id,
            requested_by_id=user.id,
            model_type="suitability",
            dataset_fingerprint=fingerprint,
        )
        jobs[name] = job
        entries[name] = entry
        if name == "failed":
            fail_training_job(
                session,
                job,
                error_details="previous attempt failed",
                retry_count=4,
                max_retries=3,
            )
        elif name == "running":
            claim_training_job(session, job.id)
        elif name == "succeeded":
            complete_training_job(
                session,
                job,
                metrics={"macro_f1": 0.8},
                artifact_reference="preserved-artifact",
            )
    session.commit()

    before_fingerprint = _fingerprint(session, workspace.id)
    before_candidates = session.scalar(
        select(func.count()).select_from(Candidate).where(Candidate.workspace_id == workspace.id)
    )
    before_jobs = session.scalar(
        select(func.count()).select_from(Job).where(Job.workspace_id == workspace.id)
    )
    before_labels = dict(
        session.execute(
            select(EvaluationLabel.relevance_label, func.count())
            .join(JobCandidate, EvaluationLabel.job_candidate_id == JobCandidate.id)
            .where(JobCandidate.workspace_id == workspace.id)
            .group_by(EvaluationLabel.relevance_label)
        ).all()
    )

    result = archive_training_jobs(session, workspace.id)
    session.commit()

    assert result == {
        "archived_queued_jobs": 1,
        "archived_failed_jobs": 1,
        "cancelled_outbox_events": 2,
    }
    session.refresh(jobs["queued"])
    session.refresh(jobs["failed"])
    session.refresh(jobs["running"])
    session.refresh(jobs["succeeded"])
    assert (jobs["queued"].status, jobs["queued"].archived_from_status) == (
        "cancelled",
        "queued",
    )
    assert (jobs["failed"].status, jobs["failed"].archived_from_status) == (
        "failed",
        "failed",
    )
    assert jobs["queued"].archived_at is not None
    assert jobs["failed"].archived_at is not None
    assert jobs["running"].status == "running"
    assert jobs["running"].archived_at is None
    assert jobs["succeeded"].status == "succeeded"
    assert jobs["succeeded"].artifact_reference == "preserved-artifact"
    assert jobs["succeeded"].metrics == {"macro_f1": 0.8}
    assert jobs["succeeded"].archived_at is None
    assert entries["queued"].status == "cancelled"
    assert entries["failed"].status == "cancelled"
    assert entries["running"].status == "pending"
    assert entries["succeeded"].status == "pending"
    assert {job.id for job in list_training_jobs(session, workspace.id)} == {
        jobs["running"].id,
        jobs["succeeded"].id,
    }
    assert {job.id for job in list_training_jobs(
        session, workspace.id, include_archived=True
    )} == {job.id for job in jobs.values()}
    assert _fingerprint(session, workspace.id) == before_fingerprint
    assert session.scalar(
        select(func.count()).select_from(Candidate).where(Candidate.workspace_id == workspace.id)
    ) == before_candidates
    assert session.scalar(
        select(func.count()).select_from(Job).where(Job.workspace_id == workspace.id)
    ) == before_jobs
    assert dict(
        session.execute(
            select(EvaluationLabel.relevance_label, func.count())
            .join(JobCandidate, EvaluationLabel.job_candidate_id == JobCandidate.id)
            .where(JobCandidate.workspace_id == workspace.id)
            .group_by(EvaluationLabel.relevance_label)
        ).all()
    ) == before_labels

    assert archive_training_jobs(session, workspace.id) == {
        "archived_queued_jobs": 0,
        "archived_failed_jobs": 0,
        "cancelled_outbox_events": 0,
    }


def test_stale_queue_message_cannot_claim_archived_job(session):
    user, workspace = _seed_workspace(session)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=_fingerprint(session, workspace.id),
    )
    session.commit()
    archive_training_jobs(session, workspace.id)
    session.commit()

    message = _FakeMessage(
        "stale-queue-message",
        {"job_id": str(job.id), "workspace_id": str(workspace.id)},
    )
    process_message(
        message,
        sessionmaker(bind=session.get_bind(), expire_on_commit=False),
    )

    assert message.acknowledged
    session.refresh(job)
    assert job.status == "cancelled"
    assert job.archived_from_status == "queued"


def test_atomic_claim_moves_queued_to_running(session):
    user, workspace = _seed_workspace(session)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()

    claimed = claim_once(session, job.id)
    assert claimed is not None
    assert claimed.status == "running"
    assert claimed.started_at is not None

    # Second claim returns None (already running).
    assert claim_once(session, job.id) is None


def claim_once(session, job_id):
    from ml_project.training.repository import claim_training_job

    claimed = claim_training_job(session, job_id)
    session.commit()
    return claimed


def test_complete_and_fail_record_durably(session):
    user, workspace = _seed_workspace(session)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()
    claimed = claim_once(session, job.id)

    complete_training_job(
        session,
        claimed,
        metrics={"macro_f1": 0.82},
        artifact_reference="suitability-rf__0.1.2-exp",
    )
    session.commit()

    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "succeeded"
    assert job.completed_at is not None
    assert job.metrics == {"macro_f1": 0.82}
    assert job.artifact_reference == "suitability-rf__0.1.2-exp"
    assert job.error_details is None

    # Fail path with retries exhausted.
    job2, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()
    claimed2 = claim_once(session, job2.id)
    fail_training_job(
        session,
        claimed2,
        error_details="boom",
        retry_count=DEFAULT_MAX_RETRIES + 1,
    )
    session.commit()
    job2 = get_training_job(session, job2.id, workspace.id)
    assert job2.status == "failed"
    assert job2.error_details == "boom"
    assert job2.retry_count == DEFAULT_MAX_RETRIES + 1


def test_stale_running_job_recovery(session):
    user, workspace = _seed_workspace(session)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()
    claimed = claim_once(session, job.id)

    # Simulate a crash: job left running with an old heartbeat (expired lease).
    claimed.started_at = _utc_now() - timedelta(hours=2)
    claimed.heartbeat_at = _utc_now() - timedelta(hours=2)
    claimed.lease_duration_seconds = 300
    session.add(claimed)
    session.commit()

    recovered = recover_expired_lease_jobs(session)
    session.commit()
    assert len(recovered) == 1
    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "queued"
    assert job.started_at is None


# ---------------------------------------------------------------------------
# Transactional outbox
# ---------------------------------------------------------------------------


def test_outbox_publish_mark_and_recover(session):
    user, workspace = _seed_workspace(session)
    fp = _fingerprint(session, workspace.id)
    job, entry = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()

    pending = list_pending_outbox(session)
    assert len(pending) == 1
    assert pending[0].idempotency_key == str(job.id)

    message_id = outbox.LocalOutboxPublisher().publish(
        topic="training-jobs",
        payload=dict(entry.payload or {}),
        idempotency_key=entry.idempotency_key,
    )
    mark_outbox_published(session, entry, message_id=message_id)
    session.commit()

    assert list_pending_outbox(session) == []
    entry = session.get(TrainingOutbox, entry.id)
    assert entry.status == "published"
    assert entry.published_at is not None


# ---------------------------------------------------------------------------
# Worker message processing (idempotency + retry)
# ---------------------------------------------------------------------------


class _FakeMessage:
    def __init__(self, message_id, payload):
        self.message_id = message_id
        self.topic = "training-jobs"
        self.payload = payload
        self.acknowledged = False

    def acknowledge(self):
        self.acknowledged = True


def _factory(session):
    def make():
        return session

    return make


def test_worker_claims_trains_and_acks(session, monkeypatch):
    monkeypatch.setenv(DURABLE_ENV, "true")
    user, workspace = _seed_workspace(session, jobs=2)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()

    message = _FakeMessage(
        "msg-1",
        {"job_id": str(job.id), "workspace_id": str(workspace.id)},
    )
    process_message(message, _factory(session), max_retries=DEFAULT_MAX_RETRIES)

    assert message.acknowledged
    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "succeeded"
    assert job.completed_at is not None
    assert job.artifact_reference is not None
    assert job.metrics


def test_worker_duplicate_delivery_is_idempotent(session, monkeypatch):
    monkeypatch.setenv(DURABLE_ENV, "true")
    user, workspace = _seed_workspace(session, jobs=2)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()

    message = _FakeMessage(
        "msg-dup",
        {"job_id": str(job.id), "workspace_id": str(workspace.id)},
    )
    process_message(message, _factory(session), max_retries=DEFAULT_MAX_RETRIES)
    assert message.acknowledged
    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "succeeded"

    # Redelivery of the same terminal job: acknowledged and skipped.
    message2 = _FakeMessage(
        "msg-dup-2",
        {"job_id": str(job.id), "workspace_id": str(workspace.id)},
    )
    process_message(message2, _factory(session), max_retries=DEFAULT_MAX_RETRIES)
    assert message2.acknowledged
    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "succeeded"  # unchanged


# ---------------------------------------------------------------------------
# Artifact upload and verification (local storage)
# ---------------------------------------------------------------------------


def test_artifact_upload_and_verification(tmp_path):
    from ml_project.artifact_storage import LocalArtifactStorage

    storage = LocalArtifactStorage(root=tmp_path / "registry")
    version = "suitability-rf__0.1.2-exp"
    artifact = b"model-bytes"
    sha = storage.upload_model(version, artifact)
    assert sha == hashlib.sha256(artifact).hexdigest()
    assert storage.model_exists(version)
    storage.upload_metadata(
        version,
        {"model_name": "suitability-rf", "version": version, "artifact": {"sha256": sha}},
    )
    assert storage.verify_model_sha256(version, sha) is True
    assert storage.verify_model_sha256(version, "deadbeef") is False


# ---------------------------------------------------------------------------
# Retry count preservation
# ---------------------------------------------------------------------------


def test_fail_training_job_preserves_retry_count_first_attempt(session):
    """First attempt failure records retry_count=1."""
    user, workspace = _seed_workspace(session)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()
    claimed = claim_once(session, job.id)

    fail_training_job(session, claimed, error_details="first boom", retry_count=1)
    session.commit()

    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "queued"  # retries remain, back to queued
    assert job.retry_count == 1
    assert job.error_details == "first boom"


def test_fail_training_job_intermediate_retry(session):
    """Intermediate retry preserves count and returns job to queued."""
    user, workspace = _seed_workspace(session)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()
    claimed = claim_once(session, job.id)

    fail_training_job(session, claimed, error_details="retry 1", retry_count=2)
    session.commit()

    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "queued"
    assert job.retry_count == 2
    assert job.error_details == "retry 1"


def test_fail_training_job_exhausted_retries_preserves_count(session):
    """Exhausted retries preserves final retry_count and marks failed."""
    user, workspace = _seed_workspace(session)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()
    claimed = claim_once(session, job.id)

    fail_training_job(session, claimed, error_details="final boom", retry_count=4)
    session.commit()

    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "failed"
    assert job.completed_at is not None
    assert job.retry_count == 4  # preserved, not reset to 0
    assert job.error_details == "final boom"


# ---------------------------------------------------------------------------
# Worker lease / concurrency
# ---------------------------------------------------------------------------


def test_long_running_job_with_active_heartbeat_not_recovered(session):
    """A long-running job with a refreshed heartbeat is not marked stale."""
    user, workspace = _seed_workspace(session)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()
    claimed = claim_once(session, job.id)

    # Simulate the heartbeat thread refreshing the heartbeat.
    refresh_heartbeat(session, claimed)
    session.commit()

    # The lease should NOT be expired (heartbeat was just refreshed).
    assert not is_lease_expired(claimed)

    # recover_expired_lease_jobs should not recover it.
    recovered = recover_expired_lease_jobs(session)
    session.commit()
    assert len(recovered) == 0
    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "running"


def test_two_workers_compete_for_same_job(session):
    """Two workers cannot both claim the same queued job."""
    user, workspace = _seed_workspace(session)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()

    claimed_a = claim_training_job(session, job.id)
    session.commit()
    claimed_b = claim_training_job(session, job.id)
    session.commit()

    assert claimed_a is not None
    assert claimed_b is None  # second worker loses the race


def test_worker_restart_recovers_expired_lease(session):
    """On worker restart, expired leases are recovered to queued."""
    user, workspace = _seed_workspace(session)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()
    claimed = claim_once(session, job.id)

    # Simulate crash: heartbeat expired long ago.
    claimed.started_at = _utc_now() - timedelta(hours=2)
    claimed.heartbeat_at = _utc_now() - timedelta(hours=2)
    claimed.lease_duration_seconds = 300
    session.add(claimed)
    session.commit()

    # Worker restarts and runs recovery.
    recovered = recover_expired_lease_jobs(session)
    session.commit()
    assert len(recovered) == 1
    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "queued"
    assert job.heartbeat_at is None  # lease cleared

    # Another worker can now claim the recovered job.
    claimed_again = claim_training_job(session, job.id)
    session.commit()
    assert claimed_again is not None
    assert claimed_again.status == "running"


def test_duplicate_delivery_after_recovery_is_idempotent(session, monkeypatch):
    """After a job is recovered and re-claimed, duplicate deliveries skip it."""
    monkeypatch.setenv(DURABLE_ENV, "true")
    user, workspace = _seed_workspace(session, jobs=2)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()

    # First processing: train and succeed.
    message = _FakeMessage(
        "msg-1",
        {"job_id": str(job.id), "workspace_id": str(workspace.id)},
    )
    process_message(message, _factory(session), max_retries=DEFAULT_MAX_RETRIES)
    assert message.acknowledged
    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "succeeded"

    # Duplicate delivery of the now-terminal job: acknowledged and skipped.
    message2 = _FakeMessage(
        "msg-2",
        {"job_id": str(job.id), "workspace_id": str(workspace.id)},
    )
    process_message(message2, _factory(session), max_retries=DEFAULT_MAX_RETRIES)
    assert message2.acknowledged
    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "succeeded"  # unchanged


# ---------------------------------------------------------------------------
# Tigris artifact upload (mandatory when configured)
# ---------------------------------------------------------------------------


class TigrisUploadError(RuntimeError):
    """Simulated Tigris transport failure used by the fake storage."""


class _FakeTigrisStorage:
    """In-memory fake Tigris storage for testing upload/checksum behavior."""

    def __init__(self, fail_upload=False, fail_checksum=False):
        self.objects = {}
        self.metadata = {}
        self.fail_upload = fail_upload
        self.fail_checksum = fail_checksum

    def location_for(self, version):
        from ml_project.artifact_storage import ArtifactLocation

        return ArtifactLocation(
            version=version,
            model_key=f"suitability/versions/{version}/model.joblib",
            metadata_key=f"suitability/versions/{version}/metadata.json",
        )

    def upload_model(self, version, data):
        if self.fail_upload:
            raise TigrisUploadError("Tigris upload failed: network error")
        self.objects[version] = data
        return hashlib.sha256(data).hexdigest()

    def upload_metadata(self, version, metadata):
        if self.fail_upload:
            raise TigrisUploadError("Tigris upload failed: network error")
        self.metadata[version] = metadata

    def download_metadata(self, version):
        return self.metadata[version]

    def download_model(self, version):
        data = self.objects.get(version)
        if data is None:
            raise RuntimeError(f"Model artifact not found: {version}")
        return data

    def verify_model_sha256(self, version, expected_sha):
        if self.fail_checksum:
            return False
        actual = self.objects.get(version)
        if actual is None:
            return False
        return hashlib.sha256(actual).hexdigest() == expected_sha


def _tigris_settings_mock():
    """Return ArtifactStorageSettings configured for Tigris."""
    from ml_project.config import ArtifactStorageSettings

    return ArtifactStorageSettings(
        backend="tigris",
        bucket="test-bucket",
        endpoint_url="https://t3.storage.dev",
        region="auto",
        write_access_key_id="test-write-key",
        write_secret_access_key="test-write-secret",
        read_access_key_id="test-read-key",
        read_secret_access_key="test-read-secret",
    )


def test_tigris_upload_failure_propagates(session, monkeypatch, tmp_path):
    """Tigris upload failure must propagate, not silently fall back."""
    import ml_project.training.worker as worker_module

    monkeypatch.setattr(
        worker_module, "get_artifact_storage_settings", lambda: _tigris_settings_mock()
    )
    monkeypatch.setattr(
        "ml_project.artifact_storage.get_artifact_storage",
        lambda settings, read_only=False: _FakeTigrisStorage(fail_upload=True),
    )

    user, workspace = _seed_workspace(session, jobs=2)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()
    claimed = claim_once(session, job.id)

    # The upload failure should propagate as an exception from run_training.
    with pytest.raises(Exception, match="Tigris upload failed"):
        run_training(claimed, session)

    # Job should NOT be marked succeeded.
    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "running"  # still running, training raised before completion


def test_tigris_checksum_failure_propagates(session, monkeypatch, tmp_path):
    """Checksum verification failure must propagate before job is marked succeeded."""
    import ml_project.training.worker as worker_module

    monkeypatch.setattr(
        worker_module, "get_artifact_storage_settings", lambda: _tigris_settings_mock()
    )
    monkeypatch.setattr(
        "ml_project.artifact_storage.get_artifact_storage",
        lambda settings, read_only=False: _FakeTigrisStorage(fail_checksum=True),
    )

    user, workspace = _seed_workspace(session, jobs=2)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()
    claimed = claim_once(session, job.id)

    with pytest.raises(Exception, match="Checksum verification failed"):
        run_training(claimed, session)

    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "running"


def test_tigris_successful_upload(session, monkeypatch, tmp_path):
    """Successful Tigris upload returns the object key as artifact reference."""
    import ml_project.training.worker as worker_module

    storage = _FakeTigrisStorage()
    monkeypatch.setattr(
        worker_module, "get_artifact_storage_settings", lambda: _tigris_settings_mock()
    )
    monkeypatch.setattr(
        "ml_project.artifact_storage.get_artifact_storage",
        lambda settings, read_only=False: storage,
    )

    user, workspace = _seed_workspace(session, jobs=2)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()
    claimed = claim_once(session, job.id)

    result = run_training(claimed, session)

    # artifact_reference should be the Tigris object key, not the version id.
    assert result.artifact_reference is not None
    assert result.artifact_reference != result.model_version_id
    assert result.artifact_reference.startswith("suitability/versions/")
    # The metadata completion marker must also be written, otherwise the
    # version would never be listed as registered.
    assert storage.metadata, "metadata marker was not uploaded"
    stored_metadata = next(iter(storage.metadata.values()))
    stored_bytes = storage.download_model(result.model_version_id)
    assert stored_metadata["artifact"]["sha256"] == hashlib.sha256(stored_bytes).hexdigest()
    # Round-trip verification: the downloaded artifact matches its checksum.
    assert storage.verify_model_sha256(
        result.model_version_id, hashlib.sha256(stored_bytes).hexdigest()
    )
    assert storage.verify_model_sha256(result.model_version_id, "deadbeef") is False





# ---------------------------------------------------------------------------
# Worker retry accounting (attempt counts, ack/redelivery, lease fencing)
# ---------------------------------------------------------------------------


def _queued_suitability_job(session):
    user, workspace = _seed_workspace(session, jobs=2)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()
    return workspace, job


def _failing_run(message):
    def _boom(job, session):
        raise RuntimeError(message)

    return _boom


def test_worker_first_failure_returns_to_queued_without_ack(session, monkeypatch):
    """A retryable failure counts one attempt, requeues, and does not ack."""
    monkeypatch.setattr("ml_project.training.worker.run_training", _failing_run("boom"))
    workspace, job = _queued_suitability_job(session)

    message = _FakeMessage(
        "msg-retry-1",
        {"job_id": str(job.id), "workspace_id": str(workspace.id)},
    )
    process_message(message, _factory(session), max_retries=3)

    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "queued"
    assert job.retry_count == 1  # one real attempt, not double-incremented
    assert job.error_details == "boom"
    assert job.heartbeat_at is None  # lease cleared for the next attempt
    # Unacknowledged so the queue redelivers the message for the retry.
    assert message.acknowledged is False


def test_worker_exhausts_retries_and_preserves_attempt_count(session, monkeypatch):
    """Attempts 1..3 requeue; attempt 4 is terminal and preserves retry_count=4."""
    monkeypatch.setattr("ml_project.training.worker.run_training", _failing_run("boom"))
    workspace, job = _queued_suitability_job(session)
    payload = {"job_id": str(job.id), "workspace_id": str(workspace.id)}

    for attempt in (1, 2, 3):
        message = _FakeMessage(f"msg-attempt-{attempt}", payload)
        process_message(message, _factory(session), max_retries=3)
        job = get_training_job(session, job.id, workspace.id)
        assert job.status == "queued"
        assert job.retry_count == attempt
        assert message.acknowledged is False

    final = _FakeMessage("msg-attempt-4", payload)
    process_message(final, _factory(session), max_retries=3)
    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "failed"
    assert job.completed_at is not None
    assert job.retry_count == 4  # actual attempts preserved, not reset
    assert job.error_details == "boom"
    assert final.acknowledged is True  # terminal failure is acknowledged


def test_worker_does_not_bump_retry_count_after_lease_loss(session, monkeypatch):
    """A late failure from a fenced-out attempt must not touch the retry count."""
    def _lose_lease(job, session):
        job.heartbeat_at = _utc_now() - timedelta(hours=2)
        job.lease_duration_seconds = 300
        session.commit()
        raise RuntimeError("late failure after lease expiry")

    monkeypatch.setattr("ml_project.training.worker.run_training", _lose_lease)
    workspace, job = _queued_suitability_job(session)

    message = _FakeMessage(
        "msg-fenced",
        {"job_id": str(job.id), "workspace_id": str(workspace.id)},
    )
    process_message(message, _factory(session), max_retries=3)

    job = get_training_job(session, job.id, workspace.id)
    assert job.retry_count == 0  # unchanged: this attempt no longer owns the job
    assert job.error_details is None
    assert message.acknowledged is False


def test_fail_training_job_boundary_at_max_retries(session):
    """Exactly max_retries attempts remain retryable; one more is terminal."""
    workspace, job = _queued_suitability_job(session)

    claimed = claim_training_job(session, job.id)
    session.commit()
    fail_training_job(
        session, claimed, error_details="third", retry_count=3, max_retries=3
    )
    session.commit()
    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "queued"
    assert job.retry_count == 3

    claimed = claim_training_job(session, job.id)
    session.commit()
    fail_training_job(
        session, claimed, error_details="fourth", retry_count=4, max_retries=3
    )
    session.commit()
    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "failed"
    assert job.retry_count == 4


def test_cancel_training_job_is_fenced_by_attempt(session):
    """M2: cancellation is consistent with attempt fencing, like complete/fail."""
    user, workspace = _seed_workspace(session)
    fp = _fingerprint(session, workspace.id)
    job, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()
    claimed = claim_once(session, job.id)
    owning_attempt = claimed.active_attempt_id

    # Cancel with the owning attempt token succeeds.
    assert cancel_training_job(session, job, attempt_id=owning_attempt) is True
    session.commit()
    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "cancelled"
    assert job.completed_at is not None

    # A cancel with a different attempt on a terminal job is a no-op (fencing lost).
    assert cancel_training_job(session, job, attempt_id=uuid4()) is False
    session.commit()
    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "cancelled"  # unchanged

    # A queued job with no active attempt can be cancelled directly.
    job2, _ = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()
    assert cancel_training_job(session, job2) is True
    session.commit()
    job2 = get_training_job(session, job2.id, workspace.id)
    assert job2.status == "cancelled"


def test_retry_is_by_redelivery_and_create_retry_outbox_is_removed(session):
    """M4: retries are driven by queue redelivery + persisted retry_count;
    there is no separate ``create_retry_outbox`` retry path."""
    import ml_project.training.repository as repository_module

    assert not hasattr(repository_module, "create_retry_outbox")

    user, workspace = _seed_workspace(session)
    fp = _fingerprint(session, workspace.id)
    job, entry = create_training_job_and_outbox(
        session,
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type="suitability",
        dataset_fingerprint=fp,
    )
    session.commit()
    claimed = claim_once(session, job.id)

    fail_training_job(session, claimed, error_details="boom", retry_count=1)
    session.commit()

    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "queued"  # back to the queue for redelivery
    assert job.retry_count == 1  # persisted, not reset
    assert job.heartbeat_at is None  # lease cleared

    # No separate retry outbox intent was written: only the original submission.
    rows = session.scalars(
        select(TrainingOutbox).where(TrainingOutbox.aggregate_id == job.id)
    ).all()
    assert [row.id for row in rows] == [entry.id]
    assert entry.status == "pending"


def test_submit_training_rejects_missing_dataset_fingerprint(monkeypatch):
    """L1: a submission whose readiness reports no dataset fingerprint is
    rejected with 409 instead of storing an empty fingerprint."""
    from fastapi.testclient import TestClient

    from ml_project.api.main import app
    from ml_project.api.dependencies import get_api_session
    from ml_project.api.schemas import ModelTrainingReadinessResponse
    from ml_project.models import Base, User, Workspace, WorkspaceMember
    from ml_project.security import create_access_token

    monkeypatch.setenv("JWT_SECRET_KEY", "test-l1-secret-key-with-32-bytes!")
    monkeypatch.setenv("JWT_ISSUER", "test-l1")
    monkeypatch.setenv("JWT_AUDIENCE", "test-l1-clients")

    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, expire_on_commit=False)()

    user = User(email="l1@example.test", password_hash="p", full_name="L1", is_active=True)
    ws = Workspace(name="L1 WS", slug="l1-ws")
    session.add_all([user, ws])
    session.flush()
    session.add(WorkspaceMember(workspace_id=ws.id, user_id=user.id, role="ADMIN"))
    session.commit()

    def session_dependency():
        yield session

    app.dependency_overrides[get_api_session] = session_dependency
    try:
        readiness = ModelTrainingReadinessResponse(
            model_type="suitability",
            eligible=True,
            can_train_now=True,
            blockers=[],
            reason="ready",
            dataset_fingerprint=None,  # missing fingerprint
            eligible_jobs=1,
            eligible_pairs=1,
            required_jobs=1,
            required_pairs=1,
        )
        monkeypatch.setattr(
            "ml_project.api.routers.training._readiness_for_model_type",
            lambda session, workspace_id, model_type, *, durable: readiness,
        )

        with TestClient(app) as client:
            token = create_access_token(user.id)
            response = client.post(
                "/training/jobs",
                json={"workspace_id": str(ws.id), "model_type": "suitability"},
                headers={"Authorization": f"Bearer {token}"},
            )
        assert response.status_code == 409, response.text
        detail = response.json()["detail"]
        assert detail["can_train_now"] is False
        assert any("fingerprint" in blocker for blocker in detail["blockers"])
    finally:
        app.dependency_overrides.pop(get_api_session, None)
        session.close()
        engine.dispose()


def test_duplicate_delivery_of_inflight_job_is_not_double_processed(session):
    """A second delivery while the job is leased to another attempt is skipped."""
    workspace, job = _queued_suitability_job(session)

    # Another worker holds a fresh lease.
    claimed = claim_training_job(session, job.id)
    session.commit()
    assert claimed is not None
    refresh_heartbeat(session, claimed)
    session.commit()

    message = _FakeMessage(
        "msg-inflight",
        {"job_id": str(job.id), "workspace_id": str(workspace.id)},
    )
    process_message(message, _factory(session), max_retries=3)

    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "running"  # untouched
    assert job.retry_count == 0
    # Not acknowledged: the queue redelivers after the visibility timeout.
    assert message.acknowledged is False


# ---------------------------------------------------------------------------
# Vercel Queues SDK contract (verified against the installed SDK, not mocked)
# ---------------------------------------------------------------------------
#
# These tests do not require a Vercel deployment: they assert the consumer is
# wired to the real ``vercel.queue.sync`` method names/signatures (so a future
# SDK change breaks the test rather than production), and that the manual
# acknowledgement lifecycle maps to the SDK calls with the right arguments.


def test_vercel_consumer_matches_installed_sdk_signatures():
    import inspect

    from vercel.queue.sync import QueueClient

    import ml_project.training.outbox as outbox_module

    consumer = outbox_module.VercelQueueConsumer(lease_duration=123.0)
    calls = {}

    class _FakeDelivery:
        def accept(self):
            return _FakeSdkMessage()

    class _FakeSdkClient:
        def poll(self, topic, consumer_group, *, limit=1, lease_duration=0.0):
            calls["poll"] = (topic, consumer_group, limit, lease_duration)
            return iter([_FakeDelivery()])

        def acknowledge(self, message):
            calls["acknowledge"] = message

        def extend_lease(self, message, duration):
            calls["extend_lease"] = (message, duration)

    # The record we call must exist on the real SDK client with these params.
    assert hasattr(QueueClient, "poll")
    assert hasattr(QueueClient, "acknowledge")
    assert hasattr(QueueClient, "extend_lease")
    assert "duration" in inspect.signature(QueueClient.extend_lease).parameters
    assert "lease_duration" in inspect.signature(QueueClient.poll).parameters

    consumer._client = _FakeSdkClient()
    polled = consumer.poll(limit=3)
    assert calls["poll"] == ("training-jobs", "ml-training-worker", 3, 123.0)
    assert len(polled) == 1
    message = polled[0]
    assert message.payload == {"job_id": "abc"}
    assert message.delivery_count == 2

    consumer.extend_lease(message.message_id, seconds=45.0)
    assert calls["extend_lease"][1] == 45.0

    consumer.acknowledge(message.message_id)
    assert calls["acknowledge"] is not None
    # Second acknowledge is a no-op (idempotent redelivery handling).
    consumer.acknowledge(message.message_id)


def test_vercel_publisher_passes_payload_and_idempotency_key():
    import ml_project.training.outbox as outbox_module

    calls = {}

    class _FakeSdkClient:
        def send(self, topic, payload, *, idempotency_key=None):
            calls["send"] = (topic, payload, idempotency_key)
            return "msg-1"

    publisher = outbox_module.VercelOutboxPublisher()
    publisher._client = _FakeSdkClient()
    message_id = publisher.publish(
        payload={"job_id": "abc"}, idempotency_key="abc"
    )
    assert message_id == "msg-1"
    assert calls["send"] == ("training-jobs", {"job_id": "abc"}, "abc")


class _FakeMetadata:
    def __init__(self):
        self.message_id = "sdk-msg"
        self.topic = "training-jobs"
        self.delivery_count = 2


class _FakeSdkMessage:
    """Mirrors ``vercel.queue.sync.Message``: id is a property on metadata."""

    def __init__(self):
        self.payload = {"job_id": "abc"}
        self.metadata = _FakeMetadata()

    @property
    def message_id(self) -> str:
        return self.metadata.message_id


# ---------------------------------------------------------------------------
# Durable requeue (recovery -> transactional outbox -> queue)
# ---------------------------------------------------------------------------


def _outbox_rows(session, job_id):
    from ml_project.models import TrainingOutbox

    return [
        row
        for row in session.query(TrainingOutbox).all()
        if row.aggregate_id == job_id
    ]


def _expire_lease(session, job):
    job.heartbeat_at = _utc_now() - timedelta(hours=2)
    job.lease_duration_seconds = 300
    session.add(job)
    session.commit()


def test_requeue_expired_job_writes_pending_outbox(session):
    """A recovered job gets a durable publication intent in the same commit."""
    from ml_project.training.repository import (
        OUTBOX_EVENT_REQUEUED,
        requeue_expired_jobs,
    )

    workspace, job = _queued_suitability_job(session)
    claimed = claim_once(session, job.id)
    _expire_lease(session, claimed)

    recovered = requeue_expired_jobs(session)
    session.commit()

    assert [recovered_job.id for recovered_job in recovered] == [job.id]
    job = get_training_job(session, job.id, workspace.id)
    assert job.status == "queued"

    rows = _outbox_rows(session, job.id)
    requeued = [row for row in rows if row.event_type == OUTBOX_EVENT_REQUEUED]
    assert len(requeued) == 1
    assert requeued[0].status == "pending"
    assert requeued[0].payload["reason"] == "lease_expired"


def test_requeue_is_idempotent_for_same_attempt(session):
    """Repeated recovery sweeps do not queue the same job twice."""
    from ml_project.training.repository import (
        OUTBOX_EVENT_REQUEUED,
        requeue_expired_jobs,
        requeue_stranded_jobs,
        requeue_training_job,
    )

    workspace, job = _queued_suitability_job(session)
    claimed = claim_once(session, job.id)
    _expire_lease(session, claimed)

    requeue_expired_jobs(session)
    session.commit()
    # Second sweep: job is now queued, so expired-lease recovery finds nothing.
    assert requeue_expired_jobs(session) == []
    requeue_stranded_jobs(session, older_than_seconds=0)
    job = get_training_job(session, job.id, workspace.id)
    requeue_training_job(session, job, reason="manual_requeue")
    session.commit()

    rows = _outbox_rows(session, job.id)
    requeued = [row for row in rows if row.event_type == OUTBOX_EVENT_REQUEUED]
    assert len(requeued) == 1  # still exactly one intent


def test_requeue_rejects_terminal_and_active_jobs(session):
    from ml_project.training.repository import (
        JobNotRequeueable,
        job_is_requeueable,
        requeue_training_job,
    )

    workspace, job = _queued_suitability_job(session)
    claimed = claim_once(session, job.id)
    assert claimed is not None

    # Running with a fresh lease: not requeueable (would interrupt active work).
    refresh_heartbeat(session, claimed)
    session.commit()
    assert job_is_requeueable(claimed) is False
    with pytest.raises(JobNotRequeueable):
        requeue_training_job(session, claimed)
    session.rollback()

    # Terminal: not requeueable.
    job = get_training_job(session, job.id, workspace.id)
    complete_training_job(session, job, artifact_reference="x")
    session.commit()
    assert job_is_requeueable(job) is False
    with pytest.raises(JobNotRequeueable):
        requeue_training_job(session, job)
    session.rollback()


def test_outbox_sweep_publishes_requeued_job_once(session):
    """The sweep publishes a recovered job exactly once and marks it published."""
    from ml_project.training.repository import requeue_expired_jobs
    from ml_project.training.worker import recover_unpublished_outbox

    _workspace, job = _queued_suitability_job(session)
    claimed = claim_once(session, job.id)
    _expire_lease(session, claimed)
    requeue_expired_jobs(session)
    session.commit()

    published = recover_unpublished_outbox(
        _factory(session), publisher=outbox.LocalOutboxPublisher()
    )
    # Both intents are pending here because this test never published the
    # original submission: the submission and the requeue, once each.
    assert published == 2
    pending = list_pending_outbox(session)
    assert pending == []

    # A second sweep publishes nothing more (no duplicate message).
    assert recover_unpublished_outbox(
        _factory(session), publisher=outbox.LocalOutboxPublisher()
    ) == 0


def test_outbox_sweep_skips_terminal_jobs(session):
    """A stale intent for a finished job is retired, never republished."""
    from ml_project.training.repository import list_pending_outbox
    from ml_project.training.worker import recover_unpublished_outbox

    _workspace, job = _queued_suitability_job(session)
    claimed = claim_once(session, job.id)
    complete_training_job(session, claimed, artifact_reference="x")
    session.commit()

    # Simulate a recovery sweep that raced the completing worker.
    pending_before = list_pending_outbox(session)
    assert len(pending_before) == 1  # the original submission intent

    class _CountingPublisher(outbox.LocalOutboxPublisher):
        def __init__(self):
            self.calls = 0

        def publish(self, *, topic, payload, idempotency_key=None):
            self.calls += 1
            return super().publish(
                topic=topic, payload=payload, idempotency_key=idempotency_key
            )

    publisher = _CountingPublisher()
    published = recover_unpublished_outbox(_factory(session), publisher=publisher)
    assert published == 0
    assert publisher.calls == 0
    assert list_pending_outbox(session) == []


# ---------------------------------------------------------------------------
# Tigris client tuning (timeouts / retries for large artifacts)
# ---------------------------------------------------------------------------


def test_artifact_storage_timeouts_are_configurable(monkeypatch):
    from ml_project.config import get_artifact_storage_settings

    monkeypatch.setenv("ML_ARTIFACT_STORAGE_BACKEND", "tigris")
    monkeypatch.setenv("ML_ARTIFACT_BUCKET", "b")
    monkeypatch.setenv("ML_ARTIFACT_ENDPOINT_URL", "https://t3.storage.dev")
    monkeypatch.setenv("ML_ARTIFACT_REGION", "auto")
    monkeypatch.setenv("ML_ARTIFACT_CONNECT_TIMEOUT_SECONDS", "15")
    monkeypatch.setenv("ML_ARTIFACT_READ_TIMEOUT_SECONDS", "120")
    monkeypatch.setenv("ML_ARTIFACT_MAX_ATTEMPTS", "3")

    settings = get_artifact_storage_settings()
    assert settings.connect_timeout_seconds == 15.0
    assert settings.read_timeout_seconds == 120.0
    assert settings.max_attempts == 3


def test_artifact_storage_defaults_suit_large_artifacts():
    from ml_project.config import (
        DEFAULT_ARTIFACT_CONNECT_TIMEOUT_SECONDS,
        DEFAULT_ARTIFACT_MAX_ATTEMPTS,
        DEFAULT_ARTIFACT_READ_TIMEOUT_SECONDS,
        ArtifactStorageSettings,
    )

    settings = ArtifactStorageSettings(
        backend="tigris",
        bucket="b",
        endpoint_url="u",
        region="auto",
        write_access_key_id=None,
        write_secret_access_key=None,
        read_access_key_id=None,
        read_secret_access_key=None,
    )
    # Guard against a regression back to the too-short 5s / 1-attempt defaults.
    assert settings.connect_timeout_seconds == DEFAULT_ARTIFACT_CONNECT_TIMEOUT_SECONDS
    assert settings.read_timeout_seconds == DEFAULT_ARTIFACT_READ_TIMEOUT_SECONDS
    assert settings.read_timeout_seconds >= 60
    assert settings.max_attempts == DEFAULT_ARTIFACT_MAX_ATTEMPTS >= 2


def test_artifact_storage_rejects_invalid_timeout(monkeypatch):
    from ml_project.config import get_artifact_storage_settings

    monkeypatch.setenv("ML_ARTIFACT_STORAGE_BACKEND", "tigris")
    monkeypatch.setenv("ML_ARTIFACT_BUCKET", "b")
    monkeypatch.setenv("ML_ARTIFACT_ENDPOINT_URL", "https://t3.storage.dev")
    monkeypatch.setenv("ML_ARTIFACT_REGION", "auto")
    monkeypatch.setenv("ML_ARTIFACT_READ_TIMEOUT_SECONDS", "not-a-number")
    with pytest.raises(RuntimeError, match="ML_ARTIFACT_READ_TIMEOUT_SECONDS"):
        get_artifact_storage_settings()


def test_tigris_storage_client_uses_configured_timeouts(monkeypatch):
    """The boto3 client is built with the configured timeout/retry values."""
    from ml_project.artifact_storage import TigrisArtifactStorage

    captured = {}

    class _FakeBoto:
        @staticmethod
        def client(service, **kwargs):
            captured["service"] = service
            captured.update(kwargs)
            return object()

    monkeypatch.setattr("boto3.client", _FakeBoto.client)

    settings = _tigris_settings_mock()
    object.__setattr__(settings, "connect_timeout_seconds", 20.0)
    object.__setattr__(settings, "read_timeout_seconds", 180.0)
    object.__setattr__(settings, "max_attempts", 4)
    TigrisArtifactStorage(settings). _client(write=True)

    assert captured["service"] == "s3"
    config = captured["config"]
    assert config.connect_timeout == 20.0
    assert config.read_timeout == 180.0
    assert config.retries["max_attempts"] == 4
    assert config.retries["mode"] == "standard"

def test_vercel_publisher_converts_uuid_idempotency_key_to_string(monkeypatch):
    import sys
    import types
    from uuid import uuid4

    captured = {}

    class FakeQueueClient:
        def __init__(self, **kwargs):
            # The publisher must build a real client from explicit kwargs so it
            # never depends on ambient VERCEL_DEPLOYMENT_ID / region env vars.
            captured["client_kwargs"] = kwargs

        def send(self, topic, payload, *, idempotency_key=None):
            captured["topic"] = topic
            captured["payload"] = payload
            captured["idempotency_key"] = idempotency_key
            return "message-123"

    fake_vercel = types.ModuleType("vercel")
    fake_queue = types.ModuleType("vercel.queue")
    fake_queue.ALL_DEPLOYMENTS = object()
    fake_sync = types.ModuleType("vercel.queue.sync")
    fake_sync.QueueClient = FakeQueueClient

    monkeypatch.setitem(sys.modules, "vercel", fake_vercel)
    monkeypatch.setitem(sys.modules, "vercel.queue", fake_queue)
    monkeypatch.setitem(sys.modules, "vercel.queue.sync", fake_sync)

    key = uuid4()
    publisher = outbox.VercelOutboxPublisher()

    result = publisher.publish(
        topic="training-jobs",
        payload={"job_id": "job-123"},
        idempotency_key=key,
    )

    assert result == "message-123"
    assert captured["topic"] == "training-jobs"
    assert captured["idempotency_key"] == str(key)
    assert isinstance(captured["idempotency_key"], str)
    # Region is always explicit: the SDK raises without it on a daemon host.
    assert captured["client_kwargs"]["region"]
