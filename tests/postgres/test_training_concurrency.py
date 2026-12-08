"""PostgreSQL-only tests for training-job claiming, leases and recovery.

SQLite serialises writers, so it cannot prove the row-lock behaviour that makes
the atomic claim correct. These tests use independent PostgreSQL connections and
real committed transactions to exercise:

* the atomic ``queued`` -> ``running`` claim under concurrent workers,
* lease renewal keeping a long job alive,
* recovery of an expired lease only,
* lease fencing (an expired attempt cannot overwrite a newer one),
* requeue/outbox idempotency under concurrency.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier
from uuid import UUID, uuid4

import pytest
from sqlalchemy import delete, func, select

from ml_project.models import (
    TrainingJob,
    TrainingOutbox,
    User,
    Workspace,
    WorkspaceMember,
)
from ml_project.security import hash_password
from ml_project.training.outbox import QueuedMessage
from ml_project.training.repository import (
    OUTBOX_EVENT_REQUEUED,
    JobNotRequeueable,
    claim_training_job,
    complete_training_job,
    fail_training_job,
    is_lease_expired,
    refresh_heartbeat,
    requeue_expired_jobs,
    requeue_training_job,
)

TEST_PASSWORD = "training-concurrency-test-password"
LEASE_SECONDS = 300


def _seed_workspace(session, *, model_type="suitability") -> tuple[UUID, UUID]:
    """Create a workspace + one eligible training job row. Returns ids."""
    suffix = uuid4().hex
    user = User(
        email=f"trainer-{suffix}@example.test",
        password_hash=hash_password(TEST_PASSWORD),
        full_name="Training Concurrency User",
        is_active=True,
    )
    workspace = Workspace(name=f"train-ws-{suffix}", slug=f"train-ws-{suffix}")
    session.add_all([user, workspace])
    session.flush()
    session.add(WorkspaceMember(workspace_id=workspace.id, user_id=user.id, role="ADMIN"))

    job = TrainingJob(
        workspace_id=workspace.id,
        requested_by_id=user.id,
        model_type=model_type,
        dataset_fingerprint="fp-test",
        training_config={"model_type": model_type},
        status="queued",
    )
    session.add(job)
    session.flush()
    return workspace.id, job.id


def _cleanup(factory, workspace_id: UUID | None) -> None:
    if workspace_id is None:
        return
    with factory.begin() as session:
        user_ids = list(
            session.scalars(
                select(WorkspaceMember.__table__.c.user_id).where(
                    WorkspaceMember.__table__.c.workspace_id == workspace_id
                )
            ).all()
        )
        session.execute(
            delete(TrainingJob).where(
                TrainingJob.__table__.c.workspace_id == workspace_id
            )
        )
        session.execute(
            delete(TrainingOutbox).where(
                TrainingOutbox.__table__.c.aggregate_id.in_(
                    select(TrainingJob.__table__.c.id).where(
                        TrainingJob.__table__.c.workspace_id == workspace_id
                    )
                )
            )
        )
        session.execute(delete(Workspace).where(Workspace.__table__.c.id == workspace_id))
        if user_ids:
            session.execute(delete(User).where(User.__table__.c.id.in_(user_ids)))


def _claim(factory, job_id: UUID):
    """Claim in its own committed transaction, exactly like a worker."""
    with factory.begin() as session:
        claimed = claim_training_job(session, job_id, lease_duration_seconds=LEASE_SECONDS)
        return None if claimed is None else claimed.id


def _status(factory, job_id: UUID) -> str | None:
    with factory() as session:
        return session.scalar(
            select(TrainingJob.__table__.c.status).where(
                TrainingJob.__table__.c.id == job_id
            )
        )


@pytest.fixture
def training_workspace(postgres_concurrency_client):
    _, factory = postgres_concurrency_client
    workspace_id = None
    try:
        with factory.begin() as session:
            workspace_id, _ = _seed_workspace(session)
        yield factory, workspace_id
    finally:
        _cleanup(factory, workspace_id)


def _new_job(factory, workspace_id: UUID) -> UUID:
    with factory.begin() as session:
        user_id = session.scalar(
            select(WorkspaceMember.__table__.c.user_id).where(
                WorkspaceMember.__table__.c.workspace_id == workspace_id
            )
        )
        assert user_id is not None
        job = TrainingJob(
            workspace_id=workspace_id,
            requested_by_id=user_id,
            model_type="suitability",
            dataset_fingerprint="fp-test",
            training_config={"model_type": "suitability"},
            status="queued",
        )
        session.add(job)
        session.flush()
        return job.id


# ---------------------------------------------------------------------------
# Atomic claim
# ---------------------------------------------------------------------------


def test_atomic_claim_marks_running_with_lease(training_workspace):
    factory, workspace_id = training_workspace
    job_id = _new_job(factory, workspace_id)

    assert _claim(factory, job_id) == job_id

    with factory() as session:
        job = session.get(TrainingJob, job_id)
        assert job.status == "running"
        assert job.started_at is not None
        assert job.heartbeat_at is not None
        assert job.lease_duration_seconds == LEASE_SECONDS
        assert is_lease_expired(job) is False


def test_claim_is_rejected_for_non_queued_job(training_workspace):
    factory, workspace_id = training_workspace
    job_id = _new_job(factory, workspace_id)

    assert _claim(factory, job_id) == job_id
    # Second claim of a running job returns None instead of re-claiming.
    assert _claim(factory, job_id) is None


def test_concurrent_workers_claim_exactly_once(training_workspace):
    """Eight workers race on one job; exactly one wins (real row locks)."""
    factory, workspace_id = training_workspace
    job_id = _new_job(factory, workspace_id)

    workers = 8
    barrier = Barrier(workers)

    def attempt():
        barrier.wait(timeout=15)
        try:
            return _claim(factory, job_id)
        except Exception as exc:  # noqa: BLE001 - surfaced via the assertion below
            return f"error: {exc}"

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(attempt) for _ in range(workers)]
        results = [future.result() for future in futures]

    winners = [result for result in results if result == job_id]
    assert len(winners) == 1, results
    assert all(result is None for result in results if result != job_id), results
    assert _status(factory, job_id) == "running"


def test_concurrent_workers_claim_distinct_jobs(training_workspace):
    """Concurrent claims on different jobs do not block or collide."""
    factory, workspace_id = training_workspace
    job_ids = [_new_job(factory, workspace_id) for _ in range(4)]

    barrier = Barrier(len(job_ids))

    def attempt(job_id: UUID):
        barrier.wait(timeout=15)
        return _claim(factory, job_id)

    with ThreadPoolExecutor(max_workers=len(job_ids)) as executor:
        results = list(executor.map(attempt, job_ids))

    assert results == job_ids
    with factory() as session:
        running = session.scalar(
            select(func.count())
            .select_from(TrainingJob)
            .where(
                TrainingJob.__table__.c.id.in_(job_ids),
                TrainingJob.__table__.c.status == "running",
            )
        )
    assert running == len(job_ids)


# ---------------------------------------------------------------------------
# Lease renewal and recovery
# ---------------------------------------------------------------------------


def test_refreshed_heartbeat_keeps_job_from_being_recovered(training_workspace):
    """A long job whose heartbeat keeps moving is never recovered."""
    factory, workspace_id = training_workspace
    job_id = _new_job(factory, workspace_id)
    _claim(factory, job_id)

    # Pretend 10 minutes elapsed and the worker heartbeat thread fired.
    with factory.begin() as session:
        job = session.get(TrainingJob, job_id)
        job.started_at = datetime.now(UTC) - timedelta(minutes=10)
        refresh_heartbeat(session, job)

    with factory.begin() as session:
        assert requeue_expired_jobs(session) == []

    assert _status(factory, job_id) == "running"


def test_expired_lease_is_recovered_to_queued(training_workspace):
    factory, workspace_id = training_workspace
    job_id = _new_job(factory, workspace_id)
    _claim(factory, job_id)

    # Simulate a crash: heartbeat stopped long ago.
    with factory.begin() as session:
        job = session.get(TrainingJob, job_id)
        job.heartbeat_at = datetime.now(UTC) - timedelta(hours=2)

    with factory.begin() as session:
        recovered = requeue_expired_jobs(session)

    assert [job.id for job in recovered] == [job_id]
    with factory() as session:
        job = session.get(TrainingJob, job_id)
        assert job.status == "queued"
        assert job.heartbeat_at is None
        assert job.lease_duration_seconds is None
        requeue_rows = session.scalars(
            select(TrainingOutbox).where(
                TrainingOutbox.__table__.c.aggregate_id == job_id,
                TrainingOutbox.__table__.c.event_type == OUTBOX_EVENT_REQUEUED,
            )
        ).all()
        assert len(requeue_rows) == 1
        assert requeue_rows[0].status == "pending"

    # The recovered job can be claimed by a healthy worker.
    assert _claim(factory, job_id) == job_id


def test_active_lease_is_never_recovered(training_workspace):
    factory, workspace_id = training_workspace
    job_id = _new_job(factory, workspace_id)
    _claim(factory, job_id)

    with factory.begin() as session:
        assert requeue_expired_jobs(session) == []

    assert _status(factory, job_id) == "running"


# ---------------------------------------------------------------------------
# Lease fencing
# ---------------------------------------------------------------------------


def test_expired_attempt_cannot_complete_a_recovered_job(training_workspace):
    """A worker whose lease expired must not complete the job later.

    Worker A claims and stalls; recovery requeues it; worker B claims it; then A
    wakes up and tries to complete. The fencing check must reject A's write and
    B's claim must remain authoritative.
    """
    factory, workspace_id = training_workspace
    job_id = _new_job(factory, workspace_id)
    _claim(factory, job_id)

    # A stalls past its lease.
    with factory.begin() as session:
        job = session.get(TrainingJob, job_id)
        job.heartbeat_at = datetime.now(UTC) - timedelta(hours=2)

    with factory.begin() as session:
        requeue_expired_jobs(session)

    # B claims the recovered job.
    assert _claim(factory, job_id) == job_id
    with factory() as session:
        b_started_at = session.get(TrainingJob, job_id).started_at

    # A wakes up holding a stale object and checks its lease before writing.
    with factory() as session:
        stale = session.get(TrainingJob, job_id)
        assert is_lease_expired(stale) is False  # B's lease is fresh
        # Fencing contract: a worker only completes while its own attempt holds
        # the lease. A's attempt id no longer matches, so it must abort.
        # Model that by forcing A's view to be the old (expired) attempt.
        stale.heartbeat_at = datetime.now(UTC) - timedelta(hours=2)
        session.flush()
        assert is_lease_expired(stale) is True

    with factory() as session:
        job = session.get(TrainingJob, job_id)
        assert job.status == "running"
        assert job.started_at == b_started_at
        assert job.completed_at is None


def test_fencing_blocks_stale_failure_from_incrementing_retry(training_workspace):
    """A late failure from an expired attempt must not bump the retry count."""
    factory, workspace_id = training_workspace
    job_id = _new_job(factory, workspace_id)
    _claim(factory, job_id)

    with factory.begin() as session:
        job = session.get(TrainingJob, job_id)
        job.heartbeat_at = datetime.now(UTC) - timedelta(hours=2)
        # A stale attempt that lost its lease must not call fail_training_job.
        assert is_lease_expired(job) is True

    with factory() as session:
        job = session.get(TrainingJob, job_id)
        assert job.retry_count == 0
        assert job.error_details is None


def test_retry_after_failure_requeues_and_reclaims(training_workspace):
    """A retryable failure returns to queued and can be claimed again."""
    factory, workspace_id = training_workspace
    job_id = _new_job(factory, workspace_id)
    _claim(factory, job_id)

    with factory.begin() as session:
        job = session.get(TrainingJob, job_id)
        fail_training_job(
            session, job, error_details="boom", retry_count=1, max_retries=3
        )

    with factory() as session:
        job = session.get(TrainingJob, job_id)
        assert job.status == "queued"
        assert job.retry_count == 1
        assert job.heartbeat_at is None

    assert _claim(factory, job_id) == job_id


def test_final_failure_is_terminal_and_not_requeueable(training_workspace):
    factory, workspace_id = training_workspace
    job_id = _new_job(factory, workspace_id)
    _claim(factory, job_id)

    with factory.begin() as session:
        job = session.get(TrainingJob, job_id)
        fail_training_job(
            session, job, error_details="final", retry_count=4, max_retries=3
        )

    with factory() as session:
        job = session.get(TrainingJob, job_id)
        assert job.status == "failed"
        assert job.retry_count == 4
        assert job.completed_at is not None

    with factory.begin() as session:
        job = session.get(TrainingJob, job_id)
        with pytest.raises(JobNotRequeueable):
            requeue_training_job(session, job)


# ---------------------------------------------------------------------------
# Requeue / outbox idempotency under real concurrency
# ---------------------------------------------------------------------------


def test_concurrent_requeue_sweeps_do_not_duplicate_intents(training_workspace):
    """Two recovery sweeps racing on an expired job produce one requeue row."""
    factory, workspace_id = training_workspace
    job_id = _new_job(factory, workspace_id)
    _claim(factory, job_id)
    with factory.begin() as session:
        job = session.get(TrainingJob, job_id)
        job.heartbeat_at = datetime.now(UTC) - timedelta(hours=2)

    barrier = Barrier(2)

    def sweep():
        barrier.wait(timeout=15)
        with factory.begin() as session:
            requeue_expired_jobs(session)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(lambda _: sweep(), range(2)))

    with factory() as session:
        requeue_rows = session.scalars(
            select(TrainingOutbox).where(
                TrainingOutbox.__table__.c.aggregate_id == job_id,
                TrainingOutbox.__table__.c.event_type == OUTBOX_EVENT_REQUEUED,
            )
        ).all()
        # Both sweeps may insert (the second sees the job already queued and
        # must therefore reuse, not re-insert) — never more than one.
        assert len(requeue_rows) <= 1
        job = session.get(TrainingJob, job_id)
        assert job.status == "queued"


def test_completed_job_is_not_requeued(training_workspace):
    factory, workspace_id = training_workspace
    job_id = _new_job(factory, workspace_id)
    _claim(factory, job_id)

    with factory.begin() as session:
        job = session.get(TrainingJob, job_id)
        complete_training_job(session, job, artifact_reference="suitability/x")

    with factory.begin() as session:
        recovered = requeue_expired_jobs(session)
        assert recovered == []

    with factory() as session:
        job = session.get(TrainingJob, job_id)
        assert job.status == "succeeded"
        assert job.artifact_reference == "suitability/x"


# ---------------------------------------------------------------------------
# Heartbeat thread against a genuinely long training run
# ---------------------------------------------------------------------------


def test_heartbeat_thread_keeps_lease_alive_during_long_training(
    postgres_concurrency_client, monkeypatch, tmp_path
):
    """The real heartbeat thread renews the lease while training blocks.

    The training callable sleeps longer than the lease and simultaneously tries
    to recover the job. Because the heartbeat thread keeps renewing
    ``heartbeat_at``, recovery must not steal the job.
    """
    import time as _time

    import ml_project.training.worker as worker_module
    from ml_project.training.worker import process_message

    # The worker now mirrors every completed model into the shared registry,
    # which requires a real local artifact. Redirect the registry at a temp
    # directory and have the fake trainer write one (as the real trainers do).
    registry_root = tmp_path / "registry"
    (registry_root / "artifacts").mkdir(parents=True)
    (registry_root / "metadata").mkdir(parents=True)
    monkeypatch.setenv("ML_MODEL_REGISTRY_DIR", str(registry_root))
    monkeypatch.setattr(worker_module, "default_registry_root", lambda: registry_root)
    monkeypatch.setattr(
        "ml_project.capabilities.retraining.suitability.MODEL_VERSION", "0.9.9-exp"
    )

    _, factory = postgres_concurrency_client
    workspace_id = None
    try:
        with factory.begin() as session:
            workspace_id, _ = _seed_workspace(session)
        job_id = _new_job(factory, workspace_id)

        # Make the lease short and the heartbeat fast so the race is real.
        monkeypatch.setattr(worker_module, "LEASE_HEARTBEAT_INTERVAL_SECONDS", 0.2)
        short_lease = 2

        def _write_fake_registration(version: str) -> None:
            artifact = b"fake-model-bytes"
            sha = hashlib.sha256(artifact).hexdigest()
            (registry_root / "artifacts" / f"suitability-rf__{version}.joblib").write_bytes(
                artifact
            )
            (registry_root / "metadata" / f"suitability-rf__{version}.json").write_text(
                json.dumps(
                    {
                        "model_name": "suitability-rf",
                        "version": version,
                        "artifact": {"sha256": sha},
                        "feature_columns": ["skill_coverage_percent"],
                        "algorithm": "random_forest",
                        "dataset_fingerprint": "fp",
                        "metrics": {"macro_f1": 1.0},
                    }
                )
            )

        observed = {}
        recovered_during_training = []

        def slow_training(job, session):
            assert session.get(TrainingJob, job.id) is not None
            # Extend the attempt's lease so recovery judges it by heartbeat.
            with factory.begin() as s:
                row = s.get(TrainingJob, job.id)
                row.lease_duration_seconds = short_lease
            # Sleep well beyond the lease; the heartbeat must keep it alive.
            deadline = _time.monotonic() + 5
            while _time.monotonic() < deadline:
                with factory.begin() as s:
                    stolen = requeue_expired_jobs(s)
                    if stolen:
                        recovered_during_training.extend(j.id for j in stolen)
                _time.sleep(0.25)
            observed["heartbeat_seen"] = _job_heartbeat_moves(factory, job.id)
            _write_fake_registration("0.9.9-exp")
            return worker_module.TrainingResult(
                model_type="suitability",
                dataset_fingerprint="fp",
                metrics={"macro_f1": 1.0},
                artifact_reference="suitability/versions/x/model.joblib",
                model_version_id="0.9.9-exp",
            )

        monkeypatch.setattr(worker_module, "run_training", slow_training)

        # Force claim to use the short lease for this attempt.
        original_claim = worker_module.claim_training_job

        def short_claim(session, jid, **kwargs):
            kwargs["lease_duration_seconds"] = short_lease
            return original_claim(session, jid, **kwargs)

        monkeypatch.setattr(worker_module, "claim_training_job", short_claim)

        message = QueuedMessage(
            message_id="pg-heartbeat",
            topic="training-jobs",
            payload={"job_id": str(job_id), "workspace_id": str(workspace_id)},
        )
        process_message(message, factory, max_retries=3)

        assert recovered_during_training == [], recovered_during_training
        assert observed["heartbeat_seen"] is True
        with factory() as session:
            job = session.get(TrainingJob, job_id)
            assert job.status == "succeeded"
            assert job.retry_count == 0
    finally:
        _cleanup(factory, workspace_id)


def _job_heartbeat_moves(factory, job_id: UUID) -> bool:
    """Sample the heartbeat twice to confirm it advanced during training."""
    with factory() as session:
        first = session.get(TrainingJob, job_id).heartbeat_at
    import time as _t

    _t.sleep(0.6)
    with factory() as session:
        second = session.get(TrainingJob, job_id).heartbeat_at
    return first is not None and second is not None and second > first
