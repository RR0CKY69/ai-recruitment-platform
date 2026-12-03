"""End-to-end durable-training test against the real Vercel Queues SDK.

Unlike the unit tests in ``test_training_jobs.py`` / ``test_training_queue.py``,
this module does **not** stub the queue: it runs the SDK's embedded broker
(``vercel.queue.devserver``) over a real localhost HTTP port and drives the
production code paths through it:

    API publish -> VercelQueueConsumer.poll -> atomic claim -> training -> DB

This is the regression test for the production outage. The worker used to poll
with ``QueueClient()``, which resolves the deployment partition from
``VERCEL_DEPLOYMENT_ID``. A Vercel Daemon never receives that variable, so every
poll raised ``DeploymentResolutionError`` before a single message was leased:
the worker stayed "Ready" and silent, jobs stayed ``queued``, and the queue
redelivered messages nobody consumed.

The test deliberately runs the worker in *daemon mode* — with ``VERCEL`` set,
``ENV=production`` and **no** ``VERCEL_DEPLOYMENT_ID`` — so a regression to
ambient-environment client construction fails here instead of in production.
"""

from __future__ import annotations

import pytest

pytest.importorskip("uvicorn", reason="vercel.queue devserver needs uvicorn")
pytest.importorskip("httpx", reason="vercel.queue needs httpx")

from datetime import UTC, datetime  # noqa: E402
from uuid import uuid4  # noqa: E402

from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from ml_project.models import (  # noqa: E402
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
from ml_project.training import outbox  # noqa: E402
from ml_project.training.repository import (  # noqa: E402
    create_training_job_and_outbox,
    get_training_job,
    list_pending_outbox,
    mark_outbox_published,
)
from ml_project.training.worker import Worker, process_message  # noqa: E402
from ml_project.feature_extraction import build_training_dataset  # noqa: E402
from ml_project.training_harness import dataset_fingerprint  # noqa: E402

TOPIC = "training-jobs"


@pytest.fixture(scope="module")
def broker():
    """Run the SDK's embedded Vercel Queues broker on a localhost port."""
    from vercel.queue.devserver import embedded_queue_dev_server

    # ``manual_clock`` lets a test expire a message lease deterministically
    # instead of sleeping for the whole visibility timeout.
    with embedded_queue_dev_server(manual_clock=True) as server:
        yield server


@pytest.fixture(autouse=True)
def _reset_broker(broker):
    """Start every test from an empty queue and clean up open leases."""
    broker.reset()
    yield
    broker.reset()


@pytest.fixture
def daemon_env(broker, monkeypatch):
    """Configure this process exactly like a Vercel Daemon instance.

    Critically: ``VERCEL_DEPLOYMENT_ID`` is absent, as it is on a daemon.
    """
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("ENV", "production")
    monkeypatch.setenv("VERCEL_QUEUE_BASE_URL", broker.base_url)
    monkeypatch.setenv("VERCEL_QUEUE_TOKEN", "local-test-token")
    monkeypatch.setenv("VERCEL_REGION", "iad1")
    monkeypatch.delenv("VERCEL_DEPLOYMENT_ID", raising=False)
    monkeypatch.delenv("ML_TRAINING_QUEUE_TOPIC", raising=False)
    monkeypatch.delenv("ML_TRAINING_CONSUMER_GROUP", raising=False)
    monkeypatch.delenv("ML_TRAINING_QUEUE_REGION", raising=False)
    yield


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    try:
        yield factory
    finally:
        engine.dispose()


def _seed(factory):
    """Seed a workspace that satisfies the suitability training gate."""
    with factory() as session:
        user = User(
            email=f"e2e-{uuid4().hex[:8]}@example.test",
            password_hash="p",
            full_name="Reviewer",
            is_active=True,
        )
        workspace = Workspace(name="E2E", slug=f"e2e-{uuid4().hex[:8]}")
        session.add_all([user, workspace])
        session.flush()
        session.add(WorkspaceMember(workspace_id=workspace.id, user_id=user.id, role="ADMIN"))
        for index in range(2):
            job = Job(
                workspace_id=workspace.id,
                legacy_job_id=f"J-{index}",
                title=f"Job {index}",
                description="Build python platforms with data pipelines",
                status="OPEN",
                minimum_experience_years=index % 4,
            )
            session.add(job)
            session.flush()
            session.add(
                JobRequirement(
                    job_id=job.id, requirement_type="REQUIRED_SKILL", description="python"
                )
            )
            for label in (0, 1, 2):
                for variant in range(2):
                    candidate = Candidate(
                        workspace_id=workspace.id,
                        legacy_candidate_id=f"C-{index}-{label}-{variant}",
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
        dataset = build_training_dataset(session, workspace_id=workspace.id)
        fingerprint = dataset_fingerprint(dataset, workspace_id=workspace.id)
        job, entry = create_training_job_and_outbox(
            session,
            workspace_id=workspace.id,
            requested_by_id=user.id,
            model_type="suitability",
            dataset_fingerprint=fingerprint,
            training_config={"seed": 42},
            idempotency_key=f"e2e:{uuid4()}",
        )
        session.commit()
        return workspace.id, job.id, entry.id


def test_daemon_polls_the_queue_without_a_deployment_id(daemon_env):
    """Regression: only the old ambient-env client raised here."""
    consumer = outbox.get_queue_consumer()
    assert isinstance(consumer, outbox.VercelQueueConsumer)
    # An empty topic must simply return no messages, never raise.
    assert consumer.poll(limit=1) == []


def test_publish_then_worker_processes_job_to_succeeded(daemon_env, db):
    workspace_id, job_id, entry_id = _seed(db)

    # 1. Publish exactly like the API does (transactional outbox row).
    with db() as session:
        entry = session.get(TrainingOutbox, entry_id)
        published, message_id = outbox.publish_outbox_entry(
            outbox.get_outbox_publisher(), entry, reason="e2e_api_submit"
        )
        assert published, "API-side publish failed"
        mark_outbox_published(session, entry, message_id=message_id)
        session.commit()
        assert list_pending_outbox(session) == []

    # 2. The daemon consumes the message through the real SDK.
    consumer = outbox.get_queue_consumer()
    delivered = consumer.poll(limit=5)
    assert len(delivered) == 1, "worker did not receive the published message"
    message = delivered[0]
    assert message.payload["job_id"] == str(job_id)
    assert message.payload["workspace_id"] == str(workspace_id)

    # 3. Claim, train and record the result; the ack is decided by the worker.
    process_message(message, db)

    # 4. Durable database status transition queued -> running -> succeeded.
    with db() as session:
        job = get_training_job(session, job_id, workspace_id)
        assert job.status == "succeeded"
        assert job.started_at is not None
        assert job.completed_at is not None
        assert job.artifact_reference
        assert job.metrics.get("macro_f1") is not None

    # 5. The acknowledged message is no longer redelivered.
    assert consumer.poll(limit=5) == []


def test_worker_loop_drains_a_published_job(daemon_env, db):
    """The full Worker.run(once=True) loop path, not just process_message."""
    workspace_id, job_id, entry_id = _seed(db)
    with db() as session:
        entry = session.get(TrainingOutbox, entry_id)
        published, message_id = outbox.publish_outbox_entry(
            outbox.get_outbox_publisher(), entry, reason="e2e_loop"
        )
        assert published
        mark_outbox_published(session, entry, message_id=message_id)
        session.commit()

    worker = Worker(session_factory=db, poll_interval=0.01, sweep_interval=0.01)

    # Drain until the job reaches a terminal state (the loop sleeps otherwise).
    for _ in range(5):
        worker.run_once()
        with db() as session:
            if get_training_job(session, job_id, workspace_id).status == "succeeded":
                break

    with db() as session:
        assert get_training_job(session, job_id, workspace_id).status == "succeeded"
    assert worker._poll_errors == 0, "the daemon hit a queue error while polling"


def test_failed_delivery_is_redelivered_and_retry_is_counted(daemon_env, db, monkeypatch, broker):
    """A retryable failure must leave the message for the queue to redeliver."""
    workspace_id, job_id, entry_id = _seed(db)
    with db() as session:
        entry = session.get(TrainingOutbox, entry_id)
        published, message_id = outbox.publish_outbox_entry(
            outbox.get_outbox_publisher(), entry, reason="e2e_retry"
        )
        assert published
        mark_outbox_published(session, entry, message_id=message_id)
        session.commit()

    import ml_project.training.worker as worker_module

    original_run_training = worker_module.run_training

    def _boom(job, session):
        raise RuntimeError("simulated training failure")

    monkeypatch.setattr(worker_module, "run_training", _boom)

    consumer = outbox.get_queue_consumer()
    message = consumer.poll(limit=1)[0]
    process_message(message, db, max_retries=3)

    with db() as session:
        job = get_training_job(session, job_id, workspace_id)
        # Back to queued with exactly one attempt recorded...
        assert job.status == "queued"
        assert job.retry_count == 1
        assert job.error_details and "simulated training failure" in job.error_details

    # The worker must NOT have deleted the message: leave it leased and let the
    # server-side lease expire, exactly as a real retry does.
    assert consumer.poll(limit=5) == [], "a retryable failure must not be acknowledged"

    broker.state.shift(301)  # past the 300s visibility lease
    redelivered = consumer.poll(limit=5)
    assert len(redelivered) == 1, "the message was never redelivered"
    again = redelivered[0]
    assert again.payload["job_id"] == str(job_id)
    assert again.delivery_count >= 2

    # Restore only the training function: ``monkeypatch.undo()`` would also
    # revert the daemon environment fixture and remove the queue token.
    monkeypatch.setattr(worker_module, "run_training", original_run_training)
    process_message(again, db, max_retries=3)
    with db() as session:
        job = get_training_job(session, job_id, workspace_id)
        assert job.status == "succeeded"
        assert job.retry_count == 1


def test_duplicate_delivery_after_success_is_acknowledged_without_retraining(
    daemon_env, db
):
    workspace_id, job_id, entry_id = _seed(db)
    with db() as session:
        entry = session.get(TrainingOutbox, entry_id)
        published, message_id = outbox.publish_outbox_entry(
            outbox.get_outbox_publisher(), entry, reason="e2e_dup"
        )
        assert published
        mark_outbox_published(session, entry, message_id=message_id)
        session.commit()

    consumer = outbox.get_queue_consumer()
    process_message(consumer.poll(limit=1)[0], db)

    # Re-publish the same job (duplicate message) and process it again.
    outbox.get_outbox_publisher().publish(
        topic=TOPIC,
        payload={"job_id": str(job_id), "workspace_id": str(workspace_id)},
        idempotency_key=f"dup:{uuid4()}",
    )
    duplicate = consumer.poll(limit=1)
    assert len(duplicate) == 1
    process_message(duplicate[0], db)

    with db() as session:
        job = get_training_job(session, job_id, workspace_id)
        assert job.status == "succeeded"
        assert job.retry_count == 0
        assert job.completed_at is not None
