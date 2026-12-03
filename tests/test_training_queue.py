"""Queue wiring tests for the durable training worker.

These pin down the *configuration* half of the pipeline, which is where
production training jobs were silently stalling:

* the consumer must poll with an explicit region and **no** deployment
  partition (a Vercel Daemon never receives ``VERCEL_DEPLOYMENT_ID``);
* the producer must stay pinned to the current deployment when one exists;
* the topic / consumer group must be overridable by environment;
* a publish failure must leave the durable ``pending`` outbox row behind
  instead of raising out of the request or stranding a ``queued`` job;
* the worker loop must survive a failing poll instead of exiting.

No network access is required: the SDK client is replaced with a recorder.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ml_project.models import Base
from ml_project.training import outbox
from ml_project.training.worker import Worker


class _RecordingClient:
    """Captures the arguments the consumer/publisher would hand the SDK."""

    def __init__(
        self,
        deliveries: list[Any] | None = None,
        raise_on_poll: BaseException | None = None,
    ) -> None:
        self.sent: list[tuple[str, dict[str, Any], str | None]] = []
        self.polls: list[tuple[str, str, int, float | None]] = []
        self.acknowledged: list[str] = []
        self._deliveries = deliveries if deliveries is not None else []
        self._raise_on_poll = raise_on_poll

    def send(
        self, topic: str, payload: dict[str, Any], idempotency_key: str | None = None
    ) -> str:
        self.sent.append((topic, payload, idempotency_key))
        return "msg-1"

    def poll(
        self,
        topic: str,
        consumer_group: str,
        *,
        limit: int = 1,
        lease_duration: float | None = None,
    ) -> list[Any]:
        self.polls.append((topic, consumer_group, limit, lease_duration))
        if self._raise_on_poll is not None:
            raise self._raise_on_poll
        return list(self._deliveries)

    def acknowledge(self, message: Any) -> None:
        self.acknowledged.append(message.message_id)

    def extend_lease(self, message: Any, duration: float) -> None:
        del message, duration


def _delivery(
    message_id: str = "msg-abc",
    payload: dict[str, str] | None = None,
    delivery_count: int = 1,
) -> Any:
    message = SimpleNamespace(
        message_id=message_id,
        payload=payload or {"job_id": str(uuid4()), "workspace_id": str(uuid4())},
        metadata=SimpleNamespace(
            topic="training-jobs",
            delivery_count=delivery_count,
            consumer_group="ml-training-worker",
        ),
    )
    return SimpleNamespace(accept=lambda: message)


@pytest.fixture(autouse=True)
def _clean_queue_env(monkeypatch):
    for name in (
        "ENV",
        "VERCEL",
        "VERCEL_DEPLOYMENT_ID",
        "VERCEL_QUEUE_TOKEN",
        "VERCEL_REGION",
        "ML_TRAINING_QUEUE_TOPIC",
        "ML_TRAINING_CONSUMER_GROUP",
        "ML_TRAINING_QUEUE_REGION",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _isolate_logging_state():
    """Isolate logging state between tests to prevent cross-test contamination.

    Other test modules (e.g. test_auth_api.py) may mutate the global logging
    configuration (logger levels, handlers, disabled flags) without restoring
    it. This fixture snapshots and restores the training-related loggers so
    that ``caplog`` capture works reliably in this module regardless of test
    ordering.
    """
    target_loggers = (
        "ml_project.training.outbox",
        "ml_project.training.worker",
    )
    snapshots = {}
    for name in target_loggers:
        lg = logging.getLogger(name)
        snapshots[name] = (
            lg.level,
            list(lg.handlers),
            lg.propagate,
            lg.disabled,
        )
    root = logging.getLogger()
    root_snapshot = (root.level, list(root.handlers))

    yield

    for name, (level, handlers, propagate, disabled) in snapshots.items():
        lg = logging.getLogger(name)
        lg.setLevel(level)
        lg.handlers = list(handlers)
        lg.propagate = propagate
        lg.disabled = disabled
    root = logging.getLogger()
    root.setLevel(root_snapshot[0])
    root.handlers = list(root_snapshot[1])


# ---------------------------------------------------------------------------
# Client configuration (the root cause)
# ---------------------------------------------------------------------------


def test_consumer_omits_deployment_partition_without_deployment_id():
    """A daemon has no ``VERCEL_DEPLOYMENT_ID``; polling must still work."""
    kwargs = outbox.queue_client_kwargs(consumer=True)
    from vercel.queue import ALL_DEPLOYMENTS

    assert kwargs["deployment"] is ALL_DEPLOYMENTS
    assert kwargs["region"] == outbox.DEFAULT_QUEUE_REGION


def test_consumer_omits_deployment_partition_even_when_one_is_present():
    """The fetcher is deprecated; the consumer never pins to a deployment."""
    import os

    os.environ["VERCEL_DEPLOYMENT_ID"] = "dpl_123"
    try:
        from vercel.queue import ALL_DEPLOYMENTS

        assert outbox.queue_client_kwargs(consumer=True)["deployment"] is ALL_DEPLOYMENTS
    finally:
        os.environ.pop("VERCEL_DEPLOYMENT_ID", None)


def test_producer_pins_to_current_deployment_when_available():
    import os

    os.environ["VERCEL_DEPLOYMENT_ID"] = "dpl_123"
    try:
        assert outbox.queue_client_kwargs(consumer=False)["deployment"] == "dpl_123"
    finally:
        os.environ.pop("VERCEL_DEPLOYMENT_ID", None)


def test_region_and_names_are_environment_driven(monkeypatch):
    monkeypatch.setenv("ML_TRAINING_QUEUE_TOPIC", "training-jobs-preview")
    monkeypatch.setenv("ML_TRAINING_CONSUMER_GROUP", "ml-training-worker-preview")
    monkeypatch.setenv("ML_TRAINING_QUEUE_REGION", "fra1")

    kwargs = outbox.queue_client_kwargs(consumer=True)
    assert kwargs["region"] == "fra1"

    consumer = outbox.VercelQueueConsumer()
    assert consumer.topic == "training-jobs-preview"
    assert consumer.consumer_group == "ml-training-worker-preview"

    assert outbox.describe_queue_configuration()["topic"] == "training-jobs-preview"


def test_old_queue_client_raises_deployment_resolution_error_without_deployment_id(
    monkeypatch,
):
    """Reproduce the original failure.

    ``QueueClient()`` defaults ``deployment=CURRENT_DEPLOYMENT``, which resolves
    ``VERCEL_DEPLOYMENT_ID``. A Vercel Daemon never receives that variable, so
    the old client raised ``DeploymentResolutionError`` on the first poll and
    could never lease a training message.
    """
    monkeypatch.delenv("VERCEL_DEPLOYMENT_ID", raising=False)
    monkeypatch.delenv("VERCEL_QUEUE_TOKEN", raising=False)
    monkeypatch.setenv("VERCEL_REGION", "iad1")

    from vercel.queue import DeploymentResolutionError
    from vercel.queue.sync import QueueClient

    client = QueueClient(region="iad1", token="dummy-token")
    # ``poll`` is a generator: consume it to actually run the request path.
    with pytest.raises(DeploymentResolutionError):
        list(client.poll("training-jobs", "ml-training-worker", limit=1))


def test_fixed_queue_client_does_not_require_deployment_id(monkeypatch):
    """The fixed consumer client omits the deployment partition
    (``deployment=ALL_DEPLOYMENTS``) and therefore works without
    ``VERCEL_DEPLOYMENT_ID`` on a daemon host.

    With no real broker reachable the poll fails at transport/auth, but it must
    never fail with ``DeploymentResolutionError`` (the original bug).
    """
    monkeypatch.delenv("VERCEL_DEPLOYMENT_ID", raising=False)
    monkeypatch.delenv("VERCEL_QUEUE_TOKEN", raising=False)
    monkeypatch.setenv("VERCEL_REGION", "iad1")

    from vercel.queue import ALL_DEPLOYMENTS
    from vercel.queue._internal.errors import DeploymentResolutionError
    from vercel.queue.sync import QueueClient

    client = QueueClient(region="iad1", token="dummy-token", deployment=ALL_DEPLOYMENTS)
    with pytest.raises(Exception) as exc_info:
        list(client.poll("training-jobs", "ml-training-worker", limit=1))
    assert not isinstance(exc_info.value, DeploymentResolutionError)


def test_consumer_poll_passes_topic_group_and_lease(monkeypatch):
    consumer = outbox.VercelQueueConsumer()
    recorder = _RecordingClient()
    monkeypatch.setattr(consumer, "_get_client", lambda: recorder)

    consumer.poll(limit=5)

    topic, group, limit, lease = recorder.polls[0]
    assert (topic, group, limit) == ("training-jobs", "ml-training-worker", 5)
    assert lease == 300.0


def test_consumer_accepts_delivery_and_acknowledges_it(monkeypatch):
    consumer = outbox.VercelQueueConsumer()
    recorder = _RecordingClient(deliveries=[_delivery(message_id="msg-1", delivery_count=2)])
    monkeypatch.setattr(consumer, "_get_client", lambda: recorder)

    messages = consumer.poll(limit=1)

    assert len(messages) == 1
    assert messages[0].message_id == "msg-1"
    assert messages[0].delivery_count == 2

    messages[0].acknowledge()
    assert recorder.acknowledged == ["msg-1"]
    # A second acknowledgement is a no-op, not a duplicate delete.
    messages[0].acknowledge()
    assert recorder.acknowledged == ["msg-1"]


# ---------------------------------------------------------------------------
# Publish semantics: never strand a queued job
# ---------------------------------------------------------------------------


class _FailingPublisher(outbox.OutboxPublisher):
    def __init__(self) -> None:
        self.calls = 0

    def publish(
        self,
        *,
        topic: str,
        payload: dict[str, Any],
        idempotency_key: str | None = None,
    ) -> str | None:
        del topic, payload, idempotency_key
        self.calls += 1
        raise RuntimeError("queue unreachable")


@contextmanager
def _capture_log_records(logger_name: str, level: int = logging.NOTSET):
    """Context manager that captures log records emitted by a specific logger.

    More robust than ``caplog`` when other test modules mutate global logging
    state (levels, handlers, disabled flags) between tests.
    """
    logger = logging.getLogger(logger_name)
    records: list[logging.LogRecord] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _CaptureHandler()
    old_level = logger.level
    old_handlers = list(logger.handlers)
    old_propagate = logger.propagate
    old_disabled = logger.disabled
    logger.setLevel(level)
    logger.handlers = [handler]
    logger.propagate = False
    logger.disabled = False
    try:
        yield records
    finally:
        logger.setLevel(old_level)
        logger.handlers = list(old_handlers)
        logger.propagate = old_propagate
        logger.disabled = old_disabled


def test_publish_outbox_entry_swallows_failure_and_reports_not_published():
    entry = SimpleNamespace(
        id=1,
        aggregate_id=uuid4(),
        topic="training-jobs",
        payload={"job_id": "abc"},
        idempotency_key="abc",
    )
    publisher = _FailingPublisher()

    with _capture_log_records("ml_project.training.outbox", logging.WARNING) as records:
        published, message_id = outbox.publish_outbox_entry(
            publisher, entry, reason="test"
        )

    assert published is False
    assert message_id is None
    assert publisher.calls == 1
    messages = [r.getMessage() for r in records]
    assert any("training.outbox.publish_failed" in m for m in messages)
    # Never leak the token/credential material in a publish failure log.
    assert not any("VERCEL_QUEUE_TOKEN" in m for m in messages)


def test_publish_outbox_entry_reports_message_id_on_success():
    entry = SimpleNamespace(
        id=2,
        aggregate_id=uuid4(),
        topic="training-jobs",
        payload={"job_id": "def"},
        idempotency_key="def",
    )

    published, message_id = outbox.publish_outbox_entry(
        outbox.LocalOutboxPublisher(), entry, reason="test"
    )

    assert published is True
    assert message_id is not None


# ---------------------------------------------------------------------------
# Worker loop resilience
# ---------------------------------------------------------------------------


def _worker(
    consumer: outbox.QueueConsumer, session_factory: Callable[[], Session]
) -> Worker:
    return Worker(session_factory=session_factory, consumer=consumer)


def test_worker_poll_failure_is_logged_and_does_not_kill_the_loop(monkeypatch):
    consumer = outbox.VercelQueueConsumer()
    recorder = _RecordingClient(
        raise_on_poll=RuntimeError(
            "Failed to resolve queue deployment ID. Provide 'deployment', set "
            "VERCEL_DEPLOYMENT_ID, or pass deployment=ALL_DEPLOYMENTS"
        )
    )
    monkeypatch.setattr(consumer, "_get_client", lambda: recorder)
    worker = _worker(consumer, sessionmaker())

    with _capture_log_records("ml_project.training.worker", logging.ERROR) as records:
        assert worker.run_once() is False
        assert worker.run_once() is False

    # The loop keeps running and the poll failure is visible in the logs.
    assert worker._poll_errors == 2
    messages = [r.getMessage() for r in records]
    assert any("training.queue_poll_failed" in m for m in messages)
    assert any("RuntimeError" in m for m in messages)


def test_worker_logs_message_receipt_with_job_id():
    job_id = uuid4()
    class _RecordingLocalConsumer(outbox.LocalQueueConsumer):
        def __init__(self) -> None:
            self.acknowledged: list[str] = []

        def acknowledge(self, message_id: str) -> None:
            self.acknowledged.append(message_id)

    consumer = _RecordingLocalConsumer()
    outbox.reset_local_bus()
    message_id = outbox.LocalOutboxPublisher().publish(
        topic="training-jobs",
        payload={"job_id": str(job_id), "workspace_id": str(uuid4())},
        idempotency_key=str(job_id),
    )
    assert message_id is not None
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    worker = _worker(consumer, session_factory)

    # The job does not exist in this database, so the message is acknowledged
    # and skipped -- but the receipt must still be logged.
    try:
        with _capture_log_records("ml_project.training.worker", logging.INFO) as records:
            worker.run_once()
        assert consumer.acknowledged == [message_id]
    finally:
        outbox.reset_local_bus()
        engine.dispose()
    messages = [r.getMessage() for r in records]
    assert any("training.message_received" in m for m in messages)
    assert any(str(job_id) in m for m in messages)


def test_queue_configuration_never_includes_tokens():
    description = outbox.describe_queue_configuration()
    rendered = repr(description).lower()
    assert "token" not in rendered
    assert "secret" not in rendered
    assert "key" not in rendered
