"""Background worker for durable ML training jobs.

The worker polls the training queue, atomically claims one job at a time, runs
the configured training implementation, and durably records the result before
acknowledging the queue message. It is designed to run as a Vercel Daemon but
can also be executed locally for testing.

Key guarantees:
* Atomic job claiming -- at most one worker processes a job.
* Idempotent message processing -- duplicate deliveries of an already-terminal
  job are acknowledged and skipped.
* Ack only after the result is durably committed to PostgreSQL.
* Retry and failure handling with bounded retry counts.
* Graceful shutdown on SIGTERM/SIGINT.
* Recovery of interrupted (stale ``running``) jobs and unpublished outbox
  entries on startup.
"""

from __future__ import annotations

import hashlib
import signal
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from ml_project.capabilities import segmentation, suitability
from ml_project.capabilities.ranking_training import train_ranking_experiment
from ml_project.capabilities.retraining import retrain_suitability
from ml_project.config import get_artifact_storage_settings
from ml_project.database import create_database_engine, create_session_factory
from ml_project.model_registry import (
    ModelRegistry,
    ModelVersionID,
    default_registry_root,
)
from ml_project.models import TrainingJob
from ml_project.training import outbox
from ml_project.training.repository import (
    MODEL_TYPE_RANKING,
    MODEL_TYPE_SEGMENTATION,
    MODEL_TYPE_SUITABILITY,
    TrainingJobNotFound,
    bump_outbox_attempts,
    claim_training_job,
    complete_training_job,
    fail_training_job,
    get_training_job,
    is_lease_expired,
    list_pending_outbox,
    mark_outbox_published,
    refresh_heartbeat,
    requeue_expired_jobs,
    reset_training_job_to_queued,
)

DEFAULT_POLL_INTERVAL = 1.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_LEASE_DURATION_SECONDS = 300  # 5 minutes
LEASE_HEARTBEAT_INTERVAL_SECONDS = 60  # refresh heartbeat every 60s while running
#: How often the worker re-runs lease recovery + outbox publication.
DEFAULT_SWEEP_INTERVAL_SECONDS = 30.0
TRAINING_TOPIC = "training-jobs"


@dataclass
class TrainingResult:
    model_type: str
    dataset_fingerprint: str
    metrics: dict[str, Any]
    artifact_reference: str | None
    model_version_id: str | None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _get_training_session_factory():
    """Return a session factory bound to the configured database."""
    engine = create_database_engine()
    return create_session_factory(engine)


def build_training_job_config(job) -> dict[str, Any]:
    """Merge the stored training config with run-time defaults."""
    config = dict(job.training_config or {})
    config.setdefault("seed", 42)
    config.setdefault("workspace_id", str(job.workspace_id))
    return config


# ---------------------------------------------------------------------------
# Training implementation dispatch (reuses existing ML modules)
# ---------------------------------------------------------------------------


def _try_upload_artifact_to_tigris(
    model_id: ModelVersionID, registry_root, metadata: dict[str, Any] | None = None
) -> str | None:
    """Upload a freshly registered experimental artifact to Tigris if configured.

    When ``ML_ARTIFACT_STORAGE_BACKEND=tigris`` this is *mandatory*: the upload
    and checksum verification must succeed, otherwise a
    :class:`RuntimeError` is raised so the training job is retried/failed
    instead of being silently marked succeeded without a durable artifact.

    Both objects that make a version *registered* are written: the model
    artifact and the ``metadata.json`` completion marker. Without the marker
    the version would never be listed by :meth:`list_versions`, so the upload
    would be a silent no-op for production inference.

    Returns the Tigris object key of the model artifact when uploaded
    successfully. Local (non-Tigris) storage returns ``None`` so the artifact
    reference falls back to the registry model version id.
    """
    try:
        settings = get_artifact_storage_settings()
    except RuntimeError:
        return None
    if not settings.is_tigris:
        return None
    from ml_project.artifact_storage import get_artifact_storage

    storage = get_artifact_storage(settings, read_only=False)
    version = model_id.version
    # The flat registry artifact name is ``{name}__{version}.joblib``.
    artifact_path = registry_root / "artifacts" / f"{model_id.metadata_id}.joblib"
    if not artifact_path.is_file():
        raise RuntimeError(
            f"Artifact file not found for {model_id.metadata_id}; cannot upload to Tigris."
        )
    data = artifact_path.read_bytes()
    expected_sha = hashlib.sha256(data).hexdigest()
    key = storage.location_for(version).model_key
    # Upload is atomic (create-only) and verifies SHA-256 after upload.
    storage.upload_model(version, data)
    if not storage.verify_model_sha256(version, expected_sha):
        raise RuntimeError(
            f"Checksum verification failed after uploading artifact for {model_id.metadata_id} to Tigris."
        )
    if metadata is not None:
        # Metadata is the registration completion marker; write it only after
        # the artifact is verified so an incomplete registration is never
        # visible as a complete version.
        storage.upload_metadata(version, metadata)
        stored = storage.download_metadata(version)
        if stored.get("artifact", {}).get("sha256") != expected_sha:
            raise RuntimeError(
                f"Metadata verification failed after uploading artifact for {model_id.metadata_id} to Tigris."
            )
    return key


def _run_suitability(session: Session, workspace_id: UUID, config: dict[str, Any]) -> TrainingResult:
    seed = int(config.get("seed", 42))
    experiment_id = f"durable_{uuid.uuid4().hex[:12]}"
    registry_root = default_registry_root()
    reports_dir = None  # existing harness default (reports/experiments)

    result = retrain_suitability(
        session,
        workspace_id=workspace_id,
        registry_root=registry_root,
        experiment_id=experiment_id,
        seed=seed,
        reports_dir=reports_dir,
    )

    model_version_id = result["model_version_id"].split("__", 1)[1]
    model_id = ModelVersionID(suitability.MODEL_NAME, model_version_id)
    metadata = ModelRegistry(registry_root).get_model_metadata(model_id)

    # Pull the real cross-validation metrics from the registered snapshot.
    registered_metrics = metadata.get("metrics") or {}
    metrics = {
        "macro_f1": registered_metrics.get("macro_f1"),
        "balanced_accuracy": registered_metrics.get("balanced_accuracy"),
    }

    # Upload artifact (+ metadata marker) to Tigris when configured. This is
    # mandatory: any failure raises here, before the job can be marked
    # succeeded, so a job never reports success without a durable, checksum-
    # verified artifact.
    artifact_reference = _try_upload_artifact_to_tigris(model_id, registry_root, metadata)
    # For non-Tigris storage, fall back to the registry model version id.
    if artifact_reference is None:
        artifact_reference = result["model_version_id"]

    return TrainingResult(
        model_type=MODEL_TYPE_SUITABILITY,
        dataset_fingerprint=result["dataset_fingerprint"],
        metrics=metrics,
        artifact_reference=artifact_reference,
        model_version_id=model_version_id,
    )


def _run_ranking(session: Session, workspace_id: UUID, config: dict[str, Any]) -> TrainingResult:
    experiment_id = f"durable_{uuid.uuid4().hex[:12]}"
    outcome = train_ranking_experiment(
        session,
        workspace_id=workspace_id,
        experiment_id=experiment_id,
    )

    metrics = {
        "experiment_id": outcome["experiment_id"],
        "dataset_fingerprint": outcome["dataset_fingerprint"],
        "n_folds": outcome["n_folds"],
        "partial": outcome["partial"],
        "failures": outcome["failures"],
    }
    model_aggregates = {}
    for model_name, model_result in (outcome.get("models") or {}).items():
        model_aggregates[model_name] = model_result.get("aggregate", {})
    metrics["models"] = model_aggregates

    return TrainingResult(
        model_type=MODEL_TYPE_RANKING,
        dataset_fingerprint=outcome["dataset_fingerprint"],
        metrics=metrics,
        artifact_reference=outcome["experiment_id"],
        model_version_id=None,
    )


def _run_segmentation(session: Session, workspace_id: UUID, config: dict[str, Any]) -> TrainingResult:
    from sqlalchemy import select

    from ml_project.models import Candidate

    candidates = list(
        session.scalars(
            select(Candidate).where(Candidate.workspace_id == workspace_id)
        ).all()
    )
    result = segmentation.segment_candidates(candidates)

    metrics = {
        "n_candidates": result.get("n_candidates"),
        "n_clusters": result.get("n_clusters"),
        "silhouette_score": result.get("silhouette_score"),
        "segments": result.get("segments"),
    }
    fingerprint = segmentation.training_readiness(candidates, workspace_id=workspace_id).get(
        "dataset_fingerprint"
    )

    return TrainingResult(
        model_type=MODEL_TYPE_SEGMENTATION,
        dataset_fingerprint=fingerprint or "",
        metrics=metrics,
        artifact_reference=None,
        model_version_id=None,
    )


def run_training(job, session: Session) -> TrainingResult:
    """Run one training job end-to-end using the existing ML implementations.

    Raises on failure so the caller can handle retries. No model is promoted;
    experimental snapshots remain separate from the active serving model.
    """
    config = build_training_job_config(job)
    workspace_id = job.workspace_id

    if job.model_type == MODEL_TYPE_SUITABILITY:
        return _run_suitability(session, workspace_id, config)
    if job.model_type == MODEL_TYPE_RANKING:
        return _run_ranking(session, workspace_id, config)
    if job.model_type == MODEL_TYPE_SEGMENTATION:
        return _run_segmentation(session, workspace_id, config)
    raise ValueError(f"Unsupported model type: {job.model_type!r}")


# ---------------------------------------------------------------------------
# Message processing
# ---------------------------------------------------------------------------


def _terminal(status: str) -> bool:
    return status in {"succeeded", "failed", "cancelled"}


_TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})


def _refresh_heartbeat_loop(
    session_factory: Callable[[], Session], job_id: UUID, stop: threading.Event
) -> None:
    """Periodically refresh the heartbeat for a running job.

    Runs in a daemon thread so a long-running training job keeps its lease
    valid and is not mistaken for a crashed worker.
    """
    while not stop.is_set():
        stop.wait(LEASE_HEARTBEAT_INTERVAL_SECONDS)
        if stop.is_set():
            break
        try:
            with session_factory() as session:
                job = session.get(TrainingJob, job_id)
                if job is not None and job.status == "running":
                    refresh_heartbeat(session, job)
                    session.commit()
        except BaseException:  # noqa: BLE001 - heartbeat failure is non-fatal
            print("[ml-training-worker] heartbeat refresh failed; will retry next interval")


def _attempt_has_lease(job: TrainingJob | None) -> bool:
    """True if ``job`` is still ``running`` under a valid worker lease.

    Used as a fencing check after a long training attempt: if the lease
    expired while training ran, another worker may have recovered the job, so
    this attempt must not write a terminal result or bump the retry count.
    """
    return job is not None and job.status == "running" and not is_lease_expired(job)


def _current_attempt_has_lease(
    session: Session, job_id: UUID, workspace_id: UUID | None
) -> bool:
    """Fencing check that reads the *current* row, not the identity-map copy.

    During training the job object was loaded into the session's identity map
    as ``running``. A plain ``session.get`` would return that stale copy. The
    fencing decision must reflect what is committed right now, so this issues a
    ``SELECT ... FOR UPDATE`` style fresh read (no eager refresh of relations is
    needed) and evaluates the lease on that row.
    """
    statement = select(TrainingJob).where(TrainingJob.id == job_id)
    if workspace_id is not None:
        statement = statement.where(TrainingJob.workspace_id == workspace_id)
    fresh = session.execute(
        statement.execution_options(populate_existing=True)
    ).scalar_one_or_none()
    return _attempt_has_lease(fresh)


def process_message(
    message: outbox.QueuedMessage,
    session_factory: Callable[[], Session],
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> None:
    """Process one queue message: claim, train, record result, acknowledge.

    Acknowledgement contract (exactly one outcome per delivery):

    * The message is acknowledged after the result is durably committed, both
      for success and for final failure.
    * While retries remain the message is *not* acknowledged; the queue
      redelivers it after its visibility timeout so ``process_message`` picks
      the job up again. The retry counter is preserved on the job row, so a
      redelivered message never double-counts an attempt for the same failure.
    * A duplicate delivery for an already-terminal job, or for an in-flight job
      whose lease is still valid and owned by another attempt, is acknowledged
      and skipped (the atomic claim is the only point that starts an attempt).

    Idempotent: re-processing a message for an already-terminal job cannot
    change the job's state or its retry count.
    """
    payload = message.payload or {}
    job_id_raw = payload.get("job_id")
    workspace_id_raw = payload.get("workspace_id")
    if job_id_raw is None:
        # Malformed message: cannot recover, acknowledge to stop redelivery.
        message.acknowledge()
        return
    job_id = UUID(str(job_id_raw))
    workspace_id = (
        UUID(str(workspace_id_raw)) if workspace_id_raw else None
    )

    def _fetch_job(session: Session) -> TrainingJob | None:
        if workspace_id is not None:
            try:
                return get_training_job(session, job_id, workspace_id)
            except TrainingJobNotFound:
                return None
        return session.get(TrainingJob, job_id)

    def _in_use(session: Session) -> bool:
        """True if this job is still claimed by an attempt with a valid lease."""
        return _current_attempt_has_lease(session, job_id, workspace_id)

    with session_factory() as session:
        job = _fetch_job(session)
        if job is None:
            message.acknowledge()
            return

        # Duplicate delivery of an already-terminal job: nothing to do.
        if _terminal(job.status):
            message.acknowledge()
            return

        # Atomic claim: queued -> running. Concurrent workers lose this race.
        claimed = claim_training_job(session, job_id)
        session.commit()

        if claimed is None:
            # Job was not queued. Re-check: an expired-lease running job is
            # recovered inline; otherwise this is a duplicate delivery of an
            # in-flight or terminal job.
            job = _fetch_job(session)
            if job is not None and job.status == "running" and is_lease_expired(job):
                reset_training_job_to_queued(session, job)
                session.commit()
                claimed = claim_training_job(session, job_id)
                session.commit()
            if claimed is None:
                # Claiming requires a fresh read: the preceding update may have
                # expired the first read's rows on this connection.
                job = _fetch_job(session)
                if _attempt_has_lease(job):
                    # Another attempt owns the job with a valid lease. Do not
                    # drop this message: the per-job lease (not the queue
                    # message) owns recovery, and leaving it unacknowledged lets
                    # the queue redeliver it without disturbing active work.
                    return
                message.acknowledge()
                return

        # Start heartbeat refresh for the duration of training.
        stop_heartbeat = threading.Event()
        heartbeat_thread = threading.Thread(
            target=_refresh_heartbeat_loop,
            args=(session_factory, job_id, stop_heartbeat),
            daemon=True,
        )
        heartbeat_thread.start()

        try:
            result = run_training(claimed, session)
            # Do not let a late success overwrite a state another attempt set
            # after this attempt's lease expired (lease-based fencing).
            if not _in_use(session):
                session.rollback()
                return
            complete_training_job(
                session,
                claimed,
                metrics=result.metrics,
                artifact_reference=result.artifact_reference,
            )
            session.commit()
        except BaseException as exc:  # noqa: BLE001 - durably record failures
            # Never leave the session in a failed transaction for the next use.
            session.rollback()
            if not _in_use(session):
                # This attempt lost its lease; another attempt owns the job now.
                # Do not overwrite its state or bump somebody else's retry count.
                return
            job = _fetch_job(session)
            if job is None:
                message.acknowledge()
                return
            # retry_count records the number of attempts made for this job.
            attempt_retry_count = int(job.retry_count or 0) + 1
            fail_training_job(
                session,
                job,
                error_details=str(exc),
                retry_count=attempt_retry_count,
                max_retries=max_retries,
            )
            session.commit()
            if attempt_retry_count > max_retries:
                # Retries exhausted: the failure is terminal, acknowledge.
                message.acknowledge()
            # Otherwise leave the message unacknowledged so the queue redelivers
            # it after the visibility timeout and the job is attempted again.
            return
        finally:
            stop_heartbeat.set()
            heartbeat_thread.join(timeout=5)

        # Success was committed durably: acknowledge exactly once here.
        message.acknowledge()


# ---------------------------------------------------------------------------
# Outbox recovery
# ---------------------------------------------------------------------------


def recover_unpublished_outbox(
    session_factory: Callable[[], Session],
    publisher: outbox.OutboxPublisher | None = None,
) -> int:
    """Publish any outbox entries still marked ``pending``.

    Called on worker startup and periodically by the worker loop so a job whose
    publication never happened (API crashed after commit, queue outage, or a
    recovered job re-queued by ``requeue_expired_jobs``) reaches the queue.

    Duplicate-publication control: an entry is published **once** and is
    immediately flipped to ``published``; a failure bumps ``attempts`` and
    leaves it ``pending`` for the next sweep. Because the flip is committed
    right after the publish, an overlapping sweep cannot re-publish an entry
    already marked ``published``. Any residual duplicate is harmless: the
    message is idempotency-keyed and the worker's atomic claim prevents
    duplicate training.

    Entries whose job is already terminal are retired without publishing, so a
    stale intent never resurrects a finished job. Entries for a job held under
    a *valid* lease are skipped, because publishing would only produce a
    message the atomic claim immediately declines.
    """
    publisher = publisher or outbox.get_outbox_publisher()
    published = 0
    with session_factory() as session:
        entries = list_pending_outbox(session)
        for entry in entries:
            job = session.get(TrainingJob, entry.aggregate_id)
            if job is None or job.status in _TERMINAL_STATUSES:
                mark_outbox_published(session, entry, message_id=None)
                session.commit()
                continue
            if job.status == "running" and not is_lease_expired(job):
                continue
            try:
                message_id = publisher.publish(
                    topic=entry.topic,
                    payload=dict(entry.payload or {}),
                    idempotency_key=entry.idempotency_key,
                )
                mark_outbox_published(session, entry, message_id=message_id)
                session.commit()
                published += 1
            except BaseException as exc:  # noqa: BLE001 - keep trying remaining entries
                try:
                    session.rollback()
                except BaseException:  # noqa: BLE001 - rollback is best-effort
                    print(f"[ml-training-worker] rollback failed for outbox {entry.id}")
                try:
                    bump_outbox_attempts(session, entry, error=str(exc))
                    session.commit()
                except BaseException:  # noqa: BLE001 - diagnostics only
                    print(
                        f"[ml-training-worker] could not record outbox failure {entry.id}"
                    )
    return published


# ---------------------------------------------------------------------------
# Worker loop
# ---------------------------------------------------------------------------


class Worker:
    """Long-running training worker with graceful shutdown."""

    def __init__(
        self,
        *,
        session_factory: Callable[[], Session] | None = None,
        consumer: outbox.QueueConsumer | None = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        max_retries: int = DEFAULT_MAX_RETRIES,
        lease_duration: float = DEFAULT_LEASE_DURATION_SECONDS,
        sweep_interval: float = DEFAULT_SWEEP_INTERVAL_SECONDS,
    ) -> None:
        self.session_factory = session_factory or _get_training_session_factory()
        self.consumer = consumer or outbox.get_queue_consumer()
        self.poll_interval = poll_interval
        self.max_retries = max_retries
        self.sweep_interval = sweep_interval
        self.shutdown = threading.Event()
        self._processed = 0
        self._errors = 0
        self._last_sweep: float = 0.0

    def _install_signal_handlers(self) -> None:
        def handle(signum, frame):
            self.shutdown.set()

        signal.signal(signal.SIGTERM, handle)
        try:
            signal.signal(signal.SIGINT, handle)
        except (ValueError, OSError):
            # SIGINT may not be available on non-main threads / Windows.
            pass

    def recover(self) -> None:
        """Recover interrupted jobs and unpublished outbox entries on startup.

        Recovery uses ``requeue_expired_jobs`` so every recovered job gets a
        pending outbox record in the same transaction; the outbox sweep below
        then republishes it. This closes the gap where a recovered job would sit
        in ``queued`` with nothing to drive it when the queue is reachable.
        """
        with self.session_factory() as session:
            stale = requeue_expired_jobs(session)
            session.commit()
        try:
            recover_unpublished_outbox(self.session_factory)
        except BaseException:  # noqa: BLE001 - queue unavailable at startup
            print("[ml-training-worker] outbox recovery deferred; queue unavailable")
        if stale:
            print(f"[ml-training-worker] requeued {len(stale)} stalled job(s)")

    def sweep(self) -> int:
        """Periodic recovery: requeue expired jobs, then publish pending outbox.

        Cheap enough to run on every few seconds because both queries are
        indexed on status. Returns the number of messages published.
        """
        with self.session_factory() as session:
            requeue_expired_jobs(session)
            session.commit()
        try:
            return recover_unpublished_outbox(self.session_factory)
        except BaseException:  # noqa: BLE001 - queue unavailable; retry next sweep
            print("[ml-training-worker] outbox sweep deferred; queue unavailable")
            return 0

    def run_once(self) -> bool:
        """Poll for and process a single message. Returns True if a message was handled."""
        messages = self.consumer.poll(limit=5)
        if not messages:
            return False
        for message in messages:
            if self.shutdown.is_set():
                break
            try:
                process_message(message, self.session_factory, max_retries=self.max_retries)
                self._processed += 1
            except BaseException as exc:  # noqa: BLE001 - never kill the worker loop
                self._errors += 1
                print(f"[ml-training-worker] error processing {message.message_id}: {exc}")
                try:
                    message.acknowledge()
                except BaseException:  # noqa: BLE001 - best-effort ack on error
                    print(
                        f"[ml-training-worker] could not acknowledge {message.message_id}"
                    )
        return True

    def run(self, *, once: bool = False) -> None:
        """Run the worker loop until shutdown is requested."""
        self._install_signal_handlers()
        self.recover()
        print(
            f"[ml-training-worker] started (poll_interval={self.poll_interval}s, "
            f"max_retries={self.max_retries})"
        )
        try:
            while not self.shutdown.is_set():
                self._maybe_sweep()
                handled = self.run_once()
                if not handled:
                    self.shutdown.wait(self.poll_interval)
                if once:
                    break
        finally:
            print(
                f"[ml-training-worker] shutting down "
                f"(processed={self._processed}, errors={self._errors})"
            )

    def _maybe_sweep(self) -> None:
        """Run the periodic lease-recovery + outbox sweep when due."""
        now = time.monotonic()
        if now - self._last_sweep < self.sweep_interval:
            return
        self._last_sweep = now
        self.sweep()


def main() -> None:
    Worker().run()


if __name__ == "__main__":
    main()
