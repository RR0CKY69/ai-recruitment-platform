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
import logging
import signal
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ml_project.models import TrainingOutbox

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from ml_project.capabilities import segmentation, suitability
from ml_project.capabilities.ranking_training import train_ranking_experiment
from ml_project.capabilities.retraining import (
    RetrainingNotEligible,
    latest_successful_snapshot,
    retrain_suitability,
)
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
    refresh_heartbeat,
    requeue_expired_jobs,
    requeue_stranded_jobs,
    reset_training_job_to_queued,
)

DEFAULT_POLL_INTERVAL = 1.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_LEASE_DURATION_SECONDS = 300  # 5 minutes
LEASE_HEARTBEAT_INTERVAL_SECONDS = 60  # refresh heartbeat every 60s while running
#: How often the worker re-runs lease recovery + outbox publication.
DEFAULT_SWEEP_INTERVAL_SECONDS = 30.0
TRAINING_TOPIC = outbox.DEFAULT_TRAINING_TOPIC

logger = logging.getLogger("ml_project.training.worker")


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
    registry_root = default_registry_root()
    from ml_project.feature_extraction import build_training_dataset
    from ml_project.training_harness import dataset_fingerprint
    dataset = build_training_dataset(session, workspace_id=workspace_id)
    fingerprint = dataset_fingerprint(dataset, workspace_id=workspace_id)
    existing = latest_successful_snapshot(
        registry_root,
        model_name="candidate-ranking",
        workspace_id=workspace_id,
    )
    if existing and existing.get("dataset_fingerprint") == fingerprint:
        raise RetrainingNotEligible(
            ["The eligible dataset fingerprint has not changed since the last successful ranking run."]
        )
    outcome = train_ranking_experiment(
        session,
        workspace_id=workspace_id,
        experiment_id=experiment_id,
        registry_root=registry_root,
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

    registered = outcome.get("registered_model") or {}
    model_version_id = registered.get("model_version")
    artifact_reference = outcome["experiment_id"]
    if model_version_id:
        model_id = ModelVersionID(
            registered["model_name"], str(model_version_id)
        )
        artifact_reference = _try_upload_artifact_to_tigris(
            model_id,
            registry_root,
            ModelRegistry(registry_root).get_model_metadata(model_id),
        ) or model_id.metadata_id

    return TrainingResult(
        model_type=MODEL_TYPE_RANKING,
        dataset_fingerprint=outcome["dataset_fingerprint"],
        metrics=metrics,
        artifact_reference=artifact_reference,
        model_version_id=model_version_id,
    )


def _run_segmentation(session: Session, workspace_id: UUID, config: dict[str, Any]) -> TrainingResult:
    from sqlalchemy import select

    from ml_project.models import Candidate

    candidates = list(
        session.scalars(
            select(Candidate).where(Candidate.workspace_id == workspace_id)
        ).all()
    )
    registry_root = default_registry_root()
    readiness = segmentation.training_readiness(
        candidates, workspace_id=workspace_id
    )
    existing = latest_successful_snapshot(
        registry_root,
        model_name=segmentation.SEGMENTATION_MODEL_NAME,
        workspace_id=workspace_id,
    )
    if existing and existing.get("dataset_fingerprint") == readiness.get("dataset_fingerprint"):
        raise RetrainingNotEligible(
            ["The eligible dataset fingerprint has not changed since the last successful segmentation run."]
        )
    outcome = segmentation.train_segmentation_snapshot(
        candidates,
        workspace_id=workspace_id,
        registry_root=registry_root,
    )

    metrics = {
        "n_candidates": outcome.get("n_candidates"),
        "n_clusters": outcome.get("n_clusters"),
        "silhouette_score": outcome.get("silhouette_score"),
    }
    model_id = ModelVersionID(
        segmentation.SEGMENTATION_MODEL_NAME,
        str(outcome["model_version"]),
    )
    artifact_reference = _try_upload_artifact_to_tigris(
        model_id,
        registry_root,
        ModelRegistry(registry_root).get_model_metadata(model_id),
    ) or model_id.metadata_id

    return TrainingResult(
        model_type=MODEL_TYPE_SEGMENTATION,
        dataset_fingerprint=outcome["dataset_fingerprint"] or "",
        metrics=metrics,
        artifact_reference=artifact_reference,
        model_version_id=outcome["model_version"],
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
                    logger.info(
                        "training.job_heartbeat job_id=%s lease_seconds=%s",
                        job_id,
                        DEFAULT_LEASE_DURATION_SECONDS,
                    )
        except BaseException:  # noqa: BLE001 - heartbeat failure is non-fatal
            logger.warning(
                "training.heartbeat_refresh_failed job_id=%s; will retry next interval",
                job_id,
                exc_info=True,
            )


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


def _register_in_shared_registry(
    session: Session, job: TrainingJob, result: TrainingResult
) -> None:
    """Mirror the just-trained model into the shared PostgreSQL registry.

    Best-effort in local/test mode (no Tigris): the registration row is still
    written so the API can discover it. In Tigris mode any upload/verification
    failure raises, which the caller records as a failed attempt -- a job is
    never marked succeeded without a durable, verified artifact.
    """
    if not result.model_version_id:
        logger.warning(
            "training.shared_registry_skipped job_id=%s reason=no_model_version",
            job.id,
        )
        return
    from ml_project.registered_model_registry import model_name_for_type
    from ml_project.training.shared_registry import (
        SharedRegistryError,
        sync_local_registration_to_shared,
    )

    local_root = default_registry_root()
    model_name = model_name_for_type(job.model_type)
    version = str(result.model_version_id)
    if not (local_root / "artifacts" / f"{model_name}__{version}.joblib").is_file():
        # No local artifact was produced (e.g. a trainer that raised before
        # writing, or a test stub). There is nothing to upload, so the job must
        # be reported as failed rather than silently marked succeeded.
        raise SharedRegistryError(
            f"Local artifact missing for {model_name} {version}; cannot register."
        )

    registration = sync_local_registration_to_shared(
        session,
        workspace_id=job.workspace_id,
        job=job,
        model_name=model_name,
        version=version,
        local_registry_root=local_root,
        attempt_id=job.active_attempt_id,
    )
    logger.info(
        "training.shared_registry_registered job_id=%s model_name=%s version=%s "
        "artifact_key=%s already_registered=%s",
        job.id,
        registration.model_name,
        registration.version,
        registration.artifact_key,
        registration.already_registered,
    )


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
    logger.info(
        "training.message_decoded message_id=%s payload_keys=%s",
        message.message_id,
        sorted(payload.keys()),
    )
    logger.info(
        "training.message_received message_id=%s topic=%s delivery_count=%s job_id=%s workspace_id=%s",
        message.message_id,
        getattr(message, "topic", None),
        getattr(message, "delivery_count", None),
        job_id_raw,
        workspace_id_raw,
    )
    if job_id_raw is None:
        # Malformed message: cannot recover, acknowledge to stop redelivery.
        logger.error(
            "training.message_malformed message_id=%s topic=%s reason=missing_job_id keys=%s",
            message.message_id,
            getattr(message, "topic", None),
            sorted(payload.keys()),
        )
        message.acknowledge()
        return
    try:
        job_id = UUID(str(job_id_raw))
        workspace_id = UUID(str(workspace_id_raw)) if workspace_id_raw else None
    except (TypeError, ValueError):
        # A non-UUID job id can never match a row; retrying cannot fix it.
        logger.error(
            "training.message_invalid_job_id message_id=%s job_id=%r workspace_id=%r",
            message.message_id,
            job_id_raw,
            workspace_id_raw,
        )
        message.acknowledge()
        return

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
            logger.warning(
                "training.message_job_not_found message_id=%s job_id=%s workspace_id=%s action=ack",
                message.message_id,
                job_id,
                workspace_id,
            )
            message.acknowledge()
            return

        # Duplicate delivery of an already-terminal job: nothing to do.
        if _terminal(job.status):
            logger.info(
                "training.message_duplicate_terminal message_id=%s job_id=%s status=%s action=ack",
                message.message_id,
                job_id,
                job.status,
            )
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
                logger.warning(
                    "training.claim_recovering_expired_lease job_id=%s message_id=%s",
                    job_id,
                    message.message_id,
                )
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
                    logger.info(
                        "training.claim_lost_to_active_lease job_id=%s message_id=%s status=%s action=leave_unacked",
                        job_id,
                        message.message_id,
                        job.status if job is not None else None,
                    )
                    return
                logger.info(
                    "training.claim_declined job_id=%s message_id=%s status=%s action=ack",
                    job_id,
                    message.message_id,
                    job.status if job is not None else None,
                )
                message.acknowledge()
                return

        logger.info(
            "training.claim_succeeded job_id=%s message_id=%s model_type=%s workspace_id=%s retry_count=%s",
            job_id,
            message.message_id,
            claimed.model_type,
            claimed.workspace_id,
            claimed.retry_count,
        )

        # Start heartbeat refresh for the duration of training.
        stop_heartbeat = threading.Event()
        heartbeat_thread = threading.Thread(
            target=_refresh_heartbeat_loop,
            args=(session_factory, job_id, stop_heartbeat),
            daemon=True,
        )
        heartbeat_thread.start()

        try:
            logger.info(
                "training.run_started job_id=%s model_type=%s workspace_id=%s",
                job_id,
                claimed.model_type,
                claimed.workspace_id,
            )
            started = time.monotonic()
            result = run_training(claimed, session)
            elapsed = time.monotonic() - started
            logger.info(
                "training.artifact_uploaded job_id=%s artifact_reference=%s model_version_id=%s",
                job_id,
                result.artifact_reference,
                result.model_version_id,
            )
            # Do not let a late success overwrite a state another attempt set
            # after this attempt's lease expired (lease-based fencing).
            if not _in_use(session):
                logger.warning(
                    "training.success_discarded job_id=%s reason=lease_lost action=no_write",
                    job_id,
                )
                session.rollback()
                return
            # Commit the authoritative shared registry row *before* the job is
            # marked succeeded, so a job can never report success without a
            # discoverable, checksum-verified registration. This runs inside the
            # same transaction as the success transition.
            _register_in_shared_registry(session, claimed, result)
            complete_training_job(
                session,
                claimed,
                metrics=result.metrics,
                artifact_reference=result.artifact_reference,
            )
            session.commit()
            logger.info(
                "training.run_succeeded job_id=%s model_type=%s elapsed_seconds=%.2f artifact_reference=%s",
                job_id,
                result.model_type,
                elapsed,
                result.artifact_reference,
            )
        except BaseException as exc:  # noqa: BLE001 - durably record failures
            # Never leave the session in a failed transaction for the next use.
            session.rollback()
            if not _in_use(session):
                # This attempt lost its lease; another attempt owns the job now.
                # Do not overwrite its state or bump somebody else's retry count.
                logger.warning(
                    "training.failure_discarded job_id=%s reason=lease_lost error_type=%s",
                    job_id,
                    type(exc).__name__,
                )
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
            will_retry = attempt_retry_count <= max_retries
            logger.error(
                "training.run_failed job_id=%s message_id=%s attempt=%s max_retries=%s retry=%s status=%s error_type=%s error=%s",
                job_id,
                message.message_id,
                attempt_retry_count,
                max_retries,
                will_retry,
                job.status,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            if will_retry:
                # Leave the message unacknowledged so the queue redelivers it
                # after the visibility timeout and the job is attempted again.
                logger.info(
                    "training.retry_scheduled job_id=%s attempt=%s action=leave_unacked",
                    job_id,
                    attempt_retry_count,
                )
            else:
                # Retries exhausted: the failure is terminal, acknowledge.
                logger.info(
                    "training.retries_exhausted job_id=%s attempts=%s action=ack",
                    job_id,
                    attempt_retry_count,
                )
                message.acknowledge()
            return
        finally:
            stop_heartbeat.set()
            heartbeat_thread.join(timeout=5)

        # Success was committed durably: acknowledge exactly once here.
        message.acknowledge()
        logger.info(
            "training.message_acknowledged job_id=%s message_id=%s outcome=succeeded",
            job_id,
            message.message_id,
        )


# ---------------------------------------------------------------------------
# Outbox recovery
# ---------------------------------------------------------------------------


def _retire_outbox_entry(
    session: Session,
    entry: "TrainingOutbox",
    *,
    reason: str,
    log: logging.Logger,
) -> None:
    """Mark a dead intent ``cancelled`` so it is never published.

    A terminal (or missing) job must not be resurrected by a stale intent. The
    row is retired rather than marked ``published`` so it is not mistaken for a
    successful publication.
    """
    now = _utc_now()
    session.execute(
        update(_outbox_model())
        .where(
            _outbox_model().id == entry.id,
            _outbox_model().status == "pending",
        )
        .values(
            status="cancelled",
            last_error=reason,
            last_error_type="JobNotPublishable",
            publication_lease_token=None,
            publication_lease_expires_at=None,
            updated_at=now,
        )
    )
    session.flush()
    log.info(
        "training.outbox_retired outbox_id=%s job_id=%s reason=%s",
        entry.id,
        entry.aggregate_id,
        reason,
    )


def recover_unpublished_outbox(
    session_factory: Callable[[], Session],
    publisher: outbox.OutboxPublisher | None = None,
    *,
    limit: int = 100,
) -> int:
    """Publish outbox entries that are due and still ``pending``.

    Called on worker startup and periodically by the worker loop so a job whose
    publication never happened (API crashed after commit, queue outage, or a
    recovered job re-queued by ``requeue_expired_jobs``/``requeue_stranded_jobs``)
    reaches the queue.

    Guarantees:

    * **No external call inside a database transaction.** Each entry is claimed
      in a short transaction (``FOR UPDATE SKIP LOCKED`` on PostgreSQL, see
      :func:`claim_pending_outbox`), then the queue publish happens with no
      transaction open, then the result is recorded in a second short
      transaction. A slow queue can never hold row locks.
    * **Idempotent publication.** The ``pending`` guard in
      :func:`mark_outbox_published` means an entry is flipped exactly once, even
      with overlapping sweeps. A residual duplicate message is harmless: the
      worker's atomic claim prevents duplicate training.
    * **Crash-safe.** If the process dies after publishing but before recording
      it, the entry stays ``pending`` and is republished after its backoff. The
      idempotency key makes the redelivery a no-op at the queue.
    * **Bounded retries with backoff.** A failed publication bumps ``attempts``
      and schedules ``next_attempt_at`` with bounded exponential backoff + jitter;
      after ``MAX_OUTBOX_PUBLISH_ATTEMPTS`` the entry is ``failed`` and the job
      is flagged ``queue_recovery_status='exhausted'`` for an operator.
    * **Dead intents retired.** An entry whose job is terminal, archived, or
      missing is cancelled, never published.
    """
    from ml_project.training.repository import (  # local import: avoid cycle
        claim_pending_outbox,
        mark_outbox_published,
    )

    publisher = publisher or outbox.get_outbox_publisher()
    published = 0

    # 1. Lease a batch in one short transaction.
    with session_factory() as session:
        entries = claim_pending_outbox(session, limit=limit)
        leased = [(entry.id, entry.publication_lease_token) for entry in entries]
        session.commit()

    if not leased:
        return 0
    logger.info("training.outbox_sweep_start leased=%s", len(leased))

    for outbox_id, lease_token in leased:
        # 2. Read the entry + its job in a short transaction, with no queue call.
        with session_factory() as session:
            entry = session.get(_outbox_model(), outbox_id)
            if entry is None or entry.status != "pending":
                continue
            job = session.get(TrainingJob, entry.aggregate_id)
            if job is None:
                _retire_outbox_entry(session, entry, reason="job_missing", log=logger)
                session.commit()
                continue
            if job.status in _TERMINAL_STATUSES or job.archived_at is not None:
                _retire_outbox_entry(
                    session,
                    entry,
                    reason=f"job_terminal:{job.status}",
                    log=logger,
                )
                session.commit()
                continue
            if job.status == "running" and not is_lease_expired(job):
                # Publishing would only produce a message the atomic claim
                # immediately declines. Release the lease so a later sweep can
                # publish once the job is actually stranded again.
                entry.publication_lease_token = None
                entry.publication_lease_expires_at = None
                session.add(entry)
                session.commit()
                logger.debug(
                    "training.outbox_skipped outbox_id=%s job_id=%s reason=valid_lease",
                    entry.id,
                    entry.aggregate_id,
                )
                continue
            topic = entry.topic
            payload = dict(entry.payload or {})
            idempotency_key = entry.idempotency_key
            job_id = job.id
            session.commit()

        # 3. Publish with NO transaction open.
        try:
            message_id = publisher.publish(
                topic=topic,
                payload=payload,
                idempotency_key=idempotency_key,
            )
        except BaseException as exc:  # noqa: BLE001 - keep trying other entries
            with session_factory() as session:
                failed = session.get(_outbox_model(), outbox_id)
                if failed is not None:
                    bump_outbox_attempts(
                        session,
                        failed,
                        error=str(exc),
                        error_type=type(exc).__name__,
                        lease_token=lease_token,
                    )
                    session.commit()
            logger.error(
                "training.outbox_publish_failed outbox_id=%s job_id=%s topic=%s error_type=%s error=%s",
                outbox_id,
                job_id,
                topic,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            continue

        # 4. Record the publication in a second short transaction.
        with session_factory() as session:
            stored = session.get(_outbox_model(), outbox_id)
            if stored is not None and mark_outbox_published(
                session, stored, message_id=message_id, lease_token=lease_token
            ):
                published += 1
                logger.info(
                    "training.outbox_published outbox_id=%s job_id=%s topic=%s message_id=%s reason=sweep",
                    outbox_id,
                    job_id,
                    topic,
                    message_id,
                )
            session.commit()

    return published


def _outbox_model():
    """Return the ``TrainingOutbox`` model without a module-level import cycle."""
    from ml_project.models import TrainingOutbox

    return TrainingOutbox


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
        self._poll_errors = 0
        self._last_sweep: float = 0.0
        from ml_project.training.health import new_worker_id

        #: Stable non-secret identity for this process's health row.
        self.worker_id = new_worker_id()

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

        Three recovery classes run, each writing a durable pending intent in the
        same transaction as the status change, and then the outbox sweep below
        republishes them:

        * expired ``running`` jobs (:func:`requeue_expired_jobs`),
        * ``queued`` jobs whose message was published but never claimed
          (:func:`requeue_stranded_jobs`) -- the confirmed production defect,
        * ``pending`` outbox entries from a crash or queue outage
          (:func:`recover_unpublished_outbox`).
        """
        with self.session_factory() as session:
            stale = requeue_expired_jobs(session)
            stranded = requeue_stranded_jobs(session)
            session.commit()
        if stale:
            logger.warning("training.requeued_stalled_jobs count=%s", len(stale))
        if stranded:
            logger.warning(
                "training.requeued_stranded_queued_jobs count=%s job_ids=%s",
                len(stranded),
                [str(job.id) for job in stranded],
            )
        try:
            published = recover_unpublished_outbox(self.session_factory)
            logger.info("training.startup_outbox_recovery published=%s", published)
        except BaseException as exc:  # noqa: BLE001 - queue unavailable at startup
            logger.error(
                "training.startup_outbox_recovery_failed error_type=%s error=%s",
                type(exc).__name__,
                exc,
                exc_info=True,
            )

    def sweep(self) -> int:
        """Periodic recovery: requeue expired/stranded jobs, then publish pending outbox.

        Cheap enough to run on every few seconds because both queries are
        indexed on status. Returns the number of messages published.
        """
        with self.session_factory() as session:
            requeue_expired_jobs(session)
            stranded = requeue_stranded_jobs(session)
            session.commit()
        if stranded:
            logger.warning(
                "training.requeued_stranded_queued_jobs count=%s job_ids=%s reason=sweep",
                len(stranded),
                [str(job.id) for job in stranded],
            )
        try:
            return recover_unpublished_outbox(self.session_factory)
        except BaseException as exc:  # noqa: BLE001 - queue unavailable; retry next sweep
            logger.error(
                "training.outbox_sweep_failed error_type=%s error=%s",
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            return 0

    def _poll(self) -> list[outbox.QueuedMessage]:
        """Poll the queue, isolating transport/configuration failures.

        ``poll`` used to be called unguarded inside :meth:`run_once`, so any
        queue-side error propagated out of the loop and killed the daemon —
        which is exactly what a missing ``VERCEL_DEPLOYMENT_ID`` did. The error
        is now logged with its type so a misconfiguration is visible in the
        daemon logs instead of presenting as a silent, idle worker.
        """
        logger.info(
            "training.queue_poll_started topic=%s consumer_group=%s limit=%s",
            getattr(self.consumer, "topic", outbox.get_training_topic()),
            getattr(self.consumer, "consumer_group", outbox.get_consumer_group()),
            5,
        )
        try:
            messages = self.consumer.poll(limit=5)
        except BaseException as exc:  # noqa: BLE001 - never kill the worker loop
            self._poll_errors += 1
            # Log the first failure at error level, then throttle repeats so a
            # sustained outage does not flood the daemon log.
            if self._poll_errors <= 3 or self._poll_errors % 60 == 0:
                logger.error(
                    "training.queue_poll_failed attempt=%s error_type=%s error=%s",
                    self._poll_errors,
                    type(exc).__name__,
                    exc,
                    exc_info=self._poll_errors <= 3,
                )
            # Record the failure so health shows a degraded worker. A failed
            # poll attempt is NOT reported as a successful poll.
            self._record_health("poll_failure", error_type=type(exc).__name__)
            return []
        # A successful poll (even with zero messages) proves the worker can
        # reach the queue; that is what distinguishes "idle but healthy" from
        # "configured but not actually consuming".
        self._record_health("poll_success", poll_error_count=self._poll_errors)
        return messages

    def _record_health(self, event: str, *, error_type: str | None = None, poll_error_count: int = 0) -> None:
        """Best-effort worker heartbeat write; never breaks the loop."""
        try:
            from ml_project.training.health import try_record_worker_event

            try_record_worker_event(
                self.session_factory,
                self.worker_id,
                event=event,
                error_type=error_type,
                poll_error_count=poll_error_count,
            )
        except BaseException:  # noqa: BLE001 - health is diagnostics, not control flow
            logger.warning("training.worker_health_write_failed event=%s", event, exc_info=True)

    def run_once(self) -> bool:
        """Poll for and process a single message. Returns True if a message was handled."""
        messages = self._poll()
        if not messages:
            return False
        logger.info("training.queue_batch_received count=%s", len(messages))
        for message in messages:
            if self.shutdown.is_set():
                break
            # Record receipt of the message (not merely that a poll happened).
            self._record_health("message_received")
            try:
                process_message(message, self.session_factory, max_retries=self.max_retries)
                self._processed += 1
            except BaseException as exc:  # noqa: BLE001 - never kill the worker loop
                self._errors += 1
                logger.error(
                    "training.message_processing_error message_id=%s job_id=%s error_type=%s error=%s",
                    message.message_id,
                    (message.payload or {}).get("job_id"),
                    type(exc).__name__,
                    exc,
                    exc_info=True,
                )
                # Do NOT acknowledge: the message must be redelivered so the
                # job is not stranded in ``queued`` with a published outbox row.
                # ``process_message`` already acknowledges every state it can
                # resolve itself, so reaching here means the outcome is unknown.
                logger.warning(
                    "training.message_left_unacked message_id=%s reason=unknown_outcome",
                    message.message_id,
                )
        return True

    def run(self, *, once: bool = False) -> None:
        """Run the worker loop until shutdown is requested."""
        self._install_signal_handlers()
        logger.info("training.worker_starting config=%s", outbox.describe_queue_configuration())
        self.recover()
        logger.info(
            "training.worker_started poll_interval=%ss max_retries=%s lease_seconds=%s sweep_interval=%ss topic=%s consumer_group=%s",
            self.poll_interval,
            self.max_retries,
            DEFAULT_LEASE_DURATION_SECONDS,
            self.sweep_interval,
            getattr(self.consumer, "topic", outbox.get_training_topic()),
            getattr(self.consumer, "consumer_group", outbox.get_consumer_group()),
        )
        try:
            while not self.shutdown.is_set():
                self._maybe_sweep()
                handled = self.run_once()
                if not handled:
                    logger.debug("training.queue_idle poll_interval=%ss", self.poll_interval)
                    self.shutdown.wait(self.poll_interval)
                if once:
                    break
        finally:
            logger.info(
                "training.worker_stopping processed=%s errors=%s poll_errors=%s",
                self._processed,
                self._errors,
                self._poll_errors,
            )
            logger.info(
                "training.worker_shutdown processed=%s errors=%s poll_errors=%s",
                self._processed,
                self._errors,
                self._poll_errors,
            )

    def _maybe_sweep(self) -> None:
        """Run the periodic lease-recovery + outbox sweep when due."""
        now = time.monotonic()
        if now - self._last_sweep < self.sweep_interval:
            return
        self._last_sweep = now
        self.sweep()


def configure_logging(level: int = logging.INFO) -> None:
    """Configure process logging so every worker line reaches Vercel daemon logs.

    The daemon runs ``worker/entrypoint.py`` directly, where the application's
    own logging setup is never imported. Without a configured root logger the
    module loggers fall back to ``lastResort`` (WARNING only, no timestamps),
    which is why the daemon appeared to emit nothing. Writes go to stderr,
    which Vercel captures for daemon instances.

    Only log *names*/ids are ever emitted; tokens are never logged.
    """
    root = logging.getLogger()
    if root.handlers:  # already configured by the host
        root.setLevel(level)
        return
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S%z",
        )
    )
    root.addHandler(handler)
    root.setLevel(level)
    # The queue SDK is chatty at DEBUG; keep third-party loggers at WARNING.
    logging.getLogger("vercel").setLevel(logging.WARNING)


def main() -> None:
    configure_logging()
    Worker().run()


if __name__ == "__main__":
    main()
