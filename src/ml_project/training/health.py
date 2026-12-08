"""Persisted, non-secret health signals for the durable training pipeline.

Two layers live here:

* :func:`record_worker_event` / :func:`worker_health_response` -- per-process
  worker heartbeat rows in ``training_worker_status`` (written by the daemon).
* :func:`training_health_report` -- the aggregate operational view served by the
  protected ``/training/health`` endpoint: worker liveness, outbox backlog,
  queued-job SLA breaches, expired leases, retry exhaustion, queue-configuration
  match, and shared-registry consistency.

Nothing here exposes credentials, database URLs, queue tokens, or candidate data.
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

logger = logging.getLogger(__name__)

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ml_project.models import (
    RegisteredModel,
    TrainingJob,
    TrainingOutbox,
    TrainingWorkerStatus,
)
from ml_project.training.outbox import (
    get_consumer_group,
    get_queue_region,
    get_training_topic,
)

WORKER_HEALTH_STALE_SECONDS = 120
#: A queued job older than this with no successful claim is an SLA breach.
QUEUED_JOB_SLA_SECONDS = 300
#: Worker heartbeat rows older than this are considered abandoned and are
#: purged so local/CI restarts (which generate a new worker id each time) do
#: not accumulate dead rows in ``training_worker_status``.
WORKER_RECORD_TTL_SECONDS = 7 * 24 * 60 * 60
#: Maximum number of registered-model artifacts verified in one health call.
#: Verification is opt-in (``verify_artifacts=true``) and read-only; the cap
#: keeps the endpoint fast on large registries.
REGISTRY_ARTIFACT_VERIFICATION_LIMIT = 100
#: Wall-clock deadline for artifact verification in one health call. Each
#: storage operation already carries its own connect/read timeout from the
#: Tigris settings; this is an additional end-to-end safeguard.
REGISTRY_ARTIFACT_VERIFICATION_DEADLINE_SECONDS = 30


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _aware(value: datetime | None) -> datetime | None:
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


def _age_seconds(value: datetime | None, now: datetime) -> int | None:
    value = _aware(value)
    if value is None:
        return None
    return max(0, int((now - value).total_seconds()))


def new_worker_id() -> str:
    """Return a stable identity for this process without including credentials."""
    instance = os.getenv("VERCEL_INSTANCE_ID")
    if instance:
        return instance[:255]
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4()}"


def record_worker_event(
    session_factory: Any,
    worker_id: str,
    *,
    event: str,
    error_type: str | None = None,
    poll_error_count: int = 0,
) -> None:
    now = _utc_now()
    with session_factory() as session:
        worker = session.get(TrainingWorkerStatus, worker_id)
        if worker is None:
            worker = TrainingWorkerStatus(
                worker_id=worker_id,
                deployment_id=os.getenv("VERCEL_DEPLOYMENT_ID"),
                region=get_queue_region(),
                topic=get_training_topic(),
                consumer_group=get_consumer_group(),
                status="starting",
                last_heartbeat_at=now,
                poll_error_count=poll_error_count,
            )
            session.add(worker)
            session.flush()

        worker.deployment_id = os.getenv("VERCEL_DEPLOYMENT_ID")
        worker.region = get_queue_region()
        worker.topic = get_training_topic()
        worker.consumer_group = get_consumer_group()
        worker.last_heartbeat_at = now
        worker.poll_error_count = max(worker.poll_error_count, poll_error_count)
        if event == "poll_success":
            worker.status = "ready"
            worker.last_poll_success_at = now
            worker.last_error_type = None
            worker.last_error_at = None
        elif event == "poll_failure":
            worker.status = "degraded"
            worker.last_error_type = error_type
            worker.last_error_at = now
        elif event in {"message_received", "claim", "job_completed"}:
            if worker.status != "stopped":
                worker.status = "ready"
            if event == "message_received":
                worker.last_message_received_at = now
            elif event == "claim":
                worker.last_claim_at = now
            else:
                worker.last_job_completed_at = now
        elif event == "stopped":
            worker.status = "stopped"
        elif event == "starting":
            worker.status = "starting"
        session.commit()


def _queue_configuration_matches_values(worker: dict[str, Any]) -> bool:
    return (
        worker["topic"] == get_training_topic()
        and worker["consumer_group"] == get_consumer_group()
        and worker["region"] == get_queue_region()
    )


def purge_stale_worker_records(
    session: Session, *, older_than_seconds: int = WORKER_RECORD_TTL_SECONDS
) -> int:
    """Purge abandoned worker heartbeat rows older than ``older_than_seconds``.

    Local and CI worker restarts generate a new ``worker_id`` each time
    (:func:`new_worker_id`), so without cleanup ``training_worker_status``
    accumulates one dead row per restart. This removes only genuinely stale
    records (older than the TTL, default 7 days); recently active workers are
    never touched. Best-effort: a failure is logged and ignored so health
    reporting never fails because of cleanup.

    Returns the number of rows deleted.
    """
    from sqlalchemy import delete

    cutoff = _utc_now() - timedelta(seconds=older_than_seconds)
    result = session.execute(
        delete(TrainingWorkerStatus).where(
            TrainingWorkerStatus.last_heartbeat_at < cutoff
        )
    )
    session.flush()
    return int(result.rowcount or 0)


def worker_health_response(session: Session) -> dict[str, Any]:
    """Summarize recent worker health without conflating it with trainability."""
    try:
        purge_stale_worker_records(session)
    except Exception:  # noqa: BLE001 - cleanup must not break health reporting
        logger.warning("training.worker_record_purge_failed", exc_info=True)
    workers = list(
        session.scalars(
            select(TrainingWorkerStatus)
            .order_by(TrainingWorkerStatus.last_heartbeat_at.desc())
            .limit(10)
        ).all()
    )
    now = _utc_now()
    response = []
    for worker in workers:
        last_poll = worker.last_poll_success_at
        if last_poll is not None and last_poll.tzinfo is None:
            last_poll = last_poll.replace(tzinfo=UTC)
        age = (
            max(0, int((now - last_poll).total_seconds()))
            if last_poll is not None
            else None
        )
        healthy = (
            worker.status == "ready"
            and age is not None
            and age <= WORKER_HEALTH_STALE_SECONDS
        )
        response.append(
            {
                "worker_id": worker.worker_id,
                "deployment_id": worker.deployment_id,
                "region": worker.region,
                "topic": worker.topic,
                "consumer_group": worker.consumer_group,
                "status": worker.status,
                "healthy": healthy,
                "last_heartbeat_at": worker.last_heartbeat_at,
                "last_poll_success_at": worker.last_poll_success_at,
                "last_message_received_at": worker.last_message_received_at,
                "last_claim_at": worker.last_claim_at,
                "last_job_completed_at": worker.last_job_completed_at,
                "poll_error_count": worker.poll_error_count,
                "last_error_type": worker.last_error_type,
                "last_error_at": worker.last_error_at,
            }
        )
    return {
        "healthy": any(worker["healthy"] for worker in response),
        "stale_after_seconds": WORKER_HEALTH_STALE_SECONDS,
        "workers": response,
    }


_health_lock = threading.Lock()


def try_record_worker_event(
    session_factory: Any,
    worker_id: str,
    *,
    event: str,
    error_type: str | None = None,
    poll_error_count: int = 0,
) -> bool:
    """Persist health when the database is available; let callers report failures."""
    with _health_lock:
        record_worker_event(
            session_factory,
            worker_id,
            event=event,
            error_type=error_type,
            poll_error_count=poll_error_count,
        )
    return True


# ---------------------------------------------------------------------------
# Aggregate operational report (served by GET /training/health)
# ---------------------------------------------------------------------------


def _outbox_health(session: Session, now: datetime) -> dict[str, Any]:
    pending_count = session.scalar(
        select(func.count())
        .select_from(TrainingOutbox)
        .where(TrainingOutbox.status == "pending")
    ) or 0
    failed_count = session.scalar(
        select(func.count())
        .select_from(TrainingOutbox)
        .where(TrainingOutbox.status == "failed")
    ) or 0
    oldest_pending = session.scalar(
        select(func.min(TrainingOutbox.created_at)).where(
            TrainingOutbox.status == "pending"
        )
    )
    return {
        "pending_count": int(pending_count),
        "failed_count": int(failed_count),
        "oldest_pending_age_seconds": _age_seconds(oldest_pending, now),
    }


def _queued_job_sla(session: Session, now: datetime) -> dict[str, Any]:
    queued_jobs = list(
        session.scalars(
            select(TrainingJob).where(
                TrainingJob.status == "queued",
                TrainingJob.archived_at.is_(None),
            )
        ).all()
    )
    oldest_queued_age = None
    queued_over_sla = 0
    cutoff = now - timedelta(seconds=QUEUED_JOB_SLA_SECONDS)
    for job in queued_jobs:
        age = _age_seconds(job.created_at, now)
        if age is not None and (oldest_queued_age is None or age > oldest_queued_age):
            oldest_queued_age = age
        created = _aware(job.created_at)
        if created is not None and created <= cutoff:
            queued_over_sla += 1

    # Running jobs whose lease has already expired (recovery has not caught up).
    from ml_project.training.repository import is_lease_expired

    running = session.scalars(
        select(TrainingJob).where(
            TrainingJob.status == "running",
            TrainingJob.archived_at.is_(None),
        )
    ).all()
    running_lease_expired = sum(1 for job in running if is_lease_expired(job, now=now))

    failed_retry_exhausted = session.scalar(
        select(func.count())
        .select_from(TrainingJob)
        .where(
            TrainingJob.status == "failed",
            TrainingJob.archived_at.is_(None),
        )
    ) or 0

    return {
        "queued_over_sla": queued_over_sla,
        "running_lease_expired": running_lease_expired,
        "failed_retry_exhausted": int(failed_retry_exhausted),
        "oldest_queued_age_seconds": oldest_queued_age,
        "sla_seconds": QUEUED_JOB_SLA_SECONDS,
    }


def _registry_health(session: Session) -> dict[str, Any]:
    """Summarize shared-registry state. Artifact checks are opt-in (expensive)."""
    total = session.scalar(
        select(func.count())
        .select_from(RegisteredModel)
        .where(RegisteredModel.registration_status == "registered")
    ) or 0
    pending = session.scalar(
        select(func.count())
        .select_from(RegisteredModel)
        .where(RegisteredModel.registration_status == "pending")
    ) or 0
    failed = session.scalar(
        select(func.count())
        .select_from(RegisteredModel)
        .where(RegisteredModel.registration_status == "failed")
    ) or 0
    active = session.scalar(
        select(func.count())
        .select_from(RegisteredModel)
        .where(
            RegisteredModel.registration_status == "registered",
            RegisteredModel.is_active_inference.is_(True),
        )
    ) or 0
    return {
        "registered_models": int(total),
        "pending_registrations": int(pending),
        "failed_registrations": int(failed),
        "active_inference_models": int(active),
        "missing_artifacts": None,
        "checksum_mismatches": None,
        "artifact_verification": "not_checked",
        "artifact_verification_note": None,
    }


def _verify_registry_artifacts(session: Session, registry: dict[str, Any]) -> None:
    """Best-effort Tigris artifact verification for registered models.

    Reported, never repaired: an artifact that is missing or whose checksum does
    not match is surfaced as an integrity issue. Nothing is deleted or promoted.
    """
    try:
        from ml_project.artifact_storage import ArtifactStorageError, get_artifact_storage
        from ml_project.config import get_effective_artifact_storage_settings

        settings, _note = get_effective_artifact_storage_settings()
        if not settings.is_tigris:
            registry["artifact_verification"] = "not_checked"
            registry["artifact_verification_note"] = "artifact storage is not Tigris"
            return
        storage = get_artifact_storage(settings, read_only=True)
    except Exception as error:  # noqa: BLE001 - diagnostics only
        registry["artifact_verification"] = "unavailable"
        registry["artifact_verification_note"] = f"storage unavailable: {type(error).__name__}"
        return

    records = session.scalars(
        select(RegisteredModel).where(
            RegisteredModel.registration_status == "registered",
        )
    ).all()
    missing = 0
    mismatched = 0
    verified = 0
    deadline = time.monotonic() + REGISTRY_ARTIFACT_VERIFICATION_DEADLINE_SECONDS
    for record in records:
        if verified >= REGISTRY_ARTIFACT_VERIFICATION_LIMIT:
            registry["artifact_verification_note"] = (
                f"verification capped at {REGISTRY_ARTIFACT_VERIFICATION_LIMIT} "
                "records per health call"
            )
            break
        if time.monotonic() > deadline:
            registry["artifact_verification_note"] = (
                "verification deadline reached; remaining records unchecked"
            )
            break
        if not record.artifact_key or not record.artifact_sha256:
            missing += 1
            continue
        artifact_key = record.artifact_key
        expected_sha = record.artifact_sha256
        try:
            exists = storage.object_exists(artifact_key)
        except Exception:  # noqa: BLE001 - transport failure is reported, not fatal
            registry["artifact_verification"] = "unavailable"
            registry["artifact_verification_note"] = "artifact store unreachable"
            return
        if not exists:
            missing += 1
            continue
        verified += 1
        try:
            if not storage.verify_model_sha256_at(str(artifact_key), str(expected_sha)):
                mismatched += 1
        except ArtifactStorageError:
            mismatched += 1
    registry["missing_artifacts"] = missing
    registry["checksum_mismatches"] = mismatched
    registry["artifact_verification"] = "ok" if missing == 0 and mismatched == 0 else "issues"


def training_health_report(
    session: Session, *, verify_artifacts: bool = False
) -> dict[str, Any]:
    """Return the aggregate operational health of the durable training pipeline."""
    from ml_project.config import is_durable_training_available

    now = _utc_now()
    worker_view = worker_health_response(session)
    workers = worker_view["workers"]
    outbox = _outbox_health(session, now)
    sla = _queued_job_sla(session, now)
    registry = _registry_health(session)
    if verify_artifacts:
        _verify_registry_artifacts(session, registry)

    reasons: list[str] = []
    durable = is_durable_training_available()

    entries = []
    for worker in workers:
        matches = _queue_configuration_matches_values(worker)
        entries.append(
            {
                "worker_id": worker["worker_id"],
                "deployment_id": worker["deployment_id"],
                "region": worker["region"],
                "topic": worker["topic"],
                "consumer_group": worker["consumer_group"],
                "status": worker["status"],
                # A worker is "configured" if it has ever written a heartbeat.
                "configured": True,
                "healthy": worker["healthy"],
                "heartbeat_age_seconds": _age_seconds(worker["last_heartbeat_at"], now),
                "last_heartbeat_at": worker["last_heartbeat_at"],
                "last_poll_success_at": worker["last_poll_success_at"],
                "last_poll_success_age_seconds": _age_seconds(
                    worker["last_poll_success_at"], now
                ),
                "last_message_received_at": worker["last_message_received_at"],
                "last_claim_at": worker["last_claim_at"],
                "last_job_completed_at": worker["last_job_completed_at"],
                "poll_error_count": worker["poll_error_count"],
                "last_error_type": worker["last_error_type"],
                "last_error_at": worker["last_error_at"],
                "queue_configuration_matches": matches,
            }
        )

    any_worker_healthy = any(entry["healthy"] for entry in entries)
    if not durable:
        status = "unavailable"
        reasons.append("Durable training is not enabled in this environment.")
    elif not entries:
        status = "unavailable"
        reasons.append("No worker has ever reported a heartbeat.")
    elif not any_worker_healthy:
        status = "degraded"
        reasons.append(
            "No worker has polled the queue successfully within "
            f"{WORKER_HEALTH_STALE_SECONDS}s."
        )
    else:
        status = "healthy"

    mismatched_workers = [e for e in entries if e["queue_configuration_matches"] is False]
    if mismatched_workers:
        status = "degraded" if status == "healthy" else status
        reasons.append(
            f"{len(mismatched_workers)} worker(s) poll a different topic/group/region "
            "than the API publishes to."
        )
    if sla["queued_over_sla"]:
        status = "degraded" if status == "healthy" else status
        reasons.append(f"{sla['queued_over_sla']} queued job(s) exceed the claim SLA.")
    if sla["running_lease_expired"]:
        status = "degraded" if status == "healthy" else status
        reasons.append(
            f"{sla['running_lease_expired']} running job(s) hold an expired lease."
        )
    if outbox["pending_count"] and (
        outbox["oldest_pending_age_seconds"] or 0
    ) > WORKER_HEALTH_STALE_SECONDS:
        status = "degraded" if status == "healthy" else status
        reasons.append("Outbox has publications pending beyond the health window.")
    if registry["artifact_verification"] == "issues":
        status = "degraded" if status == "healthy" else status
        reasons.append("Shared registry artifact verification reported integrity issues.")

    return {
        "status": status,
        "reasons": reasons,
        "checked_at": now,
        "durable_training_enabled": durable,
        "worker_stale_after_seconds": WORKER_HEALTH_STALE_SECONDS,
        "workers": entries,
        "any_worker_healthy": any_worker_healthy,
        "outbox": outbox,
        "queued_jobs": sla,
        "registry": registry,
        "queue_configuration": {
            "topic": get_training_topic(),
            "consumer_group": get_consumer_group(),
            "region": get_queue_region(),
        },
    }
