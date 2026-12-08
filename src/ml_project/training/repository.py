"""Repository layer for durable training jobs and the transactional outbox.

All functions accept an open SQLAlchemy ``Session`` and flush changes without
committing. The caller (API route or worker) owns the transaction boundary so a
job mutation and its outbox record can commit atomically.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from ml_project.models import (
    TrainingJob,
    TrainingAttempt,
    TrainingOutbox,
    User,
    Workspace,
)

# ``outbox`` is imported lazily: the ``ml_project.training`` package __init__
# imports this module first, so a module-level import would be circular.


def _outbox_topic() -> str:
    """Return the configured training topic for new outbox rows."""
    from ml_project.training.outbox import get_training_topic

    return get_training_topic()

TRAINING_JOB_STATUSES = frozenset({"queued", "running", "succeeded", "failed", "cancelled"})
OUTBOX_STATUSES = frozenset({"pending", "published", "failed", "cancelled"})

MODEL_TYPE_SUITABILITY = "suitability"
MODEL_TYPE_RANKING = "ranking"
MODEL_TYPE_SEGMENTATION = "segmentation"

TRAINING_MODEL_TYPES = frozenset(
    {MODEL_TYPE_SUITABILITY, MODEL_TYPE_RANKING, MODEL_TYPE_SEGMENTATION}
)

DEFAULT_MAX_RETRIES = 3
DEFAULT_LEASE_DURATION_SECONDS = 300  # 5 minutes
LEASE_HEARTBEAT_INTERVAL_SECONDS = 60  # refresh heartbeat every 60s while running
MAX_QUEUE_RECOVERY_ATTEMPTS = 5
MAX_OUTBOX_PUBLISH_ATTEMPTS = 8


class TrainingJobNotFound(LookupError):
    """Raised when a training job does not exist or is not visible to a workspace."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _bounded_backoff(
    identity: str,
    attempt: int,
    *,
    base_seconds: int = 5,
    maximum_seconds: int = 900,
) -> int:
    """Return bounded exponential backoff with deterministic per-attempt jitter."""
    backoff = min(base_seconds * (2 ** max(0, attempt - 1)), maximum_seconds)
    jitter_limit = min(maximum_seconds - backoff, max(1, backoff // 5))
    digest = hashlib.sha256(f"{identity}:{attempt}".encode("utf-8")).digest()
    jitter = int.from_bytes(digest[:2], "big") % (jitter_limit + 1)
    return backoff + jitter


#: Exception/error-class names (lower-cased) that indicate a configuration
#: problem rather than a transient outage. Retrying these cannot succeed without
#: an operator changing the deployment configuration.
_PERMANENT_PUBLISH_ERROR_MARKERS = (
    "deploymentresolution",
    "credential",
    "unauthorized",
    "forbidden",
    "invalid token",
    "no credentials",
    "unknowntopic",
    "topic not found",
    "configuration",
)


def _is_permanent_publish_error(error_type: str | None, message: str | None) -> bool:
    """Classify an outbox publication failure as permanent configuration error."""
    haystack = f"{error_type or ''} {message or ''}".lower()
    return any(marker in haystack for marker in _PERMANENT_PUBLISH_ERROR_MARKERS)


def _validate_status(status: str, allowed: frozenset[str], field: str) -> str:
    if status not in allowed:
        raise ValueError(f"Invalid {field}: {status!r}; valid: {sorted(allowed)}")
    return status


def create_training_job_and_outbox(
    session: Session,
    *,
    workspace_id: UUID,
    requested_by_id: UUID,
    model_type: str,
    dataset_fingerprint: str,
    training_config: dict[str, Any] | None = None,
    idempotency_key: str | None = None,
) -> tuple[TrainingJob, TrainingOutbox]:
    """Insert one training job and its pending outbox record atomically.

    The job and outbox row are flushed in the caller's transaction; committing
    the caller's transaction makes both visible together, so a job is never
    observable without a corresponding pending outbox entry.
    """
    _validate_status(model_type, TRAINING_MODEL_TYPES, "model_type")
    training_config = dict(training_config or {})

    job = TrainingJob(
        workspace_id=workspace_id,
        requested_by_id=requested_by_id,
        model_type=model_type,
        dataset_fingerprint=dataset_fingerprint,
        training_config=training_config,
        status="queued",
    )
    session.add(job)
    session.flush()  # assign job.id before referencing it in the outbox

    entry = TrainingOutbox(
        aggregate_type="training_job",
        aggregate_id=job.id,
        event_type="job_submitted",
        topic=_outbox_topic(),
        payload={
            "job_id": str(job.id),
            "model_type": model_type,
            "workspace_id": str(workspace_id),
        },
        idempotency_key=idempotency_key or str(job.id),
        status="pending",
    )
    session.add(entry)
    session.flush()
    entry.payload = {**entry.payload, "outbox_id": str(entry.id)}
    session.flush()
    return job, entry


def get_training_job(session: Session, job_id: UUID, workspace_id: UUID) -> TrainingJob:
    """Return one workspace-scoped training job, or raise if not found."""
    job = session.scalar(
        select(TrainingJob).where(
            TrainingJob.id == job_id,
            TrainingJob.workspace_id == workspace_id,
        )
    )
    if job is None:
        raise TrainingJobNotFound(f"Training job {job_id} not found in workspace {workspace_id}.")
    return job


def list_training_jobs(
    session: Session,
    workspace_id: UUID,
    *,
    status: str | None = None,
    model_type: str | None = None,
    include_archived: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> list[TrainingJob]:
    """Return workspace-scoped training history, newest first."""
    statement = (
        select(TrainingJob)
        .where(TrainingJob.workspace_id == workspace_id)
        .order_by(TrainingJob.created_at.desc(), TrainingJob.id.desc())
    )
    if not include_archived:
        statement = statement.where(TrainingJob.archived_at.is_(None))
    if status is not None:
        statement = statement.where(TrainingJob.status == status)
    if model_type is not None:
        statement = statement.where(TrainingJob.model_type == model_type)
    statement = statement.limit(limit).offset(offset)
    return list(session.scalars(statement).all())


def archive_training_jobs(session: Session, workspace_id: UUID) -> dict[str, int]:
    """Archive failed and not-yet-started jobs and retire their pending outbox rows.

    The conditional updates serialize with the worker's queued -> running claim:
    whichever transaction changes the queued status first wins. Running and
    succeeded jobs are never selected or modified.
    """
    now = _utc_now()
    queued_ids = list(
        session.scalars(
            update(TrainingJob)
            .where(
                TrainingJob.workspace_id == workspace_id,
                TrainingJob.status == "queued",
                TrainingJob.archived_at.is_(None),
            )
            .values(
                status="cancelled",
                completed_at=now,
                heartbeat_at=None,
                lease_duration_seconds=None,
                archived_at=now,
                archived_from_status="queued",
                updated_at=now,
            )
            .returning(TrainingJob.id)
        )
    )
    failed_ids = list(
        session.scalars(
            update(TrainingJob)
            .where(
                TrainingJob.workspace_id == workspace_id,
                TrainingJob.status == "failed",
                TrainingJob.archived_at.is_(None),
            )
            .values(
                archived_at=now,
                archived_from_status="failed",
                updated_at=now,
            )
            .returning(TrainingJob.id)
        )
    )
    archived_ids = queued_ids + failed_ids
    cancelled_outbox = 0
    if archived_ids:
        result = session.execute(
            update(TrainingOutbox)
            .where(
                TrainingOutbox.aggregate_type == "training_job",
                TrainingOutbox.aggregate_id.in_(archived_ids),
                TrainingOutbox.status == "pending",
            )
            .values(
                status="cancelled",
                last_error="Cancelled because the training attempt was archived.",
                updated_at=now,
            )
        )
        cancelled_outbox = result.rowcount or 0

    session.flush()
    return {
        "archived_queued_jobs": len(queued_ids),
        "archived_failed_jobs": len(failed_ids),
        "cancelled_outbox_events": cancelled_outbox,
    }


def claim_training_job(
    session: Session,
    job_id: UUID,
    *,
    workspace_id: UUID | None = None,
    lease_duration_seconds: int = DEFAULT_LEASE_DURATION_SECONDS,
) -> TrainingJob | None:
    """Atomically claim one job by moving it ``queued`` -> ``running``.

    The conditional update is the atomic claim: concurrent workers trying to
    claim the same job see at most one succeed. On success the job is marked
    running with a fresh lease (``heartbeat_at`` + ``lease_duration_seconds``),
    so another worker cannot claim it while the lease is valid.

    Returns the claimed job, or ``None`` when the job is not in the ``queued``
    state (already claimed, completed, or cancelled).
    """
    now = _utc_now()
    heartbeat_at = now
    # ``update(...).returning(...)`` inside an open transaction is still
    # gated by the WHERE clause evaluated at execution time, so concurrent
    # workers see at most one row updated (PostgreSQL row locks serialize the
    # competing UPDATEs).
    attempt_id = uuid4()
    statement = update(TrainingJob).where(
        TrainingJob.id == job_id,
        TrainingJob.status == "queued",
        TrainingJob.archived_at.is_(None),
    )
    if workspace_id is not None:
        statement = statement.where(TrainingJob.workspace_id == workspace_id)
    result = session.execute(
        statement
        .values(
            status="running",
            started_at=now,
            heartbeat_at=heartbeat_at,
            lease_duration_seconds=lease_duration_seconds,
            active_attempt_id=attempt_id,
            updated_at=now,
            queue_recovery_status="healthy",
            queue_recovery_reason=None,
        )
        .returning(TrainingJob)
    )
    claimed = result.scalar_one_or_none()
    if claimed is not None:
        from ml_project.registered_model_registry import reserve_model_version

        model_version = reserve_model_version(session, claimed)
        claimed.active_model_version = model_version.version
        previous_attempt = session.scalar(
            select(func.max(TrainingAttempt.attempt_number)).where(
                TrainingAttempt.job_id == job_id
            )
        )
        session.add(
            TrainingAttempt(
                id=attempt_id,
                job_id=job_id,
                attempt_number=int(previous_attempt or 0) + 1,
                model_version=model_version.version,
                status="running",
                started_at=now,
                heartbeat_at=now,
            )
        )
    session.flush()
    return claimed


def complete_training_job(
    session: Session,
    job: TrainingJob,
    *,
    metrics: dict[str, Any] | None = None,
    artifact_reference: str | None = None,
    attempt_id: UUID | None = None,
) -> bool:
    """Durably record a successful training result."""
    token = attempt_id or job.active_attempt_id
    now = _utc_now()
    statement = update(TrainingJob).where(
        TrainingJob.id == job.id,
        TrainingJob.status.in_({"queued", "running"}),
        TrainingJob.archived_at.is_(None),
    )
    # Fencing: a late success may only be recorded by the attempt that still
    # owns the job. ``token is None`` is a completion recorded outside a claimed
    # attempt (allowed only while no attempt is active).
    if token is None:
        statement = statement.where(TrainingJob.active_attempt_id.is_(None))
    else:
        statement = statement.where(TrainingJob.active_attempt_id == token)
    result = session.execute(
        statement
        .values(
            status="succeeded",
            completed_at=now,
            updated_at=now,
            metrics=dict(metrics or {}),
            error_details=None,
            artifact_reference=artifact_reference or job.artifact_reference,
            active_attempt_id=None,
            active_model_version=None,
            queue_recovery_status="healthy",
            queue_recovery_reason=None,
        )
        .returning(TrainingJob.id)
    )
    completed = result.scalar_one_or_none() is not None
    if completed and token is not None:
        session.execute(
            update(TrainingAttempt)
            .where(TrainingAttempt.id == token, TrainingAttempt.status == "running")
            .values(status="succeeded", completed_at=now, updated_at=now)
        )
        session.refresh(job)
    session.flush()
    return completed


def fail_training_job(
    session: Session,
    job: TrainingJob,
    *,
    error_details: str,
    retry_count: int | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    attempt_id: UUID | None = None,
    error_type: str | None = None,
) -> TrainingJob:
    """Durably record a failed training attempt.

    ``retry_count`` is the actual number of attempts made so far and is always
    preserved on the row for diagnostics (never reset to zero). When omitted it
    defaults to one attempt beyond the job's current count.

    When the attempts *exceed* ``max_retries`` the job becomes ``failed``;
    otherwise it returns to ``queued`` with its lease cleared so a worker can
    claim it again. The ``retry_count + 1`` boundary is what distinguishes the
    exhausted case (``max_retries=3`` -> attempts 1, 2, 3 retry; attempt 4
    fails) from the last retryable one.

    Returns the updated job so callers can inspect the final status.
    """
    attempts = int(job.retry_count or 0) + 1 if retry_count is None else int(retry_count)
    now = _utc_now()
    token = attempt_id or job.active_attempt_id
    terminal = attempts > max_retries
    statement = update(TrainingJob).where(
        TrainingJob.id == job.id,
        TrainingJob.status.in_({"queued", "running"}),
        TrainingJob.archived_at.is_(None),
    )
    # Fencing: a late failure may only be recorded by the attempt that still
    # owns the job. ``token is None`` means the caller is recording a failure
    # outside a claimed attempt (e.g. a job that never started), which is only
    # valid while no attempt is active.
    if token is None:
        statement = statement.where(TrainingJob.active_attempt_id.is_(None))
    else:
        statement = statement.where(TrainingJob.active_attempt_id == token)
    result = session.execute(
        statement
        .values(
            retry_count=attempts,
            error_details=error_details,
            updated_at=now,
            status="failed" if terminal else "queued",
            completed_at=now if terminal else None,
            started_at=None,
            heartbeat_at=None,
            lease_duration_seconds=None,
            active_attempt_id=None,
            active_model_version=None,
            queue_recovery_status="exhausted" if terminal else "waiting",
            queue_recovery_reason=(
                "Training retries exhausted." if terminal else "Training attempt failed; retry scheduled."
            ),
        )
        .returning(TrainingJob.id)
    )
    if result.scalar_one_or_none() is not None:
        if token is not None:
            session.execute(
                update(TrainingAttempt)
                .where(TrainingAttempt.id == token, TrainingAttempt.status == "running")
                .values(
                    status="failed",
                    completed_at=now,
                    error_type=(error_type or "TrainingError")[:200],
                    updated_at=now,
                )
            )
        session.refresh(job)
    session.flush()
    return job


def cancel_training_job(
    session: Session,
    job: TrainingJob,
    *,
    attempt_id: UUID | None = None,
) -> bool:
    """Request cancellation with attempt fencing.

    A queued job is marked cancelled before a worker claims it; a running job
    may only be cancelled by the attempt that still owns it
    (``active_attempt_id``). Returns ``True`` when the transition was applied,
    ``False`` when a concurrent writer already changed the job (fencing lost).

    The caller owns the commit. Terminal (``succeeded``/``failed``/``cancelled``)
    and archived jobs are never cancelled.
    """
    token = attempt_id or job.active_attempt_id
    now = _utc_now()
    statement = update(TrainingJob).where(
        TrainingJob.id == job.id,
        TrainingJob.status.in_({"queued", "running"}),
        TrainingJob.archived_at.is_(None),
    )
    # Fencing: a cancellation may only be recorded by the attempt that still
    # owns the job. ``token is None`` (no active attempt) is valid only while
    # no attempt is active, i.e. for a queued job.
    if token is None:
        statement = statement.where(TrainingJob.active_attempt_id.is_(None))
    else:
        statement = statement.where(TrainingJob.active_attempt_id == token)
    result = session.execute(
        statement
        .values(
            status="cancelled",
            completed_at=now,
            updated_at=now,
            heartbeat_at=None,
            lease_duration_seconds=None,
            active_attempt_id=None,
            active_model_version=None,
            queue_recovery_status="healthy",
            queue_recovery_reason=None,
        )
        .returning(TrainingJob.id)
    )
    cancelled = result.scalar_one_or_none() is not None
    if cancelled:
        session.refresh(job)
    session.flush()
    return cancelled


def reset_training_job_to_queued(
    session: Session,
    job: TrainingJob,
    *,
    attempt_id: UUID | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> bool:
    """Fence an expired attempt and return its job to the retry queue."""
    if job.status != "running":
        return False
    token = attempt_id or job.active_attempt_id
    now = _utc_now()
    attempts = int(job.retry_count or 0) + 1
    exhausted = attempts > max_retries
    result = session.execute(
        update(TrainingJob)
        .where(
            TrainingJob.id == job.id,
            TrainingJob.status == "running",
            TrainingJob.active_attempt_id == token,
            TrainingJob.archived_at.is_(None),
        )
        .values(
            status="failed" if exhausted else "queued",
            retry_count=attempts,
            started_at=None,
            completed_at=now if exhausted else None,
            heartbeat_at=None,
            lease_duration_seconds=None,
            active_attempt_id=None,
            active_model_version=None,
            queue_recovery_status="exhausted" if exhausted else "waiting",
            queue_recovery_reason=(
                "Worker lease expired and retry limit was reached."
                if exhausted
                else "Worker lease expired; retry scheduled."
            ),
            updated_at=now,
        )
        .returning(TrainingJob.id)
    )
    if result.scalar_one_or_none() is None:
        return False
    if token is not None:
        session.execute(
            update(TrainingAttempt)
            .where(TrainingAttempt.id == token, TrainingAttempt.status == "running")
            .values(
                status="lease_expired",
                completed_at=now,
                error_type="LeaseExpired",
                updated_at=now,
            )
        )
    if job.active_model_version:
        from ml_project.registered_model_registry import (
            fail_model_registration,
            model_name_for_type,
        )

        fail_model_registration(
            session,
            workspace_id=job.workspace_id,
            model_name=model_name_for_type(job.model_type),
            version=job.active_model_version,
            error_type="LeaseExpired",
        )
    session.refresh(job)
    session.flush()
    return not exhausted


def refresh_heartbeat(
    session: Session,
    job: TrainingJob,
    attempt_id: UUID | None = None,
) -> bool:
    """Refresh the worker lease heartbeat for a running job.

    Extends ``heartbeat_at`` to the current time so the job is not treated as
    expired while the worker is still actively training. Safe to call
    periodically during long-running training.
    """
    token = attempt_id or job.active_attempt_id
    now = _utc_now()
    result = session.execute(
        update(TrainingJob)
        .where(
            TrainingJob.id == job.id,
            TrainingJob.status == "running",
            TrainingJob.active_attempt_id == token,
            TrainingJob.archived_at.is_(None),
        )
        .values(heartbeat_at=now, updated_at=now)
        .returning(TrainingJob.id)
    )
    refreshed = result.scalar_one_or_none() is not None
    if refreshed and token is not None:
        session.execute(
            update(TrainingAttempt)
            .where(TrainingAttempt.id == token, TrainingAttempt.status == "running")
            .values(heartbeat_at=now, updated_at=now)
        )
        session.refresh(job)
    session.flush()
    return refreshed


def is_lease_expired(job: TrainingJob, now: datetime | None = None) -> bool:
    """Return True if the worker lease for a running job has expired.

    A lease is expired when ``heartbeat_at + lease_duration_seconds`` is older
    than ``now``. Jobs with no heartbeat (e.g. claimed but never refreshed)
    are evaluated against ``started_at`` as a fallback.
    """
    if now is None:
        now = _utc_now()
    if job.status != "running":
        return False
    heartbeat = job.heartbeat_at or job.started_at
    if heartbeat is None:
        return True
    # Normalize both datetimes to offset-aware for safe comparison.
    # SQLite may return offset-naive datetimes even when UTC was stored.
    if heartbeat.tzinfo is None:
        heartbeat = heartbeat.replace(tzinfo=timezone.utc)
    lease = job.lease_duration_seconds or DEFAULT_LEASE_DURATION_SECONDS
    return (now - heartbeat).total_seconds() > lease


def recover_expired_lease_jobs(session: Session) -> list[TrainingJob]:
    """Recover jobs left ``running`` by a crashed or stalled worker.

    Returns ``running`` jobs whose lease (``heartbeat_at +
    lease_duration_seconds``) has expired, resetting them to ``queued`` so
    another worker can claim them. Jobs with a valid lease are left untouched,
    so long-running legitimate training is never interrupted.

    Safe to run on worker startup and periodically while the worker loop runs.

    Note: this only returns the job to ``queued``. To actually re-drive it the
    caller must also publish a queue message -- use
    :func:`requeue_expired_jobs`, which records the outbox intent atomically
    with the status change.
    """
    now = _utc_now()
    stale: list[TrainingJob] = []
    # Fetch all running jobs and evaluate lease expiry in Python so we can
    # use the per-job heartbeat/lease fields rather than a single fixed cutoff.
    for job in session.scalars(
        select(TrainingJob).where(
            TrainingJob.status == "running",
            TrainingJob.archived_at.is_(None),
        )
    ).all():
        if is_lease_expired(job, now=now):
            reset_training_job_to_queued(session, job)
            stale.append(job)
    return stale


# ---------------------------------------------------------------------------
# Durable requeue (recovery -> transactional outbox -> queue)
# ---------------------------------------------------------------------------

#: Outbox ``event_type`` for requeue publications. Kept distinct from
#: ``job_submitted`` so a recovered job is traceable in the outbox history.
OUTBOX_EVENT_REQUEUED = "job_requeued"


class JobNotRequeueable(RuntimeError):
    """Raised when a training job cannot be requeued in its current state.

    Carries the blocking status so API callers can return a precise error
    instead of silently doing nothing.
    """

    def __init__(self, job_id: UUID, status: str) -> None:
        self.job_id = job_id
        self.status = status
        super().__init__(f"Training job {job_id} is {status!r} and cannot be requeued.")


def job_is_requeueable(job: TrainingJob) -> bool:
    """Whether a job should be (re)published to the queue.

    ``queued`` and expired ``running`` jobs are requeueable: the first may be
    stranded in the queue (publish lost), the second was abandoned by a crashed
    worker. Terminal states (``succeeded``/``failed``/``cancelled``) and jobs
    holding a *valid* lease are never requeued.
    """
    if job.archived_at is not None:
        return False
    if job.status == "queued":
        return True
    if job.status == "running":
        return is_lease_expired(job)
    return False


def _latest_outbox_for_job(session: Session, job_id: UUID) -> TrainingOutbox | None:
    """Return the newest outbox record for ``job_id`` (any status)."""
    return session.scalar(
        select(TrainingOutbox)
        .where(
            TrainingOutbox.aggregate_type == "training_job",
            TrainingOutbox.aggregate_id == job_id,
        )
        .order_by(TrainingOutbox.created_at.desc(), TrainingOutbox.id.desc())
        .limit(1)
    )


def _insert_requeue_outbox(
    session: Session,
    job: TrainingJob,
    *,
    reason: str,
    idempotency_key: str | None = None,
    next_attempt_at: datetime | None = None,
) -> TrainingOutbox:
    """Insert one pending, durable queue intent for ``job``."""
    entry = TrainingOutbox(
        aggregate_type="training_job",
        aggregate_id=job.id,
        event_type=OUTBOX_EVENT_REQUEUED,
        topic=_outbox_topic(),
        payload={
            "job_id": str(job.id),
            "model_type": job.model_type,
            "workspace_id": str(job.workspace_id),
            "reason": reason,
            "retry_count": int(job.retry_count or 0),
            "recovery_attempt": int(job.queue_recovery_attempts or 0),
        },
        idempotency_key=idempotency_key
        or f"{job.id}:requeue:{job.retry_count or 0}:{job.queue_recovery_attempts or 0}:{reason}",
        status="pending",
        next_attempt_at=next_attempt_at,
    )
    session.add(entry)
    session.flush()
    entry.payload = {**entry.payload, "outbox_id": str(entry.id)}
    session.flush()
    return entry


def requeue_training_job(
    session: Session,
    job: TrainingJob,
    *,
    reason: str = "manual_requeue",
) -> TrainingOutbox:
    """Atomically return a job to ``queued`` and ensure a pending outbox row.

    Duplicate-publication control:

    * If the newest outbox row is still ``pending`` it is reused unchanged, so a
      job whose publication has not been attempted yet never gets a duplicate
      intent.
    * A ``queued`` job whose newest outbox row is **already published** but which
      never produced a worker claim gets a **fresh pending intent**. Returning
      the already-published row would leave the job stranded (the confirmed
      production defect): the row is terminal, so no publisher would ever send a
      new message for it. Each such recovery is recorded on the job
      (``queue_recovery_attempts``/``queue_recovery_status``/
      ``queue_recovery_reason``/``last_queue_recovery_at``).
    * A ``running`` job with an **expired lease** also gets a new outbox row,
      because the message for its previous attempt was consumed by the worker
      that died.

    Duplicate *training* is prevented independently of the queue by the atomic
    ``queued`` -> ``running`` claim in :func:`claim_training_job` and the fenced
    attempt token written by that claim.

    The caller owns the commit, so the status change and the outbox row commit
    together.

    Raises :class:`JobNotRequeueable` for terminal jobs or jobs whose lease is
    still valid.
    """
    if job.archived_at is not None or job.status not in {"queued", "running"}:
        raise JobNotRequeueable(job.id, job.status)
    if job.status == "running" and not is_lease_expired(job):
        raise JobNotRequeueable(job.id, "running (lease still valid)")

    if job.status == "running":
        reset_training_job_to_queued(session, job)
        if job.status != "queued":
            # The attempt was fenced away (or exhausted) by a concurrent writer.
            raise JobNotRequeueable(job.id, job.status)

    latest = _latest_outbox_for_job(session, job.id)
    if latest is not None and latest.status == "pending":
        return latest

    if job.queue_recovery_status == "exhausted":
        raise JobNotRequeueable(job.id, "queued (recovery exhausted)")

    now = _utc_now()
    job.queue_recovery_attempts = int(job.queue_recovery_attempts or 0) + 1
    job.queue_recovery_status = "recovering"
    job.queue_recovery_reason = reason
    job.last_queue_recovery_at = now
    job.updated_at = now
    session.add(job)
    return _insert_requeue_outbox(
        session,
        job,
        reason=reason,
        # Includes the publisher-grid rows so an already-published intent can
        # never be mistaken for this new one, and each recovery attempt gets a
        # distinct idempotency key.
        idempotency_key=(
            f"{job.id}:requeue:{job.queue_recovery_attempts}:{reason}:"
            f"{uuid4().hex}"
        ),
    )


def requeue_expired_jobs(session: Session) -> list[TrainingJob]:
    """Recover expired-lease jobs **and** record their republication intent.

    Unlike :func:`recover_expired_lease_jobs` this also writes a pending outbox
    record for every recovered job in the same transaction, so the worker's
    outbox sweep publishes them back to Vercel Queues.

    Returns the recovered jobs (now ``queued``).
    """
    recovered = recover_expired_lease_jobs(session)
    for job in recovered:
        if job.status == "queued":
            job.queue_recovery_attempts = int(job.queue_recovery_attempts or 0) + 1
            job.queue_recovery_status = "recovering"
            job.queue_recovery_reason = "Worker lease expired; a new queue message is scheduled."
            job.last_queue_recovery_at = _utc_now()
            _insert_requeue_outbox(
                session,
                job,
                reason="lease_expired",
                idempotency_key=f"{job.id}:lease-expired:{job.retry_count}",
            )
    return recovered


def requeue_stranded_jobs(
    session: Session, *, older_than_seconds: int = 300
) -> list[TrainingJob]:
    """Republish stale queued jobs whose last outbox event was already sent."""
    now = _utc_now()
    stranded: list[TrainingJob] = []
    for job in session.scalars(
        select(TrainingJob)
        .where(
            TrainingJob.status == "queued",
            TrainingJob.archived_at.is_(None),
        )
        .with_for_update(skip_locked=True)
    ).all():
        latest = _latest_outbox_for_job(session, job.id)
        if latest is None or latest.status == "pending":
            continue
        if job.queue_recovery_status == "exhausted":
            continue
        attempts = int(job.queue_recovery_attempts or 0)
        if attempts >= MAX_QUEUE_RECOVERY_ATTEMPTS:
            job.queue_recovery_status = "exhausted"
            job.queue_recovery_reason = (
                "Automatic queue recovery limit reached; operator action is required."
            )
            job.updated_at = now
            session.add(job)
            continue

        anchor = (
            job.last_queue_message_at
            or latest.last_delivered_at
            or latest.published_at
            or latest.updated_at
            or job.created_at
        )
        if anchor is not None and anchor.tzinfo is None:
            anchor = anchor.replace(tzinfo=timezone.utc)
        if older_than_seconds > 0:
            # Bounded exponential backoff with deterministic jitter so a queue
            # outage is retried progressively rather than in a tight loop. An
            # ``older_than_seconds`` of 0 disables the wait (immediate sweep).
            delay = max(
                older_than_seconds,
                _bounded_backoff(
                    str(job.id), attempts + 1, base_seconds=older_than_seconds
                ),
            )
            if anchor is not None and (now - anchor).total_seconds() < delay:
                continue

        job.queue_recovery_attempts = attempts + 1
        job.queue_recovery_status = "recovering"
        job.queue_recovery_reason = (
            "No worker claim followed the last queue delivery; a fresh message is scheduled."
        )
        job.last_queue_recovery_at = now
        session.add(job)
        _insert_requeue_outbox(
            session,
            job,
            reason="stranded_queued",
            idempotency_key=f"{job.id}:stranded:{job.queue_recovery_attempts}",
        )
        stranded.append(job)
    session.flush()
    return stranded


# ---------------------------------------------------------------------------
# Outbox
# ---------------------------------------------------------------------------


def list_pending_outbox(
    session: Session, *, limit: int = 100
) -> list[TrainingOutbox]:
    """Return pending outbox entries, oldest first, for republication."""
    return list(
        session.scalars(
            select(TrainingOutbox)
            .where(TrainingOutbox.status == "pending")
            .order_by(TrainingOutbox.created_at.asc(), TrainingOutbox.id.asc())
            .limit(limit)
        ).all()
    )


def claim_pending_outbox(
    session: Session,
    *,
    limit: int = 100,
    lease_seconds: int = 60,
) -> list[TrainingOutbox]:
    """Lease due outbox rows so overlapping publishers cannot race indefinitely.

    ``FOR UPDATE SKIP LOCKED`` is used on PostgreSQL so concurrent publishers
    pick disjoint rows instead of blocking. SQLite does not implement row
    locking; there the single-writer model serializes publishers instead, and
    the ``status`` guard in :func:`mark_outbox_published`/
    :func:`bump_outbox_attempts` keeps the outcome consistent.
    """
    now = _utc_now()
    entries = list(
        session.scalars(
            select(TrainingOutbox)
            .where(
                TrainingOutbox.status == "pending",
                (TrainingOutbox.next_attempt_at.is_(None))
                | (TrainingOutbox.next_attempt_at <= now),
                (TrainingOutbox.publication_lease_expires_at.is_(None))
                | (TrainingOutbox.publication_lease_expires_at <= now),
            )
            .order_by(TrainingOutbox.created_at.asc(), TrainingOutbox.id.asc())
            .limit(limit)
            .with_for_update(skip_locked=True)
        ).all()
    )
    for entry in entries:
        entry.publication_lease_token = uuid4()
        entry.publication_lease_expires_at = now + timedelta(seconds=lease_seconds)
    session.flush()
    return entries


def mark_outbox_published(
    session: Session,
    entry: TrainingOutbox,
    *,
    message_id: str | None = None,
    lease_token: UUID | None = None,
) -> bool:
    """Durably record that an outbox entry was published to the queue.

    Only a ``pending`` row can transition, so an overlapping publisher that
    already recorded publication wins and this call reports ``False`` instead
    of double-counting the attempt. When ``lease_token`` is supplied the update
    is additionally fenced to the publisher that holds the lease.
    """
    now = _utc_now()
    statement = update(TrainingOutbox).where(
        TrainingOutbox.id == entry.id,
        TrainingOutbox.status == "pending",
    )
    if lease_token is not None:
        statement = statement.where(
            TrainingOutbox.publication_lease_token == lease_token
        )
    result = session.execute(
        statement.values(
            status="published",
            attempts=TrainingOutbox.attempts + 1,
            published_at=now,
            updated_at=now,
            message_id=message_id,
            payload={
                **dict(entry.payload or {}),
                **({"message_id": message_id} if message_id is not None else {}),
            },
            next_attempt_at=None,
            publication_lease_token=None,
            publication_lease_expires_at=None,
            last_error=None,
            last_error_type=None,
        ).returning(TrainingOutbox.id)
    )
    published = result.scalar_one_or_none() is not None
    if published:
        session.refresh(entry)
    session.flush()
    return published


def bump_outbox_attempts(
    session: Session,
    entry: TrainingOutbox,
    *,
    error: str | None = None,
    error_type: str = "QueuePublishError",
    max_attempts: int = MAX_OUTBOX_PUBLISH_ATTEMPTS,
    lease_token: UUID | None = None,
) -> bool:
    """Record a failed publication attempt without publishing.

    Distinguishes *permanent configuration errors* from transient failures:
    a permanent error (missing/invalid credentials, unknown topic, deployment
    resolution failure) exhausts the entry immediately and flags the job for an
    operator, because retrying the same misconfiguration indefinitely only
    hides the problem. Transient errors back off with bounded exponential
    backoff + jitter and exhaust after ``max_attempts``.
    """
    now = _utc_now()
    attempt = int(entry.attempts or 0) + 1
    permanent = _is_permanent_publish_error(error_type, error)
    exhausted = permanent or attempt >= max_attempts
    values: dict[str, Any] = {
        "attempts": attempt,
        "updated_at": now,
        "last_error": error,
        "last_error_type": error_type[:200],
        "publication_lease_token": None,
        "publication_lease_expires_at": None,
        "status": "failed" if exhausted else "pending",
        "next_attempt_at": (
            None
            if exhausted
            else now
            + timedelta(
                seconds=_bounded_backoff(
                    str(entry.id), attempt, base_seconds=5, maximum_seconds=900
                )
            )
        ),
    }
    statement = update(TrainingOutbox).where(
        TrainingOutbox.id == entry.id,
        TrainingOutbox.status == "pending",
    )
    if lease_token is not None:
        statement = statement.where(
            TrainingOutbox.publication_lease_token == lease_token
        )
    updated = session.execute(
        statement.values(**values).returning(TrainingOutbox.id)
    ).scalar_one_or_none() is not None
    if updated:
        session.refresh(entry)
        if exhausted and entry.aggregate_type == "training_job":
            session.execute(
                update(TrainingJob)
                .where(
                    TrainingJob.id == entry.aggregate_id,
                    TrainingJob.status == "queued",
                    TrainingJob.archived_at.is_(None),
                )
                .values(
                    queue_recovery_status="exhausted",
                    queue_recovery_reason=(
                        "Queue publication failed: permanent configuration error; "
                        "operator action is required."
                        if permanent
                        else "Queue publication retries exhausted; operator action is required."
                    ),
                    updated_at=now,
                )
            )
    session.flush()
    return updated


#: Retries are driven by queue message redelivery, not by a separate retry
#: outbox row. When ``fail_training_job`` returns the job to ``queued`` with
#: its lease cleared, the worker's ``process_message`` leaves the current
#: queue message unacknowledged so the queue redelivers it after its
#: visibility timeout; the persisted ``retry_count`` on the job row prevents
#: double-counting. A dedicated retry outbox intent was considered and
#: deliberately not implemented: the atomic queued -> running claim plus
#: ``retry_count`` already give exactly-once training per attempt, and adding
#: a second publication path would only duplicate the queue message.


def record_queue_delivery(
    session: Session,
    *,
    outbox_id: UUID | None,
    message_id: str,
    delivery_count: int,
) -> None:
    """Record the latest consumer delivery without logging message payload data."""
    now = _utc_now()
    if outbox_id is None:
        return
    entry = session.get(TrainingOutbox, outbox_id)
    if entry is None:
        return
    entry.delivery_count = max(int(entry.delivery_count or 0), delivery_count)
    entry.last_delivered_at = now
    entry.acknowledged_at = None
    job = session.get(TrainingJob, entry.aggregate_id)
    if job is not None and job.status == "queued" and job.archived_at is None:
        job.last_queue_message_at = now
        job.queue_recovery_status = "recovering"
        job.queue_recovery_reason = (
            "Worker received the queue message; waiting for an atomic job claim."
        )
    session.add_all([entry, *([job] if job is not None else [])])
    session.flush()


def record_queue_acknowledgement(
    session: Session,
    *,
    outbox_id: UUID | None,
    message_id: str,
) -> None:
    if outbox_id is None:
        return
    entry = session.get(TrainingOutbox, outbox_id)
    if entry is None:
        return
    if entry.message_id is not None and entry.message_id != message_id:
        return
    entry.acknowledged_at = _utc_now()
    session.add(entry)
    session.flush()


def get_workspace(session: Session, workspace_id: UUID) -> Workspace | None:
    return session.get(Workspace, workspace_id)


def get_user(session: Session, user_id: UUID) -> User | None:
    return session.get(User, user_id)
