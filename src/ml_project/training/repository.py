"""Repository layer for durable training jobs and the transactional outbox.

All functions accept an open SQLAlchemy ``Session`` and flush changes without
committing. The caller (API route or worker) owns the transaction boundary so a
job mutation and its outbox record can commit atomically.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from ml_project.models import (
    TrainingJob,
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


class TrainingJobNotFound(LookupError):
    """Raised when a training job does not exist or is not visible to a workspace."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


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
    result = session.execute(
        update(TrainingJob)
        .where(TrainingJob.id == job_id, TrainingJob.status == "queued")
        .values(
            status="running",
            started_at=now,
            heartbeat_at=heartbeat_at,
            lease_duration_seconds=lease_duration_seconds,
            updated_at=now,
        )
        .returning(TrainingJob)
    )
    claimed = result.scalar_one_or_none()
    session.flush()
    return claimed


def complete_training_job(
    session: Session,
    job: TrainingJob,
    *,
    metrics: dict[str, Any] | None = None,
    artifact_reference: str | None = None,
) -> None:
    """Durably record a successful training result."""
    job.status = "succeeded"
    job.completed_at = _utc_now()
    job.updated_at = job.completed_at
    job.metrics = dict(metrics or {})
    job.error_details = None
    if artifact_reference is not None:
        job.artifact_reference = artifact_reference
    session.add(job)
    session.flush()


def fail_training_job(
    session: Session,
    job: TrainingJob,
    *,
    error_details: str,
    retry_count: int | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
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
    job.retry_count = attempts
    job.error_details = error_details
    job.updated_at = now
    if attempts > max_retries:
        job.status = "failed"
        job.completed_at = now
        job.heartbeat_at = None
        job.lease_duration_seconds = None
    else:
        job.status = "queued"
        job.started_at = None
        # Clear the lease so the job can be re-claimed cleanly.
        job.heartbeat_at = None
        job.lease_duration_seconds = None
    session.add(job)
    session.flush()
    return job


def cancel_training_job(session: Session, job: TrainingJob) -> None:
    """Request cancellation. A running job finishes its current attempt; a
    queued job is marked cancelled before a worker claims it."""
    job.status = "cancelled"
    job.completed_at = _utc_now()
    job.updated_at = job.completed_at
    session.add(job)
    session.flush()


def reset_training_job_to_queued(session: Session, job: TrainingJob) -> None:
    """Return a stalled ``running`` job to ``queued`` for retry."""
    if job.status != "running":
        return
    job.status = "queued"
    job.started_at = None
    job.heartbeat_at = None
    job.lease_duration_seconds = None
    job.updated_at = _utc_now()
    session.add(job)
    session.flush()


def refresh_heartbeat(session: Session, job: TrainingJob) -> None:
    """Refresh the worker lease heartbeat for a running job.

    Extends ``heartbeat_at`` to the current time so the job is not treated as
    expired while the worker is still actively training. Safe to call
    periodically during long-running training.
    """
    now = _utc_now()
    job.heartbeat_at = now
    job.updated_at = now
    session.add(job)
    session.flush()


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
        select(TrainingJob).where(TrainingJob.status == "running")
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
    session: Session, job: TrainingJob, *, reason: str
) -> TrainingOutbox:
    """Insert one pending requeue record for ``job`` (no dedupe check)."""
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
        },
        # Unique per attempt so the SDK idempotency key scopes to this
        # specific republication rather than the original submission.
        idempotency_key=f"{job.id}:requeue:{job.retry_count or 0}:{reason}",
        status="pending",
    )
    session.add(entry)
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

    * A **stranded ``queued`` job is never given a second outbox row**; the
      existing newest record is reused. Its message is either still pending
      publication (``pending``) or already in the queue (``published``), and
      the queue can redeliver it. Re-inserting would risk a duplicate message.
    * Only a ``running`` job with an **expired lease** gets a new outbox row,
      because the message for its previous attempt was consumed by the worker
      that died.

    Duplicate *training* is prevented independently of the queue by the atomic
    ``queued`` -> ``running`` claim in :func:`claim_training_job`.

    The caller owns the commit, so the status change and the outbox row commit
    together.

    Raises :class:`JobNotRequeueable` for terminal jobs or jobs whose lease is
    still valid.
    """
    if job.status not in {"queued", "running"}:
        raise JobNotRequeueable(job.id, job.status)
    if job.status == "running" and not is_lease_expired(job):
        raise JobNotRequeueable(job.id, "running (lease still valid)")

    was_running = job.status == "running"
    if was_running:
        reset_training_job_to_queued(session, job)

    if not was_running:
        latest = _latest_outbox_for_job(session, job.id)
        if latest is not None:
            return latest  # reuse the existing intent; no duplicate row

    return _insert_requeue_outbox(session, job, reason=reason)


def requeue_expired_jobs(session: Session) -> list[TrainingJob]:
    """Recover expired-lease jobs **and** record their republication intent.

    Unlike :func:`recover_expired_lease_jobs` this also writes a pending outbox
    record for every recovered job in the same transaction, so the worker's
    outbox sweep publishes them back to Vercel Queues.

    Returns the recovered jobs (now ``queued``).
    """
    recovered = recover_expired_lease_jobs(session)
    for job in recovered:
        # The job was already reset to ``queued``, so a recovered job always
        # needs a fresh publication intent (its message was consumed by the
        # worker that died).
        _insert_requeue_outbox(session, job, reason="lease_expired")
    return recovered


def requeue_stranded_jobs(
    session: Session, *, older_than_seconds: int = 300
) -> list[TrainingJob]:
    """Record republication intent for ``queued`` jobs that made no progress.

    Covers a message lost *after* a worker acknowledged it (e.g. shutdown
    between the DB commit and delivery confirmation). Only jobs whose last
    update is older than ``older_than_seconds`` are considered, so a freshly
    submitted job is never raced by this sweep.
    """
    cutoff = _utc_now() - timedelta(seconds=older_than_seconds)
    stranded: list[TrainingJob] = []
    for job in session.scalars(
        select(TrainingJob).where(TrainingJob.status == "queued")
    ).all():
        updated = job.updated_at or job.created_at
        if updated is not None and updated.tzinfo is None:
            updated = updated.replace(tzinfo=timezone.utc)
        if updated is not None and updated > cutoff:
            continue
        requeue_training_job(session, job, reason="stranded_queued")
        stranded.append(job)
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


def mark_outbox_published(
    session: Session,
    entry: TrainingOutbox,
    *,
    message_id: str | None = None,
) -> None:
    """Durably record that an outbox entry was published to the queue."""
    entry.status = "published"
    entry.published_at = _utc_now()
    entry.updated_at = entry.published_at
    if message_id is not None:
        entry.payload = {**dict(entry.payload or {}), "message_id": message_id}
    session.add(entry)
    session.flush()


def bump_outbox_attempts(
    session: Session,
    entry: TrainingOutbox,
    *,
    error: str | None = None,
) -> None:
    """Record a failed publication attempt without publishing."""
    entry.attempts = (entry.attempts or 0) + 1
    entry.updated_at = _utc_now()
    if error is not None:
        entry.last_error = error
    session.add(entry)
    session.flush()


def get_workspace(session: Session, workspace_id: UUID) -> Workspace | None:
    return session.get(Workspace, workspace_id)


def get_user(session: Session, user_id: UUID) -> User | None:
    return session.get(User, user_id)
