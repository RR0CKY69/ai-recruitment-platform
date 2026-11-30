"""Immutable job and candidate lifecycle event recording.

The helpers add rows to the caller's existing SQLAlchemy transaction. They
never commit, so business mutations and their events succeed or roll back
together.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from ml_project.models import JobCandidateStageEvent, JobLifecycleEvent

JOB_EVENT_TYPES = frozenset({"OPENED", "ON_HOLD", "CLOSED", "REOPENED", "FILLED"})
STAGES = frozenset({"SOURCED", "REVIEWING", "SHORTLISTED", "REJECTED", "HIRED"})
EVENT_SOURCES = frozenset({"live", "import"})


def _timestamp(value: datetime | None) -> datetime:
    return value or datetime.now(timezone.utc)


def record_job_event(
    session: Session,
    *,
    workspace_id: UUID,
    job_id: UUID,
    event_type: str,
    actor_id: UUID | None = None,
    source: str = "live",
    occurred_at: datetime | None = None,
    metadata: dict[str, Any] | None = None,
) -> JobLifecycleEvent:
    """Add one lifecycle event without committing the caller's transaction."""
    if event_type not in JOB_EVENT_TYPES:
        raise ValueError(f"Unsupported job lifecycle event: {event_type}")
    if source not in EVENT_SOURCES:
        raise ValueError(f"Unsupported lifecycle event source: {source}")
    timestamp = _timestamp(occurred_at)
    existing = session.scalar(
        select(JobLifecycleEvent).where(
            JobLifecycleEvent.workspace_id == workspace_id,
            JobLifecycleEvent.job_id == job_id,
            JobLifecycleEvent.event_type == event_type,
            JobLifecycleEvent.source == source,
            JobLifecycleEvent.occurred_at == timestamp,
        )
    )
    if existing is not None:
        return existing
    event = JobLifecycleEvent(
        workspace_id=workspace_id,
        job_id=job_id,
        event_type=event_type,
        actor_id=actor_id,
        source=source,
        occurred_at=timestamp,
        event_metadata=metadata or {},
    )
    session.add(event)
    return event


def record_stage_transition(
    session: Session,
    *,
    workspace_id: UUID,
    job_id: UUID,
    candidate_id: UUID,
    from_stage: str | None,
    to_stage: str,
    actor_id: UUID | None = None,
    source: str = "live",
    occurred_at: datetime | None = None,
    metadata: dict[str, Any] | None = None,
) -> JobCandidateStageEvent:
    """Add one stage transition without committing the caller's transaction."""
    if from_stage is not None and from_stage not in STAGES:
        raise ValueError(f"Unsupported previous candidate stage: {from_stage}")
    if to_stage not in STAGES:
        raise ValueError(f"Unsupported candidate stage: {to_stage}")
    if source not in EVENT_SOURCES:
        raise ValueError(f"Unsupported stage event source: {source}")
    timestamp = _timestamp(occurred_at)
    existing = session.scalar(
        select(JobCandidateStageEvent).where(
            JobCandidateStageEvent.workspace_id == workspace_id,
            JobCandidateStageEvent.job_id == job_id,
            JobCandidateStageEvent.candidate_id == candidate_id,
            JobCandidateStageEvent.from_stage == from_stage,
            JobCandidateStageEvent.to_stage == to_stage,
            JobCandidateStageEvent.source == source,
            JobCandidateStageEvent.occurred_at == timestamp,
        )
    )
    if existing is not None:
        return existing
    event = JobCandidateStageEvent(
        workspace_id=workspace_id,
        job_id=job_id,
        candidate_id=candidate_id,
        from_stage=from_stage,
        to_stage=to_stage,
        actor_id=actor_id,
        source=source,
        occurred_at=timestamp,
        event_metadata=metadata or {},
    )
    session.add(event)
    return event


def job_timeline(
    session: Session, *, workspace_id: UUID, job_id: UUID
) -> list[JobLifecycleEvent]:
    """Return workspace-scoped lifecycle history in chronological order."""
    return list(
        session.scalars(
            select(JobLifecycleEvent)
            .where(
                JobLifecycleEvent.workspace_id == workspace_id,
                JobLifecycleEvent.job_id == job_id,
            )
            .order_by(JobLifecycleEvent.occurred_at, JobLifecycleEvent.created_at, JobLifecycleEvent.id)
        ).all()
    )


def stage_durations(
    session: Session, *, workspace_id: UUID, job_id: UUID, candidate_id: UUID | None = None
) -> list[dict[str, Any]]:
    """Return adjacent stage intervals from immutable transition history."""
    statement = select(JobCandidateStageEvent).where(
        JobCandidateStageEvent.workspace_id == workspace_id,
        JobCandidateStageEvent.job_id == job_id,
    )
    if candidate_id is not None:
        statement = statement.where(JobCandidateStageEvent.candidate_id == candidate_id)
    events = session.scalars(
        statement.order_by(
            JobCandidateStageEvent.candidate_id,
            JobCandidateStageEvent.occurred_at,
            JobCandidateStageEvent.created_at,
            JobCandidateStageEvent.id,
        )
    ).all()
    result: list[dict[str, Any]] = []
    previous: dict[UUID, JobCandidateStageEvent] = {}
    for event in events:
        prior = previous.get(event.candidate_id)
        if prior is not None:
            result.append(
                {
                    "candidate_id": event.candidate_id,
                    "from_stage": prior.to_stage,
                    "to_stage": event.to_stage,
                    "started_at": prior.occurred_at,
                    "ended_at": event.occurred_at,
                    "duration_seconds": max(
                        0.0, (event.occurred_at - prior.occurred_at).total_seconds()
                    ),
                }
            )
        previous[event.candidate_id] = event
    return result


def fill_events(
    session: Session, *, workspace_id: UUID, job_id: UUID
) -> list[JobLifecycleEvent]:
    """Return recorded fill events for one workspace-scoped job."""
    return list(
        session.scalars(
            select(JobLifecycleEvent)
            .where(
                JobLifecycleEvent.workspace_id == workspace_id,
                JobLifecycleEvent.job_id == job_id,
                JobLifecycleEvent.event_type == "FILLED",
            )
            .order_by(JobLifecycleEvent.occurred_at, JobLifecycleEvent.created_at)
        ).all()
    )
