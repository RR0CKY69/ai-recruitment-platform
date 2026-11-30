"""Capability 5 — time-to-hire prediction (data contract + readiness).

A defensible target needs a job opening timestamp and an actual fill event:
``days_to_fill = filled_at - opened_at``. The current schema has neither a
job closure timestamp nor stage-transition history, so training is blocked.
This module ships the contract, leakage rules, and the readiness assessment
instead of inventing targets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from statistics import mean, median
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ml_project.capabilities.status import CapabilityUnavailable
from ml_project.models import Job, JobCandidate, JobCandidateStageEvent, JobLifecycleEvent

CAPABILITY_KEY = "time_to_hire"
MIN_TRAINABLE_JOBS = 30
RANDOM_STATE = 42

TARGET_DEFINITION = (
    "days_to_fill = (job_filled_at - job_opened_at) in whole days, where "
    "job_filled_at is the first transition to CLOSED with an accepted offer "
    "and job_opened_at is the first transition to OPEN."
)

LEAKAGE_RULES = [
    "Target must be derived from timestamps that occur after the features are observed.",
    "Never use final hiring outcome, offer acceptance, or closure status as a feature.",
    "Exclude any feature updated after the fill event (e.g. final stage, closing notes).",
    "Validate chronologically: train on earlier jobs, evaluate on later ones.",
]


@dataclass(frozen=True)
class TimeToHireFeatures:
    """Permitted job-level features, all observable at job opening time."""

    job_level: list[str] = field(
        default_factory=lambda: [
            "required_skill_count",
            "minimum_experience_years",
            "employment_type",
            "has_explicit_location",
            "description_length",
            "requirement_count",
        ]
    )
    excluded: list[str] = field(
        default_factory=lambda: [
            "hiring outcome",
            "final candidate stage",
            "number of rejected candidates",
            "any candidate personal attribute",
        ]
    )


def readiness(session: Session, workspace_id: Any | None = None) -> dict[str, Any]:
    """Measure whether the schema and data can support this capability."""
    job_filter = () if workspace_id is None else (Job.workspace_id == workspace_id,)
    association_filter = (
        () if workspace_id is None else (JobCandidate.workspace_id == workspace_id,)
    )
    total_jobs = (
        session.scalar(select(func.count()).select_from(Job).where(*job_filter)) or 0
    )
    closed_jobs = (
        session.scalar(
            select(func.count()).select_from(Job).where(Job.status == "CLOSED", *job_filter)
        )
        or 0
    )
    hired_pairs = (
        session.scalar(
            select(func.count())
            .select_from(JobCandidate)
            .where(JobCandidate.stage == "HIRED", *association_filter)
        )
        or 0
    )
    jobs_with_hire = (
        session.scalar(
            select(func.count(func.distinct(JobCandidate.job_id)))
            .select_from(JobCandidate)
            .where(JobCandidate.stage == "HIRED", *association_filter)
        )
        or 0
    )
    open_jobs = (
        session.scalar(
            select(func.count(func.distinct(JobLifecycleEvent.job_id)))
            .select_from(JobLifecycleEvent)
            .where(
                JobLifecycleEvent.workspace_id == workspace_id
                if workspace_id is not None
                else True,
                JobLifecycleEvent.event_type == "OPENED",
            )
        )
        or 0
    )
    filled_jobs = (
        session.scalar(
            select(func.count(func.distinct(JobLifecycleEvent.job_id)))
            .select_from(JobLifecycleEvent)
            .where(
                JobLifecycleEvent.workspace_id == workspace_id
                if workspace_id is not None
                else True,
                JobLifecycleEvent.event_type == "FILLED",
            )
        )
        or 0
    )
    complete_job_ids = (
        select(JobLifecycleEvent.job_id)
        .where(
            JobLifecycleEvent.workspace_id == workspace_id
            if workspace_id is not None
            else True,
            JobLifecycleEvent.event_type.in_(("OPENED", "FILLED")),
        )
        .group_by(JobLifecycleEvent.job_id)
        .having(func.count(func.distinct(JobLifecycleEvent.event_type)) == 2)
        .subquery()
    )
    complete_jobs = session.scalar(select(func.count()).select_from(complete_job_ids)) or 0
    blockers = []
    if open_jobs == 0:
        blockers.append("no recorded OPENED events: opening timestamps are unavailable")
    if filled_jobs == 0:
        blockers.append("no recorded FILLED events: fill timestamps are unavailable")
    if complete_jobs < MIN_TRAINABLE_JOBS:
        blockers.append(
            f"only {complete_jobs} job(s) have both OPENED and FILLED events; "
            f"{MIN_TRAINABLE_JOBS} are required for chronological validation"
        )
    blockers.append(
        "prediction remains unavailable until immutable lifecycle events provide "
        "provable opening and fill timestamps"
    )
    return {
        "capability": CAPABILITY_KEY,
        "state": "blocked_insufficient_data",
        "feasible_now": False,
        "target_definition": TARGET_DEFINITION,
        "validation": "chronological split by job opening date (no random shuffling)",
        "metrics_contract": ["mae", "rmse", "r2"],
        "feature_contract": {
            "job_level": TimeToHireFeatures().job_level,
            "excluded": TimeToHireFeatures().excluded,
        },
        "leakage_rules": LEAKAGE_RULES,
        "observed": {
            "jobs_total": int(total_jobs),
            "jobs_closed": int(closed_jobs),
            "associations_hired": int(hired_pairs),
            "jobs_with_hire": int(jobs_with_hire),
            "jobs_with_open_event": int(open_jobs),
            "jobs_with_fill_event": int(filled_jobs),
            "jobs_with_complete_fill_history": int(complete_jobs),
            "jobs_missing_open_event": max(0, int(total_jobs) - int(open_jobs)),
            "jobs_missing_fill_event": max(0, int(total_jobs) - int(filled_jobs)),
            "min_trainable_jobs": MIN_TRAINABLE_JOBS,
        },
        "blockers": blockers,
    }


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


def analytics(session: Session, workspace_id: Any) -> dict[str, Any]:
    """Return descriptive hiring velocity metrics from immutable event timestamps."""
    jobs = {
        job.id: job
        for job in session.scalars(select(Job).where(Job.workspace_id == workspace_id)).all()
    }
    lifecycle_events = session.scalars(
        select(JobLifecycleEvent)
        .where(JobLifecycleEvent.workspace_id == workspace_id)
        .order_by(JobLifecycleEvent.occurred_at, JobLifecycleEvent.created_at, JobLifecycleEvent.id)
    ).all()
    by_job: dict[Any, list[JobLifecycleEvent]] = {}
    seen: set[tuple[Any, str, datetime]] = set()
    for event in lifecycle_events:
        key = (event.job_id, event.event_type, _utc(event.occurred_at))
        if key not in seen:
            seen.add(key)
            by_job.setdefault(event.job_id, []).append(event)

    opened: dict[Any, datetime] = {}
    filled: dict[Any, datetime] = {}
    for job_id, events in by_job.items():
        for event in events:
            timestamp = _utc(event.occurred_at)
            if event.event_type == "OPENED" and job_id not in opened:
                opened[job_id] = timestamp
            if event.event_type == "FILLED" and job_id not in filled:
                filled[job_id] = timestamp

    durations_days = [
        (filled[job_id] - opened[job_id]).total_seconds() / 86400
        for job_id in opened.keys() & filled.keys()
        if filled[job_id] >= opened[job_id]
    ]
    now = datetime.now(timezone.utc)
    open_job_ages = [
        {
            "job_id": job_id,
            "title": jobs[job_id].title,
            "status": jobs[job_id].status,
            "opened_at": opened_at,
            "age_days": round(max(0.0, (now - opened_at).total_seconds() / 86400), 2),
        }
        for job_id, opened_at in sorted(opened.items(), key=lambda item: str(item[0]))
        if job_id in jobs and job_id not in filled and jobs[job_id].status != "CLOSED"
    ]

    stage_events = session.scalars(
        select(JobCandidateStageEvent)
        .where(JobCandidateStageEvent.workspace_id == workspace_id)
        .order_by(
            JobCandidateStageEvent.candidate_id,
            JobCandidateStageEvent.occurred_at,
            JobCandidateStageEvent.created_at,
            JobCandidateStageEvent.id,
        )
    ).all()
    stage_seen: set[tuple[Any, Any, str | None, str, datetime]] = set()
    previous: dict[tuple[Any, Any], JobCandidateStageEvent] = {}
    stage_durations: dict[str, list[float]] = {}
    for event in stage_events:
        timestamp = _utc(event.occurred_at)
        key = (event.job_id, event.candidate_id, event.from_stage, event.to_stage, timestamp)
        if key in stage_seen:
            continue
        stage_seen.add(key)
        pair = (event.job_id, event.candidate_id)
        prior = previous.get(pair)
        if prior is not None:
            days = max(0.0, (timestamp - _utc(prior.occurred_at)).total_seconds() / 86400)
            transition = f"{prior.to_stage} → {event.to_stage}"
            stage_durations.setdefault(transition, []).append(days)
        previous[pair] = event

    stage_distribution = [
        {
            "transition": transition,
            "count": len(values),
            "median_days": round(median(values), 2),
            "mean_days": round(mean(values), 2),
        }
        for transition, values in sorted(stage_durations.items())
    ]
    total_jobs = len(jobs)
    jobs_with_events = len(set(by_job) & set(jobs))
    complete_records = len(durations_days)
    missing_open = max(0, total_jobs - len(set(opened) & set(jobs)))
    missing_fill = max(0, total_jobs - len(set(filled) & set(jobs)))
    coverage = (complete_records / total_jobs * 100) if total_jobs else 0.0
    blockers = [
        "Prediction remains unavailable; this endpoint reports descriptive analytics only."
    ]
    if complete_records == 0:
        blockers.append("No jobs have both recorded OPENED and FILLED events.")
    if missing_open:
        blockers.append(f"{missing_open} job(s) have no recorded OPENED event.")
    if missing_fill:
        blockers.append(f"{missing_fill} job(s) have no recorded FILLED event.")
    return {
        "capability": CAPABILITY_KEY,
        "state": "descriptive_only" if complete_records or opened else "insufficient_history",
        "prediction_available": False,
        "metrics": {
            "total_jobs_with_open_event": len(set(opened) & set(jobs)),
            "total_jobs_with_fill_event": len(set(filled) & set(jobs)),
            "jobs_with_complete_history": complete_records,
            "median_time_to_fill_days": round(median(durations_days), 2) if durations_days else None,
            "mean_time_to_fill_days": round(mean(durations_days), 2) if durations_days else None,
            "filled_jobs_included": complete_records,
            "open_job_ages": open_job_ages,
            "stage_duration_distributions": stage_distribution,
        },
        "coverage": {
            "jobs_total": total_jobs,
            "jobs_with_lifecycle_events": jobs_with_events,
            "jobs_missing_open_event": missing_open,
            "jobs_missing_fill_event": missing_fill,
            "complete_records": complete_records,
            "coverage_percentage": round(coverage, 2),
        },
        "blockers": blockers,
    }


def predict_time_to_hire(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
    """Unavailable by design until fill-event history exists."""
    raise CapabilityUnavailable(
        CAPABILITY_KEY,
        "no historical fill events; see docs/ML_CAPABILITY_SPECIFICATIONS.md for the data contract",
    )
