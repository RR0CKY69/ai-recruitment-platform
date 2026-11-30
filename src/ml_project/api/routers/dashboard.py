"""Read-only, workspace-isolated aggregates for the recruitment dashboard."""

from __future__ import annotations

import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from ml_project.api.dependencies import (
    get_api_session,
    get_current_user,
    require_workspace_membership,
)
from ml_project.api.schemas import (
    DashboardActivityPointResponse,
    DashboardJobCountResponse,
    DashboardKpisResponse,
    DashboardOverviewResponse,
    DashboardPipelineStageResponse,
    DashboardRecentActivityResponse,
    DashboardRecentCandidateResponse,
    DashboardRecentJobResponse,
)
from ml_project.capabilities.catalog import build_catalog
from ml_project.models import (
    AuditLog,
    Candidate,
    EvaluationLabel,
    Job,
    JobCandidate,
    User,
)

router = APIRouter(prefix="/dashboard", tags=["dashboard"])

_PIPELINE_ORDER = ("SOURCED", "REVIEWING", "SHORTLISTED", "REJECTED", "HIRED")


def _daily_counts(
    session: Session,
    model: type[JobCandidate | EvaluationLabel],
    workspace_id: uuid.UUID,
    since: datetime,
    *,
    reviewed_only: bool = False,
) -> Counter[str]:
    statement = select(model.created_at).join(
        JobCandidate,
        EvaluationLabel.job_candidate_id == JobCandidate.id,
    ) if model is EvaluationLabel else select(model.created_at)
    if model is EvaluationLabel:
        statement = statement.where(
            JobCandidate.workspace_id == workspace_id,
            JobCandidate.removed_at.is_(None),
            func.upper(EvaluationLabel.review_status) == "REVIEWED",
        )
    else:
        statement = statement.where(
            JobCandidate.workspace_id == workspace_id,
            JobCandidate.removed_at.is_(None),
        )
    rows = session.scalars(statement.where(model.created_at >= since)).all()
    return Counter(value.date().isoformat() for value in rows)


@router.get("/overview", response_model=DashboardOverviewResponse)
def get_dashboard_overview(
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[User, Depends(get_current_user)],
    workspace_id: Annotated[uuid.UUID, Query()],
) -> DashboardOverviewResponse:
    """Return all visual dashboard aggregates in one authorized request."""
    require_workspace_membership(session, user, workspace_id)

    active_jobs = (
        session.scalar(
            select(func.count())
            .select_from(Job)
            .where(Job.workspace_id == workspace_id, Job.status == "OPEN")
        )
        or 0
    )
    total_candidates = (
        session.scalar(
            select(func.count()).select_from(Candidate).where(Candidate.workspace_id == workspace_id)
        )
        or 0
    )
    matches = (
        session.scalar(
            select(func.count())
            .select_from(JobCandidate)
            .where(
                JobCandidate.workspace_id == workspace_id,
                JobCandidate.removed_at.is_(None),
            )
        )
        or 0
    )
    reviewed = (
        session.scalar(
            select(func.count(func.distinct(JobCandidate.id)))
            .select_from(EvaluationLabel)
            .join(JobCandidate, EvaluationLabel.job_candidate_id == JobCandidate.id)
            .where(
                JobCandidate.workspace_id == workspace_id,
                JobCandidate.removed_at.is_(None),
                func.upper(EvaluationLabel.review_status) == "REVIEWED",
            )
        )
        or 0
    )
    total_pairs = (
        session.scalar(
            select(func.count())
            .select_from(JobCandidate)
            .where(
                JobCandidate.workspace_id == workspace_id,
                JobCandidate.removed_at.is_(None),
            )
        )
        or 0
    )
    pending = max(int(total_pairs) - int(reviewed), 0)

    candidate_counts = dict(
        session.execute(
            select(JobCandidate.job_id, func.count())
            .where(
                JobCandidate.workspace_id == workspace_id,
                JobCandidate.removed_at.is_(None),
            )
            .group_by(JobCandidate.job_id)
        ).all()
    )
    jobs = session.scalars(
        select(Job).where(Job.workspace_id == workspace_id).order_by(desc(Job.updated_at))
    ).all()
    candidates_per_job = [
        DashboardJobCountResponse(job_id=job.id, title=job.title, count=candidate_counts.get(job.id, 0))
        for job in sorted(jobs, key=lambda job: (-candidate_counts.get(job.id, 0), job.title.casefold()))[:6]
    ]

    pipeline_rows = dict(
        session.execute(
            select(JobCandidate.stage, func.count())
            .where(
                JobCandidate.workspace_id == workspace_id,
                JobCandidate.removed_at.is_(None),
            )
            .group_by(JobCandidate.stage)
        ).all()
    )
    pipeline = [
        DashboardPipelineStageResponse(stage=stage, count=int(pipeline_rows.get(stage, 0)))
        for stage in _PIPELINE_ORDER
    ]

    now = datetime.now(timezone.utc)
    dates = [(now - timedelta(days=offset)).date().isoformat() for offset in range(29, -1, -1)]
    since = now - timedelta(days=29)
    match_activity = _daily_counts(session, JobCandidate, workspace_id, since)
    reviewed_activity = _daily_counts(session, EvaluationLabel, workspace_id, since)
    activity = [
        DashboardActivityPointResponse(
            date=date,
            matches=match_activity.get(date, 0),
            reviewed=reviewed_activity.get(date, 0),
        )
        for date in dates
    ]

    recent_activity = [
        DashboardRecentActivityResponse(
            id=row.id,
            action=row.action,
            entity_type=row.entity_type,
            created_at=row.created_at,
        )
        for row in session.scalars(
            select(AuditLog)
            .where(AuditLog.workspace_id == workspace_id)
            .order_by(desc(AuditLog.created_at))
            .limit(5)
        ).all()
    ]

    catalog = build_catalog(session, workspace_id)
    return DashboardOverviewResponse(
        workspace_id=workspace_id,
        kpis=DashboardKpisResponse(
            active_jobs=int(active_jobs),
            total_candidates=int(total_candidates),
            matches=int(matches),
            reviewed=int(reviewed),
            pending_review=int(pending),
        ),
        activity=activity,
        candidates_per_job=candidates_per_job,
        pipeline=pipeline,
        recent_jobs=[
            DashboardRecentJobResponse(
                job_id=job.id,
                title=job.title,
                status=job.status,
                candidate_count=int(candidate_counts.get(job.id, 0)),
                updated_at=job.updated_at,
            )
            for job in jobs[:5]
        ],
        recent_candidates=[
            DashboardRecentCandidateResponse(
                candidate_id=candidate.id,
                full_name=candidate.full_name,
                current_title=candidate.current_title,
                created_at=candidate.created_at,
            )
            for candidate in session.scalars(
                select(Candidate)
                .where(Candidate.workspace_id == workspace_id)
                .order_by(desc(Candidate.created_at))
                .limit(5)
            ).all()
        ],
        recent_activity=recent_activity,
        ai_capabilities=catalog["capabilities"],
        dataset=catalog["dataset"],
    )
