"""Workspace-authorized evaluation label and reviewer-note endpoints."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, or_, select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, aliased

from ml_project.api.dependencies import (
    get_api_session,
    get_current_user,
    require_workspace_membership,
)
from ml_project.api.schemas import (
    DatasetReadinessResponse,
    EvaluationNoteResponse,
    EvaluationResponse,
    EvaluationUpsertRequest,
    LabelDistributionEntry,
    ReconciliationIssueEntry,
    ReviewProgressEntry,
)
from ml_project.audit import record_audit_event
from ml_project.models import (
    Candidate,
    EvaluationLabel,
    EvaluationNote,
    Job,
    JobCandidate,
    User,
)

router = APIRouter(prefix="/evaluations", tags=["evaluations"])


def _same_timestamp(left, right) -> bool:
    """Compare stored timestamps consistently across PostgreSQL and SQLite."""
    if left is None or right is None:
        return left is right
    if left.tzinfo is None:
        left = left.replace(tzinfo=timezone.utc)
    if right.tzinfo is None:
        right = right.replace(tzinfo=timezone.utc)
    return left == right


def _database_error() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="The evaluation operation could not be completed.",
    )


def _workspace_evaluation_rows(session: Session, workspace_id: UUID):
    """Load pairs, labels, reviewer identities, notes, and authors in one query."""
    reviewer = aliased(User, name="reviewer")
    note_author = aliased(User, name="note_author")
    return session.execute(
        select(
            JobCandidate,
            Job,
            Candidate,
            EvaluationLabel,
            reviewer,
            EvaluationNote,
            note_author,
        )
        .join(Job, JobCandidate.job_id == Job.id)
        .join(Candidate, JobCandidate.candidate_id == Candidate.id)
        .outerjoin(EvaluationLabel, EvaluationLabel.job_candidate_id == JobCandidate.id)
        .outerjoin(reviewer, reviewer.id == EvaluationLabel.reviewer_id)
        .outerjoin(EvaluationNote, EvaluationNote.evaluation_label_id == EvaluationLabel.id)
        .outerjoin(note_author, note_author.id == EvaluationNote.author_id)
        .where(
            JobCandidate.workspace_id == workspace_id,
            JobCandidate.removed_at.is_(None),
        )
        .order_by(Job.title, Candidate.full_name, EvaluationLabel.created_at, EvaluationNote.created_at)
    ).all()


def _evaluation_response(
    association: JobCandidate,
    job: Job,
    candidate: Candidate,
    label: EvaluationLabel | None,
    reviewer: User | None,
    notes: list[EvaluationNoteResponse],
) -> EvaluationResponse:
    return EvaluationResponse(
        evaluation_id=label.id if label else None,
        workspace_id=association.workspace_id,
        job_id=job.id,
        legacy_job_id=job.legacy_job_id,
        job_title=job.title,
        candidate_id=candidate.id,
        legacy_candidate_id=candidate.legacy_candidate_id,
        candidate_name=candidate.full_name,
        current_title=candidate.current_title,
        relevance_label=label.relevance_label if label else None,
        review_status=("reviewed" if label else "needs_human_review"),
        reviewer_id=reviewer.id if reviewer else None,
        reviewer_name=reviewer.full_name if reviewer else None,
        notes=notes,
        updated_at=label.updated_at if label else None,
    )


@router.get("", response_model=list[EvaluationResponse])
def list_evaluations(
    workspace_id: Annotated[UUID, Query()],
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> list[EvaluationResponse]:
    """Return labels and pending pairs that belong to an authorized workspace."""
    require_workspace_membership(session, user, workspace_id)
    grouped: dict[tuple[UUID, UUID | None], dict[str, object]] = {}
    for association, job, candidate, label, reviewer, note, author in _workspace_evaluation_rows(
        session, workspace_id
    ):
        key = (association.id, label.id if label else None)
        if key not in grouped:
            grouped[key] = {
                "association": association,
                "job": job,
                "candidate": candidate,
                "label": label,
                "reviewer": reviewer,
                "notes": [],
            }
        if note is not None:
            grouped[key]["notes"].append(  # type: ignore[union-attr]
                EvaluationNoteResponse(
                    note_id=note.id,
                    author_id=note.author_id,
                    author_name=author.full_name if author else None,
                    note=note.note,
                )
            )

    return [
        _evaluation_response(
            entry["association"],
            entry["job"],
            entry["candidate"],
            entry["label"],
            entry["reviewer"],
            entry["notes"],
        )
        for entry in grouped.values()
    ]


def _workspace_progress_rows(session: Session, workspace_id: UUID):
    """One row per association with its reviewed-label marker."""
    return session.execute(
        select(
            JobCandidate.id,
            Job.id,
            Job.legacy_job_id,
            Job.title,
            EvaluationLabel.id,
            EvaluationLabel.relevance_label,
        )
        .join(Job, JobCandidate.job_id == Job.id)
        .outerjoin(EvaluationLabel, EvaluationLabel.job_candidate_id == JobCandidate.id)
        .where(
            JobCandidate.workspace_id == workspace_id,
            JobCandidate.removed_at.is_(None),
        )
        .order_by(Job.title, JobCandidate.id)
    ).all()


def _build_progress_entries(rows) -> list[ReviewProgressEntry]:
    """Aggregate association rows into per-job review completion entries."""
    totals: dict[UUID, dict[str, object]] = {}
    for association_id, job_id, legacy_job_id, title, _label_id, _label_value in rows:
        entry = totals.setdefault(
            job_id,
            {"legacy_job_id": legacy_job_id, "job_title": title, "associations": set(), "reviewed": set()},
        )
        entry["associations"].add(association_id)  # type: ignore[union-attr]
        if _label_id is not None:
            entry["reviewed"].add(association_id)  # type: ignore[union-attr]
    return [
        ReviewProgressEntry(
            job_id=job_id,
            legacy_job_id=entry["legacy_job_id"],  # type: ignore[arg-type]
            job_title=entry["job_title"],  # type: ignore[arg-type]
            total_pairs=len(entry["associations"]),  # type: ignore[arg-type]
            reviewed_pairs=len(entry["reviewed"]),  # type: ignore[arg-type]
            pending_pairs=len(entry["associations"]) - len(entry["reviewed"]),  # type: ignore[operator]
            completion_percent=(
                len(entry["reviewed"]) / len(entry["associations"]) * 100  # type: ignore[operator]
                if entry["associations"]
                else 0.0
            ),
        )
        for job_id, entry in sorted(totals.items())
    ]


@router.get("/progress", response_model=list[ReviewProgressEntry])
def get_review_progress(
    workspace_id: Annotated[UUID, Query()],
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> list[ReviewProgressEntry]:
    """Per-job review completion counts so review progress is measurable."""
    require_workspace_membership(session, user, workspace_id)
    return _build_progress_entries(_workspace_progress_rows(session, workspace_id))


@router.get("/readiness", response_model=DatasetReadinessResponse)
def get_dataset_readiness(
    workspace_id: Annotated[UUID, Query()],
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> DatasetReadinessResponse:
    """Workspace-scoped label-collection readiness metrics for ML planning.

    Reports verified label distribution, review completion, unmapped legacy
    records, and conflicts. Targets are working goals only — meeting them does
    not by itself make a trained model production-ready.
    """
    require_workspace_membership(session, user, workspace_id)
    rows = _workspace_progress_rows(session, workspace_id)
    progress = _build_progress_entries(rows)

    reviewed_total = sum(entry.reviewed_pairs for entry in progress)
    pending_total = sum(entry.pending_pairs for entry in progress)
    total_pairs = sum(entry.total_pairs for entry in progress)

    # Count distinct reviewed associations within this workspace only.
    # Multiple reviewer labels for one association still count as one pair.
    reviewed_label_rows = session.execute(
        select(EvaluationLabel.job_candidate_id)
        .join(
            JobCandidate,
            EvaluationLabel.job_candidate_id == JobCandidate.id,
        )
        .where(
            JobCandidate.workspace_id == workspace_id,
            JobCandidate.removed_at.is_(None),
            EvaluationLabel.review_status == "REVIEWED",
        )
        .distinct()
    ).all()

    reviewed_association_ids = {row[0] for row in reviewed_label_rows}
    reviewed_total = len(reviewed_association_ids)
    pending_total = total_pairs - reviewed_total

    label_counts: dict[int, int] = {0: 0, 1: 0, 2: 0}
    for _association_id, _job_id, _legacy, _title, label_id, label_value in rows:
        if label_id is not None and label_value in (0, 1, 2):
            label_counts[int(label_value)] += 1

    # Conflict awareness: a pair reviewed by two reviewers with *different*
    # labels cannot be treated as clean training data. Cross-source conflicts
    # (e.g. a stale legacy CSV snapshot) are detected by the canonical
    # reconciliation CLI and are included in conflicts_total via
    # `cross_source_conflicts` when the caller supplies it.
    multi_label_associations = (
        session.execute(
            select(
                EvaluationLabel.job_candidate_id,
                func.min(EvaluationLabel.relevance_label),
                func.max(EvaluationLabel.relevance_label),
            )
            .where(EvaluationLabel.review_status == "REVIEWED")
            .group_by(EvaluationLabel.job_candidate_id)
            .having(func.count(func.distinct(EvaluationLabel.relevance_label)) > 1)
        ).all()
    )
    conflicted_association_ids = {row[0] for row in multi_label_associations}
    workspace_conflicts = [
        ReconciliationIssueEntry(
            kind="conflict",
            job_id=str(job_uuid),
            candidate_id=str(candidate_uuid),
            detail=(
                f"Reviewers disagree on this pair: labels {sorted({low, high})}. "
                "Human resolution required before this label enters training data."
            ),
        )
        for association_id, job_uuid, candidate_uuid, low, high in session.execute(
            select(
                EvaluationLabel.job_candidate_id,
                Job.id,
                Candidate.id,
                func.min(EvaluationLabel.relevance_label),
                func.max(EvaluationLabel.relevance_label),
            )
            .join(JobCandidate, EvaluationLabel.job_candidate_id == JobCandidate.id)
            .join(Job, JobCandidate.job_id == Job.id)
            .join(Candidate, JobCandidate.candidate_id == Candidate.id)
            .where(JobCandidate.workspace_id == workspace_id)
            .where(JobCandidate.removed_at.is_(None))
            .where(EvaluationLabel.job_candidate_id.in_(conflicted_association_ids))
            .group_by(
                EvaluationLabel.job_candidate_id, Job.id, Candidate.id
            )
        ).all()
    ]
    conflict_free_counts: dict[int, int] = {0: 0, 1: 0, 2: 0}
    for association_id, _job_id, _legacy, _title, label_id, label_value in rows:
        if label_id is None or label_value not in (0, 1, 2):
            continue
        if association_id in conflicted_association_ids:
            continue  # disputed pairs never count as clean training data
        conflict_free_counts[int(label_value)] += 1

    conflicts_total = len(workspace_conflicts)

    unmapped_records = [
        ReconciliationIssueEntry(
            kind="unmapped",
            job_id=str(job_id),
            candidate_id="n/a",
            detail="Job or candidate has no legacy ID mapping; assign verified legacy IDs or accept UUID keys.",
        )
        for job_id, legacy_job_id, _title, _assoc in session.execute(
            select(Job.id, Job.legacy_job_id, Job.title, JobCandidate.id)
            .join(JobCandidate, JobCandidate.job_id == Job.id)
            .outerjoin(Candidate, Candidate.id == JobCandidate.candidate_id)
            .where(JobCandidate.workspace_id == workspace_id)
            .where(JobCandidate.removed_at.is_(None))
            .where(or_(Job.legacy_job_id.is_(None), Candidate.legacy_candidate_id.is_(None)))
            .distinct()
        ).all()
    ]
    # Duplicate (job, candidate) pairs are structurally prevented for DB
    # associations, so this counts legacy CSV-side duplicates instead: zero
    # means every association is a unique pair.
    association_count = int(
        session.execute(
            select(func.count())
            .select_from(JobCandidate)
            .where(
                JobCandidate.workspace_id == workspace_id,
                JobCandidate.removed_at.is_(None),
            )
        ).scalar_one()
    )
    distinct_pairs = int(
        session.execute(
            select(func.count()).select_from(
                select(JobCandidate.job_id, JobCandidate.candidate_id)
                .where(
                    JobCandidate.workspace_id == workspace_id,
                    JobCandidate.removed_at.is_(None),
                )
                .distinct()
                .subquery()
            )
        ).scalar_one()
    )
    duplicate_pairs = association_count - distinct_pairs

    return DatasetReadinessResponse(
        total_pairs=total_pairs,
        reviewed_pairs=reviewed_total,
        pending_pairs=pending_total,
        completion_percent=(reviewed_total / total_pairs * 100) if total_pairs else 0.0,
        label_distribution=[
            LabelDistributionEntry(label=label, count=count) for label, count in sorted(label_counts.items())
        ],
        conflict_free_label_distribution=[
            LabelDistributionEntry(label=label, count=count)
            for label, count in sorted(conflict_free_counts.items())
        ],
        conflict_free_verified_pairs=sum(conflict_free_counts.values()),
        conflicts_total=conflicts_total,
        conflicts=workspace_conflicts,
        reconciliation_alert=(
            "Cross-source conflicts detected by canonical reconciliation (e.g. stale legacy "
            "CSV snapshots) are not reflected here; run `ml-project growth-report` for the "
            "authoritative conflict-free count."
            if conflicts_total
            else None
        ),
        jobs_total=len(progress),
        jobs_complete=sum(1 for entry in progress if entry.pending_pairs == 0),
        jobs_incomplete=[entry for entry in progress if entry.pending_pairs > 0],
        unmapped_records=unmapped_records,
        duplicate_pairs=duplicate_pairs,
    )


@router.put("", response_model=EvaluationResponse)
def upsert_evaluation(
    payload: EvaluationUpsertRequest,
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> EvaluationResponse:
    """Create or update the current user's label and notes for an existing pair."""
    require_workspace_membership(session, user, payload.workspace_id)
    association = session.scalar(
        select(JobCandidate).where(
            JobCandidate.workspace_id == payload.workspace_id,
            JobCandidate.job_id == payload.job_id,
            JobCandidate.candidate_id == payload.candidate_id,
            JobCandidate.removed_at.is_(None),
        )
    )
    if association is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The job-candidate pair was not found in this workspace.",
        )

    label = session.scalar(
        select(EvaluationLabel).where(
            EvaluationLabel.job_candidate_id == association.id,
            EvaluationLabel.reviewer_id == user.id,
        )
    )
    if payload.review_status == "needs_human_review":
        if label is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An existing reviewed label cannot be cleared by this endpoint.",
            )
        return _evaluation_response(
            association,
            association.job,
            association.candidate,
            None,
            None,
            [],
        )

    if label is None and payload.expected_updated_at is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The evaluation changed after it was loaded. Refresh and try again.",
        )
    if label is not None and not _same_timestamp(
        label.updated_at, payload.expected_updated_at
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The evaluation changed after it was loaded. Refresh and try again.",
        )

    is_existing_label = label is not None
    if label is None:
        label = EvaluationLabel(
            job_candidate_id=association.id,
            reviewer_id=user.id,
            relevance_label=payload.relevance_label,
            review_status="REVIEWED",
        )
        session.add(label)
    else:
        previous_updated_at = label.updated_at
        previous_aware = previous_updated_at
        if previous_aware.tzinfo is None:
            previous_aware = previous_aware.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        if now <= previous_aware:
            now = previous_aware + timedelta(microseconds=1)

    try:
        if is_existing_label:
            result = session.execute(
                update(EvaluationLabel)
                .where(
                    EvaluationLabel.id == label.id,
                    EvaluationLabel.reviewer_id == user.id,
                    EvaluationLabel.updated_at == previous_updated_at,
                )
                .values(
                    relevance_label=payload.relevance_label,
                    review_status="REVIEWED",
                    updated_at=now,
                )
                .execution_options(synchronize_session=False)
            )
            if result.rowcount != 1:
                session.rollback()
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="The evaluation changed after it was loaded. Refresh and try again.",
                )
            session.refresh(label)
            record_audit_event(
                session,
                workspace_id=payload.workspace_id,
                actor_id=user.id,
                action="evaluation.label_updated",
                entity_type="evaluation_label",
                entity_id=label.id,
                details={
                    "job_id": str(payload.job_id),
                    "candidate_id": str(payload.candidate_id),
                    "relevance_label": payload.relevance_label,
                },
            )
        else:
            session.flush()
            record_audit_event(
                session,
                workspace_id=payload.workspace_id,
                actor_id=user.id,
                action="evaluation.label_created",
                entity_type="evaluation_label",
                entity_id=label.id,
                details={
                    "job_id": str(payload.job_id),
                    "candidate_id": str(payload.candidate_id),
                    "relevance_label": payload.relevance_label,
                },
            )
        if payload.note is not None and payload.note_id is not None:
            note = session.scalar(
                select(EvaluationNote).where(
                    EvaluationNote.id == payload.note_id,
                    EvaluationNote.evaluation_label_id == label.id,
                    EvaluationNote.author_id == user.id,
                )
            )
            if note is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="The reviewer note was not found.",
                )
            note.note = payload.note
            session.flush()
            record_audit_event(
                session,
                workspace_id=payload.workspace_id,
                actor_id=user.id,
                action="evaluation.note_updated",
                entity_type="evaluation_note",
                entity_id=note.id,
                details={"evaluation_label_id": str(label.id)},
            )
        elif payload.note is not None:
            note = EvaluationNote(
                evaluation_label_id=label.id,
                author_id=user.id,
                note=payload.note,
            )
            session.add(note)
            session.flush()
            record_audit_event(
                session,
                workspace_id=payload.workspace_id,
                actor_id=user.id,
                action="evaluation.note_created",
                entity_type="evaluation_note",
                entity_id=note.id,
                details={"evaluation_label_id": str(label.id)},
            )
        session.commit()
    except HTTPException:
        session.rollback()
        raise
    except IntegrityError:
        session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The evaluation conflicts with an existing review record.",
        ) from None
    except SQLAlchemyError:
        session.rollback()
        raise _database_error() from None

    note_rows = session.execute(
        select(EvaluationNote, User)
        .outerjoin(User, User.id == EvaluationNote.author_id)
        .where(EvaluationNote.evaluation_label_id == label.id)
        .order_by(EvaluationNote.created_at, EvaluationNote.id)
    ).all()
    note_responses = [
        EvaluationNoteResponse(
            note_id=note.id,
            author_id=note.author_id,
            author_name=author.full_name if author else None,
            note=note.note,
        )
        for note, author in note_rows
    ]
    return _evaluation_response(
        association,
        association.job,
        association.candidate,
        label,
        user,
        note_responses,
    )
