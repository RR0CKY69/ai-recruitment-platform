"""Durable ML training-job API.

Endpoints are workspace-authorized and never train synchronously inside a
request. Submission creates a PostgreSQL-backed training job (``queued``)
and publishes it to the training queue; a background worker runs training
asynchronously and durably records the result.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from ml_project.api.dependencies import (
    get_api_session,
    get_current_user,
    require_workspace_membership,
)
from ml_project.api.schemas import (
    ModelTrainingReadinessResponse,
    TrainingJobListResponse,
    TrainingJobResponse,
    TrainingJobSubmitAllRequest,
    TrainingJobSubmitRequest,
    TrainingJobSubmitResponse,
    TrainingReadinessResponse,
)
from ml_project.capabilities import ranking, segmentation
from ml_project.capabilities.retraining import training_eligibility
from ml_project.config import is_durable_training_available
from ml_project.feature_extraction import build_training_dataset
from ml_project.models import Candidate, Job, JobCandidate
from ml_project.training import outbox
from ml_project.training.repository import (
    MODEL_TYPE_RANKING,
    MODEL_TYPE_SEGMENTATION,
    MODEL_TYPE_SUITABILITY,
    JobNotRequeueable,
    TrainingJobNotFound,
    create_training_job_and_outbox,
    get_training_job,
    job_is_requeueable,
    list_training_jobs,
    mark_outbox_published,
    requeue_training_job,
)

router = APIRouter(prefix="/training", tags=["training"])

TRAINING_MODEL_TYPES = (MODEL_TYPE_SUITABILITY, MODEL_TYPE_RANKING, MODEL_TYPE_SEGMENTATION)


def _workspace_scoped_job(session: Session, workspace_id: uuid.UUID, job_id: uuid.UUID) -> Job:
    job = session.scalar(
        select(Job).where(Job.id == job_id, Job.workspace_id == workspace_id)
    )
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Job not found in workspace."
        )
    return job


def _assigned_candidates(
    session: Session, workspace_id: uuid.UUID, job_id: uuid.UUID
) -> list:
    associations = session.scalars(
        select(JobCandidate)
        .options(selectinload(JobCandidate.candidate).selectinload(Candidate.skills))
        .where(
            JobCandidate.workspace_id == workspace_id,
            JobCandidate.job_id == job_id,
            JobCandidate.removed_at.is_(None),
        )
    ).all()
    return [association.candidate for association in associations]


def _readiness_for_model_type(
    session: Session,
    workspace_id: uuid.UUID,
    model_type: str,
    *,
    durable: bool,
) -> ModelTrainingReadinessResponse:
    dataset = build_training_dataset(session, workspace_id=workspace_id)
    eligible = False
    blockers: list[str] = []
    reason = ""
    eligible_jobs = int(dataset.job_group.nunique())
    eligible_pairs = len(dataset.target)
    required_jobs = 0
    required_pairs = 0
    dataset_fingerprint = None

    if model_type == MODEL_TYPE_SUITABILITY:
        eligibility = training_eligibility(dataset)
        eligible = eligibility["eligible"]
        blockers = list(eligibility["blockers"])
        required_jobs = eligibility["minimums"]["job_groups"]
        required_pairs = eligibility["minimums"]["pairs"]
        dataset_fingerprint = eligibility.get("dataset_fingerprint")
        if not eligible:
            reason = "; ".join(blockers) or "Dataset does not meet the suitability training gate."
        else:
            reason = "Dataset meets the suitability training gate."
    elif model_type == MODEL_TYPE_RANKING:
        readiness = ranking.ranking_readiness(session, workspace_id=workspace_id)
        eligible = bool(readiness["feasible_now"])
        blockers = [] if eligible else [readiness["reason"]]
        required_jobs = int(readiness["minimum_total_job_groups"])
        required_pairs = int(readiness["required_total_pairs"])
        dataset_fingerprint = readiness["dataset"]["fingerprint"]
        reason = readiness["reason"]
    elif model_type == MODEL_TYPE_SEGMENTATION:
        from ml_project.models import Candidate

        candidates = list(
            session.scalars(select(Candidate).where(Candidate.workspace_id == workspace_id)).all()
        )
        readiness = segmentation.training_readiness(
            candidates, workspace_id=workspace_id
        )
        eligible = bool(readiness["eligible"])
        blockers = list(readiness["blockers"])
        required_candidates = int(readiness["required_candidates"])
        reason = readiness["reason"]
        dataset_fingerprint = readiness.get("dataset_fingerprint")
        # segmentation has no job/pair minimums.
        required_jobs = 0
        required_pairs = 0
        eligible_pairs = 0
        eligible_jobs = 0
        _ = required_candidates
    else:
        eligible = False
        blockers = [f"Unknown model type: {model_type}"]
        reason = f"Unknown model type: {model_type}"

    can_train_now = durable and eligible and not blockers

    return ModelTrainingReadinessResponse(
        model_type=model_type,
        eligible=eligible,
        can_train_now=can_train_now,
        blockers=blockers,
        reason=reason,
        dataset_fingerprint=dataset_fingerprint,
        eligible_jobs=eligible_jobs,
        eligible_pairs=eligible_pairs,
        required_jobs=required_jobs,
        required_pairs=required_pairs,
    )


@router.post("/jobs", response_model=TrainingJobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def submit_training_job(
    payload: TrainingJobSubmitRequest,
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[Any, Depends(get_current_user)],
) -> TrainingJobSubmitResponse:
    """Submit one model for durable training.

    Validates readiness, creates a ``queued`` training job and publishes it to
    the training queue. Returns the job id immediately; training runs in the
    background worker, never inside this request.
    """
    require_workspace_membership(session, user, payload.workspace_id)
    durable = is_durable_training_available()
    readiness = _readiness_for_model_type(session, payload.workspace_id, payload.model_type, durable=durable)
    if not readiness.can_train_now:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "capability": "training",
                "model_type": payload.model_type,
                "can_train_now": False,
                "blockers": readiness.blockers,
                "reason": readiness.reason,
            },
        )

    idempotency_key = f"training:{payload.workspace_id}:{payload.model_type}:{uuid.uuid4()}"
    job, _entry = create_training_job_and_outbox(
        session,
        workspace_id=payload.workspace_id,
        requested_by_id=user.id,
        model_type=payload.model_type,
        dataset_fingerprint=readiness.dataset_fingerprint or "",
        training_config={"model_type": payload.model_type},
        idempotency_key=idempotency_key,
    )
    session.commit()

    # Publish to the training queue transactionally (the outbox entry was
    # inserted with the job in the same committed transaction above).
    publisher = outbox.get_outbox_publisher()
    message_id = publisher.publish(
        topic="training-jobs",
        payload={
            "job_id": str(job.id),
            "model_type": payload.model_type,
            "workspace_id": str(payload.workspace_id),
        },
        idempotency_key=job.id,
    )
    from ml_project.training.repository import mark_outbox_published

    mark_outbox_published(session, _entry, message_id=message_id)
    session.commit()

    return TrainingJobSubmitResponse(job_id=job.id, status=job.status)


@router.post("/jobs/train-all", response_model=list[TrainingJobSubmitResponse])
def submit_all_eligible_models(
    payload: TrainingJobSubmitAllRequest,
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[Any, Depends(get_current_user)],
) -> list[TrainingJobSubmitResponse]:
    """Submit every eligible model type for durable training.

    Returns one accepted job per eligible model type. Model types whose data
    gate is not met are skipped.
    """
    require_workspace_membership(session, user, payload.workspace_id)
    durable = is_durable_training_available()
    submitted: list[TrainingJobSubmitResponse] = []
    publisher = outbox.get_outbox_publisher()
    from ml_project.training.repository import mark_outbox_published

    for model_type in TRAINING_MODEL_TYPES:
        readiness = _readiness_for_model_type(
            session, payload.workspace_id, model_type, durable=durable
        )
        if not readiness.can_train_now:
            continue
        job, entry = create_training_job_and_outbox(
            session,
            workspace_id=payload.workspace_id,
            requested_by_id=user.id,
            model_type=model_type,
            dataset_fingerprint=readiness.dataset_fingerprint or "",
            training_config={"model_type": model_type},
            idempotency_key=f"training:{payload.workspace_id}:{model_type}:{uuid.uuid4()}",
        )
        session.commit()
        message_id = publisher.publish(
            topic="training-jobs",
            payload={
                "job_id": str(job.id),
                "model_type": model_type,
                "workspace_id": str(payload.workspace_id),
            },
            idempotency_key=job.id,
        )
        mark_outbox_published(session, entry, message_id=message_id)
        session.commit()
        submitted.append(TrainingJobSubmitResponse(job_id=job.id, status=job.status))
    return submitted


@router.post(
    "/jobs/{job_id}/requeue",
    response_model=TrainingJobSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def requeue_training_job_endpoint(
    job_id: uuid.UUID,
    workspace_id: Annotated[uuid.UUID, Query()],
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[Any, Depends(get_current_user)],
) -> TrainingJobSubmitResponse:
    """Re-drive a stranded or abandoned training job.

    Safety net for when the queue dropped a message or a worker died with the
    job still ``running``. The job is returned to ``queued`` and a publication
    intent is written to the transactional outbox in the same transaction; the
    worker's outbox sweep (or this request) then publishes it.

    Only ``queued`` jobs and ``running`` jobs with an **expired** lease are
    requeueable. Terminal jobs and jobs held under a valid lease are rejected
    with 409, so a requeue can never interrupt active training or resurrect a
    finished job. Requeueing is idempotent: repeating it for the same attempt
    does not create a second outbox record.
    """
    require_workspace_membership(session, user, workspace_id)
    try:
        job = get_training_job(session, job_id, workspace_id)
    except TrainingJobNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Training job not found in workspace.",
        )
    if not job_is_requeueable(job):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "capability": "training",
                "job_id": str(job.id),
                "status": job.status,
                "reason": "Only queued jobs or running jobs with an expired lease can be requeued.",
            },
        )
    try:
        entry = requeue_training_job(session, job, reason="api_requeue")
    except JobNotRequeueable as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"capability": "training", "reason": str(error)},
        )
    session.commit()

    # Publish immediately when possible. A queue outage is not an error: the
    # pending outbox row is durable and the worker sweep publishes it later.
    if entry.status == "pending":
        try:
            message_id = outbox.get_outbox_publisher().publish(
                topic=entry.topic,
                payload=dict(entry.payload or {}),
                idempotency_key=entry.idempotency_key,
            )
            mark_outbox_published(session, entry, message_id=message_id)
            session.commit()
        except BaseException:  # noqa: BLE001 - durable outbox retries this later
            session.rollback()

    session.refresh(job)
    return TrainingJobSubmitResponse(job_id=job.id, status=job.status)


@router.get("/jobs/{job_id}", response_model=TrainingJobResponse)
def get_training_job_status(
    job_id: uuid.UUID,
    workspace_id: Annotated[uuid.UUID, Query()],
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[Any, Depends(get_current_user)],
) -> TrainingJobResponse:
    """Return the status of one workspace-scoped training job."""
    require_workspace_membership(session, user, workspace_id)
    try:
        job = get_training_job(session, job_id, workspace_id)
    except TrainingJobNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Training job not found in workspace.",
        )
    return TrainingJobResponse(
        id=job.id,
        workspace_id=job.workspace_id,
        requested_by_id=job.requested_by_id,
        model_type=job.model_type,
        dataset_fingerprint=job.dataset_fingerprint,
        status=job.status,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        metrics=job.metrics or {},
        artifact_reference=job.artifact_reference,
        retry_count=job.retry_count,
        error_details=job.error_details,
    )


@router.get("/jobs", response_model=TrainingJobListResponse)
def list_training_jobs_history(
    workspace_id: Annotated[uuid.UUID, Query()],
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[Any, Depends(get_current_user)],
    status: Annotated[str | None, Query()] = None,
    model_type: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> TrainingJobListResponse:
    """Return workspace-scoped training history, newest first."""
    require_workspace_membership(session, user, workspace_id)
    jobs = list_training_jobs(
        session,
        workspace_id,
        status=status,
        model_type=model_type,
        limit=limit,
        offset=offset,
    )
    return TrainingJobListResponse(
        jobs=[
            TrainingJobResponse(
                id=job.id,
                workspace_id=job.workspace_id,
                requested_by_id=job.requested_by_id,
                model_type=job.model_type,
                dataset_fingerprint=job.dataset_fingerprint,
                status=job.status,
                created_at=job.created_at,
                started_at=job.started_at,
                completed_at=job.completed_at,
                metrics=job.metrics or {},
                artifact_reference=job.artifact_reference,
                retry_count=job.retry_count,
                error_details=job.error_details,
            )
            for job in jobs
        ]
    )


@router.get("/readiness", response_model=TrainingReadinessResponse)
def get_training_readiness(
    workspace_id: Annotated[uuid.UUID, Query()],
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[Any, Depends(get_current_user)],
) -> TrainingReadinessResponse:
    """Return current model readiness for every trainable model type."""
    require_workspace_membership(session, user, workspace_id)
    durable = is_durable_training_available()
    models = [
        _readiness_for_model_type(session, workspace_id, model_type, durable=durable)
        for model_type in TRAINING_MODEL_TYPES
    ]
    return TrainingReadinessResponse(
        workspace_id=workspace_id,
        durable_training_available=durable,
        models=models,
    )
