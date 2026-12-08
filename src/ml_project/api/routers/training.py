"""Durable ML training-job API.

Endpoints are workspace-authorized and never train synchronously inside a
request. Submission creates a PostgreSQL-backed training job (``queued``)
and publishes it to the training queue; a background worker runs training
asynchronously and durably records the result.
"""

from __future__ import annotations

import os
import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from ml_project.api.dependencies import (
    bearer_scheme,
    get_api_session,
    get_current_user,
    require_workspace_membership,
)
from ml_project.api.schemas import (
    ModelTrainingReadinessResponse,
    TrainingHealthResponse,
    TrainingHistoryArchiveRequest,
    TrainingHistoryArchiveResponse,
    TrainingJobListResponse,
    TrainingJobResponse,
    TrainingJobSubmitAllRequest,
    TrainingJobSubmitRequest,
    TrainingJobSubmitResponse,
    TrainingReadinessResponse,
)
from ml_project.capabilities import ranking, segmentation
from ml_project.capabilities.retraining import (
    SUITABILITY_FINGERPRINT_UNCHANGED,
    latest_successful_snapshot,
    suitability_fingerprints,
    training_eligibility,
)
from ml_project.config import is_durable_training_available
from ml_project.feature_extraction import build_training_dataset
from ml_project.model_registry import default_registry_root
from ml_project.models import Candidate, Job, JobCandidate, TrainingJob, WorkspaceMember
from ml_project.training import outbox
from ml_project.training.repository import (
    MODEL_TYPE_RANKING,
    MODEL_TYPE_SEGMENTATION,
    MODEL_TYPE_SUITABILITY,
    JobNotRequeueable,
    TrainingJobNotFound,
    archive_training_jobs,
    create_training_job_and_outbox,
    get_training_job,
    job_is_requeueable,
    list_training_jobs,
    mark_outbox_published,
    requeue_training_job,
)

router = APIRouter(prefix="/training", tags=["training"])

TRAINING_MODEL_TYPES = (MODEL_TYPE_SUITABILITY, MODEL_TYPE_RANKING, MODEL_TYPE_SEGMENTATION)

#: Job states that still consume a worker attempt for their dataset fingerprint.
ACTIVE_JOB_STATUSES = ("queued", "running")


def _suitability_fingerprint_blocker(readiness: ModelTrainingReadinessResponse) -> str | None:
    """Return the unchanged-fingerprint blocker text, if that is why training is denied."""
    if readiness.model_type != MODEL_TYPE_SUITABILITY:
        return None
    if SUITABILITY_FINGERPRINT_UNCHANGED in readiness.blockers:
        return SUITABILITY_FINGERPRINT_UNCHANGED
    return None


def _active_suitability_fingerprint(
    session: Session,
    workspace_id: uuid.UUID,
    fingerprint: str | None,
    model_type: str = MODEL_TYPE_SUITABILITY,
) -> uuid.UUID | None:
    """Return the id of an in-flight suitability job training on ``fingerprint``.

    Closes the window between submission and completion in which the last
    successful snapshot has not yet picked up the new data: a second submission
    for the same unchanged dataset would queue duplicate training. Only
    ``queued``/``running`` jobs are considered, so a retry after a failure is
    still allowed.
    """
    if not fingerprint:
        return None
    return session.scalar(
        select(TrainingJob.id).where(
            TrainingJob.workspace_id == workspace_id,
            TrainingJob.model_type == model_type,
            TrainingJob.status.in_(ACTIVE_JOB_STATUSES),
            TrainingJob.dataset_fingerprint == fingerprint,
        )
    )


def _raise_training_conflict(
    readiness: ModelTrainingReadinessResponse, *, reason: str | None = None
) -> None:
    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={
            "capability": "training",
            "model_type": readiness.model_type,
            "can_train_now": False,
            "blockers": readiness.blockers,
            "reason": reason or readiness.reason,
        },
    )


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


def _suitability_dataset_unchanged(
    workspace_id: uuid.UUID,
    *,
    fingerprint: str,
    legacy_fingerprint: str,
) -> bool:
    """True if this workspace's last successful run already used this data.

    Resolves the registry exactly like the worker does (``_run_suitability``
    passes ``default_registry_root()`` to ``retrain_suitability``) and compares
    against the workspace-scoped latest verified snapshot, so one workspace's
    snapshot can never block another workspace. The legacy, workspace-less
    fingerprint is accepted as equal for snapshots registered before workspace
    scoping was added, mirroring ``retrain_suitability``.
    """
    existing = latest_successful_snapshot(
        default_registry_root(), workspace_id=workspace_id
    )
    if not existing:
        return False
    previous = existing.get("dataset_fingerprint")
    return previous is not None and previous in {fingerprint, legacy_fingerprint}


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
        # Report the fingerprint with the exact implementation and workspace
        # scope the worker uses (``_run_suitability`` -> ``retrain_suitability``),
        # so a submitted job stores the fingerprint that will be re-evaluated
        # at execution time instead of an empty value.
        fingerprint, legacy_fingerprint = suitability_fingerprints(
            dataset, workspace_id=workspace_id
        )
        dataset_fingerprint = fingerprint
        if eligible and _suitability_dataset_unchanged(
            workspace_id,
            fingerprint=fingerprint,
            legacy_fingerprint=legacy_fingerprint,
        ):
            blockers.append(SUITABILITY_FINGERPRINT_UNCHANGED)
            eligible = False
        if not eligible:
            reason = "; ".join(blockers)
        else:
            reason = "Dataset meets the suitability training gate."
    elif model_type == MODEL_TYPE_RANKING:
        readiness = ranking.ranking_readiness(session, workspace_id=workspace_id)
        eligible = bool(readiness["feasible_now"])
        blockers = [] if eligible else [readiness["reason"]]
        required_jobs = int(readiness["minimum_total_job_groups"])
        required_pairs = int(readiness["required_total_pairs"])
        dataset_fingerprint = readiness["dataset"]["fingerprint"]
        snapshot = latest_successful_snapshot(
            default_registry_root(),
            model_name="candidate-ranking",
            workspace_id=workspace_id,
        )
        if eligible and snapshot and snapshot.get("dataset_fingerprint") == dataset_fingerprint:
            blockers.append("The eligible dataset fingerprint has not changed since the last successful ranking run.")
            eligible = False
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
        snapshot = latest_successful_snapshot(
            default_registry_root(),
            model_name=segmentation.SEGMENTATION_MODEL_NAME,
            workspace_id=workspace_id,
        )
        if eligible and snapshot and snapshot.get("dataset_fingerprint") == dataset_fingerprint:
            blockers.append(
                "The eligible dataset fingerprint has not changed since the last successful segmentation run."
            )
            eligible = False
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
        fingerprint_blocker = _suitability_fingerprint_blocker(readiness)
        if fingerprint_blocker is not None:
            _raise_training_conflict(
                readiness,
                reason=(
                    f"{fingerprint_blocker} Submitting again would train on the same "
                    "dataset and would not produce a new model; add or re-review "
                    "labelled pairs before retraining."
                ),
            )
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

    # Suitability training is deterministic on its dataset fingerprint, so a
    # job already training this exact data makes a second job redundant.
    active_job_id = _active_suitability_fingerprint(
        session,
        payload.workspace_id,
        readiness.dataset_fingerprint,
        payload.model_type,
    )
    if active_job_id is not None:
        _raise_training_conflict(
            readiness,
            reason=(
                f"A {payload.model_type} training job for this unchanged dataset is already "
                f"in progress (job {active_job_id}); wait for it to finish before "
                "submitting again."
            ),
        )

    if not readiness.dataset_fingerprint:
        # Defense in depth: a job that passes the readiness gate must always
        # carry a dataset fingerprint, otherwise duplicate-training detection
        # and the worker's unchanged-dataset check are weakened.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "capability": "training",
                "model_type": payload.model_type,
                "can_train_now": False,
                "blockers": [
                    *(readiness.blockers or []),
                    "dataset fingerprint could not be computed",
                ],
                "reason": (
                    "Could not compute a dataset fingerprint for this workspace. "
                    "Training cannot be submitted safely without one."
                ),
            },
        )

    idempotency_key = f"training:{payload.workspace_id}:{payload.model_type}:{uuid.uuid4()}"
    job, _entry = create_training_job_and_outbox(
        session,
        workspace_id=payload.workspace_id,
        requested_by_id=user.id,
        model_type=payload.model_type,
        dataset_fingerprint=readiness.dataset_fingerprint,
        training_config={"model_type": payload.model_type},
        idempotency_key=idempotency_key,
    )
    session.commit()

    # Publish to the training queue transactionally (the outbox entry was
    # inserted with the job in the same committed transaction above).
    # ``publish_outbox_entry`` never raises: a queue-side failure leaves the
    # durable ``pending`` outbox row for the worker sweep to republish, so the
    # caller still receives the accepted job instead of a 500 for a job that
    # already exists and is queued.
    publisher = outbox.get_outbox_publisher()
    published, message_id = outbox.publish_outbox_entry(
        publisher, _entry, reason="submit_training_job"
    )
    if published:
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

    for model_type in TRAINING_MODEL_TYPES:
        readiness = _readiness_for_model_type(
            session, payload.workspace_id, model_type, durable=durable
        )
        if not readiness.can_train_now:
            continue
        if _active_suitability_fingerprint(
            session,
            payload.workspace_id,
            readiness.dataset_fingerprint,
            model_type,
        ) is not None:
            continue
        if not readiness.dataset_fingerprint:
            # Defense in depth: never submit a job without a dataset fingerprint.
            continue
        job, entry = create_training_job_and_outbox(
            session,
            workspace_id=payload.workspace_id,
            requested_by_id=user.id,
            model_type=model_type,
            dataset_fingerprint=readiness.dataset_fingerprint,
            training_config={"model_type": model_type},
            idempotency_key=f"training:{payload.workspace_id}:{model_type}:{uuid.uuid4()}",
        )
        session.commit()
        published, message_id = outbox.publish_outbox_entry(
            publisher, entry, reason=f"submit_all:{model_type}"
        )
        if published:
            mark_outbox_published(session, entry, message_id=message_id)
            session.commit()
        submitted.append(TrainingJobSubmitResponse(job_id=job.id, status=job.status))
    return submitted


@router.post(
    "/jobs/clear-history",
    response_model=TrainingHistoryArchiveResponse,
)
def clear_training_history(
    payload: TrainingHistoryArchiveRequest,
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[Any, Depends(get_current_user)],
) -> TrainingHistoryArchiveResponse:
    """Archive failed and queued attempts without touching training data."""
    require_workspace_membership(session, user, payload.workspace_id)
    result = archive_training_jobs(session, payload.workspace_id)
    session.commit()
    return TrainingHistoryArchiveResponse(**result)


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
        published, message_id = outbox.publish_outbox_entry(
            outbox.get_outbox_publisher(), entry, reason="api_requeue"
        )
        if published:
            mark_outbox_published(session, entry, message_id=message_id)
            session.commit()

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
        archived_at=job.archived_at,
        archived_from_status=job.archived_from_status,
    )


@router.get("/jobs", response_model=TrainingJobListResponse)
def list_training_jobs_history(
    workspace_id: Annotated[uuid.UUID, Query()],
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[Any, Depends(get_current_user)],
    status: Annotated[str | None, Query()] = None,
    model_type: Annotated[str | None, Query()] = None,
    include_archived: Annotated[bool, Query()] = False,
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
        include_archived=include_archived,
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
                archived_at=job.archived_at,
                archived_from_status=job.archived_from_status,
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
    for model in models:
        if not model.can_train_now:
            continue
        active_job_id = _active_suitability_fingerprint(
            session,
            workspace_id,
            model.dataset_fingerprint,
            model.model_type,
        )
        if active_job_id is not None:
            model.can_train_now = False
            model.reason = (
                f"Training job {active_job_id} for this dataset is already queued or running."
            )
            model.blockers.append(model.reason)
    return TrainingReadinessResponse(
        workspace_id=workspace_id,
        durable_training_available=durable,
        models=models,
    )


@router.get("/health", response_model=TrainingHealthResponse)
def get_training_health(
    session: Annotated[Session, Depends(get_api_session)],
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)] = None,
    x_health_token: Annotated[str | None, Header()] = None,
    workspace_id: Annotated[uuid.UUID | None, Query()] = None,
    verify_artifacts: Annotated[bool, Query()] = False,
) -> TrainingHealthResponse:
    """Return protected, non-secret operational health for durable training.

    Authorization: an operator presenting ``X-Health-Token`` equal to
    ``ML_TRAINING_HEALTH_TOKEN`` (for external uptime monitoring, which cannot
    hold a user session), **or** a signed-in user who is an ADMIN of at least
    one workspace. If the operator token is configured, an invalid value is
    rejected. When ``workspace_id`` is given, the caller must also be a member
    of that workspace.

    A worker is never reported healthy merely because it is configured or
    because it *attempted* a poll -- it must have polled successfully within
    ``worker_stale_after_seconds``.

    No credentials, tokens, database URLs, queue payloads or candidate data are
    returned. ``verify_artifacts=true`` additionally checks registered Tigris
    artifacts (reported, never repaired).
    """
    from ml_project.training.health import training_health_report

    operator_token = os.getenv("ML_TRAINING_HEALTH_TOKEN")
    is_operator = bool(operator_token) and x_health_token == operator_token
    user = None
    if not is_operator:
        if x_health_token is not None and operator_token:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid operational health token.",
            )
        if credentials is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired access token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        user = get_current_user(credentials, session)
        is_admin = session.scalar(
            select(WorkspaceMember.id).where(
                WorkspaceMember.user_id == user.id,
                WorkspaceMember.role == "ADMIN",
            )
        )
        if is_admin is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Workspace administrator or operator access is required.",
            )
    if workspace_id is not None and user is not None:
        require_workspace_membership(session, user, workspace_id)

    report = training_health_report(session, verify_artifacts=verify_artifacts)
    return TrainingHealthResponse(**report)
