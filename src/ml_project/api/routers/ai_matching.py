"""AI Matching Center endpoints: experimental, workspace-scoped, read-only.

Every endpoint is membership-authorized and scoped to the caller's workspace.
None of them write to the database. Capabilities that are not trained or whose
dependency is missing return an explicit readiness payload or HTTP 503/409
instead of fabricated predictions.
"""

from __future__ import annotations

import logging
import uuid
from typing import Annotated, Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from ml_project.api.dependencies import (
    get_api_session,
    get_current_user,
    require_workspace_membership,
)
from ml_project.api.schemas import (
    CapabilityCatalogResponse,
    LifecycleTimelineResponse,
    RankingResponse,
    SegmentationResponse,
    SemanticCompareRequest,
    SemanticCompareResponse,
    SemanticStatusResponse,
    SuitabilityPredictRequest,
    SuitabilityResponse,
    TimeToHireAnalyticsResponse,
)
from ml_project.capabilities import ranking, semantic, suitability, time_to_hire
from ml_project.capabilities.catalog import build_catalog
from ml_project.capabilities.segmentation import (
    MIN_CANDIDATES,
    predict_registered_segmentation,
    segment_candidates,
)
from ml_project.capabilities.status import CapabilityUnavailable
from ml_project.models import (
    Candidate,
    Job,
    JobCandidate,
    JobCandidateStageEvent,
    JobLifecycleEvent,
    User,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/matching", tags=["ai-matching"])


def _workspace_job(session: Session, workspace_id: uuid.UUID, job_id: uuid.UUID) -> Job:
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
) -> list[Candidate]:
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


@router.get("/capabilities", response_model=CapabilityCatalogResponse)
def get_capabilities(
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[User, Depends(get_current_user)],
    workspace_id: Annotated[uuid.UUID, Query()],
) -> CapabilityCatalogResponse:
    """Readiness and governance status for all five ML capabilities."""
    require_workspace_membership(session, user, workspace_id)
    return CapabilityCatalogResponse(**build_catalog(session, workspace_id))


@router.post("/suitability", response_model=SuitabilityResponse)
def predict_suitability(
    payload: SuitabilityPredictRequest,
    request: Request,
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> SuitabilityResponse:
    """Experimental suitability predictions for one job's assigned candidates."""
    request.state.workspace_id = str(payload.workspace_id)
    require_workspace_membership(session, user, payload.workspace_id)
    job = _workspace_job(session, payload.workspace_id, payload.job_id)
    candidates = _assigned_candidates(session, payload.workspace_id, job.id)
    try:
        result = suitability.predict_job_suitability(session, job, candidates)
    except CapabilityUnavailable as error:
        logger.info("suitability unavailable: %s", error.reason)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"capability": "suitability", "state": "unavailable", "reason": error.reason},
        ) from error
    return SuitabilityResponse(**result)


@router.post("/ranking", response_model=RankingResponse)
def rank_job_candidates(
    payload: SuitabilityPredictRequest,
    request: Request,
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> RankingResponse:
    """Heuristic ordering of experimental scores; not a trained ranker."""
    request.state.workspace_id = str(payload.workspace_id)
    require_workspace_membership(session, user, payload.workspace_id)
    job = _workspace_job(session, payload.workspace_id, payload.job_id)
    candidates = _assigned_candidates(session, payload.workspace_id, job.id)
    trained = None
    try:
        trained = ranking.predict_trained_job_ranking(session, job, candidates)
    except Exception as error:
        logger.exception(
            "ranking.model_run_failed request_id=%s workspace_id=%s job_id=%s",
            getattr(request.state, "request_id", None),
            payload.workspace_id,
            payload.job_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "capability": "ranking",
                "state": "error",
                "reason": "The ranking model run could not be completed.",
            },
        ) from error
    if trained is not None:
        return RankingResponse(
            capability="ranking",
            state="experimental",
            model_kind="trained",
            basis="Registered workspace-trained ranking model",
            model_version_id=trained.get("model_version_id"),
            model_version=trained.get("model_version"),
            dataset_fingerprint=trained.get("dataset_fingerprint"),
            artifact_sha256=trained.get("artifact_sha256"),
            readiness=ranking.ranking_readiness(session, workspace_id=payload.workspace_id),
            limitations=[
                "Trained ranking is experimental and requires human review.",
                "Ranking scores do not change pipeline stage or hiring decisions.",
            ],
            entries=trained["entries"],
        )
    try:
        scored = suitability.predict_job_suitability(session, job, candidates)
    except CapabilityUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"capability": "ranking", "state": "unavailable", "reason": error.reason},
        ) from error
    readiness = ranking.ranking_readiness(session, workspace_id=payload.workspace_id)
    return RankingResponse(
        capability="ranking",
        state="experimental",
        model_kind="heuristic",
        basis="expected relevance from the experimental suitability model",
        readiness=readiness,
        limitations=[
            "Heuristic ordering of experimental suitability scores — not a trained ranker.",
            "Suitability probabilities are uncalibrated and require human review.",
            "Ordering never changes pipeline stage, shortlist state, or hiring decisions.",
        ],
        entries=ranking.rank_by_expected_relevance(scored["predictions"]),
    )


@router.get("/ranking/readiness", response_model=dict[str, Any])
def get_ranking_readiness(
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[User, Depends(get_current_user)],
    workspace_id: Annotated[uuid.UUID, Query()],
) -> dict[str, Any]:
    require_workspace_membership(session, user, workspace_id)
    return ranking.ranking_readiness(session, workspace_id=workspace_id)


@router.get("/segmentation", response_model=SegmentationResponse)
def get_segmentation(
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[User, Depends(get_current_user)],
    workspace_id: Annotated[uuid.UUID, Query()],
    n_clusters: Annotated[int | None, Query(ge=2, le=6)] = None,
) -> SegmentationResponse:
    """Cluster this workspace's candidates by non-sensitive profile structure."""
    require_workspace_membership(session, user, workspace_id)
    candidates = session.scalars(
        select(Candidate)
        .options(selectinload(Candidate.skills))
        .where(Candidate.workspace_id == workspace_id)
    ).all()
    registered = predict_registered_segmentation(
        list(candidates),
        workspace_id=workspace_id,
    )
    if registered is not None:
        return SegmentationResponse(**registered)
    try:
        result = segment_candidates(list(candidates), n_clusters=n_clusters)
    except CapabilityUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "capability": "segmentation",
                "state": "blocked_insufficient_data",
                "reason": error.reason,
                "min_candidates": MIN_CANDIDATES,
            },
        ) from error
    return SegmentationResponse(**result)


@router.get("/semantic/status", response_model=SemanticStatusResponse)
def get_semantic_status(
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[User, Depends(get_current_user)],
    workspace_id: Annotated[uuid.UUID, Query()],
    refresh: Annotated[bool, Query()] = False,
) -> dict[str, Any]:
    require_workspace_membership(session, user, workspace_id)
    if refresh:
        semantic.invalidate_model_provisioning_cache()
    return semantic.status()


@router.get("/time-to-hire/analytics", response_model=TimeToHireAnalyticsResponse)
def get_time_to_hire_analytics(
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[User, Depends(get_current_user)],
    workspace_id: Annotated[uuid.UUID, Query()],
) -> TimeToHireAnalyticsResponse:
    require_workspace_membership(session, user, workspace_id)
    return TimeToHireAnalyticsResponse(
        **time_to_hire.analytics(session, workspace_id=workspace_id)
    )


@router.get("/time-to-hire/timeline", response_model=LifecycleTimelineResponse)
def get_lifecycle_timeline(
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[User, Depends(get_current_user)],
    workspace_id: Annotated[uuid.UUID, Query()],
    job_id: Annotated[uuid.UUID, Query()],
) -> LifecycleTimelineResponse:
    require_workspace_membership(session, user, workspace_id)
    _workspace_job(session, workspace_id, job_id)
    job_events = session.scalars(
        select(JobLifecycleEvent)
        .where(
            JobLifecycleEvent.workspace_id == workspace_id,
            JobLifecycleEvent.job_id == job_id,
        )
        .order_by(JobLifecycleEvent.occurred_at, JobLifecycleEvent.created_at, JobLifecycleEvent.id)
    ).all()
    stage_events = session.scalars(
        select(JobCandidateStageEvent)
        .where(
            JobCandidateStageEvent.workspace_id == workspace_id,
            JobCandidateStageEvent.job_id == job_id,
        )
        .order_by(
            JobCandidateStageEvent.occurred_at,
            JobCandidateStageEvent.created_at,
            JobCandidateStageEvent.id,
        )
    ).all()
    events = [
        {
            "kind": "job",
            "event_type": event.event_type,
            "occurred_at": event.occurred_at,
            "actor_id": event.actor_id,
        }
        for event in job_events
    ] + [
        {
            "kind": "stage",
            "event_type": "STAGE_TRANSITION",
            "from_stage": event.from_stage,
            "to_stage": event.to_stage,
            "candidate_id": event.candidate_id,
            "occurred_at": event.occurred_at,
            "actor_id": event.actor_id,
        }
        for event in stage_events
    ]
    events.sort(key=lambda event: (event["occurred_at"], event["kind"]))
    return LifecycleTimelineResponse(
        job_id=job_id,
        workspace_id=workspace_id,
        events=events,
        available=bool(events),
        message=None if events else "Lifecycle history unavailable for this job.",
    )


@router.post("/semantic/compare", response_model=SemanticCompareResponse)
def compare_semantic_matching(
    payload: SemanticCompareRequest,
    session: Annotated[Session, Depends(get_api_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> SemanticCompareResponse:
    """Compare experimental semantic matching with the unchanged TF-IDF baseline."""
    require_workspace_membership(session, user, payload.workspace_id)
    job = _workspace_job(session, payload.workspace_id, payload.job_id)
    readiness = semantic.status()
    if not readiness["dependency_available"]:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "capability": "semantic_matching",
                "state": "unavailable_dependency",
                "reason": readiness["weights_error"],
                "install_hint": readiness["install_hint"],
            },
        )
    if not readiness["model_weights_available"]:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "capability": "semantic_matching",
                "state": "unavailable_model",
                "reason": readiness["weights_error"],
                "provisioning": semantic.PROVISIONING_SCRIPT,
            },
        )
    candidates = _assigned_candidates(session, payload.workspace_id, job.id)
    if len(candidates) > semantic.MAX_COMPARISON_CANDIDATES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={
                "capability": "semantic_matching",
                "reason": (
                    f"semantic comparison is limited to "
                    f"{semantic.MAX_COMPARISON_CANDIDATES} assigned candidates"
                ),
            },
        )
    frame = pd.DataFrame(
        [
            {
                "candidate_id": str(candidate.id),
                "name": candidate.full_name,
                "current_title": candidate.current_title or "",
                "summary": candidate.summary or "",
                "skills": "; ".join(skill.name for skill in candidate.skills),
            }
            for candidate in candidates
        ]
    )
    job_text = " ".join(
        [job.title, job.description, *(requirement.description for requirement in job.requirements)]
    ).strip()
    try:
        result = semantic.compare_with_tfidf(job_text, frame)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)) from error
    result["semantic_ranking"] = [
        uuid.UUID(candidate_id)
        for candidate_id in result.get("semantic_ranking", [])[: payload.top_k]
    ]
    result["tfidf_ranking"] = sorted(
        result.get("pairs", []),
        key=lambda item: (-float(item["tfidf_similarity"]), str(item["candidate_id"])),
    )[: payload.top_k]
    result["pairs"] = result.get("pairs", [])[: semantic.MAX_COMPARISON_CANDIDATES]
    return SemanticCompareResponse(**result)
