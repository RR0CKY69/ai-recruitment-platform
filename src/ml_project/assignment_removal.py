"""Job-candidate unassignment (soft removal) shared by every removal path.

Design rules (preserved from the existing application design):
- Removing an assignment never deletes the candidate profile, the association
  row, match results, shortlist entries, or evaluation labels. It only stamps
  ``removed_at``/``removed_by_id`` so the pair stops appearing in active views.
- Removing a candidate from one job never touches their assignments to other
  jobs: the update is scoped to a single association row.
- Removal is idempotent: repeating it on an already-removed association is a
  no-op and never mutates preserved history.
- A HIRED association cannot be removed (recruitment history stays intact).
- Shortlist state follows the existing design: an ``ACTIVE`` shortlist entry
  is marked ``REMOVED`` so the shortlist page matches the active assignment
  view. The row itself is preserved.
- ``record_audit_event`` is performed here when an actor is supplied; the
  caller owns the transaction commit.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ml_project.audit import record_audit_event
from ml_project.models import (
    EvaluationLabel,
    JobCandidate,
    MatchResult,
    Shortlist,
)

#: Reason codes recorded in the audit trail for each removal path.
REASON_MANUAL = "manual_removal"
REASON_REASSIGNMENT = "reassignment"


class HiredAssignmentRemovalBlocked(RuntimeError):
    """Raised when a HIRED association is targeted for removal."""


def preserved_history_counts(session: Session, association_id: UUID) -> dict[str, int]:
    """Count dependent records that removal must preserve, for the audit trail."""
    return {
        "match_results": int(
            session.scalar(
                select(func.count())
                .select_from(MatchResult)
                .where(MatchResult.job_candidate_id == association_id)
            )
            or 0
        ),
        "shortlists": int(
            session.scalar(
                select(func.count())
                .select_from(Shortlist)
                .where(Shortlist.job_candidate_id == association_id)
            )
            or 0
        ),
        "evaluation_labels": int(
            session.scalar(
                select(func.count())
                .select_from(EvaluationLabel)
                .where(EvaluationLabel.job_candidate_id == association_id)
            )
            or 0
        ),
    }


def unassign_job_candidate(
    session: Session,
    association: JobCandidate,
    *,
    actor_id: UUID | None = None,
    reason: str = REASON_MANUAL,
    workspace_id: UUID | None = None,
    performed_at: datetime | None = None,
) -> dict[str, Any]:
    """Soft-remove one job-candidate association.

    Returns ``{"changed": bool, "preserved_history": {...}}``. ``changed`` is
    ``False`` for an idempotent repeat, in which case nothing is written.

    Raises :class:`HiredAssignmentRemovalBlocked` for a HIRED association.
    """
    if association.stage == "HIRED":
        raise HiredAssignmentRemovalBlocked(
            "A hired candidate cannot be removed from the job."
        )
    if association.removed_at is not None:
        return {"changed": False, "preserved_history": {"match_results": 0}}

    preserved = preserved_history_counts(session, association.id)
    removed_at = performed_at or datetime.now(timezone.utc)
    association.removed_at = removed_at
    association.removed_by_id = actor_id
    session.flush()

    shortlist = session.scalar(
        select(Shortlist).where(Shortlist.job_candidate_id == association.id)
    )
    shortlist_status = None
    if shortlist is not None:
        shortlist_status = shortlist.status
        if shortlist.status == "ACTIVE":
            shortlist.status = "REMOVED"
            session.flush()

    if actor_id is not None:
        record_audit_event(
            session,
            workspace_id=workspace_id or association.workspace_id,
            actor_id=actor_id,
            action="job_candidate.removed",
            entity_type="job_candidate",
            entity_id=association.id,
            details={
                "job_id": str(association.job_id),
                "candidate_id": str(association.candidate_id),
                "reason": reason,
                "removed_at": removed_at.isoformat(),
                "previous_stage": association.stage,
                "shortlist_status_before": shortlist_status,
                "preserved_history": preserved,
            },
        )
    return {"changed": True, "preserved_history": preserved}
