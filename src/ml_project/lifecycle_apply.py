"""Controlled application of verified historical lifecycle events (Batch 2).

Batch 1 is read-only. This module adds the only write path in the roadmap: it
creates historical OPENED/FILLED rows in ``job_lifecycle_events`` from a
human-approved external manifest.

Design rules:
- Batch 1 behaviour is untouched. This module imports Batch 1 decisions but
  never modifies ``lifecycle_reconciliation.py`` semantics.
- Only OPENED and FILLED may be applied. Other event types are out of scope.
- A date is usable only when it is timezone-aware, human-confirmed, and backed
  by a named evidence source. No source-code date is ever inferred.
- Apply targets PostgreSQL only. SQLite apply is rejected before any write.
- One atomic transaction per batch, taken under a workspace row lock, so a
  concurrent apply cannot interleave with this one.
- Idempotency identity is (workspace_id, job_id, event_type, occurred_at,
  source, reconciliation_key). Existing events are never modified.
- Human authorization is asserted provenance, not authenticated identity; the
  SHA-256 only proves file integrity.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ml_project.audit import record_audit_event
from ml_project.job_lifecycle import record_job_event
from ml_project.lifecycle_reconciliation import (
    MANIFEST_VERSION,
    PairClassification,
    _parse_datetime,
    _parse_uuid,
)
from ml_project.models import Job, JobCandidate, JobLifecycleEvent, Workspace

APPLICABLE_EVENT_TYPES = frozenset({"OPENED", "FILLED"})
AUDIT_ACTION = "lifecycle.reconciliation.applied"
EVIDENCE_SOURCE = "import"


class ApplyError(Exception):
    """Raised when an apply attempt must be refused."""


class Action(str, Enum):
    """Result recorded for one proposal."""

    CREATE = "CREATE"            # dry-run: would be created
    CREATED = "CREATED"          # apply: created in this transaction
    ALREADY_EXISTS = "ALREADY_EXISTS"
    REJECTED = "REJECTED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class Proposal:
    """One requested historical event.

    ``reconciliation_key`` is the stable evidence identity used for
    idempotency. It is deterministic: the same manifest always yields the same
    key, so re-applying the same approved file cannot create a second row.
    """

    job_id: UUID
    event_type: str
    occurred_at: datetime
    evidence_source: str
    evidence_reference: str
    confirmed_by: str
    reconciliation_key: str


@dataclass
class ProposalOutcome:
    proposal: Proposal | None
    job_id: UUID | None
    event_type: str | None
    action: Action
    detail: str
    event_id: UUID | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "job_id": str(self.job_id) if self.job_id else None,
            "event_type": self.event_type,
            "occurred_at": self.proposal.occurred_at.isoformat() if self.proposal else None,
            "evidence_source": self.proposal.evidence_source if self.proposal else None,
            "evidence_reference": self.proposal.evidence_reference if self.proposal else None,
            "reconciliation_key": self.proposal.reconciliation_key if self.proposal else None,
            "action": self.action.value,
            "detail": self.detail,
            "event_id": str(self.event_id) if self.event_id else None,
        }


@dataclass
class ApplyResult:
    workspace_id: UUID
    manifest_sha256: str
    outcomes: list[ProposalOutcome] = field(default_factory=list)
    blocking_errors: list[str] = field(default_factory=list)

    @property
    def created(self) -> int:
        return sum(1 for o in self.outcomes if o.action in (Action.CREATED, Action.CREATE))

    def as_dict(self) -> dict[str, Any]:
        return {
            "workspace_id": str(self.workspace_id),
            "manifest_sha256": self.manifest_sha256,
            "counts": {
                action.value: sum(1 for o in self.outcomes if o.action is action)
                for action in Action
            },
            "blocking_errors": list(self.blocking_errors),
            "outcomes": [o.as_dict() for o in self.outcomes],
        }


# ---------------------------------------------------------------------------
# Manifest v1.1 extensions
# ---------------------------------------------------------------------------


def manifest_version_supported(version: Any) -> bool:
    """1.0 (Batch 1, read-only) and 1.1 (event proposals) are both accepted."""
    return version in (MANIFEST_VERSION, "1.1")


def reconciliation_key_for(
    *, workspace_id: UUID, job_id: UUID, event_type: str, occurred_at: datetime, evidence_reference: str
) -> str:
    """Deterministic idempotency identity for one historical event claim."""
    payload = "|".join(
        [
            str(workspace_id),
            str(job_id),
            event_type,
            occurred_at.astimezone(timezone.utc).isoformat(),
            EVIDENCE_SOURCE,
            evidence_reference,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _require_provenance(entry: dict[str, Any], label: str, errors: list[str]) -> str | None:
    approved_by = entry.get("approved_by")
    if not isinstance(approved_by, str) or not approved_by.strip():
        errors.append(f"{label}: approved_by is required (human approval metadata)")
        return None
    return approved_by.strip()


def parse_proposals(payload: dict[str, Any], workspace_id: UUID) -> tuple[list[Proposal], list[str]]:
    """Parse ``event_proposals`` structurally. No database access."""
    errors: list[str] = []
    raw = payload.get("event_proposals", [])
    if not isinstance(raw, list):
        return [], ["event_proposals: expected an array"]

    proposals: list[Proposal] = []
    seen: set[str] = set()
    for index, entry in enumerate(raw):
        label = f"event_proposals[{index}]"
        if not isinstance(entry, dict):
            errors.append(f"{label}: expected an object")
            continue

        job_id = _parse_uuid(entry.get("job_id"), f"{label}.job_id", errors)
        event_type = entry.get("event_type")
        if event_type not in APPLICABLE_EVENT_TYPES:
            errors.append(
                f"{label}.event_type: only {sorted(APPLICABLE_EVENT_TYPES)} may be applied, got {event_type!r}"
            )
            continue
        occurred_at = _parse_datetime(entry.get("occurred_at"), f"{label}.occurred_at", errors)
        evidence_source = entry.get("evidence_source")
        evidence_reference = entry.get("evidence_reference")
        confirmed = bool(entry.get("confirmed", False))
        approved_by = _require_provenance(entry, label, errors)

        if not isinstance(evidence_source, str) or not evidence_source.strip():
            errors.append(f"{label}.evidence_source: a named evidence source is required")
            evidence_source = None
        if not isinstance(evidence_reference, str) or not evidence_reference.strip():
            errors.append(f"{label}.evidence_reference: a specific reference is required")
            evidence_reference = None
        if occurred_at is None:
            errors.append(f"{label}.occurred_at: a confirmed historical date is required")
        if not confirmed:
            errors.append(f"{label}.confirmed: explicit human confirmation is required")
        if job_id is None or occurred_at is None or evidence_source is None or evidence_reference is None:
            continue
        if entry.get("event_type") == "FILLED" and entry.get("pair_id") is None:
            errors.append(f"{label}.pair_id: a FILLED event must name the hire association it evidences")
            continue

        key = reconciliation_key_for(
            workspace_id=workspace_id,
            job_id=job_id,
            event_type=event_type,
            occurred_at=occurred_at,
            evidence_reference=evidence_reference,
        )
        if key in seen:
            errors.append(f"{label}: duplicate proposal (same job, type, date, and evidence)")
            continue
        seen.add(key)
        proposals.append(
            Proposal(
                job_id=job_id,
                event_type=event_type,
                occurred_at=occurred_at,
                evidence_source=evidence_source.strip(),
                evidence_reference=evidence_reference.strip(),
                confirmed_by=approved_by or "",
                reconciliation_key=key,
            )
        )
    return proposals, sorted(errors)


# ---------------------------------------------------------------------------
# Database-relative validation (runs read-only in dry-run and again inside the
# apply transaction)
# ---------------------------------------------------------------------------


def _existing_event(
    session: Session, workspace_id: UUID, proposal: Proposal
) -> JobLifecycleEvent | None:
    """Find an event with this idempotency identity, if any.

    Filtering on the JSON key happens in Python: SQLite stores JSON booleans as
    integers, so a SQL ``json_extract`` comparison against 'true' silently
    misses. The (workspace, job, type, source) set is tiny, so this is exact
    and dialect-independent. PostgreSQL is also protected by the READ COMMITTED
    re-check inside the locked apply transaction.
    """
    candidates = session.scalars(
        select(JobLifecycleEvent).where(
            JobLifecycleEvent.workspace_id == workspace_id,
            JobLifecycleEvent.job_id == proposal.job_id,
            JobLifecycleEvent.event_type == proposal.event_type,
            JobLifecycleEvent.source == EVIDENCE_SOURCE,
        )
    ).all()
    for event in candidates:
        metadata = event.event_metadata or {}
        if (
            metadata.get("reconciliation_key") == proposal.reconciliation_key
            and _as_utc(event.occurred_at) == _as_utc(proposal.occurred_at)
        ):
            return event
    return None


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _same_shape_existing(
    session: Session, workspace_id: UUID, proposal: Proposal
) -> JobLifecycleEvent | None:
    """Find any event with the same (job, type, source, occurred_at).

    That is the natural key ``record_job_event`` uses. A hit here without a
    matching reconciliation_key is a chronological conflict needing review.
    """
    return session.scalar(
        select(JobLifecycleEvent).where(
            JobLifecycleEvent.workspace_id == workspace_id,
            JobLifecycleEvent.job_id == proposal.job_id,
            JobLifecycleEvent.event_type == proposal.event_type,
            JobLifecycleEvent.source == EVIDENCE_SOURCE,
            JobLifecycleEvent.occurred_at == proposal.occurred_at,
        )
    )


def validate_proposals(
    session: Session,
    *,
    workspace_id: UUID,
    proposals: list[Proposal],
    payload: dict[str, Any],
    forbid_apply_conflicts: bool = True,
) -> list[ProposalOutcome]:
    """Evaluate each proposal against workspace state. Performs no writes."""
    outcomes: list[ProposalOutcome] = []

    jobs = {
        job.id: job
        for job in session.scalars(select(Job).where(Job.workspace_id == workspace_id)).all()
    }
    pairs = {
        pair.id: pair
        for pair in session.scalars(
            select(JobCandidate).where(JobCandidate.workspace_id == workspace_id)
        ).all()
    }
    decisions_by_pair = _manifest_pair_decisions(payload)

    for proposal in proposals:
        job = jobs.get(proposal.job_id)
        if job is None:
            outcomes.append(
                ProposalOutcome(
                    proposal, proposal.job_id, proposal.event_type, Action.REJECTED,
                    "job does not belong to this workspace",
                )
            )
            continue

        if proposal.event_type == "OPENED":
            rejection = _check_opened(session, workspace_id, proposal)
        else:
            rejection = _check_filled(
                session, payload, decisions_by_pair, pairs, workspace_id, proposal
            )

        if rejection is not None:
            outcomes.append(
                ProposalOutcome(proposal, proposal.job_id, proposal.event_type, Action.REJECTED, rejection)
            )
            continue

        exact = _existing_event(session, workspace_id, proposal)
        if exact is not None:
            outcomes.append(
                ProposalOutcome(
                    proposal, proposal.job_id, proposal.event_type, Action.ALREADY_EXISTS,
                    "an event with this idempotency identity already exists",
                    event_id=exact.id,
                )
            )
            continue

        same_shape = _same_shape_existing(session, workspace_id, proposal)
        if same_shape is not None:
            outcomes.append(
                ProposalOutcome(
                    proposal, proposal.job_id, proposal.event_type, Action.REJECTED,
                    "an event already exists for this job/type/date with different evidence; "
                    "human review required",
                    event_id=same_shape.id,
                )
            )
            continue

        if forbid_apply_conflicts:
            conflict = _chronology_conflict(session, workspace_id, proposal)
            if conflict is not None:
                outcomes.append(
                    ProposalOutcome(
                        proposal, proposal.job_id, proposal.event_type, Action.REJECTED, conflict
                    )
                )
                continue

        outcomes.append(
            ProposalOutcome(
                proposal, proposal.job_id, proposal.event_type, Action.CREATE,
                "eligible to create",
            )
        )
    return outcomes


def _check_opened(session: Session, workspace_id: UUID, proposal: Proposal) -> str | None:
    latest_at = session.scalar(
        select(func.max(JobLifecycleEvent.occurred_at)).where(
            JobLifecycleEvent.workspace_id == workspace_id,
            JobLifecycleEvent.job_id == proposal.job_id,
        )
    )
    if latest_at is not None and _as_utc(proposal.occurred_at) > _as_utc(latest_at):
        return (
            "proposed OPENED postdates existing lifecycle events; a job cannot be opened "
            "after its recorded history began"
        )
    return None


def _manifest_pair_decisions(payload: dict[str, Any]) -> dict[UUID, str]:
    decisions: dict[UUID, str] = {}
    raw = payload.get("pair_decisions", payload.get("pairs", []))
    if not isinstance(raw, list):
        return decisions
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        try:
            pair_id = UUID(str(entry.get("pair_id")))
        except (TypeError, ValueError):
            continue
        decision = entry.get("decision", entry.get("classification"))
        decisions[pair_id] = str(decision)
    return decisions


def _check_filled(
    session: Session,
    payload: dict[str, Any],
    decisions_by_pair: dict[UUID, str],
    pairs: dict[UUID, JobCandidate],
    workspace_id: UUID,
    proposal: Proposal,
) -> str | None:
    raw_filled = [
        entry
        for entry in payload.get("event_proposals", [])
        if isinstance(entry, dict)
        and entry.get("event_type") == "FILLED"
        and str(entry.get("job_id")) == str(proposal.job_id)
    ]
    if len(raw_filled) > 1:
        return "more than one FILLED proposal for the same job; a job can be filled once"
    pair_id = raw_filled[0].get("pair_id") if raw_filled else None
    try:
        pair_uuid = UUID(str(pair_id))
    except (TypeError, ValueError):
        return "FILLED proposal does not name a valid hire association"

    pair = pairs.get(pair_uuid)
    if pair is None:
        return "hire association does not belong to this workspace"
    if pair.job_id != proposal.job_id:
        return "hire association belongs to a different job"
    if pair.stage != "HIRED":
        return "hire association is not in the HIRED stage"
    if decisions_by_pair.get(pair_uuid) != PairClassification.CONFIRMED_HIRE.value:
        return "hire association is not human-confirmed as CONFIRMED_HIRE in this manifest"

    if _count_filled(session, workspace_id, pair.job_id):
        return "job already has a FILLED event"
    return None


def _count_filled(session: Session, workspace_id: UUID, job_id: UUID) -> int:
    return int(
        session.scalar(
            select(JobLifecycleEvent.id)
            .where(
                JobLifecycleEvent.workspace_id == workspace_id,
                JobLifecycleEvent.job_id == job_id,
                JobLifecycleEvent.event_type == "FILLED",
            )
            .limit(1)
        )
        is not None
    )


def _chronology_conflict(session: Session, workspace_id: UUID, proposal: Proposal) -> str | None:
    """Refuse proposals that would contradict existing lifecycle ordering."""
    events = list(
        session.scalars(
            select(JobLifecycleEvent)
            .where(
                JobLifecycleEvent.workspace_id == workspace_id,
                JobLifecycleEvent.job_id == proposal.job_id,
            )
            .order_by(
                JobLifecycleEvent.occurred_at,
                JobLifecycleEvent.created_at,
                JobLifecycleEvent.id,
            )
        ).all()
    )
    closed_at = [e.occurred_at for e in events if e.event_type == "CLOSED"]
    if proposal.event_type == "FILLED" and closed_at:
        if proposal.occurred_at > max(closed_at):
            return "proposed FILLED postdates the latest CLOSED event for this job"
    return None


# ---------------------------------------------------------------------------
# Dry run and apply
# ---------------------------------------------------------------------------


def dry_run(
    session: Session,
    *,
    workspace_id: UUID,
    payload: dict[str, Any],
    manifest_sha256: str,
) -> ApplyResult:
    """Plan the batch. Performs reads only."""
    proposals, errors = parse_proposals(payload, workspace_id)
    result = ApplyResult(workspace_id=workspace_id, manifest_sha256=manifest_sha256)
    result.blocking_errors = list(errors)
    if errors:
        return result
    result.outcomes = validate_proposals(
        session, workspace_id=workspace_id, proposals=proposals, payload=payload
    )
    return result


def apply_batch(
    session: Session,
    *,
    workspace_id: UUID,
    payload: dict[str, Any],
    manifest_sha256: str,
) -> ApplyResult:
    """Apply the batch inside the caller's transaction.

    The caller owns commit/rollback. Ordering is:
    1. refuse non-PostgreSQL dialects before any write;
    2. lock the workspace row so concurrent applies serialise;
    3. re-validate inside the transaction;
    4. create only CREATE actions, then write one audit row.
    """
    if session.bind is not None and session.bind.dialect.name != "postgresql":
        raise ApplyError(
            "apply mode is supported on PostgreSQL only; refusing to write on "
            f"{session.bind.dialect.name}"
        )

    proposals, errors = parse_proposals(payload, workspace_id)
    result = ApplyResult(workspace_id=workspace_id, manifest_sha256=manifest_sha256)
    result.blocking_errors = list(errors)
    if errors:
        raise ApplyError("manifest rejected: " + "; ".join(errors))

    from sqlalchemy import select as _select

    locked = session.scalar(
        _select(Workspace).where(Workspace.id == workspace_id).with_for_update()
    )
    if locked is None:
        raise ApplyError(f"workspace {workspace_id} does not exist")

    # Re-evaluate inside the transaction: the plan from dry-run is not trusted.
    outcomes = validate_proposals(
        session, workspace_id=workspace_id, proposals=proposals, payload=payload
    )

    for outcome in outcomes:
        if outcome.action is not Action.CREATE:
            continue
        proposal = outcome.proposal
        assert proposal is not None
        event = record_job_event(
            session,
            workspace_id=workspace_id,
            job_id=proposal.job_id,
            event_type=proposal.event_type,
            actor_id=None,
            source=EVIDENCE_SOURCE,
            occurred_at=proposal.occurred_at,
            metadata={
                "reconciliation_key": proposal.reconciliation_key,
                "reconciliation_manifest_sha256": manifest_sha256,
                "evidence_source": proposal.evidence_source,
                "evidence_reference": proposal.evidence_reference,
                "confirmed_by": proposal.confirmed_by,
                "applied_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        session.flush()
        outcome.action = Action.CREATED
        outcome.event_id = event.id
        outcome.detail = "created"

    record_audit_event(
        session,
        workspace_id=workspace_id,
        actor_id=None,
        action=AUDIT_ACTION,
        entity_type="job_lifecycle_events",
        entity_id=None,
        details={
            "manifest_sha256": manifest_sha256,
            "approved_by": payload.get("approved_by"),
            "approved_at": payload.get("approved_at"),
            "created": sum(1 for o in outcomes if o.action is Action.CREATED),
            "already_exists": sum(1 for o in outcomes if o.action is Action.ALREADY_EXISTS),
            "rejected": sum(1 for o in outcomes if o.action is Action.REJECTED),
            "events": [
                {
                    "job_id": str(o.job_id),
                    "event_type": o.event_type,
                    "reconciliation_key": o.proposal.reconciliation_key if o.proposal else None,
                    "result": o.action.value,
                }
                for o in outcomes
            ],
        },
    )
    result.outcomes = outcomes
    return result


def plan_from_dry_run(result: ApplyResult) -> dict[str, Any]:
    """Serialise a dry-run plan so an operator can review before --apply."""
    return {
        "workspace_id": str(result.workspace_id),
        "manifest_sha256": result.manifest_sha256,
        "counts": {
            action.value: sum(1 for o in result.outcomes if o.action is action)
            for action in Action
        },
        "blocking_errors": list(result.blocking_errors),
        "outcomes": [o.as_dict() for o in result.outcomes],
    }


def dumps(plan: dict[str, Any]) -> str:
    return json.dumps(plan, indent=2, sort_keys=False)


def new_uuid() -> uuid.UUID:
    return uuid.uuid4()
