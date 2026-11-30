"""Batch 2 coverage: controlled application of historical lifecycle events.

Split of responsibility:
- This module validates manifest rules, idempotency, planning, and rollback
  on in-memory SQLite. It never writes to a real database.
- ``tests/postgres/test_lifecycle_apply.py`` covers the real apply path on a
  dedicated PostgreSQL test database, because apply mode refuses SQLite.

Apply mode must never run against the production database.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from uuid import UUID, uuid4

import pytest
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ml_project.lifecycle_apply import (
    Action,
    ApplyError,
    apply_batch,
    dry_run,
    parse_proposals,
    reconciliation_key_for,
)
from ml_project.models import (
    AuditLog,
    Base,
    Candidate,
    Job,
    JobCandidate,
    JobLifecycleEvent,
    User,
    Workspace,
)

UTC = timezone.utc
OPENED_AT = "2026-10-15T09:00:00Z"
HIRE_AT = "2026-11-01T12:00:00Z"


@pytest.fixture
def engine():
    engine = create_engine(
        "sqlite+pysqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def seeded(engine):
    with Session(engine, expire_on_commit=False) as session:
        user = User(
            email="apply@example.test",
            password_hash="p",
            full_name="Apply Reviewer",
            is_active=True,
        )
        workspace = Workspace(name="Apply WS", slug="apply-ws")
        foreign_workspace = Workspace(name="Foreign WS", slug="foreign-ws")
        session.add_all([user, workspace, foreign_workspace])
        session.flush()
        job = Job(
            workspace_id=workspace.id,
            title="Apply Engineer",
            description="Job under review.",
            status="OPEN",
        )
        second_job = Job(
            workspace_id=workspace.id,
            title="Second Role",
            description="Also under review.",
            status="OPEN",
        )
        foreign_job = Job(
            workspace_id=foreign_workspace.id,
            title="Foreign Role",
            description="Not in scope.",
            status="OPEN",
        )
        candidate = Candidate(workspace_id=workspace.id, full_name="Hired Person", summary="")
        session.add_all([job, second_job, foreign_job, candidate])
        session.flush()
        pair = JobCandidate(
            workspace_id=workspace.id,
            job_id=job.id,
            candidate_id=candidate.id,
            stage="HIRED",
        )
        session.add(pair)
        session.commit()
        yield {
            "engine": engine,
            "workspace": workspace,
            "foreign_workspace": foreign_workspace,
            "job": job,
            "second_job": second_job,
            "foreign_job": foreign_job,
            "candidate": candidate,
            "pair": pair,
        }


def _payload(seeded, proposals=None, pairs=None, **overrides):
    payload = {
        "manifest_version": "1.1",
        "workspace_id": str(seeded["workspace"].id),
        "workspace_slug": "apply-ws",
        "prepared_by": "hr@example.test",
        "approved_by": "director@example.test",
        "approved_at": "2026-12-02T10:00:00Z",
        "pair_decisions": pairs or [],
        "event_proposals": proposals or [],
    }
    payload.update(overrides)
    return payload


def _opened(seeded, *, occurred_at=OPENED_AT, job=None, ref="letter-2026-1015", confirmed=True):
    return {
        "job_id": str((job or seeded["job"]).id),
        "event_type": "OPENED",
        "occurred_at": occurred_at,
        "evidence_source": "hr_offer_letters",
        "evidence_reference": ref,
        "confirmed": confirmed,
        "approved_by": "director@example.test",
    }


def _filled(seeded, *, occurred_at=HIRE_AT, job=None, pair=None, ref="offer-2026-1101"):
    return {
        "job_id": str((job or seeded["job"]).id),
        "pair_id": str((pair or seeded["pair"]).id),
        "event_type": "FILLED",
        "occurred_at": occurred_at,
        "evidence_source": "signed_offer",
        "evidence_reference": ref,
        "confirmed": True,
        "approved_by": "director@example.test",
    }


def _confirmed_pair(seeded):
    return [
        {
            "pair_id": str(seeded["pair"].id),
            "job_id": str(seeded["job"].id),
            "candidate_id": str(seeded["candidate"].id),
            "decision": "CONFIRMED_HIRE",
            "hire_date": None,
        }
    ]


def _count(engine, model):
    with Session(engine) as session:
        return session.scalar(select(func.count()).select_from(model)) or 0


# ---------------------------------------------------------------------------
# Planning and validation
# ---------------------------------------------------------------------------


def test_dry_run_creates_zero_records(seeded):
    before = _count(seeded["engine"], JobLifecycleEvent)
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [_opened(seeded)], _confirmed_pair(seeded)),
            manifest_sha256="abc",
        )
        session.rollback()
    assert [o.action for o in result.outcomes] == [Action.CREATE]
    assert _count(seeded["engine"], JobLifecycleEvent) == before
    assert _count(seeded["engine"], AuditLog) == 0


def test_valid_confirmed_opened_proposal(seeded):
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [_opened(seeded)]),
            manifest_sha256="abc",
        )
    assert result.outcomes[0].action is Action.CREATE
    assert result.blocking_errors == []


def test_valid_confirmed_filled_proposal(seeded):
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [_filled(seeded)], _confirmed_pair(seeded)),
            manifest_sha256="abc",
        )
    assert result.outcomes[0].action is Action.CREATE


def test_missing_approval_metadata_rejected(seeded):
    proposal = _opened(seeded)
    proposal.pop("approved_by")
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [proposal]),
            manifest_sha256="abc",
        )
    assert any("approved_by" in error for error in result.blocking_errors)


def test_unknown_opening_date_rejected(seeded):
    proposal = _opened(seeded, occurred_at=None)
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [proposal]),
            manifest_sha256="abc",
        )
    assert any("occurred_at" in error for error in result.blocking_errors)


def test_unconfirmed_date_rejected(seeded):
    proposal = _opened(seeded, confirmed=False)
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [proposal]),
            manifest_sha256="abc",
        )
    assert any("confirmed" in error for error in result.blocking_errors)


def test_naive_date_rejected(seeded):
    proposal = _opened(seeded, occurred_at="2026-10-15T09:00:00")
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [proposal]),
            manifest_sha256="abc",
        )
    assert any("timezone-aware" in error for error in result.blocking_errors)


def test_missing_evidence_rejected(seeded):
    proposal = _opened(seeded)
    proposal.pop("evidence_reference")
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [proposal]),
            manifest_sha256="abc",
        )
    assert any("evidence_reference" in error for error in result.blocking_errors)


def test_unsupported_event_type_rejected(seeded):
    proposal = _opened(seeded)
    proposal["event_type"] = "CLOSED"
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [proposal]),
            manifest_sha256="abc",
        )
    assert any("only ['FILLED', 'OPENED']" in error for error in result.blocking_errors)


def test_unknown_hire_date_rejected(seeded):
    """A FILLED proposal without a date is refused, not given a fallback date."""
    proposal = _filled(seeded, occurred_at=None)
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [proposal], _confirmed_pair(seeded)),
            manifest_sha256="abc",
        )
    assert any("occurred_at" in error for error in result.blocking_errors)


def test_unresolved_hire_rejected(seeded):
    """A FILLED event requires CONFIRMED_HIRE in pair_decisions."""
    pairs = [
        {
            "pair_id": str(seeded["pair"].id),
            "job_id": str(seeded["job"].id),
            "candidate_id": str(seeded["candidate"].id),
            "decision": "UNRESOLVED",
            "hire_date": None,
        }
    ]
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [_filled(seeded)], pairs),
            manifest_sha256="abc",
        )
    assert result.outcomes[0].action is Action.REJECTED
    assert "CONFIRMED_HIRE" in result.outcomes[0].detail


def test_repudiated_hire_rejected(seeded):
    pairs = [
        {
            "pair_id": str(seeded["pair"].id),
            "job_id": str(seeded["job"].id),
            "candidate_id": str(seeded["candidate"].id),
            "decision": "TEST_QA",
            "hire_date": None,
        }
    ]
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [_filled(seeded)], pairs),
            manifest_sha256="abc",
        )
    assert result.outcomes[0].action is Action.REJECTED


def test_filled_without_pair_rejected(seeded):
    proposal = _filled(seeded)
    proposal.pop("pair_id")
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [proposal], _confirmed_pair(seeded)),
            manifest_sha256="abc",
        )
    assert any("pair_id" in error for error in result.blocking_errors)


def test_cross_workspace_proposal_rejected(seeded):
    proposal = _opened(seeded, job=seeded["foreign_job"])
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [proposal]),
            manifest_sha256="abc",
        )
    assert result.outcomes[0].action is Action.REJECTED
    assert "workspace" in result.outcomes[0].detail


def test_duplicate_proposal_rejected(seeded):
    proposal = _opened(seeded)
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [proposal, dict(proposal)]),
            manifest_sha256="abc",
        )
    assert any("duplicate proposal" in error.lower() for error in result.blocking_errors)


def test_existing_equivalent_event_is_skipped(seeded):
    payload = _payload(seeded, [_opened(seeded)])
    with Session(seeded["engine"]) as session:
        plan = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=payload,
            manifest_sha256="abc",
        )
    assert plan.outcomes[0].action is Action.CREATE

    # Simulate a previous application of the same approved manifest.
    key = reconciliation_key_for(
        workspace_id=seeded["workspace"].id,
        job_id=seeded["job"].id,
        event_type="OPENED",
        occurred_at=datetime.fromisoformat(OPENED_AT.replace("Z", "+00:00")),
        evidence_reference="letter-2026-1015",
    )
    with Session(seeded["engine"]) as session:
        session.add(
            JobLifecycleEvent(
                workspace_id=seeded["workspace"].id,
                job_id=seeded["job"].id,
                event_type="OPENED",
                occurred_at=datetime.fromisoformat(OPENED_AT.replace("Z", "+00:00")),
                created_at=datetime.now(UTC),
                source="import",
                event_metadata={"reconciliation_key": key},
            )
        )
        session.commit()

    with Session(seeded["engine"]) as session:
        again = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=payload,
            manifest_sha256="abc",
        )
    assert again.outcomes[0].action is Action.ALREADY_EXISTS
    assert _count(seeded["engine"], JobLifecycleEvent) == 1


def test_conflicting_event_requires_review(seeded):
    """Same job/type/date but different evidence: a conflict, not a duplicate."""
    with Session(seeded["engine"]) as session:
        session.add(
            JobLifecycleEvent(
                workspace_id=seeded["workspace"].id,
                job_id=seeded["job"].id,
                event_type="OPENED",
                occurred_at=datetime.fromisoformat(OPENED_AT.replace("Z", "+00:00")),
                created_at=datetime.now(UTC),
                source="import",
                event_metadata={"reconciliation_key": "a-different-key"},
            )
        )
        session.commit()
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [_opened(seeded)]),
            manifest_sha256="abc",
        )
    assert result.outcomes[0].action is Action.REJECTED
    assert "human review" in result.outcomes[0].detail


def test_opened_after_existing_history_rejected(seeded):
    with Session(seeded["engine"]) as session:
        session.add(
            JobLifecycleEvent(
                workspace_id=seeded["workspace"].id,
                job_id=seeded["job"].id,
                event_type="CLOSED",
                occurred_at=datetime(2026, 10, 1, tzinfo=UTC),
                created_at=datetime.now(UTC),
                source="live",
                event_metadata={},
            )
        )
        session.commit()
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [_opened(seeded)]),
            manifest_sha256="abc",
        )
    assert result.outcomes[0].action is Action.REJECTED
    assert "postdates" in result.outcomes[0].detail


def test_second_filled_for_job_rejected(seeded):
    payload = _payload(seeded, [_filled(seeded)], _confirmed_pair(seeded))
    with Session(seeded["engine"]) as session:
        session.add(
            JobLifecycleEvent(
                workspace_id=seeded["workspace"].id,
                job_id=seeded["job"].id,
                event_type="FILLED",
                occurred_at=datetime(2026, 10, 20, tzinfo=UTC),
                created_at=datetime.now(UTC),
                source="live",
                event_metadata={},
            )
        )
        session.commit()
    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=payload,
            manifest_sha256="abc",
        )
    assert result.outcomes[0].action is Action.REJECTED
    assert "already has a FILLED" in result.outcomes[0].detail


def test_idempotency_key_is_deterministic(seeded):
    arguments = dict(
        workspace_id=seeded["workspace"].id,
        job_id=seeded["job"].id,
        event_type="OPENED",
        occurred_at=datetime.fromisoformat(OPENED_AT.replace("Z", "+00:00")),
        evidence_reference="letter-2026-1015",
    )
    assert reconciliation_key_for(**arguments) == reconciliation_key_for(**arguments)
    other = dict(arguments, evidence_reference="different-reference")
    assert reconciliation_key_for(**arguments) != reconciliation_key_for(**other)


# ---------------------------------------------------------------------------
# Apply safety
# ---------------------------------------------------------------------------


def test_apply_rejected_on_sqlite(seeded):
    """Apply mode must never write outside PostgreSQL."""
    with Session(seeded["engine"]) as session:
        with pytest.raises(ApplyError, match="PostgreSQL only"):
            apply_batch(
                session,
                workspace_id=seeded["workspace"].id,
                payload=_payload(seeded, [_opened(seeded)]),
                manifest_sha256="abc",
            )
    assert _count(seeded["engine"], JobLifecycleEvent) == 0


def test_apply_rejects_invalid_manifest_before_writing(seeded, monkeypatch):
    """On a real PostgreSQL bind, an invalid manifest is refused before any write.

    SQLite is refused earlier by the dialect guard, so the dialect is simulated
    here to reach the manifest-validation stage. No database is written: apply
    raises before the workspace lock or any insert.
    """
    proposal = _opened(seeded)
    proposal.pop("evidence_source")

    bind = seeded["engine"]
    monkeypatch.setattr(bind.dialect, "name", "postgresql", raising=False)
    with Session(bind) as session:
        with pytest.raises(ApplyError, match="manifest rejected"):
            apply_batch(
                session,
                workspace_id=seeded["workspace"].id,
                payload=_payload(seeded, [proposal]),
                manifest_sha256="abc",
            )
    assert _count(seeded["engine"], JobLifecycleEvent) == 0


def test_batch_one_manifest_version_still_parses(seeded):
    proposals, errors = parse_proposals(
        {"manifest_version": "1.1", "event_proposals": []}, seeded["workspace"].id
    )
    assert proposals == [] and errors == []


def test_batch_one_v10_marker_is_accepted_by_version_check():
    from ml_project.lifecycle_apply import manifest_version_supported

    assert manifest_version_supported("1.0") is True
    assert manifest_version_supported("1.1") is True
    assert manifest_version_supported("2.0") is False


def test_hired_associations_are_never_modified(seeded):
    with Session(seeded["engine"]) as session:
        before = [
            (p.id, p.stage, p.job_id, p.candidate_id)
            for p in session.scalars(select(JobCandidate)).all()
        ]
    with Session(seeded["engine"]) as session:
        dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [_filled(seeded)], _confirmed_pair(seeded)),
            manifest_sha256="abc",
        )
        session.rollback()
    with Session(seeded["engine"]) as session:
        after = [
            (p.id, p.stage, p.job_id, p.candidate_id)
            for p in session.scalars(select(JobCandidate)).all()
        ]
    assert before == after


def test_job_status_is_never_modified(seeded):
    with Session(seeded["engine"]) as session:
        status_before = session.get(Job, seeded["job"].id).status
        dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [_opened(seeded)]),
            manifest_sha256="abc",
        )
        session.rollback()
        status_after = session.get(Job, seeded["job"].id).status
    assert status_before == status_after


def test_plan_is_serialisable(seeded):
    from ml_project.lifecycle_apply import dumps, plan_from_dry_run

    with Session(seeded["engine"]) as session:
        result = dry_run(
            session,
            workspace_id=seeded["workspace"].id,
            payload=_payload(seeded, [_opened(seeded)]),
            manifest_sha256="abc",
        )
    rendered = dumps(plan_from_dry_run(result))
    parsed = json.loads(rendered)
    assert parsed["counts"]["CREATE"] == 1
    assert parsed["manifest_sha256"] == "abc"


def test_sqlite_has_no_postgres_lock(seeded):
    """Guard: the workspace-lock path is PostgreSQL-only, so apply is refused first."""
    with Session(seeded["engine"]) as session:
        with pytest.raises(ApplyError):
            apply_batch(
                session,
                workspace_id=seeded["workspace"].id,
                payload=_payload(seeded, [_opened(seeded)]),
                manifest_sha256="abc",
            )
        assert session.scalar(text("SELECT count(*) FROM job_lifecycle_events")) == 0
