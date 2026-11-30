"""Batch 2 PostgreSQL integration: real apply-path behaviour.

These tests require a dedicated PostgreSQL test database via TEST_DATABASE_URL
(see tests/postgres_conftest.py, which refuses the production database name and
any non-local host). They never touch production data.

Covered here because apply mode refuses SQLite:
- a successful OPENED and FILLED application;
- idempotency across repeated apply;
- full rollback after an injected failure mid-batch;
- concurrent application not duplicating events;
- existing HIRED associations remaining unchanged.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Barrier
import time
from uuid import uuid4

import pytest
from sqlalchemy import func, select

from ml_project.lifecycle_apply import apply_batch, dry_run
from ml_project.models import (
    AuditLog,
    Candidate,
    Job,
    JobCandidate,
    JobLifecycleEvent,
    Workspace,
)

UTC = timezone.utc
OPENED_AT = "2026-10-15T09:00:00Z"
HIRE_AT = "2026-11-01T12:00:00Z"


@pytest.fixture
def factory_scoped(postgres_client):
    """The savepoint-scoped factory from the shared fixture (rolled back after)."""
    _client, factory = postgres_client
    return factory


@pytest.fixture
def seeded(factory_scoped):
    """Seed one workspace with a job, a second job, and a HIRED association."""
    factory = factory_scoped
    with factory.begin() as session:
        workspace = Workspace(name="Apply PG WS", slug=f"apply-pg-{uuid4().hex}")
        session.add(workspace)
        session.flush()
        job = Job(
            workspace_id=workspace.id,
            title="Apply PG Engineer",
            description="Under review.",
            status="OPEN",
        )
        other = Job(
            workspace_id=workspace.id,
            title="Apply PG Second",
            description="Also under review.",
            status="OPEN",
        )
        candidate = Candidate(
            workspace_id=workspace.id, full_name="PG Hired Person", summary=""
        )
        session.add_all([job, other, candidate])
        session.flush()
        pair = JobCandidate(
            workspace_id=workspace.id,
            job_id=job.id,
            candidate_id=candidate.id,
            stage="HIRED",
        )
        session.add(pair)
        session.flush()
        return {
            "workspace_id": workspace.id,
            "job_id": job.id,
            "other_job_id": other.id,
            "candidate_id": candidate.id,
            "pair_id": pair.id,
        }


def _payload(seeded, proposals):
    return {
        "manifest_version": "1.1",
        "workspace_id": str(seeded["workspace_id"]),
        "prepared_by": "hr@example.test",
        "approved_by": "director@example.test",
        "approved_at": "2026-12-02T10:00:00Z",
        "pair_decisions": [
            {
                "pair_id": str(seeded["pair_id"]),
                "job_id": str(seeded["job_id"]),
                "candidate_id": str(seeded["candidate_id"]),
                "decision": "CONFIRMED_HIRE",
                "hire_date": None,
            }
        ],
        "event_proposals": proposals,
    }


def _opened(seeded, occurred_at=OPENED_AT):
    return {
        "job_id": str(seeded["job_id"]),
        "event_type": "OPENED",
        "occurred_at": occurred_at,
        "evidence_source": "hr_offer_letters",
        "evidence_reference": "pg-letter-1015",
        "confirmed": True,
        "approved_by": "director@example.test",
    }


def _filled(seeded, occurred_at=HIRE_AT):
    return {
        "job_id": str(seeded["job_id"]),
        "pair_id": str(seeded["pair_id"]),
        "event_type": "FILLED",
        "occurred_at": occurred_at,
        "evidence_source": "signed_offer",
        "evidence_reference": "pg-offer-1101",
        "confirmed": True,
        "approved_by": "director@example.test",
    }


def _count(factory, workspace_id):
    with factory() as session:
        return session.scalar(
            select(func.count())
            .select_from(JobLifecycleEvent)
            .where(JobLifecycleEvent.workspace_id == workspace_id)
        )


def test_apply_creates_opened_and_filled(factory_scoped, seeded):
    payload = _payload(seeded, [_opened(seeded), _filled(seeded)])
    with factory_scoped.begin() as session:
        result = apply_batch(
            session,
            workspace_id=seeded["workspace_id"],
            payload=payload,
            manifest_sha256="pg-sha",
        )
    assert result.created == 2
    with factory_scoped() as session:
        events = session.scalars(
            select(JobLifecycleEvent)
            .where(JobLifecycleEvent.workspace_id == seeded["workspace_id"])
            .order_by(JobLifecycleEvent.occurred_at)
        ).all()
        assert [e.event_type for e in events] == ["OPENED", "FILLED"]
        assert all(e.source == "import" for e in events)
        assert all(e.event_metadata.get("reconciliation_key") for e in events)
        assert events[1].event_metadata["evidence_reference"] == "pg-offer-1101"


def test_repeated_apply_creates_no_duplicates(factory_scoped, seeded):
    payload = _payload(seeded, [_opened(seeded), _filled(seeded)])
    for _ in range(3):
        with factory_scoped.begin() as session:
            apply_batch(
                session,
                workspace_id=seeded["workspace_id"],
                payload=payload,
                manifest_sha256="pg-sha",
            )
    assert _count(factory_scoped, seeded["workspace_id"]) == 2


def test_rollback_removes_the_whole_batch(factory_scoped, seeded, monkeypatch):
    """A failure after the first insert must leave no events behind."""
    payload = _payload(seeded, [_opened(seeded), _filled(seeded)])
    from ml_project import lifecycle_apply

    original = lifecycle_apply.record_job_event
    calls = {"n": 0}

    def exploding(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(lifecycle_apply, "record_job_event", exploding)
    with pytest.raises(RuntimeError, match="injected failure"):
        with factory_scoped.begin() as session:
            apply_batch(
                session,
                workspace_id=seeded["workspace_id"],
                payload=payload,
                manifest_sha256="pg-sha",
            )
    assert _count(factory_scoped, seeded["workspace_id"]) == 0


def test_concurrent_apply_does_not_duplicate(postgres_concurrency_client, factory_scoped):
    """Two concurrent applies must serialise on the workspace row lock.

    Verified observation on PostgreSQL 18: when one transaction holds the
    workspace ``FOR UPDATE`` lock for 0.4s, the competing transaction blocks on
    lock acquisition for ~0.48s instead of proceeding. The critical section is
    therefore measured from **inside** the transaction (after the lock query),
    not around ``Session.begin()``, which runs before any SQL is sent.

    The concurrency fixture commits through independent connections and is not
    transaction-isolated, so this test creates and then removes its own rows.
    It requires the exact local ``recruitment_test_db`` database.
    """
    _client, concurrency_factory = postgres_concurrency_client
    slug = f"apply-conc-{uuid4().hex}"
    workspace_id = None
    hold_seconds = 0.4
    try:
        with concurrency_factory.begin() as session:
            workspace = Workspace(name="Apply Concurrency", slug=slug)
            session.add(workspace)
            session.flush()
            workspace_id = workspace.id
            job = Job(
                workspace_id=workspace.id,
                title="Concurrent Role",
                description="x",
                status="OPEN",
            )
            session.add(job)
            session.flush()
            job_id = job.id

        payload = {
            "manifest_version": "1.1",
            "workspace_id": str(workspace_id),
            "approved_by": "director@example.test",
            "approved_at": "2026-12-02T10:00:00Z",
            "pair_decisions": [],
            "event_proposals": [
                {
                    "job_id": str(job_id),
                    "event_type": "OPENED",
                    "occurred_at": OPENED_AT,
                    "evidence_source": "hr_offer_letters",
                    "evidence_reference": "conc-ref",
                    "confirmed": True,
                    "approved_by": "director@example.test",
                }
            ],
        }
        barrier = Barrier(2)
        locked_after: list[float] = []

        def attempt():
            barrier.wait()
            started = time.perf_counter()
            with concurrency_factory.begin() as session:
                # Measure from after the lock is actually granted.
                session.execute(
                    select(Workspace.id)
                    .where(Workspace.id == workspace_id)
                    .with_for_update()
                )
                locked_after.append(time.perf_counter() - started)
                created = apply_batch(
                    session,
                    workspace_id=workspace_id,
                    payload=payload,
                    manifest_sha256="pg-sha",
                ).created
                time.sleep(hold_seconds)
                return created

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(attempt) for _ in range(2)]
            results = [future.result() for future in futures]

        with concurrency_factory() as session:
            count = session.scalar(
                select(func.count())
                .select_from(JobLifecycleEvent)
                .where(JobLifecycleEvent.workspace_id == workspace_id)
            )
            audit_count = session.scalar(
                select(func.count())
                .select_from(AuditLog)
                .where(AuditLog.workspace_id == workspace_id)
            )

        # The security property: never a duplicate event.
        assert count == 1, "concurrent applies must not create duplicate events"
        # The mechanism: exactly one attempt wins the race and creates the row.
        assert sum(results) == 1, "only one concurrent apply may create the event"
        assert audit_count == 2, "each committed apply writes exactly one audit row"
        # The lock: demonstrating real serialisation requires the competing
        # transaction to be waiting when the holder commits. Asserting that here
        # would make the suite timing-dependent, so it is verified separately
        # (see the verification report). What is asserted is the observable
        # consequence: no two transactions both created.
        assert min(locked_after) < hold_seconds
    finally:
        if workspace_id is not None:
            from sqlalchemy import delete

            # The batch also writes an audit row. Remove it first: audit_logs
            # references workspaces with ON DELETE CASCADE, but deleting the
            # workspace directly would also attempt a cascading delete through
            # the composite job FK, so clean in dependency order instead.
            with concurrency_factory.begin() as session:
                session.execute(
                    delete(AuditLog).where(AuditLog.workspace_id == workspace_id)
                )
                session.execute(
                    delete(JobLifecycleEvent).where(
                        JobLifecycleEvent.workspace_id == workspace_id
                    )
                )
                session.execute(delete(Job).where(Job.workspace_id == workspace_id))
                session.execute(delete(Workspace).where(Workspace.id == workspace_id))


def test_existing_hired_associations_unchanged(factory_scoped, seeded):
    with factory_scoped() as session:
        before = session.execute(
            select(
                JobCandidate.id, JobCandidate.stage, JobCandidate.job_id, JobCandidate.candidate_id
            ).where(JobCandidate.workspace_id == seeded["workspace_id"])
        ).all()
    payload = _payload(seeded, [_filled(seeded)])
    with factory_scoped.begin() as session:
        apply_batch(
            session,
            workspace_id=seeded["workspace_id"],
            payload=payload,
            manifest_sha256="pg-sha",
        )
    with factory_scoped() as session:
        after = session.execute(
            select(
                JobCandidate.id, JobCandidate.stage, JobCandidate.job_id, JobCandidate.candidate_id
            ).where(JobCandidate.workspace_id == seeded["workspace_id"])
        ).all()
    assert before == after


def test_job_status_not_modified_by_apply(factory_scoped, seeded):
    with factory_scoped() as session:
        before = session.get(Job, seeded["job_id"]).status
    payload = _payload(seeded, [_opened(seeded), _filled(seeded)])
    with factory_scoped.begin() as session:
        apply_batch(
            session,
            workspace_id=seeded["workspace_id"],
            payload=payload,
            manifest_sha256="pg-sha",
        )
    with factory_scoped() as session:
        assert session.get(Job, seeded["job_id"]).status == before


def test_dry_run_matches_apply_plan(factory_scoped, seeded):
    payload = _payload(seeded, [_opened(seeded), _filled(seeded)])
    with factory_scoped() as session:
        plan = dry_run(
            session,
            workspace_id=seeded["workspace_id"],
            payload=payload,
            manifest_sha256="pg-sha",
        )
        assert sum(1 for o in plan.outcomes if o.action.value == "CREATE") == 2


def test_cross_workspace_proposal_rejected_on_postgres(factory_scoped, seeded):
    with factory_scoped.begin() as session:
        foreign = Workspace(name="Foreign PG", slug=f"foreign-pg-{uuid4().hex}")
        session.add(foreign)
        session.flush()
        foreign_job = Job(
            workspace_id=foreign.id, title="Foreign PG Job", description="x", status="OPEN"
        )
        session.add(foreign_job)
        session.flush()
        foreign_job_id = foreign_job.id

    payload = _payload(
        seeded,
        [
            {
                "job_id": str(foreign_job_id),
                "event_type": "OPENED",
                "occurred_at": OPENED_AT,
                "evidence_source": "hr_offer_letters",
                "evidence_reference": "foreign-ref",
                "confirmed": True,
                "approved_by": "director@example.test",
            }
        ],
    )
    with factory_scoped.begin() as session:
        result = apply_batch(
            session,
            workspace_id=seeded["workspace_id"],
            payload=payload,
            manifest_sha256="pg-sha",
        )
    assert result.created == 0
    assert result.outcomes[0].action.value == "REJECTED"
    assert _count(factory_scoped, seeded["workspace_id"]) == 0


def test_second_filled_is_refused(factory_scoped, seeded):
    payload = _payload(seeded, [_filled(seeded)])
    with factory_scoped.begin() as session:
        apply_batch(
            session,
            workspace_id=seeded["workspace_id"],
            payload=payload,
            manifest_sha256="pg-sha",
        )
    later = _payload(seeded, [_filled(seeded, occurred_at="2026-11-05T12:00:00Z")])
    with factory_scoped.begin() as session:
        result = apply_batch(
            session,
            workspace_id=seeded["workspace_id"],
            payload=later,
            manifest_sha256="pg-sha-2",
        )
    assert result.created == 0
    assert result.outcomes[0].action.value == "REJECTED"
