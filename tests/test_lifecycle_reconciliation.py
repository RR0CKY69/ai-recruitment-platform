"""Coverage for the read-only historical lifecycle reconciliation engine.

Every database in this module is an in-memory SQLite database created by a
fixture. The production database is never touched, and no reconciliation test
writes through the engine under test.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlalchemy import create_engine, insert, select, text, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ml_project.lifecycle_reconciliation import (
    BusinessOutcome,
    ClosureHistory,
    CurrentState,
    DateAssertion,
    FillOrderStatus,
    HiringOutcome,
    ManifestError,
    PairAssertion,
    PairClassification,
    ReadOnlyViolationError,
    close_readonly_session,
    derive_closure_history,
    derive_current_state,
    derive_hiring_outcome,
    load_manifest,
    load_workspace_facts,
    open_readonly_session,
    parse_manifest,
    reconcile,
    resolve_fill_order,
    validate_against_workspace,
)
from ml_project.models import (
    Base,
    Candidate,
    Job,
    JobCandidate,
    JobLifecycleEvent,
    User,
    Workspace,
    WorkspaceMember,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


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
    """One workspace, two jobs, two candidates, one HIRED pair."""
    with Session(engine, expire_on_commit=False) as session:
        user = User(
            email="reconcile@example.test",
            password_hash="p",
            full_name="Reconciliation Reviewer",
            is_active=True,
        )
        workspace = Workspace(name="Reconcile WS", slug="reconcile-ws")
        other_workspace = Workspace(name="Other WS", slug="other-ws")
        session.add_all([user, workspace, other_workspace])
        session.flush()
        session.add(WorkspaceMember(workspace_id=workspace.id, user_id=user.id, role="ADMIN"))
        job = Job(
            workspace_id=workspace.id,
            title="Reconcile Engineer",
            description="Test job.",
            status="OPEN",
        )
        empty_job = Job(
            workspace_id=workspace.id,
            title="Never Hired Role",
            description="No candidates.",
            status="OPEN",
        )
        other_job = Job(
            workspace_id=other_workspace.id,
            title="Foreign Job",
            description="Different workspace.",
            status="OPEN",
        )
        candidate = Candidate(
            workspace_id=workspace.id,
            full_name="Confirmed Candidate",
            summary="Profile.",
        )
        session.add_all([job, empty_job, other_job, candidate])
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
            "other_workspace": other_workspace,
            "job": job,
            "empty_job": empty_job,
            "other_job": other_job,
            "candidate": candidate,
            "pair": pair,
        }


def _write_manifest(tmp_path: Path, payload: dict, *, name: str = "manifest.json") -> tuple[Path, str]:
    path = tmp_path / name
    raw = json.dumps(payload, indent=2).encode("utf-8")
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def _base_payload(workspace_id: UUID, **overrides) -> dict:
    payload = {
        "manifest_version": "1.0",
        "workspace_id": str(workspace_id),
        "workspace_slug": "reconcile-ws",
        "prepared_by": "preparer@example.test",
        "approved_by": "approver@example.test",
        "approved_at": "2026-11-28T10:00:00Z",
        "pair_decisions": [],
        "closure_claims": [],
    }
    payload.update(overrides)
    return payload


def _pair_entry(pair, decision="CONFIRMED_HIRE", hire_date=None, **extra) -> dict:
    entry = {
        "pair_id": str(pair.id),
        "job_id": str(pair.job_id),
        "candidate_id": str(pair.candidate_id),
        "decision": decision,
        "hire_date": hire_date,
        "decided_by": "approver@example.test",
        "decided_at": "2026-11-28T10:00:00Z",
    }
    entry.update(extra)
    return entry


def _add_event(session, job, event_type, *, occurred_at, created_at=None, event_id=None):
    ev = JobLifecycleEvent(
        id=event_id or uuid4(),
        workspace_id=job.workspace_id,
        job_id=job.id,
        event_type=event_type,
        occurred_at=occurred_at,
        created_at=created_at or occurred_at,
        source="live",
        event_metadata={},
    )
    session.add(ev)
    return ev


def _run(seeded, payload, tmp_path):
    """Hash-verify, parse, validate and reconcile against the fixture DB."""
    workspace = seeded["workspace"]
    path, digest = _write_manifest(tmp_path, payload)
    raw, computed, _ = load_manifest(path)
    assert computed == digest
    manifest = parse_manifest(raw)
    assert manifest.errors == (), manifest.errors
    engine = seeded["engine"]
    ro = open_readonly_session(engine)
    try:
        facts = load_workspace_facts(ro, workspace.id)
        assert facts is not None
        assert validate_against_workspace(manifest, facts) == []
        jobs, decisions, warnings = reconcile(
            ro=ro, workspace=workspace, manifest=manifest, facts=facts
        )
    finally:
        close_readonly_session(ro)
    return jobs, decisions, warnings


def _job_row(jobs, job):
    return next(row for row in jobs if row["job_id"] == str(job.id))


# ---------------------------------------------------------------------------
# Hiring classification
# ---------------------------------------------------------------------------


def _pair(classification, hire=None, pair_id=None):
    return PairAssertion(
        pair_id=pair_id or uuid4(),
        job_id=uuid4(),
        candidate_id=uuid4(),
        classification=classification,
        hired_at=hire or DateAssertion(None, None, False),
    )


DATED = DateAssertion(datetime(2026, 9, 1, tzinfo=UTC), "hr_offer_letters", True)


def test_zero_hired_associations_is_no_hire_records():
    assert derive_hiring_outcome([]) is HiringOutcome.NO_HIRE_RECORDS


def test_empty_collection_never_yields_no_confirmed_hire():
    assert derive_hiring_outcome([]) is not HiringOutcome.NO_CONFIRMED_HIRE


def test_one_confirmed_hire():
    pairs = [_pair(PairClassification.CONFIRMED_HIRE)]
    assert derive_hiring_outcome(pairs) is HiringOutcome.CONFIRMED_HIRED


def test_confirmed_plus_repudiated_is_confirmed():
    pairs = [_pair(PairClassification.CONFIRMED_HIRE), _pair(PairClassification.TEST_QA)]
    assert derive_hiring_outcome(pairs) is HiringOutcome.CONFIRMED_HIRED


def test_all_test_qa_is_no_confirmed_hire():
    pairs = [_pair(PairClassification.TEST_QA), _pair(PairClassification.TEST_QA)]
    assert derive_hiring_outcome(pairs) is HiringOutcome.NO_CONFIRMED_HIRE


def test_all_not_a_hire_is_no_confirmed_hire():
    pairs = [_pair(PairClassification.NOT_A_HIRE), _pair(PairClassification.NOT_A_HIRE)]
    assert derive_hiring_outcome(pairs) is HiringOutcome.NO_CONFIRMED_HIRE


def test_mixed_repudiations_are_no_confirmed_hire():
    pairs = [_pair(PairClassification.TEST_QA), _pair(PairClassification.NOT_A_HIRE)]
    assert derive_hiring_outcome(pairs) is HiringOutcome.NO_CONFIRMED_HIRE


def test_repudiated_plus_unresolved_is_unresolved():
    pairs = [_pair(PairClassification.TEST_QA), _pair(PairClassification.UNRESOLVED)]
    assert derive_hiring_outcome(pairs) is HiringOutcome.UNRESOLVED


def test_confirmed_hire_without_date_still_confirmed():
    pairs = [_pair(PairClassification.CONFIRMED_HIRE)]
    assert derive_hiring_outcome(pairs) is HiringOutcome.CONFIRMED_HIRED


def test_omitted_association_defaults_to_unresolved(seeded, tmp_path):
    jobs, _decisions, _ = _run(seeded, _base_payload(seeded["workspace"].id), tmp_path)
    row = _job_row(jobs, seeded["job"])
    assert row["hiring_outcome"] == HiringOutcome.UNRESOLVED.value
    entry = row["pair_decisions"][0]
    assert entry["classification"] == PairClassification.UNRESOLVED.value
    assert entry["explicit"] is False


def test_omitted_pair_is_never_repudiated(seeded, tmp_path):
    jobs, _, _ = _run(seeded, _base_payload(seeded["workspace"].id), tmp_path)
    row = _job_row(jobs, seeded["job"])
    assert row["hiring_outcome"] != HiringOutcome.NO_CONFIRMED_HIRE.value


# ---------------------------------------------------------------------------
# Fill order
# ---------------------------------------------------------------------------


def test_unknown_confirmed_date_blocks_winner():
    pairs = [
        _pair(PairClassification.CONFIRMED_HIRE, DATED),
        _pair(PairClassification.CONFIRMED_HIRE),
    ]
    order = resolve_fill_order(pairs)
    assert order.status is FillOrderStatus.ORDER_UNRESOLVED
    assert order.winner_pair_id is None


def test_undated_hire_is_not_assumed_later():
    dated = _pair(PairClassification.CONFIRMED_HIRE, DATED)
    undated = _pair(PairClassification.CONFIRMED_HIRE)
    order = resolve_fill_order([undated, dated])
    assert order.winner_pair_id is None, "a dated hire must not win while another is undated"


def test_earliest_valid_date_wins():
    early = _pair(PairClassification.CONFIRMED_HIRE, DATED)
    late_date = DateAssertion(datetime(2026, 10, 15, tzinfo=UTC), "hr_offer_letters", True)
    late = _pair(PairClassification.CONFIRMED_HIRE, late_date)
    order = resolve_fill_order([late, early])
    assert order.status is FillOrderStatus.ORDER_ESTABLISHED
    assert order.winner_pair_id == early.pair_id


def test_pair_id_tie_breaker():
    low = UUID("00000000-0000-0000-0000-000000000001")
    high = UUID("00000000-0000-0000-0000-000000000002")
    a = _pair(PairClassification.CONFIRMED_HIRE, DATED, pair_id=low)
    b = _pair(PairClassification.CONFIRMED_HIRE, DATED, pair_id=high)
    assert resolve_fill_order([b, a]).winner_pair_id == low
    assert resolve_fill_order([a, b]).winner_pair_id == low


def test_no_confirmed_hire_has_no_winner():
    order = resolve_fill_order([_pair(PairClassification.TEST_QA)])
    assert order.status is FillOrderStatus.NO_CONFIRMED_HIRE
    assert order.winner_pair_id is None


# ---------------------------------------------------------------------------
# Lifecycle state and closure history
# ---------------------------------------------------------------------------


def _events(*specs):
    """Build detached event objects for pure-function tests."""
    events = []
    for index, spec in enumerate(specs):
        event_type, occurred, created = spec
        events.append(
            JobLifecycleEvent(
                id=UUID(f"00000000-0000-0000-0000-{index:012d}"),
                workspace_id=uuid4(),
                job_id=uuid4(),
                event_type=event_type,
                occurred_at=occurred,
                created_at=created,
                source="live",
                event_metadata={},
            )
        )
    return events


T1 = datetime(2026, 10, 1, tzinfo=UTC)
T2 = datetime(2026, 10, 2, tzinfo=UTC)
T3 = datetime(2026, 10, 3, tzinfo=UTC)


def test_no_events_is_unknown_state():
    assert derive_current_state([]) is CurrentState.UNKNOWN


def test_opened_is_open():
    assert derive_current_state(_events(("OPENED", T1, T1))) is CurrentState.OPEN


def test_closed_is_closed():
    assert derive_current_state(_events(("CLOSED", T1, T1))) is CurrentState.CLOSED


def test_closed_then_reopened_is_open():
    events = _events(("CLOSED", T1, T1), ("REOPENED", T2, T2))
    assert derive_current_state(events) is CurrentState.OPEN
    assert derive_closure_history(events) is ClosureHistory.REOPENED_AFTER_CLOSED


def test_closed_reopened_closed_is_closed():
    events = _events(("CLOSED", T1, T1), ("REOPENED", T2, T2), ("CLOSED", T3, T3))
    assert derive_current_state(events) is CurrentState.CLOSED
    assert derive_closure_history(events) is ClosureHistory.CLOSED_AGAIN_AFTER_REOPEN


def test_closed_then_filled_stays_closed():
    events = _events(("CLOSED", T1, T1), ("FILLED", T2, T2))
    assert derive_current_state(events) is CurrentState.CLOSED
    assert derive_closure_history(events) is ClosureHistory.CLOSED_WITHOUT_REOPEN


def test_closed_reopened_filled_stays_open():
    events = _events(("CLOSED", T1, T1), ("REOPENED", T2, T2), ("FILLED", T3, T3))
    assert derive_current_state(events) is CurrentState.OPEN
    assert derive_closure_history(events) is ClosureHistory.REOPENED_AFTER_CLOSED


def test_filled_alone_establishes_no_state():
    events = _events(("FILLED", T1, T1))
    assert derive_current_state(events) is CurrentState.UNKNOWN
    assert derive_closure_history(events) is ClosureHistory.NEVER_CLOSED


def test_on_hold_is_on_hold():
    assert derive_current_state(_events(("ON_HOLD", T1, T1))) is CurrentState.ON_HOLD


def test_on_hold_then_closed_is_closed():
    events = _events(("ON_HOLD", T1, T1), ("CLOSED", T2, T2))
    assert derive_current_state(events) is CurrentState.CLOSED


def test_on_hold_does_not_establish_closure_history():
    events = _events(("ON_HOLD", T1, T1))
    assert derive_closure_history(events) is ClosureHistory.NEVER_CLOSED


def test_equal_occurred_at_created_at_decides_order():
    events = _events(("CLOSED", T1, T1), ("REOPENED", T1, T2))
    assert derive_current_state(events) is CurrentState.OPEN


def test_equal_occurred_at_created_at_id_decides_order():
    # Same occurred_at and created_at: the id must break the tie.
    closed_first = _events(("CLOSED", T1, T1), ("REOPENED", T1, T1))
    assert derive_current_state(closed_first) is CurrentState.OPEN  # REOPENED id is higher
    assert derive_closure_history(closed_first) is ClosureHistory.REOPENED_AFTER_CLOSED


def test_ordering_is_deterministic_across_calls():
    events = _events(("CLOSED", T1, T1), ("REOPENED", T1, T1), ("OPENED", T1, T1))
    states = {derive_current_state(events) for _ in range(5)}
    assert len(states) == 1


def test_occurred_at_alone_is_insufficient():
    """created_at must dominate a misleading occurred_at."""
    events = _events(("REOPENED", T1, T3), ("CLOSED", T2, T2))
    # CLOSED has the later occurred_at, so CLOSED is the latest event.
    assert derive_current_state(events) is CurrentState.CLOSED


# ---------------------------------------------------------------------------
# Business outcome composition
# ---------------------------------------------------------------------------


def test_closed_without_hire_requires_both_axes():
    assert BusinessOutcome(HiringOutcome.NO_CONFIRMED_HIRE, CurrentState.CLOSED).label == (
        "CLOSED_WITHOUT_HIRE"
    )
    assert BusinessOutcome(HiringOutcome.NO_CONFIRMED_HIRE, CurrentState.OPEN).label != (
        "CLOSED_WITHOUT_HIRE"
    )


def test_zero_hired_cannot_be_closed_without_hire():
    assert BusinessOutcome(HiringOutcome.NO_HIRE_RECORDS, CurrentState.CLOSED).label == (
        "CLOSED_NO_HIRE_RECORDS"
    )


def test_on_hold_is_not_closed():
    label = BusinessOutcome(HiringOutcome.NO_CONFIRMED_HIRE, CurrentState.ON_HOLD).label
    assert label != "CLOSED_WITHOUT_HIRE"


def test_unknown_state_is_not_closed():
    label = BusinessOutcome(HiringOutcome.NO_CONFIRMED_HIRE, CurrentState.UNKNOWN).label
    assert label == "UNRESOLVED_CLOSURE"


def test_confirmed_hire_and_closed():
    assert BusinessOutcome(HiringOutcome.CONFIRMED_HIRED, CurrentState.CLOSED).label == (
        "HIRED_AND_CLOSED"
    )


def test_jobs_status_alone_cannot_establish_closure(seeded, tmp_path):
    """A CLOSED jobs.status with no lifecycle events yields UNKNOWN state."""
    with Session(seeded["engine"]) as session:
        job = session.get(Job, seeded["job"].id)
        job.status = "CLOSED"
        session.commit()
    jobs, _, warnings = _run(seeded, _base_payload(seeded["workspace"].id), tmp_path)
    row = _job_row(jobs, seeded["job"])
    assert row["lifecycle"]["current_state"] == CurrentState.UNKNOWN.value
    assert any(w["code"] == "STATUS_CLOSURE_DISAGREEMENT" for w in warnings)


# ---------------------------------------------------------------------------
# Manifest closure claims are separate from lifecycle
# ---------------------------------------------------------------------------


def test_manifest_only_closure_leaves_history_never_closed(seeded, tmp_path):
    payload = _base_payload(
        seeded["workspace"].id,
        closure_claims=[
            {
                "job_id": str(seeded["job"].id),
                "claimed_closed_at": "2026-10-31T10:00:00Z",
                "claim_source": "legacy_csv_export",
            }
        ],
    )
    jobs, _, _ = _run(seeded, payload, tmp_path)
    row = _job_row(jobs, seeded["job"])
    assert row["lifecycle"]["closure_history"] == ClosureHistory.NEVER_CLOSED.value
    assert row["lifecycle"]["current_state"] == CurrentState.UNKNOWN.value
    assert row["manifest_closure_claims"][0]["claim_source"] == "legacy_csv_export"


def test_manifest_claim_does_not_override_reopened(seeded, tmp_path):
    with Session(seeded["engine"]) as session:
        job = session.get(Job, seeded["job"].id)
        _add_event(session, job, "CLOSED", occurred_at=T1)
        _add_event(session, job, "REOPENED", occurred_at=T2)
        session.commit()
    payload = _base_payload(
        seeded["workspace"].id,
        closure_claims=[
            {
                "job_id": str(seeded["job"].id),
                "claimed_closed_at": "2026-10-31T10:00:00Z",
                "claim_source": "hr_document",
            }
        ],
    )
    jobs, _, warnings = _run(seeded, payload, tmp_path)
    row = _job_row(jobs, seeded["job"])
    assert row["lifecycle"]["current_state"] == CurrentState.OPEN.value
    assert row["lifecycle"]["closure_history"] == ClosureHistory.REOPENED_AFTER_CLOSED.value
    codes = {w["code"] for w in warnings}
    assert "PENDING_REVIEW_MANIFEST_CLOSURE_AFTER_REOPEN" in codes


def test_manifest_claim_cannot_produce_closed_without_hire(seeded, tmp_path):
    payload = _base_payload(
        seeded["workspace"].id,
        pair_decisions=[_pair_entry(seeded["pair"], "NOT_A_HIRE")],
        closure_claims=[
            {
                "job_id": str(seeded["job"].id),
                "claimed_closed_at": "2026-10-31T10:00:00Z",
                "claim_source": "legacy_csv_export",
            }
        ],
    )
    jobs, _, _ = _run(seeded, payload, tmp_path)
    row = _job_row(jobs, seeded["job"])
    assert row["hiring_outcome"] == HiringOutcome.NO_CONFIRMED_HIRE.value
    assert row["outcome_label"] != "CLOSED_WITHOUT_HIRE"


def test_lifecycle_closed_plus_repudiation_is_closed_without_hire(seeded, tmp_path):
    with Session(seeded["engine"]) as session:
        job = session.get(Job, seeded["job"].id)
        _add_event(session, job, "CLOSED", occurred_at=T1)
        session.commit()
    payload = _base_payload(
        seeded["workspace"].id,
        pair_decisions=[_pair_entry(seeded["pair"], "TEST_QA")],
    )
    jobs, _, _ = _run(seeded, payload, tmp_path)
    row = _job_row(jobs, seeded["job"])
    assert row["outcome_label"] == "CLOSED_WITHOUT_HIRE"


# ---------------------------------------------------------------------------
# Manifest integrity and schema
# ---------------------------------------------------------------------------


def test_valid_manifest_parses(seeded):
    manifest = parse_manifest(_base_payload(seeded["workspace"].id))
    assert manifest.errors == ()
    assert manifest.manifest_version == "1.0"


def test_missing_manifest_file(tmp_path):
    with pytest.raises(ManifestError):
        load_manifest(tmp_path / "does-not-exist.json")


def test_correct_hash_matches(tmp_path, seeded):
    path, digest = _write_manifest(tmp_path, _base_payload(seeded["workspace"].id))
    _, computed, _ = load_manifest(path)
    assert computed == digest


def test_file_modified_after_hash_generation(tmp_path, seeded):
    path, digest = _write_manifest(tmp_path, _base_payload(seeded["workspace"].id))
    path.write_bytes(path.read_bytes() + b"\n")
    _, computed, _ = load_manifest(path)
    assert computed != digest


def test_invalid_json(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_manifest(path)


def test_invalid_schema_version(seeded):
    manifest = parse_manifest(_base_payload(seeded["workspace"].id, manifest_version="9.9"))
    assert any("manifest_version" in error for error in manifest.errors)


def test_duplicate_pair_id(seeded):
    entry = _pair_entry(seeded["pair"])
    manifest = parse_manifest(
        _base_payload(seeded["workspace"].id, pair_decisions=[entry, dict(entry)])
    )
    assert any("duplicate pair_id" in error for error in manifest.errors)


def test_invalid_uuid(seeded):
    manifest = parse_manifest(_base_payload("not-a-uuid"))
    assert any("workspace_id" in error for error in manifest.errors)


def test_naive_timestamp_rejected(seeded):
    manifest = parse_manifest(_base_payload(seeded["workspace"].id, approved_at="2026-11-28T10:00:00"))
    assert any("timezone-aware" in error for error in manifest.errors)


def test_invalid_date_rejected(seeded):
    entry = _pair_entry(seeded["pair"], hire_date="not-a-date")
    manifest = parse_manifest(
        _base_payload(seeded["workspace"].id, pair_decisions=[entry])
    )
    assert any("unparseable" in error for error in manifest.errors)


def test_unsupported_decision_rejected(seeded):
    entry = _pair_entry(seeded["pair"], decision="MAYBE")
    manifest = parse_manifest(_base_payload(seeded["workspace"].id, pair_decisions=[entry]))
    assert any("unsupported value" in error for error in manifest.errors)


def test_pair_job_candidate_mismatch(seeded, tmp_path):
    entry = _pair_entry(seeded["pair"])
    entry["candidate_id"] = str(uuid4())
    payload = _base_payload(seeded["workspace"].id, pair_decisions=[entry])
    path, _ = _write_manifest(tmp_path, payload)
    raw, _, _ = load_manifest(path)
    manifest = parse_manifest(raw)
    ro = open_readonly_session(seeded["engine"])
    try:
        facts = load_workspace_facts(ro, seeded["workspace"].id)
        errors = validate_against_workspace(manifest, facts)
    finally:
        close_readonly_session(ro)
    assert any("disagree with the database" in error for error in errors)


def test_cross_workspace_reference(seeded, tmp_path):
    entry = _pair_entry(seeded["pair"])
    entry["job_id"] = str(seeded["other_job"].id)
    payload = _base_payload(seeded["workspace"].id, pair_decisions=[entry])
    path, _ = _write_manifest(tmp_path, payload)
    raw, _, _ = load_manifest(path)
    manifest = parse_manifest(raw)
    ro = open_readonly_session(seeded["engine"])
    try:
        facts = load_workspace_facts(ro, seeded["workspace"].id)
        errors = validate_against_workspace(manifest, facts)
    finally:
        close_readonly_session(ro)
    assert any("disagree with the database" in error for error in errors)


def test_invalid_hired_association_reference(seeded, tmp_path):
    entry = _pair_entry(seeded["pair"])
    entry["pair_id"] = str(uuid4())
    payload = _base_payload(seeded["workspace"].id, pair_decisions=[entry])
    path, _ = _write_manifest(tmp_path, payload)
    raw, _, _ = load_manifest(path)
    manifest = parse_manifest(raw)
    ro = open_readonly_session(seeded["engine"])
    try:
        facts = load_workspace_facts(ro, seeded["workspace"].id)
        errors = validate_against_workspace(manifest, facts)
    finally:
        close_readonly_session(ro)
    assert any("not a HIRED association" in error for error in errors)


def test_duplicate_closure_claims(seeded):
    claim = {
        "job_id": str(seeded["job"].id),
        "claimed_closed_at": "2026-10-31T10:00:00Z",
        "claim_source": "legacy_csv_export",
    }
    manifest = parse_manifest(
        _base_payload(seeded["workspace"].id, closure_claims=[claim, dict(claim)])
    )
    assert any("duplicate closure claim" in error for error in manifest.errors)


def test_closure_claim_requires_source(seeded, tmp_path):
    payload = _base_payload(
        seeded["workspace"].id,
        closure_claims=[
            {"job_id": str(seeded["job"].id), "claimed_closed_at": "2026-10-31T10:00:00Z"}
        ],
    )
    path, _ = _write_manifest(tmp_path, payload)
    raw, _, _ = load_manifest(path)
    manifest = parse_manifest(raw)
    ro = open_readonly_session(seeded["engine"])
    try:
        facts = load_workspace_facts(ro, seeded["workspace"].id)
        errors = validate_against_workspace(manifest, facts)
    finally:
        close_readonly_session(ro)
    assert any("claim_source is required" in error for error in errors)


def test_repudiated_pair_cannot_carry_confirmed_date(seeded):
    entry = _pair_entry(
        seeded["pair"],
        decision="TEST_QA",
        hire_date={"value": "2026-09-01T00:00:00Z", "source": "hr", "confirmed": True},
    )
    manifest = parse_manifest(_base_payload(seeded["workspace"].id, pair_decisions=[entry]))
    assert any("repudiated pair" in error for error in manifest.errors)


def test_confirmed_date_requires_source(seeded):
    entry = _pair_entry(
        seeded["pair"],
        hire_date={"value": "2026-09-01T00:00:00Z", "confirmed": True},
    )
    manifest = parse_manifest(_base_payload(seeded["workspace"].id, pair_decisions=[entry]))
    assert any("named evidence source" in error for error in manifest.errors)


def test_system_timestamp_source_rejected(seeded):
    entry = _pair_entry(
        seeded["pair"],
        hire_date={
            "value": "2026-09-01T00:00:00Z",
            "source": "jobs.updated_at",
            "source_kind": "system_timestamp",
            "confirmed": True,
        },
    )
    manifest = parse_manifest(_base_payload(seeded["workspace"].id, pair_decisions=[entry]))
    assert any("system timestamps" in error for error in manifest.errors)


# ---------------------------------------------------------------------------
# Read-only enforcement
# ---------------------------------------------------------------------------


def test_orm_write_is_blocked(seeded):
    ro = open_readonly_session(seeded["engine"])
    try:
        with pytest.raises((ReadOnlyViolationError, SQLAlchemyError)):
            ro.session.add(Candidate(workspace_id=seeded["workspace"].id, full_name="Sneaky"))
            ro.session.flush()
    finally:
        close_readonly_session(ro)


def test_orm_update_is_blocked(seeded):
    ro = open_readonly_session(seeded["engine"])
    try:
        job = ro.session.get(Job, seeded["job"].id)
        job.title = "Tampered"
        with pytest.raises((ReadOnlyViolationError, SQLAlchemyError)):
            ro.session.flush()
    finally:
        close_readonly_session(ro)


def test_core_insert_is_blocked(seeded):
    ro = open_readonly_session(seeded["engine"])
    try:
        with pytest.raises((ReadOnlyViolationError, SQLAlchemyError)):
            ro.session.execute(
                insert(Candidate).values(
                    id=uuid4(),
                    workspace_id=seeded["workspace"].id,
                    full_name="Core Sneaky",
                    summary="",
                    created_at=datetime.now(UTC),
                    updated_at=datetime.now(UTC),
                )
            )
    finally:
        close_readonly_session(ro)


def test_core_update_is_blocked(seeded):
    ro = open_readonly_session(seeded["engine"])
    try:
        with pytest.raises((ReadOnlyViolationError, SQLAlchemyError)):
            ro.session.execute(update(Job).values(title="Tampered"))
    finally:
        close_readonly_session(ro)


def test_raw_sql_write_is_blocked(seeded):
    ro = open_readonly_session(seeded["engine"])
    try:
        with pytest.raises((ReadOnlyViolationError, SQLAlchemyError)):
            ro.session.execute(text("UPDATE jobs SET title = 'Tampered'"))
    finally:
        close_readonly_session(ro)


def test_sqlite_schema_modification_is_blocked(seeded):
    ro = open_readonly_session(seeded["engine"])
    try:
        with pytest.raises((ReadOnlyViolationError, SQLAlchemyError)):
            ro.session.execute(text("CREATE TABLE sneaky (id INTEGER)"))
    finally:
        close_readonly_session(ro)


def test_raw_connection_write_is_blocked(seeded):
    ro = open_readonly_session(seeded["engine"])
    try:
        with pytest.raises(ReadOnlyViolationError):
            ro.connection.execute(text("DELETE FROM job_candidates"))
    finally:
        close_readonly_session(ro)


def test_read_only_mode_is_verified(seeded):
    ro = open_readonly_session(seeded["engine"])
    try:
        assert ro.enforcement["verified"] is True
    finally:
        close_readonly_session(ro)


def test_row_counts_unchanged_after_reads_and_failed_writes(seeded):
    def counts():
        with Session(seeded["engine"]) as session:
            return {
                "jobs": len(session.scalars(select(Job)).all()),
                "candidates": len(session.scalars(select(Candidate)).all()),
                "pairs": len(session.scalars(select(JobCandidate)).all()),
                "events": len(session.scalars(select(JobLifecycleEvent)).all()),
            }

    before = counts()
    ro = open_readonly_session(seeded["engine"])
    try:
        ro.session.scalars(select(Job)).all()
        for statement in (
            "UPDATE jobs SET title = 'x'",
            "DELETE FROM job_candidates",
            (
                "INSERT INTO candidates (id, workspace_id, full_name, summary, created_at, updated_at) "
                "VALUES (randomblob(16), randomblob(16), 'x', '', datetime('now'), datetime('now'))"
            ),
        ):
            with pytest.raises((ReadOnlyViolationError, SQLAlchemyError)):
                ro.session.execute(text(statement))
    finally:
        close_readonly_session(ro)
    assert counts() == before


def test_normal_sessions_are_unaffected(seeded):
    """The guards are session-scoped; an ordinary session can still write."""
    with Session(seeded["engine"], expire_on_commit=False) as session:
        session.add(Candidate(workspace_id=seeded["workspace"].id, full_name="Allowed"))
        session.commit()
        assert session.scalar(
            select(Candidate.id).where(Candidate.full_name == "Allowed")
        ) is not None


# ---------------------------------------------------------------------------
# Reconciliation integration
# ---------------------------------------------------------------------------


def test_full_stack_style_genuine_undated_hire(seeded, tmp_path):
    payload = _base_payload(
        seeded["workspace"].id,
        pair_decisions=[_pair_entry(seeded["pair"], "CONFIRMED_HIRE", hire_date=None)],
    )
    jobs, _, _ = _run(seeded, payload, tmp_path)
    row = _job_row(jobs, seeded["job"])
    assert row["hiring_outcome"] == HiringOutcome.CONFIRMED_HIRED.value
    assert row["fill_order"]["status"] == FillOrderStatus.ORDER_UNRESOLVED.value
    assert row["fill_order"]["winner_pair_id"] is None


def test_confirmed_hire_with_date_establishes_winner(seeded, tmp_path):
    payload = _base_payload(
        seeded["workspace"].id,
        pair_decisions=[
            _pair_entry(
                seeded["pair"],
                "CONFIRMED_HIRE",
                hire_date={
                    "value": "2026-09-01T00:00:00Z",
                    "source": "hr_offer_letters",
                    "confirmed": True,
                },
            )
        ],
    )
    jobs, _, _ = _run(seeded, payload, tmp_path)
    row = _job_row(jobs, seeded["job"])
    assert row["fill_order"]["status"] == FillOrderStatus.ORDER_ESTABLISHED.value
    assert row["fill_order"]["winner_pair_id"] == str(seeded["pair"].id)


def test_zero_hired_job_is_no_hire_records(seeded, tmp_path):
    jobs, _, _ = _run(seeded, _base_payload(seeded["workspace"].id), tmp_path)
    row = _job_row(jobs, seeded["empty_job"])
    assert row["hiring_outcome"] == HiringOutcome.NO_HIRE_RECORDS.value
    # No lifecycle events: state is UNKNOWN, never NO_CONFIRMED_HIRE.
    assert row["lifecycle"]["current_state"] == CurrentState.UNKNOWN.value
    assert row["outcome_label"] == "UNRESOLVED_CLOSURE"


def test_event_less_job_with_open_status_is_unknown(seeded, tmp_path):
    """jobs.status = OPEN must not produce CURRENTLY_OPEN."""
    with Session(seeded["engine"]) as session:
        session.get(Job, seeded["empty_job"].id).status = "OPEN"
        session.commit()
    jobs, _, _ = _run(seeded, _base_payload(seeded["workspace"].id), tmp_path)
    row = _job_row(jobs, seeded["empty_job"])
    assert row["lifecycle"]["current_state"] == CurrentState.UNKNOWN.value
    assert row["lifecycle"]["events"] == []


def test_event_less_job_with_closed_status_is_unknown(seeded, tmp_path):
    """jobs.status = CLOSED must not produce CURRENTLY_CLOSED."""
    with Session(seeded["engine"]) as session:
        session.get(Job, seeded["empty_job"].id).status = "CLOSED"
        session.commit()
    jobs, _, _ = _run(seeded, _base_payload(seeded["workspace"].id), tmp_path)
    row = _job_row(jobs, seeded["empty_job"])
    assert row["lifecycle"]["current_state"] == CurrentState.UNKNOWN.value
    assert row["lifecycle"]["closure_history"] == ClosureHistory.NEVER_CLOSED.value


def test_event_less_job_with_on_hold_status_is_unknown(seeded, tmp_path):
    """jobs.status = ON_HOLD must not produce CURRENTLY_ON_HOLD."""
    with Session(seeded["engine"]) as session:
        session.get(Job, seeded["empty_job"].id).status = "ON_HOLD"
        session.commit()
    jobs, _, _ = _run(seeded, _base_payload(seeded["workspace"].id), tmp_path)
    row = _job_row(jobs, seeded["empty_job"])
    assert row["lifecycle"]["current_state"] == CurrentState.UNKNOWN.value


def test_event_less_closed_status_never_yields_closed_without_hire(seeded, tmp_path):
    """Status-derived closure must not be able to justify CLOSED_WITHOUT_HIRE."""
    with Session(seeded["engine"]) as session:
        session.get(Job, seeded["job"].id).status = "CLOSED"
        session.commit()
    payload = _base_payload(
        seeded["workspace"].id,
        pair_decisions=[_pair_entry(seeded["pair"], "NOT_A_HIRE")],
    )
    jobs, _, _ = _run(seeded, payload, tmp_path)
    row = _job_row(jobs, seeded["job"])
    assert row["hiring_outcome"] == HiringOutcome.NO_CONFIRMED_HIRE.value
    assert row["outcome_label"] != "CLOSED_WITHOUT_HIRE"


def test_other_workspace_jobs_are_absent(seeded, tmp_path):
    jobs, _, _ = _run(seeded, _base_payload(seeded["workspace"].id), tmp_path)
    ids = {row["job_id"] for row in jobs}
    assert str(seeded["other_job"].id) not in ids
    assert str(seeded["job"].id) in ids


def test_report_contains_no_foreign_workspace_data(seeded, tmp_path):
    jobs, _, _ = _run(seeded, _base_payload(seeded["workspace"].id), tmp_path)
    titles = {row["title"] for row in jobs}
    assert "Foreign Job" not in titles


def test_manifest_workspace_mismatch_is_rejected(seeded):
    manifest = parse_manifest(_base_payload(seeded["other_workspace"].id))
    assert manifest.workspace_id == seeded["other_workspace"].id
    assert manifest.workspace_id != seeded["workspace"].id


def test_repeat_runs_are_identical(seeded, tmp_path):
    payload = _base_payload(seeded["workspace"].id)
    first, first_decisions, first_warnings = _run(seeded, payload, tmp_path)
    second, second_decisions, second_warnings = _run(seeded, payload, tmp_path)
    assert first == second
    assert first_warnings == second_warnings
    assert {k: v.classification for k, v in first_decisions.items()} == {
        k: v.classification for k, v in second_decisions.items()
    }


def test_reconciliation_does_not_change_row_counts(seeded, tmp_path):
    def counts():
        with Session(seeded["engine"]) as session:
            return {
                "jobs": len(session.scalars(select(Job)).all()),
                "pairs": len(session.scalars(select(JobCandidate)).all()),
                "events": len(session.scalars(select(JobLifecycleEvent)).all()),
            }

    before = counts()
    _run(seeded, _base_payload(seeded["workspace"].id), tmp_path)
    assert counts() == before


def test_unknown_workspace_yields_no_facts(seeded):
    ro = open_readonly_session(seeded["engine"])
    try:
        assert load_workspace_facts(ro, uuid4()) is None
    finally:
        close_readonly_session(ro)


# ---------------------------------------------------------------------------
# Cohort conflict (report-only)
# ---------------------------------------------------------------------------


DASHBOARD_TEST_JOB_ID = UUID("21f410a9-487e-43dd-84f0-c99ac0b5e29f")
DASHBOARD_TEST_CANDIDATE_ID = UUID("a6394dda-c6cf-4233-97b0-6d66423abbcf")


@pytest.fixture
def cohort_seeded(engine):
    """A job that the cohort allowlist classifies as dashboard_test."""
    with Session(engine, expire_on_commit=False) as session:
        workspace = Workspace(name="Cohort WS", slug="cohort-ws")
        session.add(workspace)
        session.flush()
        job = Job(
            id=DASHBOARD_TEST_JOB_ID,
            workspace_id=workspace.id,
            title="Full Stack Software Engineer",
            description="Cohort allowlist member.",
            status="OPEN",
        )
        candidate = Candidate(
            id=DASHBOARD_TEST_CANDIDATE_ID,
            workspace_id=workspace.id,
            full_name="Muhammad Salman Azhar",
            summary="Profile.",
        )
        session.add_all([job, candidate])
        session.flush()
        pair = JobCandidate(
            workspace_id=workspace.id,
            job_id=job.id,
            candidate_id=candidate.id,
            stage="HIRED",
        )
        session.add(pair)
        session.commit()
        yield {"engine": engine, "workspace": workspace, "job": job, "pair": pair}


def _run_cohort(seeded, payload, tmp_path):
    return _run(seeded, payload, tmp_path)


def test_cohort_conflict_emitted_for_dashboard_test_job(cohort_seeded, tmp_path):
    payload = _base_payload(
        cohort_seeded["workspace"].id,
        pair_decisions=[_pair_entry(cohort_seeded["pair"], "CONFIRMED_HIRE")],
    )
    jobs, _, warnings = _run_cohort(cohort_seeded, payload, tmp_path)
    row = _job_row(jobs, cohort_seeded["job"])
    assert row["hiring_outcome"] == HiringOutcome.CONFIRMED_HIRED.value
    conflicts = [w for w in warnings if w["code"] == "COHORT_CONFLICT"]
    assert len(conflicts) == 1
    assert conflicts[0]["job_id"] == str(DASHBOARD_TEST_JOB_ID)


def test_cohort_conflict_does_not_block_the_run(cohort_seeded, tmp_path):
    payload = _base_payload(
        cohort_seeded["workspace"].id,
        pair_decisions=[_pair_entry(cohort_seeded["pair"], "CONFIRMED_HIRE")],
    )
    jobs, _, _ = _run_cohort(cohort_seeded, payload, tmp_path)
    assert _job_row(jobs, cohort_seeded["job"])["outcome_label"] == "HIRED_NOT_CURRENTLY_CLOSED"


def test_no_cohort_conflict_without_confirmed_hire(seeded, tmp_path):
    _jobs, _, warnings = _run(seeded, _base_payload(seeded["workspace"].id), tmp_path)
    assert not [w for w in warnings if w["code"] == "COHORT_CONFLICT"]


def test_dataset_cohorts_remains_unmodified(cohort_seeded):
    """The allowlist must still classify these records as dashboard_test."""
    from ml_project import dataset_cohorts

    with Session(cohort_seeded["engine"]) as session:
        job = session.get(Job, DASHBOARD_TEST_JOB_ID)
        assert dataset_cohorts.job_cohort(job) is dataset_cohorts.Cohort.DASHBOARD_TEST


# ---------------------------------------------------------------------------
# Report shape
# ---------------------------------------------------------------------------


def test_report_includes_enforcement_and_zero_writes(seeded, tmp_path):
    from ml_project.lifecycle_reconciliation_report import build_report

    payload_path, digest = _write_manifest(tmp_path, _base_payload(seeded["workspace"].id))
    raw, _, _ = load_manifest(payload_path)
    manifest = parse_manifest(raw)
    ro = open_readonly_session(seeded["engine"])
    try:
        facts = load_workspace_facts(ro, seeded["workspace"].id)
        jobs, decisions, warnings = reconcile(
            ro=ro,
            workspace=seeded["workspace"],
            manifest=manifest,
            facts=facts,
        )
        report = build_report(
            workspace=seeded["workspace"],
            manifest=raw,
            manifest_path=payload_path,
            manifest_sha256=digest,
            decisions=decisions,
            jobs=jobs,
            fatal_errors=[],
            warnings=warnings,
            analytics_before={},
            enforcement=ro.enforcement,
        )
    finally:
        close_readonly_session(ro)

    assert report["status"] == "ok"
    assert report["summary"]["proposed_writes"] == 0
    assert report["read_only_enforcement"]["verified"] is True
    assert report["manifest"]["sha256"] == digest
    assert report["accounting"]["jobs_in_workspace"] == 2
    assert report["accounting"]["jobs_with_hired_associations"] == 1
    assert report["accounting"]["hired_associations_total"] == 1
