"""Read-only historical lifecycle reconciliation engine.

Inspects existing job lifecycle events, job-candidate associations, and an
external human-decision manifest to produce an auditable report without
changing production data.

Enforcement layers (all mandatory, fail-closed):
1. PostgreSQL: SET TRANSACTION READ ONLY before any data query, then verify
   the transaction actually reports read-only; abort if it does not.
2. SQLite: an authorizer attached to the real DBAPI connection that denies
   INSERT/UPDATE/DELETE, all DDL, ATTACH/DETACH, and state-changing pragmas.
   Attachment is verified on the connection the engine queries through.
3. SQLAlchemy ORM: before_flush guard rejecting pending new/dirty/deleted
   objects, and a before_execute guard rejecting non-SELECT statements.

The engine never calls record_job_event(), record_stage_transition(), or any
function that mutates the database. It does not import or depend on them.

Design rules:
- Hiring outcome and current lifecycle state are independent axes.
- FILLED is neutral for lifecycle state: it never changes closure state.
- Lifecycle ordering is always the tuple (occurred_at, created_at, id).
- Manifest closure claims are reported separately and never establish current
  closure, never influence closure history, and are never compared against
  lifecycle timestamps to infer chronology.
- Omitted HIRED associations default to UNRESOLVED, never to a repudiation.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import event, select, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import TextClause

from ml_project.models import (
    Candidate,
    Job,
    JobCandidate,
    JobLifecycleEvent,
    Workspace,
)

MANIFEST_VERSION = "1.0"

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------


class PairClassification(str, Enum):
    """Pair-level human decision for one HIRED association."""

    CONFIRMED_HIRE = "CONFIRMED_HIRE"
    TEST_QA = "TEST_QA"
    NOT_A_HIRE = "NOT_A_HIRE"
    UNRESOLVED = "UNRESOLVED"


REPUDIATIONS = frozenset({PairClassification.TEST_QA, PairClassification.NOT_A_HIRE})


class HiringOutcome(str, Enum):
    """Job-level hiring axis, derived only from HIRED associations."""

    NO_HIRE_RECORDS = "NO_HIRE_RECORDS"
    CONFIRMED_HIRED = "CONFIRMED_HIRED"
    NO_CONFIRMED_HIRE = "NO_CONFIRMED_HIRE"
    UNRESOLVED = "UNRESOLVED"


class CurrentState(str, Enum):
    OPEN = "CURRENTLY_OPEN"
    CLOSED = "CURRENTLY_CLOSED"
    ON_HOLD = "CURRENTLY_ON_HOLD"
    UNKNOWN = "UNKNOWN"


# Only these event types affect current lifecycle position. FILLED is neutral.
STATE_EFFECT: dict[str, CurrentState] = {
    "OPENED": CurrentState.OPEN,
    "REOPENED": CurrentState.OPEN,
    "CLOSED": CurrentState.CLOSED,
    "ON_HOLD": CurrentState.ON_HOLD,
}
NEUTRAL_EVENT_TYPES = frozenset({"FILLED"})


class ClosureHistory(str, Enum):
    NEVER_CLOSED = "NEVER_CLOSED"
    CLOSED_WITHOUT_REOPEN = "CLOSED_WITHOUT_REOPEN"
    REOPENED_AFTER_CLOSED = "REOPENED_AFTER_CLOSED"
    CLOSED_AGAIN_AFTER_REOPEN = "CLOSED_AGAIN_AFTER_REOPEN"


class FillOrderStatus(str, Enum):
    NOT_APPLICABLE = "NOT_APPLICABLE"
    NO_CONFIRMED_HIRE = "NO_CONFIRMED_HIRE"
    ORDER_UNRESOLVED = "ORDER_UNRESOLVED"
    ORDER_ESTABLISHED = "ORDER_ESTABLISHED"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ManifestError(Exception):
    """Raised when the manifest fails integrity, parsing, or schema validation."""


class ReadOnlyViolationError(Exception):
    """Raised when a write is attempted through a reconciliation session."""


# ---------------------------------------------------------------------------
# Read-only enforcement
# ---------------------------------------------------------------------------

_WRITE_TOKENS = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "CREATE",
        "TRUNCATE",
        "GRANT",
        "REVOKE",
        "ATTACH",
        "DETACH",
        "VACUUM",
        "REINDEX",
        "REPLACE",
        "COPY",
    }
)


def _strip_sql_literals(sql: str) -> str:
    """Remove string literals and quoted identifiers before token checking.

    Without this, a legitimate SELECT about a job literally titled
    "Update Coordinator" would be rejected as a write.
    """
    cleaned: list[str] = []
    quote: str | None = None
    index = 0
    length = len(sql)
    while index < length:
        char = sql[index]
        if quote is None:
            if char in ("'", '"', "`"):
                quote = char
                cleaned.append(" ")
                index += 1
                continue
            cleaned.append(char)
            index += 1
            continue
        if char == quote:
            if index + 1 < length and sql[index + 1] == quote:
                index += 2
                continue
            quote = None
        index += 1
    return "".join(cleaned)


def _looks_read_only(sql: str) -> bool:
    """Return True when the statement contains no write keyword."""
    tokens = _strip_sql_literals(sql).replace("(", " ").replace(")", " ").replace(";", " ")
    return not any(token.upper() in _WRITE_TOKENS for token in tokens.split())


def _statement_type(clauseelement: Any) -> str | None:
    """Best-effort statement kind for ORM/Core objects."""
    kind = getattr(clauseelement, "__visit_name__", None)
    return kind.lower() if isinstance(kind, str) else None


_INSERT_KINDS = frozenset({"insert"})
_UPDATE_KINDS = frozenset({"update"})
_DELETE_KINDS = frozenset({"delete"})
_WRITE_KINDS = _INSERT_KINDS | _UPDATE_KINDS | _DELETE_KINDS


def install_orm_guards(session: Session) -> None:
    """Register write guards on one session without touching other sessions."""

    def _block_flush(sess, flush_context, instances):
        if sess.new or sess.dirty or sess.deleted:
            raise ReadOnlyViolationError(
                "flushing pending changes is blocked: reconciliation is read-only"
            )

    def _before_execute(conn, clauseelement, multiparams, params, execution_options):
        kind = _statement_type(clauseelement)
        if kind in _WRITE_KINDS:
            raise ReadOnlyViolationError(
                f"ORM {kind.upper()} blocked: reconciliation is read-only"
            )
        # TextClause is covered by _before_cursor_execute, which inspects the
        # final SQL string. Core SELECT statements are trusted here.
        if isinstance(clauseelement, TextClause):
            return
        if not _looks_read_only(str(clauseelement)):
            raise ReadOnlyViolationError(
                "non-SELECT statement blocked: reconciliation is read-only"
            )

    def _before_cursor_execute(conn, cursor, statement, parameters, context, executemany):
        if not _looks_read_only(statement):
            raise ReadOnlyViolationError(
                "raw SQL write blocked: reconciliation is read-only"
            )

    event.listen(session, "before_flush", _block_flush)
    event.listen(session, "do_orm_execute", _block_orm_execute)

    # Execution guards belong to Connection/Engine targets, not to Session.
    bind = session.get_bind()
    target = bind.engine if isinstance(bind, Connection) else bind
    if isinstance(target, Engine):
        event.listen(target, "before_execute", _before_execute, retval=False)
        event.listen(target, "before_cursor_execute", _before_cursor_execute, retval=False)
    else:
        event.listen(target, "before_execute", _before_execute, retval=False)
        event.listen(target, "before_cursor_execute", _before_cursor_execute, retval=False)


def _block_orm_execute(orm_execute_state) -> None:
    statement = orm_execute_state.statement
    if _statement_type(statement) in _WRITE_KINDS:
        raise ReadOnlyViolationError(
            "ORM execute of a write statement blocked: reconciliation is read-only"
        )


class _ReadOnlyAuthorizer:
    """SQLite authorizer denying every write and schema action.

    Counts invocations so attachment can be proven with a harmless SELECT:
    the stdlib driver exposes ``set_authorizer`` but not ``get_authorizer``.
    """

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, action, arg1, arg2, db_name, trigger):
        self.calls += 1
        return self._decide(action, arg1)

    def _decide(self, action, arg1):
        denied = {
        "SQLITE_INSERT",
        "SQLITE_UPDATE",
        "SQLITE_DELETE",
        "SQLITE_REPLACE",
        "SQLITE_CREATE_TABLE",
        "SQLITE_CREATE_INDEX",
        "SQLITE_CREATE_VIEW",
        "SQLITE_CREATE_TRIGGER",
        "SQLITE_DROP_TABLE",
        "SQLITE_DROP_INDEX",
        "SQLITE_DROP_VIEW",
        "SQLITE_DROP_TRIGGER",
        "SQLITE_ALTER_TABLE",
        "SQLITE_CREATE_TEMP_TABLE",
        "SQLITE_CREATE_TEMP_INDEX",
        "SQLITE_CREATE_TEMP_VIEW",
        "SQLITE_CREATE_TEMP_TRIGGER",
        "SQLITE_DROP_TEMP_TABLE",
        "SQLITE_DROP_TEMP_INDEX",
        "SQLITE_DROP_TEMP_VIEW",
        "SQLITE_DROP_TEMP_TRIGGER",
        "SQLITE_ATTACH",
        "SQLITE_DETACH",
        "SQLITE_VACUUM",
        "SQLITE_REINDEX",
        "SQLITE_ANALYZE",
        "SQLITE_COPY",
    }
        if action in denied:
            return 1  # SQLITE_DENY
        if action == "SQLITE_PRAGMA" and isinstance(arg1, str):
            if arg1.lower() in {"journal_mode", "synchronous", "locking_mode", "temp_store"}:
                return 1
        return 0  # SQLITE_OK


def install_sqlite_authorizer(connection: Connection) -> None:
    """Attach and verify the read-only authorizer on the real DBAPI connection."""
    dbapi_connection = connection.connection.dbapi_connection
    if not hasattr(dbapi_connection, "set_authorizer"):
        raise ReadOnlyViolationError("SQLite driver does not support an authorizer")
    authorizer = _ReadOnlyAuthorizer()
    dbapi_connection.set_authorizer(authorizer)
    # Prove attachment: a read must invoke the callback.
    connection.exec_driver_sql("SELECT 1").scalar_one()
    if authorizer.calls == 0:
        raise ReadOnlyViolationError("SQLite authorizer could not be verified as active")


def establish_read_only(connection: Connection) -> dict[str, Any]:
    """Enter read-only mode on a connection, or raise."""
    dialect = connection.dialect.name
    if dialect == "postgresql":
        connection.execute(text("SET TRANSACTION READ ONLY"))
        mode = connection.execute(text("SHOW transaction_read_only")).scalar_one()
        if str(mode).strip().lower() not in {"on", "true", "1"}:
            raise ReadOnlyViolationError(
                f"PostgreSQL refused read-only mode (got {mode!r}); aborting"
            )
        return {"backend": "postgresql", "transaction_read_only": True, "verified": True}
    if dialect == "sqlite":
        install_sqlite_authorizer(connection)
        return {"backend": "sqlite", "authorizer_installed": True, "verified": True}
    raise ReadOnlyViolationError(f"unsupported dialect {dialect!r} for read-only enforcement")


class ReadOnlySession:
    """A session bound to a verified read-only connection.

    Deliberately exposes no commit helper: the engine has no write path.
    """

    def __init__(self, connection: Connection, session: Session, enforcement: dict[str, Any]):
        self.connection = connection
        self.session = session
        self.enforcement = enforcement


def open_readonly_session(engine: Engine) -> ReadOnlySession:
    connection = engine.connect()
    try:
        enforcement = establish_read_only(connection)
        session = Session(bind=connection, expire_on_commit=False)
        install_orm_guards(session)
    except Exception:
        connection.close()
        raise
    return ReadOnlySession(connection, session, enforcement)


def close_readonly_session(ro: ReadOnlySession) -> None:
    ro.session.close()
    ro.connection.rollback()
    ro.connection.close()


# ---------------------------------------------------------------------------
# Manifest model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DateAssertion:
    """A date that may or may not be usable as historical evidence."""

    value: datetime | None
    source: str | None
    confirmed: bool

    @property
    def eligible(self) -> bool:
        return self.value is not None and self.confirmed and bool(self.source)


@dataclass(frozen=True)
class PairAssertion:
    pair_id: UUID
    job_id: UUID
    candidate_id: UUID
    classification: PairClassification
    hired_at: DateAssertion
    decided_by: str | None = None
    decided_at: datetime | None = None
    explicit: bool = False


@dataclass(frozen=True)
class ClosureClaim:
    job_id: UUID
    claimed_closed_at: datetime | None
    claim_source: str


@dataclass(frozen=True)
class JobAssertion:
    job_id: UUID
    opened_at: DateAssertion
    closed_at: DateAssertion
    in_manifest: bool


@dataclass(frozen=True)
class Manifest:
    manifest_version: str
    workspace_id: UUID
    workspace_slug: str | None
    prepared_by: str | None
    approved_by: str | None
    approved_at: datetime | None
    pairs: dict[UUID, PairAssertion]
    jobs: dict[UUID, JobAssertion]
    closure_claims: tuple[ClosureClaim, ...]
    errors: tuple[str, ...] = field(default_factory=tuple)


def load_manifest(path: Path) -> tuple[dict[str, Any], str, list[str]]:
    """Read a manifest file, returning (raw dict, sha256, structural errors)."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ManifestError(f"manifest could not be read: {exc}") from exc
    digest = hashlib.sha256(raw).hexdigest()
    try:
        # utf-8-sig tolerates a byte-order mark, which is common for files written
        # by Windows tooling. The hash above is still over the exact raw bytes.
        payload = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"manifest is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ManifestError("manifest root must be a JSON object")
    return payload, digest, []


def _parse_datetime(value: Any, label: str, errors: list[str]) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        errors.append(f"{label}: expected an ISO-8601 string or null")
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        errors.append(f"{label}: unparseable timestamp {value!r}")
        return None
    if parsed.tzinfo is None:
        errors.append(f"{label}: timezone-aware timestamp required")
        return None
    return parsed


def parse_manifest(payload: dict[str, Any]) -> Manifest:
    """Structural validation only: no database access.

    A CONFIRMED_HIRE with an unknown date is valid and is not an error.
    """
    errors: list[str] = []

    version = payload.get("manifest_version")
    if version != MANIFEST_VERSION:
        errors.append(f"manifest_version: expected {MANIFEST_VERSION!r}, got {version!r}")

    workspace_id = _parse_uuid(payload.get("workspace_id"), "workspace_id", errors)

    approved_at = _parse_datetime(payload.get("approved_at"), "approved_at", errors)
    prepared_by = payload.get("prepared_by")
    approved_by = payload.get("approved_by")

    pairs: dict[UUID, PairAssertion] = {}
    raw_pairs = payload.get("pairs", payload.get("pair_decisions", []))
    if not isinstance(raw_pairs, list):
        errors.append("pairs: expected an array")
        raw_pairs = []
    for index, entry in enumerate(raw_pairs):
        label = f"pairs[{index}]"
        if not isinstance(entry, dict):
            errors.append(f"{label}: expected an object")
            continue
        pair_id = _parse_uuid(entry.get("pair_id"), f"{label}.pair_id", errors)
        job_id = _parse_uuid(entry.get("job_id"), f"{label}.job_id", errors)
        candidate_id = _parse_uuid(entry.get("candidate_id"), f"{label}.candidate_id", errors)
        raw_decision = entry.get("decision", entry.get("classification"))
        try:
            classification = PairClassification(raw_decision)
        except ValueError:
            errors.append(f"{label}.decision: unsupported value {raw_decision!r}")
            classification = PairClassification.UNRESOLVED
        hired_at = _parse_date_assertion(entry.get("hired_at", entry.get("hire_date")), f"{label}.hired_at", errors)
        if classification in REPUDIATIONS and hired_at.eligible:
            errors.append(f"{label}: a repudiated pair must not carry a confirmed hire date")
        if pair_id is None:
            continue
        if pair_id in pairs:
            errors.append(f"{label}: duplicate pair_id {pair_id}")
            continue
        pairs[pair_id] = PairAssertion(
            pair_id=pair_id,
            job_id=job_id,
            candidate_id=candidate_id,
            classification=classification,
            hired_at=hired_at,
            decided_by=entry.get("decided_by"),
            decided_at=_parse_datetime(entry.get("decided_at"), f"{label}.decided_at", errors),
            explicit=classification is not PairClassification.UNRESOLVED,
        )

    jobs: dict[UUID, JobAssertion] = {}
    raw_jobs = payload.get("jobs", [])
    if not isinstance(raw_jobs, list):
        errors.append("jobs: expected an array")
        raw_jobs = []
    for index, entry in enumerate(raw_jobs):
        label = f"jobs[{index}]"
        if not isinstance(entry, dict):
            errors.append(f"{label}: expected an object")
            continue
        job_id = _parse_uuid(entry.get("job_id"), f"{label}.job_id", errors)
        if job_id is None:
            continue
        if job_id in jobs:
            errors.append(f"{label}: duplicate job_id {job_id}")
            continue
        jobs[job_id] = JobAssertion(
            job_id=job_id,
            opened_at=_parse_date_assertion(entry.get("opened_at"), f"{label}.opened_at", errors),
            closed_at=_parse_date_assertion(entry.get("closed_at"), f"{label}.closed_at", errors),
            in_manifest=True,
        )

    claims: list[ClosureClaim] = []
    seen_claim_jobs: set[UUID] = set()
    raw_claims = payload.get("closure_claims", [])
    if not isinstance(raw_claims, list):
        errors.append("closure_claims: expected an array")
        raw_claims = []
    for index, entry in enumerate(raw_claims):
        label = f"closure_claims[{index}]"
        if not isinstance(entry, dict):
            errors.append(f"{label}: expected an object")
            continue
        job_id = _parse_uuid(entry.get("job_id"), f"{label}.job_id", errors)
        if job_id is None:
            continue
        if job_id in seen_claim_jobs:
            errors.append(f"{label}: duplicate closure claim for job {job_id}")
            continue
        seen_claim_jobs.add(job_id)
        claims.append(
            ClosureClaim(
                job_id=job_id,
                claimed_closed_at=_parse_datetime(
                    entry.get("claimed_closed_at"), f"{label}.claimed_closed_at", errors
                ),
                claim_source=str(entry.get("claim_source") or ""),
            )
        )

    return Manifest(
        manifest_version=str(version) if version is not None else "",
        workspace_id=workspace_id,  # type: ignore[arg-type]
        workspace_slug=payload.get("workspace_slug"),
        prepared_by=prepared_by if isinstance(prepared_by, str) else None,
        approved_by=approved_by if isinstance(approved_by, str) else None,
        approved_at=approved_at,
        pairs=pairs,
        jobs=jobs,
        closure_claims=tuple(claims),
        errors=tuple(sorted(errors)),
    )


def _parse_uuid(value: Any, label: str, errors: list[str]) -> UUID | None:
    if value is None:
        errors.append(f"{label}: required")
        return None
    try:
        return UUID(str(value))
    except (ValueError, AttributeError, TypeError):
        errors.append(f"{label}: invalid UUID {value!r}")
        return None


def _parse_date_assertion(value: Any, label: str, errors: list[str]) -> DateAssertion:
    """Parse either a dated-assertion object or a bare ISO string / null."""
    if value is None:
        return DateAssertion(None, None, False)
    if isinstance(value, str):
        # A bare date is an unconfirmed assertion: it carries no named source.
        return DateAssertion(_parse_datetime(value, label, errors), None, False)
    if not isinstance(value, dict):
        errors.append(f"{label}: expected an object, ISO string, or null")
        return DateAssertion(None, None, False)
    parsed = _parse_datetime(value.get("value"), f"{label}.value", errors)
    source = value.get("source")
    confirmed = bool(value.get("confirmed", False))
    if confirmed and parsed is None:
        errors.append(f"{label}: confirmed=true requires a value")
    if confirmed and not source:
        errors.append(f"{label}: confirmed=true requires a named evidence source")
    if value.get("source_kind") == "system_timestamp":
        errors.append(f"{label}: system timestamps are not admissible evidence")
    return DateAssertion(parsed, source if isinstance(source, str) else None, confirmed)


# ---------------------------------------------------------------------------
# Database-relative validation
# ---------------------------------------------------------------------------


@dataclass
class WorkspaceFacts:
    jobs: dict[UUID, Job]
    hired_pairs: dict[UUID, JobCandidate]
    job_ids: set[UUID]
    candidate_ids: set[UUID]


def load_workspace_facts(ro: ReadOnlySession, workspace_id: UUID) -> WorkspaceFacts | None:
    session = ro.session
    workspace = session.scalar(select(Workspace).where(Workspace.id == workspace_id))
    if workspace is None:
        return None
    jobs = {
        job.id: job
        for job in session.scalars(select(Job).where(Job.workspace_id == workspace_id)).all()
    }
    hired_pairs = {
        pair.id: pair
        for pair in session.scalars(
            select(JobCandidate).where(
                JobCandidate.workspace_id == workspace_id,
                JobCandidate.stage == "HIRED",
            )
        ).all()
    }
    candidate_ids = set(
        session.scalars(select(Candidate.id).where(Candidate.workspace_id == workspace_id)).all()
    )
    return WorkspaceFacts(
        jobs=jobs,
        hired_pairs=hired_pairs,
        job_ids=set(jobs),
        candidate_ids=candidate_ids,
    )


def validate_against_workspace(manifest: Manifest, facts: WorkspaceFacts) -> list[str]:
    """Return database-relative validation errors (empty means usable)."""
    errors: list[str] = []
    for pair in manifest.pairs.values():
        actual = facts.hired_pairs.get(pair.pair_id)
        if actual is None:
            errors.append(f"pair {pair.pair_id}: not a HIRED association in this workspace")
            continue
        if pair.job_id != actual.job_id or pair.candidate_id != actual.candidate_id:
            errors.append(f"pair {pair.pair_id}: job_id/candidate_id disagree with the database")
        if pair.job_id not in facts.job_ids:
            errors.append(f"pair {pair.pair_id}: job {pair.job_id} is not in this workspace")
        if pair.candidate_id not in facts.candidate_ids:
            errors.append(f"pair {pair.pair_id}: candidate {pair.candidate_id} is not in this workspace")
    for claim in manifest.closure_claims:
        if claim.job_id not in facts.job_ids:
            errors.append(f"closure claim: job {claim.job_id} is not in this workspace")
        if not claim.claim_source:
            errors.append(f"closure claim for {claim.job_id}: claim_source is required")
    for job_id in manifest.jobs:
        if job_id not in facts.job_ids:
            errors.append(f"job {job_id}: not in this workspace")
    return sorted(errors)


# ---------------------------------------------------------------------------
# Pure decision functions
# ---------------------------------------------------------------------------


def derive_hiring_outcome(pairs: list[PairAssertion]) -> HiringOutcome:
    """Derive the job-level hiring axis. Emptiness is checked first."""
    if not pairs:
        return HiringOutcome.NO_HIRE_RECORDS
    if any(pair.classification is PairClassification.CONFIRMED_HIRE for pair in pairs):
        return HiringOutcome.CONFIRMED_HIRED
    if all(pair.classification in REPUDIATIONS for pair in pairs):
        return HiringOutcome.NO_CONFIRMED_HIRE
    return HiringOutcome.UNRESOLVED


def order_key(event: JobLifecycleEvent) -> tuple[datetime, datetime, str]:
    """The single chronological ordering rule used everywhere."""
    occurred = event.occurred_at
    created = event.created_at
    if occurred.tzinfo is None:
        occurred = occurred.replace(tzinfo=timezone.utc)
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    return (occurred, created, str(event.id))


def ordered_events(events: list[JobLifecycleEvent]) -> list[JobLifecycleEvent]:
    return sorted(events, key=order_key)


def derive_current_state(events: list[JobLifecycleEvent]) -> CurrentState:
    """Latest state-affecting event wins. FILLED never changes state."""
    current = CurrentState.UNKNOWN
    for ev in ordered_events(events):
        if ev.event_type in NEUTRAL_EVENT_TYPES:
            continue
        state = STATE_EFFECT.get(ev.event_type)
        if state is not None:
            current = state
    return current


def derive_closure_history(events: list[JobLifecycleEvent]) -> ClosureHistory:
    """Closure history from CLOSED/REOPENED only, in lifecycle order."""
    seen_closed = False
    reopened_after_closed = False
    closed_again = False
    for ev in ordered_events(events):
        if ev.event_type == "CLOSED":
            if reopened_after_closed:
                closed_again = True
            seen_closed = True
        elif ev.event_type == "REOPENED" and seen_closed:
            reopened_after_closed = True
    if not seen_closed:
        return ClosureHistory.NEVER_CLOSED
    if closed_again:
        return ClosureHistory.CLOSED_AGAIN_AFTER_REOPEN
    if reopened_after_closed:
        return ClosureHistory.REOPENED_AFTER_CLOSED
    return ClosureHistory.CLOSED_WITHOUT_REOPEN


@dataclass(frozen=True)
class FillOrder:
    status: FillOrderStatus
    winner_pair_id: UUID | None
    winner_hire_date: datetime | None
    reason: str | None


def resolve_fill_order(pairs: list[PairAssertion]) -> FillOrder:
    """Earliest confirmed hire fills the job; any undated confirmed hire blocks."""
    confirmed = [p for p in pairs if p.classification is PairClassification.CONFIRMED_HIRE]
    if not confirmed:
        return FillOrder(FillOrderStatus.NO_CONFIRMED_HIRE, None, None, None)
    undated = [p for p in confirmed if not p.hired_at.eligible]
    if undated:
        return FillOrder(
            FillOrderStatus.ORDER_UNRESOLVED,
            None,
            None,
            f"{len(undated)} confirmed hire(s) have no confirmed date; fill order cannot be established",
        )
    winner = min(confirmed, key=lambda p: (p.hired_at.value, str(p.pair_id)))
    return FillOrder(FillOrderStatus.ORDER_ESTABLISHED, winner.pair_id, winner.hired_at.value, None)


@dataclass(frozen=True)
class BusinessOutcome:
    hiring: HiringOutcome
    current_state: CurrentState

    @property
    def label(self) -> str:
        if self.hiring is HiringOutcome.CONFIRMED_HIRED:
            return (
                "HIRED_AND_CLOSED"
                if self.current_state is CurrentState.CLOSED
                else "HIRED_NOT_CURRENTLY_CLOSED"
            )
        if self.hiring is HiringOutcome.NO_CONFIRMED_HIRE:
            if self.current_state is CurrentState.CLOSED:
                return "CLOSED_WITHOUT_HIRE"
            if self.current_state is CurrentState.UNKNOWN:
                return "UNRESOLVED_CLOSURE"
            return "NO_CONFIRMED_HIRE_OPEN"
        if self.hiring is HiringOutcome.NO_HIRE_RECORDS:
            if self.current_state is CurrentState.CLOSED:
                return "CLOSED_NO_HIRE_RECORDS"
            if self.current_state is CurrentState.UNKNOWN:
                return "UNRESOLVED_CLOSURE"
            return "UNRESOLVED"
        return "UNRESOLVED"


def cohort_conflict(session: Session, workspace_id: UUID, job: Job, hiring: HiringOutcome) -> dict[str, Any] | None:
    """Report-only conflict between reconciliation and the cohort allowlist.

    dataset_cohorts is consulted read-only and never modified.
    """
    if hiring is not HiringOutcome.CONFIRMED_HIRED:
        return None
    from ml_project import dataset_cohorts

    cohort = dataset_cohorts.job_cohort(job)
    if cohort is dataset_cohorts.Cohort.DASHBOARD_TEST:
        return {
            "code": "COHORT_CONFLICT",
            "job_id": str(job.id),
            "detail": (
                "reconciliation classifies this job as CONFIRMED_HIRED but "
                "dataset_cohorts classifies it as dashboard_test; reported for review only"
            ),
        }
    return None


# ---------------------------------------------------------------------------
# Reconciliation pass
# ---------------------------------------------------------------------------


def reconcile(
    *,
    ro: ReadOnlySession,
    workspace: Workspace,
    manifest: Manifest,
    facts: WorkspaceFacts,
) -> tuple[list[dict[str, Any]], dict[Any, Any], list[dict[str, Any]]]:
    """Build per-job decisions. Read-only: nothing is written."""
    session = ro.session
    events_by_job: dict[UUID, list[JobLifecycleEvent]] = {
        job_id: [] for job_id in facts.job_ids
    }
    for ev in session.scalars(
        select(JobLifecycleEvent).where(JobLifecycleEvent.workspace_id == workspace.id)
    ).all():
        if ev.job_id in events_by_job:
            events_by_job[ev.job_id].append(ev)

    hired_by_job: dict[UUID, list[JobCandidate]] = {job_id: [] for job_id in facts.job_ids}
    for pair in facts.hired_pairs.values():
        hired_by_job[pair.job_id].append(pair)

    decisions: dict[UUID, PairAssertion] = {}
    job_rows: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    for job in sorted(facts.jobs.values(), key=lambda j: (j.title.casefold(), str(j.id))):
        job_pairs: list[PairAssertion] = []
        for pair in sorted(hired_by_job[job.id], key=lambda p: str(p.id)):
            asserted = manifest.pairs.get(pair.id)
            if asserted is None or not asserted.explicit:
                resolved = PairAssertion(
                    pair_id=pair.id,
                    job_id=pair.job_id,
                    candidate_id=pair.candidate_id,
                    classification=PairClassification.UNRESOLVED,
                    hired_at=DateAssertion(None, None, False),
                    explicit=False,
                )
            else:
                resolved = asserted
            decisions[pair.id] = resolved
            job_pairs.append(resolved)

        hiring = derive_hiring_outcome(job_pairs)
        fill = resolve_fill_order(job_pairs)
        events = events_by_job[job.id]
        # Event-less jobs report UNKNOWN regardless of jobs.status. The status field
        # is a current-state indicator, not lifecycle evidence, so it may never
        # establish CURRENTLY_OPEN, CURRENTLY_CLOSED, or CURRENTLY_ON_HOLD here.
        current = derive_current_state(events)
        history = derive_closure_history(events)
        job_claims = [claim for claim in manifest.closure_claims if claim.job_id == job.id]
        outcome = BusinessOutcome(hiring, current)

        claim_rows = [
            {
                "claimed_closed_at": _iso(claim.claimed_closed_at),
                "claim_source": claim.claim_source,
                "note": "manifest assertion; never establishes current closure or history",
            }
            for claim in job_claims
        ]
        for claim in job_claims:
            if history is ClosureHistory.REOPENED_AFTER_CLOSED and claim.claimed_closed_at:
                if claim.claimed_closed_at > _latest_reopen(events):
                    warnings.append(
                        {
                            "code": "PENDING_REVIEW_MANIFEST_CLOSURE_AFTER_REOPEN",
                            "job_id": str(job.id),
                            "detail": (
                                "manifest asserts a closure after the latest recorded reopen; "
                                "a lifecycle CLOSED event is required to confirm current closure"
                            ),
                        }
                    )

        conflict = cohort_conflict(session, workspace.id, job, hiring)
        if conflict is not None:
            warnings.append(conflict)

        if job.status == "CLOSED" and current is not CurrentState.CLOSED:
            warnings.append(
                {
                    "code": "STATUS_CLOSURE_DISAGREEMENT",
                    "job_id": str(job.id),
                    "detail": "jobs.status is CLOSED but lifecycle events do not support current closure",
                }
            )

        job_rows.append(
            {
                "job_id": str(job.id),
                "title": job.title,
                "legacy_job_id": job.legacy_job_id,
                "jobs_status": job.status,
                "in_manifest": job.id in manifest.jobs,
                "hiring_outcome": hiring.value,
                "hired_association_count": len(job_pairs),
                "pair_decisions": [
                    {
                        "pair_id": str(p.pair_id),
                        "candidate_id": str(p.candidate_id),
                        "classification": p.classification.value,
                        "hire_date": _iso(p.hired_at.value),
                        "hire_date_eligible": p.hired_at.eligible,
                        "explicit": p.explicit,
                    }
                    for p in job_pairs
                ],
                "fill_order": {
                    "status": fill.status.value,
                    "winner_pair_id": str(fill.winner_pair_id) if fill.winner_pair_id else None,
                    "winner_hire_date": _iso(fill.winner_hire_date),
                    "reason": fill.reason,
                },
                "lifecycle": {
                    "current_state": current.value,
                    "closure_history": history.value,
                    "ordering": "(occurred_at, created_at, id)",
                    "events": [
                        {
                            "id": str(ev.id),
                            "event_type": ev.event_type,
                            "occurred_at": _iso(ev.occurred_at),
                            "created_at": _iso(ev.created_at),
                            "source": ev.source,
                        }
                        for ev in ordered_events(events)
                    ],
                },
                "manifest_closure_claims": claim_rows,
                "outcome_label": outcome.label,
            }
        )

    return job_rows, decisions, sorted(warnings, key=lambda w: (w["code"], w.get("job_id") or ""))


def _latest_reopen(events: list[JobLifecycleEvent]) -> datetime:
    candidates = [order_key(ev)[0] for ev in events if ev.event_type == "REOPENED"]
    return max(candidates) if candidates else datetime.min.replace(tzinfo=timezone.utc)


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def stderr(message: str) -> None:
    print(message, file=sys.stderr)
