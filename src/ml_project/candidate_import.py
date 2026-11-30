"""Shared, workspace-scoped candidate CSV import and execution helpers."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from ml_project.audit import record_audit_event
from ml_project.job_lifecycle import record_stage_transition
from ml_project.models import Candidate, CandidateSkill, CandidateSource, Job, JobCandidate, User

MAX_IMPORT_ROWS = 2_000
MAX_FIELD_LENGTH = 50_000
EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
URL_RE = re.compile(r"^https?://[^\s]+$")

FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "full_name": ("full_name", "name", "candidate_name", "candidate", "full name"),
    "email": ("email", "email_address", "email address"),
    "phone": ("phone", "phone_number", "phone number"),
    "current_title": ("current_title", "title", "job_title", "current job title"),
    "summary": ("summary", "professional_summary", "profile_summary", "bio"),
    "experience_years": ("experience_years", "experience", "years_of_experience", "years experience"),
    "location": ("location", "city", "current_location"),
    "skills": ("skills", "technical_skills", "skill_set"),
    "linkedin_url": ("linkedin_url", "linkedin", "linkedin profile", "profile_url"),
}


@dataclass
class ImportRow:
    row_number: int
    full_name: str
    email: str
    current_title: str | None
    summary: str
    experience_years: int | None
    location: str | None
    skills: list[str]
    linkedin_url: str | None
    errors: list[str]
    duplicate: bool = False
    existing_candidate_id: UUID | None = None
    already_assigned: bool = False


def _normalise_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().casefold()).strip("_")


def _decode_csv(content: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise HTTPException(status_code=400, detail="CSV encoding is not supported. Use UTF-8 or Windows-1252.")


def _split_skills(value: str) -> list[str]:
    seen: set[str] = set()
    skills: list[str] = []
    for item in re.split(r"[,;|]", value):
        cleaned = item.strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            skills.append(cleaned)
            seen.add(key)
    return skills


def resolve_mapping(headers: list[str], requested: dict[str, str] | None = None) -> dict[str, str]:
    by_normalised = {_normalise_header(header): header for header in headers}
    mapping: dict[str, str] = {}
    for field, aliases in FIELD_ALIASES.items():
        if requested and requested.get(field):
            source = requested[field]
            if source not in headers:
                raise HTTPException(status_code=400, detail=f"Column mapping for {field} is not present in the CSV.")
            mapping[field] = source
            continue
        for alias in aliases:
            source = by_normalised.get(_normalise_header(alias))
            if source:
                mapping[field] = source
                break
    return mapping


def parse_candidate_csv(
    content: bytes,
    *,
    requested_mapping: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str], list[ImportRow]]:
    if not content:
        raise HTTPException(status_code=400, detail="The CSV file is empty.")
    try:
        reader = csv.DictReader(io.StringIO(_decode_csv(content), newline=""), strict=True)
    except csv.Error as exc:
        raise HTTPException(status_code=400, detail="The CSV file could not be read.") from exc
    headers = reader.fieldnames or []
    if not headers:
        raise HTTPException(status_code=400, detail="The CSV file must include a header row.")
    mapping = resolve_mapping(headers, requested_mapping)
    missing = [field for field in ("full_name", "email", "summary") if field not in mapping]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Map required columns before importing: {', '.join(missing)}.",
        )

    rows: list[ImportRow] = []
    seen_emails: set[str] = set()
    try:
        raw_rows = list(reader)
    except csv.Error as exc:
        raise HTTPException(status_code=400, detail="The CSV file could not be read.") from exc
    for row_number, raw in enumerate(raw_rows, start=2):
        if len(rows) >= MAX_IMPORT_ROWS:
            raise HTTPException(status_code=400, detail=f"CSV files are limited to {MAX_IMPORT_ROWS} rows.")
        values = {key: (value or "").strip() for key, value in raw.items() if key is not None}
        if not any(values.values()):
            continue
        def get(field: str, row_values: dict[str, str] = values) -> str:
            return row_values.get(mapping.get(field, ""), "").strip()

        email = get("email").casefold()
        errors: list[str] = []
        if None in raw:
            errors.append("This row contains more values than the header.")
        full_name = get("full_name")
        summary = get("summary")
        if not full_name:
            errors.append("Full name is required.")
        if not email or not EMAIL_RE.fullmatch(email):
            errors.append("A valid email address is required.")
        if not summary:
            errors.append("Summary is required.")
        if any(len(value) > MAX_FIELD_LENGTH for value in values.values()):
            errors.append("A field exceeds the maximum supported length.")

        experience_text = get("experience_years")
        experience: int | None = None
        if experience_text:
            try:
                experience = int(experience_text)
                if experience < 0:
                    raise ValueError
            except ValueError:
                errors.append("Experience must be a non-negative whole number.")

        linkedin_url = get("linkedin_url") or None
        if linkedin_url and not URL_RE.fullmatch(linkedin_url):
            errors.append("LinkedIn URL must start with http:// or https://.")

        duplicate = bool(email and email in seen_emails)
        if duplicate:
            errors.append("Duplicate email in this CSV.")
        if email:
            seen_emails.add(email)
        rows.append(
            ImportRow(
                row_number=row_number,
                full_name=full_name,
                email=email,
                current_title=get("current_title") or None,
                summary=summary,
                experience_years=experience,
                location=get("location") or None,
                skills=_split_skills(get("skills")),
                linkedin_url=linkedin_url,
                errors=errors,
                duplicate=duplicate,
            )
        )
    if not rows:
        raise HTTPException(status_code=400, detail="The CSV file contains no data rows.")
    return headers, mapping, rows


def annotate_existing(
    session: Session,
    workspace_id: UUID,
    rows: list[ImportRow],
    job_id: UUID | None,
) -> None:
    emails = {row.email for row in rows if row.email and not row.errors}
    candidates = session.scalars(
        select(Candidate)
        .options(selectinload(Candidate.skills), selectinload(Candidate.sources))
        .where(Candidate.workspace_id == workspace_id, Candidate.email.in_(emails))
    ).all() if emails else []
    by_email = {candidate.email.casefold(): candidate for candidate in candidates if candidate.email}
    assigned: set[UUID] = set()
    if job_id:
        assigned = set(
            session.scalars(
                select(JobCandidate.candidate_id).where(
                    JobCandidate.workspace_id == workspace_id,
                    JobCandidate.job_id == job_id,
                    JobCandidate.candidate_id.in_([candidate.id for candidate in candidates]),
                    JobCandidate.removed_at.is_(None),
                )
            ).all()
        )
    for row in rows:
        candidate = by_email.get(row.email)
        if candidate:
            row.existing_candidate_id = candidate.id
            row.already_assigned = candidate.id in assigned


def summary_for(rows: list[ImportRow], *, job_id: UUID | None) -> dict[str, int]:
    valid = [row for row in rows if not row.errors]
    existing = [row for row in valid if row.existing_candidate_id]
    return {
        "total_rows": len(rows),
        "valid_rows": len(valid),
        "invalid_rows": len(rows) - len(valid),
        "duplicate_rows": sum(row.duplicate for row in rows),
        "new_candidates": sum(not row.existing_candidate_id for row in valid),
        "existing_candidates": len(existing),
        "new_assignments": sum(bool(job_id and not row.already_assigned) for row in existing)
        + sum(bool(job_id) for row in valid if not row.existing_candidate_id),
        "already_assigned": sum(row.already_assigned for row in rows),
    }


def execute_import(
    session: Session,
    *,
    workspace_id: UUID,
    user: User,
    rows: list[ImportRow],
    job_id: UUID | None,
) -> dict[str, Any]:
    if job_id is not None:
        job = session.scalar(select(Job).where(Job.id == job_id, Job.workspace_id == workspace_id))
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found in workspace.")
    annotate_existing(session, workspace_id, rows, job_id)
    imported = 0
    assigned = 0
    skipped_existing = 0
    skipped_assigned = 0
    import_timestamp = datetime.now(timezone.utc)
    results: list[dict[str, Any]] = []
    try:
        for row in rows:
            if row.errors:
                results.append({"row_number": row.row_number, "status": "rejected", "errors": row.errors})
                continue
            candidate: Candidate | None = None
            if row.existing_candidate_id:
                candidate = session.scalar(
                    select(Candidate).where(
                        Candidate.id == row.existing_candidate_id,
                        Candidate.workspace_id == workspace_id,
                    )
                )
                skipped_existing += 1
            else:
                candidate = Candidate(
                    workspace_id=workspace_id,
                    created_by_id=user.id,
                    full_name=row.full_name,
                    email=row.email,
                    current_title=row.current_title,
                    summary=row.summary,
                    experience_years=row.experience_years,
                    location=row.location,
                )
                session.add(candidate)
                session.flush()
                for skill in row.skills:
                    session.add(CandidateSkill(candidate_id=candidate.id, name=skill, normalized_name=skill.casefold()))
                if row.linkedin_url:
                    session.add(
                        CandidateSource(
                            candidate_id=candidate.id,
                            provider="csv_import",
                            source_url=row.linkedin_url,
                            authorized_basis="CSV uploaded by workspace member",
                        )
                    )
                imported += 1
            if job_id and candidate is not None:
                existing_assignment = session.scalar(
                    select(JobCandidate).where(
                        JobCandidate.workspace_id == workspace_id,
                        JobCandidate.job_id == job_id,
                        JobCandidate.candidate_id == candidate.id,
                    )
                )
                if existing_assignment is not None and existing_assignment.removed_at is None:
                    skipped_assigned += 1
                    results.append({"row_number": row.row_number, "status": "already_assigned", "candidate_id": str(candidate.id)})
                elif existing_assignment is not None:
                    previous_stage = existing_assignment.stage
                    existing_assignment.removed_at = None
                    existing_assignment.removed_by_id = None
                    existing_assignment.stage = "SOURCED"
                    record_stage_transition(
                        session,
                        workspace_id=workspace_id,
                        job_id=job_id,
                        candidate_id=candidate.id,
                        from_stage=previous_stage,
                        to_stage="SOURCED",
                        actor_id=user.id,
                        source="import",
                        occurred_at=import_timestamp,
                        metadata={"operation": "candidate_csv_import_reassignment"},
                    )
                    assigned += 1
                    results.append({"row_number": row.row_number, "status": "assigned", "candidate_id": str(candidate.id)})
                else:
                    session.add(JobCandidate(
                        workspace_id=workspace_id,
                        job_id=job_id,
                        candidate_id=candidate.id,
                        created_by_id=user.id,
                    ))
                    record_stage_transition(
                        session,
                        workspace_id=workspace_id,
                        job_id=job_id,
                        candidate_id=candidate.id,
                        from_stage=None,
                        to_stage="SOURCED",
                        actor_id=user.id,
                        source="import",
                        occurred_at=import_timestamp,
                        metadata={"operation": "candidate_csv_import"},
                    )
                    assigned += 1
                    results.append({"row_number": row.row_number, "status": "assigned", "candidate_id": str(candidate.id)})
            else:
                results.append({
                    "row_number": row.row_number,
                    "status": "existing" if row.existing_candidate_id else "created",
                    "candidate_id": str(candidate.id) if candidate else None,
                })
        session.flush()
        record_audit_event(
            session,
            workspace_id=workspace_id,
            actor_id=user.id,
            action="import.candidates_completed",
            entity_type="job" if job_id else "candidate",
            entity_id=job_id,
            details={"created": imported, "assigned": assigned, "existing": skipped_existing, "already_assigned": skipped_assigned},
        )
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(status_code=409, detail="The import conflicted with an existing candidate or assignment. No changes were saved.") from None
    except SQLAlchemyError:
        session.rollback()
        raise HTTPException(status_code=500, detail="The candidate import could not be completed. No changes were saved.") from None
    return {
        "summary": {
            "created_candidates": imported,
            "existing_candidates": skipped_existing,
            "new_assignments": assigned,
            "already_assigned": skipped_assigned,
        },
        "rows": results,
    }


def parse_mapping(value: str | None) -> dict[str, str] | None:
    if not value:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Column mapping must be valid JSON.") from exc
    if not isinstance(parsed, dict) or not all(isinstance(key, str) and isinstance(item, str) for key, item in parsed.items()):
        raise HTTPException(status_code=400, detail="Column mapping has an invalid shape.")
    return parsed
