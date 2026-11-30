"""Dataset cohort identification (Phase 1.10).

Separates original recruitment CSV dataset records from manually created
dashboard test records and future production collection.

Design rules:
- Cohorts are identified by explicit provenance (a fixed, auditable UUID
  allowlist for known test records), never by job titles, candidate names,
  or creation dates.
- No legacy ID mapping => future production collection by default; the test
  allowlist takes precedence so test records can never leak back into the
  original dataset or into a training export.
- Nothing here deletes, modifies, or hides records; it is classification
  only. Application behavior (API, dashboards) is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from uuid import UUID

from sqlalchemy.orm import Session

from ml_project.models import Candidate, Job, JobCandidate


class Cohort(str, Enum):
    ORIGINAL_DATASET = "original_dataset"
    DASHBOARD_TEST = "dashboard_test"
    PRODUCTION_COLLECTION = "production_collection"


# Explicit provenance allowlist for known dashboard test records, captured
# during the Phase 1.10 audit (see docs/ML_PHASE_1_10_DATASET_COHORT_REPORT.md).
# Records are identified by database UUID, never by title or name.
DASHBOARD_TEST_RECORDS = {
    "jobs": {
        UUID("21f410a9-487e-43dd-84f0-c99ac0b5e29f"),  # Full Stack Software Engineer (test)
    },
    "candidates": {
        UUID("a6394dda-c6cf-4233-97b0-6d66423abbcf"),  # Muhammad Salman Azhar (test)
    },
    "job_candidates": {
        UUID("07adbfcd-f3ed-4679-a33f-6470a0d98f5a"),  # the single test pair
    },
}


@dataclass(frozen=True)
class RecordIdentity:
    """Identity of one database record for cohort classification."""

    job_uuid: UUID | None
    candidate_uuid: UUID | None
    has_legacy_mapping: bool


def classify_record(identity: RecordIdentity) -> Cohort:
    """Return the cohort for one identity.

    Test allowlist wins first; then explicit legacy mapping means original
    dataset; everything else is production collection.
    """
    if identity.job_uuid in DASHBOARD_TEST_RECORDS["jobs"] or (
        identity.candidate_uuid in DASHBOARD_TEST_RECORDS["candidates"]
    ):
        return Cohort.DASHBOARD_TEST
    if identity.has_legacy_mapping:
        return Cohort.ORIGINAL_DATASET
    return Cohort.PRODUCTION_COLLECTION


def job_cohort(job: Job) -> Cohort:
    return classify_record(
        RecordIdentity(
            job_uuid=job.id,
            candidate_uuid=None,
            has_legacy_mapping=bool(job.legacy_job_id),
        )
    )


def candidate_cohort(candidate: Candidate) -> Cohort:
    return classify_record(
        RecordIdentity(
            job_uuid=None,
            candidate_uuid=candidate.id,
            has_legacy_mapping=bool(candidate.legacy_candidate_id),
        )
    )


def association_cohort(session: Session, association: JobCandidate) -> Cohort:
    """Classify one JobCandidate association.

    The association's own UUID allowlist is checked first so a single test
    pair is identified even if only one of its entities is allowlisted.
    """
    if association.id in DASHBOARD_TEST_RECORDS["job_candidates"]:
        return Cohort.DASHBOARD_TEST
    job = association.job or session.get(Job, association.job_id)
    candidate = association.candidate or session.get(Candidate, association.candidate_id)
    if job is not None and str(job.id) in {str(u) for u in DASHBOARD_TEST_RECORDS["jobs"]}:
        return Cohort.DASHBOARD_TEST
    if candidate is not None and str(candidate.id) in {
        str(u) for u in DASHBOARD_TEST_RECORDS["candidates"]
    }:
        return Cohort.DASHBOARD_TEST
    if job is not None and job.legacy_job_id and candidate is not None and candidate.legacy_candidate_id:
        return Cohort.ORIGINAL_DATASET
    return Cohort.PRODUCTION_COLLECTION


def association_cohort_from_uuids(
    association_id: UUID,
    job_uuid: UUID | None = None,
    candidate_uuid: UUID | None = None,
    job_legacy_id: str | None = None,
    candidate_legacy_id: str | None = None,
) -> Cohort:
    """Classify without ORM entities (useful for raw query aggregations)."""
    if association_id in DASHBOARD_TEST_RECORDS["job_candidates"]:
        return Cohort.DASHBOARD_TEST
    if job_uuid is not None and job_uuid in DASHBOARD_TEST_RECORDS["jobs"]:
        return Cohort.DASHBOARD_TEST
    if candidate_uuid is not None and candidate_uuid in DASHBOARD_TEST_RECORDS["candidates"]:
        return Cohort.DASHBOARD_TEST
    if job_legacy_id and candidate_legacy_id:
        return Cohort.ORIGINAL_DATASET
    return Cohort.PRODUCTION_COLLECTION
