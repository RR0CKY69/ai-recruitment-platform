"""Cohort-level dataset readiness reporting (Phase 1.10, Task 3).

Splits the canonical verified-label dataset and database associations into
three cohorts and reports per-cohort metrics. Test-cohort pairs are flagged
so supervised training exports can exclude them without touching normal
application behavior.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from ml_project.dataset_cohorts import (
    DASHBOARD_TEST_RECORDS,
    Cohort,
    association_cohort_from_uuids,
    candidate_cohort,
    job_cohort,
)
from ml_project.models import Candidate, EvaluationLabel, Job, JobCandidate

COHORT_KEYS = [c.value for c in Cohort]


def _empty_cohort_metrics() -> dict[str, object]:
    return {
        "unique_pairs": 0,
        "label_distribution": {"0": 0, "1": 0, "2": 0},
        "jobs_represented": 0,
        "complete_job_groups": 0,
        "pending_evaluations": 0,
        "conflicts": 0,
        "unmapped_records": 0,
    }


def cohort_metrics(canonical, report, session: Session) -> dict[str, object]:
    """Compute per-cohort metrics from the canonical dataset + DB counts.

    ``canonical`` is the reconcile() output frame; ``report`` is its
    ReconciliationReport. Conflicts are counted per-cohort via the DB (the
    canonical frame excludes conflicted pairs by design).
    """
    # Per-cohort complete job groups / pending / conflicts from the DB.
    pairs = session.execute(
        select(
            JobCandidate.id,
            JobCandidate.job_id,
            Job.legacy_job_id,
            Candidate.id,
            Candidate.legacy_candidate_id,
            EvaluationLabel.id,
            EvaluationLabel.review_status,
            EvaluationLabel.relevance_label,
        )
        .join(Job, JobCandidate.job_id == Job.id)
        .join(Candidate, JobCandidate.candidate_id == Candidate.id)
        .outerjoin(EvaluationLabel, EvaluationLabel.job_candidate_id == JobCandidate.id)
    ).all()

    metrics: dict[str, dict[str, object]] = {key: _empty_cohort_metrics() for key in COHORT_KEYS}
    jobs_seen: dict[str, set[str]] = {key: set() for key in COHORT_KEYS}
    job_group_pairs: dict[str, dict[str, list[bool]]] = {key: {} for key in COHORT_KEYS}

    def bucket(job_uuid, job_legacy, cand_uuid, cand_legacy, association_uuid):
        return association_cohort_from_uuids(
            association_id=association_uuid,
            job_uuid=job_uuid,
            candidate_uuid=cand_uuid,
            job_legacy_id=job_legacy,
            candidate_legacy_id=cand_legacy,
        ).value

    for row in pairs:
        (
            association_id, job_uuid, job_legacy,
            cand_uuid, cand_legacy,
            label_id, review_status, label_value,
        ) = row
        cohort = bucket(job_uuid, job_legacy, cand_uuid, cand_legacy, association_id)
        metrics[cohort]["unique_pairs"] += 1
        if job_legacy:
            jobs_seen[cohort].add(str(job_legacy))
        else:
            jobs_seen[cohort].add(str(job_uuid))
        if label_id is None:
            metrics[cohort]["pending_evaluations"] += 1
        elif review_status == "REVIEWED":
            metrics[cohort]["label_distribution"][str(int(label_value))] += 1
        job_group_pairs[cohort].setdefault(str(job_uuid), []).append(label_id is not None)

    # Conflict counts from the report, attributed by cohort using DB lookups.
    conflict_pairs = [i for i in report.issues if i.kind == "conflict"]
    if conflict_pairs:
        lookup = {
            (job.legacy_job_id or str(job.id), cand.legacy_candidate_id or str(cand.id)): (
                bucket(job.id, job.legacy_job_id, cand.id, cand.legacy_candidate_id, assoc.id)
            )
            for assoc, job, cand in session.execute(
                select(JobCandidate, Job, Candidate)
                .join(Job, JobCandidate.job_id == Job.id)
                .join(Candidate, JobCandidate.candidate_id == Candidate.id)
            ).all()
        }
        for issue in conflict_pairs:
            cohort_key = lookup.get((issue.job_id, issue.candidate_id), "production_collection")
            metrics[cohort_key]["conflicts"] += 1
        for issue in report.issues:
            if issue.kind == "unmapped":
                metrics[issue.job_id if issue.job_id in COHORT_KEYS else "production_collection"][
                    "unmapped_records"
                ] += 1

    for cohort_key in COHORT_KEYS:
        metrics[cohort_key]["jobs_represented"] = len(jobs_seen[cohort_key])
        metrics[cohort_key]["complete_job_groups"] = sum(
            all(reviewed) for reviewed in job_group_pairs[cohort_key].values()
        )

    result = {"cohorts": metrics}
    result["test_pair_excluded_from_training"] = (
        metrics["dashboard_test"]["unique_pairs"]
        == len(DASHBOARD_TEST_RECORDS["job_candidates"])
    )
    return result
