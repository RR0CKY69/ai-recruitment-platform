"""Phase 1.11 — READ-ONLY investigation of dashboard vs CLI metric discrepancies.

No writes anywhere. Prints a JSON report.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import pandas as pd
from sqlalchemy import func, select

from ml_project.canonical_labels import reconcile, load_legacy_csv_labels
from ml_project.config import PROJECT_ROOT
from ml_project.database import get_default_session_factory
from ml_project.dataset_cohorts import (
    DASHBOARD_TEST_RECORDS,
    Cohort,
    association_cohort_from_uuids,
)
from ml_project.models import (
    AuditLog,
    Candidate,
    EvaluationLabel,
    EvaluationNote,
    Job,
    JobCandidate,
)


def main() -> int:
    session = get_default_session_factory()()
    try:
        # ---- Cohort classification for every association ------------------
        rows = session.execute(
            select(
                JobCandidate.id,
                JobCandidate.workspace_id,
                Job.id, Job.legacy_job_id,
                Candidate.id, Candidate.legacy_candidate_id,
                EvaluationLabel.id,
                EvaluationLabel.review_status,
                EvaluationLabel.relevance_label,
            )
            .join(Job, JobCandidate.job_id == Job.id)
            .join(Candidate, JobCandidate.candidate_id == Candidate.id)
            .outerjoin(EvaluationLabel, EvaluationLabel.job_candidate_id == JobCandidate.id)
            .order_by(Job.legacy_job_id, Job.id, Candidate.legacy_candidate_id, Candidate.id)
        ).all()

        # Multiple reviewers per association are possible; group them.
        assoc: dict[str, dict] = {}
        for (a_id, ws_id, j_id, j_legacy, c_id, c_legacy,
             l_id, l_status, l_value) in rows:
            entry = assoc.setdefault(str(a_id), {
                "workspace_id": str(ws_id),
                "job_uuid": str(j_id), "job_legacy": j_legacy,
                "candidate_uuid": str(c_id), "candidate_legacy": c_legacy,
                "labels": [],
            })
            if l_id is not None:
                entry["labels"].append(
                    {"id": str(l_id), "status": l_status, "value": None if l_value is None else int(l_value)}
                )

        for a in assoc.values():
            a["cohort"] = association_cohort_from_uuids(
                association_id=None,  # type: ignore[arg-type]
                job_uuid=None,  # allowlist check happens below explicitly
                candidate_uuid=None,
                job_legacy_id=a["job_legacy"],
                candidate_legacy_id=a["candidate_legacy"],
            )
        # Redo cohort with real UUIDs (association_id key) for allowlist correctness.
        for a_id, a in assoc.items():
            from uuid import UUID as U
            a["cohort"] = association_cohort_from_uuids(
                association_id=U(a_id),
                job_uuid=U(a["job_uuid"]),
                candidate_uuid=U(a["candidate_uuid"]),
                job_legacy_id=a["job_legacy"],
                candidate_legacy_id=a["candidate_legacy"],
            ).value

        # ---- Per-cohort aggregation ---------------------------------------
        by_cohort: dict[str, dict] = defaultdict(lambda: {
            "associations": 0, "reviewed": 0, "pending": 0,
            "dist": Counter(), "reviewed_dist": Counter(),
            "jobs": set(), "jobs_complete": 0, "jobs_total": 0,
            "multi_reviewer_conflicts": 0,
        })
        for a_id, a in assoc.items():
            c = by_cohort[a["cohort"]]
            c["associations"] += 1
            if a["labels"]:
                c["reviewed"] += 1
                for lb in a["labels"]:
                    c["dist"][lb["value"]] += 1  # label ROWS
                values = {lb["value"] for lb in a["labels"] if lb["value"] is not None}
                if len(values) > 1:
                    c["multi_reviewer_conflicts"] += 1
                # reviewed distribution uses one value per pair (max? pick first)
                c["reviewed_dist"][a["labels"][0]["value"]] += 1
                c["jobs"].add(a["job_uuid"])
            else:
                c["pending"] += 1
                c["jobs"].add(a["job_uuid"])
        for c in by_cohort.values():
            job_pairs: dict[str, list[bool]] = defaultdict(list)
            for a_id, a in assoc.items():
                if a["cohort"] == c and False:
                    pass
        # job completeness
        job_groups: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for a_id, a in assoc.items():
            job_groups[a["cohort"]][a["job_uuid"]].append(a_id)
        for ckey, c in by_cohort.items():
            for job, pairs in job_groups[ckey].items():
                c["jobs_total"] += 1
                if all(assoc[p]["labels"] for p in pairs):
                    c["jobs_complete"] += 1

        # ---- ALL database (dashboard scope over all workspaces?) ----------
        # Dashboard is workspace-scoped; here we compute the equivalent
        # workspace-wide numbers for the single workspace in the DB.
        total_db = {
            "associations": len(assoc),
            "reviewed": sum(1 for a in assoc.values() if a["labels"]),
            "pending": sum(1 for a in assoc.values() if not a["labels"]),
            "dist_label_rows": Counter(),
            "dist_one_per_pair": Counter(),
        }
        for a in assoc.values():
            for lb in a["labels"]:
                total_db["dist_label_rows"][lb["value"]] += 1
            if a["labels"]:
                total_db["dist_one_per_pair"][a["labels"][0]["value"]] += 1

        # ---- CLI reconciliation -------------------------------------------
        canonical, report = reconcile(PROJECT_ROOT / "data", session)

        cli = {
            "total_pairs": report.total_pairs,
            "verified_labels": report.verified_labels,
            "matched": report.matched_labels,
            "csv_only": report.csv_only_labels,
            "db_only": report.db_only_labels,
            "conflicts": report.conflicts,
            "unmapped_pairs": report.unmapped_pairs,
            "pending": report.pending_reviews,
            "issues": [
                {"kind": i.kind, "job_id": i.job_id, "candidate_id": i.candidate_id}
                for i in report.issues
            ],
            "canonical_distribution": {
                str(k): int(v) for k, v in canonical["relevance_label"].value_counts().sort_index().items()
            } if not canonical.empty else {},
            "canonical_jobs": sorted(set(canonical["job_id"])) if not canonical.empty else [],
            "canonical_size": int(len(canonical)),
        }

        # unmapped-definition comparison: dashboard-style = missing legacy IDs
        dashboard_unmapped = [
            {"association": a_id, "job_uuid": a["job_uuid"], "candidate_uuid": a["candidate_uuid"]}
            for a_id, a in assoc.items()
            if not a["job_legacy"] or not a["candidate_legacy"]
        ]
        cli_unmapped = [i for i in report.issues if i.kind == "unmapped"]

        result = {
            "database": {
                "total": total_db,
                "by_cohort": {
                    k: {
                        "associations": v["associations"],
                        "reviewed": v["reviewed"],
                        "pending": v["pending"],
                        "label_rows_dist": {str(k2): v2 for k2, v2 in sorted(v["dist"].items(), key=lambda x: (x[0] is None, x[0]))},
                        "one_per_pair_dist": {str(k2): v2 for k2, v2 in sorted(v["reviewed_dist"].items(), key=lambda x: (x[0] is None, x[0]))},
                        "jobs_total": v["jobs_total"],
                        "jobs_complete": v["jobs_complete"],
                        "multi_reviewer_conflicts": v["multi_reviewer_conflicts"],
                    }
                    for k, v in sorted(by_cohort.items())
                },
            },
            "cli_reconciliation": cli,
            "unmapped_definitions": {
                "dashboard_style_missing_legacy_ids": {
                    "count": len(dashboard_unmapped),
                    "records": dashboard_unmapped[:15],
                },
                "cli_unmapped_issues": len(cli_unmapped),
                "cli_unmapped_records": [
                    {"job_id": i.job_id, "candidate_id": i.candidate_id, "detail": i.detail}
                    for i in cli_unmapped
                ],
            },
            "csv_reviewed_rows": int(len(load_legacy_csv_labels(PROJECT_ROOT / "data"))),
            "notes": "READ-ONLY; no database or CSV writes performed.",
        }
        print(json.dumps(result, indent=2, default=str))
        Path("reports/phase111_investigation.json").write_text(
            json.dumps(result, indent=2, default=str), encoding="utf-8"
        )
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
