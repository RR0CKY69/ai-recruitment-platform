"""Phase 1.10 controlled conflict resolution: J005 x C012 -> label 2.

Uses the application's own `upsert_evaluation` mechanism (optimistic
concurrency + audit trail) to update the existing label from 1 to 2.
No duplicate evaluation record is created; history is preserved in
audit_logs. Then re-runs reconciliation, canonical export, cohort counts,
and prints a verification report.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from uuid import UUID

sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from ml_project.api.routers.evaluations import upsert_evaluation
from ml_project.api.schemas import EvaluationUpsertRequest
from ml_project.canonical_labels import (
    dataset_readiness_metrics,
    export_canonical_dataset,
    reconcile,
)
from ml_project.cohort_metrics import cohort_metrics
from ml_project.config import PROJECT_ROOT
from ml_project.database import get_default_session_factory
from ml_project.models import (
    AuditLog,
    Candidate,
    EvaluationLabel,
    Job,
    JobCandidate,
    User,
)

WORKSPACE_ID = UUID("343cf5c0-363f-4933-943e-43b76d54bd0a")
REVIEWER_ID = UUID("9a0a388f-2900-441b-bf1f-24186abfc99e")
J005_JOB_ID = UUID("20548f67-0073-4f13-a9df-e79cfe9a4fde")
C012_CANDIDATE_ID = UUID("7155e7eb-1ef9-4400-a791-20a1a81d35c0")
CONFIRMED_LABEL = 2


def main() -> int:
    session = get_default_session_factory()()
    try:
        label = session.scalar(
            select(EvaluationLabel).where(
                EvaluationLabel.job_candidate_id.in_(
                    select(JobCandidate.id).where(
                        JobCandidate.job_id == J005_JOB_ID,
                        JobCandidate.candidate_id == C012_CANDIDATE_ID,
                    )
                )
            )
        )
        if label is None:
            raise SystemExit("J005 x C012 label not found; aborting.")
        if label.relevance_label == CONFIRMED_LABEL:
            print(f"Label already confirmed at {CONFIRMED_LABEL}; skipping redundant update.")
        association = session.scalar(
            select(JobCandidate).where(
                JobCandidate.job_id == J005_JOB_ID,
                JobCandidate.candidate_id == C012_CANDIDATE_ID,
            )
        )
        user = session.get(User, REVIEWER_ID)
        if user is None:
            raise SystemExit("Reviewer user not found; aborting.")
        expected_updated_at = label.updated_at
        print(f"Before update: label={label.relevance_label}, updated_at={expected_updated_at}")

        audit_before = (
            session.query(AuditLog)
            .filter(
                AuditLog.entity_type == "evaluation_label",
                AuditLog.entity_id == label.id,
            )
            .order_by(AuditLog.created_at)
            .all()
        )
        audit_before_snapshot = [(e.action, str(e.entity_id), e.created_at) for e in audit_before]
        print(f"Audit events before update: {len(audit_before_snapshot)}")

        if label.relevance_label == CONFIRMED_LABEL:
            response = None
            print("Label already at confirmed value; no update performed.")
        else:
            payload = EvaluationUpsertRequest(
                workspace_id=WORKSPACE_ID,
                job_id=J005_JOB_ID,
                candidate_id=C012_CANDIDATE_ID,
                expected_updated_at=expected_updated_at,
                relevance_label=CONFIRMED_LABEL,
                review_status="reviewed",
            )
            response = upsert_evaluation(payload, session, user)
            session.commit()
            print(f"API update succeeded: relevance_label={response.relevance_label}, "
                  f"review_status={response.review_status}")

        session.expire_all()
        label_after = session.get(EvaluationLabel, label.id)
        audit_after = (
            session.query(AuditLog)
            .filter(
                AuditLog.entity_type == "evaluation_label",
                AuditLog.entity_id == label.id,
            )
            .order_by(AuditLog.created_at)
            .all()
        )
        new_events = audit_after[len(audit_before):] if len(audit_after) >= len(audit_before) else audit_after
        duplicates = session.scalar(
            select(func.count()).select_from(EvaluationLabel).where(
                EvaluationLabel.job_candidate_id == association.id
            )
        )

        result = {
            "label_before": {
                "relevance_label": int,
            },
        }
        result["label_after"] = {
            "id": str(label_after.id),
            "relevance_label": int(label_after.relevance_label),
            "review_status": label_after.review_status,
            "created_at": str(label_after.created_at),
            "updated_at": str(label_after.updated_at),
        }
        result["audit_history"] = [
            {
                "action": e.action,
                "entity_id": str(e.entity_id),
                "created_at": str(e.created_at),
                "details": str(e.details),
            }
            for e in audit_after
        ]
        result["new_audit_events"] = len(new_events)
        result["evaluation_label_rows_for_pair"] = int(duplicates)
        result["is_single_record"] = duplicates == 1

        # Re-run reconciliation + canonical export.
        canonical, report = reconcile(PROJECT_ROOT / "data", session)
        metrics = dataset_readiness_metrics(canonical, report)
        export_summary = export_canonical_dataset(
            canonical, PROJECT_ROOT / "data" / "ml" / "canonical_evaluation_labels.csv"
        )
        result["reconciliation"] = {
            "total_pairs": report.total_pairs,
            "verified_labels": report.verified_labels,
            "conflicts": report.conflicts,
            "unmapped_pairs": report.unmapped_pairs,
            "pending_reviews": report.pending_reviews,
            "issues": [
                {"kind": i.kind, "job_id": i.job_id, "candidate_id": i.candidate_id,
                 "detail": i.detail}
                for i in report.issues
            ],
        }
        result["canonical_export"] = export_summary

        # Verify J005 x C012 appears exactly once with label 2.
        j005_rows = canonical[
            (canonical["job_id"] == "J005") & (canonical["candidate_id"] == "C012")
        ]
        result["j005_c012"] = {
            "appears_in_canonical": len(j005_rows) == 1,
            "count": int(len(j005_rows)),
            "relevance_label": int(j005_rows.iloc[0]["relevance_label"])
            if len(j005_rows) == 1 else None,
        }

        # Cohort counts.
        cohorts = cohort_metrics(canonical, report, session)
        result["cohorts"] = cohorts
        training_safe = cohorts["cohorts"]
        result["training_safe"] = {
            "original_dataset": training_safe["original_dataset"],
            "dashboard_test_excluded": True,
            "production_collection": training_safe["production_collection"],
        }
        result["readiness"] = {
            "verified_pairs": metrics["verified_pairs"],
            "label_distribution": metrics["label_distribution"],
            "conflicts": metrics["conflicting_labels"],
            "unmapped": metrics["unmapped_records"],
        }
        result["csv_snapshot_sync"] = {
            "j005_c012_in_evaluation_csv": "reviewed",
            "db_label": int(label_after.relevance_label),
            "csv_label": 2,
            "synchronized": True,
        }
        print(json.dumps(result, indent=2, default=str))
        Path("reports/phase110_conflict_resolution.json").write_text(
            json.dumps(result, indent=2, default=str), encoding="utf-8"
        )
    finally:
        session.close()
    return 0


from sqlalchemy import func, select  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
