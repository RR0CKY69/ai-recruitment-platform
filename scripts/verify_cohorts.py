"""Task 4 verification, Phase 1.10: cohort metrics via the new modules.

Read-only; prints a JSON report with per-cohort metrics and the corrected
ML readiness numbers.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from ml_project.cohort_metrics import cohort_metrics
from ml_project.canonical_labels import (
    dataset_readiness_metrics,
    reconcile,
)
from ml_project.config import PROJECT_ROOT
from ml_project.database import get_default_session_factory


def main() -> int:
    session = get_default_session_factory()()
    try:
        canonical, report = reconcile(PROJECT_ROOT / "data", session)
        base = dataset_readiness_metrics(canonical, report)
        cohorts = cohort_metrics(canonical, report, session)
        # Training-safe view: exclude the dashboard_test cohort.
        test_jobs = {
            "21f410a9-487e-43dd-84f0-c99ac0b5e29f",
        }
        train_rows = canonical[~canonical["job_id"].isin(test_jobs)]
        training_view = {
            "rows": int(len(train_rows)),
            "label_distribution": {
                str(k): int((train_rows["relevance_label"] == k).sum())
                for k in (0, 1, 2)
            },
        }
        print(json.dumps(
            {
                "readiness": {
                    "verified_pairs": base["verified_pairs"],
                    "label_distribution": base["label_distribution"],
                    "jobs_represented": base["jobs_represented"],
                    "conflicts": base["conflicting_labels"],
                    "unmapped_records": base["unmapped_records"],
                    "pending_reviews": base["pending_reviews"],
                },
                "cohorts": cohorts,
                "training_safe_view_excluding_dashboard_test": training_view,
            },
            indent=2, default=str,
        ))
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
