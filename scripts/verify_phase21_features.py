"""Phase 2.1 verification: build the real training dataset from the live DB.

Read-only: prints dataset_summary plus leakage/sanity checks; writes a JSON
artifact under reports/.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from ml_project.feature_extraction import build_training_dataset, dataset_summary
from ml_project.database import get_default_session_factory
from ml_project.models import Candidate, JobCandidate


def main() -> int:
    session = get_default_session_factory()()
    try:
        dataset = build_training_dataset(session)
        summary = dataset_summary(dataset)
        # Sanity: dashboard-test job UUID must be absent from groups.
        assert "21f410a9-487e-43dd-84f0-c99ac0b5e29f" not in set(dataset.job_group)
        # Pair identity preserved separately.
        assert len(set(dataset.pair_id)) == len(dataset.pair_id)
        # Duplicate guard.
        pairs = list(zip(dataset.features.index, dataset.pair_id))
        assert len(pairs) == len(set(p[1] for p in pairs))
        print(json.dumps(summary, indent=2))
        Path("reports/phase21_feature_dataset.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print("\nSample feature row:")
        print(dataset.features.head(1).to_string())
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
