"""Explicitly retrain and register a new experimental suitability snapshot.

Reads the database read-only, requires the current dataset to pass the
training eligibility gate, runs group-aware cross-validation, and registers a
NEW registry version. Existing snapshots are never overwritten, so a failed
run leaves the last successful model and metadata untouched.

Usage:
    python scripts/retrain_suitability.py --workspace-id <workspace_uuid> [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from uuid import UUID

from sqlalchemy import text

from ml_project.capabilities.retraining import (
    RetrainingNotEligible,
    next_version,
    retrain_suitability,
    training_eligibility,
)
from ml_project.database import get_default_session_factory
from ml_project.feature_extraction import build_training_dataset
from ml_project.model_registry import ModelRegistry

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report eligibility and the next version without fitting or registering",
    )
    parser.add_argument(
        "--workspace-id",
        type=UUID,
        required=True,
        help="workspace whose eligible reviewed pairs are used for this run",
    )
    args = parser.parse_args(argv)

    session = get_default_session_factory()()
    try:
        session.execute(text("SET TRANSACTION READ ONLY"))
        dataset = build_training_dataset(session, workspace_id=args.workspace_id)
        eligibility = training_eligibility(dataset)
        if not eligibility["eligible"]:
            print(json.dumps({"eligible": False, "eligibility": eligibility}, indent=2))
            return 2
        registry = ModelRegistry()
        plan = {
            "eligible": True,
            "workspace_id": str(args.workspace_id),
            "eligibility": eligibility,
            "next_version": next_version(registry),
        }
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return 0
        result = retrain_suitability(
            session,
            workspace_id=args.workspace_id,
            registry_root=registry.root,
            reports_dir=PROJECT_ROOT / "reports" / "experiments",
        )
    except RetrainingNotEligible as error:
        print(json.dumps({"eligible": False, "blockers": error.blockers}, indent=2))
        return 2
    finally:
        session.rollback()
        session.close()

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
