"""Read-only historical lifecycle reconciliation findings report.

The payload is ordinary JSON: enums and datetimes become strings, and the
report is assembled once. It never writes to the database.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml_project.capabilities import time_to_hire


def file_sha256(path: Path) -> str:
    """Hash the exact raw bytes of a manifest file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_report(
    *,
    workspace,
    manifest: dict[str, Any],
    manifest_path: Path,
    manifest_sha256: str,
    decisions: dict[Any, Any],
    jobs: list[dict[str, Any]],
    fatal_errors: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
    analytics_before: dict[str, Any],
    enforcement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the auditable JSON report from reconciliation results.

    Pure assembly: every value here already existed before the call, except the
    generation timestamp. ``fatal_errors`` short-circuits to a refusal report.
    This function performs no database access.
    """
    status = "refused" if fatal_errors else "ok"
    return {
        "report_version": 1,
        "status": status,
        "generated_at": _now(),
        "workspace": {
            "id": str(workspace.id),
            "slug": workspace.slug,
            "name": workspace.name,
        },
        "manifest": {
            "path": str(manifest_path),
            "sha256": manifest_sha256,
            "version": manifest.get("manifest_version"),
            "prepared_by": manifest.get("prepared_by"),
            "approved_by": manifest.get("approved_by"),
            "approved_at": manifest.get("approved_at"),
        },
        "accounting": {
            "jobs_in_workspace": len(jobs),
            "jobs_with_hired_associations": sum(
                1 for j in jobs if j["hired_association_count"] > 0
            ),
            "hired_associations_total": sum(j["hired_association_count"] for j in jobs),
            "jobs_in_manifest": sum(1 for j in jobs if j["in_manifest"]),
            "pair_decisions_supplied": sum(1 for d in decisions.values() if d.explicit),
            "pair_decisions_omitted": sum(1 for d in decisions.values() if not d.explicit),
        },
        "summary": _summary(jobs),
        "jobs": jobs,
        "findings": {
            "fatal_errors": fatal_errors,
            "warnings": warnings,
        },
        "read_only_enforcement": dict(enforcement or {}),
        "analytics_snapshot": analytics_before,
    }


def _summary(jobs: list[dict[str, Any]]) -> dict[str, Any]:
    hiring = Counter(j["hiring_outcome"] for j in jobs)
    outcome = Counter(j["outcome_label"] for j in jobs)
    facts = Counter(j["lifecycle"]["current_state"] for j in jobs)
    history = Counter(j["lifecycle"]["closure_history"] for j in jobs)
    return {
        "hiring_outcome": dict(sorted(hiring.items())),
        "outcome_label": dict(sorted(outcome.items())),
        "current_state": dict(sorted(facts.items())),
        "closure_history": dict(sorted(history.items())),
        "proposed_writes": 0,
        "proposed_writes_note": (
            "Batch 1 is read-only. No lifecycle events are proposed by this engine."
        ),
    }


def analytics_snapshot(session, workspace_id) -> dict[str, Any]:
    """Read-only fingerprint of the time-to-hire view, for before/after equality."""
    view = time_to_hire.analytics(session, workspace_id=workspace_id)
    return {
        "min_trainable_jobs": time_to_hire.MIN_TRAINABLE_JOBS,
        "median_time_to_fill_days": view["metrics"]["median_time_to_fill_days"],
        "mean_time_to_fill_days": view["metrics"]["mean_time_to_fill_days"],
        "complete_records": view["coverage"]["complete_records"],
        "jobs_total": view["coverage"]["jobs_total"],
        "state": view["state"],
    }


def render(report: dict[str, Any]) -> str:
    """Render the report as stable, indented JSON."""
    return json.dumps(report, indent=2, sort_keys=False, default=str)
