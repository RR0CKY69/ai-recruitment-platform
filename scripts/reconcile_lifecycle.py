"""Read-only historical lifecycle reconciliation (Batch 1).

Dry run only. There is no --apply flag and no write path. The engine opens a
verified read-only transaction, reconciles an external manifest against the
workspace, and writes a JSON report to the path you supply.

Usage:
    python scripts/reconcile_lifecycle.py \
        --workspace-id 343cf5c0-363f-4933-943e-43b76d54bd0a \
        --manifest /secure/gts-manifest.json \
        --expected-sha256 <hex> \
        --output reports/reconciliation.json

Exit codes:
    0  report produced (findings may still be present in the report)
    2  manifest missing, hash missing/mismatched, unparseable, or invalid
    3  workspace missing, or database-relative validation failed
    4  read-only mode could not be established (fail closed)
    5  unexpected error
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqlalchemy import select  # noqa: E402

from ml_project.database import get_default_engine  # noqa: E402
from ml_project.lifecycle_reconciliation import (  # noqa: E402
    ManifestError,
    ReadOnlyViolationError,
    close_readonly_session,
    load_manifest,
    load_workspace_facts,
    open_readonly_session,
    parse_manifest,
    reconcile,
    validate_against_workspace,
)
from ml_project.lifecycle_apply import dry_run, dumps, plan_from_dry_run  # noqa: E402
from ml_project.lifecycle_reconciliation_report import (  # noqa: E402
    analytics_snapshot,
    build_report,
    render,
)
from ml_project.models import Workspace  # noqa: E402


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="reconcile_lifecycle",
        description=(
            "Historical lifecycle reconciliation. Default: read-only report. "
            "--apply additionally creates verified OPENED/FILLED events (PostgreSQL only)."
        ),
    )
    parser.add_argument("--workspace-id", required=True, help="workspace UUID to reconcile")
    parser.add_argument("--manifest", required=True, type=Path, help="external manifest JSON file")
    parser.add_argument(
        "--expected-sha256",
        required=True,
        help="SHA-256 of the exact manifest bytes, computed out of band",
    )
    parser.add_argument("--output", required=True, type=Path, help="where to write the JSON report")
    parser.add_argument(
        "--apply",
        action="store_true",
        help=(
            "create the manifest's verified historical events. Requires event_proposals, "
            "approval metadata, and PostgreSQL. Runs inside one atomic transaction."
        ),
    )
    parser.add_argument(
        "--plan-out",
        type=Path,
        default=None,
        help="optionally write the dry-run proposal plan to this path",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    # 1. Manifest integrity, before any database contact.
    if not args.manifest.is_file():
        print(f"manifest not found: {args.manifest}", file=sys.stderr)
        return 2
    try:
        workspace_id = UUID(str(args.workspace_id))
    except ValueError:
        print(f"invalid --workspace-id: {args.workspace_id!r}", file=sys.stderr)
        return 2
    try:
        payload, digest, _ = load_manifest(args.manifest)
    except ManifestError as exc:
        print(f"manifest error: {exc}", file=sys.stderr)
        return 2
    if digest.lower() != args.expected_sha256.strip().lower():
        print(
            "SHA-256 mismatch: the manifest is not the file that was approved "
            f"(expected {args.expected_sha256.strip().lower()}, computed {digest})",
            file=sys.stderr,
        )
        return 2

    manifest = parse_manifest(payload)
    if manifest.errors:
        print("manifest schema validation failed:", file=sys.stderr)
        for error in manifest.errors:
            print(f"  - {error}", file=sys.stderr)
        return 2
    if manifest.workspace_id != workspace_id:
        print(
            f"manifest workspace_id {manifest.workspace_id} does not match --workspace-id {workspace_id}",
            file=sys.stderr,
        )
        return 2

    # 2. Read-only database session (fail closed).
    engine = get_default_engine()
    try:
        ro = open_readonly_session(engine)
    except ReadOnlyViolationError as exc:
        print(f"read-only enforcement failed: {exc}", file=sys.stderr)
        return 4

    try:
        workspace = ro.session.scalar(select(Workspace).where(Workspace.id == workspace_id))
        if workspace is None:
            print(f"workspace not found: {workspace_id}", file=sys.stderr)
            return 3
        facts = load_workspace_facts(ro, workspace_id)
        if facts is None:
            print(f"workspace not found: {workspace_id}", file=sys.stderr)
            return 3

        before = analytics_snapshot(ro.session, workspace_id)
        errors = validate_against_workspace(manifest, facts)
        if errors:
            print("database-relative validation failed:", file=sys.stderr)
            for error in errors:
                print(f"  - {error}", file=sys.stderr)
            return 3

        jobs, decisions, warnings = reconcile(
            ro=ro, workspace=workspace, manifest=manifest, facts=facts
        )
        after = analytics_snapshot(ro.session, workspace_id)
        if after != before:
            # A read-only session cannot have changed analytics; treat any drift as fatal.
            print("analytics changed during a read-only run; aborting", file=sys.stderr)
            return 4

        report = build_report(
            workspace=workspace,
            manifest=payload,
            manifest_path=args.manifest,
            manifest_sha256=digest,
            decisions=decisions,
            jobs=jobs,
            fatal_errors=[],
            warnings=warnings,
            analytics_before=before,
            enforcement=ro.enforcement,
        )

        # Batch 2: plan event proposals inside the same read-only session.
        proposal_plan = plan_from_dry_run(
            dry_run(
                ro.session,
                workspace_id=workspace_id,
                payload=payload,
                manifest_sha256=digest,
            )
        )
        report["event_proposals"] = proposal_plan
    except ReadOnlyViolationError as exc:
        print(f"read-only enforcement failed: {exc}", file=sys.stderr)
        return 4
    finally:
        close_readonly_session(ro)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(report), encoding="utf-8")
    if args.plan_out is not None:
        args.plan_out.parent.mkdir(parents=True, exist_ok=True)
        args.plan_out.write_text(dumps(proposal_plan), encoding="utf-8")

    summary = report["summary"]
    print(f"report written: {args.output}")
    print(f"jobs inspected: {len(jobs)} | proposed writes: 0 (read-only batch)")
    print(f"hiring outcomes: {json.dumps(summary['hiring_outcome'], sort_keys=True)}")
    print(f"outcomes: {json.dumps(summary['outcome_label'], sort_keys=True)}")
    if proposal_plan["outcomes"] or proposal_plan["blocking_errors"]:
        print(f"event proposals: {json.dumps(proposal_plan['counts'], sort_keys=True)}")
        for error in proposal_plan["blocking_errors"]:
            print(f"  blocking: {error}", file=sys.stderr)
    if warnings:
        print(f"warnings: {len(warnings)}")

    if not args.apply:
        print("mode: dry-run (no database writes)")
        return 0

    # ------------------------------------------------------------------
    # Apply mode. Every precondition is re-checked here; the dry-run plan is
    # never trusted as authorization. One atomic transaction, rolled back on
    # any failure.
    # ------------------------------------------------------------------
    if not proposal_plan["outcomes"]:
        print("apply refused: the manifest contains no event proposals", file=sys.stderr)
        return 2
    if proposal_plan["blocking_errors"]:
        print("apply refused: manifest proposals are invalid", file=sys.stderr)
        for error in proposal_plan["blocking_errors"]:
            print(f"  - {error}", file=sys.stderr)
        return 2
    if not payload.get("approved_by") or not payload.get("approved_at"):
        print("apply refused: approved_by and approved_at are required", file=sys.stderr)
        return 2

    from ml_project.database import get_default_session_factory
    from ml_project.lifecycle_apply import ApplyError, apply_batch

    factory = get_default_session_factory()
    session = factory()
    try:
        if session.bind is None or session.bind.dialect.name != "postgresql":
            print(
                "apply refused: apply mode is supported on PostgreSQL only",
                file=sys.stderr,
            )
            return 2
        try:
            applied = apply_batch(
                session,
                workspace_id=workspace_id,
                payload=payload,
                manifest_sha256=digest,
            )
            session.commit()
        except ApplyError as exc:
            session.rollback()
            print(f"apply refused: {exc}", file=sys.stderr)
            return 3
        except Exception as exc:  # noqa: BLE001 - roll back everything on any failure
            session.rollback()
            print(f"apply failed and was rolled back: {exc}", file=sys.stderr)
            return 5
    finally:
        session.close()

    print(f"apply committed: {json.dumps(applied.as_dict()['counts'], sort_keys=True)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:  # pragma: no cover - top-level safety net
        print(f"unexpected error: {exc}", file=sys.stderr)
        raise SystemExit(5) from exc
