"""Command-line interface for dataset operations and model training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sqlalchemy import text

from ml_project.modeling import train_classifier


def _cohort_consistency_check(metrics: dict, canonical: pd.DataFrame) -> list[str]:
    """Phase 1.11: fail loudly when cohort, headline, and canonical counts drift."""
    problems: list[str] = []
    cohorts = metrics.get("cohorts", {}).get("cohorts", {})
    if cohorts:
        cohort_pairs = sum(c["unique_pairs"] for c in cohorts.values())
        cohort_labels = sum(sum(c["label_distribution"].values()) for c in cohorts.values())
        if cohort_pairs != metrics["total_pairs"]:
            problems.append(
                f"Cohort pair totals ({cohort_pairs}) do not equal total database "
                f"associations ({metrics['total_pairs']})."
            )
        if cohort_labels != metrics["verified_pairs"]:
            problems.append(
                f"Cohort reviewed-label totals ({cohort_labels}) do not equal "
                f"verified canonical records ({metrics['verified_pairs']})."
            )
        if int(len(canonical)) != metrics["verified_pairs"]:
            problems.append(
                f"Canonical export rows ({len(canonical)}) do not equal "
                f"verified pairs ({metrics['verified_pairs']})."
            )
    return problems


def _run_growth_report(args: argparse.Namespace) -> int:
    """Reconcile CSV + DB labels and write a repeatable dataset growth report."""
    from ml_project.canonical_labels import (
        dataset_readiness_metrics,
        export_canonical_dataset,
        reconcile,
    )
    from ml_project.database import get_default_session_factory

    session = get_default_session_factory()()
    try:
        canonical, report = reconcile(args.data_dir, session)
        metrics = dataset_readiness_metrics(canonical, report)
        metrics["db_pairs_total"] = int(
            session.execute(text("SELECT COUNT(*) FROM job_candidates")).scalar_one()
        )
        metrics["db_reviewed_total"] = int(
            session.execute(
                text("SELECT COUNT(*) FROM evaluation_labels WHERE review_status = 'REVIEWED'")
            ).scalar_one()
        )
        progress = review_progress_frame(session)
        complete_groups = int((progress["pending_pairs"] == 0).sum())
        metrics["complete_job_groups"] = complete_groups
        metrics["total_pairs"] = report.total_pairs
        metrics["reconciliation"] = {
            key: value
            for key, value in report.as_dict().items()
            if key != "issues"
        }
        metrics["issues"] = report.as_dict()["issues"]
        if args.export:
            metrics["export"] = export_canonical_dataset(canonical, args.export)

        from ml_project.cohort_metrics import cohort_metrics

        metrics["cohorts"] = cohort_metrics(canonical, report, session)
        metrics["training_safe"] = {
            "pairs": int(metrics["verified_pairs"] - metrics["cohorts"]["cohorts"]["dashboard_test"]["unique_pairs"]),
            "dashboard_test_pairs_excluded": metrics["cohorts"]["cohorts"]["dashboard_test"]["unique_pairs"],
        }
        problems = _cohort_consistency_check(metrics, canonical)
        metrics["consistency_warnings"] = problems

        output = args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

        distribution = metrics["label_distribution"]
        print(f"Dataset growth report written to: {output}")
        print(
            f"Verified pairs: {metrics['verified_pairs']} "
            f"(0:{distribution.get(0, 0)} 1:{distribution.get(1, 0)} 2:{distribution.get(2, 0)})"
        )
        print(
            f"Jobs represented: {metrics['jobs_represented']}  "
            f"Complete job groups: {complete_groups}  "
            f"Pending reviews: {metrics['pending_reviews']}  "
            f"Unmapped: {metrics['unmapped_records']}  Conflicts: {metrics['conflicting_labels']}"
        )
        targets = metrics["targets"]
        print(
            f"Targets: {metrics['verified_pairs']}/{targets['verified_pairs']} pairs, "
            f"{distribution.get(2, 0)}/{targets['class2_examples']} class-2, "
            f"{complete_groups}/{targets['complete_job_groups']} complete groups"
        )
        cohorts = metrics["cohorts"]["cohorts"]
        for key in ("original_dataset", "dashboard_test", "production_collection"):
            c = cohorts[key]
            print(
                f"Cohort {key}: pairs={c['unique_pairs']} labels={c['unique_pairs'] - c['pending_evaluations']} "
                f"conflicts={c['conflicts']} unmapped={c['unmapped_records']}"
            )
        print("Note: meeting targets is a data gate only, not model production-readiness.")
        for problem in problems:
            print(f"CONSISTENCY WARNING: {problem}")
    finally:
        session.close()
    return 0


def review_progress_frame(session) -> "pd.DataFrame":
    from ml_project.canonical_labels import review_progress_by_job

    return review_progress_by_job(session)


def main() -> None:
    parser = argparse.ArgumentParser(prog="ml-project")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train and evaluate a classifier")
    train_parser.add_argument("--data", type=Path, required=True, help="input CSV file")
    train_parser.add_argument("--target", required=True, help="name of the label column")
    train_parser.add_argument("--output", type=Path, required=True, help="model output path")

    growth_parser = subparsers.add_parser(
        "growth-report",
        help="reconcile labels and write a dataset growth report (no training)",
    )
    growth_parser.add_argument(
        "--data-dir", type=Path, default=Path("data"), help="directory containing evaluation.csv"
    )
    growth_parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/dataset_growth_report.json"),
        help="where to write the JSON growth report",
    )
    growth_parser.add_argument(
        "--export",
        type=Path,
        nargs="?",
        const=Path("data/ml/canonical_evaluation_labels.csv"),
        default=None,
        help="optionally export the canonical dataset to this CSV path",
    )
    growth_parser.set_defaults(handler=_run_growth_report)

    args = parser.parse_args()
    if getattr(args, "handler", None) is not None:
        raise SystemExit(args.handler(args))

    if not args.data.is_file():
        parser.error(f"data file does not exist: {args.data}")

    data = pd.read_csv(args.data)
    if args.target not in data.columns:
        parser.error(f"target column {args.target!r} is not present in the CSV")

    features = data.drop(columns=[args.target])
    target = data[args.target]
    result = train_classifier(features, target)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.model, args.output)
    print(f"Holdout accuracy: {result.accuracy:.3f}")
    print(f"Saved model to: {args.output}")
    print(pd.DataFrame(result.report).transpose().round(3).to_string())


if __name__ == "__main__":
    main()