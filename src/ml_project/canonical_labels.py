"""Canonical job-candidate relevance label pipeline.

Unifies CSV-based legacy evaluation labels and PostgreSQL ``EvaluationLabel``
records into a single auditable pair-level dataset for future supervised ML.

Design rules enforced by this module:
- Only verified human-reviewed labels qualify.
- Legacy CSV identifiers (``J###`` / ``C###``) are mapped through the
  ``legacy_job_id`` / ``legacy_candidate_id`` columns to database UUIDs.
- Missing labels are never inferred as any class (in particular never 0).
- Historical labels are never silently overwritten; conflicts are surfaced
  for human resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from ml_project.models import Candidate, EvaluationLabel, EvaluationNote, Job, JobCandidate

RELEVANCE_LABELS = {0, 1, 2}

CSV_LABEL_STATUS = "reviewed"

CANONICAL_COLUMNS = [
    "job_id",
    "candidate_id",
    "relevance_label",
    "review_status",
    "reviewer_id",
    "reviewed_at",
    "label_source",
    "source_record_id",
    "reconciliation_status",
]

# Alias accepted for the reviewer-name-only CSV notes file.
NOTES_COLUMNS = ["job_id", "candidate_id", "reviewer_notes"]


class ReconciliationStatus(str, Enum):
    """Outcome of reconciling one canonical pair."""

    MATCHED = "matched"  # CSV + DB agree, or only one source has a verified label
    CONFLICT = "conflict"  # CSV and DB disagree -> needs human resolution
    UNMAPPED = "unmapped"  # CSV pair could not be mapped to DB entities


@dataclass
class ReconciliationIssue:
    """A single flagged item requiring human attention."""

    kind: str  # "conflict" | "unmapped" | "unreviewed"
    job_id: str
    candidate_id: str
    detail: str


@dataclass
class ReconciliationReport:
    """Aggregate counts and flagged issues for one reconciliation run."""

    total_pairs: int = 0
    verified_labels: int = 0
    matched_labels: int = 0
    csv_only_labels: int = 0
    db_only_labels: int = 0
    conflicts: int = 0
    unmapped_pairs: int = 0
    pending_reviews: int = 0
    issues: list[ReconciliationIssue] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "total_pairs": self.total_pairs,
            "verified_labels": self.verified_labels,
            "matched_labels": self.matched_labels,
            "csv_only_labels": self.csv_only_labels,
            "db_only_labels": self.db_only_labels,
            "conflicts": self.conflicts,
            "unmapped_pairs": self.unmapped_pairs,
            "pending_reviews": self.pending_reviews,
            "issues": [
                {
                    "kind": i.kind,
                    "job_id": i.job_id,
                    "candidate_id": i.candidate_id,
                    "detail": i.detail,
                }
                for i in self.issues
            ],
        }


def _is_reviewed_csv_label(value: object) -> bool:
    return str(value).strip().casefold() == CSV_LABEL_STATUS


def _valid_label(value: object) -> int | None:
    """Return the label as int when it is a verified 0/1/2, else None."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not numeric.is_integer() or int(numeric) not in RELEVANCE_LABELS:
        return None
    return int(numeric)


def load_legacy_csv_labels(data_dir: Path) -> pd.DataFrame:
    """Load verified labels from the legacy evaluation CSV.

    Rows without ``label_review_status == 'reviewed'`` are excluded entirely:
    a missing label is unknown, never class 0.
    """
    evaluations = pd.read_csv(data_dir / "evaluation.csv")
    required = {"job_id", "candidate_id", "relevance_label"}
    missing = required.difference(evaluations.columns)
    if missing:
        raise ValueError(f"Evaluation CSV is missing columns: {', '.join(sorted(missing))}")
    if "label_review_status" not in evaluations.columns:
        raise ValueError("Evaluation CSV is missing the label_review_status column.")
    reviewed = evaluations[evaluations["label_review_status"].map(_is_reviewed_csv_label)]
    columns = [c for c in ("job_id", "candidate_id", "relevance_label") if c in reviewed.columns]
    return reviewed[columns].copy()


def load_database_labels(session: Session) -> list[dict[str, object]]:
    """Load verified human labels from the database with collision-safe identity.

    Each record is keyed by the association's true pair identity:
    ``(job.legacy_job_id or str(job.id), candidate.legacy_candidate_id or str(candidate.id))``.
    Legacy-mapped pairs keep their legacy reconciliation keys; UUID-native
    pairs (production collection, dashboard test) get their own distinct
    UUID-based keys so unrelated records never collapse together merely
    because their legacy IDs are NULL.
    """
    rows = session.execute(
        select(JobCandidate, Job, Candidate, EvaluationLabel, EvaluationNote)
        .join(Job, JobCandidate.job_id == Job.id)
        .join(Candidate, JobCandidate.candidate_id == Candidate.id)
        .outerjoin(EvaluationLabel, EvaluationLabel.job_candidate_id == JobCandidate.id)
        .outerjoin(EvaluationNote, EvaluationNote.evaluation_label_id == EvaluationLabel.id)
        .order_by(JobCandidate.id, EvaluationLabel.created_at, EvaluationNote.created_at)
    ).all()

    grouped: dict[tuple[str | None, str | None], dict[str, object]] = {}
    for association, job, candidate, label, note in rows:
        job_key = job.legacy_job_id or str(job.id)
        candidate_key = candidate.legacy_candidate_id or str(candidate.id)
        key = (job_key, candidate_key)
        entry = grouped.setdefault(
            key,
            {
                "job_id": job_key,
                "candidate_id": candidate_key,
                "has_legacy_mapping": bool(job.legacy_job_id) and bool(candidate.legacy_candidate_id),
                "db_job_uuid": str(job.id),
                "db_candidate_uuid": str(candidate.id),
                "workspace_id": str(association.workspace_id),
                "association_id": str(association.id),
                "labels": [],
                "notes": [],
            },
        )
        if label is not None and label.review_status == "REVIEWED":
            entry["labels"].append(label)  # type: ignore[union-attr]
        if note is not None:
            entry["notes"].append(note)  # type: ignore[union-attr]
    return list(grouped.values())


def reconcile(
    data_dir: Path,
    session: Session,
) -> tuple[pd.DataFrame, ReconciliationReport]:
    """Build the canonical verified-label dataset from CSV and database.

    Returns ``(canonical_dataframe, report)``. Conflicting and unmapped pairs
    are included with ``reconciliation_status`` flags and are also listed in
    the report issues; they must be resolved by a human before training.
    """
    report = ReconciliationReport()
    csv_reviewed = load_legacy_csv_labels(data_dir)
    db_entries = load_database_labels(session)

    csv_pairs: dict[tuple[str, str], dict[str, object]] = {}
    for row in csv_reviewed.itertuples(index=False):
        label = _valid_label(row.relevance_label)
        key = (str(row.job_id), str(row.candidate_id))
        if label is None:
            report.issues.append(
                ReconciliationIssue("unreviewed", row.job_id, row.candidate_id,
                                    "CSV row marked reviewed but has no valid 0/1/2 label.")
            )
            continue
        if key in csv_pairs:
            report.issues.append(
                ReconciliationIssue("conflict", row.job_id, row.candidate_id,
                                    "Duplicate reviewed CSV rows for the same pair.")
            )
            continue
        csv_pairs[key] = {"relevance_label": label, "source_record_id": f"{row.job_id}:{row.candidate_id}"}

    db_by_pair: dict[tuple[str | None, str | None], dict[str, object]] = {}
    for entry in db_entries:
        key = (entry["job_id"], entry["candidate_id"])
        if key in db_by_pair:
            report.issues.append(
                ReconciliationIssue("conflict", str(entry["job_id"]), str(entry["candidate_id"]),
                                    "Multiple database associations resolve to the same legacy pair.")
            )
        db_by_pair[key] = entry

    # Pairs whose job/candidate carry no legacy mapping are flagged for human mapping
    # but still exported (they carry verified DB labels).
    unmapped_legacy = [
        k for k, entry in db_by_pair.items()
        if entry.get("has_legacy_mapping") is False
    ]
    for key in unmapped_legacy:
        report.unmapped_pairs += 1
        report.issues.append(
            ReconciliationIssue(
                "unmapped", str(key[0] or key[1]), "n/a",
                "Job or candidate has no legacy ID mapping; canonical key falls back to UUIDs.",
            )
        )

    all_keys = sorted(set(csv_pairs) | {k for k in db_by_pair if all(k)})
    canonical_rows: list[dict[str, object]] = []

    for key in all_keys:
        report.total_pairs += 1
        job_id, candidate_id = key
        csv_entry = csv_pairs.get(key)
        db_entry = db_by_pair.get(key)

        if csv_entry is not None and db_entry is None:
            report.unmapped_pairs += 1
            report.issues.append(
                ReconciliationIssue("unmapped", job_id, candidate_id,
                                    "Reviewed CSV pair has no matching database job/candidate mapping.")
            )
            continue

        db_labels = (db_entry or {}).get("labels") or []
        distinct_db_labels = sorted({l.relevance_label for l in db_labels})

        if csv_entry is not None and len(distinct_db_labels) > 1:
            report.conflicts += 1
            report.issues.append(
                ReconciliationIssue(
                    "conflict", job_id, candidate_id,
                    f"Multiple reviewed DB labels {distinct_db_labels} for one pair.",
                )
            )
            continue

        if csv_entry is not None and distinct_db_labels and distinct_db_labels[0] != csv_entry["relevance_label"]:
            report.conflicts += 1
            report.issues.append(
                ReconciliationIssue(
                    "conflict", job_id, candidate_id,
                    f"CSV label {csv_entry['relevance_label']} disagrees with DB label {distinct_db_labels[0]}.",
                )
            )
            continue

        # Pick the winning verified label + provenance.
        if distinct_db_labels:
            label = distinct_db_labels[0]
            db_label = next(l for l in db_labels if l.relevance_label == label)
            row = {
                "job_id": job_id,
                "candidate_id": candidate_id,
                "relevance_label": label,
                "review_status": "reviewed",
                "reviewer_id": str(db_label.reviewer_id),
                "reviewed_at": db_label.updated_at or db_label.created_at,
                "label_source": "database",
                "source_record_id": str(db_label.id),
                "reconciliation_status": (
                    ReconciliationStatus.UNMAPPED.value if key in unmapped_legacy
                    else ReconciliationStatus.MATCHED.value
                ),
            }
            report.db_only_labels += 0 if csv_entry is not None else 1
        elif csv_entry is not None:
            label = csv_entry["relevance_label"]
            row = {
                "job_id": job_id,
                "candidate_id": candidate_id,
                "relevance_label": label,
                "review_status": "reviewed",
                "reviewer_id": None,  # legacy CSV carries no reviewer identity
                "reviewed_at": None,
                "label_source": "csv",
                "source_record_id": csv_entry["source_record_id"],
                "reconciliation_status": ReconciliationStatus.MATCHED.value,
            }
            report.csv_only_labels += 1
        else:
            # DB association exists but has no verified label -> pending review.
            report.pending_reviews += 1
            report.issues.append(
                ReconciliationIssue("unreviewed", str(job_id), str(candidate_id),
                                    "Association exists in the database but has no reviewed label.")
            )
            continue

        canonical_rows.append(row)
        if csv_entry is not None and distinct_db_labels:
            report.matched_labels += 1
        report.verified_labels += 1

    canonical = pd.DataFrame(canonical_rows, columns=CANONICAL_COLUMNS)
    if not canonical.empty:
        canonical = canonical.sort_values(["job_id", "candidate_id"]).reset_index(drop=True)
    return canonical, report


def export_canonical_dataset(
    canonical: pd.DataFrame, output_path: Path
) -> dict[str, object]:
    """Validate and export the canonical verified-label dataset.

    Returns a validation summary dict. Raises ``ValueError`` when any
    integrity check fails so bad exports are never written silently.
    """
    problems: list[str] = []
    if canonical.empty:
        problems.append("Canonical dataset is empty; nothing verified to export.")
    else:
        if set(canonical["relevance_label"]).difference(RELEVANCE_LABELS):
            problems.append("Canonical dataset contains relevance labels outside 0/1/2.")
        if canonical.duplicated(["job_id", "candidate_id"]).any():
            problems.append("Canonical dataset contains duplicate job-candidate pairs.")
        if canonical[["job_id", "candidate_id"]].isna().any().any():
            problems.append("Canonical dataset contains missing job or candidate identifiers.")
        if (canonical["review_status"] != "reviewed").any():
            problems.append("Canonical dataset contains unreviewed records.")

    if problems:
        raise ValueError("Canonical export validation failed: " + " | ".join(problems))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    export = canonical.copy()
    export["reviewed_at"] = pd.to_datetime(export["reviewed_at"], utc=True).astype(str)
    export = export.fillna("")
    export.to_csv(output_path, index=False)
    return {
        "rows_exported": int(len(export)),
        "label_distribution": {
            str(k): int(v) for k, v in export["relevance_label"].value_counts().sort_index().items()
        },
        "output_path": str(output_path),
    }


def review_progress_by_job(session: Session) -> pd.DataFrame:
    """Per-job review completion counts from the database (measurability aid)."""
    rows = session.execute(
        select(
            Job.legacy_job_id, Job.title, JobCandidate.id, EvaluationLabel.id
        )
        .join(JobCandidate, JobCandidate.job_id == Job.id)
        .outerjoin(EvaluationLabel, EvaluationLabel.job_candidate_id == JobCandidate.id)
    ).all()
    frame = pd.DataFrame(rows, columns=["legacy_job_id", "job_title", "association_id", "label_id"])
    frame["reviewed"] = frame["label_id"].notna()
    grouped = (
        frame.groupby(["legacy_job_id", "job_title"], dropna=False, as_index=False)
        .agg(total_pairs=("association_id", "nunique"), reviewed_pairs=("reviewed", "sum"))
    )
    grouped["pending_pairs"] = grouped["total_pairs"] - grouped["reviewed_pairs"]
    grouped["completion_percent"] = grouped["reviewed_pairs"] / grouped["total_pairs"] * 100
    return grouped


# Working targets for supervised-ML dataset growth (Phase 1 planning gate).
DATASET_TARGETS = {
    "verified_pairs": 300,
    "class2_examples": 50,
    "complete_job_groups": 20,
    "jobs": 20,
}


def dataset_readiness_metrics(
    canonical: pd.DataFrame, report: "ReconciliationReport"
) -> dict[str, object]:
    """Summarize canonical dataset growth against the working targets.

    Reaching the targets does not by itself make a trained model
    production-ready; it is only the minimum data gate for starting Phase 2.
    """
    if canonical.empty:
        distribution = {0: 0, 1: 0, 2: 0}
        jobs_represented = 0
        complete_groups = 0
    else:
        distribution = {
            label: int((canonical["relevance_label"] == label).sum()) for label in (0, 1, 2)
        }
        jobs_represented = int(canonical["job_id"].nunique())
        per_job_total = report.total_pairs and None  # completeness measured via progress below
        complete_groups = None  # filled by caller using per-job progress

    metrics: dict[str, object] = {
        "verified_pairs": int(len(canonical)),
        "label_distribution": distribution,
        "jobs_represented": jobs_represented,
        "pending_reviews": report.pending_reviews,
        "unmapped_records": report.unmapped_pairs,
        "conflicting_labels": report.conflicts,
        "duplicate_pairs": 0,  # canonical dataset is deduplicated by construction and validated at export
        "targets": dict(DATASET_TARGETS),
        "targets_met": {
            "verified_pairs": bool(len(canonical) >= DATASET_TARGETS["verified_pairs"]),
            "class2_examples": bool(
                distribution.get(2, 0) >= DATASET_TARGETS["class2_examples"]
            ),
        },
        "note": "Meeting these targets is a data-gate only; it does not guarantee model production-readiness.",
    }
    if complete_groups is not None:
        metrics["complete_job_groups"] = complete_groups
    return metrics
