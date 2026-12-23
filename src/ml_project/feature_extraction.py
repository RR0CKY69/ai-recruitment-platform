"""Database-native ML feature extraction for supervised suitability (Phase 2.1).

Converts job-candidate associations from the database into leakage-free
structured features for the supervised candidate-suitability model.

Design rules (Phase 2.0 assessment, §6 and §12):
- Features use only information available at prediction time.
- Never used as features: job/candidate IDs, evaluation labels, reviewer
  notes, ``MatchResult.hybrid_score``, post-evaluation states (e.g.
  ``JobCandidate.stage``), or any human decision.
- Job UUID is returned separately as the validation grouping field, never
  as a model feature.
- Dashboard-test records (explicit UUID allowlist) are excluded from the
  training frame.
- Extraction is read-only: no database writes, no schema changes, and no
  changes to existing TF-IDF matching behavior.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from ml_project.dataset_cohorts import (
    DASHBOARD_TEST_RECORDS,
    association_cohort_from_uuids,
)
from ml_project.matching import match_candidates
from ml_project.matching_signals import (
    location_compatibility,
    skill_coverage,
)
from ml_project.models import (
    Candidate,
    EvaluationLabel,
    Job,
    JobCandidate,
    JobRequirement,
)

FEATURE_COLUMNS = [
    "tfidf_similarity",
    "skill_coverage_percent",
    "matched_skills_count",
    "missing_skills_count",
    "required_skills_count",
    "experience_gap",
    "experience_meets_minimum",
    "experience_unknown",
    "location_compatibility_code",
    "title_similarity",
    "summary_job_overlap",
    "candidate_skills_count",
]

LOCATION_CODES = {
    "Unknown": 0,
    "Different location": 1,
    "Remote compatible": 2,
    "Exact match": 3,
}

_TOKEN_PATTERN = re.compile(r"\w+")


@dataclass
class TrainingDataset:
    """Feature matrix plus identity/target columns kept outside the features."""

    features: pd.DataFrame          # FEATURE_COLUMNS, or a validated subset when subset=True
    target: pd.Series               # int relevance labels (0/1/2)
    job_group: pd.Series            # job UUID strings — validation grouping only
    pair_id: pd.Series              # association UUID strings — identity/provenance
    label_source: pd.Series         # provenance, e.g. "database"
    reconciliation_status: pd.Series
    subset: bool = False            # True when features are a validated FEATURE_COLUMNS subset

    def __post_init__(self) -> None:
        if self.subset:
            columns = list(self.features.columns)
            unknown = sorted(set(columns) - set(FEATURE_COLUMNS))
            if unknown or not columns:
                raise ValueError(
                    f"Feature subset is empty or contains unknown columns: {unknown}"
                )
            return
        if list(self.features.columns) != FEATURE_COLUMNS:
            raise ValueError("Feature frame columns deviate from FEATURE_COLUMNS.")

    @property
    def frame(self) -> pd.DataFrame:
        """Convenience view with identity/target columns alongside features."""
        out = self.features.copy()
        out["relevance_label"] = self.target
        out["job_group"] = self.job_group
        out["pair_id"] = self.pair_id
        out["label_source"] = self.label_source
        out["reconciliation_status"] = self.reconciliation_status
        return out


def _tokens(value: object) -> set[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return set()
    return set(_TOKEN_PATTERN.findall(str(value).casefold()))


def _jaccard(left: object, right: object) -> float:
    a, b = _tokens(left), _tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _safe_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value)


def _pool_frame(entries: list[dict[str, Any]]) -> pd.DataFrame:
    """Build the production matching DataFrame for one job's candidate pool.

    Mirrors ``api.routers.matching.run_matching`` so extraction-time TF-IDF
    uses the same corpus as a live matching run.
    """
    rows = []
    for entry in entries:
        candidate = entry["candidate"]
        rows.append({
            "candidate_id": str(candidate.id),
            "name": candidate.full_name,
            "current_title": candidate.current_title or "",
            "summary": candidate.summary or "",
            "skills": ";".join(s.name for s in candidate.skills if s.name),
        })
    return pd.DataFrame(
        rows,
        columns=["candidate_id", "name", "current_title", "summary", "skills"],
    )


def _pool_tfidf_scores(entries: list[dict[str, Any]]) -> dict[str, float]:
    """Score every candidate in one job's pool with a single vectorizer fit."""
    job = entries[0]["job"]
    ranked = match_candidates(job.description or "", _pool_frame(entries))
    return {
        str(row["candidate_id"]): float(row["similarity_score"])
        for _, row in ranked.iterrows()
    }


def pool_tfidf_scores(job: Job, candidates: list[Candidate]) -> dict[str, float]:
    """Score candidates with one TF-IDF fit over the live production pool.

    Public wrapper over the same helpers used by :func:`build_training_dataset`
    so inference and training share one corpus definition. Read-only.
    """
    entries = [{"job": job, "candidate": candidate} for candidate in candidates]
    return _pool_tfidf_scores(entries) if entries else {}


def extract_pair_features(
    job: Job,
    candidate: Candidate,
    required_skills: list[str],
    *,
    job_description: str | None = None,
    tfidf_similarity: float | None = None,
    include_explanation: bool = False,
) -> dict[str, Any]:
    """Compute one pair's feature dict from ORM objects (pure, read-only).

    ``required_skills`` are the job's REQUIRED_SKILL descriptions; caller is
    responsible for loading them (kept as a parameter for testability).
    ``job_description`` defaults to ``job.description``. ``tfidf_similarity``
    may supply a score computed over the job's full assigned candidate pool;
    when omitted, a pair-local score is computed for direct callers.
    """
    description = _safe_text(job_description if job_description is not None else job.description)
    candidate_skills_rows = list(candidate.skills or [])
    candidate_skill_names = [s.name for s in candidate_skills_rows if s.name]

    if tfidf_similarity is None:
        # Pair-local fallback: fit over this pair's job vs candidate text only.
        candidates_frame = pd.DataFrame(
            [{
                "candidate_id": "pair",
                "name": _safe_text(candidate.full_name),
                "current_title": _safe_text(candidate.current_title),
                "summary": _safe_text(candidate.summary),
                "skills": ";".join(candidate_skill_names),
            }]
        )
        ranked = match_candidates(description, candidates_frame)
        tfidf = float(ranked.iloc[0]["similarity_score"])
    else:
        tfidf = float(tfidf_similarity)

    coverage: dict[str, Any] = skill_coverage(
        ";".join(required_skills), ";".join(candidate_skill_names)
    )
    matched_skills: list[Any] = list(coverage["matched_skills"])
    missing_skills: list[Any] = list(coverage["missing_skills"])
    matched_count = len(matched_skills)
    required_count = len(required_skills)
    # Keep the frozen feature's invariant (missing = required - matched) so a
    # related-but-not-equivalent skill is still "not matched" for the model,
    # even though it is reported separately (not as "missing") in the UI.
    missing_count = required_count - matched_count

    candidate_years = candidate.experience_years
    required_years = job.minimum_experience_years
    if candidate_years is None or required_years is None:
        experience_gap = None
        meets_minimum = 0
        experience_unknown = 1
    else:
        experience_gap = float(candidate_years) - float(required_years)
        meets_minimum = int(candidate_years >= required_years)
        experience_unknown = 0

    loc = location_compatibility(job.location, candidate.location)

    result = {
        "tfidf_similarity": tfidf,
        "skill_coverage_percent": float(coverage["skill_coverage_percent"]),
        "matched_skills_count": matched_count,
        "missing_skills_count": missing_count,
        "required_skills_count": required_count,
        "experience_gap": experience_gap,
        "experience_meets_minimum": meets_minimum,
        "experience_unknown": experience_unknown,
        "location_compatibility_code": LOCATION_CODES.get(loc, 0),
        "title_similarity": _jaccard(job.title, candidate.current_title),
        "summary_job_overlap": _jaccard(description, candidate.summary),
        "candidate_skills_count": len(candidate_skill_names),
    }
    if include_explanation:
        result.update(
            {
                "matched_skills": [str(skill) for skill in matched_skills],
                "related_skills": [
                    str(skill) for skill in coverage.get("related_skills", [])
                ],
                "missing_skills": [str(skill) for skill in missing_skills],
                "skill_match_details": coverage.get("skill_match_details", []),
                "location_compatibility": loc,
            }
        )
    return result


def _load_required_skills(session: Session, job_ids: set[Any]) -> dict[Any, list[str]]:
    rows = session.execute(
        select(JobRequirement)
        .where(JobRequirement.job_id.in_(job_ids))
        .where(JobRequirement.requirement_type == "REQUIRED_SKILL")
    ).scalars().all()
    grouped: dict[Any, list[str]] = {}
    for row in rows:
        grouped.setdefault(row.job_id, []).append(row.description)
    return grouped


def build_training_dataset(
    session: Session, *, workspace_id: Any | None = None
) -> TrainingDataset:
    """Build the leakage-free training dataset from the database.

    Eligible records = *currently active* associations (``removed_at IS NULL``)
    with a REVIEWED evaluation label whose conflict-free canonical status would
    be ``matched`` or ``unmapped`` (labels are exported either way), excluding
    the dashboard-test cohort. Duplicate (job, candidate) pairs are rejected
    loudly.

    Removed associations are excluded (with their stored labels) so the dataset
    reflects the job's current candidate pool; removal never deletes the
    historical label row, it only leaves the training frame. Reads only;
    performs no database writes.
    """
    statement = (
        select(JobCandidate, Job, Candidate, EvaluationLabel)
        .join(Job, JobCandidate.job_id == Job.id)
        .join(Candidate, JobCandidate.candidate_id == Candidate.id)
        .outerjoin(EvaluationLabel, EvaluationLabel.job_candidate_id == JobCandidate.id)
        .options(
            selectinload(JobCandidate.candidate).selectinload(Candidate.skills),
            selectinload(Job.requirements),
        )
        .where(JobCandidate.removed_at.is_(None))
        .order_by(JobCandidate.id, EvaluationLabel.created_at)
    )
    if workspace_id is not None:
        statement = statement.where(JobCandidate.workspace_id == workspace_id)
    rows = session.execute(statement).all()

    # Group labels per association; validate uniqueness.
    association: dict[Any, dict[str, Any]] = {}
    for assoc, job, candidate, label in rows:
        entry = association.setdefault(
            assoc.id, {"assoc": assoc, "job": job, "candidate": candidate, "labels": []}
        )
        if label is not None and label.review_status == "REVIEWED":
            entry["labels"].append(label)

    # Distinct-pair validation: reject duplicate (job_id, candidate_id) pairs.
    seen_pairs: dict[tuple[Any, Any], Any] = {}
    for assoc_id, entry in association.items():
        key = (entry["assoc"].job_id, entry["assoc"].candidate_id)
        existing = seen_pairs.get(key)
        if existing is not None and existing != assoc_id:
            raise ValueError(
                f"Duplicate job-candidate pair detected: job={key[0]} candidate={key[1]} "
                f"associations {existing} and {assoc_id}."
            )
        seen_pairs[key] = assoc_id

    required_skills_map = _load_required_skills(
        session, {e["job"].id for e in association.values()}
    )

    # TF-IDF uses the same per-job candidate pool as production matching.
    # Unlabeled and dashboard-test candidates contribute to the corpus even
    # though only eligible pairs below produce training rows.
    entries_by_job: dict[Any, list[dict[str, Any]]] = {}
    for entry in association.values():
        entries_by_job.setdefault(entry["job"].id, []).append(entry)

    tfidf_by_association: dict[Any, float] = {}
    for entries in entries_by_job.values():
        pool_scores = _pool_tfidf_scores(entries)
        for entry in entries:
            tfidf_by_association[entry["assoc"].id] = pool_scores.get(
                str(entry["candidate"].id), 0.0
            )

    feature_rows: list[dict[str, Any]] = []
    targets: list[int] = []
    groups: list[str] = []
    pair_ids: list[str] = []
    sources: list[str] = []
    statuses: list[str] = []

    for assoc_id, entry in association.items():
        labels = entry["labels"]
        if not labels:
            continue  # no REVIEWED evaluation -> not training-eligible
        assoc, job, candidate = entry["assoc"], entry["job"], entry["candidate"]
        cohort = association_cohort_from_uuids(
            association_id=assoc.id,
            job_uuid=job.id,
            candidate_uuid=candidate.id,
            job_legacy_id=job.legacy_job_id,
            candidate_legacy_id=candidate.legacy_candidate_id,
        )
        if cohort.value == "dashboard_test":
            continue  # test records never enter training
        values = {l.relevance_label for l in labels}
        if len(values) > 1:
            raise ValueError(
                f"Conflicting reviewed labels for association {assoc_id}: {sorted(values)}. "
                "Resolve the conflict before building the training dataset."
            )
        target = int(labels[0].relevance_label)
        if target not in (0, 1, 2):
            raise ValueError(f"Invalid relevance label {target} for association {assoc_id}.")

        features = extract_pair_features(
            job,
            candidate,
            required_skills_map.get(job.id, []),
            tfidf_similarity=tfidf_by_association[assoc_id],
        )
        feature_rows.append(features)
        targets.append(target)
        groups.append(str(job.id))          # validation grouping, NOT a feature
        pair_ids.append(str(assoc.id))      # identity/provenance, NOT a feature
        sources.append("database")
        statuses.append(
            "unmapped"
            if not (job.legacy_job_id and candidate.legacy_candidate_id)
            else "matched"
        )

    features_frame = pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS)
    target_series = pd.Series(targets, dtype="int64", name="relevance_label")
    return TrainingDataset(
        features=features_frame,
        target=target_series,
        job_group=pd.Series(groups, name="job_group", dtype="object"),
        pair_id=pd.Series(pair_ids, name="pair_id", dtype="object"),
        label_source=pd.Series(sources, name="label_source", dtype="object"),
        reconciliation_status=pd.Series(statuses, name="reconciliation_status", dtype="object"),
    )


def dataset_summary(dataset: TrainingDataset) -> dict[str, Any]:
    """Quick descriptive summary for reports and the future training CLI."""
    dist = dataset.target.value_counts().sort_index().to_dict()
    return {
        "rows": len(dataset.target),
        "jobs": int(dataset.job_group.nunique()),
        "label_distribution": {str(k): int(v) for k, v in dist.items()},
        "feature_columns": list(FEATURE_COLUMNS),
        "null_counts": {
            col: int(dataset.features[col].isna().sum()) for col in FEATURE_COLUMNS
        },
        "dashboard_test_excluded": True,
        "allowlist_size": len(DASHBOARD_TEST_RECORDS["job_candidates"]),
    }
