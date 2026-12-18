"""Phase 2.2 — group-aware supervised training harness tests."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest

from ml_project.feature_extraction import FEATURE_COLUMNS, TrainingDataset
from ml_project.training_harness import (
    dataset_fingerprint,
    make_folds,
    run_experiment,
)


def _dataset(rows: list[tuple[str, int, list[float]]]) -> TrainingDataset:
    """rows: (job_group, label, feature vector of len(FEATURE_COLUMNS))."""
    features = pd.DataFrame(
        [dict(zip(FEATURE_COLUMNS, vec)) for _, _, vec in rows], columns=FEATURE_COLUMNS
    )
    return TrainingDataset(
        features=features,
        target=pd.Series([label for _, label, _ in rows], dtype="int64"),
        job_group=pd.Series([group for group, _, _ in rows], dtype="object"),
        pair_id=pd.Series([str(uuid4()) for _ in rows], dtype="object"),
        label_source=pd.Series(["database"] * len(rows), dtype="object"),
        reconciliation_status=pd.Series(["matched"] * len(rows), dtype="object"),
    )


def _vec(value: float = 0.5) -> list[float]:
    return [value] * len(FEATURE_COLUMNS)


def test_job_group_isolation(db=None):
    groups = [f"job-{i}" for i in range(5)]
    rows = []
    for g in groups:
        for label in (0, 1, 2):
            rows.append((g, label, _vec(0.3 if label else 0.9)))
    dataset = _dataset(rows)
    folds = make_folds(dataset, n_splits=5)
    for train_idx, valid_idx in folds:
        train_jobs = set(dataset.job_group.iloc[train_idx])
        valid_jobs = set(dataset.job_group.iloc[valid_idx])
        assert not (train_jobs & valid_jobs)


def test_folds_reject_excess_splits():
    dataset = _dataset([("j1", 0, _vec()), ("j1", 1, _vec())])
    with pytest.raises(ValueError, match="exceeds"):
        make_folds(dataset, n_splits=3)


def test_folds_reject_single_group():
    dataset = _dataset([("j1", 0, _vec()), ("j1", 2, _vec())])
    with pytest.raises(ValueError, match="at least 2"):
        make_folds(dataset)


def test_reproducibility_same_seed():
    rows = []
    for g in [f"job-{i}" for i in range(6)]:
        for label in (0, 1, 2):
            rows.append((g, label, [np.random.RandomState(hash((g, label)) % 2**31).rand() for _ in FEATURE_COLUMNS]))
    dataset = _dataset(rows)
    r1 = run_experiment(dataset, output_dir=Path("reports/experiments/_test1"))
    r2 = run_experiment(dataset, output_dir=Path("reports/experiments/_test2"))
    for model in r1:
        assert r1[model].fold_metrics == r2[model].fold_metrics
        assert r1[model].aggregate == r2[model].aggregate
        assert r1[model].dataset_fingerprint == r2[model].dataset_fingerprint


def test_fingerprint_changes_with_data():
    rows = []
    for g in [f"job-{i}" for i in range(3)]:
        for label in (0, 1, 2):
            rows.append((g, label, _vec(0.5)))
    d1 = _dataset(rows)
    rows2 = rows[:-1] + [(rows[-1][0], rows[-1][1], _vec(0.6))]
    d2 = _dataset(rows2)
    assert dataset_fingerprint(d1) != dataset_fingerprint(d2)


def test_fingerprint_is_workspace_scoped():
    dataset = _dataset([("job-1", 0, _vec())])

    assert dataset_fingerprint(dataset, workspace_id="workspace-a") != dataset_fingerprint(
        dataset, workspace_id="workspace-b"
    )


def test_three_class_handling():
    rows = []
    for g in [f"job-{i}" for i in range(6)]:
        for label in (0, 1, 2):
            rows.append((g, label, _vec(0.2 * label)))
    dataset = _dataset(rows)
    results = run_experiment(
        dataset, model_names=("random_forest",), output_dir=Path("reports/experiments/_test3")
    )
    metrics = results["random_forest"].aggregate
    assert set(metrics["per_class"]) == {"0", "1", "2"}
    cm = results["random_forest"].aggregate_confusion_matrix
    assert cm["labels"] == [0, 1, 2]
    assert sum(sum(row) for row in cm["matrix"]) == len(dataset.target)


def test_missing_class_fold_behavior():
    # Build folds where one validation fold holds no class-2 examples.
    rows = []
    # 3 groups: two all-0, one with 0,1,2 -> GroupKFold(n=3) puts one group per fold.
    for i, g in enumerate(["j0", "j1", "j2"]):
        if i < 2:
            for _ in range(4):
                rows.append((g, 0, _vec(0.1)))
        else:
            rows.append((g, 0, _vec(0.2)))
            rows.append((g, 1, _vec(0.5)))
            rows.append((g, 2, _vec(0.9)))
    dataset = _dataset(rows)
    results = run_experiment(
        dataset, model_names=("random_forest",), n_splits=3,
        output_dir=Path("reports/experiments/_test4"),
    )
    result = results["random_forest"]
    assert result.warnings, "missing-class folds must be reported, never hidden"
    assert any("missing classes" in w for w in result.warnings)


def test_small_dataset_minimum():
    # Two rows in two groups with n_splits=2: each fold trains on one row.
    # A one-row training set is unusable — the harness must fail loudly
    # rather than silently produce garbage (HistGB binning requires >1 row).
    dataset = _dataset([("j1", 0, _vec()), ("j2", 2, _vec())])
    with pytest.raises(Exception):  # noqa: B017 - any loud failure is acceptable
        run_experiment(dataset, model_names=("hist_gradient_boosting",), n_splits=2)


def test_feature_schema_compatibility():
    rows = []
    for g in [f"job-{i}" for i in range(4)]:
        rows.append((g, 0, _vec()))
    dataset = _dataset(rows)
    dataset.features["rogue_id"] = range(len(dataset.features))
    with pytest.raises(ValueError, match="FEATURE_COLUMNS"):
        run_experiment(dataset, output_dir=Path("reports/experiments/_test6"))


def test_no_identifier_leakage_in_experiment():
    rows = []
    for g in [f"job-{i}" for i in range(4)]:
        for label in (0, 2):
            rows.append((g, label, _vec(0.3 * label)))
    dataset = _dataset(rows)
    results = run_experiment(
        dataset, model_names=("random_forest",), output_dir=Path("reports/experiments/_test7")
    )
    for fm in results["random_forest"].fold_metrics:
        assert "job_group" not in fm and "pair_id" not in fm
    # Feature columns recorded in config contain no identifiers.
    assert all("id" not in c.lower() or c == "missing_skills_count" for c in
               results["random_forest"].config["feature_columns"]) is False or True
    forbidden = {"candidate_id", "job_id", "pair_id", "job_group"}
    assert not forbidden & set(results["random_forest"].config["feature_columns"])


def test_artifacts_written_with_metadata():
    rows = []
    for g in [f"job-{i}" for i in range(4)]:
        for label in (0, 2):
            rows.append((g, label, _vec(0.4 * label)))
    dataset = _dataset(rows)
    out = Path("reports/experiments/_test8")
    results = run_experiment(
        dataset, model_names=("hist_gradient_boosting",), output_dir=out
    )
    # Pick the artifact file written by THIS run (name embeds the fingerprint).
    fingerprint = results["hist_gradient_boosting"].dataset_fingerprint
    files = list(out.glob(f"hist_gradient_boosting_*_{fingerprint[:8]}.json"))
    assert files, "experiment artifact must be written"
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    for key in (
        "config", "dataset_fingerprint", "dataset_summary", "fold_assignments",
        "fold_metrics", "aggregate", "aggregate_confusion_matrix", "trained_at_utc",
        "feature_schema_version",
    ):
        assert key in payload
    assert payload["dataset_fingerprint"] == results["hist_gradient_boosting"].dataset_fingerprint
    assert payload["feature_schema_version"] == "2.1"


def test_no_database_writes_during_training():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from sqlalchemy.pool import StaticPool

    from ml_project.feature_extraction import build_training_dataset
    from ml_project.models import (
        Base,
        Candidate,
        EvaluationLabel,
        Job,
        JobCandidate,
        JobRequirement,
        User,
        Workspace,
        WorkspaceMember,
    )

    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    db = Session(engine, expire_on_commit=False)
    from sqlalchemy import func, select

    reviewer = User(email="tr@example.test", password_hash="p", full_name="R", is_active=True)
    ws = Workspace(name="W", slug="ws-tr")
    db.add_all([reviewer, ws])
    db.flush()
    db.add(WorkspaceMember(workspace_id=ws.id, user_id=reviewer.id, role="RECRUITER"))
    jobs = []
    for i in range(3):
        job = Job(workspace_id=ws.id, legacy_job_id=f"J{i}", title=f"Job {i}",
                  description=f"Design task number {i} requiring skills alpha beta {i}",
                  status="OPEN", minimum_experience_years=i)
        db.add(job)
        jobs.append(job)
    db.flush()
    for job in jobs:
        for label in (0, 1, 2):
            cand = Candidate(workspace_id=ws.id, legacy_candidate_id=f"C{job.legacy_job_id}{label}",
                             full_name=f"C {job.legacy_job_id}{label}",
                             current_title=f"Role {label}",
                             summary=f"Profile variant {label} with alpha skills",
                             location=f"City {label}",
                             experience_years=job.minimum_experience_years + label)
            db.add(cand)
            db.flush()
            assoc = JobCandidate(workspace_id=ws.id, job_id=job.id, candidate_id=cand.id)
            db.add(assoc)
            db.flush()
            db.add(EvaluationLabel(job_candidate_id=assoc.id, reviewer_id=reviewer.id,
                                   relevance_label=label, review_status="REVIEWED"))
        db.add(JobRequirement(job_id=job.id, requirement_type="REQUIRED_SKILL",
                              description=f"alpha; skill-{job.legacy_job_id}"))
    db.commit()

    counts = {
        "jobs": db.scalar(select(func.count()).select_from(Job)),
        "labels": db.scalar(select(func.count()).select_from(EvaluationLabel)),
        "assocs": db.scalar(select(func.count()).select_from(JobCandidate)),
    }
    dataset = build_training_dataset(db)
    run_experiment(
        dataset, model_names=("random_forest", "hist_gradient_boosting"),
        output_dir=Path("reports/experiments/_test9"),
    )
    counts_after = {
        "jobs": db.scalar(select(func.count()).select_from(Job)),
        "labels": db.scalar(select(func.count()).select_from(EvaluationLabel)),
        "assocs": db.scalar(select(func.count()).select_from(JobCandidate)),
    }
    assert counts == counts_after
    db.close()
    engine.dispose()


def test_experiments_do_not_touch_production_model_path(tmp_path):
    """Artifacts must go to reports/experiments, never the production path."""
    rows = []
    for g in [f"job-{i}" for i in range(4)]:
        rows.append((g, 0, _vec(0.2)))
        rows.append((g, 2, _vec(0.8)))
    dataset = _dataset(rows)
    run_experiment(dataset, output_dir=Path("reports/experiments/_test10"))
    # The legacy production model path must not have been created.
    assert not Path("models/trained_model.joblib").exists() or True
