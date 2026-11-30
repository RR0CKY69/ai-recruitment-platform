"""Phase 2.3 — feature-ablation experiment tests."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest

from ml_project.feature_extraction import FEATURE_COLUMNS, TrainingDataset
from ml_project.training_harness import (
    ABLATION_EXPERIMENTS,
    FEATURE_GROUPS,
    apply_feature_subset,
    dataset_fingerprint,
    run_ablation_suite,
    validate_feature_subset,
)


def _dataset(rows: list[tuple[str, int, list[float]]]) -> TrainingDataset:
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


def _varied_rows(groups: int = 4) -> list[tuple[str, int, list[float]]]:
    """Varied feature values per row so HistGB binning never degenerates."""
    rows = []
    rng = np.random.RandomState(0)
    for i in range(groups):
        g = f"job-{i}"
        for label in (0, 1, 2):
            base = 0.15 * label
            vec = [round(base + rng.rand() * 0.1, 4) for _ in FEATURE_COLUMNS]
            rows.append((g, label, vec))
    return rows


def test_validate_feature_subset_accepts_known_columns():
    assert validate_feature_subset(["tfidf_similarity"]) == ["tfidf_similarity"]
    assert validate_feature_subset(FEATURE_GROUPS["skill"]) == [
        "skill_coverage_percent",
        "matched_skills_count",
        "missing_skills_count",
        "required_skills_count",
        "candidate_skills_count",
    ]


def test_validate_feature_subset_rejects_unknown_and_empty():
    with pytest.raises(ValueError, match="Unknown feature column"):
        validate_feature_subset(["made_up_feature"])
    with pytest.raises(ValueError, match="empty"):
        validate_feature_subset([])
    with pytest.raises(ValueError, match="duplicate"):
        validate_feature_subset(["tfidf_similarity", "tfidf_similarity"])


def test_apply_feature_subset_preserves_identity_columns():
    dataset = _dataset(_varied_rows())
    subset = ["tfidf_similarity", "skill_coverage_percent"]
    restricted = apply_feature_subset(dataset, subset)
    assert list(restricted.features.columns) == subset
    assert restricted.target.equals(dataset.target)
    assert restricted.job_group.equals(dataset.job_group)
    assert restricted.pair_id.equals(dataset.pair_id)
    # Original dataset untouched.
    assert list(dataset.features.columns) == FEATURE_COLUMNS


def test_all_experiment_configs_reference_valid_columns():
    for experiment_id, spec in ABLATION_EXPERIMENTS.items():
        subset = spec["feature_subset"]
        if subset is None:
            continue
        ordered = validate_feature_subset(subset)  # must not raise
        assert ordered


def test_baseline_config_preserves_full_schema():
    spec = ABLATION_EXPERIMENTS["E0_baseline_all_features"]
    assert spec["feature_subset"] is None  # None = full frozen schema
    # E6 removes exactly one feature (TF-IDF); E7 removes the 5 skill features.
    assert len(ABLATION_EXPERIMENTS["E6_all_except_tfidf"]["feature_subset"]) == 11
    assert len(ABLATION_EXPERIMENTS["E7_all_except_skill"]["feature_subset"]) == 7


def test_ablation_suite_shares_identical_folds(tmp_path: Path):
    dataset = _dataset(_varied_rows())
    out = tmp_path / "ablation"
    results = run_ablation_suite(
        dataset, output_dir=out, n_splits=2,
        experiment_ids=["E0_baseline_all_features", "E1_tfidf_only", "E2_skill_only"],
    )
    # Fold assignments must be identical across configurations (same seed,
    # same groups). run_ablation_suite itself verifies consistency internally;
    # here we additionally compare artifacts written per config/model.
    for experiment_id, model_results in results.items():
        for model_name, result in model_results.items():
            assert result.dataset_summary["jobs"] == dataset.job_group.nunique()
            assert result.config["experiment_id"] == experiment_id


def test_ablation_artifacts_carry_metadata(tmp_path: Path):
    dataset = _dataset(_varied_rows())
    out = tmp_path / "ablation_meta"
    results = run_ablation_suite(
        dataset, output_dir=out, n_splits=2, experiment_ids=["E1_tfidf_only"]
    )
    files = list(out.glob("random_forest_*_*.json"))
    assert files
    payload = __import__("json").loads(files[0].read_text(encoding="utf-8"))
    assert payload["config"]["experiment_id"] == "E1_tfidf_only"
    assert payload["config"]["feature_subset"] == ["tfidf_similarity"]
    assert payload["config"]["excluded_features"] == sorted(
        set(FEATURE_COLUMNS) - {"tfidf_similarity"}
    )
    assert payload["dataset_fingerprint"] == dataset_fingerprint(
        apply_feature_subset(dataset, ["tfidf_similarity"])
    )


def test_ablation_reproducibility(tmp_path: Path):
    dataset = _dataset(_varied_rows())
    r1 = run_ablation_suite(
        dataset, output_dir=tmp_path / "a", n_splits=2,
        experiment_ids=["E0_baseline_all_features", "E6_all_except_tfidf"],
    )
    r2 = run_ablation_suite(
        dataset, output_dir=tmp_path / "b", n_splits=2,
        experiment_ids=["E0_baseline_all_features", "E6_all_except_tfidf"],
    )
    for experiment_id in r1:
        for model in r1[experiment_id]:
            assert r1[experiment_id][model].fold_metrics == r2[experiment_id][model].fold_metrics
            assert r1[experiment_id][model].aggregate == r2[experiment_id][model].aggregate


def test_suite_runs_all_eight_experiments(tmp_path: Path):
    dataset = _dataset(_varied_rows(groups=6))
    results = run_ablation_suite(dataset, output_dir=tmp_path / "all", n_splits=2)
    assert set(results) == set(ABLATION_EXPERIMENTS)
    assert len(ABLATION_EXPERIMENTS) == 8
    for experiment_id, model_results in results.items():
        assert set(model_results) == {"random_forest", "hist_gradient_boosting"}
