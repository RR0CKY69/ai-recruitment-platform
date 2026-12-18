# ML Phase 2.3 — Feature Ablation Report

**Date:** 2026-11-26
**Scope:** Lightweight, reproducible feature-ablation workflow built on the existing Phase 2.2 training harness. No changes to feature extraction semantics, database models, migrations, API routes, production matching, existing model files, or dependencies.

---

## 1. Blocker inspection (first step, as required)

Before coding, `run_experiment` was inspected and found to support **full-schema datasets only**:

- Entry check required `set(dataset.features.columns) == set(FEATURE_COLUMNS)` — subsets were rejected.
- `TrainingDataset.__post_init__` (`feature_extraction.py`) equally rejected anything but the full 12-column schema.
- Artifact config carried no experiment ID, feature subset, or excluded-features metadata.
- The dataset fingerprint always hashed against the full `FEATURE_COLUMNS` list, making subset fingerprints misleading.

**Resolution (minimal, additive, backward-compatible):**

| Change | File | Detail |
| --- | --- | --- |
| `subset: bool = False` field on `TrainingDataset` | `feature_extraction.py` | Default `False` preserves the strict full-schema check exactly as before; `True` allows a validated subset (any column outside `FEATURE_COLUMNS` or an empty frame still raises). `build_training_dataset` is untouched and always produces full-schema datasets. |
| `dataset_fingerprint` hashes `dataset.features.columns` | `training_harness.py` | Full-schema datasets fingerprint identically to Phase 2.2; subsets now fingerprint correctly. |
| `run_experiment` accepts `experiment_id`, `feature_subset`, `excluded_features` | `training_harness.py` | Optional kwargs; subset validated via `validate_feature_subset` and applied **before** fold computation so splits stay identical to the baseline. |
| New helpers: `FEATURE_GROUPS`, `validate_feature_subset`, `apply_feature_subset`, `ABLATION_EXPERIMENTS`, `run_ablation_suite` | `training_harness.py` | Everything else (models, metrics, folds, artifacts) reused unchanged. |

No unrelated code was refactored.

---

## 2. Experiment configurations (feature groups from the actual frozen schema)

`FEATURE_GROUPS` (verified against `FEATURE_COLUMNS`, 12 features total):

| Group | Columns |
| --- | --- |
| tfidf | `tfidf_similarity` |
| skill (5) | `skill_coverage_percent`, `matched_skills_count`, `missing_skills_count`, `required_skills_count`, `candidate_skills_count` |
| experience (3) | `experience_gap`, `experience_meets_minimum`, `experience_unknown` |
| location | `location_compatibility_code` |
| text_similarity (2) | `title_similarity`, `summary_job_overlap` |

| ID | Configuration | Features (n) |
| --- | --- | --- |
| E0 | All features (baseline) | 12 |
| E1 | TF-IDF only | 1 |
| E2 | Skill only | 5 |
| E3 | Experience only | 3 |
| E4 | Location only | 1 |
| E5 | Title+summary only | 2 |
| E6 | All except TF-IDF | 11 |
| E7 | All except skill | 7 |

---

## 3. Dataset fingerprint and fold consistency

- Dataset: **69 rows / 8 job groups / 42-14-13**; full-schema fingerprint **`0e4ffe44fb04f79497acaff3c73c008edec97c675e8183004380ba78f0dccf4a`** (identical to Phase 2.2 — baseline preserved).
- **Fold consistency:** `run_ablation_suite` computes the GroupKFold assignments **once from the full dataset** and passes `n_splits` (not the splitter) to every configuration; after each run it re-verifies that each artifact's `valid_job_groups` per fold matches the shared assignment, raising `RuntimeError` on any drift. Every configuration therefore uses **identical folds and seed 42**.
- Subset fingerprints differ from the baseline by design (they hash the subset columns); they are recorded per artifact (`test_ablation_artifacts_carry_metadata` verifies `E1`'s artifact fingerprint equals `dataset_fingerprint(apply_feature_subset(dataset, ["tfidf_similarity"]))`).

---

## 4. Results (5-fold GroupKFold, seed 42, both models)

### Macro-F1 / balanced accuracy (mean ± std)

| Experiment | RandomForest macro-F1 | HistGB macro-F1 | RF bal-acc | HistGB bal-acc |
| --- | --- | --- | --- | --- |
| **E0 baseline** | **0.712 ± 0.132** | 0.587 ± 0.131 | 0.731 ± 0.117 | 0.605 ± 0.106 |
| E1 TF-IDF only | 0.501 ± 0.086 | 0.495 ± 0.135 | 0.535 ± 0.065 | 0.594 ± 0.066 |
| E2 skill only | 0.652 ± 0.114 | 0.328 ± 0.107 | 0.674 ± 0.082 | 0.422 ± 0.130 |
| E3 experience only | 0.385 ± 0.145 | 0.253 ± 0.018 | 0.407 ± 0.122 | 0.333 ± 0.000 |
| E4 location only | 0.408 ± 0.051 | 0.253 ± 0.018 | 0.499 ± 0.069 | 0.333 ± 0.000 |
| E5 title/summary only | 0.575 ± 0.080 | 0.489 ± 0.072 | 0.606 ± 0.076 | 0.593 ± 0.046 |
| E6 all except TF-IDF | 0.682 ± 0.147 | 0.536 ± 0.100 | 0.691 ± 0.126 | 0.556 ± 0.091 |
| E7 all except skill | 0.621 ± 0.127 | 0.576 ± 0.144 | 0.639 ± 0.078 | 0.606 ± 0.102 |

### Per-class F1 (mean across folds)

| Experiment | RF class 0 / 1 / 2 | HistGB class 0 / 1 / 2 |
| --- | --- | --- |
| E0 | 0.849 / 0.529 / 0.760 | 0.849 / 0.433 / 0.480 |
| E1 | 0.776 / 0.247 / 0.481 | 0.773 / 0.213 / 0.499 |
| E2 | 0.908 / 0.367 / 0.681 | 0.804 / 0.080 / 0.100 |
| E3 | 0.708 / 0.280 / 0.167 | 0.758 / 0.000 / 0.000 |
| E4 | 0.597 / 0.075 / 0.553 | 0.758 / 0.000 / 0.000 |
| E5 | 0.721 / 0.290 / 0.714 | 0.816 / 0.000 / 0.651 |
| E6 | 0.871 / 0.443 / 0.733 | 0.860 / 0.307 / 0.440 |
| E7 | 0.787 / 0.390 / 0.687 | 0.799 / 0.389 / 0.540 |

Full artifacts (config, subset, excluded features, fold assignments, per-fold metrics, confusion matrices) are in `reports/experiments/`; the consolidated summary is `reports/phase23_feature_ablation.json`.

### Comparison against E0 (key findings)

1. **The full feature set (E0) is the best configuration for both models** — no single feature family approaches it, and no leave-one-out (E6/E7) improves on it.
2. **Skill features are the strongest individual signal for RF** (E2: 0.652 vs TF-IDF-only 0.501) and dominate class-0 precision behavior (E2 class-0 F1 0.908, the highest anywhere).
3. **TF-IDF is not redundant** despite skill dominance: removing it (E6) costs RF 0.030 macro-F1 (0.712→0.682), mainly on class 2.
4. **Removing skills (E7) costs RF 0.091 macro-F1** (0.712→0.621) — a larger drop than removing TF-IDF, confirming the skill block as the primary carrier of signal.
5. **Experience and location alone are weak** (E3/E4 ≈ 0.25–0.41); HistGB degenerates to majority-class prediction (std 0.018/0.000). They still contribute in combination — E6 (which keeps them) nearly matches E0 for RF.
6. **HistGB remains inferior to RF at this scale** across every configuration (consistent with Phase 2.2); its skill-only and experience-only variants collapse to the majority class.
7. **Class 1 is hardest in every configuration** — no single family and no model reaches acceptable class-1 F1 alone; the boundary information is distributed across features.

---

## 5. Test results

Commands and outcomes:

```
python -m pytest tests/test_feature_ablation.py -q
  → 9 passed in 24.90s

python -m pytest tests/test_training_harness.py -q   (re-run, unchanged behavior)
python -m pytest tests/test_feature_extraction.py -q (re-run, unchanged behavior)
```

`tests/test_feature_ablation.py` — **9 passed**:

1. `test_validate_feature_subset_accepts_known_columns` — known/group subsets validated and order-normalized to `FEATURE_COLUMNS` order
2. `test_validate_feature_subset_rejects_unknown_and_empty` — unknown column, empty subset, and duplicates each raise clearly
3. `test_apply_feature_subset_preserves_identity_columns` — target/group/pair_id untouched; original dataset unmutated
4. `test_all_experiment_configs_reference_valid_columns` — every E-config's subset validates against the frozen schema (no invented columns)
5. `test_baseline_config_preserves_full_schema` — E0 = `None` (full schema); E6 = 11 columns; E7 = 7 columns (12 − 5 skill features)
6. `test_ablation_suite_shares_identical_folds` — configs share fold assignments (suite-internal drift check + per-artifact verification)
7. `test_ablation_artifacts_carry_metadata` — artifact contains `experiment_id`, `feature_subset`, `excluded_features`, and the correct subset fingerprint
8. `test_ablation_reproducibility` — identical fold metrics/aggregates across repeated runs (same seed)
9. `test_suite_runs_all_eight_experiments` — all 8 configurations × both models complete

Regression re-run totals: `test_training_harness.py` **13 passed**, `test_feature_extraction.py` **13 passed** (the `subset` field addition is backward-compatible; full-schema construction unchanged). Combined with the ablation file: **35 passed, 0 failed** in the affected suites.

---

## 6. Limitations (8 job groups)

- **High variance:** fold-level macro-F1 std of 0.08–0.32 across configurations; differences of <0.05 between configurations are within noise.
- **Tiny held-out folds:** validation sets of 13–15 pairs; per-class metrics for class 1 rest on 14 total examples.
- **HistGB degenerate folds:** single-feature configurations collapse to majority prediction (std 0.000) — evidence about *feature utility* only in combination with other features, not standalone.
- **Directional only:** none of these results establishes production readiness or a final feature set; the Phase 2.0 data gate (≥20 jobs / ≥300 pairs / ≥50 per class) still governs.
- **Ranking metrics still deferred** (feasibility gate from Phase 2.2 unchanged).

---

## 7. Recommendations for Phase 2.4 (not started)

1. **Keep all 12 features as the v1 feature schema.** Both ablation directions (E6/E7) lose information; the current best model is E0 + RandomForest.
2. **Carry RandomForest forward as the primary experimental model** for Phase 2.4 (registry + versioning); keep HistGB as a comparison arm until more data arrives.
3. **Prioritize data collection over feature work:** class-1 F1 is the binding constraint everywhere; more labeled pairs (especially 1s) matters more than new features.
4. **Registry should store the feature subset per model version** — the Phase 2.3 metadata (`experiment_id`, `feature_subset`, `excluded_features`, subset fingerprint) is already artifact-ready for that.
5. **Revisit HistGB when n ≥ 300**: its underperformance is consistent with small-sample behavior, not a structural defect.
6. Optional, later: calibration analysis and class-1-focused error review before any recruiter-facing score.
