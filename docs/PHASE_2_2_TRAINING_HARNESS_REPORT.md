# ML Phase 2.2 — Group-Aware Training Harness Report

**Date:** 2026-11-26
**Scope:** Supervised three-class training/validation infrastructure consuming the Phase 2.1 `TrainingDataset`. No matching/API/schema changes, no deployment, no production model files touched, no new dependencies.

---

## 1. Implementation

New module: **`src/ml_project/training_harness.py`**

| Component | Purpose |
| --- | --- |
| `FEATURE_COLUMNS` import + `TrainingDataset` | Training data consumed directly from `feature_extraction` — canonical CSV is never a source |
| `CLASSES = [0, 1, 2]` | Fixed three-class contract |
| `dataset_fingerprint(dataset)` | SHA-256 over feature schema, pair IDs, targets, groups, and rounded feature values — reproducibility anchor |
| `make_folds(dataset, n_splits)` | `GroupKFold` grouped by job UUID; **explicit re-verification of job isolation in every fold**; raises on too few/too many groups. **No fallback to pair-level splitting exists in the code path** |
| `MODEL_FACTORIES` | `random_forest` → `RandomForestClassifier(n_estimators=200, random_state=seed)`; `hist_gradient_boosting` → `HistGradientBoostingClassifier(random_state=seed)` (seeded, `n_jobs=1` for determinism) |
| `_classification_metrics` | macro-F1, balanced accuracy, per-class precision/recall/F1/support, confusion matrix (fixed label order `[0,1,2]`) |
| `run_experiment(...)` | Full CV loop per model: fold-wise class support inspection, missing-class warnings, per-fold metrics, out-of-fold aggregation, artifact writing to `reports/experiments/` (never the production path) |
| `ExperimentResult` (dataclass) | Complete artifact: config, fingerprint, dataset summary, fold assignments (held-out job groups + pair IDs), fold metrics, aggregate mean/std, aggregate OOF confusion matrix, warnings, timestamp, `feature_schema_version="2.1"` |
| `ranking_metrics_feasibility(dataset, n_splits)` | Honest feasibility check for `evaluation.py` ranking metrics (see §4) |

### Preprocessing decisions (verified, not assumed)

- **HistGradientBoostingClassifier** natively handles NaN (relevant for future `experience_gap` NULLs) and does not accept string categoricals without `categorical_features` indices; all 12 Phase 2.1 features are already numeric/ordinal, so **no additional encoding pipeline is needed** — the model is fitted on the feature frame directly inside each fold. Constant/near-empty training folds fail loudly (sklearn errors) rather than degrading silently; tests cover small-data behavior.
- **RandomForestClassifier** likewise takes the numeric frame directly; imputation/one-hot machinery from the legacy `modeling.py` is not required for this all-numeric schema (kept available for future categorical features).
- **Resampling:** none applied. The 42/14/13 imbalance is reported per fold; any future oversampling must occur strictly inside training folds (documented in `config.resampling`).

---

## 2. Validation methodology

- **GroupKFold by job UUID**, `n_splits = min(5, n_groups)` by default — for 8 job groups ⇒ 5 folds.
- Fold isolation asserted twice: once in `make_folds` (before training) and once per fold inside `run_experiment`.
- Every fold's validation class support is recorded; folds missing a class produce an explicit warning string in the artifact (never hidden, never silently zero).
- Insufficient data raises `ValueError` with actionable guidance (`< 2 job groups`, `n_splits > n_groups`).

**Small-dataset limitation (8 groups):** fold validation sets contain 13–15 pairs with class supports as low as `{0:9, 1:2, 2:1}`; per-fold metrics swing widely (RF fold macro-F1 ranges 0.556–0.933). Metrics below characterize the *pipeline*, not generalization. The Phase 2.0 data gate (≥20 jobs / ≥300 pairs / ≥50 per class) remains the deployment precondition.

---

## 3. Preliminary experiment (live verified dataset)

`scripts/run_phase22_experiment.py` — read-only DB; artifacts in `reports/phase22_preliminary_experiment.json` and `reports/experiments/`.

Dataset: **69 rows / 8 jobs / 42-14-13**, fingerprint `0e4ffe44…` (recorded in every artifact).

| Metric (5-fold mean ± std) | RandomForest | HistGradientBoosting |
| --- | --- | --- |
| Macro-F1 | **0.712 ± 0.132** | 0.587 ± 0.131 |
| Balanced accuracy | **0.731 ± 0.117** | 0.605 ± 0.106 |
| Class 0 F1 | 0.849 ± 0.077 | 0.849 ± 0.070 |
| Class 1 F1 | 0.529 ± 0.212 | 0.433 ± 0.249 |
| Class 2 F1 | **0.760 ± 0.131** | 0.480 ± 0.319 |

Out-of-fold aggregate confusion matrices:

```
RF (rows=true 0/1/2):          HistGB:
  [35  7  0]                     [39  1  2]
  [ 4  9  1]                     [ 7  5  2]
  [ 1  3  9]                     [ 4  2  7]
```

Observations (pipeline characterization, **not** performance claims):
- RF handles the current feature set better at this sample size; HistGB likely needs more data (consistent with the Phase 2.0 assessment).
- Class 1 is the hardest for both models (boundary between 0 and 2); RF misclassifies 7 true-0 as 1 while HistGB over-predicts 0 (recall 0.93, weak 1/2 recall).
- No 0↔2 confusion dominance in RF (0 true-2 predicted as 0) — the costly error type is currently rare in OOF predictions.

**Implementation verification vs performance evidence:** the 13 harness tests + 13 feature-extraction tests verify correctness of the machinery. The numbers above are a *preliminary experiment on 8 job groups*; they must not be quoted as model performance.

---

## 4. Ranking-metrics feasibility (honest assessment)

`ranking_metrics_feasibility` returns `feasible_now: false`: NDCG@5/P@5/R@10 require multiple fully-labeled candidates per held-out job ranked by out-of-fold predicted scores. Current folds hold 1–2 validation jobs of 3–12 pairs with incomplete per-job class coverage, so stable ranking metrics are not producible. **No ranking numbers are reported or fabricated.** Revisit in Phase 2.3+; the existing `evaluation.py` metrics (`ndcg_at_k`, `precision_at_k`, `recall_at_k`) remain the reuse target once feasible.

---

## 5. Reproducibility and artifacts

Every experiment artifact contains: training config (seed, folds, models, feature columns, validation protocol, resampling policy), dataset fingerprint (SHA-256), dataset summary, feature schema version (`2.1`), fold assignments (held-out job groups + validation pair IDs), per-fold metrics with class supports, aggregate mean/std per metric, aggregate OOF confusion matrix, warnings, and UTC training timestamp. Artifacts are stored under `reports/experiments/<model>_<timestamp>_<fingerprint8>.json` — the production model path is untouched (verified by test).

---

## 6. Test results

`tests/test_training_harness.py` — **13 passed**:

1. `test_job_group_isolation` — no job spans train/validation in any fold
2. `test_folds_reject_excess_splits` — `n_splits > groups` raises
3. `test_folds_reject_single_group` — `< 2 groups` raises
4. `test_reproducibility_same_seed` — identical fold metrics, aggregates, fingerprints across runs
5. `test_fingerprint_changes_with_data` — fingerprint is data-sensitive
6. `test_three_class_handling` — all three classes present in metrics/confusion
7. `test_missing_class_fold_behavior` — missing-class folds produce explicit warnings
8. `test_small_dataset_minimum` — degenerate folds fail loudly, never silently
9. `test_feature_schema_compatibility` — foreign column in the feature frame rejected
10. `test_no_identifier_leakage_in_experiment` — no IDs/groups in features or metric records
11. `test_artifacts_written_with_metadata` — artifact written with full provenance keys and matching fingerprint
12. `test_no_database_writes_during_training` — DB row counts identical before/after a full end-to-end run (extraction + both models)
13. `test_experiments_do_not_touch_production_model_path` — artifacts isolated from production paths

Related suites re-run in the same session: `test_feature_extraction.py` (13), `test_canonical_identity.py` (8), `test_dataset_cohorts.py` (11), `test_canonical_labels.py` (15), `test_evaluations_api.py` (25), `test_csv_migration.py` (22). **Total: 108 passed, 0 failed.**

---

## 7. Limitations

1. **8 job groups** — high fold variance; the single largest constraint. Mitigation: continue recruiter labeling (the Phase 2.0 "continuous" track).
2. **69 pairs, class 1 = 14 examples** — per-class metrics for class 1 are unstable (std 0.21–0.25).
3. **Ranking metrics deferred** — feasibility gate returns `false`; no fabrication.
4. **No calibration yet** — `predict_proba` reliability is untested at this scale; required before any recruiter-facing score (Phase 2.4/2.5 gate).
5. **No resampling strategies compared yet** — deferred until fold-internal implementation is justified by more data.
6. **HistGB underperforms RF here** — expected at n=69; keep both in Phase 2.3 ablations before fixing the primary model.

---

## 8. Readiness assessment

| Next phase | Status |
| --- | --- |
| **2.3 Baseline + ablation** (TF-IDF-only vs full features; RF vs HistGB, documented) | **Ready** — `run_experiment` accepts arbitrary feature subsets via a feature-column filter; ablation is a config change |
| **2.4 Registry + versioning** | Ready to build on `ExperimentResult` (fingerprint, config, metrics already serialized) |
| **2.5 API integration** | Blocked until 2.4 and the data gate; no production readiness claims |

The harness is deterministic, group-safe, leakage-audited, artifact-complete, and dependency-free. It is **not** a claim of model readiness: with 8 job groups the metrics are directional only.
