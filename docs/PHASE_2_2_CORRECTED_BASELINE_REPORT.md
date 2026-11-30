# ML Phase 2.2 — Corrected Baseline Rerun Report

**Date:** 2026-11-26
**Experiment ID:** `phase22_corrected_tfidf_20261126`
**Scope:** Rerun of the existing group-aware supervised baseline on the corrected `TrainingDataset` (production-aligned, per-job TF-IDF corpus). No feature-schema change, no matching/API change, no registry update, no deployment, no new dependencies.
**Artifacts:** `reports/experiments/phase22_corrected_tfidf_20261126/`

> All numbers in §2–§5 are measured outputs of the harness. §6–§9 separate interpretation from measurement.

---

## 1. Dataset verification (pre-training gate)

Loaded through the unchanged `build_training_dataset()` inside a `SET TRANSACTION READ ONLY` PostgreSQL session (`transaction_read_only = on`).

| Check | Expected | Measured | Result |
| --- | --- | --- | --- |
| Training-eligible pairs | 69 | 69 | Pass |
| Job groups | 8 | 8 | Pass |
| Class distribution | 0=42, 1=14, 2=13 | 0=42, 1=14, 2=13 | Pass |
| Dataset SHA-256 | `33dbf93b…2ef4707` | `33dbf93b10bab7894870fa93cf42bb8fa281a65ca147214eac72b7c9c2ef4707` | Pass |
| Feature count / order | 12, `FEATURE_COLUMNS` order | 12, exact match | Pass |
| Identifier / label leakage | none | no forbidden columns; all 12 numeric; target/job-group/pair-ID held outside the feature frame | Pass |
| Fold construction | `GroupKFold`, 5 folds, job UUID | 5 folds; **fold validation pair IDs identical to the previous Phase 2.2 run** | Pass |
| Job isolation | no job in both train and validation | 0 overlapping groups in all 5 folds | Pass |

Fold shapes: `54/15`, `54/15`, `54/15`, `57/12`, `57/12` (train/validation).

Training was aborted by the runner if any gate failed; all gates passed before fitting.

Raw class support (not per-fold): 0 = 42, 1 = 14, 2 = 13.

---

## 2. Corrected baseline results

`GroupKFold(5)` by job UUID, seed 42, no resampling, frozen 12-feature schema. Means ± standard deviation across the 5 folds.

### RandomForestClassifier (`n_estimators=200`, `random_state=42`, `n_jobs=1`)

| Metric | Corrected |
| --- | --- |
| Macro-F1 | **0.7456 ± 0.1055** |
| Balanced accuracy | **0.7648 ± 0.1225** |
| Class 0 precision | 0.8956 ± 0.1097 |
| Class 0 recall | 0.8444 ± 0.1663 |
| Class 0 F1 | 0.8486 ± 0.0769 |
| Class 1 precision | 0.6367 ± 0.3184 |
| Class 1 recall | 0.7167 ± 0.2667 |
| Class 1 F1 | 0.5881 ± 0.1892 |
| Class 2 precision | 0.9333 ± 0.1333 |
| Class 2 recall | 0.7333 ± 0.2261 |
| Class 2 F1 | 0.8000 ± 0.1633 |

Out-of-fold aggregate confusion matrix (rows = true 0/1/2):

```
[35  6  1]
[ 4 10  0]
[ 1  3  9]
```

### HistGradientBoostingClassifier (`random_state=42`)

| Metric | Corrected |
| --- | --- |
| Macro-F1 | **0.5516 ± 0.1158** |
| Balanced accuracy | **0.5889 ± 0.0990** |
| Class 0 precision | 0.8169 ± 0.1069 |
| Class 0 recall | 0.8833 ± 0.0793 |
| Class 0 F1 | 0.8414 ± 0.0524 |
| Class 1 precision | 0.3000 ± 0.2449 |
| Class 1 recall | 0.4167 ± 0.4014 |
| Class 1 F1 | 0.3333 ± 0.2860 |
| Class 2 precision | 0.5000 ± 0.3162 |
| Class 2 recall | 0.4667 ± 0.3232 |
| Class 2 F1 | 0.4800 ± 0.3187 |

Out-of-fold aggregate confusion matrix:

```
[37  3  2]
[ 6  6  2]
[ 3  3  7]
```

No fold produced a missing-class warning for either model.

---

## 3. Previous baseline (pre-correction reference)

Source: `reports/phase22_preliminary_experiment.json`, fingerprint `0e4ffe44…dccf4a`, same 69 rows / 8 jobs / 42-14-13.

| Metric | RandomForest | HistGradientBoosting |
| --- | --- | --- |
| Macro-F1 | 0.7124 ± 0.1320 | 0.5874 ± 0.1307 |
| Balanced accuracy | 0.7315 ± 0.1168 | 0.6046 ± 0.1060 |
| Class 0 F1 | 0.8486 ± 0.0769 | 0.8487 ± 0.0698 |
| Class 1 F1 | 0.5286 ± 0.2121 | 0.4333 ± 0.2494 |
| Class 2 F1 | 0.7600 ± 0.1306 | 0.4800 ± 0.3187 |

Confusion matrices:

```
RF (previous):        HistGB (previous):
[35  7  0]            [39  1  2]
[ 4  9  1]            [ 7  5  2]
[ 1  3  9]            [ 4  2  7]
```

---

## 4. Previous vs corrected — side by side

### Headline metrics

| Metric | RF previous | RF corrected | Δ | HistGB previous | HistGB corrected | Δ |
| --- | --- | --- | --- | --- | --- | --- |
| Macro-F1 | 0.7124 ± 0.1320 | **0.7456 ± 0.1055** | +0.0332 | 0.5874 ± 0.1307 | **0.5516 ± 0.1158** | −0.0358 |
| Balanced accuracy | 0.7315 ± 0.1168 | **0.7648 ± 0.1225** | +0.0333 | 0.6046 ± 0.1060 | **0.5889 ± 0.0990** | −0.0157 |

### Per-class F1

| Class | RF previous | RF corrected | Δ | HistGB previous | HistGB corrected | Δ |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (not relevant) | 0.8486 ± 0.0769 | 0.8486 ± 0.0769 | 0.0000 | 0.8487 ± 0.0698 | 0.8414 ± 0.0524 | −0.0073 |
| 1 (partial) | 0.5286 ± 0.2121 | 0.5881 ± 0.1892 | +0.0595 | 0.4333 ± 0.2494 | 0.3333 ± 0.2860 | −0.1000 |
| 2 (full) | 0.7600 ± 0.1306 | 0.8000 ± 0.1633 | +0.0400 | 0.4800 ± 0.3187 | 0.4800 ± 0.3187 | 0.0000 |

Per-class precision/recall deltas of note:
- RF class 1 recall 0.6167 → 0.7167 (+0.1000); RF class 1 precision 0.5900 → 0.6367 (+0.0467); RF class 2 precision 0.9000 → 0.9333 (+0.0333). RF class 0 precision/recall unchanged.
- HistGB class 1 precision 0.6000 → 0.3000 (−0.3000); class 0 recall 0.9306 → 0.8833 (−0.0472); class 1/2 recall unchanged.

### Fold-level variance

| Fold | RF macro-F1 prev → corr | RF bal-acc prev → corr | HistGB macro-F1 prev → corr | HistGB bal-acc prev → corr |
| --- | --- | --- | --- | --- |
| 0 | 0.9328 → 0.9328 | 0.9167 → 0.9167 | 0.4901 → 0.6000 | 0.4861 → 0.6111 |
| 1 | 0.7806 → 0.7639 | 0.8148 → 0.8148 | 0.8000 → 0.7474 | 0.7778 → 0.7407 |
| 2 | 0.6296 → 0.6296 | 0.6296 → 0.6296 | 0.6696 → 0.4333 | 0.6296 → 0.4630 |
| 3 | 0.5556 → 0.7381 | 0.6852 → 0.8519 | 0.5359 → 0.5359 | 0.6296 → 0.6296 |
| 4 | 0.6634 → 0.6634 | 0.6111 → 0.6111 | 0.4412 → 0.4412 | 0.5000 → 0.5000 |
| **Std** | 0.1320 → **0.1055** | 0.1168 → 0.1225 | 0.1307 → **0.1158** | 0.1060 → 0.0990 |

Only fold 3 (a single validation job, 12 pairs) changed materially for RF; the three folds where RF already predicted perfectly or near-perfectly are untouched. HistGB changed in folds 0–2.

### OOF confusion movement

```
RF:     [35 7 0]      ->  [35 6 1]        HistGB: [39 1 2]  ->  [37 3 2]
        [ 4 9 1]          [ 4 10 0]                [ 7 5 2]     [ 6 6 2]
        [ 1 3 9]          [ 1 3 9]                 [ 4 2 7]     [ 3 3 7]
```

RF: one true-0 moved from predicted-1 to predicted-2, one true-1 corrected from 2 to 1. Net effect is +1 correct on class 1 and 0↔2 trade-off of one pair. HistGB: +1 correct on class 1, −1 on class 0 and −1 on class 2.

---

## 5. Cause of the change (measured evidence)

- The corrected dataset contains the **same 69 rows, same pair IDs, same targets, same job groups, and identical fold assignments**; only `tfidf_similarity` differs.
- Reconstructing the dataset with the old pair-local TF-IDF values reproduces the previous fingerprint exactly (`0e4ffe44…`), confirming no other feature, row, or label moved (verified in the preceding read-only verification step).
- All 69 pairs changed: mean absolute delta 0.0449, max 0.1138; every corrected value matches the production `match_candidates` pool score to floating-point noise (max 8.3e-17).
- Interpretation: TF-IDF is now computed once per job over **all explicitly assigned candidates** (the `run_matching` corpus) instead of per pair. Because TF-IDF weights depend on the corpus, pair-local and pool scores were never equal; the corrected version removes that train/serve skew. Metric movement below is therefore attributable to one feature's definition, not to data, folds, preprocessing, or model configuration.

---

## 6. Interpretation — what changed and why

Measured facts:

1. **RandomForest improved** on macro-F1 (+0.033) and balanced accuracy (+0.033), driven by class 1 (+0.060 F1) and class 2 (+0.040 F1), with lower fold variance (std 0.132 → 0.105).
2. **HistGradientBoosting worsened** on macro-F1 (−0.036) and balanced accuracy (−0.016), driven by class 1 precision/recall/F1 and one extra class-0 error. Its fold variance also fell (0.131 → 0.116).
3. **RF remains the stronger model on every headline metric** in both runs.
4. Class 0 metrics for RF are bit-identical to the previous run, which is expected: the labels and the other 11 features did not change, and the affected fold boundary decisions happened in classes 1/2.

Interpretation (not proof):

- A corpus-relative TF-IDF feature is more consistent across folds than a pair-local one, because the same job's candidates now share a comparable scale. This plausibly helped RF separate partial matches (class 1) in the single job that previously collapsed.
- HistGB's degradation is consistent with its known instability at 69 rows / 8 groups: a small shift in one feature's distribution can flip several leaf splits. The class-1 precision drop from 0.60 to 0.30 is driven by few examples.
- These are **5-fold OOF metrics on 8 job groups**, not a held-out test and not an estimate of production performance. No significance test is valid at this scale.

---

## 7. Limitations

1. **8 job groups, 69 pairs** — five folds place 12–15 pairs in validation, with per-class support as low as 1–2. Fold-level metrics are highly discrete; one pair can move a fold's F1 by ~0.1.
2. **Class 1 has 14 examples total** (~2–4 per validation fold) — its per-class metrics carry standard deviations of 0.19–0.40 and should not be read as stable.
3. **Single seed (42), no repeated CV** — fold-to-fold spread is reported, but there is no estimate of seed variance.
4. **No calibration** — `predict_proba` reliability is untested; required before any recruiter-facing score.
5. **Ranking metrics remain infeasible** — `ranking_metrics_feasibility` still returns `feasible_now: false` (1–2 validation jobs per fold, incomplete per-job graded labels). No NDCG/P@5/R@10 are reported.
6. **OOF aggregate confusion** pools folds of different sizes; it is descriptive, not a generalization estimate.
7. **HistGB and RF both see the same folds** — fair comparison, but shared data limitations.
8. Model selection is a **research comparison**, not a deployment decision; the Phase 2.0 data gate (≥20 jobs / ≥300 pairs / ≥50 per class) still applies.

---

## 8. Effect on the previous model-selection conclusion

**Conclusion unchanged: RandomForest is the stronger of the two models on this dataset.** Both before and after the TF-IDF correction, RF leads on macro-F1 and balanced accuracy.

Detail:
- Previous gap: macro-F1 0.7124 vs 0.5874 (+0.125 RF); balanced accuracy 0.7315 vs 0.6046 (+0.127 RF).
- Corrected gap: macro-F1 0.7456 vs 0.5516 (+0.194 RF); balanced accuracy 0.7648 vs 0.5889 (+0.176 RF).
- The RF lead **widened**, because RF improved and HistGB regressed on the corrected feature.

No recommendation to promote either model is implied: the registry snapshot was not updated, no model was trained into production, and the dataset remains far below the deployment gate. HistGB stays in the comparison set for Phase 2.3.

---

## 9. Artifacts, provenance, and integrity

New experiment directory (nothing overwritten):

| Artifact | Contents |
| --- | --- |
| `reports/experiments/phase22_corrected_tfidf_20261126/random_forest_20261125_210524_33dbf93b.json` | Full RF result: config, fingerprint, fold assignments, per-fold metrics, aggregates, confusion matrix, timestamp |
| `reports/experiments/phase22_corrected_tfidf_20261126/hist_gradient_boosting_20261125_210526_33dbf93b.json` | Full HistGB result (same schema) |
| `reports/experiments/phase22_corrected_tfidf_20261126/experiment_summary.json` | Both models, dataset verification gate, fold checks, ranking feasibility, previous-baseline reference |

Recorded in every artifact:
- `experiment_id = phase22_corrected_tfidf_20261126`
- `dataset_fingerprint = 33dbf93b10bab7894870fa93cf42bb8fa281a65ca147214eac72b7c9c2ef4707`
- seed `42`, `n_splits = 5`, models, full 12-column `FEATURE_COLUMNS`, validation protocol, resampling policy
- feature schema version `2.1`, fold assignments (held-out job UUIDs + validation pair IDs), UTC timestamp
- `HistGradientBoostingClassifier` receives `random_state=42`; `RandomForestClassifier` receives `n_estimators=200, random_state=42, n_jobs=1`

Integrity checks performed around the run:
- Pre/post SHA-256 comparison of all **221** pre-existing files in `models/registry/`, `reports/`, `data/`, and `docs/`: **0 modified, 0 missing, 0 hash or mtime changes.** Only the new experiment directory was added under `reports/experiments/`.
- Registry snapshot `suitability-rf__0.1.0-exp` unchanged: joblib `27DEAEC5…8278F`, metadata `AA0C4694…B5544`, mtime `2026-11-26 00:40:06`, recorded fingerprint `0e4ffe44…dccf4a`.
- Training ran in a read-only DB transaction; `session.new/dirty/deleted = 0/0/0`. No labels, associations, or match results were written.
- Previous experiment artifacts (`reports/phase22_preliminary_experiment.json`, all existing `reports/experiments/*.json`) were not touched.

### Tests

| Suite | Result |
| --- | --- |
| `tests/test_feature_extraction.py` | **20 passed** |
| `tests/test_training_harness.py` (incl. `test_no_database_writes_during_training`, `test_job_group_isolation`) | **13 passed**, 2 expected sklearn warnings |

The harness suite's fixed scratch paths (`reports/experiments/_test1…_test10`) were redirected to a temporary working directory for this run, so historical scratch artifacts under the project were not rewritten.

---

## 10. Status

Phase 2.2 corrected baseline is complete. Phase 2.3 ablation, registry re-registration, and any production integration were **not** started and require separate approval. The existing registry snapshot is now stale relative to the corrected dataset fingerprint but remains loadable; it should not be treated as describing the corrected baseline.
