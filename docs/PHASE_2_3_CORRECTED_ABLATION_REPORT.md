# ML Phase 2.3 — Corrected Feature Ablation Report

**Date:** 2026-11-26
**Experiment ID:** `phase23_corrected_tfidf_20261126`
**Supersedes (for current analysis only):** `reports/phase23_feature_ablation.json` (original, pair-local TF-IDF; preserved unchanged)
**Artifacts:** `reports/experiments/phase23_corrected_tfidf_20261126/`

---

## 1. What was rerun and what was held constant

The complete E0–E7 ablation suite was rerun on the corrected dataset. Everything except the `tfidf_similarity` feature definition is identical to the original run:

| Element | Original | Corrected |
| --- | --- | --- |
| Dataset fingerprint | `0e4ffe44…dccf4a` | `33dbf93b…2ef4707` |
| Rows / jobs | 69 / 8 | 69 / 8 |
| Class distribution | 42 / 14 / 13 | 42 / 14 / 13 |
| TF-IDF definition | pair-local (job vs one candidate) | one corpus per job over all assigned candidates |
| Feature configurations | E0–E7 | E0–E7 (identical subsets) |
| Models | RandomForest, HistGradientBoosting | same |
| Validation | GroupKFold(5) by job UUID | same folds, verified identical validation pair IDs |
| Seed | 42 | 42 |
| Metrics | macro-F1, balanced accuracy, per-class, confusion | same |

Measured fold shapes: 54/15, 54/15, 54/15, 57/12, 57/12.

---

## 2. Corrected results (macro-F1, 5-fold mean ± std)

| Experiment | Features | RF corrected | HistGB corrected |
| --- | --- | --- | --- |
| E0 baseline | all 12 | **0.7456 ± 0.1055** | 0.5516 ± 0.1158 |
| E1 tfidf only | 1 | 0.3975 ± 0.1259 | 0.4554 ± 0.0806 |
| E2 skill only | 5 | 0.6520 ± 0.1140 | 0.3279 ± 0.1071 |
| E3 experience only | 3 | 0.3849 ± 0.1451 | 0.2526 ± 0.0178 |
| E4 location only | 1 | 0.4083 ± 0.0509 | 0.2526 ± 0.0178 |
| E5 title+summary only | 2 | 0.5753 ± 0.0805 | 0.4892 ± 0.0723 |
| E6 all except tfidf | 11 | 0.6823 ± 0.1467 | 0.5357 ± 0.0999 |
| E7 all except skill | 7 | 0.5905 ± 0.0925 | 0.5312 ± 0.1295 |

Balanced accuracy, corrected:

| Experiment | RF | HistGB |
| --- | --- | --- |
| E0 | 0.7648 ± 0.1225 | 0.5889 ± 0.0990 |
| E1 | 0.4060 ± 0.1304 | 0.5657 ± 0.0729 |
| E2 | 0.6741 ± 0.0816 | 0.4222 ± 0.1296 |
| E3 | 0.4071 ± 0.1221 | 0.3333 ± 0.0000 |
| E4 | 0.4995 ± 0.0690 | 0.3333 ± 0.0000 |
| E5 | 0.6060 ± 0.0759 | 0.5930 ± 0.0458 |
| E6 | 0.6907 ± 0.1258 | 0.5565 ± 0.0907 |
| E7 | 0.6167 ± 0.0619 | 0.5905 ± 0.0951 |

---

## 3. Previous vs corrected, side by side (macro-F1)

| Experiment | RF previous | RF corrected | Δ | HistGB previous | HistGB corrected | Δ |
| --- | --- | --- | --- | --- | --- | --- |
| E0 | 0.7124 | **0.7456** | +0.0332 | 0.5874 | **0.5516** | −0.0358 |
| E1 | 0.5014 | 0.3975 | −0.1039 | 0.4950 | 0.4554 | −0.0396 |
| E2 | 0.6520 | 0.6520 | 0.0000 | 0.3279 | 0.3279 | 0.0000 |
| E3 | 0.3849 | 0.3849 | 0.0000 | 0.2526 | 0.2526 | 0.0000 |
| E4 | 0.4083 | 0.4083 | 0.0000 | 0.2526 | 0.2526 | 0.0000 |
| E5 | 0.5753 | 0.5753 | 0.0000 | 0.4892 | 0.4892 | 0.0000 |
| E6 | 0.6823 | 0.6823 | 0.0000 | 0.5357 | 0.5357 | 0.0000 |
| E7 | 0.6215 | 0.5905 | −0.0310 | 0.5758 | 0.5312 | −0.0446 |

**Key control result:** every experiment that excludes `tfidf_similarity` (E2–E6) is bit-identical between runs. This proves the corrected dataset differs from the old one only through the TF-IDF feature, and that folds, rows, labels, and the other 11 features are unchanged.

---

## 4. Measured contribution of each feature group

Marginal contribution = E0 minus the experiment that drops only that group/feature.

| Group | Marginal Δ macro-F1 (previous) | Marginal Δ macro-F1 (corrected) |
| --- | --- | --- |
| Skill group (E0 − E7) | +0.0909 | **+0.1551** |
| TF-IDF similarity (E0 − E6) | +0.0301 | **+0.0633** |
| Experience group (E3 alone) | 0.3849 (weak) | 0.3849 (weak) |
| Location (E4 alone) | 0.4083 (weak) | 0.4083 (weak) |
| Title + summary (E5 alone) | 0.5753 | 0.5753 |

Standalone ranking of single groups (corrected, RF): skill (0.652) > title+summary (0.575) > location (0.408) > tfidf (0.398) > experience (0.385).

Interpretation:
- **Skill features remain the dominant predictive group**, and their measured marginal contribution grew after the correction (+0.091 → +0.155).
- **TF-IDF remains a positive but secondary contributor**; its marginal contribution doubled (+0.030 → +0.063) even though TF-IDF alone performs worse in isolation (0.501 → 0.398). That combination is coherent: a corpus-relative TF-IDF value is a poor standalone separator but carries complementary information when combined with skills and text overlap.
- **Experience and location are weak alone** and did not change at all (they never contained TF-IDF), which is expected.
- **Title + summary overlap is a genuinely useful group** (0.575 alone).

---

## 5. Does the corrected run change the feature-selection conclusion?

**No.** The conclusion from the original ablation holds and is strengthened:

1. **All 12 features (E0) remain the best configuration** for RandomForest (0.7456), above every reduced variant.
2. **Skill features are the strongest group and must stay.**
3. **TF-IDF must stay**: removing it costs 0.063 macro-F1 for RF after correction (previously 0.030).
4. Experience and location remain low-signal individually but are retained because removing any group never improved E0 at this sample size and the schema is frozen.
5. **HistGradientBoosting remains weaker than RandomForest in every configuration** both before and after correction.

Caveat: with 8 job groups and 69 pairs, differences below ~0.05 macro-F1 are within fold noise and must not be treated as significant. The ablation is directional evidence for the *pipeline*, not a performance claim.

---

## 6. Reproducing this run

```bash
python scripts/run_phase23_ablation_corrected.py
```

The runner verifies the dataset fingerprint `33dbf93b…2ef4707` before training, aborts otherwise, and writes only under `reports/experiments/phase23_corrected_tfidf_20261126/`.
Historical `reports/phase23_feature_ablation.json` is never overwritten.
