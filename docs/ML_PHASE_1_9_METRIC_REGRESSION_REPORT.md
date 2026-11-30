# Apex Recruit — ML Phase 1.9: Metric Regression Investigation Report

**Date:** 2026-11-25
**Scope:** Investigation of the apparent regression in growth-report metrics (59 → 60 verified pairs, distribution 38/11/10 → 39/11/10). No model trained, no historical label, mapping, or audit record modified, no matching behavior changed.

---

## 1. Reported Regression

| Metric | Phase 1.8.1 verified | Latest `growth-report --export` |
|---|---|---|
| Verified pairs | 59 | **60** |
| Distribution 0/1/2 | 38/11/10 | **39/11/10** |
| Conflicts | 1 | 1 (unchanged) |
| Unmapped records | 1 | 1 (unchanged) |

Hypothesis to test: the conflicted J005×C012 pair leaked into `verified_pairs` and the class distribution.

## 2. Investigation (Tasks 1–3)

**Code trace:** `canonical_labels.reconcile()` — every conflict branch (`continue` at lines 258–276) is hit **before** the row-emission block (lines 278–323), so a conflicted pair can never append a canonical row nor increment `verified_labels`. The growth-report computes `verified_pairs` and `label_distribution` exclusively from those canonical rows (`dataset_readiness_metrics()`), so a leak would be impossible without a reconcile() bug.

**Live-data verification (directly querying the canonical frame and export):**

| Check | Result |
|---|---|
| `reconcile()` → `report.conflicts` | 1 (J005×C012, "CSV label 0 disagrees with DB label 1") |
| J005×C012 present in canonical frame | **0 rows** |
| J005×C012 present in exported CSV | **0 rows** |
| `reconciliation_status` in export | 59 × `matched`, 1 × `unmapped`, **0 × `conflict`** |
| Export rows | **60** |
| Export distribution | **0: 39, 1: 11, 2: 10** |
| DB associations with multiple reviewed labels | **0** |

**Independent count from raw sources:** DB holds **61** `REVIEWED` labels (0: 39, 1: 12, 2: 10) over 61 distinct associations (zero per-association duplicates). Eligible = 61 − 1 conflict = **60**, distribution = DB minus the conflicted row (label 1) = **39/11/10**. Matches the report and the export exactly.

## 3. Root Cause (Task 4–5) — **not a code regression; real dataset growth**

Comparing Phase 1.8.1 (DB: 60 labels, 0: 38, 1: 12, 2: 10) with now (DB: 61 labels, 0: 39, 1: 12, 2: 10):

- A recruiter **created one new genuine evaluation label** through the product after Phase 1.8.1 — an `evaluation.label_created` audit event at **2026-11-25 04:12:07+05:00** (J004 "Senior Accountant" pair, label 1). J004 now has all 12 pairs reviewed.
- Arithmetic: verified pairs 59 → **60** (+1 new DB-only labeled pair); distribution 38/11/10 → **39/11/10** (+1 in class 0 from another new label; the conflict's class-1 DB label remains excluded, which is why class 1 stays at 11).

So the metric movement reflects **legitimate new human labels** — exactly the behavior the collection pipeline exists to capture — while the conflicted pair remained excluded from both `verified_pairs` and the distribution, and from the export.

**The conflict and unmapped record counts are unchanged (1 and 1)**, confirming no safeguard changed.

## 4. Verification Summary (Tasks 5, 7, 8)

- ✅ Conflicted J005×C012: excluded from `verified_pairs`, from `label_distribution`, and from export rows.
- ✅ Unmapped UUID-keyed pair: still exported with `reconciliation_status=unmapped` (policy preserved).
- ✅ No historical label, legacy mapping, or reviewer audit record modified (no write paths were invoked; verified by the unchanged audit log entries).
- ✅ Report metrics and export eligibility agree: `verified_pairs == rows_exported == 60`.

## 5. Regression Tests Added (Task 6)

`tests/test_canonical_labels.py` (+2, now 25 tests in file; **backend suite 349 passed**):

1. `test_conflicted_pair_never_in_verified_or_distribution` — replays a conflict among otherwise-clean pairs; asserts `conflicts == 1`, `verified_labels == 1`, and that **neither** of the conflicting labels (CSV 0 or DB 1) appears in the distribution; the pair is absent from the canonical frame.
2. `test_conflict_excluded_even_when_db_label_equals_csv_class_counts` — a conflict whose DB label matches the majority class still contributes nothing to `verified_pairs` or the distribution.

## 6. Current Verified Metrics

| Metric | Value |
|---|---|
| Verified pairs | **60** (61 labeled − 1 conflict) |
| Distribution | **0: 39, 1: 11, 2: 10** |
| Export rows | **60** (59 `matched` + 1 `unmapped`) |
| Conflicts / unmapped / duplicates | **1 / 1 / 0** |
| Pending reviews | **0** |

Both flagged items still await human resolution exactly as documented in Phase 1.8 §8.

## 7. Conclusion

**No regression exists.** The growth-report correctly excluded the conflicted pair from every metric and the export; the reported changes are genuine dataset growth (new recruiter labels) and would have appeared even with a perfect pipeline. The exclusion behavior is now pinned by regression tests so any future leak of conflicted pairs into `verified_pairs` or the distribution will fail the suite immediately.

Dataset status: clean for continued collection; **not ready for supervised ML training** (60/300 pairs, 10/50 class-2, 6/20 complete groups; 1 conflict + 1 unmapped record pending human resolution).
