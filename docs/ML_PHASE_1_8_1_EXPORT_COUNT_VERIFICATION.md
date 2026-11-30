# Apex Recruit — ML Phase 1.8.1: Canonical Export Count Verification

**Date:** 2026-11-25
**Scope:** Investigation of the discrepancy between growth-report metrics (59 cleanly reconciled pairs) and the canonical CSV export (25 rows). No historical label changed, no conflict auto-resolved, no mapping invented, no safeguard weakened, no model trained.

---

## 1. Growth-Report Count Definitions (traced in `cli.py::_run_growth_report`)

| Metric | Definition | Source |
|---|---|---|
| `verified_pairs` / `verified_labels` | Canonical rows produced by `reconcile()` = labeled pairs minus conflicts and pendings | `canonical_labels.reconcile()` |
| `label_distribution` | Counts over those canonical rows | `dataset_readiness_metrics()` |
| `total_pairs` | Union of CSV-reviewed and DB association keys | `ReconciliationReport.total_pairs` |
| `pending_reviews` | DB associations with no verified label | reconcile issue `unreviewed` |
| `unmapped_pairs` | Pairs whose job/candidate lack legacy IDs | reconcile issue `unmapped` |
| `conflicts` | CSV↔DB disagreements or multiple distinct DB labels | reconcile issue `conflict` |
| `duplicate_pairs` | Always 0 — canonical output is deduplicated by construction | — |
| `export` (only with `--export`) | `{rows_exported, label_distribution, output_path}` from `export_canonical_dataset()` | — |

## 2. Export Eligibility Rules (traced in `canonical_labels.py`)

`reconcile()` emits a canonical row only when a pair has (a) a verified human label from CSV (`label_review_status == "reviewed"`, value ∈ 0/1/2) or DB (`review_status == "REVIEWED"`, value ∈ 0/1/2), and (b) it is not flagged `conflict` and not `unreviewed`. `export_canonical_dataset()` then re-validates: labels ∈ {0,1,2}, unique pairs, no missing IDs, all `reviewed`, non-empty. Workspace scope does **not** filter the export (all workspaces' verified labels are training candidates); unmapped UUID-keyed pairs **are** exported with `reconciliation_status=unmapped` (per documented policy).

## 3. Exact Explanation of the 25-Row Export — Root Cause

**The 25-row CSV was a stale artifact of the Phase 1.7 run, not an incorrect reconciliation.**

Evidence chain (live verification, 2026-11-25):

1. The last run of `growth-report --export` happened in **Phase 1.7**, when only **25 pairs** were reconciled. That run wrote 25 rows — correctly, for the data as it existed then.
2. Both Phase 1.8 growth-report runs were executed **without `--export`**, so `data/ml/canonical_evaluation_labels.csv` was never rewritten after recruiters completed the 36 pending reviews. The file still contained the Phase 1.7 snapshot while the reports showed post-review metrics.
3. A fresh run **with** `--export` (`ml-project.cli growth-report --output reports\growth\2026-11-25-postverify.json --export data\ml\canonical_evaluation_labels.csv`) produced:

| Metric | Expected (post-review data) | Actual after fresh export |
|---|---|---|
| Report `verified_pairs` | 59 | **59** |
| Export rows | 59 (59 matched + 1 unmapped, 1 conflict excluded) | **59** |
| Export distribution | 0: 38, 1: 11, 2: 10 (conflict row excluded) | **0: 38, 1: 11, 2: 10** ✅ |
| `reconciliation_status` | 58 × `matched`, 1 × `unmapped`, 0 × `conflict` | **58 / 1 / 0** ✅ |
| Duplicate pairs | 0 | **0** ✅ |
| Provenance | complete on every DB row | ✅ |

So the discrepancy was **procedural, not logical**: report counts and export logic are consistent; the exported file was simply outdated. The Phase 1.8 report's phrasing ("export holds 25 rows") mistakenly described the stale file as if it were the current export.

## 4. Count Consistency Check (Task 6–9)

- **Do report counts include records the export excludes?** No. `verified_pairs` (59) already excludes the conflict (60 labeled − 1) and pendings (0). The eligible export set is exactly: DB-labeled pairs ∪ CSV-only labeled pairs − conflicts − unreviewed = 59.
- **Independently computed eligible pairs** (from raw CSV + DB, outside `reconcile()`): **59** — matches the export row count exactly.
- **Consistency of handling:** DB labels (`REVIEWED`), CSV labels (`reviewed`), review status, and reconciliation status are filtered identically in reconcile and re-validated at export; the unmapped UUID-keyed pair is exported with `unmapped` status exactly per the documented policy (Task 8 ✅).
- **Where the stale file came from:** the CLI only writes the CSV when `--export` is passed. Nothing in `reconcile()` touches the export file, so any consumer reading the CSV without re-running `--export` sees a snapshot. This is documented behavior, now made explicit.

## 5. Correction Applied

1. **Data:** regenerated the canonical export with `--export`; `data/ml/canonical_evaluation_labels.csv` now holds **59 rows** matching the report (58 `matched` + 1 `unmapped`).
2. **Regression tests** (both passing; file suite now 23 tests, backend total **347 passed**):
   - `test_report_counts_equal_export_rows_when_exported_together` — seeded DB with reviewed/unmapped/conflicted/pending pairs + disagreeing CSV; asserts `metrics["verified_pairs"] == summary["rows_exported"]`, conflict excluded from the written CSV, `unmapped` present.
   - `test_export_row_count_matches_independently_computed_eligible_pairs` — recomputes the eligible set independently from raw CSV + DB sources and asserts equality with both the canonical frame and the export summary (including a CSV-only label path).
3. **No safeguards changed:** conflict J005×C012 remains excluded and flagged; no label or mapping was touched.

## 6. Expected vs Actual Export

| | Before investigation | After correction |
|---|---|---|
| Expected rows | 59 | 59 |
| Actual rows | 25 (stale Phase 1.7 file) | **59** ✅ |

## 7. Test Results

- `tests/test_canonical_labels.py`: **23/23 passed** (includes the 2 new Phase 1.8.1 regression tests).
- Full backend suite: **347 passed** (SQLite; `tests/postgres` remains environment-gated, pre-existing).
- Frontend unchanged; last full run 126/126 (Phase 1.8).

## 8. Conclusion

**The export is now verified correct.** The 25-row file was a stale artifact from Phase 1.7; the pipeline's counting and export logic have always agreed, and regression tests now enforce that agreement (`verified_pairs == rows_exported` on every same-run report+export). Operational rule going forward: the canonical CSV is only current immediately after a `growth-report --export` run — consumers must not treat it as continuously refreshed.
