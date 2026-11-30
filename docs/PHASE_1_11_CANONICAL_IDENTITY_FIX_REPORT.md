# ML Phase 1.11 — Canonical Identity Fix Report

**Date:** 2026-11-26
**Scope:** Implement the verified `(None, None)` identity-collision fix from `docs/PHASE_1_11_DASHBOARD_CLI_METRICS_INVESTIGATION.md`, add growth-report consistency checks, regression tests, and re-verify the canonical export.

No database schema changed; no evaluation labels touched; no allowlist entries changed; no legacy IDs fabricated; no model training.

---

## 1. Implementation

### `src/ml_project/canonical_labels.py` — `load_database_labels()` (identity fix)

Key generation changed from:

```python
key = (job.legacy_job_id, candidate.legacy_candidate_id)   # NULLs collapse
```

to a collision-safe composite identity built from the actual job/candidate UUIDs, with legacy IDs preserved as metadata:

```python
job_key = job.legacy_job_id or str(job.id)
candidate_key = candidate.legacy_candidate_id or str(candidate.id)
key = (job_key, candidate_key)
```

Guarantees:

- **Original dataset** records keep their legacy reconciliation keys (`J###`/`C###`) and reconcile against the CSV exactly as before.
- **UUID-native records** (production collection, dashboard test) each get their own distinct UUID-based key — unrelated records can never merge because their legacy IDs are NULL.
- `has_legacy_mapping`, `db_job_uuid`, `db_candidate_uuid`, `workspace_id`, `association_id` metadata unchanged; REVIEWED-status filtering, note collection, and provenance unchanged.
- Conflict detection (CSV-vs-DB disagreement, multiple distinct DB labels per pair) operates on the true pair identity, so it is strictly more precise than before.

### `src/ml_project/cli.py` — growth-report consistency checks

- New `_cohort_consistency_check()` validates, after every run:
  1. `sum(cohort unique_pairs) == total database associations` (new `db_pairs_total` field, queried directly).
  2. `sum(cohort reviewed labels) == verified canonical records`.
  3. `canonical export rows == verified pairs`.
- New `db_pairs_total` and `db_reviewed_total` fields make DB-wide counts directly visible in the report.
- New `training_safe` field: `{pairs, dashboard_test_pairs_excluded}` — training-eligible pairs always exclude the dashboard-test cohort.
- Any inconsistency is written to `metrics["consistency_warnings"]` and printed as `CONSISTENCY WARNING: …` instead of silently producing misleading numbers.

No changes to `cohort_metrics.py` or `dataset_cohorts.py` were needed.

---

## 2. Regression tests (`tests/test_canonical_identity.py`, 8 tests — all passing)

| Test | Proves |
| --- | --- |
| `test_regression_two_legacy_less_pairs_never_merge` | **Reproduces the original `(None, None)` collision**: two legacy-less pairs with labels 2 and 0 produce two distinct canonical rows (label pool `[0, 2]`), not one merged row labeled 0; no false conflict. |
| `test_ten_legacy_less_associations_remain_ten_pairs` | 10 legacy-less associations → 10 entries, 10 canonical rows, 10 unmapped issues, and each pair keeps its own label (`[0,0,0,0,1,1,1,2,2,2]`). |
| `test_production_records_exported_with_uuid_keys` | Production pair exported with UUID keys, `label_source=database`, `reconciliation_status=unmapped`. |
| `test_original_dataset_records_retain_legacy_mappings` | Legacy pair keeps `J###/C###` keys, `has_legacy_mapping=True`, CSV reconciliation `matched`, 0 conflicts. |
| `test_conflicted_legacy_pair_still_excluded` | Stale-CSV conflict (J005×C012 pattern) still excluded from canonical. |
| `test_no_duplicate_pairs_exported` | Mixed legacy + legacy-less fixture exports 3 unique rows, no duplicates. |
| `test_dashboard_test_exclusion_still_works` | Allowlist intact; cohort split dashboard_test=1 / production=1; training view keeps only the production row. |
| `test_cohort_totals_reconcile_with_overall_totals` | Cohort pair sum == canonical rows == verified labels == report total (4/4/4). |

One existing Phase 1.10 test was updated to match the corrected behavior: `test_unmapped_record_flagged_but_exported_with_uuid_fallback` now expects **2** unmapped records (test pair + production pair in its fixture) instead of 1 — previously both collapsed into one.

---

## 3. Verification — `ml-project growth-report --export`

Live run results (all match the investigation's expected values):

| Metric | Expected | Actual |
| --- | --- | --- |
| Total database pairs | 70 | **70** (`db_pairs_total`) |
| Reviewed pairs | 70 | **70** (`db_reviewed_total`) |
| Original dataset | 60 | **60** (60 labels, dist 0:39/1:11/2:10) |
| Dashboard test | 1 | **1** (1 label, dist 0:0/1:0/2:1) |
| Production collection | 9 | **9** (9 labels, dist 0:4/1:3/2:2) |
| Conflict-free canonical records | 70 | **70** (verified pairs) |
| Training-eligible pairs | 69 | **69** (`training_safe.pairs`) |
| Training-eligible distribution | 42 / 14 / 13 | **42 / 14 / 13** |
| Unresolved conflicts | 0 | **0** |
| Unmapped (legacy-less records) | 10 | **10** — now agrees with the dashboard |
| Dashboard-test records excluded from training | 1 | **1** (`dashboard_test_pairs_excluded`) |
| Consistency warnings | none | **none** |

### Canonical CSV verification (`data/ml/canonical_evaluation_labels.csv`)

- **70 rows** (was 61) — all conflict-free verified pairs present.
- **0 duplicate `(job_id, candidate_id)` rows.**
- All 9 production-collection pairs present with their true DB labels (0:4, 1:3, 2:2).
- The dashboard-test row now carries its true label **2** (was the collapsed 0) and remains the sole `unmapped`-status row group member per pair (test pair + 9 production pairs individually flagged, per existing policy).
- Training dataset derived from the CSV by excluding the dashboard-test job UUID (`21f410a9-487e-43dd-84f0-c99ac0b5e29f`): **69 rows, distribution 42/14/13** — exactly the dashboard-test pair excluded, nothing else.

### Dashboard/CLI agreement (post-fix)

| Metric | Dashboard | CLI | Match |
| --- | --- | --- | --- |
| Total/reviewed pairs | 70/70 | 70/70 | ✓ |
| Label distribution | 0:42, 1:14, 2:14 | 0:42, 1:14, 2:14 | ✓ |
| Unmapped records | 10 | 10 | ✓ |
| Conflicts | 0 | 0 | ✓ |

---

## 4. Full test results

| Suite | Result |
| --- | --- |
| `tests/test_canonical_identity.py` | **8 passed** |
| `tests/test_canonical_labels.py` | 15 passed, 1 failed |
| `tests/test_dataset_cohorts.py` | **11 passed** |
| `tests/test_evaluations_api.py` | **25 passed** |
| `tests/test_csv_migration.py` | **22 passed** |
| **Total** | **81 passed, 1 failed** |

The single failure (`test_readiness_distinguishes_reviewed_from_conflict_free`) was verified pre-existing on the unmodified baseline (via `git stash`) in the Phase 1.10 work and is unrelated to identity handling: it exercises a two-reviewer disagreement scenario in the readiness endpoint and does not touch `load_database_labels` grouping.

---

## 5. Final verified counts

| Population | Pairs | 0 | 1 | 2 |
| --- | --- | --- | --- | --- |
| Database associations / reviewed labels | 70 / 70 | 42 | 14 | 14 |
| `original_dataset` | 60 | 39 | 11 | 10 |
| `dashboard_test` (excluded from training) | 1 | 0 | 0 | 1 |
| `production_collection` | 9 | 4 | 3 | 2 |
| Canonical export (conflict-free) | 70 | 42 | 14 | 14 |
| **Training-eligible** | **69** | **42** | **14** | **13** |

Restrictions honored throughout: labels untouched, no schema change, no duplicate evaluations, no fabricated legacy IDs, allowlist unchanged, no training, existing application behavior preserved.
