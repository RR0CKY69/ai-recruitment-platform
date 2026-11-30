# ML Phase 1.10 — Dataset Cohort Report

**Date:** 2026-11-25
**Scope:** Separate the original recruitment dataset records from dashboard test records, establish explicit provenance, and extend dataset readiness reporting per cohort.

---

## 1. Objective

Establish reliable separation between:

1. **`original_dataset`** — the five original jobs (J001–J005) and their 60 candidate-job pairs from the legacy CSV migration.
2. **`dashboard_test`** — the manually created Full Stack Software Engineer job, Muhammad Salman Azhar candidate, and their single test association and evaluation.
3. **`production_collection`** — future genuine recruitment jobs, candidates, and evaluations.

Cohorts are identified by **explicit UUID provenance** (a fixed, audited allowlist), never by job titles, candidate names, or creation dates.

---

## 2. Task 1 — Exact database record identification

All records were confirmed by database inspection (raw UUID lookups, not names):

| Record | Table | UUID |
| --- | --- | --- |
| Test job ("Full Stack Software Engineer") | `jobs` | `21f410a9-487e-43dd-84f0-c99ac0b5e29f` |
| Test candidate ("Muhammad Salman Azhar") | `candidates` | `a6394dda-c6cf-4233-97b0-6d66423abbcf` |
| Test JobCandidate association | `job_candidates` | `07adbfcd-f3ed-4679-a33f-6470a0d98f5a` |
| Test EvaluationLabel (label = 2, REVIEWED) | `evaluation_labels` | `b34695a9-78cb-4620-9ac7-f43ee82f6d79` |
| Test EvaluationNote ("Good Fit") | `evaluation_notes` | `8867faa0-9043-4e4e-9200-d041bcdac372` |
| Reviewer (only user who created test records) | `users` | `9a0a388f-2900-441b-bf1f-24186abfc99e` |
| Workspace (Global Talent Solutions) | `workspaces` | `343cf5c0-363f-4933-943e-43b76d54bd0a` |

### Creation timestamps (all +05:00)

| Record | created_at |
| --- | --- |
| Test candidate | 2026-11-05 03:17:45.740321 |
| Test job | 2026-11-05 03:19:39.580916 |
| Test association | 2026-11-05 03:20:08.047571 (updated 2026-11-06 18:35:29.943783, stage `HIRED`) |
| Test evaluation label | 2026-11-05 03:20:49.055470 |

### Relevant audit events

| Action | Entity ID | Timestamp |
| --- | --- | --- |
| `matching.run` (job `21f410a9…`, candidate_count 1) | `1c4f8bef-5449-4fbc-828e-c2a83f364c7e` | 2026-11-05 03:20:26.297200 |
| `evaluation.label_created` (label `b34695a9…`, relevance 2) | `8ce0a91b-4384-44bb-8d6e-d731088e08ad` | 2026-11-05 03:20:49.057666 |
| `shortlist.added` | `2e70ac3d-f96f-42a8-9cb3-d7cf9e009ce4` | 2026-11-05 03:20:35.862893 |

### Confirmation: exactly one additional test pair

The database contains **6 jobs / 13 candidates / 61 associations / 61 REVIEWED evaluation labels**. Exactly **one** association belongs to the test job and test candidate pair (`07adbfcd…`). The other 60 associations belong to the legacy-mapped original dataset. This is confirmed as exactly **1 additional dashboard test pair**.

Key provenance signals (cross-checked, not used as classification rules):

- Test job and candidate both have `legacy_job_id`/`legacy_candidate_id` = `NULL` (dashboard-created), unlike the 5 original jobs (J001–J005) and 12 original candidates (C001–C012).
- All test records were created by the single reviewer user (`9a0a388f…`), the workspace creator.
- One `matching.run` with candidate_count 1 (the test job has exactly one candidate) versus candidate_count 12 for each original job.

---

## 3. Task 2 — Dataset cohorts (smallest safe implementation)

Two new modules, **no database migration**:

### `src/ml_project/dataset_cohorts.py`

- `Cohort` enum: `original_dataset` / `dashboard_test` / `production_collection`.
- `DASHBOARD_TEST_RECORDS`: explicit, commented UUID allowlist captured during the Phase 1.10 audit.
- Classification precedence:
  1. Association/job/candidate UUID in the test allowlist → `dashboard_test` (allowlist wins even over legacy mapping).
  2. Both entities have legacy IDs → `original_dataset`.
  3. Otherwise → `production_collection`.
- Helper functions: `classify_record`, `job_cohort`, `candidate_cohort`, `association_cohort`, `association_cohort_from_uuids`.

### `src/ml_project/cohort_metrics.py`

- `cohort_metrics(canonical, report, session)` computes per-cohort metrics from the database plus the existing reconciliation output.

Explicit-provenance guarantees:

- Test status is **never** inferred from titles, names, or dates (regression-tested: a newly created job titled "Full Stack Software Engineer" with a candidate named "Muhammad Salman Azhar" but different UUIDs classifies as `production_collection`).
- Future genuine records (no legacy IDs, not allowlisted) default to `production_collection` — no code change needed when production collection starts.

---

## 4. Task 3 — Dataset readiness reporting

`ml-project growth-report` now emits a `cohorts` section (per cohort: `unique_pairs`, `label_distribution`, `jobs_represented`, `complete_job_groups`, `pending_evaluations`, `conflicts`, `unmapped_records`) plus `test_pair_excluded_from_training`, and prints cohort summary lines. `scripts/verify_cohorts.py` demonstrates the **training-safe view** that excludes the `dashboard_test` cohort from any supervised training export while the full canonical dataset (including the test row) remains visible to recruiters — normal application behavior is unchanged; test records are not hidden.

---

## 5. Task 4 — Verification of existing data (independently recalculated)

Recalculated directly from the database (`scripts/verify_cohorts.py`, output `reports/phase110_verification.txt`):

| Metric | Value |
| --- | --- |
| Jobs | 6 total = 5 original + 1 dashboard_test + 0 production |
| Candidates | 13 total = 12 original + 1 dashboard_test + 0 production |
| Associations (pairs) | 61 total = 60 original + 1 dashboard_test + 0 production |
| REVIEWED evaluation labels | 61 total = 60 original + 1 dashboard_test |

Per-cohort detail:

| Cohort | Unique pairs | Label distribution (0/1/2) | Jobs | Complete groups | Pending | Conflicts | Unmapped |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `original_dataset` | 60 | 39 / 12 / 9 | 5 | 5 | 0 | 1 | 0 |
| `dashboard_test` | 1 | 0 / 0 / 1 | 1 | 1 | 0 | 0 | 0 |
| `production_collection` | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 | 1 |

### J005 × C012 conflict

The reconciliation flags exactly **1 conflict**: `J005` × `C012`, "CSV label 0 disagrees with DB label 1." The pair is excluded from the canonical dataset (`verified_labels` = 60), so it is **excluded from clean ML labels**. No automatic resolution; the conflict remains open for human resolution.

### Unmapped record

Exactly **1 unmapped record**: the dashboard-test pair, whose job/candidate have no legacy ID mapping. Per existing policy it is flagged (`unmapped`) in the reconciliation issues while still being exported with UUID fallback keys — and, with the Phase 1.10 cohort separation, it is additionally excluded from training exports as `dashboard_test`. No legacy mapping was invented.

### Corrected ML readiness metrics

| Metric | Value |
| --- | --- |
| Verified (clean, conflict-free) pairs | **60** |
| Label distribution of clean pairs | 0: 39, 1: 11, 2: 10 |
| Jobs represented (canonical keys) | 6 (5 original legacy + 1 UUID fallback) |
| Conflicts (excluded) | 1 (J005 × C012) |
| Unmapped records (flagged) | 1 |
| Pending reviews | 0 |
| Training-safe pairs (excluding `dashboard_test`) | **59** (0: 39, 1: 11, 2: 9) |

Rationale for 61 reviewed labels vs 60 clean pairs: one of the 61 REVIEWED labels belongs to the conflicting J005 × C012 pair and one belongs to the dashboard-test pair, so 59 remain eligible for training after excluding both; 60 remain eligible if the dashboard-test row were ever deemed acceptable, which the cohort gate forbids by default.

---

## 6. Task 5 — Tests and documentation

New test file: `tests/test_dataset_cohorts.py` (11 tests, all passing) covering:

1. **Test-pair identification** — allowlist membership by UUID; a job titled "Full Stack Software Engineer" and a candidate named "Muhammad Salman Azhar" created fresh (different UUIDs) classify as `production_collection`.
2. **Cohort separation** — full fixture separates original (4), test (1), and production (1) pairs with correct distributions, complete groups, pendings, conflicts.
3. **No test-data leakage** — training export built from canonical minus the test cohort contains zero test rows; the test row remains in the full canonical view.
4. **Original dataset preservation** — original pairs remain in the canonical dataset; conflicted pair excluded but preserved in DB.
5. **Conflict exclusion** — J003 × C003 analog of J005 × C012 excluded from canonical; pending pairs never inferred as class 0.
6. **Unmapped handling** — flagged `unmapped`, exported with UUID fallback.
7. **Workspace isolation** — cohort totals respect the database workspaces (API scoping unchanged and already covered by existing tests).
8. **Future production collection** — a new pair with no legacy IDs defaults to `production_collection`, zero test-cohort pollution.

Documentation: this report. Inspection/verification artifacts: `reports/phase110_inspection.txt`, `reports/phase110_verification.txt`, `scripts/inspect_phase110.py` (read-only), `scripts/verify_cohorts.py` (read-only).

### Full-suite status

- `tests/test_dataset_cohorts.py`: **11 passed**.
- Full non-postgres suite: **360 passed, 1 failed** — the single failure (`test_canonical_labels.py::test_readiness_distinguishes_reviewed_from_conflict_free`) reproduces on the unmodified baseline (verified via `git stash`), so it is **pre-existing and unrelated** to Phase 1.10.

---

## 7. Restrictions honored

- No test data deleted; no historical evaluations modified; no labels fabricated; no conflicts auto-resolved; no legacy mappings invented; matching algorithms untouched; authorization/audit protections untouched; no models trained; exclusion is UUID-provenance-based, never name/title-based.

---

## 8. Phase 1.10 addendum — controlled resolution of the J005 × C012 conflict (2026-11-25)

The workspace operator confirmed the correct final relevance label for J005 × C012 as **2 — Fully Relevant**. The resolution was executed with the application's own evaluation-update mechanism (`PUT /evaluations` → `upsert_evaluation`), preserving all historical audit events and creating no duplicate evaluation record.

### What was done

1. **Database label update** — the existing `EvaluationLabel` (`b68acb46-74d1-4c9f-9a2c-a050470e7f2a`, association `b68acb46` pair J005 × C012, association UUID `f9d23899-0478-42cc-a43c-cad00bb2b518`) was updated 1 → 2 via `upsert_evaluation` with optimistic-concurrency checks (`expected_updated_at`) exactly as a reviewer does through the dashboard. Only the existing row was updated — exactly **1 `EvaluationLabel` row remains for the pair**.
2. **Audit history preserved** — the update is recorded as a new `evaluation.label_updated` audit event (actor `9a0a388f-2900-441b-bf1f-24186abfc99e`, details `relevance_label: 2`); the earlier events (initial import, previous update to 1) are untouched in `audit_logs`.
3. **Legacy CSV synchronized** — the single stale row in `data/evaluation.csv` (`J005,C012,0.0,reviewed`) was corrected to `2.0,reviewed` so the canonical CSV matches the confirmed value. No other row was modified.
4. **Canonical export re-run** — `reconcile()` + `export_canonical_dataset()` regenerated `data/ml/canonical_evaluation_labels.csv`.
5. **No other evaluation touched; the dashboard-test cohort unchanged.**

### Verification results

| Check | Result |
| --- | --- |
| J005 × C012 in canonical dataset | **Yes — exactly once, `relevance_label` = 2** |
| Reconciliation conflicts | **0** (was 1) |
| Reconciliation issues | 1 (the pre-existing `unmapped` dashboard-test pair, per existing policy) |
| Canonical export rows | 61 (was 60) |
| Canonical label distribution | 0: 39, 1: 11, 2: **11** (was 2: 10) |
| Duplicate evaluation records for the pair | 0 (exactly 1 `EvaluationLabel` row) |
| Audit events for the label | 3 (`label_created`-era events preserved + new `label_updated` to 2) |
| Dashboard-test cohort | unchanged: 1 pair, 0/0/1 |

### Recalculated cohort counts (post-resolution)

| Cohort | Unique pairs | Label distribution (0/1/2) | Jobs | Complete groups | Pending | Conflicts | Unmapped |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `original_dataset` | 60 | 39 / 11 / **10** | 5 | 5 | 0 | **0** | 0 |
| `dashboard_test` (excluded from training) | 1 | 0 / 0 / 1 | 1 | 1 | 0 | 0 | 0 |
| `production_collection` | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 | 0 |

- **Training-safe pairs (excluding `dashboard_test`): 60** (0: 39, 1: 11, 2: 10) — up from 59.
- Total verified pairs including the test row: 61 (0: 39, 1: 11, 2: 11).
- Unmapped records: the dashboard-test pair remains flagged `unmapped` (unchanged policy; no legacy mapping invented).

### Test results

- `tests/test_dataset_cohorts.py`: **11 passed**.
- `tests/test_canonical_labels.py` + `tests/test_evaluation.py`: all conflict/exclusion regressions pass (the one pre-existing baseline failure `test_readiness_distinguishes_reviewed_from_conflict_free` is unrelated and still reproduces on the unmodified baseline).
- Evaluation/audit suites: `tests/test_evaluations_api.py`, `tests/test_evaluation_audit.py`, `tests/test_evaluation_review.py`, `tests/test_csv_migration.py`: **47 passed**.

Artifacts: `scripts/resolve_j005_c012_conflict.py` (uses the API mechanism, idempotent), `reports/phase110_conflict_resolution.json`.
