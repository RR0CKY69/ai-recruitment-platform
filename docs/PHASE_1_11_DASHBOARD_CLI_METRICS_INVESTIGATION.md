# ML Phase 1.11 — Dashboard vs CLI Dataset Metrics Investigation

**Date:** 2026-11-26
**Type:** READ-ONLY investigation. No code, database, CSV, migration, or report files were modified. Investigation artifacts are new read-only scripts/outputs only.

---

## 1. Verdict (read this first)

**This is a genuine reporting defect in the CLI canonical pipeline, not a benign difference of definitions.**

- The **dashboard** metrics are correct for their own definition: they count all 70 workspace associations and their 70 REVIEWED labels directly from the database.
- The **CLI** `growth-report` headline (61 verified pairs; distribution 0:40, 1:11, 2:10) is **wrong**: it silently collapses the 10 database pairs that have no legacy ID mapping into **one** canonical key `(None, None)`, so 9 production-collection labels are swallowed and the surviving canonical row for that key carries the wrong label value (0, from whichever label happened to sort first — actually the dashboard-test row's label 2 is *hidden* and the pair label is reported as the minimum-sorted 0/1/2 value from the merged multi-reviewer pile).

Specifically: `canonical row for the test job = 0` in the current export, while the actual DB label for the dashboard-test pair is 2 and the 9 production pairs carry labels 2,1,0,2,1,0,1,0,0. The canonical CSV is therefore **incomplete and mislabeled** — it must not be used for training until fixed (Phase 1.12).

The unmapped-count difference (dashboard 10 vs CLI 1) is a **definition difference that is also a symptom of the same collapse**: the dashboard counts *records* without legacy IDs (correct: 10 pairs), while the CLI counts *canonical key groups* flagged unmapped, and because the 10 records collapsed into 1 key group, it reports 1.

---

## 2. Task 1 — Dashboard metric tracing (exact source)

Endpoint: **`GET /evaluations/readiness`** — `get_dataset_readiness`
File: `src/ml_project/api/routers/evaluations.py`, lines 214–370 (workspace-scoped; requires membership via `require_workspace_membership`).

Supporting functions in the same file:

| Function | Lines | Role |
| --- | --- | --- |
| `_workspace_progress_rows` | 156–171 | One row per `JobCandidate` association joined to `Job`, outer-joined to `EvaluationLabel`, filtered by `JobCandidate.workspace_id == workspace_id` |
| `_build_progress_entries` | 174–200 | Groups rows per job: `total_pairs` = distinct association ids, `reviewed_pairs` = associations with any label, `pending_pairs`, `completion_percent` |
| `_workspace_evaluation_rows` | 59–81 | (Used by list endpoint, not readiness) loads labels/notes for the pair list UI |

How each displayed metric is produced inside `get_dataset_readiness`:

| Dashboard metric | Calculation | Lines |
| --- | --- | --- |
| Total pairs (70) | `total_pairs = sum(entry.total_pairs for entry in progress)` — distinct associations in the workspace | 232 |
| Reviewed (70) | `reviewed_total = len(reviewed_association_ids)` where the ids come from **all** `EvaluationLabel.review_status == 'REVIEWED'` rows joined to associations (comment at 234–235: counts associations, not label rows) | 236–242 |
| Pending (0) | `pending_total = total_pairs - reviewed_total` | 242 |
| Completion (100%) | `reviewed_total / total_pairs * 100` (emitted in the response at 347) | 347 |
| Label distribution (0=42, 1=14, 2=14) | Iterates progress rows; `label_counts[int(label_value)] += 1` for every row with a label — **one row per association** (not per label row), so multi-reviewer pairs are not double-counted | 244–247 |
| Jobs complete (9/9) | `jobs_total = len(progress)`; `jobs_complete = sum(1 for entry in progress if entry.pending_pairs == 0)` | 365–366 |
| Unmapped records (10) | Query at 305–320: distinct associations in the workspace where `Job.legacy_job_id IS NULL OR Candidate.legacy_candidate_id IS NULL` — i.e., **counts association records missing legacy IDs** | 305–320 |
| Conflicts (0) | Detects only *multi-reviewer disagreements*: `GROUP BY job_candidate_id HAVING COUNT(DISTINCT relevance_label) > 1` (254–294). Cross-source (CSV vs DB) conflicts are explicitly out of scope here (see the `reconciliation_alert` string at 358–364) | 254–294 |

Key dashboard properties: workspace-scoped, DB-only, label-value-blind to review_status nuances (uses any label row), and its "conflicts" means reviewer disagreement, not CSV/DB mismatch.

---

## 3. Task 2 — CLI metric tracing (exact source)

Command: `ml-project growth-report --export` → `_run_growth_report` in `src/ml_project/cli.py` (lines 15–66), which calls `reconcile()`, `dataset_readiness_metrics()`, `review_progress_by_job()`, and (Phase 1.10) `cohort_metrics()`.

### `reconcile()` — `src/ml_project/canonical_labels.py` lines 181–328

1. `load_legacy_csv_labels(data_dir)` (123–138): reviewed CSV rows only (21 rows today).
2. `load_database_labels(session)` (141–178): joins `JobCandidate × Job × Candidate × EvaluationLabel × EvaluationNote` **for all workspaces**, then groups by the tuple `(job.legacy_job_id, candidate.legacy_candidate_id)` — **this is the defect**: 10 associations with `legacy_job_id IS NULL`/`legacy_candidate_id IS NULL` all produce the same key `(None, None)` and are collapsed into **one** entry.
3. Only `label.review_status == "REVIEWED"` rows enter `entry["labels"]` (line 174).
4. Merging rules (239–328):
   - CSV-only pair → csv label (`csv_only_labels`).
   - CSV pair + DB labels disagree → **conflict**, excluded.
   - CSV pair + multiple distinct DB labels → **conflict**, excluded.
   - DB-only labels → take `sorted(distinct)[0]` as the winning label (`db_only_labels`).
   - No label → pending (excluded from canonical).
5. `all_keys = set(csv_pairs) | {k for k in db_by_pair if all(k)}` (line 238): keys containing `None` are **dropped from `total_pairs`**; the `(None, None)` entry only survives because the test pair matches nothing and gets exported via the `unmapped_legacy` UUID-fallback branch (225–236, 291–294) — but only once, for the collapsed group.

### Headline metrics — `dataset_readiness_metrics()` (398–437)

| CLI metric | Source | Value today |
| --- | --- | --- |
| Verified pairs | `len(canonical)` | 61 |
| Label distribution | counts over canonical rows | 0:40, 1:11, 2:10 |
| Jobs represented | `canonical["job_id"].nunique()` | 6 |
| Pending reviews | `report.pending_reviews` | 0 |
| Unmapped | `report.unmapped_pairs` | 1 |
| Conflicts | `report.conflicts` | 0 |
| Complete job groups | CLI computes via `review_progress_by_job(session)` (369–386) — **DB-wide, all workspaces, includes UUID-keyed jobs** | 9 |

### Cohort metrics — `cohort_metrics()` (`src/ml_project/cohort_metrics.py`)

`cohort_metrics` classifies **every association in the database** (raw DB query, all workspaces) into `original_dataset` / `dashboard_test` / `production_collection` via `association_cohort_from_uuids` (Phase 1.10 allowlist; legacy-mapped → original, else production). That is why the cohort breakdown totals 70 while the headline says 61: **the cohorts are computed from the database directly, while the headline comes from the collapsed canonical dataset.**

### Are production records included anywhere?

- **Cohort breakdown / DB-based metrics:** yes (9 pairs, 9 labels — correct).
- **Headline verified pairs, label distribution, jobs represented:** no — they are lost in the `(None, None)` collapse.
- **Canonical export (`--export`):** no — the exported CSV contains only 61 rows; the 9 production labels are absent.
- **Training-safe counts (60 after dashboard-test exclusion):** no — they are also missing (correct count would be 69 = 70 − 1 test pair).

---

## 4. Task 3 — Record populations compared (read-only DB queries)

Live database state (verified via `scripts/investigate_phase111.py`, output in `reports/phase111_investigation.json`):

| Population | Associations | Reviewed labels | Pending |
| --- | --- | --- | --- |
| Total (all workspaces, DB) | **70** | **70** | 0 |
| `original_dataset` (J001–J005 × C001–C012, legacy-mapped) | 60 | 60 | 0 |
| `dashboard_test` (allowlisted pair `07adbfcd…`) | 1 | 1 | 0 |
| `production_collection` (3 new jobs × 3 candidates each, no legacy IDs) | 9 | 9 | 0 |

Production jobs verified by UUID (not by title): `3dcd52ce…`, `4789ed46…`, `22e2e09b…` — all `legacy_job_id IS NULL`, created 2026-11-25 21:17–21:27 (+05:00). Their 9 labels are all `REVIEWED`, reviewer `9a0a388f…`, values: 2,1,0 (job 1), 2,1,0 (job 2), 1,0,0 (job 3) — i.e. **0:4, 1:3, 2:2** per the raw query (`reports/phase111_investigation.json`).

**What accounts for the dashboard-vs-CLI difference (70 vs 61):**
- 9 production pairs: present in the DB, absent from the canonical dataset (collapsed into `(None, None)`).
- The collapsed entry itself: 10 labels merged under one key; `reconcile` exports only **1** row for it (UUID fallback of the first-created association — the dashboard-test pair), and the row's label is `sorted(distinct_db_labels)[0]` = **0** — not the test pair's actual label 2, and none of the production labels.

So: 61 = 60 original + 1 collapsed remnant. The 9 missing production rows are the entire 70→61 gap; additionally the 1 exported remnant has the wrong label value (see §6).

---

## 5. Task 4 — Unmapped definitions (10 vs 1)

**They are different definitions — and the CLI one is degraded by the collapse.**

| Metric | Source | Definition | Count today |
| --- | --- | --- | --- |
| Dashboard "Unmapped records" | `get_dataset_readiness` (evaluations.py 305–320) | **Records**: distinct workspace associations whose job or candidate has no legacy ID | **10** (correct) |
| CLI "Unmapped" | `reconcile()` (canonical_labels.py 225–236) | **Key groups**: `load_database_labels` entries with `has_legacy_mapping is False` — one per legacy-key group | **1** (because 10 records collapsed into the single `(None, None)` group) |

Without the collapse, the CLI would report 10 unmapped key groups (each UUID-keyed) — matching the dashboard. The Phase 1.10 report documented this same value as 1 when only the test pair lacked legacy IDs; the definition didn't change, the record population did.

Note also the dashboard's `unmapped_records` are emitted with `candidate_id="n/a"` and its per-cohort CLI counterpart attributes unmapped issues under `production_collection` (cohort_metrics.py: `metrics[issue.job_id if issue.job_id in COHORT_KEYS else "production_collection"]["unmapped_records"] += 1`) — the CLI cohort report shows `production_collection: 0 conflicts, 0 unmapped` **only because the collapsed reconcile report carries 1 unmapped issue for the test pair**, not because the definition is per-record.

---

## 6. Task 5 — Independent label distributions

Computed directly from the DB (`reports/phase111_investigation.json`), one value per association:

| Population | Pairs | 0 | 1 | 2 |
| --- | --- | --- | --- | --- |
| All 70 reviewed pairs (DB) | 70 | **42** | **14** | **14** |
| `original_dataset` | 60 | 39 | 11 | 10 |
| `dashboard_test` | 1 | 0 | 0 | 1 |
| `production_collection` | 9 | 4 | 3 | 2 |
| Training-eligible (all − dashboard_test) | **69** | **42** | **14** | **13** |

Cross-check against reported numbers:

| Metric | Dashboard | CLI | Independent (DB) | Agreement |
| --- | --- | --- | --- | --- |
| Total/reviewed pairs | 70 / 70 | 61 verified | 70 / 70 | Dashboard ✓, CLI ✗ |
| Distribution | 0:42, 1:14, 2:14 | 0:40, 1:11, 2:10 | 0:42, 1:14, 2:14 | Dashboard ✓, CLI ✗ |
| Jobs complete | 9/9 | 9 | 9/9 | both ✓ (CLI counts all workspaces/UUID jobs via `review_progress_by_job`) |
| Unmapped | 10 | 1 | 10 records | definitions differ; CLI additionally degraded by collapse |
| Conflicts | 0 | 0 | 0 multi-reviewer + 0 CSV-vs-DB (J005×C012 resolved in Phase 1.10 addendum) | both ✓ |
| Cohort totals | n/a | 60+1+9 = 70 ✓ | 70 | ✓ |

The CLI cohort numbers are right because they query the DB directly; the CLI headline is wrong because it goes through the collapsing `load_database_labels` key.

**Canonical CSV content check:** `data/ml/canonical_evaluation_labels.csv` contains 61 rows — 60 original + 1 UUID-fallback row keyed by the dashboard-test job UUID with `relevance_label = 0` and `reconciliation_status = unmapped`. It does **not** contain the 9 production pairs, and the single unmapped row's label does not match the DB (2). The CSV is incomplete and partially mislabeled → **not training-safe** despite the "training-safe view" arithmetic assuming it is.

---

## 7. Explanation of every discrepancy

| # | Discrepancy | Root cause |
| --- | --- | --- |
| 1 | 70 vs 61 pairs | `load_database_labels` groups by `(legacy_job_id, legacy_candidate_id)`; all 10 legacy-less associations share key `(None, None)` and collapse to one entry; `reconcile` then exports 1 row. 9 production labels lost. |
| 2 | 0:40,1:11,2:10 vs 0:42,1:14,2:14 | Same collapse: the 9 production labels (0:4,1:3,2:2) plus the test pair's 2 are replaced by a single row labeled `sorted(distinct)[0]` = 0. |
| 3 | Dashboard 10 unmapped vs CLI 1 | Different definitions (records vs key groups) **plus** the collapse reducing 10 groups to 1. |
| 4 | CLI cohort totals (70) ≠ CLI headline (61) | Cohorts query the DB directly (`cohort_metrics`); headline uses the collapsed canonical dataset. |
| 5 | Dashboard conflicts 0 = CLI conflicts 0 | Consistent: no reviewer disagreement in the DB and no CSV/DB mismatch remains after the Phase 1.10 resolution. |
| 6 | CLI "Complete job groups: 9" while "jobs represented: 6" | `complete_job_groups` comes from `review_progress_by_job` (DB-wide, groups by job even without legacy IDs → 9), while `jobs_represented` counts canonical keys (6). Internally inconsistent for the same reason as #4. |

---

## 8. Canonical CSV completeness

- Expected rows (all reviewed pairs, UUID-fallback keys for legacy-less pairs): **70**.
- Actual rows: **61**.
- Missing: 9 production-collection pairs.
- Incorrect: 1 row (the UUID-fallback test pair) carries label 0; DB says 2. It also inherits `review_status = reviewed` from a pile of 10 different labels spanning 4 workspaces' worth of distinct pairs — provenance in that row is not trustworthy.

---

## 9. Recommended corrections (for a future phase; not applied here)

1. **Fix the canonical key collapse (highest priority, correctness bug).** In `load_database_labels` (canonical_labels.py:157–178), group by the association's own identity when legacy IDs are absent — e.g. key on `(job.legacy_job_id or str(job.id), candidate.legacy_candidate_id or str(candidate.id))` so each legacy-less pair gets its own UUID-based key. Add a regression test: two legacy-less associations with different labels must produce two canonical rows, never one.
2. **Stop labeling the collapsed row**: the `sorted(distinct_db_labels)[0]` winner-picking must operate per association, not across a collapsed key; with the fix in (1) this hazard disappears, but keep `test_reconcile_flags_conflicting_labels`-style guards.
3. **Unify the unmapped definition** (or document both): dashboard = records missing legacy IDs; CLI = reconciliation key groups. After fix (1) both report 10 and the discrepancy disappears; keep the distinction documented in the docstrings.
4. **Make the CLI headline and cohort totals sum-consistent**: assert `sum(cohort unique_pairs) == total_pairs == reviewed + pending` in the growth report, failing loudly on drift.
5. **Training gate**: until the fix ships, treat `data/ml/canonical_evaluation_labels.csv` as **not training-safe** (missing 9 production rows; 1 row mislabeled). The Phase 1.10 dashboard-test exclusion remains correct and untouched.
6. Optional: `dataset_readiness_metrics` could gain an explicit `db_pairs_total`/`db_reviewed_total` pair of fields so CLI readers can see the 70 immediately and reconcile against the dashboard without reverse-engineering.

---

## 10. Restrictions honored

Read-only throughout: no code changes, no database writes, no CSV edits, no reconciliation runs that write, no training. `scripts/investigate_phase111.py` only reads; its output goes to `reports/phase111_investigation.json` (new file, not an overwrite of an existing report). Dashboard-test exclusion from training is preserved as-is. Records were classified only by UUID provenance and legacy-ID presence — never by names or titles.
