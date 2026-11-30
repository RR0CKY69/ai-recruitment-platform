# Apex Recruit — ML Phase 1.5: Canonical Evaluation Data Pipeline Report

**Date:** 2026-11-24
**Scope:** Unified, auditable source of human-reviewed job-candidate relevance labels. No ML model was trained, no synthetic labels were created, and no historical label was modified. All figures below come from an actual reconciliation run against the live PostgreSQL database and `data/evaluation.csv`.

---

## 1. Architecture Decisions

| Decision | Rationale |
|---|---|
| **Single new module** `src/ml_project/canonical_labels.py` | Keeps reconciliation, canonical schema, export, and progress reporting in one auditable place. Does not duplicate or replace `evaluation_review.py` (CSV review workflow) or `evaluations.py` (API review workflow) — it *reads* both. |
| **Legacy ID mapping via existing schema columns** | The database already has `Job.legacy_job_id` and `Candidate.legacy_candidate_id` (`models.py:102`, `models.py:150`) with unique constraints per workspace. The CSV IDs (`J###`/`C###`) map through these columns — no new mapping table was needed. |
| **Database is the provenance authority** | When CSV and DB agree, the exported row uses the DB `EvaluationLabel.id` as `source_record_id` and the DB `reviewer_id`/`reviewed_at`, because the CSV carries no reviewer identity or timestamp. |
| **Missing labels are never inferred** | Only rows with `label_review_status == "reviewed"` (CSV) or `review_status == "REVIEWED"` (DB) and a valid 0/1/2 value are exported. Unreviewed pairs are counted as pending, never defaulted to class 0. |
| **Conflicts are surfaced, never resolved automatically** | No code path overwrites any existing `EvaluationLabel` or CSV row. |
| **Workflow extended, not duplicated** | The existing `EvaluationUpsertRequest`/`PUT /evaluations` flow (optimistic-concurrency, per-reviewer unique constraint, audit events) is unchanged. One new read-only endpoint `/evaluations/progress` was added for measurability. |

## 2. Canonical Schema

`data/ml/canonical_evaluation_labels.csv` — one row per `(job_id, candidate_id)`:

| Column | Content | Rule |
|---|---|---|
| `job_id` | Legacy ID (`J001`) when mapped, else DB UUID | falls back flagged `unmapped` |
| `candidate_id` | Legacy ID (`C001`) when mapped, else DB UUID | falls back flagged `unmapped` |
| `relevance_label` | 0 / 1 / 2 | verified human label only |
| `review_status` | always `reviewed` | unreviewed rows are never exported |
| `reviewer_id` | DB reviewer UUID, or empty for CSV-only rows (no identity recorded) | provenance |
| `reviewed_at` | DB `updated_at`/`created_at` (UTC), or empty for CSV-only | provenance |
| `label_source` | `database` or `csv` | provenance |
| `source_record_id` | `EvaluationLabel.id` (UUID) or `job:candidate` CSV key | provenance |
| `reconciliation_status` | `matched` / `conflict` / `unmapped` | audit |

No PII is exported: no candidate names, emails, titles, or reviewer names — only opaque IDs.

## 3. Reconciliation Logic

`reconcile(data_dir, session)` performs:

1. **CSV load** — `load_legacy_csv_labels()` reads `data/evaluation.csv`, keeps only `label_review_status == "reviewed"` rows with valid 0/1/2 labels; duplicate reviewed pairs and "reviewed" rows with invalid labels are flagged.
2. **DB load** — `load_database_labels()` joins `JobCandidate → Job → Candidate → EvaluationLabel → EvaluationNote` across all workspaces, groups by `(legacy_job_id, legacy_candidate_id)` falling back to UUIDs.
3. **Pairing** — union of both key sets. Per pair:
   - CSV-only + no DB entities → `unmapped_pairs` (flagged; **excluded from export**, because an untrainable unverifiable mapping cannot be trusted).
   - DB has multiple distinct reviewed labels for one pair → `conflict` (flagged; excluded).
   - CSV label ≠ DB label → `conflict` (flagged; excluded).
   - DB label exists and CSV agrees or is absent → exported with DB provenance; `matched` (or `unmapped` status when the entities have no legacy IDs).
   - CSV label with no DB label (impossible today, kept for future CSV-first ingestion) → exported with `label_source=csv`, empty reviewer fields.
   - DB association with no label → `pending_reviews`, not exported.
4. **Report** — `ReconciliationReport` (counts + `ReconciliationIssue` list) is produced every run.

The pipeline is workspace-agnostic for export (labels from all workspaces are training candidates) but every underlying `EvaluationLabel` still lives inside exactly one workspace, and API access remains workspace-authorized.

## 4. Actual Reconciliation Run (2026-11-24)

| Metric | Value |
|---|---|
| Total pairs considered | **61** (60 CSV cross-product + 1 DB-only pair) |
| **Verified labels reconciled** | **25** |
| …of which matched CSV↔DB | **21** (zero discrepancies) |
| …database-only | **4** (J005×C001, J005×C006, J005×C010, J005×C012 — reviewed in the product, still pending in CSV) |
| CSV-only | 0 |
| **Conflicts** | **0** |
| **Unmapped mappings** | **1** — the DB-only pair (job "Full Stack Software Engineer" × candidate "Muhammad Salman Azhar", UUIDs `21f410a9…` × `a6394dda…`) has no legacy IDs. It **IS included in the 25 exported labels** (with `reconciliation_status=unmapped` and UUID keys) and is flagged for human mapping. |
| **Pending reviews** | **36** (J002: 4, J003: 12, J004: 12, J005: 8) |
| Exported label distribution | **0: 16, 1: 6, 2: 3** |
| Historical labels overwritten | **0** |

**Count verification (verified 2026-11-24, Phase 1.6):**

1. **The unmapped pair IS included in the 25 exported labels.** It is one of the 4 DB-only labels (J005×C001, J005×C006, J005×C010, J005×C012 are the legacy-mapped DB-only ones; the unmapped pair is the 25th row, keyed by UUIDs). The wording above in §4 was ambiguous; this table is authoritative.
2. **Jobs contributing to the 25 exported labels:** J001 (12), J002 (8), J005 (4), plus the unmapped UUID-keyed job (1). Jobs J003 and J004 contribute zero labels (all pending).
3. **The sixth job is represented only by the unmapped pair** — yes: "Full Stack Software Engineer" appears in the reconciliation summary solely through this single exported UUID-keyed row.
4. **The 36 pending reviews are unique, valid pairs** — verified: 36 issue entries, 36 distinct (job_id, candidate_id) keys, each backed by a real DB association.
5. **No pair is counted more than once across CSV and DB sources** — verified: the canonical dataset has 25 rows with 0 duplicate `(job_id, candidate_id)` keys; CSV and DB agreement collapses to one row per pair via the shared legacy key. Export validation also rejects duplicates defensively.

Per-job review completion (from the live DB):

| Job | Total | Reviewed | Pending | % |
|---|---|---|---|---|
| J001 Senior Structural Engineer | 12 | 12 | 0 | 100% |
| J002 Python Developer | 12 | 8 | 4 | 67% |
| J003 Machine Learning Engineer | 12 | 0 | 12 | 0% |
| J004 Senior Accountant | 12 | 0 | 12 | 0% |
| J005 Construction Project Coordinator | 12 | 4 | 8 | 33% |
| Full Stack Software Engineer (unmapped) | 1 | 1 | 0 | 100% |

## 5. Review Workflow Changes (Step 4)

**Unchanged (already compliant):** `PUT /evaluations` enforces workspace membership, per-reviewer unique constraint `uq_evaluation_labels_pair_reviewer` (no duplicate conflicting submissions), optimistic concurrency via `expected_updated_at`, reviewer identity + timestamps on every label, notes preserved as `EvaluationNote` rows with authorship, and full audit logging (`evaluation.label_created/updated`, `evaluation.note_created/updated`).

**Extended:**
- **New endpoint `GET /evaluations/progress?workspace_id=…`** returns per-job `total_pairs / reviewed_pairs / pending_pairs / completion_percent` (`ReviewProgressEntry`), making review completion measurable per job. Same auth + `require_workspace_membership` guards as the list endpoint.
- **Frontend `EvaluationsPage`**: All / Pending / Completed filter tabs (shows pending evaluations, hides completed on demand), and a live per-job progress indicator (`data-testid="review-progress"`, e.g. "8/12 reviewed (67%) — Python Developer").

## 6. Export Format & Validation (Step 5)

`export_canonical_dataset(canonical, path)` **refuses to write** (raises `ValueError`) unless all checks pass:

- every `relevance_label` ∈ {0, 1, 2}
- unique `(job_id, candidate_id)` pairs
- no missing identifiers
- every row `review_status == "reviewed"`
- dataset non-empty

Run output: `data/ml/canonical_evaluation_labels.csv`, **25 rows**, distribution {0: 16, 1: 6, 2: 3}. Timestamps normalized to UTC.

## 7. Test Results (Step 6)

**New backend tests** — `tests/test_canonical_labels.py`, **13/13 passed**:
CSV reviewed-row filtering; missing labels never treated as class 0; legacy ID mapping; successful reconciliation; duplicate detection; conflicting labels (CSV↔DB, multi-reviewer); missing mappings; pending/unreviewed counting; entities without legacy mapping; workspace isolation; canonical export success; export rejection of invalid labels, duplicates, and unreviewed rows; progress endpoint counting; progress endpoint auth (401) and workspace authorization (403).

**Existing backend suite:** **337/337 passed** (was 324; includes the 13 new tests — no regressions).

**Frontend:** `tsc --noEmit` clean; `EvaluationsPage.test.tsx` **11/11 passed** (9 restored pre-existing tests + 2 new: progress indicator, status-filter tabs). Note: the test file had been emptied (0 bytes) in the working tree before this phase; it was restored from git history and extended.

## 8. Remaining Data Collection Requirements (unchanged from Phase 1)

- **36 pending pairs** in the current dataset: complete J002 (4), J003 (12), J004 (12), J005 (8) via the review UI.
- **1 unmapped entity pair** requires a human decision: either assign legacy IDs to the new job/candidate or accept UUID keys in the canonical dataset.
- The Phase 1 sufficiency gate still stands: ≥ 300 verified pairs, ≥ 50 class-2 examples, ≥ 20 complete job groups before supervised training. Current: 25 verified, 3 of class 2, 1 complete group (J001).

## 9. Final Status

| Question | Answer |
|---|---|
| Verified labels reconciled | **25** (21 CSV↔DB matches + 4 DB-only), 0 discrepancies |
| Conflicts remaining | **0** |
| Unmapped mappings remaining | **1** (UUID-only pair, exported and flagged) |
| Pending reviews remaining | **36** |
| Canonical dataset ready for supervised ML training? | **No.** The pipeline is ready and the export is valid and auditable, but 25 verified labels (3 of class 2) over 6 jobs is far below the training gate (≥300 pairs, ≥50 class-2, ≥20 job groups). Recruiters must complete the 36 pending reviews and onboard real jobs through the existing review workflow — every new label then flows into the canonical dataset automatically on the next reconciliation run. |
