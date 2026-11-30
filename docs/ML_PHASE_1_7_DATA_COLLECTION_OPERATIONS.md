# Apex Recruit — ML Phase 1.7: Data Collection Operations & ML Readiness Monitoring

**Date:** 2026-11-24
**Scope:** Operational documentation and a repeatable growth-report command. No ML model trained, no synthetic labels, no label changes, no matching changes, no authorization changes. All commands below were executed against the actual repository and verified to work.

---

## 1. Capability Audit (Task 1) — already satisfied, not rebuilt

| Operational requirement | Status | Where |
|---|---|---|
| Recruiters identify pending evaluations | ✅ already | `EvaluationsPage` Pending tab; `GET /evaluations?workspace_id=…` returns `needs_human_review` entries |
| Label definitions 0/1/2 visible | ✅ already | review modal helper text (Phase 1.6) |
| Job-level completion visible | ✅ already | per-job progress indicator + `GET /evaluations/progress` |
| Overall readiness metrics | ✅ already | `GET /evaluations/readiness` + readiness panel (Phase 1.6) |
| No preselected label | ✅ already | placeholder "Choose a relevance label" (Phase 1.6) |
| No auto-generated evaluation | ✅ by design | labels only via `PUT /evaluations` by an authenticated member |
| Audit + authorization | ✅ already | `require_workspace_membership`, `uq_evaluation_labels_pair_reviewer`, `expected_updated_at` concurrency, `AuditLog` events |
| Admin legacy-ID mapping | ✅ already | `PATCH /jobs/{id}/legacy-id`, `PATCH /candidates/{id}/legacy-id` (Phase 1.6) |
| Canonical reconciliation + export | ✅ already | `canonical_labels.py` (Phase 1.5) |
| **Repeatable growth report from CLI** | ➕ **added this phase** | `ml-project growth-report` (see §3) |

Task 2 required no code changes — the recruiter workflow already meets every stated requirement (verified against source; only documentation added).

## 2. Recruiter Review Process (Task 2 — documented, no UI changes)

1. Log in and select your workspace → **Evaluations** page.
2. The readiness panel shows total/reviewed/pending pairs, completion %, label distribution, and jobs with incomplete evaluations.
3. Filter with the **Pending** tab to see exactly the pairs awaiting review.
4. Click **Edit** on a pending pair, choose the relevance label (no default is preselected):
   - **0 — Not relevant:** the profile does not fit this job.
   - **1 — Partially relevant:** some overlap, but key requirements are missing.
   - **2 — Fully relevant:** meets the core requirements of this job.
5. Optionally add a note (your own notes only are editable; other reviewers' entries are read-only).
6. Save. The system records your identity, timestamp, optimistic-concurrency guard, and audit events. A pair cannot be submitted twice by the same reviewer (unique constraint) and labels cannot be cleared.

**Admin mapping-resolution process** (unmapped records):
1. `GET /evaluations/readiness` (or the readiness panel) lists unmapped records.
2. Identify the real legacy ID by human verification — **never by name similarity**.
3. As a workspace **ADMIN** call `PATCH /jobs/{job_id}/legacy-id` or `PATCH /candidates/{candidate_id}/legacy-id` with `{"workspace_id": "...", "legacy_id": "J006"}` (UUID body). Conflicts with an already-mapped legacy ID return 409. The change is audited with the confirmer's identity and the previous value.
4. The next reconciliation run re-keys the pair and clears its `unmapped` flag automatically.

## 3. Dataset Growth Reporting (Task 3) — new CLI command

The existing `ml-project` CLI gained a `growth-report` subcommand (no training involved):

```powershell
# from the repository root
.venv\Scripts\python.exe -m ml_project.cli growth-report
# → writes reports/dataset_growth_report.json

# with a canonical export in the same run:
.venv\Scripts\python.exe -m ml_project.cli growth-report --export
# → also rewrites data/ml/canonical_evaluation_labels.csv after validation

# custom paths:
.venv\Scripts\python.exe -m ml_project.cli growth-report --data-dir data --output reports\dataset_growth_report.json --export data\ml\canonical_evaluation_labels.csv
```

The JSON report contains: total pairs considered, verified unique pairs, class distribution, jobs represented, complete job groups, pending evaluations, unmapped records, conflicts, duplicate pairs, the working targets and `targets_met` flags, the reconciliation provenance summary, per-issue flags, and (with `--export`) the export summary. The `train` subcommand is unchanged.

**Historical comparison:** no reliable prior snapshots existed before this phase (Phase 1.6 reported metrics in prose only), so **no invented history is included**. From now on, each run of `growth-report` writes a dated JSON snapshot; keep outputs under `reports/` (e.g. `--output reports\growth\2026-12-01.json`) to build a trustworthy history. Verified baseline snapshot (this phase): `reports/dataset_growth_report.json`.

## 4. Canonical Export Verification (Task 4)

Programmatic verification run against `data/ml/canonical_evaluation_labels.csv` (2026-11-24):

| Check | Result |
|---|---|
| Only valid human-reviewed labels (0/1/2, `review_status=reviewed`) | ✅ 25/25 rows |
| Unique job-candidate pairs | ✅ 0 duplicates |
| Provenance preserved (`reviewer_id`, `reviewed_at`, `source_record_id` on every DB row) | ✅ complete |
| Unmapped records identified accurately | ✅ exactly 1, keyed by UUIDs |
| No PII columns (name/email/title/summary absent) | ✅ |
| Invalid/conflicting records rejected | ✅ enforced by `export_canonical_dataset` (raises `ValueError`; covered by tests) |

**Exact meaning of exported `reconciliation_status` values (semantics unchanged from Phase 1.5):**

| Status | Meaning |
|---|---|
| `matched` | A verified human label exists; the CSV and DB agree, or only one source carries the verified label. 24 rows. |
| `conflict` | Sources disagree (CSV vs DB, or multiple distinct DB labels). Never exported — such rows are excluded by `reconcile()` and listed as issues. 0 rows currently. |
| `unmapped` | The pair's job/candidate has no legacy ID mapping, so the canonical key falls back to UUIDs. The row still carries a verified human label and is exported, but is flagged for admin resolution. 1 row. |

Additionally, `label_source` = `database` (label taken from `EvaluationLabel`, full provenance) or `csv` (legacy CSV-only label, no reviewer identity recorded — currently 0 rows). Unreviewed pairs are never exported and never inferred as class 0.

## 5. Dataset Reconciliation & Export Procedure

```powershell
# one command does reconciliation + metrics + export:
.venv\Scripts\python.exe -m ml_project.cli growth-report --export
```

Internally: `load_legacy_csv_labels()` (CSV, reviewed rows only) → `load_database_labels()` (DB with legacy mapping) → `reconcile()` (dedupe/conflict/unmapped policy per §4) → `export_canonical_dataset()` (validation gate, refuses to write bad data). The database is the provenance authority; no historical label is modified by any of these steps.

## 6. Verified Current Metrics & Working Targets

| Metric | Current | Target | Met |
|---|---|---|---|
| Verified unique pairs | **25** | 300+ | ❌ |
| Class distribution (0/1/2) | **16 / 6 / 3** | class-2 ≥ 50 | ❌ |
| Jobs represented | **4** | 20–30+ | ❌ |
| Complete job groups | **2** (J001 + the unmapped 1-pair job) | 20+ | ❌ |
| Pending evaluations | **36** | — | — |
| Unmapped records | **1** | 0 | ❌ |
| Conflicts | **0** | 0 | ✅ |
| Duplicate pairs | **0** | 0 | ✅ |

Note: "2 complete job groups" counts the unmapped UUID job whose single pair is reviewed — for grouped-CV purposes the only *meaningful* complete legacy group remains J001 (12/12).

## 7. Monitoring Frequency

- **Weekly:** run `growth-report` (with `--export`) and review pending counts; share the incomplete-jobs list with recruiters.
- **After each recruiter review sprint:** run `growth-report --export`, file the snapshot, and check `targets_met` flags.
- **Before any Phase 2 work:** full reconciliation + export verification (§4 checklist).

## 8. Current Blockers

1. 36 pending evaluations (J002: 4, J003: 12, J004: 12, J005: 8) — recruiter action.
2. 1 unmapped pair — workspace admin must confirm legacy IDs (or explicitly accept UUID keys).
3. Dataset growth to the working targets requires onboarding real jobs and labeling every reviewed pair.
4. Targets are a data gate only; grouped evaluation, leakage checks, and class balance remain prerequisites for any future model.

## 9. Test Results

- Backend: **351 passed** (full SQLite suite; includes the canonical-labels and Phase 1.6 suites; the CLI growth-report path is covered by an executed end-to-end run — `reports/dataset_growth_report.json` written, export re-validated).
- `tests/postgres/*` remain environment-gated (require `TEST_DATABASE_URL`) — pre-existing, not regressions.
- Frontend: **126/126 passed**, `tsc --noEmit` clean (no frontend changes in this phase; run to confirm no regressions).

## 10. Final Status

**Ready for continued label collection: yes.** Recruiters, admins, and operators all have documented, verified procedures, and dataset growth is now measurable with a repeatable CLI command that snapshots progress against targets.

**Ready for supervised ML training: no.** 25/300 verified pairs, 3/50 class-2 examples, 1–2/20 complete job groups. No model should be trained until the working targets are met with genuine recruiter labels — and meeting them remains only a prerequisite, not a production-readiness guarantee.
