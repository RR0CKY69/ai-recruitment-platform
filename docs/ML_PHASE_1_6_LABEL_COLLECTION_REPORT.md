# Apex Recruit — ML Phase 1.6: Recruiter Label Collection and Dataset Growth Report

**Date:** 2026-11-24
**Scope:** Label-collection visibility, review usability, unmapped-pair resolution, dataset growth monitoring, and safety tests. No ML model was trained, no labels were fabricated or inferred, no historical label changed, and no matching behavior was modified. All counts were re-verified against the live database and CSV during this phase.

---

## 1. Existing Functionality Inspected

- `docs/ML_PHASE_1_DATA_READINESS_REPORT.md`, `docs/ML_PHASE_1_5_RECONCILIATION_REPORT.md` — read in full.
- `src/ml_project/canonical_labels.py` — reconciliation, canonical schema, export, `review_progress_by_job`.
- Evaluation API: `GET/PUT /evaluations`, `GET /evaluations/progress` (`routers/evaluations.py`); schemas `EvaluationResponse`, `EvaluationUpsertRequest`, `ReviewProgressEntry`.
- Frontend: `EvaluationsPage.tsx` (+ test), `ModalDialog`, `StyledSelect`, `features/dashboard/api.ts`.
- Models: `Job` (`legacy_job_id`, unique per workspace), `Candidate` (`legacy_candidate_id`), `JobCandidate`, `EvaluationLabel` (unique per pair+reviewer, CHECK 0/1/2), `EvaluationNote`, `AuditLog`.
- Authorization: `require_workspace_membership` (ADMIN/RECRUITER) and `require_workspace_admin` (ADMIN only).
- Workspace admin gating precedent: `update_job` already uses `require_workspace_admin`.

## 2. Verified Reconciliation Counts (Task 1)

Re-ran the reconciliation; every Phase 1.5 figure was re-confirmed, and two ambiguities in the Phase 1.5 wording were corrected (edits applied to that report):

| Question | Verified answer |
|---|---|
| 1. Is the unmapped pair in the 25 exported labels? | **Yes** — it is one of the 4 DB-only rows plus the single UUID-keyed row = 25 total. It is exported (with `reconciliation_status=unmapped`) and flagged; Phase 1.5 wording "excluded from export" applied only to *CSV pairs with no DB mapping* (none exist), not to this DB-labeled pair. Corrected in the Phase 1.5 report. |
| 2. Which jobs contribute to the 25 labels? | **J001 (12), J002 (8), J005 (4), unmapped UUID job (1)** = 25. J003 and J004 contribute 0 (all pending). |
| 3. Is the sixth job represented only by the unmapped pair? | **Yes** — "Full Stack Software Engineer" appears solely as that one exported UUID-keyed row. |
| 4. Are the 36 pending reviews unique valid pairs? | **Yes** — 36 issue entries, 36 distinct (job, candidate) keys, each backed by a real DB association. |
| 5. Any pair double-counted across CSV/DB? | **No** — canonical dataset has 25 rows, 0 duplicate pair keys; CSV/DB agreement collapses to one row via the shared legacy key; export validation rejects duplicates defensively. |

Distribution: 0=16, 1=6, 2=3. Conflicts: 0.

## 3. Changes Implemented

### Task 2 — Label collection visibility
- **New endpoint `GET /evaluations/readiness`** (workspace-scoped, membership-gated): total/reviewed/pending pairs, completion %, label distribution {0,1,2}, jobs total/complete, per-job incomplete list, unmapped records, conflicts, duplicate-pair count, and the working targets. No reviewer-identifying or candidate PII is returned — only opaque IDs and counts.
- **Frontend readiness panel** on `EvaluationsPage` (`data-testid="readiness-summary"`): totals, completion %, label distribution, complete/incomplete job counts, unmapped/conflict counts, and an explicit "Incomplete jobs: … (N pending)" line.
- Progress rows refactored into a shared `_build_progress_entries()` helper used by both `/progress` and `/readiness`.

### Task 3 — Genuine label collection usability
- **No label preselection:** the relevance dropdown now opens with an explicit "Choose a relevance label" placeholder; saving without a choice is blocked client-side (and was already blocked server-side).
- **Label meanings shown in the modal** using the project definitions: 0 Not relevant / 1 Partially relevant / 2 Fully relevant (renamed from the terse "1 - Partial"/"2 - Relevant").
- Pending pairs remain locatable via the existing Pending tab; ordering by job title within the page. All existing controls, concurrency (`expected_updated_at`), unique constraint `uq_evaluation_labels_pair_reviewer`, and audit events are unchanged.

### Task 4 — Unmapped pair resolution
- **New admin-only endpoints** in `jobs_candidates.py`:
  - `PATCH /jobs/{job_id}/legacy-id`
  - `PATCH /candidates/{candidate_id}/legacy-id`
  Both take `LegacyIdConfirmRequest {workspace_id, legacy_id}`, require `require_workspace_admin`, reject a legacy ID already mapped to a different entity (409, plus DB unique-constraint backstop), and write audit events `mapping.job_legacy_confirmed` / `mapping.candidate_legacy_confirmed` with the confirmer's identity and timestamp. The previous value is recorded in the audit details. **No guessing, no name-based matching** — a human administrator must assert the mapping explicitly.
- Reconciliation behavior after confirmation was verified by test: once legacy IDs are assigned, the pair's canonical key switches from UUID to legacy IDs and its `reconciliation_status` becomes `matched`; unresolved pairs remain flagged and remain excluded from CSV/DB *matching* (verified labels on UUID-keyed pairs stay exported with the `unmapped` marker until resolved).

### Task 5 — Dataset growth monitoring
- `dataset_readiness_metrics(canonical, report)` in `canonical_labels.py` with `DATASET_TARGETS` (300 pairs / 50 class-2 / 20 complete groups / 20 jobs) and an explicit note that targets are a **data gate only**, not a production-readiness guarantee.
- Live metrics (2026-11-24):

| Metric | Current | Target |
|---|---|---|
| Verified unique pairs | **25** | 300+ |
| Label distribution (0/1/2) | **16 / 6 / 3** | class-2 ≥ 50 |
| Jobs represented | **4** (J001, J002, J005, unmapped) | 20–30+ |
| Complete job groups | **1** (J001) | 20+ |
| Pending evaluations | **36** | — |
| Unmapped records | **1** | 0 |
| Conflicting labels | **0** | 0 |
| Duplicate pairs | **0** | 0 |
| Workspace-level coverage | 1 workspace (all 61 pairs) | — |

## 4. Test Results (Task 6)

- **Backend: 342 passed** (full SQLite suite including 18 `test_canonical_labels.py` tests: workspace isolation, reviewer authorization, progress & readiness calculations, label distribution, pending filtering, duplicate prevention, unmapped visibility, human-confirmed mapping requirements incl. admin-only + duplicate-legacy-ID rejection + audit provenance, canonical export integrity, and a no-synthetic/no-inferred-labels guard).
- `tests/postgres/*` errors are **pre-existing and environmental** — they require `TEST_DATABASE_URL` and fail identically on the unmodified tree (verified via `git stash`); they are PostgreSQL-integration tests, not regressions.
- **Frontend: 126/126 passed across 26 files**; `tsc --noEmit` clean. `EvaluationsPage.test.tsx` covers the readiness panel mock, filter tabs, progress indicator, and the no-preselect flow.

## 5. Remaining Blockers

1. **36 pending reviews** must be completed by recruiters via the existing UI (J002: 4, J003: 12, J004: 12, J005: 8).
2. **1 unmapped pair** awaits a workspace admin confirming legacy IDs (or an explicit decision to keep UUID keys).
3. **Dataset growth:** 275+ additional verified pairs with ≥ 47 more class-2 examples and ≥ 19 more complete job groups are needed to reach the working targets — this comes from onboarding real jobs and requiring a relevance label for every reviewed candidate.
4. Reaching the targets is the **minimum data gate** for Phase 2 training; it does not by itself make any future model production-ready (leakage checks, grouped evaluation, and class balance remain mandatory).

## 6. Final Status

**The platform is ready for continued label collection:** recruiters have clear label definitions, no-preselect review modal, pending/completed filtering, per-job and overall progress visibility, and a governed admin path for resolving the unmapped pair — all with workspace authorization, concurrency, unique-constraint, and audit protections intact.

**The canonical dataset is not ready for supervised ML training** (25/300 verified pairs, 3/50 class-2 examples, 1/20 complete job groups). No model should be trained until the Phase 1/1.5 sufficiency gate is met with genuine recruiter labels.
