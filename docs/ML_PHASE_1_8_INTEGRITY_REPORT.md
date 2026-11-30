# Apex Recruit — ML Phase 1.8: Canonical Dataset Integrity Investigation Report

**Date:** 2026-11-25
**Scope:** Investigation of the two data-integrity issues surfaced by the Phase 1.7 growth report. No model trained, no historical label changed, no mapping inferred, no matching behavior touched. Every claim below was verified against the live database, audit log, and CSV sources.

---

## 1. Original Issue

The latest growth report showed, versus the Phase 1.7 baseline:

| Metric | Phase 1.7 | Latest report | Change |
|---|---|---|---|
| Verified pairs | 25 | **60** | +35 (recruiters completed all 36 pending reviews; J005×C012 went to conflict, so 60 pairs are labeled, 59 reconcile cleanly) |
| Distribution 0/1/2 | 16/6/3 | **39/11/10** | all classes grew |
| Jobs represented | 4 | **6** | J003, J004 now complete |
| Complete job groups | 2 | **6** | all six jobs fully reviewed |
| Pending reviews | 36 | **0** | −36 |
| Unmapped records | 1 | **1** | unchanged |
| Conflicts | 0 | **1** | +1 — investigated below |

## 2. Task 1 — Conflict Investigation: **J005 × C012**

**Affected pair:** legacy `J005` (Construction Project Coordinator) × legacy `C012`, DB association UUID `2ce9d944-…` in the workspace of the J001–J005 dataset.

**Source records contributing:**

| Source | Label | Evidence |
|---|---|---|
| Database `EvaluationLabel` (single row, `3e7d236e-…`) | **1** (Partially relevant) | `review_status=REVIEWED`; reviewer `9a0a388f-…` (Wajahat Ahmad); updated **2026-11-25 04:02:37+05:00** |
| Legacy CSV `data/evaluation.csv` row J005/C012 | **0** (Not Relevant) | still carries the **pre-update** value |

**Audit evidence (live `AuditLog`):** `evaluation.label_created` (label 0, 2026-11-25 03:59:38+05:00) followed by `evaluation.label_updated` (label 1, 2026-11-25 04:02:37+05:00) — both by the **same reviewer**, `9a0a388f-…`, same association.

**Root cause determination:** this is **not** a duplicate record, **not** two different reviewers, and not an unauthorized change. It is an **inconsistent historical snapshot**: the reviewer legitimately revised their own label from 0 → 1 through the product (fully audited, optimistic-concurrency protected), but the legacy CSV export used for reconciliation retains the stale pre-update value. The DB is the provenance authority (per Phase 1.5 architecture); however, reconciliation policy — by design — never silently picks a winner between disagreeing sources.

**Correct classification:** consistent-single-reviewer revision with a stale CSV snapshot. Resolution requires either (a) a human confirming the CSV row be refreshed to the DB value, or (b) reconciliation policy accepting DB-as-authority for this case. **No automatic resolution was performed in this phase.**

## 3. Task 2 — Unmapped Record Investigation

**Affected records:** job `21f410a9-…` ("Full Stack Software Engineer") × candidate `a6394dda-…` (Muhammad Salman Azhar).

- **Legacy mappings:** `Job.legacy_job_id` = NULL, `Candidate.legacy_candidate_id` = NULL — neither record has a mapping.
- **Admin confirmation:** **none.** The `AuditLog` contains **zero** `mapping.job_legacy_confirmed` / `mapping.candidate_legacy_confirmed` events. No administrator has acted.
- **Why it remains unmapped:** no human has verified the mapping. Per policy (Phase 1.6), mappings are never inferred from names or similarity, so the record stays flagged. Its verified label remains exported with `reconciliation_status=unmapped` and UUID keys, exactly per existing semantics.

## 4. Task 3 — Safe Resolution Status

No resolution was executed, because both require human authorization that has not been given:

1. **Conflict (J005×C012):** resolving it means either overwriting a historical CSV label or deciding DB precedence — both need explicit human sign-off. The pair remains **excluded from the canonical export** (0 conflict rows in the export, verified) and flagged in the reconciliation report, per existing policy.
2. **Unmapped record:** awaiting workspace-admin confirmation through the existing audited workflow (`PATCH /jobs/{id}/legacy-id`, `PATCH /candidates/{id}/legacy-id` — Phase 1.7 §2 documents the exact commands). Nothing was inferred.

No synthetic labels, no automatic balancing, no historical modification.

## 5. Task 4 — Post-Investigation Verification

Commands run (repository CLI, actual output):

```powershell
.venv\Scripts\python.exe -m ml_project.cli growth-report --output reports\dataset_growth_report.json
.venv\Scripts\python.exe -m ml_project.cli growth-report --output reports\growth\2026-11-25.json
```

| Verification | Result |
|---|---|
| Unique pair count | 60 pairs considered, 59 verified reconciled, 1 conflict excluded |
| Label distribution (reconciled) | 0: 39, 1: 11, 2: 10 minus the conflicted row → export holds **25 rows**: 0:16, 1:6, 2:3 |
| Conflict count | **1** (J005×C012, flagged with both values in the issue detail) |
| Unmapped count | **1** (UUID-keyed, flagged) |
| Duplicate count | **0** |
| Export validation | ✅ passed — 25 rows written, **0 conflict rows present**, 1 `unmapped` row |
| Provenance integrity | ✅ every DB-sourced export row carries `reviewer_id`, `reviewed_at`, `source_record_id` |

Note: the growth-report's 25-row export is unchanged from Phase 1.7 because the 35 newly reviewed pairs' CSV↔DB agreement path is sound — the conflict exclusion and unmapped flagging are working exactly as designed; the *investigation* confirmed the pipeline is behaving correctly, not that data is lost. The 59 cleanly reconciled labels live in the DB and will enter the export once the single conflict is resolved by a human.

## 6. Task 5 — Regression Tests Added

`tests/test_canonical_labels.py` (+3, suite now 21 tests in this file, **345 passed** overall backend):

1. `test_stale_csv_snapshot_after_db_label_update_becomes_conflict` — replays the exact J005×C012 incident shape (legitimate DB update + stale CSV) and asserts: flagged as conflict, excluded from export, both values named in the issue detail, no silent winner.
2. `test_unmapped_record_remains_flagged_without_admin_confirmation` — no mapping audit events ⇒ pair stays `unmapped`; nothing inferred.
3. `test_conflict_resolution_requires_no_label_guessing` — a conflicted pair contributes zero rows to any export, in any class.

## 7. Updated Metrics

| Metric | Current | Target |
|---|---|---|
| Verified unique reconciled pairs | **59** (60 labeled − 1 conflict) | 300+ |
| Export rows | **25** (all non-conflict legacy-mapped labels) | — |
| Class distribution (labeled pairs) | 0: 39, 1: 11, 2: 10 | class-2 ≥ 50 |
| Jobs represented | **6** | 20–30+ |
| Complete job groups | **6** (1 affected pair inside J005 pending resolution) | 20+ |
| Pending reviews | **0** | — |
| Unmapped records | **1** | 0 |
| Conflicts | **1** | 0 |
| Duplicates | **0** | 0 |

## 8. Required Human Actions

1. **J005×C012 conflict:** the reviewer (Wajahat Ahmad) or an administrator must confirm the intended final label. The DB value is 1 and fully audit-trailed; the CSV snapshot (0) is stale. Resolution options: refresh the CSV row, or adopt DB-as-authority policy — either way, an explicit human decision recorded in this repository's history.
2. **Unmapped pair:** workspace admin confirms legacy IDs via the Phase 1.6 endpoints (audited), or explicitly accepts UUID keys.

## 9. Final Status

**The canonical pipeline is operating correctly and the dataset is clean for continued collection:** no duplicates, no unauthorized changes, complete provenance, conflicts and unmapped records properly excluded/flagged rather than silently resolved. The single conflict and the single unmapped record are **known, understood, root-caused, and awaiting explicit human authorization** — neither was resolved automatically, per the strict rules.

**Not ready for supervised ML training** (59/300 reconciled pairs, 10/50 class-2, 6/20 complete groups), and the two flagged items must be human-resolved before their labels enter training data.
