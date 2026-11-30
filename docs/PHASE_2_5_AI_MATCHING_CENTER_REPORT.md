# ML Phase 2.5 — AI Matching Center Report

**Date:** 2026-11-26
**Scope:** The five-capability ML surface, backend integration, and Matching-page UI.
No production matching change, no migration, no registry promotion, no deployment.

---

## 1. What was built

| Layer | Added |
| --- | --- |
| Capability package | `src/ml_project/capabilities/` (status, suitability, ranking, segmentation, semantic, time_to_hire, catalog) |
| Shared helper | `feature_extraction.pool_tfidf_scores()` — public wrapper over the existing per-job pool scoring |
| API | `src/ml_project/api/routers/ai_matching.py` + response schemas |
| Frontend | `features/matching/aiApi.ts`, `features/matching/AIMatchingCenter.tsx`, mounted in `MatchingPage` |
| Tests | `tests/test_ai_capabilities.py` (10), `tests/test_ai_matching_api.py` (6), Matching-page UI tests (+2) |

The existing TF-IDF matching route, matching signals, features, models, and migrations
were not modified.

---

## 2. Measured capability state (live workspace)

| Capability | State | Evidence |
| --- | --- | --- |
| Suitability | experimental | snapshot `suitability-rf__0.1.1-exp`, macro-F1 0.7456, artifact SHA-256 verified |
| Ranking | not trained | readiness gate fails: 1–2 validation jobs per fold |
| Segmentation | experimental | 22 candidates → k=2, silhouette 0.345 |
| Semantic | unavailable dependency | `sentence-transformers` not installed |
| Time-to-hire | blocked insufficient data | 0 closed jobs, 1 hire, 9 jobs total |

No metric above is fabricated; each comes from a runtime computation whose inputs are listed.

---

## 3. API surface

All routes require a bearer token, are workspace-scoped, verify membership
(`require_workspace_membership`), and perform **no database writes**.

| Route | Method | Behaviour |
| --- | --- | --- |
| `/matching/capabilities` | GET | catalog of 5 capabilities + baseline + registry summary |
| `/matching/suitability` | POST | experimental predictions for one job's assigned candidates; `503` if no snapshot |
| `/matching/ranking` | POST | heuristic ordering of `expected_relevance`; labelled not-trained |
| `/matching/ranking/readiness` | GET | measured gate + per-fold composition |
| `/matching/segmentation` | GET | K-Means over non-sensitive features; `409` below 12 candidates |
| `/matching/semantic/status` | GET | provider availability + install hint |

Error contract: `403` non-member, `404` job outside workspace, `409` blocked data,
`503` missing model artifact. Every suitability response includes
`uncalibrated_probabilities: true`, `human_review_required: true`, and warning strings.

---

## 4. Frontend

`AIMatchingCenter` renders five module cards inside the existing Matching page, using the
existing dark theme, sidebar, and panel primitives. Each card shows purpose, method,
state pill, and up to two limitations. Availability states map to:

| State | Pill |
| --- | --- |
| available | Available (green) |
| experimental | Experimental (blue) |
| not_trained / trainable | Not trained (amber) / Trainable |
| blocked_insufficient_data | Blocked: insufficient data (amber) |
| unavailable_dependency | Unavailable: dependency missing (neutral) |

Actions: run suitability (job required), order scores, cluster workspace. Outputs show
uncalibrated-probability warnings, effective sample size, and "descriptive only" wording
for segments. No placeholder metrics are displayed.

---

## 5. Governance

- Protected attributes are neither used nor inferred.
- Segments are never mapped to suitability; rankings from the untrained model are
  explicitly heuristic.
- Predictions carry provenance (snapshot ID, fingerprint, artifact hash, CV metrics).
- Recruiters remain the decision-makers; the API and UI state this on every output.

---

## 6. Verification

| Check | Result |
| --- | --- |
| `pytest tests/test_ai_capabilities.py tests/test_ai_matching_api.py` | 16 passed |
| Full backend suite (SQLite/excluded postgres + harness) | 435 passed |
| `pytest tests/test_matching.py tests/test_matching_baseline_unchanged.py` | 6 passed (TF-IDF unchanged) |
| `ruff` on new modules, router, schemas, tests | clean |
| Frontend `vitest run` | 26 files / 128 tests passed |
| Frontend `tsc` on new files | clean (pre-existing errors in `EvaluationsPage.tsx` remain, unrelated) |
| DB writes during suitability/API tests | 0 (`MatchResult` count unchanged) |

## 7. Known limitations

1. Eight job groups: every model metric is directional only.
2. Probabilities uncalibrated; no independent test set exists.
3. Ranking and time-to-hire are interfaces awaiting data, not working models.
4. Semantic matching needs an optional dependency and has no evaluation labels yet.
5. Segmentation silhouettes on 22 candidates are indicative, not conclusive.
