# ML Phase 2.1 — Database-Native Feature Extraction Report

**Date:** 2026-11-26
**Scope:** Implement the DB-native pair feature builder identified in `docs/PHASE_2_0_ML_ARCHITECTURE_ASSESSMENT.md` (§11.1). No model training, no schema changes, no new dependencies, no API or TF-IDF matching changes, no evaluation-label modifications, no allowlist changes.

---

## 1. Implementation

New module: **`src/ml_project/feature_extraction.py`**

### Components

| Component | Purpose |
| --- | --- |
| `FEATURE_COLUMNS` | Frozen 12-column feature schema (single source of truth) |
| `LOCATION_CODES` | Ordinal mapping for `location_compatibility` output |
| `TrainingDataset` (dataclass) | Feature matrix plus separately-carried `target`, `job_group`, `pair_id`, `label_source`, `reconciliation_status`; validates the feature schema on construction |
| `extract_pair_features(job, candidate, required_skills, job_description=None)` | Pure, read-only feature computation for one pair from ORM objects |
| `_load_required_skills(session, job_ids)` | Batch-loads `JobRequirement` rows where `requirement_type == "REQUIRED_SKILL"` |
| `build_training_dataset(session)` | Reads all associations + REVIEWED labels from the DB, applies cohort exclusion, duplicate/conflict/label validation, and produces the `TrainingDataset` |
| `dataset_summary(dataset)` | Row/job counts, label distribution, per-column null counts, exclusion status |

Verified against the actual schema before implementation: `Job.description/title/location/minimum_experience_years`, `Candidate.current_title/summary/location/experience_years`, `CandidateSkill.name/normalized_name/years_experience` (via `Candidate.skills` selectinload), `JobRequirement.requirement_type="REQUIRED_SKILL"`/`description`, `JobCandidate` (association identity), `EvaluationLabel.relevance_label/review_status`. There is **no `JobSkill` table** — required skills come from `JobRequirement` (as the existing matching router does). `Job.employment_type` was verified as sparsely populated and is therefore **not** included as a feature.

### Reuse (no duplication of matching behavior)

- `match_candidates` from `ml_project/matching.py` — unchanged — computes the TF-IDF feature.
- `skill_coverage` and `location_compatibility` from `ml_project/matching_signals.py` — unchanged — compute skill and location features; skill alias normalization (`SKILL_ALIASES`) applies automatically.

---

## 2. Feature definitions (all verified against source data)

| Feature | Source fields | Transformation | Type | Missing-value behavior |
| --- | --- | --- | --- | --- |
| `tfidf_similarity` | `Job.description`, `Candidate.current_title/summary`, `CandidateSkill.name` | Existing `match_candidates` cosine similarity (job text vs candidate profile text) | float 0–1 | 0.0 when either text is empty |
| `skill_coverage_percent` | `JobRequirement.description` (REQUIRED_SKILL) vs `CandidateSkill.name` | Existing `skill_coverage` (alias-normalized exact matching) | float 0–100 | 0.0 when the job lists no skills |
| `matched_skills_count` | same | count of matched required skills | int | 0 |
| `missing_skills_count` | same | count of missing required skills | int | 0 |
| `required_skills_count` | `JobRequirement` | count of REQUIRED_SKILL rows | int | 0 |
| `experience_gap` | `Candidate.experience_years`, `Job.minimum_experience_years` | candidate − required (float) | float or NULL | NULL when either side is NULL; `experience_unknown=1` flags it |
| `experience_meets_minimum` | same | 1 if candidate ≥ required | int 0/1 | 0 when unknown |
| `experience_unknown` | same | explicit missingness indicator | int 0/1 | 1 when either side NULL |
| `location_compatibility_code` | `Job.location`, `Candidate.location` | existing `location_compatibility` → ordinal (Unknown=0, Different=1, Remote=2, Exact=3) | int | 0 (Unknown) |
| `title_similarity` | `Job.title`, `Candidate.current_title` | casefolded token Jaccard | float 0–1 | 0.0 when either side empty |
| `summary_job_overlap` | `Job.description`, `Candidate.summary` | casefolded token Jaccard | float 0–1 | 0.0 when either side empty |
| `candidate_skills_count` | `CandidateSkill` | count of candidate skills | int | 0 |

### Carried outside the feature matrix (not model features)

- `job_group` — job UUID string: **validation grouping field for Phase 2.2 GroupKFold only**.
- `pair_id` — association UUID string: identity/provenance.
- `relevance_label` — the 0/1/2 target.
- `label_source` / `reconciliation_status` — provenance (`"database"`; `matched` for legacy-mapped pairs, `unmapped` for UUID-native pairs).

---

## 3. Leakage prevention (enforced by code and tests)

- No job/candidate/association IDs among features (`FEATURE_COLUMNS` is fixed and validated in `TrainingDataset.__post_init__` and in tests).
- No evaluation labels, reviewer notes, `MatchResult.hybrid_score`, `JobCandidate.stage`, or any post-evaluation/hiring state enters `extract_pair_features` — it receives only pre-evaluation job/candidate objects and required-skill strings.
- Dashboard-test exclusion via the existing `dataset_cohorts.DASHBOARD_TEST_RECORDS` allowlist — never by names/titles.
- Multi-label (disputed) associations raise `ValueError` instead of being silently averaged or winner-picked.
- Features use only prediction-time information; the only cross-entity computations are textual and skill/experience/location comparisons, identical to what recruiters see in matching evidence today.

---

## 4. Dataset integration behavior

`build_training_dataset` (DB-native — the canonical CSV is not used as input):

1. Loads every `JobCandidate` association with its `Job`, `Candidate` (skills eager-loaded), and REVIEWED `EvaluationLabel`s.
2. **Duplicate-pair guard:** raises on two distinct associations for the same `(job_id, candidate_id)` (belt-and-braces for environments without the DB unique constraint `uq_job_candidates_job_candidate`, which was separately verified in tests).
3. **Conflict guard:** raises on multiple distinct reviewed labels for one association.
4. **Label validation:** rejects labels outside 0/1/2.
5. **Cohort exclusion:** drops the dashboard-test pair via the UUID allowlist.
6. Skips unlabeled associations (never inferred as any class).
7. Performs **zero writes** — verified by a row-count comparison test across all six touched tables plus a post-rollback re-check.

---

## 5. Dataset counts (live database, read-only run)

`scripts/verify_phase21_features.py` output (also saved to `reports/phase21_feature_dataset.json`):

| Metric | Value |
| --- | --- |
| Training rows | **69** (matches Phase 1.11 training-eligible count exactly) |
| Distinct jobs (groups) | **8** |
| Label distribution | **42 / 14 / 13** (0/1/2 — matches Phase 1.11) |
| Dashboard-test records excluded | **1** (test job UUID verified absent from `job_group`) |
| Null counts across all 12 features | **0** for every column (gap columns are NULL-free in current data because both sides are populated; the `experience_unknown` indicator covers future NULLs) |
| Allowlist size | 1 |

Sample row confirms sensible values (TF-IDF 0.078, 0/6 skill coverage for a non-matching candidate, +2 experience gap, different-location code 1, title overlap 0.25).

---

## 6. Test results

`tests/test_feature_extraction.py` — **13 passed**:

1. `test_extract_pair_features_from_real_models` — features from real ORM fixtures with requirements and skills
2. `test_missing_skills_and_experience` — NULL experience → gap NULL + `experience_unknown=1`; missing skill → 0 coverage
3. `test_empty_job_description` — TF-IDF 0.0, overlap 0.0, no crash
4. `test_empty_candidate_summary` — TF-IDF computed, title similarity 0.0
5. `test_skill_alias_normalization` — "JS" requirement matched against "JavaScript" candidate skill via alias map
6. `test_duplicate_pair_rejection` — DB unique constraint structurally rejects duplicate associations; builder guard verified on the surviving single pair
7. `test_dashboard_test_exclusion` — allowlisted test job/candidate UUIDs excluded from `job_group` and the feature matrix
8. `test_conflicting_labels_rejected` — disputed multi-reviewer pair raises instead of averaging
9. `test_unlabeled_associations_skipped` — pending pairs never enter the dataset
10. `test_label_and_id_leakage_prevention` — exact-match forbidden-ID check, no target/group/pair columns in the feature frame
11. `test_deterministic_feature_output` — two builds produce identical frames
12. `test_no_database_writes_during_extraction` — identical row counts before/after across all six tables, plus post-rollback verification
13. `test_training_dataset_structure` — `TrainingDataset` invariants, group values, provenance, summary

Related suites re-run (all green): `test_canonical_identity.py` (8), `test_dataset_cohorts.py` (11), `test_canonical_labels.py` (15), `test_evaluations_api.py` (25), `test_csv_migration.py` (22). **Total: 95 passed, 0 failed** (the previously failing baseline test now passes in this combination).

---

## 7. Limitations

- **TF-IDF per pair:** `extract_pair_features` fits a tiny vectorizer over one job vs one candidate. This exactly reuses the existing matching implementation (spec: do not change matching behavior), but batch training could instead compute similarity within one vectorizer per job-group for consistency with the live matching run. Values are valid but not globally comparable across different jobs. Documented for Phase 2.2 review; no action taken to preserve existing behavior.
- **`employment_type` excluded:** verified sparsely populated; revisit when density improves.
- **No semantic similarity:** sentence-transformers deferred per approved decisions.
- **`candidate_skill_years_max` not implemented:** `CandidateSkill.years_experience` is nullable and near-empty in current data; the count features carry the signal instead.
- **8 job groups today:** GroupKFold feasibility is confirmed but metric variance will be high; the Phase 2.0 data gate (≥20 jobs / ≥300 pairs) still applies.
- **Legacy CSV reconciliation untouched:** the feature builder is DB-native; `canonical_labels.py` remains the label-of-record pipeline and is unchanged.

---

## 8. Readiness for Phase 2.2

Ready. Phase 2.2 (training harness) can consume `TrainingDataset` directly:

- `features` → model input (12 numeric columns; no imputation needed for HistGradientBoosting thanks to native NaN handling, `experience_gap` NULLs flow through).
- `target` → three-class supervision.
- `job_group` → `GroupKFold` groups (8 distinct groups now).
- `pair_id` / provenance columns → per-fold audit and dataset hashing for the future model registry.

The feature schema is frozen (`FEATURE_COLUMNS`), deterministic, and guarded by 13 regression tests; no leakage vectors were found in the implemented path.
