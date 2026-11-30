# Phase 2.0 — Supervised ML Architecture Assessment

**Date:** 2026-11-26
**Type:** READ-ONLY architecture assessment. No code, database, CSV, or migration changes were made. Every statement in the "Existing implementation" sections is verified against the codebase; sections marked **Proposed** are design recommendations only.

---

## 1. Executive summary

Apex Recruit already has a strong dataset foundation for supervised learning: a leakage-free canonical label pipeline (`canonical_labels.py`), explicit cohort separation (`dataset_cohorts.py`), per-cohort reporting with consistency checks (`cohort_metrics.py`, `cli.py`), an explainable TF-IDF + evidence-signal matching stack (`matching.py`, `matching_signals.py`), and a persisted, audited matching layer (`MatchResult`, `api/routers/matching.py`).

The supervised-learning side is minimal: a generic tabular `RandomForestClassifier` pipeline in `modeling.py` exists but is disconnected from the recruitment domain — it takes arbitrary CSV columns, uses pair-level random splits, and has never been wired to the canonical dataset.

The current dataset is **69 training-eligible pairs (42/14/13)** spread over 12 jobs. This is enough to build and validate the training *pipeline*, but **not enough to claim generalization**; the plan must therefore prioritize (a) a DB-native feature extraction path, (b) job-group-aware validation, and (c) continued human labeling, before any model is trusted or deployed.

Recommended first model: **gradient-boosted trees (HistGradientBoostingClassifier, already in scikit-learn — no new dependencies) over structured, leakage-free pair features, with the existing TF-IDF cosine similarity included as one feature and the existing evidence signals as explainable supporting output.** GroupKFold by job UUID for validation. Random Forest stays as the interpretable fallback/ablation baseline.

---

## 2. Existing architecture

| Layer | Technology | Files |
| --- | --- | --- |
| Frontend | React + TypeScript (Vite) | `frontend/src/features/matching/api.ts`, evaluation feature modules |
| Backend | FastAPI, router-per-domain | `src/ml_project/api/main.py`, `api/routers/{matching,evaluations,jobs_candidates,shortlists,workspaces,auth}.py` |
| Database | PostgreSQL (SQLAlchemy 2.0 ORM, Alembic migrations) | `src/ml_project/database.py`, `src/ml_project/models.py`, `migrations/` |
| Matching | TF-IDF + cosine + rule-based evidence signals | `src/ml_project/matching.py`, `src/ml_project/matching_signals.py` |
| Human evaluation | Three-class labels (0/1/2), optimistic-concurrency upsert, audit trail | `api/routers/evaluations.py`, `src/ml_project/audit.py` |
| Canonical dataset | CSV↔DB reconciliation, conflict/unmapped flagging, UUID-safe identity | `src/ml_project/canonical_labels.py` |
| Cohorts | Explicit UUID allowlist; original/test/production | `src/ml_project/dataset_cohorts.py` |
| Reporting | Growth report + cohort metrics + consistency checks | `src/ml_project/cli.py`, `src/ml_project/cohort_metrics.py` |
| Baseline eval | TF-IDF ranking vs human labels (P@5, R@10, NDCG@5) | `src/ml_project/evaluation.py` |
| Dependency config | `pyproject.toml` — scikit-learn ≥1.4, pandas, joblib; `sentence-transformers` only as optional `[semantic]` extra (not installed in the main env) | — |

---

## 3. Existing matching implementation (verified)

### Flow (`POST /matching/run` — `api/routers/matching.py::run_matching`)

1. **Authorization:** `require_workspace_membership(session, user, payload.workspace_id)`.
2. **Job load:** `Job` by `(id, workspace_id)`; required skills loaded separately from `JobRequirement` rows where `requirement_type == "REQUIRED_SKILL"` (`_required_skills`, joined with `;`).
3. **Candidate load:** associations via `JobCandidate` with `selectinload(JobCandidate.candidate).selectinload(Candidate.skills)`. Matching runs **only on explicitly assigned candidates** — it never creates associations.
4. **TF-IDF ranking** (`matching.py::match_candidates`):
   - Candidate profile text = `current_title + summary + skills` (`PROFILE_TEXT_COLUMNS`), job text = `Job.description`.
   - `TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")` fit **per request** over `[job_text, *profile_texts]`, then `cosine_similarity(vectors[0:1], vectors[1:])`.
   - Missing/NaN values become `""` (`_text`); empty text ⇒ score 0.0.
5. **Evidence signals** (`matching_signals.py::assess_candidate`):
   - `skill_coverage`: semicolon-split exact normalized matching (alias map `SKILL_ALIASES`), returns matched/missing/percent.
   - `experience_compatibility`: `"Meets minimum"/"Below minimum"/"Unknown"` from `min_experience` vs `experience_years`.
   - `location_compatibility`: `"Exact match"/"Remote compatible"/"Different location"/"Unknown"` (remote match only if the *job* mentions remote).
6. **Combined score** (`combined_score`): hand-weighted `0.40*tfidf + 0.35*skill + 0.15*experience + 0.10*location`, scaled 0–100 — explicitly labeled "experimental" in the API (`experimental_combined_score`).
7. **Persistence:** upserted into `MatchResult` keyed by `(job_candidate_id, model_name="tfidf-cosine", model_version="1.0")` (unique constraint `uq_match_results_model_version`). Stores `tfidf_similarity`, `skill_coverage`, `experience_compatibility`, `location_compatibility`, `hybrid_score`, and a JSON `explanation` (matched/missing skills, experience display, unknown flags).
8. **Audit:** `matching.run` event with candidate count.
9. **Frontend:** `GET /matching?workspace_id&job_id` (`get_matching`) returns `MatchingResultResponse` rows sorted by `tfidf_similarity` desc; the React client (`frontend/src/features/matching/api.ts`) types them as `MatchResult` with the `explanation` object for matched/missing skills.
10. **Aggregation:** `GET /matching/score-distribution` buckets hybrid and TF-IDF scores for the workspace.

Fields used (verified): job `description`, `minimum_experience_years`, `location`, `JobRequirement` skills; candidate `current_title`, `summary`, `skills` (relation), `experience_years`, `location`. Not used: `employment_type` (job field exists in the model but is rarely populated), candidate `email`, `CandidateSource` metadata.

---

## 4. Existing supervised-learning infrastructure (verified)

`src/ml_project/modeling.py`:

- `build_pipeline()` → `ColumnTransformer` (numeric: `SimpleImputer(median)` + `StandardScaler`; categorical: `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`) → `RandomForestClassifier(n_estimators=200, random_state=42)`.
- `train_classifier(features, target, test_size=0.2, random_state=42)` → stratified **pair-level** `train_test_split`, `accuracy_score` + `classification_report` (output_dict), model serialized by the CLI via `joblib.dump` (`cli.py::main`).

Assessment:

| Aspect | State | Verdict for Phase 2 |
| --- | --- | --- |
| Input features | Arbitrary CSV columns; no recruitment feature builder | Must be replaced by a DB-derived pair-feature builder |
| Target handling | Generic series; requires ≥2 classes | OK; needs 3-class aware metrics |
| Missing values | Median/most-frequent imputation inside the pipeline | Reusable |
| Categorical encoding | One-hot, unknown-safe | Reusable |
| Validation | **Random pair-level stratified split** | **Not acceptable** — leaks within-job signal (see §8) |
| Metrics | Accuracy + per-class report | Needs macro-F1, balanced accuracy, confusion matrix, per-job ranking metrics |
| Serialization | joblib, no versioning/metadata | Needs model registry-style versioning |
| Framework deps | scikit-learn only | `HistGradientBoostingClassifier` available; **no new dependencies needed** |

Reuse: the `Pipeline`/`ColumnTransformer` structure, imputers, one-hot encoder, joblib serialization, and the `TrainingResult` dataclass shape. Replace: the split strategy, the feature source, and the metric set.

---

## 5. Available database features (verified against `src/ml_project/models.py`)

| Field | Source | Available at prediction time | Notes |
| --- | --- | --- | --- |
| `Job.description` (Text) | jobs | ✅ | TF-IDF signal today |
| `Job.title` (String 250) | jobs | ✅ | |
| `Job.location`, `Job.minimum_experience_years`, `Job.employment_type` (nullable) | jobs | ✅ | `employment_type` mostly NULL in practice |
| `JobRequirement` (`requirement_type="REQUIRED_SKILL"`, `description`, `normalized_value`) | job_requirements | ✅ | current skill source |
| `Job.status` (DRAFT/OPEN/ON_HOLD/CLOSED) | jobs | ✅ | governance feature, weak predictor |
| `Candidate.full_name`, `current_title`, `summary` (Text), `location`, `experience_years` (nullable) | candidates | ✅ | summary is free text (up to ~650 chars in data) |
| `CandidateSkill` (`name`, `normalized_name`, `years_experience` nullable) | candidate_skills | ✅ | richer than CSV semicolon skills |
| `CandidateSource` (provider, source_metadata JSON) | candidate_sources | ✅ but noisy | provenance, weak feature |
| `JobCandidate.stage` (SOURCED→HIRED) | job_candidates | ⚠️ leakage-adjacent | post-evaluation state; exclude from features |
| `MatchResult.*` (tfidf, skill_coverage, experience/location compat, hybrid_score) | match_results | ⚠️ | `hybrid_score` is hand-weighted, excluded by requirement; raw `tfidf_similarity`/`skill_coverage` are pre-evaluation and usable as features |
| `EvaluationLabel`, `EvaluationNote`, `AuditLog` | — | ❌ | labels/notes/decisions — target or provenance only, never features |

Confirmed by schema: **no employment-availability field on candidates**, no structured education/certification tables.

---

## 6. Feature engineering proposal (Proposed)

All features computed from DB fields available before evaluation; no IDs, no labels, no notes, no `hybrid_score`.

| # | Feature | Source fields | Transformation | Type | Missing handling |
| --- | --- | --- | --- | --- | --- |
| 1 | `tfidf_similarity` | Job.description vs Candidate (current_title+summary+skills) | reuse `match_candidates` cosine | float 0–1 | 0.0 when text missing |
| 2 | `skill_coverage_percent` | JobRequirement skills vs `CandidateSkill.normalized_name` | reuse `skill_coverage` logic against normalized skills (already alias-mapped) | float 0–100 | 0 when job has no skills; `has_required_skills` indicator |
| 3 | `matched_skills_count` / `missing_skills_count` | same | count | int | 0 |
| 4 | `required_skills_count` | JobRequirement | count | int | 0 |
| 5 | `experience_gap` | `Candidate.experience_years` − `Job.minimum_experience_years` | numeric difference; clipped | float | NULL when either side NULL → impute median + `experience_unknown` flag |
| 6 | `experience_meets_minimum` | same | boolean | int | derived from #5 |
| 7 | `candidate_skill_years_max` | `CandidateSkill.years_experience` | max over matched skills | float | 0/unknown flag |
| 8 | `location_compatibility_code` | Job.location, Candidate.location | reuse `location_compatibility` → ordinal {Unknown:0, Different:1, Remote:2, Exact:3} | int | 0 |
| 9 | `title_similarity` | Job.title, Candidate.current_title | token-overlap Jaccard on casefolded tokens | float 0–1 | 0 |
| 10 | `summary_job_overlap` | Job.description, Candidate.summary | shared token ratio (cheap lexical) | float 0–1 | 0 |
| 11 | `employment_type_match` | Job.employment_type (nullable) | exact/unknown flag | int | 0 (unknown); **verify data density before relying on it** |
| 12 | `candidate_skills_count` | CandidateSkill | count | int | 0 |

Explicitly excluded: candidate/job IDs, `relevance_label`, reviewer notes, `JobCandidate.stage`, `MatchResult.hybrid_score`, anything post-evaluation. TF-IDF and skill coverage are pre-evaluation matching outputs and are leakage-free; they are also already persisted per pair in `MatchResult`, which makes historical backfill trivial.

---

## 7. Recommended model architecture (Proposed)

Options evaluated for the three-class problem (0/1/2), current n=69:

| Approach | Pros | Cons | Data requirement |
| --- | --- | --- | --- |
| **Random Forest** (existing `modeling.py`) | Already implemented; robust to small data; feature importances | Less accurate on sparse structured features; no native partial-dependence calibration | Works at n≈100 but noisy |
| **HistGradientBoostingClassifier** (scikit-learn, no new deps) | Best tabular accuracy at small-to-medium n; native NaN handling; class_weight support; predict_proba for ranking | Slightly less interpretable | Ideal from n≈300+; usable now |
| TF-IDF baseline (existing) | Zero cost; already evaluated vs labels (`evaluation.py`) | Text-only; misses skill/experience evidence | none |
| Hybrid (model proba + existing signals) | Best UX: learned score + explainable evidence | Two systems to keep consistent | after model v1 is validated |

**Recommendation (Phase 2 first model):**
- `HistGradientBoostingClassifier` over features in §6, using the existing `Pipeline`/`ColumnTransformer` skeleton from `modeling.py` (imputers largely unnecessary thanks to native NaN handling, keep for consistency).
- Keep `RandomForestClassifier` as ablation baseline reusing `train_classifier` with the new feature frame.
- Keep TF-IDF ranking as the always-on fallback when the model is unavailable or data is insufficient.
- Add `predict_proba` to the response so the frontend can show per-class confidence; the "suitability score" is P(class ≥ 1) or the expected label, not a hard argmax — recruiters see uncertainty.
- `combined_score` stays as-is for display continuity; the model output is presented alongside it, not merged into it (avoids re-introducing hand-tuned weights into the learned path).

Rejected for now: sentence-transformers (optional extra not installed; adds heavy deps and needs more data to pay off), deep learning, and any ranking-layer (LambdaMART-style) approach — insufficient labeled jobs.

---

## 8. Validation strategy (Proposed)

**Why pair-level random splitting is unacceptable here:** 12 candidate-pairs share each job (5 jobs × 12 + 3 jobs × 3 + 1 test job × 1). A random split puts near-duplicate pairs (same job description, same skill set) into both train and test; the model memorizes job-specific text/skill patterns and reports inflated accuracy that evaporates on genuinely new jobs. The Phase 1 investigation showed exactly how silent aggregation errors propagate — validation design must prevent the ML equivalent.

**Recommended: `GroupKFold` grouped by job UUID** (`JobCandidate.job_id` / canonical `job_id`):
- All pairs of one job stay in the same fold ⇒ the model is always evaluated on jobs it has never seen — the real deployment condition ("predict suitability for a newly created job").
- `sklearn.model_selection.GroupKFold` (already available; no new dependency). For stratification-by-class within groups at this scale, use `GroupKFold(n_splits=min(5, n_jobs_distinct))` or leave-one-job-out for the original 5-job cohort.
- **Insufficient job groups:** with 12 jobs today, report per-fold results honestly; do not aggregate into a single "accuracy" headline. Leave-one-job-out (12 folds) gives 12 job-level generalization estimates. Set an explicit data gate: model promotion requires ≥20 jobs and ≥300 verified pairs (consistent with existing `DATASET_TARGETS` in `canonical_labels.py`), each class ≥50 examples.
- Stratification caveat: class distribution differs per job (e.g. original jobs have all-0 jobs). Report per-fold class support explicitly.

**Metrics (three-class, per fold and averaged):**
- **Macro-F1** (primary headline — class imbalance 42/14/13 makes accuracy misleading).
- **Per-class precision/recall** (especially class 1, the hardest and most business-relevant boundary).
- **Confusion matrix** (aggregated, plus per-fold) — must show that 0↔2 confusions (the costly errors) are rare.
- **Balanced accuracy**.
- **Ranking metrics (reuse existing `evaluation.py`):** NDCG@5 with graded gains `2^label − 1` (`ndcg_at_k` already implemented), Precision@5 (class-2 hits), Recall@10 — computed per held-out job, macro-averaged, exactly matching how the TF-IDF baseline is currently measured so model-vs-baseline comparison is apples-to-apples.
- **Calibration check** (reliability of predict_proba per class) before any score is shown to recruiters.

**Honesty constraint:** with 69 training-eligible pairs, no metric produced now claims reliable generalization. The model pipeline is built and *validated mechanically*; deployment trust comes only after the data gate is met.

---

## 9. Matching API integration design (Proposed)

Extension, not replacement — existing behavior untouched:

1. **New model version:** supervised predictions persist in the existing `MatchResult` table as `model_name="suitability-gb"`, `model_version` from the registry (e.g. `"2.0.0-rc1"`). The unique constraint `(job_candidate_id, model_name, model_version)` already supports multi-model coexistence — the TF-IDF row stays, a second row holds the model prediction. **No migration needed.**
2. **Fields:** reuse `hybrid_score` semantics as the model's calibrated score column for the new model row (0–1 or 0–100 documented per model), `explanation` JSON storing `predict_proba` per class, top contributing features (feature importances / SHAP-free permutation explanation computed offline), and the matched/missing skill lists copied from the existing signals for evidence display.
3. **New endpoint `GET /matching/suitability?workspace_id&job_id`:** returns assigned candidates ranked by model score, each with `suitability_score`, `class_probabilities {0,1,2}`, `evidence {matched_skills, missing_skills, experience…, tfidf, skill_coverage}` — reusing `MatchingResultResponse` + a small extension schema, so the React client needs only additive typing in `frontend/src/features/matching/api.ts`.
4. **Recruiter flow:** open job → view assigned candidates (unchanged) → suitability predictions visible per candidate → ranking toggle (model score vs TF-IDF vs hybrid) → matched/missing skills (already in `explanation`) → supporting evidence (stored explanation) → recruiter makes the final decision (existing shortlist/hire endpoints in `api/routers/shortlists.py` remain the only path to HIRED).
5. **Decision-support guardrail:** predictions never auto-shortlist or auto-reject; audit events record every model-backed run (`model.suitability.run`) with model_version, so every score shown to a recruiter is traceable — same pattern as the existing `matching.run` audit.

---

## 10. Automatic dataset and retraining lifecycle (Proposed, mapped to existing components)

```
New jobs/candidates (jobs_candidates.py)                    [exists]
→ JobCandidate assignment                                    [exists]
→ matching run → MatchResult (tfidf, signals)                [exists]
→ human evaluation via PUT /evaluations                      [exists]
→ canonical dataset: reconcile() + export_canonical_dataset   [exists, Phase 1.11-verified]
→ data validation: growth-report consistency checks           [exists]; extend to training schema validation
→ training: build feature frame from DB (MISSING)             → train (modeling.py, extended)
→ evaluation: GroupKFold job-level metrics (MISSING)          → evaluation.py metrics reuse
→ model versioning / registry (MISSING)                       → MatchResult.model_version + model metadata table or registry dir
→ approved deployment (MISSING)                               → manual approval step + version pin in API
```

**Existing:** all data-collection, labeling, canonicalization, cohort-gating, and consistency-checking steps. **Missing:** DB-native feature extraction, job-group validation harness, training orchestration CLI, model registry/version metadata, deployment pinning, and scheduled retraining.

**Retraining policy:** periodic and controlled (e.g. monthly cron/CLI run), gated on the existing consistency checks and the data gate (≥20 jobs / ≥300 pairs / class counts), never triggered per evaluation. New verified labels flow in automatically because `export_canonical_dataset` reads the DB; no CSV ever becomes the source of truth — the canonical CSV is an export artifact only.

---

## 11. Missing components

1. **DB-native pair feature builder** (the single biggest gap) — currently features exist only transiently inside `run_matching` or via CSVs.
2. **Job-group-aware validation harness** — `modeling.py` has only random splits.
3. **Training CLI** — `ml-project train` exists but reads an arbitrary CSV/target with no feature builder, no grouping, no versioning.
4. **Model registry** — version metadata, training-data hash (canonical dataset SHA), metrics, approval state. `MatchResult.model_version` shows persistence precedent but nothing records *training* provenance.
5. **Suitability API endpoint + frontend typing** (§9).
6. **Prediction explanation strategy** for GBT (permutation importances offline; keep evidence signals as primary UI explanation).
7. **Calibration & monitoring** — score distribution drift checks; ready hook: existing `score-distribution` endpoint pattern.
8. **`employment_type` data density check** before it becomes a feature.

---

## 12. Risks and technical constraints

| Risk | Mitigation |
| --- | --- |
| Tiny dataset (69 pairs, 12 jobs) | validation harness + data gate; no promotion claims until gates met |
| Class imbalance (42/14/13) | macro-F1/balanced accuracy, class weights, per-class reporting |
| Job-level leakage | GroupKFold by job UUID; regression test that no job spans folds |
| Label noise / single-reviewer labels | existing conflict detection; multi-reviewer disputes already excluded; consider double-labeling key pairs |
| `hybrid_score` confusion (hand-weighted vs model) | separate model rows in `MatchResult`; distinct model_name |
| CSV drift | canonical dataset DB-first (Phase 1.11 fixed); CSV only an export artifact |
| Dashboard-test contamination | allowlist exclusion enforced by cohort metrics + training_safe field (verified) |
| No new dependencies allowed now | use scikit-learn's `HistGradientBoostingClassifier`; defer sentence-transformers |
| Per-request TF-IDF vectorizer refit | fine at current scale; note for scaling review later |

---

## 13. Recommended implementation phases

| Phase | Scope | Depends on |
| --- | --- | --- |
| **2.1 Feature extraction** | DB-native pair feature builder (`features.py`) reusing `matching_signals` logic against ORM objects; unit tests; frozen feature schema | none |
| **2.2 Training harness** | Extend `modeling.py`: feature-frame input, `GroupKFold(job_id)`, macro-F1/balanced-accuracy/confusion + reuse `evaluation.py` ranking metrics; training CLI subcommand writing a model registry record | 2.1 |
| **2.3 Baseline + ablation** | TF-IDF-only features vs full features; RF vs HistGB — documented comparison, no deployment | 2.2 |
| **2.4 Registry + versioning** | model metadata (version, dataset SHA, metrics, approval flag); `MatchResult` persistence under `model_name="suitability-gb"` | 2.3 |
| **2.5 API integration** | `GET /matching/suitability`; evidence in response; audit events; frontend typing | 2.4 |
| **2.6 Data growth + retrain cadence** | periodic controlled retraining CLI; data-gate enforcement; drift monitoring | 2.5 |
| **(continuous)** | recruiter labeling of new jobs/candidates — the actual bottleneck | — |

Approval needed before development: (a) adoption of HistGradientBoosting as primary model class, (b) writing model predictions into the existing `MatchResult` table under a new model_name (no schema change, but new data semantics), (c) the data-gate thresholds for deployment, (d) later (optional, needs approval): sentence-transformers dependency for semantic similarity.
