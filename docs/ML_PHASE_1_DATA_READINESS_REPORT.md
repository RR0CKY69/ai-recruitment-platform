# Apex Recruit — ML Phase 1: Dataset Readiness Audit Report

**Date:** 2026-11-24
**Scope:** Investigation and dataset preparation assessment only. No application code was modified, no dependencies installed, no model trained, no synthetic data generated. All statistics below were computed directly from the actual local files and database.

---

## 1. Existing Architecture Assessment (verified against source)

| File | Finding |
|---|---|
| `src/ml_project/matching.py` | TF-IDF + cosine similarity baseline, refit per run, discarded. Not a supervised model. |
| `src/ml_project/matching_signals.py` | Rule-based signals (skill coverage, experience, location) + fixed hand-tuned weights (0.40/0.35/0.15/0.10). No learning. |
| `src/ml_project/modeling.py` | A genuine supervised `RandomForestClassifier` in a leakage-safe sklearn `Pipeline` (`ColumnTransformer` + median/mode imputers + scaler + one-hot encoder, `joblib.dump` persistence). **Decoupled from matching** — referenced only by `cli.py` and `tests/test_modeling.py`. |
| `src/ml_project/evaluation.py` | Ranking metrics (P@k, R@k, NDCG@k with graded 0/1/2 labels); requires complete per-job label sets. Currently dormant. |
| `src/ml_project/evaluation_review.py` | Human label collection UI/logic; persists labels + reviewer notes. Labels are stored but never consumed for training. |
| `src/ml_project/models.py` | `EvaluationLabel` (relevance_label, review_status, reviewer_id) and `EvaluationNote` tables exist — the schema already supports supervised label collection. `MatchResult` persists all scoring signals per pair. |
| `src/ml_project/api/routers/matching.py` | Orchestration only; ranks by TF-IDF, persists results. No ML inference. |
| Tests | 24 test files; guards include `test_matching_baseline_unchanged.py` (baseline is intentionally fixed) and `test_modeling.py` (generic RF utility). |

**Conclusion of Step 1:** the *infrastructure* for supervised learning exists (pipeline, CLI, persistence, label tables), but the matching path is entirely deterministic and the labeled dataset is the bottleneck.

---

## 2. Dataset Statistics (computed from `data/*.csv` and live DB)

| # | Metric | Value | Source |
|---|---|---|---|
| 1 | Total jobs | **5** (J001–J005) | `jobs.csv` |
| 2 | Total candidates | **12** (C001–C012) | `candidates.csv` |
| 3 | Total job-candidate pairs | **60** (5 × 12, full cross-product) | `evaluation.csv` |
| 4 | Reviewed labels (CSV) | **21 / 60** (`label_review_status = "reviewed"`) | `evaluation.csv` |
| 5 | Missing labels | **39 / 60** (all `needs_human_review`, `relevance_label` = NaN) | `evaluation.csv` |
| 6 | Live DB labels | **25** rows in `EvaluationLabel`, all `review_status = REVIEWED` → **0/16/6/3** for labels None/0/1/2... actually **16×0, 6×1, 3×2** | DB `EvaluationLabel` via `JobCandidate` |
| 7 | Relevance distribution (CSV reviewed, n=21) | **0: 15 (71%), 1: 4 (19%), 2: 2 (10%)** | `evaluation.csv` |
| 8 | Relevance distribution (DB, n=25) | **0: 16 (64%), 1: 6 (24%), 2: 3 (12%)** | live DB |
| 9 | Complete job evaluation groups | **1 of 5** (J001 fully reviewed). J002: 8/12, J005: 1/12, J003/J004: 0/12 | `evaluation.csv` |
| 10 | Duplicate records | **0** — no duplicate job IDs, candidate IDs, or (job, candidate) pairs | all CSVs |
| 11 | Missing feature values | **0** across all columns of `jobs.csv`, `candidates.csv`, `evaluation.csv` | pandas audit |
| 12 | Union of CSV + DB verified labels | **~46 pairs with verified 0/1/2 labels** (21 CSV + 25 DB; overlap not reconciled — see caveats) | both |

### Data quality observations
- No nulls, no duplicates, clean schemas — the data is *clean* but *tiny*.
- `label_review_status` was **not** treated as target; only verified human `relevance_label` 0/1/2 was counted.
- All 12 candidate summaries are ~100 chars (fictional, uniform-length). All 5 job descriptions are 2–3 sentences. Feature signal will be weak and positional.
- Severe **class imbalance**: class 2 ("Fully Relevant") has only 2–3 examples across the entire dataset.

---

## 3. Label Distribution Summary

| Label | Meaning | CSV reviewed | DB reviewed | Total (approx.) |
|---|---|---|---|---|
| 0 | Not Relevant | 15 | 16 | 31 |
| 1 | Partially Relevant | 4 | 6 | 10 |
| 2 | Fully Relevant | 2 | 3 | 5 |
| — | Missing / pending | 39 | 0 | 39 |

Per-class sample counts of 2–5 for the minority classes are far below any usable minimum for a 3-class classifier.

---

## 4. Proposed Pair-Level Feature Schema

Every feature is derivable from existing `jobs.csv` + `candidates.csv` columns (and equivalently from the DB `Job`/`Candidate`/`MatchResult` tables):

| Feature | Type | Derivation | Available? |
|---|---|---|---|
| `tfidf_similarity` | float | TF-IDF cosine similarity of job description vs candidate profile text (`matching.py` already computes it) | ✅ |
| `skill_coverage_percent` | float | matched required skills / required skills (`matching_signals.skill_coverage`) | ✅ |
| `required_skill_count` | int | count of job's required_skills | ✅ |
| `missing_skill_count` | int | required − matched | ✅ |
| `candidate_experience_years` | int | `candidates.experience_years` | ✅ |
| `min_required_experience` | int | `jobs.min_experience` | ✅ |
| `experience_compatibility` | categorical | "Meets minimum"/"Below minimum"/"Unknown" (`matching_signals`) | ✅ |
| `experience_gap` | int | candidate − minimum (signed; more informative than binary) | ✅ |
| `location_compatibility` | categorical | "Exact match"/"Remote compatible"/"Different location"/"Unknown" | ✅ |
| `title_compatibility` | float | TF-IDF cosine of job title vs candidate current title, or token overlap ratio | ✅ |
| `summary_length` / profile richness | int | chars/words of summary — "relevant profile information" proxy | ✅ |

**Not available / not derivable from current data:** semantic embeddings (`semantic_similarity` is always `None`), historical recruiter decisions (shortlist/hire outcomes exist in DB but are not linked as labels), salary/education/industry fields.

**Target variable:** `relevance_label ∈ {0, 1, 2}` — verified human labels only. `label_review_status` and any post-review workflow state (shortlist stage, interview decisions) are **excluded** from features to prevent leakage.

---

## 5. Data Leakage Risks (Step 4 assessment)

| Risk | Status |
|---|---|
| Candidate IDs as features | Must be excluded — with 5 jobs/12 candidates the model would memorize pairs. Only derived numeric/categorical features allowed. |
| Human labels in inputs | `relevance_label`, `review_status`, `reviewer_id`, `EvaluationNote` must never appear in `X`. The existing `modeling.py` pattern (explicit feature column list) supports this. |
| Post-review decisions as predictors | Shortlist stage, interview outcomes, `MatchResult.hybrid_score` must be excluded (hybrid score encodes the deterministic pipeline's opinion, and its weights are the thing we want to *learn*, not leak). TF-IDF/skill signals computed from raw text are safe. |
| Duplicate pairs across train/test | Zero duplicates today; any future label merge (CSV + DB) must deduplicate on `(job_id, candidate_id)` before splitting. |
| Group-aware splitting | **Mandatory**: `GroupKFold` / `GroupShuffleSplit` on `job_id`, so all candidates of a job land in the same fold. Random splits would leak job-level characteristics. With 1 fully-labeled job, this is currently impossible in practice. |
| TF-IDF vocabulary leakage | The current per-run fit is safe for inference but **unsafe for training**: fitting the vectorizer on the full corpus before splitting leaks test-document statistics. Correct approach: fit `TfidfVectorizer` inside the sklearn `Pipeline` on training folds only, then `transform` test folds. |

---

## 6. Recommended Model Design (Step 5 — to be implemented in Phase 2)

- **Estimator:** `RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)`.
- **Pipeline (sklearn):** `ColumnTransformer` → numeric branch: `SimpleImputer(median)` + `StandardScaler`; categorical branch (`experience_compatibility`, `location_compatibility`): `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`; plus the TF-IDF similarity as a precomputed numeric column (vectorizer fitted inside the pipeline, never on full data). This mirrors the existing, already-tested `build_pipeline()` in `modeling.py`.
- **Missing-value handling:** imputers in both branches; "Unknown" as an explicit categorical level rather than NaN dropping.
- **Imbalance:** `class_weight="balanced"`; report per-class metrics; do not oversample synthetically (SMOTE) given tiny data — prefer collecting more minority-class (2) labels.
- **Evaluation:** `GroupShuffleSplit`/`GroupKFold` grouped by `job_id`, stratified where feasible; metrics = Accuracy, Precision (macro + per-class), Recall (macro + per-class), **Macro F1** (primary), Confusion Matrix, per-class classification report.
- **Serialization:** `joblib.dump(model, "reports/artifacts/suitability_model_v1.joblib")` with a metadata sidecar (feature list, training timestamp, label counts) — reusing the pattern already in `cli.py`.

---

## 7. Dataset Sufficiency Assessment (Step 6) — **INSUFFICIENT**

**Verdict: the current dataset cannot support meaningful supervised training. Do not train.**

Quantitative reasoning:

| Requirement | Available | Needed (rule of thumb) |
|---|---|---|
| Verified labeled pairs | ~21–46 (CSV/DB, overlap unreconciled) | ≥ 300–500 for a stable 3-class RF |
| Examples of class 2 ("Fully Relevant") | 2–5 | ≥ 50–100 per class |
| Independent job groups | 1–5 | ≥ 20–30 jobs for grouped CV |
| Complete job groups | 1 (J001) | ≥ 20 |

Additional problems: the 60 pairs come from a fictional dataset of 12 candidates whose profiles are near-duplicates in structure; a model trained on this would memorize, and any reported accuracy would be meaningless. **No artificial accuracy will be reported, and none was computed.**

### Structured data collection strategy (how recruiters contribute labels)

1. **Complete existing groups first.** Finish J002 (4 pending), J005 (11 pending), J003/J004 (12 each) → 39 pairs from `evaluation.csv` via the existing `evaluation_review.py` flow.
2. **Scale the corpus.** Add ≥ 20–30 *real* jobs and 10–20 associated candidates each (≈ 300+ pairs). Every new job must get a **complete** label set over its associated candidate pool — complete groups are what make grouped evaluation possible.
3. **Label via the product.** Recruiters label during normal review: the evaluation/review UI already writes `relevance_label` + `review_status` + notes to the DB (`EvaluationLabel`). Make "relevance rating" a required step of candidate review so labels accumulate organically.
4. **Balance the classes deliberately.** Target roughly 40% / 35% / 25% across 0/1/2. Encourage recruiters to distinguish "partially relevant" from "fully relevant" with the note field; periodic label-consistency spot checks (same pair labeled twice by different reviewers).
5. **Reconcile CSV and DB labels.** The CSV (`evaluation.csv`, 60 pairs, fictional IDs J###/C###) and the DB (`EvaluationLabel`, 25 rows, UUIDs) are two disjoint label stores on different ID schemes. Before training, a single canonical label table keyed on `(job_id, candidate_id)` must be established.
6. **Minimum gate to start Phase 2:** ≥ 300 verified pairs, ≥ 50 examples of class 2, ≥ 20 complete job groups.

---

## 8. Recommended Next Phase (Phase 2, after the gate is met)

1. Build `build_training_dataset()` — joins jobs × candidates × verified labels into the feature schema of §4, deduplicated, with `job_id` retained only as a grouping key.
2. Extend `modeling.py` with `train_suitability_model()` using the §6 pipeline, `GroupShuffleSplit(job_id)` CV, macro-F1 reporting, and `joblib` persistence.
3. Add leakage tests (no ID/label columns in `X`, no duplicate pairs across folds) alongside the existing test suite.
4. Wire the persisted model into the API as a new `MODEL_NAME = "rf-suitability-v1"` alongside (not replacing) the deterministic baseline, keeping `test_matching_baseline_unchanged.py` green.

---

## 9. Final Answer: Is Apex Recruit ready to train its first supervised ML model?

**No — not yet.** The *engineering* readiness is high: a leakage-safe Random Forest pipeline, CLI, joblib persistence, label tables, and evaluation code already exist and are tested. But the *data* readiness is failing:

- Only **~21–46 verified human labels** exist (of which just **2–5 are "Fully Relevant"**).
- Only **1 of 5 job evaluation groups is complete**; grouped train/test splitting is therefore impossible today.
- CSV and DB label stores are disjoint and unreconciled.

**Exact next steps, in order:**
1. Reconcile `evaluation.csv` and the `EvaluationLabel` table into one canonical pair-level label store.
2. Complete the 39 pending reviews in the existing dataset via `evaluation_review.py`.
3. Onboard ≥ 20–30 real jobs with associated candidate pools and require a relevance label for every reviewed pair (target ≥ 300 verified pairs, ≥ 50 class-2 examples, ≥ 20 complete groups).
4. Only then implement the Phase 2 training pipeline described in §6/§8 — reusing `modeling.py::build_pipeline()` with grouped, stratified evaluation.

Until step 3's gate is met, any trained model would be memorization and any reported accuracy would be fabricated.
