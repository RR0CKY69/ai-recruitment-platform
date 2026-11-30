# Apex Recruit — Machine Learning Functionality Audit & Technical Report

**Date:** 2026-11-24
**Scope:** Static source-code investigation of the Apex Recruit project (`D:\Directory\Apex Recruit`). No application code was modified. Every claim below was verified against the actual source files; line numbers refer to the current state of the repository.

---

## 1. Executive Summary

Apex Recruit does **not** train a supervised machine-learning model for candidate-job matching. Its matching engine is an **unsupervised, explainable text-similarity baseline** built from three components:

1. **TF-IDF feature extraction** (`sklearn.feature_extraction.text.TfidfVectorizer`) over the job description and candidate profile texts.
2. **Cosine similarity** (`sklearn.metrics.pairwise.cosine_similarity`) between the job vector and each candidate vector.
3. **Rule-based evidence signals** (skill coverage, experience compatibility, location compatibility) combined with the TF-IDF score by a fixed, hand-tuned weighted formula — not a learned model.

The only genuinely *trained* model in the codebase is a generic tabular **Random Forest classifier** in `src/ml_project/modeling.py`, exposed via a CLI (`src/ml_project/cli.py`). It is **not connected to the matching pipeline at all** — it is a standalone training utility (and test subject), not part of candidate ranking.

The system never persists a fitted vectorizer or a trained model between runs. The TF-IDF vocabulary is rebuilt from scratch on every matching run, learned exclusively from the current job description plus the candidate profiles of that run.

**Correct technical name of the implemented approach:**
> *"TF-IDF-Based Text Feature Extraction with Cosine Similarity for Candidate–Job Matching, augmented by deterministic rule-based evidence signals."*

---

## 2. Main ML Implementation File

| Attribute | Value |
|---|---|
| **Primary file** | `src/ml_project/matching.py` |
| **Main function** | `match_candidates(job_description: str, candidates: pd.DataFrame) -> pd.DataFrame` (lines 23–56) |
| **Responsibility** | Rank candidate profiles by TF-IDF cosine similarity against one job description |
| **Dependencies** | `pandas`, `sklearn.feature_extraction.text.TfidfVectorizer` (line 9), `sklearn.metrics.pairwise.cosine_similarity` (line 10) |

Key internals of `match_candidates`:

- `PROFILE_TEXT_COLUMNS = ("current_title", "summary", "skills")` (line 13) — the profile text is a space-joined concatenation of these three candidate columns.
- `_text()` (lines 16–20) converts missing/non-text CSV values (`pd.NA`) into empty strings and strips whitespace — this is the only preprocessing applied.
- Line 42: `TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")` — the default sklearn tokenizer with a permissive word-character pattern.
- Line 43: `vectorizer.build_analyzer()` is used once as a **pre-flight emptiness check** (lines 44–46): if the job text is empty, all profiles are empty, or no text yields any token, every candidate gets `similarity_score = 0.0` (line 47) and vectorization is skipped. This prevents the sklearn "empty vocabulary" crash.
- Line 49: `vectorizer.fit_transform([job_text, *profile_texts])` — the vocabulary and IDF weights are fitted **once over the job text plus all candidate texts together** (a single corpus).
- Line 50: `cosine_similarity(vectors[0:1], vectors[1:]).ravel()` — row 0 of the matrix (the job) is compared against all other rows (the candidates).
- Lines 52–56: results are reduced to `RESULT_COLUMNS = ["candidate_id", "name", "similarity_score"]` (line 12) and sorted descending with a *stable* sort, so equal scores keep their input order.

A CLI entry point `main()` (lines 59–78) ranks the bundled fictional candidates in `data/jobs.csv` / `data/candidates.csv` for a given `--job-id`.

---

## 3. Supporting Files and Functions

### 3.1 `src/ml_project/matching_signals.py` — Rule-based evidence signals (no ML)

Purpose: transparent, non-ML candidate evidence, explicitly *not* merged into one opaque qualification score by this module.

| Function | Lines | Purpose |
|---|---|---|
| `_normalize_term()` | 12–16 | Casefolds and collapses whitespace |
| `_split_terms()` | 19–22 | Splits semicolon-delimited skill lists |
| `normalize_skill()` | 109–113 | Maps skill aliases via the hardcoded `SKILL_ALIASES` dict (lines 91–106), e.g. `js → javascript`, `reactjs → react` |
| `skill_coverage()` | 25–36 | Exact normalized-term matching of required vs. candidate skills → matched/missing lists and `skill_coverage_percent` |
| `experience_compatibility()` | 39–48 | `"Meets minimum"` / `"Below minimum"` / `"Unknown"` |
| `location_compatibility()` | 51–61 | `"Exact match"` / `"Remote compatible"` (if job location contains the word *remote*) / `"Different location"` / `"Unknown"` |
| `assess_candidate()` | 64–88 | Aggregates all three signals for one job–candidate pair |
| `combined_score()` | 116–128 | **Fixed hand-tuned weighted formula** — see §7 |

### 3.2 `src/ml_project/api/routers/matching.py` — API orchestration

| Function | Lines | Purpose |
|---|---|---|
| `run_matching()` (POST `/matching/run`) | 106–257 | Loads the job and its explicitly assigned `JobCandidate` associations from the database, builds a DataFrame of `candidate_id / name / current_title / summary / skills` (lines 149–160), calls `match_candidates()` (line 161), calls `assess_candidate()` + `combined_score()` per candidate (lines 170–176), and upserts a `MatchResult` row (lines 179–224) |
| `get_matching()` (GET `/matching`) | 260–296 | Returns persisted match results sorted by TF-IDF similarity descending |
| `get_match_score_distribution()` | 299–328 | SQL-side bucket aggregation of persisted hybrid and TF-IDF scores |
| `MODEL_NAME = "tfidf-cosine"`, `MODEL_VERSION = "1.0"` | 40–41 | Labels persisted scores; `semantic_similarity` is always stored as `None` (lines 195, 235) — embeddings are **not implemented** |

### 3.3 `src/ml_project/evaluation.py` — Ranking-quality evaluation (offline, CSV-based)

| Function | Lines | Purpose |
|---|---|---|
| `precision_at_k()` | 37–47 | Fraction of top-k ranked candidates labeled fully relevant (2) |
| `recall_at_k()` | 50–63 | Fraction of all relevant candidates found in top-k |
| `ndcg_at_k()` | 66–84 | NDCG with graded labels 0/1/2 |
| `evaluate_job_ranking()` | 87–132 | Only computes metrics when *every* candidate of a job has a valid human label; otherwise reports `incomplete_labels` |
| `evaluate_baseline()` | 135–183 | Runs `match_candidates()` per job and appends a macro-average row |
| `main()` | 186–205 | CLI: reads `data/jobs.csv`, `data/candidates.csv`, `data/evaluation.csv`, writes `reports/baseline_evaluation.csv` |

This module **consumes** human relevance labels to *measure* the ranking; it never feeds them back into the matcher. No training, no re-fitting, no weight learning.

### 3.4 `src/ml_project/evaluation_review.py` — Human label collection (no ML)

- `load_review_data()` (34–78): joins evaluation pairs to job/candidate details, adds matched/missing skill columns for reviewer reference.
- `save_human_label()` (123–169): persists a recruiter's relevance label (0/1/2) and reviewer note back to `data/evaluation.csv` / `data/evaluation_notes.csv`.

Human feedback is **collected and stored**, but nothing in the codebase consumes it to retrain or re-tune the matcher.

### 3.5 `src/ml_project/modeling.py` + `src/ml_project/cli.py` — Trained model, but unrelated to matching

- `modeling.py::build_pipeline()` (26–51): a leakage-safe sklearn `Pipeline` — `SimpleImputer(median)` + `StandardScaler` for numerics, `SimpleImputer(most_frequent)` + `OneHotEncoder` for categoricals, wrapped in a `ColumnTransformer`, followed by `RandomForestClassifier(n_estimators=200, random_state=42)`.
- `modeling.py::train_classifier()` (54–83): stratified `train_test_split`, `model.fit()`, `model.predict()`, accuracy and classification report.
- `cli.py::main()` (14–38): CLI subcommand `ml-project train --data <csv> --target <col> --output <path>` that trains this classifier on an arbitrary CSV and saves it with `joblib.dump()` (line 35).

**Connection to matching: none.** Grep of the whole `src/` tree confirms `train_classifier` is referenced only by `cli.py` and `tests/test_modeling.py`. No fit/saved artifact of this model is ever loaded by the API or matcher.

### 3.6 Other supporting files (non-ML)

| File | Responsibility |
|---|---|
| `src/ml_project/job_processing.py` | `load_jobs()` — CSV load with column/duplicate-ID validation |
| `src/ml_project/dataset_validation.py` | `validate_datasets()` — validates `jobs.csv` / `candidates.csv` schemas and IDs |
| `src/ml_project/boolean_generator.py` | `generate_boolean_query()` — AND-combines required skills into a Boolean search string (recruitment sourcing, not ML) |
| `src/ml_project/models.py` | `MatchResult` ORM model (lines 287–301) persisting `tfidf_similarity`, `skill_coverage`, `experience_compatibility`, `location_compatibility`, `semantic_similarity` (always `None`), `hybrid_score`, `explanation` JSON |
| `src/ml_project/api/routers/shortlists.py` | Shortlist CRUD (workflow, no ML) |
| `tests/test_matching.py`, `tests/test_matching_baseline_unchanged.py`, `tests/test_matching_signals.py`, `tests/test_modeling.py` | Behavioral guards, including a test that the matching baseline stays unchanged |

---

## 4. TF-IDF Technical Explanation (as implemented)

The implementation uses exactly three sklearn functions:

1. **`TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")`** — `matching.py:42`. Builds (a) a vocabulary of all unique tokens across the corpus and (b) an IDF weight per term. Tokenization is sklearn's default regex (`\b\w+\b`); `lowercase=True` (the default) is applied; sklearn's built-in default English stop-word list is **not** enabled (no `stop_words` argument), so common words like "and" or "the" are kept; no stemming or lemmatization is performed (no `nltk`, no `spacy`, no `TfidfVectorizer(tokenizer=...)` customization).

2. **`fit_transform()`** — `matching.py:49`. Called on the corpus `[job_text, *profile_texts]`. Internally this performs:
   - **Fit phase (statistics learning, not model training):** builds the vocabulary (every unique word appearing in the job description *or* any candidate profile of that run) and computes IDF from document frequency across those same documents.
   - **Transform phase:** converts each document into a sparse TF-IDF vector — term frequency in the document multiplied by the inverse document frequency, then L2-normalized (sklearn default `norm='l2'`).

3. **`cosine_similarity(vectors[0:1], vectors[1:])`** — `matching.py:50`. Computes the cosine of the angle between the (L2-normalized) job vector and each candidate vector → one similarity score per candidate in [0, 1].

**Critical detail — where the vocabulary comes from:** it is learned from **job description + candidate profiles together** in a single `fit_transform` call. It is *not* a persistent vocabulary fitted once on a separate training corpus. There is no `fit()` on a historical dataset and no `transform()` of new data against a stored vectorizer. Every matching run re-fits a throwaway vectorizer over only the documents of that run — and this is even asserted as intentional behavior by `tests/test_matching_baseline_unchanged.py`.

**Combined scoring formula** (`matching_signals.py:116–128`):

```
hybrid_score = 100 × ( 0.40 × tfidf_similarity
                     + 0.35 × skill_coverage_percent/100
                     + 0.15 × (1 if experience met else 0)
                     + 0.10 × location_score )   # Exact=1.0, Remote=0.7, else 0.0
```

The weights are hardcoded constants, not learned parameters.

---

## 5. Text Preprocessing Analysis

| Aspect | Status | Evidence |
|---|---|---|
| Missing data handling | ✅ Implemented | `_text()` returns `""` for `pd.isna` values (`matching.py:16–20`); API router substitutes `""` for null `current_title`/`summary` (`routers/matching.py:156–158`) |
| Whitespace trimming | ✅ Implemented | `str(value).strip()` (`matching.py:20`) |
| Lowercasing | ✅ Implemented (implicit) | sklearn's `TfidfVectorizer` defaults to `lowercase=True`; not explicitly set in code |
| Duplicate data handling | ⚠️ Partial | Duplicate *text* is not deduplicated; duplicate *job IDs* are rejected in `job_processing.py:15–16` and duplicate label pairs in `evaluation.py:144–145`, but nothing de-duplicates identical candidate profiles |
| Stop-word removal | ❌ Not implemented | No `stop_words` argument; sklearn's default list is not enabled |
| Custom tokenization | ❌ Not implemented | Default regex token pattern only (with a widened `\b\w+\b` pattern, line 42) |
| Stemming / Lemmatization | ❌ Not implemented | No NLTK/spaCy dependency or usage anywhere |
| Profile text construction | ✅ Implemented | `current_title + " " + summary + " " + skills` (`matching.py:36–39`) |
| Empty-corpus guard | ✅ Implemented | `build_analyzer()` pre-flight check (`matching.py:43–47`) |

---

## 6. Feature Extraction and Vectorization

- **Text → numbers:** each document (job text, candidate text) becomes one sparse TF-IDF row vector. A word appearing often in a candidate's profile but rarely across the whole run-corpus gets a high weight; words appearing in nearly every profile (e.g., "engineer") are down-weighted by IDF.
- **Vocabulary:** union of all tokens in the job description and the candidate profile texts of the current run only.
- **Dimensions:** sparse matrix of shape `(1 + N_candidates, |vocabulary|)`, where row 0 is the job.
- **Normalization:** L2 (sklearn default), which is why raw dot-product equals cosine similarity.

---

## 7. Cosine Similarity Implementation

- `cosine_similarity(vectors[0:1], vectors[1:])` (`matching.py:50`) computes `dot(job, candidate) / (‖job‖ × ‖candidate‖)` for each candidate in one vectorized call.
- Output is a 1-D array of scores in [0, 1] (non-negative because TF-IDF weights are non-negative), assigned to `ranked["similarity_score"]`.
- The API router sorts results by TF-IDF similarity descending (`routers/matching.py:256`, `:295`), i.e., **the primary ranking key is raw TF-IDF similarity, not the hybrid score** (the hybrid score is displayed as an experimental metric, cf. the `/score-distribution` endpoint labels "experimental combined score", `routers/matching.py:318–322`).
- `combined_score()` (`matching_signals.py:116–128`) is a deterministic, hand-weighted fusion of the four evidence signals — no learning involved.

---

## 8. Complete Execution Workflow

| Step | Status | Implementation |
|---|---|---|
| 1. Job description entered / stored | ✅ Implemented | `Job.description` in DB (`routers/matching.py:114–118`); or `data/jobs.csv` for the CLI |
| 2. Candidate association to job | ✅ Implemented | `JobCandidate` associations; only explicitly assigned candidates are scored (`routers/matching.py:120–127`, comment line 148) |
| 3. Profile text construction | ✅ Implemented | `current_title + summary + skills` (`matching.py:36–39`; router lines 149–160) |
| 4. Text preprocessing (missing-value → `""`, trim, lowercase) | ✅ Implemented (minimal) | `matching.py:16–20` + sklearn defaults |
| 5. Stop-word removal / stemming / lemmatization | ❌ Not implemented | — |
| 6. TF-IDF vectorization (`fit_transform` over job + profiles) | ✅ Implemented | `matching.py:42–49` |
| 7. Cosine similarity job vs. each candidate | ✅ Implemented | `matching.py:50` |
| 8. Rule-based evidence signals | ✅ Implemented | `assess_candidate()` (`matching_signals.py:64–88`) |
| 9. Combined weighted score | ✅ Implemented (experimental) | `combined_score()` (`matching_signals.py:116–128`) |
| 10. Persist results | ✅ Implemented | `MatchResult` upsert (`routers/matching.py:179–224`), model labeled `tfidf-cosine` v1.0 |
| 11. Candidate ranking | ✅ Implemented | Stable sort by similarity descending (`matching.py:52–56`, `routers/matching.py:256`) |
| 12. Human review / shortlisting | ✅ Implemented (workflow, not ML) | Shortlist endpoints (`routers/shortlists.py`), stage transitions (`routers/jobs_candidates.py:467–575`) |
| 13. Human relevance-label collection | ✅ Implemented | `evaluation_review.py::save_human_label()` |
| 14. Ranking-quality evaluation with labels | ✅ Implemented (offline) | `evaluation.py::evaluate_baseline()`; current `reports/baseline_evaluation.csv` shows all jobs `incomplete_labels` — no metrics could be produced yet because no job has a complete label set |
| 15. Learning from human feedback / retraining | ❌ Not implemented | Labels are stored and measured against, never used to update weights, vocabulary, or a model |
| 16. Semantic similarity (embeddings) | ❌ Not implemented | Column exists, always `None` (`routers/matching.py:195`) |

---

## 9. Dataset and Model Training Analysis

**What data exists** (`data/` directory):

| File | Contents |
|---|---|
| `jobs.csv` | 5 fictional jobs (id, title, description, required_skills, min_experience, location) |
| `candidates.csv` | 12 fictional candidates (id, name, title, summary, skills, experience_years, location) |
| `evaluation.csv` | 60 job-candidate pairs with `relevance_label` (0/1/2) and `label_review_status`; only J001 (all 12), parts of J002 and J005 are labeled `reviewed`; the rest are `needs_human_review` |
| `evaluation_notes.csv` | Reviewer notes keyed by job-candidate pair |

**Findings:**

- **Loading data is not training.** `jobs.csv`/`candidates.csv` are *inputs* to scoring (CLI, `matching.py:70–71`) or validation (`dataset_validation.py`), not a training set. No labels are ever read by `match_candidates()`.
- **Fitting the TF-IDF vectorizer is not supervised model training.** `fit_transform()` (`matching.py:49`) computes corpus statistics (vocabulary + IDF) from unlabeled documents only. No target variable, no loss, no parameter optimization — and crucially, no `.predict()`. The vectorizer is then discarded; it is never saved or reloaded (no joblib/pickle serialization of the vectorizer anywhere).
- **A predictive model *is* trained — but not for matching.** `modeling.py::train_classifier()` + `cli.py` train a Random Forest on an arbitrary user-supplied CSV and save it with `joblib`. It is a general-purpose demo/utility pipeline, entirely decoupled from the recruitment logic (nothing imports it except its own CLI and tests).
- **No learning from historical recruitment decisions.** Human labels in `evaluation.csv` are used only for *offline measurement* (`evaluation.py`) and are *collected* for review (`evaluation_review.py`). Nothing reads them to change behavior.
- **Re-fitting happens on every run.** Every `POST /matching/run` (and every CLI invocation) constructs a fresh `TfidfVectorizer` and fits it on that run's documents. There is no warm-start, cache, or persisted model.
- **Evaluation status today:** `reports/baseline_evaluation.csv` shows `no_fully_labeled_jobs` — because `evaluate_job_ranking()` requires *every* candidate of a job to be labeled, and no job currently satisfies that.

---

## 10. TF-IDF vs Linear Regression Comparison

| Feature | TF-IDF + Cosine Similarity (Apex Recruit) | Linear Regression |
|---|---|---|
| **Main purpose** | Represent documents as weighted term vectors and rank them by directional similarity | Fit a linear mapping from features to a numeric target for prediction |
| **Learns from data** | Only descriptive statistics (vocabulary, document frequency/IDF) from unlabeled text | Estimates coefficients by minimizing a loss (e.g., least squares) against labeled targets |
| **Training required** | No supervised training; vectorizer is "fitted" (statistics computed) per run and discarded | Yes — an optimization step over labeled data |
| **Predicts numerical output** | No prediction — outputs a similarity score per document pair, not a learned target | Yes — predicts a continuous target value |
| **Uses labeled data** | No (unsupervised / statistical) | Yes (supervised) |
| **Creates numerical representations** | Yes — this is its core role (feature extraction/vectorization) | No — it consumes numerical features produced by some other step |
| **Main mathematical operation** | Term-frequency × inverse-document-frequency, L2 normalization, cosine of the angle between vectors | Weighted linear combination (dot product) of features with fitted coefficients, minimizing squared error |
| **Output** | Sparse TF-IDF matrix + pairwise similarity scores in [0, 1] | Real-valued prediction per input |

### Is TF-IDF preprocessing, a model, or both?

TF-IDF is precisely a **feature-extraction / text-vectorization technique** — a mathematical weighting scheme. Classifying it against the requested categories:

- **Preprocessing technique?** Only tangentially. The true *preprocessing* in this project is the missing-value handling and lowercasing that happens *before* TF-IDF. TF-IDF sits *after* preprocessing, transforming cleaned text into numbers. Calling TF-IDF "preprocessing" is defensible in the loose sense of "preparation for downstream computation," but the precise term is **feature extraction / vectorization**.
- **Machine-learning algorithm?** Not in the supervised sense. It learns no decision function, optimizes no loss, and makes no predictions. The `fit_transform()` call learns *corpus statistics* (document frequencies → IDF weights), which is a form of **unsupervised statistical fitting**, not model training.
- **Trained predictive model?** **No.** Calling `fit()` or `fit_transform()` on a `TfidfVectorizer` does **not** mean a predictive ML model has been trained. What is "fitted" is the vocabulary and IDF table. Contrast with `model.fit(x_train, y_train)` in `modeling.py:77`, which genuinely trains a `RandomForestClassifier` against a labeled target. Confusing the two is the single most common error in describing this kind of system. Fitting a vectorizer ≈ computing a lookup table; training a model ≈ optimizing parameters to map inputs to outputs.
- **Unsupervised learning?** Closest ML family label, in the sense that no labels are used. Strictly, TF-IDF is a **mathematical weighting method** from classical Information Retrieval (Salton's vector-space model), predating modern ML.
- **Where does it belong taxonomically?** Information Retrieval + NLP (text processing) + content-based matching. It is *not* supervised learning, and it is *not* deep learning or semantic embeddings.

### The five concepts, as implemented in Apex Recruit

1. **Text preprocessing** — `_text()` (`matching.py:16–20`): missing values → `""`, trimming; lowercasing implicit via sklearn.
2. **Feature extraction** — `TfidfVectorizer.fit_transform()` (`matching.py:49`): text → sparse numeric vectors; also learns vocabulary/IDF.
3. **ML model training** — *absent from the matching pipeline*; exists only in the unrelated `modeling.py`/`cli.py` Random Forest utility.
4. **Model inference/prediction** — absent from matching; the system computes a *similarity*, not a *prediction*.
5. **Similarity-based matching** — `cosine_similarity()` (`matching.py:50`) + rule-based signals + fixed-weight fusion + stable sort ranking. This is the heart of Apex Recruit.

---

## 11. Actual ML Technique and Its Correct Name

**Correct name:**
> **"TF-IDF-Based Text Feature Extraction with Cosine Similarity for Candidate–Job Matching"** — augmented by deterministic rule-based evidence signals (skill coverage, experience, location) combined via a fixed weighted formula.

No other ML algorithm is used in matching. Accurate classifications:

| Classification | Applies? | Why |
|---|---|---|
| Natural Language Processing (NLP) | ✅ Yes (classical/statistical NLP) | Tokenization, term weighting on natural-language text |
| Information Retrieval | ✅ Yes | Vector-space model, IDF weighting, ranked retrieval — textbook IR machinery |
| Content-Based Matching | ✅ Yes | Items (candidates) matched by the content of their profiles, no collaborative signals |
| Unsupervised learning | ✅ Partially | No labels used by the matcher; but "unsupervised learning" usually implies clustering/dimensionality reduction — TF-IDF here is better called a weighting/statistics method |
| Supervised learning | ❌ No | Matching path uses no labels, no targets, no training |
| Deep learning / embeddings | ❌ No | `semantic_similarity` is always `None` |

The Random Forest in `modeling.py` is *supervised learning*, but as established, it is not part of the recruitment system.

---

## 12. Implemented vs Missing ML Capabilities

**Implemented:**
- TF-IDF vectorization of job text and candidate profiles (per-run, single-corpus fit)
- Cosine-similarity scoring and stable descending ranking
- Explainable rule-based signals: skill coverage with alias normalization, experience compatibility, location compatibility
- Fixed-weight combined score (experimental, displayed, not the primary sort key)
- Persistence of all scores and explanations per run (`MatchResult`, model `tfidf-cosine` v1.0)
- Offline ranking evaluation (P@5, R@10, NDCG@5) against human labels
- Human label collection with reviewer notes
- Unrelated-but-present generic classifier training CLI (Random Forest + joblib persistence)

**Not implemented:**
- Supervised model training on historical recruitment decisions (learning-to-rank on labels)
- Use of human feedback to retrain or re-weight the matcher (labels are collected but only consumed offline for measurement)
- Persisted/reloaded vectorizer or model (everything is refit per run and discarded)
- Semantic similarity via embeddings (column present, permanently `None`)
- Stop-word removal, stemming, lemmatization, n-grams
- Combined-score-driven ranking (hybrid score is displayed, but the API sorts by TF-IDF only)
- Model versioning of learned parameters (only a name/version label on deterministic scores)
- Any CSV/database-driven *training* of the matching pipeline

---

## 13. Technical Limitations

1. **Per-run, per-job-corpus vocabulary.** IDF is computed over only one job + its candidate pool, so weights are unstable and not comparable across jobs or runs. A term rare in one run may be common in another.
2. **Lexical matching only.** Synonyms fail unless they happen to share tokens ("ML" vs "machine learning" is handled in skill aliases for the *signal* path, but not in the TF-IDF text path).
3. **No phrase awareness.** Unigram tokenization destroys multi-word skills ("REST APIs" → "rest", "apis"; "MS Project" → "ms", "project").
4. **No stop-word filtering** inflates similarity with filler words ("and", "the", "with").
5. **Skills as raw text in TF-IDF** means a candidate listing many unrelated skills can score high spuriously.
6. **Missing data collapses to empty strings**, making such candidates score 0 with no "unknown" state at the TF-IDF level (the rule-based signals *do* report `Unknown`).
7. **Experience/location signals are binary/categorical with hand-picked weights** (0.40/0.35/0.15/0.10) — unvalidated, unlearned, and explicitly labeled experimental in the API.
8. **Ranking uses TF-IDF only** while the richer combined score is display-only, which can confuse users.
9. **Evaluation is effectively dormant:** `evaluate_job_ranking()` demands complete label coverage per job; `data/evaluation.csv` currently has no fully labeled job, so no quality metrics can be produced (confirmed by `reports/baseline_evaluation.csv`).
10. **Scale:** each run rebuilds the vectorizer; fine for dozens of candidates, no documented path to corpus-level reuse.

---

## 14. Final Conclusion

Apex Recruit implements a **deterministic, explainable, non-predictive matching engine**: TF-IDF feature extraction over a per-run corpus, cosine-similarity scoring, transparent rule-based evidence signals, and a fixed-weight fusion formula. The `fit_transform()` call fits corpus statistics, not a predictive model; no labeled data trains the matcher; no model or vectorizer is persisted; and human labels are collected and measured against but never used to improve the ranking.

The only true model training in the repository — `modeling.py::train_classifier()` (Random Forest) exposed by `cli.py` — is an isolated utility with **no connection** to candidate matching.

**The correct description of what is implemented:** *TF-IDF-based text feature extraction with cosine similarity for candidate–job matching, combined with deterministic rule-based evidence signals — a content-based, information-retrieval approach, not a trained machine-learning model.*
