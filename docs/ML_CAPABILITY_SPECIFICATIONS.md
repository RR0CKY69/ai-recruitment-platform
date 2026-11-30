# Apex Recruit — ML Capability Specifications

Five independent capabilities. Each has its own data contract, evaluation method, and
integration state; none of them makes hiring decisions.

Legend: **Available** = safe and operational · **Experimental** = works, not validated ·
**Not trained** = interface + readiness only · **Blocked** = missing data ·
**Unavailable** = missing dependency.

---

## Model 1 — Candidate Suitability Prediction

| Aspect | Detail |
| --- | --- |
| Algorithm | `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1)` |
| Classes | 0 Not suitable · 1 Partially suitable · 2 Suitable |
| Features | frozen 12-feature schema (`feature_extraction.FEATURE_COLUMNS`) |
| Training rows | 69 pairs / 8 job groups / 42-14-13 |
| Validation | GroupKFold(5) by job UUID, seed 42 |
| Measured CV | macro-F1 0.7456 ± 0.1055, balanced accuracy 0.7648 ± 0.1225 |
| Registry | `suitability-rf__0.1.1-exp` (experimental) |
| Integration | `POST /matching/suitability` — per-job, on demand |
| Status | **Experimental** |

**Probability policy.** `predict_proba` is returned as `class_probabilities` with
`uncalibrated_probabilities: true`. No temperature/isotonic calibration has been fitted
(14 class-1 examples). The UI labels them "uncalibrated"; they must not be presented as
a probability of being hired.

**Dataset requirement before promotion.** ≥20 jobs, ≥300 pairs, ≥50 per class
(Phase 2.0 gate) plus held-out independent evaluation and calibration.

---

## Model 2 — Candidate Ranking (Learning-to-Rank)

| Aspect | Detail |
| --- | --- |
| Method | pairwise/listwise LTR contract over per-pair relevance scores |
| Reused metric code | `evaluation.ndcg_at_k`, `precision_at_k`, `recall_at_k` |
| Validation | GroupKFold by job UUID — never pair-level splitting |
| Readiness gate | ≥3 validation jobs per fold, each with ≥3 graded pairs and ≥2 graded levels |
| Measured gate result | **fails**: folds hold 1–2 jobs (3–12 pairs each) |
| Integration | `GET /matching/ranking/readiness`, `POST /matching/ranking` (heuristic ordering of experimental scores only) |
| Status | **Not trained** |

**Why not trained:** bootstrapping an LTR model on 8 job groups would fit the folds, not
the task. The ordering endpoint is explicitly a heuristic sort of Model 1's
`expected_relevance` and is labelled as such in the UI and API.

**Dataset requirement:** ≥20 job groups, each with ≥3 fully labeled candidates spanning
≥2 relevance levels, and enough groups per fold to leave ≥3 jobs held out.

---

## Model 3 — Candidate Segmentation

| Aspect | Detail |
| --- | --- |
| Algorithm | K-Means (StandardScaler + KMeans, seed 42, k selected by silhouette) |
| Features | `experience_years`, `skills_count`, `avg_skill_years`, `summary_length`, `title_token_count` |
| Excluded | name, email, location, education, IDs, labels, pipeline stage |
| Minimum size | 12 candidates; k range 2 … min(6, n/6), min 2 members per cluster |
| Measured (live workspace) | 22 candidates → k=2, silhouette 0.345 |
| Integration | `GET /matching/segmentation` |
| Status | **Experimental** (analytical, no persisted model) |

**Governance.** Segments are descriptive profile-shape groups. They are never converted
into suitability labels, never ordered by "quality", and never named after a demographic.
`avg_skill_years` is dropped automatically when entirely unobserved.

---

## Model 4 — Semantic Resume Matching

| Aspect | Detail |
| --- | --- |
| Provider | `sentence-transformers` (optional extra), default `all-MiniLM-L6-v2` |
| Baseline | TF-IDF (`matching.match_candidates`) — unchanged production signal |
| Comparison harness | `semantic.compare_with_tfidf()` → per-pair scores, ranking overlap, Pearson correlation, latency |
| Integration | `GET /matching/semantic/status`, `POST /matching/semantic/compare` |
| Provisioning | Operator-only `python scripts/provision_semantic_model.py`; API requests never download |
| Evaluation | `python scripts/evaluate_semantic.py` writes a model/dataset-fingerprinted report |
| Status | **Experimental boundary; weights/evaluation report are environment-dependent** |

Dependency availability, local weight provisioning, and evaluation-report validity are
reported separately. The code path refuses to substitute another metric. Install with
`pip install -e ".[semantic]"`, then explicitly run the provisioning script; the model
is ~90 MB and CPU-friendly, but adds latency to each matching run.

**Non-negotiable:** semantic scores are an *additional* signal. They never replace or
silently alter production TF-IDF matching.

---

## Model 5 — Time-to-Hire Prediction and Descriptive Analytics

| Aspect | Detail |
| --- | --- |
| Target | `days_to_fill = job_filled_at − job_opened_at` |
| Features | job-level only, observable at opening time (skill count, min experience, employment type, description length, requirement count) |
| Validation | chronological split by opening date (no shuffling) |
| Metrics contract | MAE, RMSE, R² |
| Measured data | 9 jobs, 0 CLOSED, 1 HIRED association, 1 job with a hire |
| Integration | `GET /matching/time-to-hire/analytics`, lifecycle timeline, capability readiness |
| Status | **Descriptive-only; prediction blocked until sufficient history** |

Analytics use only recorded immutable `OPENED`, `FILLED`, and stage-transition events.
Jobs without those events are reported as missing coverage; `created_at`/`updated_at`
are never substituted. Prediction remains unavailable and raises `CapabilityUnavailable`.

Lifecycle history is append-only event capture from Batch 3. No historical backfill is
performed.

**Leakage rules:** never use final stage, offer acceptance, rejection counts, or any
candidate personal attribute as a feature.

**Dataset requirement:** ≥30 jobs with recorded opening and fill timestamps, spread over
multiple months, so chronological validation is meaningful.

---

## Shared contracts

| Contract | Rule |
| --- | --- |
| Feature input | only `FEATURE_COLUMNS`; IDs/labels/notes/stages/hybrid score excluded |
| Provenance | dataset fingerprint (SHA-256), experiment ID, seed, folds, schema version |
| Artifact integrity | registry SHA-256 verification before load; schema match required |
| Human review | every capability response carries a human-review requirement |
| Protected attributes | never used or inferred (no name/location/education proxies) |
