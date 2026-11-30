# Apex Recruit — ML Architecture

**Status:** experimental research stack behind a human-in-the-loop recruitment product.
**Production ranking signal:** TF-IDF + cosine similarity (unchanged).

---

## 1. Layers

```
API (FastAPI, workspace-scoped)
  └── ml_project/api/routers/matching.py            TF-IDF matching (production)
  └── ml_project/api/routers/ai_matching.py         AI Matching Center (experimental)
        │
        ├── ml_project/capabilities/catalog.py      readiness across 5 capabilities
        ├── ml_project/capabilities/suitability.py  RandomForest inference (registry-verified)
        ├── ml_project/capabilities/ranking.py      LTR contract + readiness + metrics harness
        ├── ml_project/capabilities/segmentation.py K-Means over non-sensitive structure
        ├── ml_project/capabilities/semantic.py     sentence-transformers boundary
         └── ml_project/capabilities/time_to_hire.py lifecycle analytics + blocked prediction
        │
  Shared services
        ├── ml_project/feature_extraction.py        frozen 12-feature schema, TrainingDataset
        ├── ml_project/matching.py                  TF-IDF matcher (single source of truth)
        ├── ml_project/matching_signals.py          skill / experience / location signals
        ├── ml_project/training_harness.py          GroupKFold, metrics, experiment artifacts
        ├── ml_project/evaluation.py                NDCG@5 / P@5 / R@10
        └── ml_project/model_registry.py            SHA-256-verified filesystem registry
```

## 2. Data flow

1. **Evidence** — recruiters assign candidates to jobs and record graded relevance labels
   (`evaluation_labels.relevance_label` 0/1/2, `review_status = REVIEWED`).
2. **Extraction** — `build_training_dataset()` joins reviewed labels with the frozen
   12-feature schema. TF-IDF is fitted **once per job over all assigned candidates**,
   exactly like the production `run_matching` route.
3. **Training** — `training_harness.run_experiment()` / `run_ablation_suite()` runs
   `GroupKFold(5)` grouped by job UUID. No job ever spans train and validation.
4. **Artifacts** — JSON experiment results under `reports/experiments/<experiment_id>/`
   with dataset fingerprint, fold assignments, metrics, warnings, timestamps.
5. **Registry** — `model_registry.create_experimental_snapshot()` fits on the full dataset
   and stores a joblib artifact plus metadata (SHA-256, schema, metrics, lifecycle).
6. **Serving** — only registry-verified artifacts are loaded. Predictions are labelled
   experimental and uncalibrated.

## 2.1 Capability integration status

- Suitability is experimental, registry-backed, and uncalibrated; human review is required.
- Ranking is deterministic heuristic ordering of suitability scores, not a trained ranker.
- Segmentation is recomputed K-Means over five non-sensitive profile features and is descriptive only.
- Semantic matching is opt-in, locally provisioned, and never replaces TF-IDF.
- Time-to-Hire exposes descriptive event-based analytics; prediction remains unavailable.

Semantic requests never download model weights. Lifecycle analytics never infer dates from
mutable job timestamps and never create events.

## 3. Invariants

| Invariant | Enforced by |
| --- | --- |
| IDs, labels, stages, notes are never features | `FEATURE_COLUMNS` frozen list; schema validation on register/load |
| No job leaks across folds | `make_folds` assertion + per-fold re-verification |
| No database writes during training | read-only sessions in runners; `test_no_database_writes_during_training` |
| Feature extraction matches production | `_pool_frame` / `pool_tfidf_scores` mirror `run_matching`; regression test calls the real route |
| Artifacts are exactly what was registered | SHA-256 verification before every load |
| No automatic promotion/deployment | lifecycle graph `experimental → candidate → approved`, explicit only |
| Predictions are not decisions | every API response carries `human_review_required` and warnings |

## 4. Where new code belongs

| Concern | Location |
| --- | --- |
| New candidate-pair features | `feature_extraction.py` (requires schema version bump + review) |
| New model family / experiment config | `training_harness.py` (`MODEL_FACTORIES`, `ABLATION_EXPERIMENTS`) |
| New capability logic | `ml_project/capabilities/<capability>.py` |
| New HTTP surface | `ml_project/api/routers/` + schemas in `api/schemas.py` |
| UI | `frontend/src/features/matching/` |

Never: model loading inside route handlers, ML code in React components, feature
duplication between training and serving, or reading unregistered joblib files.

## 5. Lifecycle and governance

- `experimental` — fitted, metrics recorded, not validated for production.
- `candidate` — has independent validation evidence (not yet reached).
- `approved` — allowed to back a recruiter-facing score (not yet reached).
- Deployment is a separate, manual decision; the registry never deploys anything.

Governance details, provenance fields, and bias limitations:
`docs/ML_CAPABILITY_SPECIFICATIONS.md` and `docs/ML_READINESS_AND_LIMITATIONS.md`.
